# Voice expert: Whisper model (`experts/voice/src/scribelake_voice/model`)

Our own PyTorch implementation of the speech-to-text architecture used by the voice expert. It follows OpenAI Whisper (`base.en`), and we load OpenAI's published weights into it for inference.

Status: built, and checked against OpenAI's model. Not fine-tuned yet. See [Status](#status).

## Why we reimplement it

- Learn how every layer works and what each parameter does.
- Get per-layer access that fast inference runtimes do not give: hidden states from any layer, and freezing a layer at runtime. The cross-modal freezing research needs both.
- Check correctness by loading the pretrained weights with `strict=True` and matching the reference model's output.

What is open: the architecture code, the trained weights and the tokenizer (check the `openai/whisper` LICENSE before use). What is not: the training code and the 680k-hour training data. We do inference and fine-tuning, not pretraining.

## Architecture (`base.en`)

```mermaid
flowchart TD
    A[Waveform 16 kHz] --> B[Pad or trim to 30 s]
    B --> C[Log-mel spectrogram<br/>3000 frames x 80 bins]
    C --> D[Conv1d k3 s1 + GELU<br/>3000 x 512]
    D --> E[Conv1d k3 s2 + GELU<br/>1500 x 512]
    E --> F[+ sinusoidal position]
    F --> G[6 x Encoder block]
    G --> H[LayerNorm]
    H --> I[Encoder output<br/>1500 x 512<br/>20 ms per frame]

    T[Previous tokens<br/>SOT, timestamps, text] --> U[Token embedding + learned position]
    U --> V[6 x Decoder block]
    I -- keys and values --> V
    V --> W[LayerNorm]
    W --> X[Logits = hidden x token embedding transposed]
    X --> Y[Next token]
    Y -. appended .-> T

    I --> Z[(Features saved for the core)]
```

### Encoder block

```mermaid
flowchart LR
    x --> LN1[LayerNorm] --> SA[Self-attention<br/>8 heads] --> add1((+))
    x --> add1
    add1 --> LN2[LayerNorm] --> MLP[Linear 512 to 2048<br/>GELU<br/>Linear 2048 to 512] --> add2((+))
    add1 --> add2
```

### Decoder block

Same as the encoder block, with a causal mask on the self-attention and one extra step: cross-attention to the encoder output (queries from the text, keys and values from the audio), placed between self-attention and the MLP. Each of the three sub-layers has its own LayerNorm and residual connection.

## Audio input: 16 kHz mono

Audio files come in many sample rates (44.1 kHz for most music, 48 kHz for most video, 8 kHz for phone calls). Whisper expects **16 kHz mono**, so every input is converted first:

```
ffmpeg -i input.mp4 -ar 16000 -ac 1 out.wav
```

- **Sample rate** is the number of amplitude measurements stored per second.
- **Nyquist rule:** a sample rate of `R` can represent frequencies up to `R / 2`. To keep speech content up to 8 kHz we need 16 kHz sampling.
- **Why 8 kHz is the cutoff:** speech information lies roughly between 100 Hz and 8 kHz. Content above 8 kHz is real sound but adds little for recognition, so it is dropped. It is not "noise".
- **Mono** means one audio channel. Stereo has two (left and right). We average them into one.
- **Resampling goes both ways.** 48 kHz or 44.1 kHz input is downsampled, after a low-pass filter that removes content above 8 kHz so it does not fold back as distortion (aliasing). 8 kHz input is upsampled, which adds no information.
- **Wrong rate = wrong result.** Whisper was trained on 16 kHz audio. Feeding another rate without converting changes the pitch and speed the model effectively sees, and accuracy drops sharply.
- **Time stays in seconds.** Records from different experts line up on the same time axis whatever sample rate each used internally. The music expert may use a different rate, so it resamples from the original file itself.

## Each block in simple words

Think of it as two parts. The **encoder listens** to the audio and builds a summary of it. The **decoder writes** the text, one piece at a time, looking back at that summary.

### Encoder (listening)

| Block | What it does | Why |
|---|---|---|
| **Pad or trim to 30 s** | Makes every clip exactly 30 s long. | The model always sees the same size input. |
| **Log-mel spectrogram** | Turns sound into a picture: time across, pitch bands (80) up, brightness = how strong. | Speech sounds are told apart by which pitches are present, and a picture of that is easier to learn from than raw samples. |
| **Two Conv1d layers** | Look at a few neighbouring moments at a time, widen each moment from 80 to 512 numbers, and shrink 3000 moments to 1500 (20 ms each). | Gives the model enough room to describe each moment, and halves the work for the next step. |
| **Position** | Adds a "this is moment number N" tag to each moment. | Attention does not know order by itself. |
| **Encoder block (x6)** | Repeated 6 times. See below. | Builds up understanding layer by layer. |
| **Final LayerNorm** | Tidies the numbers to a steady scale. | Keeps the output stable. |
| **Encoder output (1500 x 512)** | One summary vector for every 20 ms of audio. | The decoder reads it, and our core uses it as the voice features. |

**Inside one encoder block:**
- **Self-attention:** every moment looks at all the other moments and decides which ones matter for understanding it. A sound in the middle of a word is clearer once you know the sounds around it. There are 8 "heads", and each can look for a different kind of relation.
- **MLP:** each moment is then processed on its own, expanded to 2048 numbers and squeezed back to 512. Attention shares information between moments, and the MLP thinks about it.
- **Residual (+):** each step adds its result to its input and does not replace it. Each layer only makes a small correction, which makes deep stacks easy to train.
- **LayerNorm:** keeps the numbers at a steady size before each step.

### Decoder (writing)

| Block | What it does | Why |
|---|---|---|
| **Previous tokens** | The text written so far, split into word pieces (for example "listen" + "ing"), starting with special start tokens. | The model writes one piece at a time and needs to know what it already wrote. |
| **Token embedding + position** | Turns each word piece into 512 numbers and tags its place in the sentence. | The network works on numbers, not text. |
| **Decoder block (x6)** | Repeated 6 times. See below. | |
| **Logits** | Gives a score to each of the 51,864 possible next word pieces. | The highest score is the next piece. |
| **Loop** | Adds the chosen piece to the text and runs again, until the end token. | This is how the full sentence is written. |

**Inside one decoder block:**
- **Causal self-attention:** each word piece looks back at the earlier pieces only, never ahead. It is writing left to right, so peeking ahead would be cheating.
- **Cross-attention:** the "listening" step. The text asks "which part of the audio matters for my next word?" and reads those moments from the encoder output. These attention weights show which audio moment each word came from, and the **word timestamps** are built from them.
- **MLP:** the same as in the encoder.

### In one line
Audio, then a spectrogram picture, then 6 layers of "look around and think" produce a summary. Then the decoder writes the text one piece at a time, checking the summary each time.

## Shapes and parameters

| Item | Value |
|---|---|
| Sample rate | 16 kHz |
| Window / hop | 25 ms / 10 ms |
| Mel bins | 80 |
| Audio context | 1500 frames (30 s) |
| Width | 512 |
| Heads | 8 |
| Encoder / decoder layers | 6 / 6 |
| MLP width | 2048 (4 x width) |
| Text context | 448 tokens |
| Vocabulary | 51,864 (English BPE) |

Total: 71,825,408 parameters, counted from the loaded checkpoint (about 19.8M encoder and 52.0M decoder).

## Word timestamps

Whisper emits timestamps only at segment level. Word times come from selected cross-attention heads: average their attention, then run DTW between the text tokens and the audio frames. These are estimates, so we measure timestamp error separately.

## Decoding: how text comes out

The decoder never writes a sentence in one pass. Each pass answers one question: given the audio and the tokens so far, how likely is each of the 51,864 word pieces to come next? Decoding is the loop around that question (`model/decode.py`):

1. **Listen once.** The encoder runs a single time. Its output does not change while we write, so it is reused at every step.
2. **Prompt.** The decoder starts from `<|startoftranscript|>` (id 50257), plus `<|notimestamps|>` (id 50362) when we do not want time tokens. The `.en` model needs no language or task token.
3. **Ask.** One decoder pass gives a score for every piece. Only the last position matters.
4. **Apply rules.** Forbidden tokens get a score of minus infinity: non-speech symbols, control tokens, and at the first step an immediate end or a lone space.
5. **Choose.** Greedy decoding takes the highest score. (Beam search keeps several candidates, and sampling adds randomness.)
6. **Append and repeat** until the model emits `<|endoftext|>` (id 50256) or 224 new tokens are written (half the 448-token context).

Like OpenAI's, our version keeps a key/value cache (`model/kvcache.py`): the keys and values of earlier tokens, and of the audio for cross-attention, are stored instead of recomputed, so each step processes only the newest token. The result is the same as re-running the whole prefix, just faster. `greedy_decode(..., use_cache=False)` turns it off.

The tokenizer (`model/tokenizer.py`) is OpenAI's, reused as is. It is a lookup table of word pieces and not a neural-network layer, so there is nothing about the model to learn by rewriting it.

## References and sources

| What | Where |
|---|---|
| Paper | Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper), 2022. https://arxiv.org/abs/2212.04356 |
| Reference code (MIT license) | https://github.com/openai/whisper. We compare our model against it and reuse its tokenizer. |
| Weights | `base.en.pt` (139 MB), downloaded by `whisper.load_model("base.en")` from `https://openaipublic.azureedge.net/main/whisper/models/25a8566e1d0c1e2231d1c762132cd20e0f96a85d16145c3a00adf5d1ac670ead/base.en.pt`. The hex string in the URL is the file's SHA-256, which the loader checks after downloading. |
| Local copy | `experts/voice/data/weights/base.en.pt`. Git ignores it. |

### Terms

- **`.en`:** the English-only variant. It was trained on English only, with a vocabulary of 51,864 tokens. The multilingual `base` has 51,865 tokens and its prompt carries language and task tokens.
- **Checkpoint:** the saved file. It holds `dims` (the model sizes) and `model_state_dict`.
- **`state_dict`:** a Python dictionary from layer name to tensor, for example `decoder.positional_embedding` to a tensor of shape `(448, 512)`. `base.en` has 245 entries.
- **`strict=True`:** loading fails on any missing, extra or wrongly shaped entry. A successful load therefore proves our layer names and shapes equal OpenAI's.
- **Parity test:** the same input goes through ours and the reference, and the outputs must agree (weights exactly, outputs to about 1e-4, chosen tokens identical).

## Status

| Part | File | Checked against the reference |
|---|---|---|
| Audio loading | `audio.py` | Length and frequency of generated tones |
| Log-mel frontend | `model/mel.py` | Max difference about 1e-7 |
| Attention, residual blocks | `model/blocks.py` | Identical output |
| Encoder | `model/encoder.py` | Max difference about 1e-5 (7.7e-5 on a real mel) |
| Decoder | `model/decoder.py` | Max difference about 4e-5 |
| Full model and weights | `model/whisper.py` | All 245 tensors identical, 71,825,408 parameters |
| Greedy decoding | `model/decode.py` | Same token ids as OpenAI on a speech clip |
| Key/value cache | `model/kvcache.py` | Same tokens as without the cache and as OpenAI, about 1.8x faster than without it |
| Word timestamps | `model/timing.py` | Identical to OpenAI's `find_alignment` after the punctuation merge |
| Variable-length switch | `encoder.variable_length` | Off = identical to OpenAI. On = any length: works on short clips without training, long clips need fine-tuning |
| Training pipeline | `train/` | Built and smoke-tested only, not trained yet |

## Foundation variants: constraints OpenAI had that we do not

**What OpenAI was optimising.** The Whisper paper (https://arxiv.org/abs/2212.04356) studies how far weakly supervised data at scale can go. It chose "an off-the-shelf architecture to avoid confounding our findings with model improvements", used no data augmentation or regularization and relied on dataset diversity instead, and processes audio in fixed 30 s chunks that cannot be longer. So the architecture is a plain baseline and not an optimum for any particular job. It also has to work on any audio, in any domain, with no other input and no fine-tuning, and it produces only text.

**Our situation is different.** We audit videos against a policy. We know the banned phrases, other experts report on the same video, we generate our own labelled data, and a core model consumes the voice expert's features. So several of OpenAI's constraints do not apply to us, and each one is an opening to change the foundation.

**Rule:** the faithful reimplementation stays untouched as the **baseline**. Issue #2 says the core must beat this expert alone. Every variant is separate and is measured against the baseline on the same data (WER, word-time error, false text on music and silence, speed). A variant that does not win on our application is dropped.

Variants F1 to F4 and F6 need training on our own dataset (chunks C13 to C15). Prior-work notes are from memory and unverified unless a link is given.

| # | OpenAI's constraint (why) | Our situation | Foundation variant | Prior work and risk |
|---|---|---|---|---|
| F1 | **Text-only output, and open vocabulary.** It must transcribe anything. | We need detections with times, and features for the core. Text is a means. | **Encoder-side heads** instead of (or next to) the autoregressive decoder: a CTC or word-boundary head gives exact times frame by frame, with no 224-step loop and no made-up sentences. A keyword head spots the policy lexicon. | CTC heads and keyword spotting exist. Using them on a Whisper encoder for policy auditing is the angle. Medium. |
| F2 | **No word-time labels** exist at 680k hours of web transcripts. Word times are recovered afterwards from attention heads and DTW. | Our dataset pipeline builds the mixes, so it knows the exact word times and the music spans. | **Supervised timing head** trained on those exact labels, replacing the post-hoc DTW estimate. | WhisperX, CrisperWhisper improve times other ways. Training on our own mixing ground truth is the angle. Medium. |
| F3 | **No labels for music versus speech.** Whisper treats music as noise and sometimes invents text. | We build music-over-speech mixes, so we know exactly when music plays. | **Music-activity auxiliary head** on the same encoder. It reduces false text and gives the core a music-present feature for free. | Calm-Whisper (https://arxiv.org/abs/2505.12969) works inside Whisper only. Medium. |
| F4 | **Audio is the only input.** Nothing else is known about the video. | The music expert, the policy profile and (in the core) lips all describe the same moment. | **Side-information conditioning:** the music expert's signal and the policy phrases enter the heads or decoder as extra inputs. | Contextual biasing exists. Conditioning on another expert's output is the angle. Medium-high. |
| F5 | **Features are internal.** Nothing consumes them. | The core consumes the voice features and checks voice against lips. | **Cross-modal projection head,** trained so that voice and lip embeddings of the same moment agree. This gives a dubbing and out-of-sync signal. | SyncNet-style audio-visual sync and AV-HuBERT exist. Putting it on the expert's features is the angle. Medium. |
| F6 | **Fixed 20 ms frames (50 per second),** independent of any video. | We fuse with video at about 25 frames per second. | **40 ms encoder frames** (a stride-4 stem), one voice frame per video frame and half the frames to attend over. | Standard ASR practice uses 4x subsampling. The value is the 1:1 alignment for fusion. Low alone. |
| F7 | **Huge compute, every layer trains, no augmentation.** | Small compute, and the dataset is generated once, so it is fixed. | **Freeze-friendly encoder:** adapters on the later layers only, early layers frozen with their outputs cached. A fixed dataset keeps the cache valid. | Adapters and LoRA exist. Egeria already caches frozen layers. The angle is adapters plus caching plus a fixed pipeline. Medium. |
| F8 | **One model for 99 languages, translation, language ID and voice-activity tasks.** | English and a policy list only. | **Prune to the job:** drop the task tokens and unused vocabulary rows (the token table is 26.6M of 71.8M parameters), and shrink the decoder. | Distil-Whisper shrinks the decoder. High risk of not being new, but it is a practical win. |
| F9 | **30 s padded window.** Training convenience. | Segments and clips of known length, and long videos. | **Variable-length encoder** that runs on the real length, with a short fine-tune. | whisper.cpp audio context, whisper-acft (https://github.com/futo-org/whisper-acft). Medium-high. |

**Suggested order:** F2 and F3 first. They need only our mixing pipeline and a small head, they fix real problems, and they test whether training on our own labels helps at all. Then F1 and F5, which are the larger foundation changes. F7 supports the main freezing claim. F6, F8 and F9 are smaller efficiency wins.

Not listed: adding lip features into the decoder. Whisper-Flamingo already does that, and fusion belongs to the cross-modal core and not to this expert.

## Layout

The package folder is `src/scribelake_voice/` and not a generic `src/voice/`, so the import name cannot clash with other libraries and every import says which project it belongs to (`from scribelake_voice.model import ...`). The shared skeleton (#1) needs the same naming for `lips`, `music` and `common`.

```
experts/voice/
  README.md                     # overview, usage, numbers measured so far
  TRAIN_ON_GPU.md               # GPU training steps
  pyproject.toml
  scripts/download_librispeech.py
  src/scribelake_voice/
    audio.py                    # any audio/video file -> 16 kHz mono waveform
    record.py                   # shared output record (local copy until #1 is merged)
    model/                      # this folder: our Whisper implementation
      README.md                 # this file
      mel.py                    # waveform -> log-mel spectrogram
      blocks.py                 # position table, attention, residual block
      encoder.py                # audio encoder, variable_length switch, freeze_layers
      decoder.py                # text decoder
      whisper.py                # full model, loading OpenAI's weights
      tokenizer.py              # OpenAI's tokenizer (reused)
      decode.py                 # greedy decoding, transcribe_audio
      kvcache.py                # key/value cache for faster decoding
      timing.py                 # word times (cross-attention + DTW)
    train/
      data.py                   # LibriSpeech reader, noise/music mixing, batches
      finetune.py               # training script
      evaluate.py               # WER table: baseline vs trained checkpoints
  tests/                        # one file per module, plus parity and variable-length tests
  data/                         # not committed: weights and datasets
```

Not built yet: the `VoiceExpert` class, phrase search, and saving the encoder features for the core.

## Build order

Done:

1. Read the model dimensions from the checkpoint.
2. Write the modules using OpenAI's attribute names.
3. Load the weights with `strict=True`.
4. Parity test: encoder output and decoder logits match the reference to about 1e-4.
5. Greedy decoding with a key/value cache, then DTW word alignment.
6. Layer outputs (`return_layers`) and encoder freezing (`freeze_layers`).
7. Variable-length input, and the training and evaluation scripts.

Next: GPU training (#5).
