# Voice expert: Whisper model (`experts/voice/src/scribelake_voice/model`)

Our own PyTorch implementation of the speech-to-text architecture used by the voice expert. It follows OpenAI Whisper (`base.en`), and we load OpenAI's published weights into it for inference.

Status: design only. No code yet.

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

Hand count, to be checked against the real checkpoint: about 19.8M encoder, about 52.0M decoder, about 72M total (OpenAI lists 74M).

## Word timestamps

Whisper emits timestamps only at segment level. Word times come from selected cross-attention heads: average their attention, then run DTW between the text tokens and the audio frames. These are estimates, so we measure timestamp error separately.

## Planned layout

Issue #2 names the package folder `src/voice/`. We use `src/scribelake_voice/` instead, so the import name is not a generic word that could clash with other libraries, and every import says which project it belongs to (`from scribelake_voice.model import ...`). The rest of the layout follows the issue. The shared skeleton (#1) needs the same change for `lips`, `music` and `common`.

```
experts/voice/
  README.md  pyproject.toml     # WER and timestamp-error results go here
  src/scribelake_voice/
    model/                      # this folder: our Whisper implementation
      README.md                 # this file
      (frontend, attention, blocks, encoder, decoder, decoding, alignment)
    (expert.py, search.py, features.py)
  tests/                        # includes the parity test against the reference model
  configs/
  scripts/                      # weight download, parameter count, eval
  data/                         # not committed, has a download script
```

## Build order

1. Read the model dimensions from the checkpoint.
2. Write the modules using OpenAI's attribute names.
3. Load the weights with `strict=True`.
4. Parity test: encoder output and decoder logits match the reference to about 1e-4.
5. Greedy decoding, then timestamp rules, then DTW word alignment.
6. Hooks for per-layer activations and freezing.
