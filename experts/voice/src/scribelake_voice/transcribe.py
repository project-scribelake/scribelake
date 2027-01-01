"""Read a whole recording: text, word times, word confidence, and where there is speech, music or noise.

    from scribelake_voice.transcribe import VoiceExpert

    expert = VoiceExpert.load("runs/G/model.pt")
    reading = expert.read("my_video.mp4")       # any length
    reading.text
    reading.words[0]                            # Word(text, start, end, confidence, speech)
    reading.tags["music"]                       # [(start, end), ...] in seconds
    reading.records("my_video")                 # the shared output format

or, from a terminal:

    python -m scribelake_voice.transcribe read my_video.mp4 --checkpoint runs/G/model.pt --out my_video.json

Two models can work together: one writes the text, the other gives the tags. The words are
timed by the writer, or by the helper if only that one has a CTC head.

    VoiceExpert.load("runs/base/model.pt", helper="runs/G/model.pt")

How it reads, the way that did best in our tests (README.md):
  1. The recording is cut into pieces of 19 to 29 s, at the quietest moment. One long pass was
     worse in every run. A piece is never a full 30 s: run G sometimes writes nothing at all for
     a piece that starts in the middle of a sentence. The silence added at the end makes that
     rare, and cutting in pauses rarer still.
  2. Every piece is written down, and may stay empty when nobody speaks. `unwritten` says where
     it stayed empty although the speech tag was on.
  3. A text that got stuck repeating itself is cut. `stuck` says where that happened,
     because the rest of that piece is then missing.
  4. Words are timed with the CTC head, or with Whisper's attention if there is none.
  5. Confidence is Whisper's own word probability, corrected with two numbers.
  6. A word is `doubtful` if the speech tag says that nobody speaks there. It stays in the text,
     because the tag also misses some singing.

The two numbers of step 5, and how early or late the word times are on average, were
measured on dev-clean for one exact model file. They are kept beside it in voice.json
(`python -m scribelake_voice.transcribe settings`). Share both files. Without voice.json
everything still works, but nothing is corrected.

Limits: with loud music or noise there may be no quiet moment, and a word can be cut in two.
A piece of which only a part was written down is not reported.
Neighbouring words can overlap by a few hundredths of a second, because starts and ends are
corrected separately.
Words with digits are always timed with Whisper's attention, because the CTC head knows only letters.
They can overlap their neighbours by more than that.
Models trained on LibriSpeech write small letters only, without punctuation or digits, and
with the old spelling of its books ("to morrow").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from .audio import SAMPLE_RATE, load_audio
from .model.ctc import align_words, char_log_probs
from .model.decode import cut_if_stuck, greedy_decode_batch
from .model.heads import TAGS, is_loop, log_odds, mean_tags, tag_probabilities
from .model.mel import HOP_LENGTH, N_SAMPLES, log_mel_spectrogram, pad_or_trim
from .model.timing import SECONDS_PER_FRAME, WordTiming, word_timestamps
from .model.tokenizer import get_tokenizer
from .model.whisper import load_whisper
from .record import Record, word_records

SETTINGS_FILE = "voice.json"
SAMPLES_PER_FRAME = 2 * HOP_LENGTH  # 20 ms, one step of the encoder
LONGEST_PIECE = 29 * SAMPLE_RATE  # the model reads 30 s, so at least 1 s of silence is added at the end
SEARCH = 10 * SAMPLE_RATE  # look for a quiet moment in the last 10 s of every piece
QUIET_FRAMES = 15  # a quiet moment lasts 0.3 s
SHORTEST_PIECE = SAMPLE_RATE // 10  # a leftover under 0.1 s holds no word
SHORTEST_SPAN = 0.3  # seconds; shorter gaps in a tag are closed, then shorter bits are dropped
UNWRITTEN_SPEECH = 1.0  # seconds of speech without any text that are worth a warning

Span = Tuple[float, float]


# --------------------------------------------------------------------------
# What comes out
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Word:
    text: str
    start: float  # seconds from the start of the recording
    end: float
    confidence: float  # how likely the word is right, 0 to 1
    speech: Optional[float] = None  # average speech tag during the word, 0 to 1 (None: no tag head)


@dataclass
class Reading:
    """Everything the expert says about one recording. All times are in seconds."""

    seconds: float
    model: str
    words: List[Word] = field(default_factory=list)
    tags: Optional[Dict[str, List[Span]]] = None  # None: the model has no tag head
    stuck: List[Span] = field(default_factory=list)  # pieces whose text was cut: words are missing there
    unwritten: List[Span] = field(default_factory=list)  # pieces with speech but no text (needs the tag head)
    tag_frames: Optional[np.ndarray] = field(default=None, repr=False)  # [frames of 20 ms, 3], 0 to 1

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def doubtful(self) -> List[Word]:
        """Words where the speech tag says that nobody speaks: often invented, sometimes sung."""
        return [w for w in self.words if w.speech is not None and w.speech < 0.5]

    def records(self, video_id: str) -> List[Record]:
        """One checked record per word, in the shared format."""
        words = [WordTiming(f" {w.text}", [], w.start, w.end, w.confidence) for w in self.words]
        return word_records(video_id, words, [w.confidence for w in self.words], self.model)

    def to_dict(self) -> dict:
        """For JSON. The 20 ms tag values are left out, because they are large."""
        return {"seconds": self.seconds, "model": self.model, "text": self.text,
                "words": [asdict(w) for w in self.words], "tags": self.tags, "stuck": self.stuck,
                "unwritten": self.unwritten}


# --------------------------------------------------------------------------
# The numbers measured for one model file
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    """Corrections that belong to one model file. The defaults correct nothing."""

    sha256: Optional[str] = None  # fingerprint of that file
    name: Optional[str] = None  # how the model is called in the records
    confidence_scale: float = 1.0
    confidence_shift: float = 0.0
    # How late (+) or early (-) each way of timing is on average, in seconds.
    ctc_start: float = 0.0
    ctc_end: float = 0.0
    dtw_start: float = 0.0
    dtw_end: float = 0.0

    def confidence(self, probability: float) -> float:
        odds = log_odds(torch.tensor(probability))
        return torch.sigmoid(self.confidence_scale * odds + self.confidence_shift).item()


def fingerprint(path: Union[str, Path]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def load_settings(checkpoint: Union[str, Path]) -> Settings:
    """Read voice.json beside the checkpoint. Refuses numbers measured on another model file."""
    path = Path(checkpoint).parent / SETTINGS_FILE
    if not path.is_file():
        warnings.warn(f"no {SETTINGS_FILE} beside {checkpoint}: confidence and word times are not corrected",
                      stacklevel=3)
        return Settings()
    settings = Settings(**json.loads(path.read_text(encoding="utf-8")))
    if settings.sha256 != fingerprint(checkpoint):
        raise ValueError(f"{path} was measured on another model file than {checkpoint}")
    return settings


def make_settings(checkpoint: Union[str, Path], confidence_head: Union[str, Path],
                  time_shift: Union[str, Path], name: Optional[str] = None) -> Settings:
    """Collect what train/confidence.py and train/evaluate_timing.py measured, and save it beside the checkpoint.

    confidence_head: head.pt, the output of the confidence fit. Only its scale and shift are
    used, not the small network. time_shift: the file from --estimate-shift. name: how the
    model is called in the records (default: the name of its folder now).
    """
    sha = fingerprint(checkpoint)
    fitted = torch.load(confidence_head, map_location="cpu", weights_only=True)["meta"]
    if fitted["checkpoint"] != sha:
        raise ValueError(f"{confidence_head} was fitted on another model file than {checkpoint}")
    measured = json.loads(Path(time_shift).read_text(encoding="utf-8"))
    names = [name for name, key in measured["models"].items() if key["sha256"] == sha]
    if not names:
        raise ValueError(f"{time_shift} was measured on another model file than {checkpoint}")
    none = {"start": 0.0, "end": 0.0}  # a model without a CTC head has only DTW times
    ctc, dtw = (measured["shift"].get(f"{way} {names[0]}", none) for way in ("CTC", "DTW"))
    name = name or f"scribelake-voice-{Path(checkpoint).resolve().parent.name}"
    settings = Settings(sha, name, fitted["baseline"]["scale"], fitted["baseline"]["shift"],
                        ctc["start"], ctc["end"], dtw["start"], dtw["end"])
    path = Path(checkpoint).parent / SETTINGS_FILE
    path.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
    return settings


# --------------------------------------------------------------------------
# Small steps
# --------------------------------------------------------------------------
def cut_points(audio: np.ndarray) -> List[int]:
    """Where to cut a long recording: [0, ..., len(audio)], in samples, at most 29 s apart.

    Every piece ends at the quietest moment of its last 10 s, most often a pause between two
    sentences. All points fall on whole 20 ms frames, so the tags of the pieces fit together.
    """
    points = [0]
    if len(audio) <= LONGEST_PIECE:
        return points + [len(audio)]
    # Without copying the audio, which is large for a long recording. An incomplete last frame is never searched.
    frames = audio[: len(audio) // SAMPLES_PER_FRAME * SAMPLES_PER_FRAME].reshape(-1, SAMPLES_PER_FRAME)
    energy = np.einsum("ij,ij->i", frames, frames, dtype=np.float64)
    energy = np.convolve(energy, np.ones(QUIET_FRAMES), "same")
    while len(audio) - points[-1] > LONGEST_PIECE:
        end = points[-1] + LONGEST_PIECE
        first, last = (end - SEARCH) // SAMPLES_PER_FRAME, end // SAMPLES_PER_FRAME - QUIET_FRAMES // 2
        points.append((first + int(energy[first:last].argmin())) * SAMPLES_PER_FRAME)
    return points + [len(audio)]


def whole_words(pieces: List[WordTiming]) -> List[WordTiming]:
    """Whisper's word pieces -> words as they are written, split at spaces ("o" + "'clock" is one).

    A word runs from its first piece to its last. Its probability is the mean over all its tokens.
    """
    words: List[Tuple[str, List[int]]] = []  # text, numbers of its pieces
    inside = False
    for i, piece in enumerate(pieces):
        for char in piece.word:
            if char.isspace():
                inside = False
                continue
            if not inside:
                words.append(("", []))
                inside = True
            text, owners = words[-1]
            words[-1] = (text + char, owners if i in owners else owners + [i])
    out = []
    for text, owners in words:
        own = [pieces[i] for i in owners]
        probability = np.average([p.probability for p in own], weights=[len(p.tokens) for p in own])
        out.append(WordTiming(text, [t for p in own for t in p.tokens], own[0].start, own[-1].end, float(probability)))
    return out


def tag_spans(on: np.ndarray, shortest: float = SHORTEST_SPAN) -> List[Span]:
    """Yes/no per 20 ms frame -> [(start, end), ...] in seconds, without flicker."""
    least = round(shortest / SECONDS_PER_FRAME)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    joined: List[List[int]] = []
    for start, end in zip(edges[::2].tolist(), edges[1::2].tolist()):
        if joined and start - joined[-1][1] < least:
            joined[-1][1] = end
        else:
            joined.append([start, end])
    return [(round(a * SECONDS_PER_FRAME, 2), round(b * SECONDS_PER_FRAME, 2)) for a, b in joined if b - a >= least]


# --------------------------------------------------------------------------
# The expert
# --------------------------------------------------------------------------
class VoiceExpert:
    """A loaded model that reads whole recordings. Works with OpenAI's base.en and with our checkpoints."""

    def __init__(self, model, tokenizer, settings: Settings = Settings(), real_length: bool = False,
                 name: str = "whisper", helper: Optional["VoiceExpert"] = None):
        """real_length: the model was trained on clips of any length, so the last, shorter piece
        is timed and tagged without added silence (as when we measured that).
        helper: another expert, whose model gives the tags. It also times the words if this
        model has no CTC head."""
        self.model, self.tokenizer, self.settings = model, tokenizer, settings
        self.real_length, self.name = real_length, name
        if helper is not None and helper.model.tag_head is None:
            raise ValueError("a helper needs a tag head")
        self.helper = helper

    @classmethod
    def load(cls, checkpoint: Union[str, Path], device: str = "auto", name: Optional[str] = None,
             helper: Union[str, Path, None] = None) -> "VoiceExpert":
        """name: how the model is called in the records (default: as in voice.json, or the file's name).
        helper: checkpoint of a second model, for the tags (see __init__)."""
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        second = cls.load(helper, device) if helper else None
        settings = load_settings(checkpoint)
        meta = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True).get("meta") or {}
        model = load_whisper(checkpoint, device=device)
        model.encoder.use_fast_attention()  # same output, faster
        own = settings.name or Path(checkpoint).stem
        return cls(model, get_tokenizer(), settings, meta.get("length_mode") == "variable",
                   name or (f"{own} + {second.name}" if second else own), second)

    @torch.no_grad()
    def read(self, recording: Union[str, Path, np.ndarray], batch_size: int = 8) -> Reading:
        """An audio or video file, or a 16 kHz mono waveform (-1 to 1) -> everything about it.

        batch_size: pieces written down at once. More is faster and needs more memory.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        audio = load_audio(recording, from_start=True) if isinstance(recording, (str, Path)) else np.asarray(recording)
        if audio.ndim != 1 or not np.issubdtype(audio.dtype, np.floating):
            raise ValueError(f"expected a mono waveform of decimal numbers, got {audio.dtype} {audio.shape}")
        audio = audio.astype(np.float32, copy=False)
        reading = Reading(round(len(audio) / SAMPLE_RATE, 3), self.name)
        points = cut_points(audio)
        pieces = [(a, audio[a:b]) for a, b in zip(points, points[1:]) if b - a >= SHORTEST_PIECE]

        frames = []
        tagger = self.helper or self
        encoders = (self.model.encoder, tagger.model.encoder)
        before = [e.variable_length for e in encoders]
        try:
            for k in range(0, len(pieces), batch_size):
                part = pieces[k : k + batch_size]
                for (start, piece), tokens in zip(part, self._write([piece for _, piece in part])):
                    self._describe(piece, tokens, start / SAMPLE_RATE, reading, frames)
        finally:
            for encoder, was in zip(encoders, before):
                encoder.variable_length = was
        if tagger.model.tag_head is not None:
            reading.tag_frames = np.concatenate(frames) if frames else np.zeros((0, len(TAGS)), dtype=np.float32)
            reading.tags = {tag: tag_spans(reading.tag_frames[:, i] > 0.5) for i, tag in enumerate(TAGS)}
        return reading

    def _mel(self, audio: np.ndarray) -> torch.Tensor:
        device = next(self.model.parameters()).device
        return log_mel_spectrogram(audio, n_mels=self.model.dims.n_mels).to(device)

    def _own_length(self, audio: np.ndarray) -> torch.Tensor:
        """The spectrogram of one piece at the length this model is used to, with the encoder set to it."""
        self.model.encoder.variable_length = self.real_length
        return self._mel(audio if self.real_length else pad_or_trim(audio, N_SAMPLES))

    def _write(self, pieces: List[np.ndarray]) -> List[List[int]]:
        """Pieces from cut_points -> the tokens written for each, not yet checked for getting stuck."""
        self.model.encoder.variable_length = False
        mel = torch.stack([self._mel(pad_or_trim(p, N_SAMPLES)) for p in pieces])
        written = greedy_decode_batch(self.model, mel, self.tokenizer, allow_silence=True)
        return [[t for t in tokens if t < self.tokenizer.eot] for tokens in written]  # text only

    def _describe(self, audio: np.ndarray, tokens: List[int], offset: float, reading: Reading, frames: list) -> None:
        """Add one piece to the reading: its words, its tags, and whether text is missing."""
        span = (round(offset, 3), round(offset + len(audio) / SAMPLE_RATE, 3))
        kept = cut_if_stuck(tokens, self.tokenizer)
        if len(kept) < len(tokens):
            reading.stuck.append(span)

        n_mel = len(audio) // HOP_LENGTH  # without added silence
        words = whole_words(word_timestamps(self.model, self.tokenizer, self._own_length(audio), kept, n_mel))

        tagger = self.helper or self
        timer = self if self.model.ctc_head is not None else tagger
        features = {e: e.model.encoder(e._own_length(audio)[None]) for e in {tagger, timer}}
        tagged = tagger.model.tag_head is not None
        if tagged:
            frames.append(tag_probabilities(tagger.model, features[tagger])[0, : (n_mel + 1) // 2].cpu().numpy())
        if not words:
            if tagged:
                speech = (frames[-1][:, TAGS.index("speech")] > 0.5).sum() * SECONDS_PER_FRAME
                if speech > UNWRITTEN_SPEECH:
                    reading.unwritten.append(span)
            return
        s, aligned = self.settings, words
        if timer.model.ctc_head is not None:
            try:
                aligned = align_words(char_log_probs(timer.model.ctc_head, features[timer])[0, : n_mel // 2],
                                      " ".join(w.word for w in words))
            except ValueError:  # more letters than fit into this piece: keep the attention times
                pass
        lost = is_loop(" ".join(w.word for w in words))  # still repeats itself, in a way the cut cannot repair
        for w, t in zip(words, aligned, strict=True):
            early = (timer.settings.ctc_start, timer.settings.ctc_end)
            if t is w or t.probability == 0:  # 0: a word with digits, which align_words cannot place
                t, early = w, (s.dtw_start, s.dtw_end)
            start = min(max(offset + t.start - early[0], 0.0), reading.seconds)
            end = min(max(offset + t.end - early[1], start), reading.seconds)
            confidence = 0.0 if lost else s.confidence(w.probability)
            speech = None
            if tagged:
                # The correction can move the first word a little in front of its piece.
                in_piece = mean_tags(torch.from_numpy(frames[-1]), max(start - offset, 0.0), end - offset)
                speech = round(in_piece[TAGS.index("speech")].item(), 4)
            reading.words.append(Word(w.word, round(start, 3), round(end, 3), round(confidence, 4), speech))


# --------------------------------------------------------------------------
# Terminal
# --------------------------------------------------------------------------
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Read a whole recording with a trained voice model.")
    todo = p.add_subparsers(dest="todo", required=True)
    r = todo.add_parser("read", help="write down one recording")
    r.add_argument("recording", help="audio or video file")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--helper", default=None, help="second model, for the tags")
    r.add_argument("--out", default=None, help="save everything as JSON")
    r.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    r.add_argument("--batch-size", type=int, default=8, help="pieces at once (fewer need less memory)")
    s = todo.add_parser("settings", help=f"collect a model's measured corrections in {SETTINGS_FILE}")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--confidence", required=True, help="head.pt of train/confidence.py")
    s.add_argument("--shift", required=True, help="file of train/evaluate_timing.py --estimate-shift")
    s.add_argument("--name", default=None, help="how the model is called in the records (default: its folder)")
    a = p.parse_args(argv)

    if a.todo == "settings":
        print(json.dumps(asdict(make_settings(a.checkpoint, a.confidence, a.shift, a.name)), indent=2))
        return
    reading = VoiceExpert.load(a.checkpoint, a.device, helper=a.helper).read(a.recording, a.batch_size)
    if a.out:  # before printing, so that nothing on the screen can stop it
        out = {**reading.to_dict(), "records": [x.to_dict() for x in reading.records(Path(a.recording).stem)]}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # a Windows terminal may not know every letter
    print(reading.text)
    for tag, spans in (reading.tags or {}).items():
        print(f"{tag}: {sum(end - start for start, end in spans):.1f} of {reading.seconds:.1f} s")
    for start, end in reading.stuck:
        print(f"words are missing between {start:.0f} and {end:.0f} s: the model got stuck there")
    for start, end in reading.unwritten:
        print(f"nothing was written between {start:.0f} and {end:.0f} s, but there seems to be speech")
    if reading.doubtful:
        print(f"{len(reading.doubtful)} of {len(reading.words)} words are doubtful: nobody seems to speak there")
    if a.out:
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
