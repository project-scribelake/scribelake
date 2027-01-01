"""Reading a whole recording. Mostly a tiny random model whose written tokens we choose ourselves."""

import gc
import json
import weakref
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from scribelake_voice import transcribe
from scribelake_voice.audio import load_audio
from scribelake_voice.model.heads import ConfidenceHead, save_head
from scribelake_voice.model.mel import N_SAMPLES, log_mel_spectrogram
from scribelake_voice.model.timing import WordTiming, word_timestamps
from scribelake_voice.model.tokenizer import get_tokenizer
from scribelake_voice.model.whisper import ArchOptions, ModelDimensions, Whisper
from scribelake_voice.transcribe import (
    Reading, Settings, VoiceExpert, cut_points, fingerprint, load_settings, main, make_settings, tag_spans, whole_words,
)

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "weights" / "base.en.pt"
SPEECH = ROOT / "data" / "samples" / "speech.wav"
real = pytest.mark.skipif(not (WEIGHTS.exists() and SPEECH.exists()), reason="base.en weights or speech.wav missing")

TINY = ModelDimensions(n_mels=80, n_audio_ctx=1500, n_audio_state=32, n_audio_head=2, n_audio_layer=1,
                       n_vocab=51864, n_text_ctx=448, n_text_state=32, n_text_head=8, n_text_layer=6)
SECOND = 16000


def tiny(ctc=True, tags=True, seed=0):
    torch.manual_seed(seed)
    model = Whisper(TINY, ArchOptions(ctc_head=ctc, tag_head=tags)).eval()
    torch.nn.init.normal_(model.decoder.positional_embedding, std=0.5)
    return model


def writes(texts, monkeypatch):
    """From now on every model "writes" texts[i] for the i-th piece."""
    tok, left = get_tokenizer(), list(texts)
    monkeypatch.setattr(VoiceExpert, "_write", lambda self, pieces: [tok.encode(left.pop(0)) for _ in pieces])


def expert(texts, monkeypatch, settings=Settings(), ctc=True, tags=True, real_length=True):
    writes(texts, monkeypatch)
    return VoiceExpert(tiny(ctc, tags), get_tokenizer(), settings, real_length, name="tiny")


def noise(seconds):
    return (0.05 * np.random.default_rng(0).standard_normal(int(seconds * SECOND))).astype(np.float32)


def with_pauses(seconds, *pauses):
    audio = noise(seconds)
    for at in pauses:
        audio[int(at * SECOND) : int((at + 0.4) * SECOND)] *= 0.01
    return audio


# -- small steps -------------------------------------------------------------
def test_long_recordings_are_cut_in_pauses():
    # The pause at 10 s is too early to use, 27 is in the last 10 s of the first piece, 31 is too late for it.
    points = cut_points(with_pauses(80, 10, 27, 31, 50))
    assert points[0] == 0 and points[-1] == 80 * SECOND
    assert 27 <= points[1] / SECOND <= 27.4 and 50 <= points[2] / SECOND <= 50.4
    assert all(p % 320 == 0 for p in points)  # whole 20 ms frames


def test_a_pause_too_late_for_29_s_is_not_used():
    assert np.diff(cut_points(with_pauses(40, 29.3))).max() <= 29 * SECOND


def test_a_short_dip_is_not_a_pause():
    audio = with_pauses(40, 27)
    audio[24 * SECOND : 24 * SECOND + 320] = 0  # 20 ms of full silence, for example inside a word
    assert 27 <= cut_points(audio)[1] / SECOND <= 27.4


@pytest.mark.parametrize("seconds", [0, 0.01, 28.99, 29, 29.01, 30, 61.234])
def test_every_sample_is_in_one_piece_of_at_most_29_s(seconds):
    """Not 30: a full piece without silence at its end can make run G write nothing."""
    audio = noise(seconds)
    points = cut_points(audio)
    sizes = np.diff(points)
    assert points[0] == 0 and points[-1] == len(audio) and sizes.max() <= 29 * SECOND
    assert len(points) == 2 or sizes[:-1].min() >= 19 * SECOND  # no needlessly small pieces
    assert (len(points) == 2) == (len(audio) <= 29 * SECOND)


def test_word_pieces_become_whole_words():
    pieces = [WordTiming(" five", [1], 0.0, 0.3, 0.9), WordTiming(" o", [2], 0.3, 0.4, 0.8),
              WordTiming("'clock", [3, 4, 5], 0.4, 0.9, 0.4), WordTiming(" tea", [6], 1.0, 1.2, 0.7)]
    words = whole_words(pieces)
    assert [w.word for w in words] == ["five", "o'clock", "tea"]
    assert (words[1].start, words[1].end, words[1].tokens) == (0.3, 0.9, [2, 3, 4, 5])
    assert words[1].probability == pytest.approx((0.8 + 3 * 0.4) / 4)  # the mean over its four tokens


def test_a_piece_with_a_space_inside_belongs_to_both_words():
    words = whole_words([WordTiming(' " hello', [1, 2], 0.0, 0.5, 0.6)])
    assert [(w.word, w.probability) for w in words] == [('"', 0.6), ("hello", 0.6)]
    assert whole_words([]) == []


def test_tag_spans_without_flicker():
    on = np.zeros(200, dtype=bool)
    on[10:60] = on[70:100] = True  # a gap of 0.2 s is closed
    on[130:140] = True  # 0.2 s on its own is dropped
    on[160:200] = True  # runs to the end
    assert tag_spans(on) == [(0.2, 2.0), (3.2, 4.0)]
    assert tag_spans(on, shortest=0.02) == [(0.2, 1.2), (1.4, 2.0), (2.6, 2.8), (3.2, 4.0)]
    assert tag_spans(np.zeros(50, dtype=bool)) == [] == tag_spans(np.zeros(0, dtype=bool))


# -- the measured numbers ----------------------------------------------------
def test_confidence_correction():
    assert Settings().confidence(0.8) == pytest.approx(0.8)
    assert Settings(confidence_scale=2.0).confidence(0.8) == pytest.approx(16 / 17)  # odds 4 -> 4^2
    assert Settings(confidence_shift=-1.0).confidence(0.8) < 0.8
    assert 0.0 <= Settings().confidence(0.0) < 1e-6 and 1 - 1e-6 < Settings().confidence(1.0) <= 1.0


@pytest.fixture
def measured(tmp_path):
    """A model file, and what the two training scripts write about it."""
    checkpoint = tmp_path / "G" / "model.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"weights")
    sha = fingerprint(checkpoint)
    save_head(ConfidenceHead(n_state=4), tmp_path / "head.pt",
              {"checkpoint": sha, "baseline": {"temperature": 1.2, "scale": 0.9, "shift": -0.4}})
    shift = {"models": {"base.en": {"sha256": "other"}, "G4000": {"sha256": sha}},
             "shift": {"DTW base.en": {"start": 9.0, "end": 9.0}, "DTW G4000": {"start": -0.1, "end": -0.09},
                       "CTC G4000": {"start": 0.03, "end": -0.04}}}
    (tmp_path / "shift.json").write_text(json.dumps(shift))
    return checkpoint, tmp_path / "head.pt", tmp_path / "shift.json"


def test_settings_are_collected_and_found_again(measured):
    made = make_settings(*measured)
    assert made == Settings(fingerprint(measured[0]), "scribelake-voice-G", 0.9, -0.4, 0.03, -0.04, -0.1, -0.09)
    assert load_settings(measured[0]) == made
    assert make_settings(*measured, name="voice-1") == replace(made, name="voice-1") == load_settings(measured[0])


def test_numbers_of_another_model_are_refused(measured):
    checkpoint, head, shift = measured
    make_settings(*measured)
    checkpoint.write_bytes(b"trained again")
    with pytest.raises(ValueError, match="another model file"):
        load_settings(checkpoint)
    with pytest.raises(ValueError, match="head.pt was fitted on another"):
        make_settings(checkpoint, head, shift)
    save_head(ConfidenceHead(n_state=4), head, {"checkpoint": fingerprint(checkpoint), "baseline": {}})
    with pytest.raises(ValueError, match="shift.json was measured on another"):
        make_settings(checkpoint, head, shift)


def test_without_settings_nothing_is_corrected(tmp_path):
    with pytest.warns(UserWarning, match="not corrected"):
        assert load_settings(tmp_path / "model.pt") == Settings()


@pytest.mark.parametrize("length_mode", ["variable", "fixed30"])
def test_load_takes_everything_from_the_model_folder(length_mode, tmp_path, monkeypatch):
    path, model = tmp_path / "model.pt", tiny()
    torch.save({"dims": asdict(TINY), "model_state_dict": model.state_dict(),
                "meta": {"length_mode": length_mode, "arch": asdict(model.arch)}}, path)
    settings = Settings(fingerprint(path), "voice-1", confidence_shift=30.0, ctc_start=-9.0, ctc_end=-9.0)
    (tmp_path / "voice.json").write_text(json.dumps(asdict(settings)))
    writes([" hello there"], monkeypatch)
    e = VoiceExpert.load(path, device="cpu")
    assert e.settings == settings and e.name == "voice-1" and e.real_length is (length_mode == "variable")
    assert VoiceExpert.load(path, device="cpu", name="mine").name == "mine"
    words = e.read(noise(3)).words
    assert {w.start for w in words} == {3.0} and all(w.confidence > 0.9 for w in words)  # corrected


# -- reading -----------------------------------------------------------------
def test_times_and_tags_run_over_the_whole_recording(monkeypatch):
    texts = [" hello there", "", " good bye"]
    reading = expert(texts, monkeypatch).read(with_pauses(65, 28, 55), batch_size=2)
    assert reading.text == "hello there good bye" and reading.seconds == 65.0
    first, last = reading.words[:2], reading.words[2:]
    assert all(0 <= w.start <= w.end <= 28.4 for w in first)
    assert all(55 <= w.start <= w.end <= 65 for w in last)  # the third piece starts in the pause at 55 s
    assert reading.tag_frames.shape == (65 * 50, 3)  # 20 ms each, no added silence
    assert list(reading.tags) == ["speech", "music", "noise"] and reading.stuck == []


def test_a_later_piece_is_read_as_if_it_were_alone(monkeypatch):
    """Only the times move, starts and ends alike."""
    audio, settings = with_pauses(40, 25), Settings(ctc_start=0.03, ctc_end=-0.04)
    cut = cut_points(audio)[1]
    alone = expert([" good bye"], monkeypatch, settings).read(audio[cut:]).words
    later = expert(["", " good bye"], monkeypatch, settings).read(audio).words
    for a, b in zip(alone[1:], later[1:], strict=True):  # the first start may be held at 0 when alone
        assert (b.start, b.end) == pytest.approx((a.start + cut / SECOND, a.end + cut / SECOND), abs=2e-3)
        assert b.end > b.start and b.confidence == a.confidence


def test_a_video_starts_at_its_first_picture(monkeypatch):
    """Sound can start later: the file must be read with that time kept."""
    seen = {}
    monkeypatch.setattr(transcribe, "load_audio", lambda path, **o: (seen.update(o, path=path), noise(2))[1])
    assert expert([" hello"], monkeypatch).read("clip.mp4").text == "hello"
    assert seen == {"path": "clip.mp4", "from_start": True}


def test_corrections_move_the_times_and_stay_inside_the_recording(monkeypatch):
    text, audio = [" hello there you"], noise(3)
    plain = expert(text, monkeypatch).read(audio).words
    moved = expert(text, monkeypatch, Settings(ctc_start=0.03, ctc_end=-0.04)).read(audio).words
    for a, b in zip(plain, moved):
        assert b.start == pytest.approx(max(a.start - 0.03, 0), abs=1e-6)  # was late, so earlier now
        assert b.end == pytest.approx(min(a.end + 0.04, 3.0), abs=1e-6)
    far = expert(text, monkeypatch, Settings(ctc_start=9.0, ctc_end=-9.0)).read(audio).words
    assert {(w.start, w.end) for w in far} == {(0.0, 3.0)}
    crossed = expert(text, monkeypatch, Settings(ctc_end=9.0)).read(audio).words
    assert all(w.end == w.start for w in crossed)  # never ends before it starts


def test_attention_times_have_their_own_correction(monkeypatch):
    text, audio = [" hello there"], noise(3)
    settings = Settings(ctc_start=5.0, ctc_end=5.0, dtw_start=-0.1, dtw_end=-0.09)
    plain = expert(text, monkeypatch, ctc=False).read(audio).words
    moved = expert(text, monkeypatch, settings, ctc=False).read(audio).words
    assert [w.start for w in moved] == pytest.approx([min(w.start + 0.1, 3.0) for w in plain], abs=1e-6)
    assert [w.end for w in moved] == pytest.approx([min(w.end + 0.09, 3.0) for w in plain], abs=1e-6)


def test_more_letters_than_fit_fall_back_to_attention_times(monkeypatch):
    text, audio = [" " + "hello there you " * 2], noise(0.4)  # 32 letters, 20 frames
    plain = expert(text, monkeypatch).read(audio).words
    settings = Settings(ctc_start=-9.0, ctc_end=-9.0, dtw_start=-0.02)  # the first two would push every word to the end
    words = expert(text, monkeypatch, settings).read(audio).words
    assert len(words) == 6 and words[0].start == pytest.approx(plain[0].start + 0.02)


@pytest.mark.parametrize("real_length", [True, False])
def test_confidence_is_whispers_probability_and_silence_is_not_searched(real_length, monkeypatch):
    """real_length=False: the model needs 30 s, but words must not be placed in the added silence."""
    e, audio, seen = expert([" hello there"], monkeypatch, real_length=real_length), noise(4), []
    align = transcribe.align_words
    monkeypatch.setattr(transcribe, "align_words", lambda x, text: (seen.append(len(x)), align(x, text))[1])
    words = e.read(audio).words
    assert seen == [200]  # 4 s of 20 ms frames
    e.model.encoder.variable_length = real_length
    mel = log_mel_spectrogram(audio if real_length else np.pad(audio, (0, N_SAMPLES - len(audio))))
    own = word_timestamps(e.model, e.tokenizer, mel, e.tokenizer.encode(" hello there"), 400)
    assert [w.confidence for w in words] == [round(w.probability, 4) for w in own]


def test_a_tag_is_on_above_one_half(monkeypatch):
    e = expert([""], monkeypatch)
    torch.nn.init.zeros_(e.model.tag_head.weight)
    e.model.tag_head.bias.data = torch.tensor([-0.5, 0.5, -3.0])  # 0.38, 0.62 and 0.05
    assert e.read(noise(4)).tags == {"speech": [], "music": [(0.0, 4.0)], "noise": []}


def test_the_model_may_stay_silent_and_only_text_is_kept(monkeypatch):
    """OpenAI's rule, which forces at least one token, must be off."""
    seen, tok = {}, get_tokenizer()

    def spy(model, mel, tokenizer, **options):
        seen.update(options, shape=tuple(mel.shape), real_length=model.encoder.variable_length)
        return [tok.encode(" hello") + [tok.timestamp_begin + 5], []]

    monkeypatch.setattr(transcribe, "greedy_decode_batch", spy)
    reading = VoiceExpert(tiny(), tok, real_length=True).read(with_pauses(40, 25))
    assert reading.text == "hello"
    assert seen == {"allow_silence": True, "shape": (2, 80, 3000), "real_length": False}  # padded to 30 s, as scored


def test_stuck_text_is_cut_and_reported(monkeypatch):
    loop = " he went to the west of" + " the west of" * 60
    reading = expert([" hello there", loop], monkeypatch).read(with_pauses(45, 25))
    assert reading.text == "hello there he went to the west of"
    (start, end), = reading.stuck
    assert 25 <= start <= 25.4 and end == 45.0


@pytest.mark.parametrize("speech_seconds, reported", [(0.9, False), (1.1, True)])
def test_speech_without_text_is_reported(speech_seconds, reported, monkeypatch):
    def tags(model, features):  # speech at the start of every piece
        out = torch.zeros(1, features.shape[1], 3)
        out[:, : round(speech_seconds * 50), 0] = 1.0
        return out

    monkeypatch.setattr(transcribe, "tag_probabilities", tags)
    audio = with_pauses(45, 25)
    reading = expert([" hello there", ""], monkeypatch).read(audio)
    second = (cut_points(audio)[1] / SECOND, 45.0)
    assert reading.unwritten == ([second] if reported else []) == reading.to_dict()["unwritten"]
    assert expert(["", ""], monkeypatch, tags=False).read(audio).unwritten == []  # nobody can tell


def test_text_that_still_repeats_gets_no_confidence(monkeypatch):
    """A whole passage that comes back with something in between: the cut cannot repair that."""
    passage = " they were induced to confess that one summer's night the same she had mentioned"
    text = "".join(passage + f" {w}" for w in ("one", "two", "three", "four", "five", "six"))
    sure = Settings(confidence_shift=30.0)  # the random model is never sure of anything by itself
    words = expert([" hello there", text], monkeypatch, sure).read(with_pauses(45, 25)).words
    assert all(w.confidence > 0.9 for w in words[:2]) and {w.confidence for w in words[2:]} == {0.0}


def test_model_without_the_added_layers(monkeypatch):
    reading = expert([" hello"], monkeypatch, ctc=False, tags=False).read(noise(2))
    assert reading.text == "hello" and reading.tags is None and reading.tag_frames is None


def test_records_and_json(monkeypatch):
    reading = expert([" hello there"], monkeypatch).read(noise(2))
    records = reading.records("video7")
    assert [(r.video_id, r.modality, r.type, r.text_or_match, r.model) for r in records] == [
        ("video7", "voice", "word", w, "tiny") for w in ("hello", "there")]
    assert [r.confidence for r in records] == [w.confidence for w in reading.words]
    saved = json.loads(json.dumps(reading.to_dict()))
    assert saved["text"] == "hello there"
    assert set(saved["words"][0]) == {"text", "start", "end", "confidence", "speech"}


def test_the_terminal_says_where_text_is_missing(monkeypatch, capsys):
    class Fake:
        read = staticmethod(lambda recording, batch_size: Reading(90.0, "tiny", stuck=[(0.0, 28.0)], unwritten=[(56.0, 84.0)]))

    monkeypatch.setattr(VoiceExpert, "load", lambda checkpoint, device, helper: Fake())
    main(["read", "clip.mp4", "--checkpoint", "model.pt"])
    printed = capsys.readouterr().out
    assert "words are missing between 0 and 28 s" in printed and "nothing was written between 56 and 84 s" in printed


# -- words where nobody speaks, and two models together ----------------------
def speech_until(seconds):
    """A speech tag that is on for the first seconds of every piece."""
    def tags(model, features):
        on = torch.zeros(1, features.shape[1], 3)
        on[:, : round(seconds * 50), 0] = 1.0
        return on
    return tags


def test_words_without_speech_are_marked_and_stay_in_the_text(monkeypatch):
    monkeypatch.setattr(transcribe, "tag_probabilities", speech_until(2))
    times = [WordTiming("a", [1], 0.0, 0.5, 1), WordTiming("b", [], 1.9, 2.1, 1), WordTiming("c", [], 1.98, 2.3, 1),
             WordTiming("d", [], 3.0, 3.0, 1)]
    monkeypatch.setattr(transcribe, "align_words", lambda x, text: times)
    # The correction moves the first word of the second piece to 0.1 s before that piece.
    reading = expert(["", " a b c d"], monkeypatch, Settings(ctc_start=0.1)).read(with_pauses(40, 25))
    assert reading.text == "a b c d" and [w.text for w in reading.doubtful] == ["c", "d"]
    assert [w.speech for w in reading.words] == pytest.approx([1.0, 10 / 15, 6 / 21, 0.0], abs=1e-3)
    unknown = expert([" hello"], monkeypatch, ctc=False, tags=False).read(noise(2))
    assert unknown.words[0].speech is None and unknown.doubtful == []


@pytest.mark.parametrize("writer_length, helper_length", [(True, True), (False, True), (True, False)])
@pytest.mark.parametrize("own_heads", [True, False])
def test_one_model_writes_and_the_other_gives_the_tags(own_heads, writer_length, helper_length, monkeypatch):
    """Each part must be exactly what the model it comes from gives when it reads alone."""
    texts, audio = [" hello there", " good bye"], with_pauses(40, 25)
    mine = Settings(confidence_scale=0.5, confidence_shift=0.3, ctc_start=0.01, ctc_end=0.02)
    its = Settings(confidence_scale=7.0, confidence_shift=7.0, ctc_start=0.03, ctc_end=-0.04)
    writer, helper = tiny(own_heads, own_heads), tiny(seed=1)
    tok = get_tokenizer()

    def read(*a, **k):
        writes(texts, monkeypatch)
        return VoiceExpert(*a, **k).read(audio)

    alone = read(writer, tok, mine, writer_length)
    listener = read(helper, tok, its, helper_length)
    both = read(writer, tok, mine, writer_length, helper=VoiceExpert(helper, tok, its, helper_length))
    assert both.text == alone.text == "hello there good bye"
    assert [w.confidence for w in both.words] == [w.confidence for w in alone.words]
    assert [w.confidence for w in both.words] != [w.confidence for w in listener.words]
    timer, other = (alone, listener) if own_heads else (listener, alone)  # the writer times its words if it can
    assert [(w.start, w.end) for w in both.words] == [(w.start, w.end) for w in timer.words]
    assert [(w.start, w.end) for w in both.words] != [(w.start, w.end) for w in other.words]
    assert np.array_equal(both.tag_frames, listener.tag_frames) and both.tags == listener.tags
    assert writer.encoder.variable_length is helper.encoder.variable_length is False  # both as they were


def test_with_a_helper_attention_times_still_come_from_the_writer(monkeypatch):
    audio, texts = noise(0.4), [" " + "hello there you " * 2]  # more letters than frames
    mine, its = Settings(dtw_start=-0.02), Settings(dtw_start=5.0, ctc_start=5.0)
    alone = expert(texts, monkeypatch, mine, ctc=False, tags=False).read(audio)
    writes(texts, monkeypatch)
    helper = VoiceExpert(tiny(seed=1), get_tokenizer(), its, True)
    both = VoiceExpert(tiny(ctc=False, tags=False), get_tokenizer(), mine, True, helper=helper).read(audio)
    assert [(w.start, w.end) for w in both.words] == [(w.start, w.end) for w in alone.words]


def test_a_helper_needs_the_tag_layer():
    with pytest.raises(ValueError, match="needs a tag head"):
        VoiceExpert(tiny(), get_tokenizer(), helper=VoiceExpert(tiny(tags=False), get_tokenizer()))


def test_the_helper_hears_speech_that_the_writer_left_out(monkeypatch):
    """Both models have a tag head. Only the helper's counts."""
    writer, helper = tiny(), tiny(seed=1)
    for model, speech in ((writer, -9.0), (helper, 9.0)):
        torch.nn.init.zeros_(model.tag_head.weight)
        model.tag_head.bias.data = torch.tensor([speech, -9.0, -9.0])
    writes([""], monkeypatch)
    e = VoiceExpert(writer, get_tokenizer(), real_length=True, helper=VoiceExpert(helper, get_tokenizer()))
    reading = e.read(noise(3))
    assert reading.unwritten == [(0.0, 3.0)] and reading.tags["speech"] == [(0.0, 3.0)]


def test_words_with_digits_get_attention_times(monkeypatch):
    """The CTC head knows only letters: "1969." would get all the time up to the end of the piece."""
    audio, settings = noise(20), Settings(ctc_start=5.0, ctc_end=5.0, dtw_start=-0.1)
    text = [" it was in 1969."]
    same_model = expert(text, monkeypatch, Settings(dtw_start=-0.1))
    same_model.model.ctc_head = None
    attention = same_model.read(audio).words
    words = expert(text, monkeypatch, settings).read(audio).words
    assert (words[3].start, words[3].end) == (attention[3].start, attention[3].end)
    assert [(w.start, w.end) for w in words[:3]] != [(w.start, w.end) for w in attention[:3]]


def test_an_expert_leaves_the_memory_at_once():
    """Models are large: nothing may keep one until Python cleans up by itself."""
    e = VoiceExpert(tiny(), get_tokenizer())
    gone = weakref.ref(e.model)
    gc.disable()
    try:
        del e
        assert gone() is None
    finally:
        gc.enable()


def test_load_takes_each_model_with_its_own_numbers(tmp_path, monkeypatch):
    models = {"writer": tiny(ctc=False, tags=False), "helper": tiny(seed=1)}
    paths = {}
    for i, name in enumerate(models):
        paths[name] = tmp_path / name / "model.pt"
        paths[name].parent.mkdir()
        torch.save({"meta": {"length_mode": "variable"}, "name": name}, paths[name])
        numbers = Settings(fingerprint(paths[name]), name, ctc_start=float(i))
        (paths[name].parent / "voice.json").write_text(json.dumps(asdict(numbers)))
    monkeypatch.setattr(transcribe, "load_whisper", lambda path, device: models[Path(path).parent.name])
    e = VoiceExpert.load(paths["writer"], device="cpu", helper=paths["helper"])
    assert e.model is models["writer"] and e.helper.model is models["helper"] and e.name == "writer + helper"
    assert (e.settings.ctc_start, e.helper.settings.ctc_start) == (0.0, 1.0)
    assert VoiceExpert.load(paths["writer"], device="cpu", name="mine", helper=paths["helper"]).name == "mine"
    alone = VoiceExpert.load(paths["writer"], device="cpu")
    assert alone.helper is None and alone.name == "writer"


def test_the_terminal_passes_the_helper_on_and_counts_doubtful_words(monkeypatch, capsys):
    seen, words = [], [transcribe.Word("la", 0.0, 0.5, 0.9, 0.1), transcribe.Word("yes", 1.0, 1.5, 0.9, 0.8)]

    class Fake:
        read = staticmethod(lambda recording, batch_size: Reading(2.0, "tiny", words))

    monkeypatch.setattr(VoiceExpert, "load", lambda checkpoint, device, helper: (seen.append((checkpoint, helper)), Fake())[1])
    main(["read", "clip.mp4", "--checkpoint", "a.pt", "--helper", "b.pt"])
    assert seen == [("a.pt", "b.pt")] and "1 of 2 words are doubtful" in capsys.readouterr().out


def test_empty_and_very_short_audio(monkeypatch):
    for samples in (0, 1599):
        reading = expert([], monkeypatch).read(np.zeros(samples, dtype=np.float32))
        assert reading.words == [] and reading.tag_frames.shape == (0, 3)



@pytest.mark.parametrize("audio", [np.zeros(SECOND, dtype=np.int16), np.zeros((2, SECOND), dtype=np.float32)])
def test_wrong_audio_is_refused(audio, monkeypatch):
    with pytest.raises(ValueError, match="mono waveform"):
        expert([], monkeypatch).read(audio)


def test_batch_size_must_make_sense(monkeypatch):
    for size in (0, -1):
        with pytest.raises(ValueError, match="batch_size"):
            expert([], monkeypatch).read(noise(2), batch_size=size)


def test_the_model_is_left_as_it_was(monkeypatch):
    e = expert([" hello", None], monkeypatch)
    e.read(noise(2))
    assert e.model.encoder.variable_length is False
    with pytest.raises(TypeError):
        e.read(noise(2))  # fails while writing
    assert e.model.encoder.variable_length is False


# -- with real weights -------------------------------------------------------
@real
def test_reads_real_speech_also_from_the_terminal(tmp_path, capsys):
    speech = load_audio(SPEECH)
    audio = np.concatenate([speech] * 5)  # 40 s
    with pytest.warns(UserWarning, match="not corrected"):
        e = VoiceExpert.load(WEIGHTS, device="cpu")
    assert e.name == "base.en"
    reading = e.read(audio)
    starts = [w.start for w in reading.words]
    assert starts == sorted(starts) and reading.words[-1].end <= reading.seconds
    # "fox" is said at the same moment of the first and the fifth repeat, which is in the second piece.
    fox = [w.start for w in reading.words if w.text == "fox"]
    assert fox[-1] - fox[0] == pytest.approx(4 * len(speech) / SECOND, abs=0.1)

    with pytest.warns(UserWarning):
        main(["read", str(SPEECH), "--checkpoint", str(WEIGHTS), "--device", "cpu", "--out", str(tmp_path / "x" / "o.json")])
    saved = json.loads((tmp_path / "x" / "o.json").read_text(encoding="utf-8"))
    assert "quick brown fox" in saved["text"] and saved["text"] in capsys.readouterr().out
    assert saved["records"][0]["video_id"] == "speech" and len(saved["records"]) == len(saved["words"])
