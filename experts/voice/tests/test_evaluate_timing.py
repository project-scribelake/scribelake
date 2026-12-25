"""Word boundary error: reference times, glued clips, scores and the shift rule. No downloads."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from scribelake_voice.model.timing import WordTiming
from scribelake_voice.model.whisper import ArchOptions, ModelDimensions, Whisper
from scribelake_voice.train import evaluate_timing as et
from scribelake_voice.train.data import SAMPLE_RATE, LibriSpeech
from scribelake_voice.train.evaluate import build_conditions
from scribelake_voice.train.finetune import save_checkpoint

# Shortened from the real files: same layout, tabs included.
TEXTGRID = '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0.0
xmax = 2.5
tiers? <exists>
size = 2
item []:
\titem [1]:
\t\tclass = "IntervalTier"
\t\tname = "words"
\t\txmin = 0.0
\t\txmax = 2.5
\t\tintervals: size = 6
%s
\titem [2]:
\t\tclass = "IntervalTier"
\t\tname = "phones"
\t\txmin = 0.0
\t\txmax = 2.5
\t\tintervals: size = 1
\t\t\tintervals [1]:
\t\t\t\txmin = 0.0
\t\t\t\txmax = 2.5
\t\t\t\ttext = "AH0"
'''


def textgrid(intervals) -> str:
    rows = [f'\t\t\tintervals [{k + 1}]:\n\t\t\t\txmin = {a}\n\t\t\t\txmax = {b}\n\t\t\t\ttext = "{w}"'
            for k, (w, a, b) in enumerate(intervals)]
    return TEXTGRID % "\n".join(rows)


SAMPLE = [("", 0.0, "0.040"), ("quilter", "0.040", "1.120"), ("s", "1.120", "1.200"), ("<unk>", "1.200", "1.820"),
          ("", "1.820", "2.000"), ("gospel", "2.000", "2.5")]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    """Three fake utterances (3, 4 and 5 s) in a folder called dev-clean, plus an alignment zip."""
    base = tmp_path_factory.mktemp("timing")
    root = base / "dev-clean"
    chapter = root / "1" / "2"
    chapter.mkdir(parents=True)
    rng, lines = np.random.default_rng(0), []
    with zipfile.ZipFile(base / "alignments.zip", "w") as z:
        for k in range(3):
            n = (3 + k) * SAMPLE_RATE
            sf.write(str(chapter / f"1-2-{k:04d}.flac"), 0.1 * rng.standard_normal(n), SAMPLE_RATE)
            lines.append(f"1-2-{k:04d} QUILTER'S NEW GOSPEL" if k < 2 else f"1-2-{k:04d} SOMETHING ELSE")
            z.writestr(f"dev-clean/1/2/1-2-{k:04d}.TextGrid", textgrid(SAMPLE))
    (chapter / "1-2.trans.txt").write_text("\n".join(lines))
    ds = LibriSpeech(root)
    return ds, et.load_references(base / "alignments.zip", ds), base / "alignments.zip"


# -- reference times ---------------------------------------------------------
def test_textgrid_parser_reads_only_the_words_tier():
    assert et.parse_textgrid(textgrid(SAMPLE)) == [
        ("quilter", 0.04, 1.12), ("s", 1.12, 1.2), ("<unk>", 1.2, 1.82), ("gospel", 2.0, 2.5)]


def test_transcript_words_get_their_times():
    words = et.match_transcript(et.parse_textgrid(textgrid(SAMPLE)), "QUILTER'S NEW GOSPEL")
    assert words == [et.RefWord("quilter's", 0.04, 1.2), et.RefWord("new", 1.2, 1.82, scored=False),
                     et.RefWord("gospel", 2.0, 2.5)]
    joined = et.match_transcript([("<unk>", 0, 1), ("s", 1, 2), ("bush", 2, 3), ("d", 3, 4), ("<unk>", 4, 5)],
                                 "congal's bush' d'avrigny")
    assert joined == [et.RefWord("congal's", 0, 2, scored=False), et.RefWord("bush'", 2, 3),
                      et.RefWord("d'avrigny", 3, 5, scored=False)]


def test_transcript_that_does_not_match_is_rejected():
    times = [("a", 0.0, 1.0), ("b", 1.0, 2.0)]
    assert et.match_transcript(times, "a") is None
    assert et.match_transcript(times, "a c") is None
    assert et.match_transcript(times, "a b c") is None


def test_references_come_from_the_zip(corpus):
    ds, refs, zip_path = corpus
    assert [w.scored for w in refs[0]] == [True, False, True]
    assert [w.word for w in refs[2]] == ["something", "else"]  # does not match: kept, never scored
    assert not any(w.scored for w in refs[2])


# -- clips -------------------------------------------------------------------
def test_glued_clip_shifts_the_reference_times(corpus):
    ds, refs, _ = corpus
    clip = et.glue(ds, refs, [1, 0, 1])  # 4 s, 3 s, 4 s
    assert len(clip.audio) == 11 * SAMPLE_RATE
    assert clip.text == "quilter's new gospel " * 2 + "quilter's new gospel"
    assert [w.start for w in clip.words if w.word == "gospel"] == pytest.approx([2.0, 6.0, 9.0])
    assert [w.end for w in clip.words if w.word == "gospel"] == pytest.approx([2.5, 6.5, 9.5])
    assert np.array_equal(clip.audio[4 * SAMPLE_RATE : 7 * SAMPLE_RATE], ds.audio(0))
    assert refs[0][2].start == 2.0  # the original is untouched


def test_conditions_are_deterministic_and_keep_the_times(corpus):
    ds, refs, _ = corpus
    assert et.condition_names() == ["clean", "music 10dB", "music 0dB", "noise 10dB", "noise 0dB", "long ~45s"]
    assert et.condition_names("folder")[5:7] == ["real noise 10dB", "real noise 0dB"]
    short, groups = et.pick_utterances(ds, 3, 0, seed=1)
    assert sorted(short) == [0, 1, 2] and groups == []
    clean, a, b = (list(et.make_clips(c, ds, refs, short, groups, 1, None, None))
                   for c in ("clean", "noise 0dB", "noise 0dB"))
    for x, y, z in zip(clean, a, b):
        assert np.array_equal(y.audio, z.audio) and not np.array_equal(x.audio, y.audio)
        assert x.words == y.words


def test_clips_are_the_ones_of_the_wer_table(corpus):
    ds, refs, _ = corpus
    table = build_conditions(ds, 3, 0, seed=1)
    short, groups = et.pick_utterances(ds, 3, 0, seed=1)
    for name in ("clean", "music 0dB", "noise 0dB"):
        clips = list(et.make_clips(name, ds, refs, short, groups, 1, None, None))
        assert len(clips) == 3
        for clip, (audio, text) in zip(clips, table[name]):
            assert np.array_equal(clip.audio, audio) and clip.text == text


# -- scores ------------------------------------------------------------------
def test_scores_on_known_numbers():
    s = et.boundary_scores([0.15 - 0.10, -0.02, 0.1, 0.5, 0.0])
    assert s == {"mean_ms": 134.0, "median_ms": 50.0, "within_50ms": 60.0, "within_100ms": 80.0,
                 "median_signed_ms": 50.0}


def test_errors_are_signed_and_skip_unscored_words():
    clip = et.Clip(np.zeros(1), [et.RefWord("a", 1.0, 2.0), et.RefWord("b", 2.0, 3.0, scored=False)])
    errors = et.signed_errors(clip, np.array([[1.04, 1.90], [9.0, 9.0]]))
    assert errors == pytest.approx(np.array([[0.04, -0.10]]))
    s = et.score(errors)
    assert (s["start"]["median_signed_ms"], s["end"]["median_signed_ms"], s["words"]) == (40.0, -100.0, 1)


def test_words_next_to_a_pause_are_told_apart():
    words = [et.RefWord("first", 0.40, 1.0), et.RefWord("follows", 1.05, 1.5), et.RefWord("unknown", 1.5, 2.0, False),
             et.RefWord("after", 2.06, 2.5), et.RefWord("last", 2.5, 3.0)]
    # "first" comes after silence, "unknown" is not scored, "after" follows a gap of 60 ms, silence follows "last".
    keep = et.no_pause(et.Clip(np.zeros(1), words))
    assert keep.tolist() == [[False, True], [True, True], [False, True], [True, False]]

    # Starts and ends next to a pause (here 9 s off) are left out, each on its own side.
    s = et.score(np.where(keep, 0.02, 9.0), keep)
    assert (s["start"]["mean_ms"], s["words"], s["end"]["mean_ms"], s["end_words"]) == (20.0, 2, 20.0, 3)


def test_word_pieces_are_joined_to_transcript_words():
    pieces = [WordTiming(w, [0], a, b, 1.0) for w, a, b in
              ((" at", 0.0, 0.2), (" o", 0.3, 0.4), ("'clock", 0.4, 0.8))]
    assert et.join_pieces(pieces, ["at", "o'clock"]) == [(0.0, 0.2), (0.3, 0.8)]
    with pytest.raises(ValueError, match="do not add up"):
        et.join_pieces(pieces, ["at", "oh"])


# -- shift --------------------------------------------------------------------
def test_shift_is_the_median_signed_error():
    errors = np.array([[0.02, -0.10], [0.04, -0.08], [0.90, -0.06]])
    assert et.estimate_shift(errors, "dev-clean") == {"start": 0.04, "end": -0.08}


def test_shift_is_refused_on_test_clean(tmp_path):
    with pytest.raises(SystemExit, match="dev-clean"):
        et.estimate_shift(np.zeros((3, 2)), "test-clean")
    root = tmp_path / "test-clean"
    root.mkdir()
    with pytest.raises(SystemExit, match="dev-clean"):
        et.main(["--root", str(root), "--estimate-shift", str(tmp_path / "s.json")])
    assert not (tmp_path / "s.json").exists()


KEY = {"sha256": "abc", "step": 1000, "short_mode": "variable"}


def test_shift_file_must_fit_the_run(tmp_path):
    path = tmp_path / "s.json"
    good = {"estimated_on": "dev-clean", "models": {"E": KEY, "base.en": {**KEY, "sha256": "def"}},
            "shift": {"CTC E": {"start": 0.01, "end": -0.05}}, "utterances": ["1-2-0001", "1-2-0002"]}
    path.write_text(json.dumps(good))
    assert et.load_shift(path, {"E": KEY}, ["1-2-0003"]) == good["shift"]
    with pytest.raises(SystemExit, match="1 of the utterances scored now, for example 1-2-0002"):
        et.load_shift(path, {"E": KEY}, ["1-2-0002", "1-2-0003"])
    # Same folder name, but trained on, another file, or read in another way.
    for change in ({"step": 2000}, {"sha256": "xyz"}, {"short_mode": "pad"}):
        with pytest.raises(SystemExit, match="not estimated for this E"):
            et.load_shift(path, {"E": {**KEY, **change}}, [])
    with pytest.raises(SystemExit, match="not estimated for this F"):
        et.load_shift(path, {"F": KEY}, [])
    path.write_text(json.dumps({**good, "estimated_on": "test-clean"}))
    with pytest.raises(SystemExit, match="not estimated on dev-clean"):
        et.load_shift(path, {"E": KEY}, [])


def test_estimation_clips_come_after_the_scored_ones(corpus):
    ds = corpus[0]
    scored, _ = et.pick_utterances(ds, 2, 0, seed=1)
    others, _ = et.pick_utterances(ds, 2, 0, seed=1, skip=2)
    assert len(scored) == 2 and sorted(scored + others) == [0, 1, 2]


# -- models and whole runs -------------------------------------------------------
def tiny_model(path, meta=None, **options):
    """As many decoder layers and heads as base.en (DTW needs them), but very small."""
    torch.manual_seed(0)
    model = Whisper(ModelDimensions(80, 1500, 32, 8, 1, 51864, 448, 32, 8, 6), ArchOptions(**options))
    torch.nn.init.normal_(model.decoder.positional_embedding, std=0.02)
    save_checkpoint(model, path, meta)
    return str(path)


def test_short_clip_mode_follows_the_training(tmp_path):
    for meta, mode in (({"length_mode": "variable", "step": 7}, "variable"), ({"length_mode": "fixed30"}, "pad"),
                       (None, "pad")):
        path = tiny_model(tmp_path / "m.pt", meta)
        key = et.model_key(path, "auto")
        assert (key["short_mode"], key["step"]) == (mode, (meta or {}).get("step"))
        assert et.model_key(path, "pad")["short_mode"] == "pad"
    changed = tiny_model(tmp_path / "other.pt", ctc_head=True)
    assert et.model_key(changed, "auto")["sha256"] != key["sha256"]


@pytest.fixture
def run(corpus, tmp_path, monkeypatch):
    """run(*flags) scores 1 of the 3 utterances with base.en (padded) and E (real length)."""
    ds, _, zip_path = corpus
    base = tiny_model(tmp_path / "base.pt")
    tiny_model(tmp_path / "E" / "model.pt", {"length_mode": "variable", "step": 4}, ctc_head=True)

    def go(*flags, seed="1"):
        out = tmp_path / "out.json"
        results = et.main(["--base", base, "--checkpoint", str(tmp_path / "E" / "model.pt"), "--root", str(ds.root),
                           "--alignments", str(zip_path), "--n", "1", "--device", "cpu", "--out", str(out),
                           "--seed", seed, *flags])
        saved = json.loads(out.read_text())
        assert saved["results"] == results
        return saved

    return go


def test_whole_script(run, corpus, tmp_path):
    shift = str(tmp_path / "shift.json")
    first = run("--estimate-shift", shift)["results"]
    assert list(first) == ["clean"]
    assert {"DTW base.en", "DTW E", "CTC E", "CTC E, no pause"} <= set(first["clean"])
    again = run("--shift", shift)
    assert again["utterances"] != json.loads(Path(shift).read_text())["utterances"]
    assert {"CTC E (shifted)", "CTC E (shifted), no pause"} <= set(again["results"]["noise 0dB"])

    # Another order puts the estimation clip among the scored ones: refused.
    used = json.loads(Path(shift).read_text())["utterances"]
    ds = corpus[0]
    seed = next(s for s in range(50) if [ds.paths[i].stem for i in et.pick_utterances(ds, 1, 0, s)[0]] == used)
    with pytest.raises(SystemExit, match="utterances scored now"):
        run("--shift", shift, seed=str(seed))

    # Trained on in the same folder, or read in another way: refused.
    with pytest.raises(SystemExit, match="not estimated for this E"):
        run("--shift", shift, "--short-mode", "pad")
    tiny_model(tmp_path / "E" / "model.pt", {"length_mode": "variable", "step": 8}, ctc_head=True)
    with pytest.raises(SystemExit, match="not estimated for this E"):
        run("--shift", shift)


def test_shift_is_removed_from_short_clips_only(run, tmp_path, monkeypatch):
    """A method that is always 30 ms late and ends 40 ms early: exact after the shift."""
    modes = {}

    def fake(method, model, tok, clip, variable, device):
        modes[method, model.ctc_head is not None, len(clip.words) > 3] = variable
        return np.array([(w.start + 0.03, w.end - 0.04) for w in clip.words])

    real = et.pick_utterances
    monkeypatch.setattr(et, "time_words", fake)
    monkeypatch.setattr(et, "pick_utterances", lambda *a, **k: (real(*a, **k)[0], [[0, 1]]))  # one long clip
    shift = str(tmp_path / "shift.json")
    run("--estimate-shift", shift)
    assert json.loads(Path(shift).read_text())["shift"]["CTC E"] == {"start": 0.03, "end": -0.04}
    results = run("--shift", shift)["results"]
    for condition in ("clean", "music 0dB"):
        assert results[condition]["CTC E"]["start"]["median_ms"] == 30
        assert results[condition]["CTC E (shifted)"]["start"]["mean_ms"] == 0
        assert results[condition]["CTC E (shifted)"]["end"]["mean_ms"] == 0
    assert results["long ~45s"]["CTC E"]["words"] == 4
    assert not any("shifted" in row for row in results["long ~45s"])
    # base.en padded, E at real length, long clips always at real length: (method, is E, is long)
    assert modes == {("DTW", False, False): False, ("DTW", True, False): True, ("CTC", True, False): True,
                     ("DTW", False, True): True, ("DTW", True, True): True, ("CTC", True, True): True}
