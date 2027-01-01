"""Training kit (train/): damage labels, losses, data, tiny CPU training runs, resume, parity.

All tests use small random models and synthetic cached chunks (no MediaPipe, no weights);
the two tests that need the real checkpoint or GRID video are skipped without them.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from scribelake_lips.model.model import VSRModel
from scribelake_lips.train.damage_online import (BOX_MASK, MOUTH_BOX, DamageConfig, block_mask, blob_mask,
                                                 damage_clip, drop_pattern, visible_fraction)
from scribelake_lips.train.data import DamagedChunks, collate, is_val, teacher_targets
from scribelake_lips.train.loop import (build_student, load_config, plain_trainable, student_forward, train)
from scribelake_lips.train.losses import enc_cos, enc_mse, topk_kl, total_loss, vis_bce

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "data" / "weights" / "vsr_trlrs2lrs3vox2avsp_base.pth"
GRID = ROOT / "data" / "grid" / "s14"
SMALL = dict(encoder_blocks=2, decoder_blocks=1)


def _crops(t=20, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(60, 200, size=(t, 96, 96, 3), dtype=np.uint8)


# --------------------------------------------------------------------------- damage

def test_mouth_box_is_inside_the_model_crop():
    x0, y0, x1, y1 = MOUTH_BOX
    assert 4 <= x0 < x1 <= 92 and 4 <= y0 < y1 <= 92      # inside the 88x88 centre crop
    assert 40 < x1 - x0 < 50                              # mean-face mouth width is 45.03 px


def test_block_and_blob_cover_the_asked_share():
    for f in (0.25, 0.5, 0.75, 1.0):
        assert abs((1 - visible_fraction(block_mask(f, "left"))) - f) < 0.06
    rng = np.random.default_rng(0)
    for f in (0.25, 0.5, 0.75):
        assert abs((1 - visible_fraction(blob_mask(f, rng))) - f) < 0.1


def test_drop_pattern_never_drops_first_frame_and_bursts_are_runs():
    rng = np.random.default_rng(0)
    g = drop_pattern(100, 0.3, True, (5, 5), rng)
    assert not g[0] and 25 <= g.sum() <= 40
    g2 = drop_pattern(100, 0.2, False, (5, 5), rng)
    assert not g2[0] and g2.sum() == 20


def test_damage_labels_and_determinism():
    crops, eye = _crops(), np.full(20, 60.0, np.float32)
    cfg = DamageConfig(p_clean=0.0, p_distance=1.0, p_occlude=1.0, p_window=0.0, occ_min=0.5, occ_max=0.5,
                       occ_kinds=("block",), p_blur=0.0, p_jpeg=0.0, p_drop=1.0, drop_rate=(0.2, 0.2), p_burst=0.0)
    a, la = damage_clip(crops, eye, np.random.default_rng(5), cfg)
    b, lb = damage_clip(crops, eye, np.random.default_rng(5), cfg)
    assert np.array_equal(a, b) and la["params"] == lb["params"]
    assert a.shape == crops.shape and a.dtype == np.uint8
    assert (la["face_px"] < 60).all() and (la["face_px"] >= cfg.face_px_min - 1e-3).all()
    miss = la["missing"]
    assert miss.sum() == 4 and not miss[0]
    assert np.allclose(la["visible"][miss], 0.0)
    assert np.allclose(la["visible"][~miss], la["visible"][~miss][0]) and 0.4 < la["visible"][~miss][0] < 0.6
    for i in np.flatnonzero(miss):
        assert np.array_equal(a[i], a[i - 1])                # dropped = previous frame repeated
    assert not np.array_equal(crops, a)


def test_clean_samples_are_untouched():
    crops, eye = _crops(), np.full(20, 60.0, np.float32)
    out, lab = damage_clip(crops, eye, np.random.default_rng(0), DamageConfig(p_clean=1.0))
    assert np.array_equal(out, crops) and lab["params"] == {"clean": True}
    assert lab["visible"].min() == 1.0 and not lab["missing"].any()


# --------------------------------------------------------------------------- losses

def test_losses_are_zero_for_a_perfect_student_and_finite_otherwise():
    torch.manual_seed(0)
    b, t, v = 2, 7, 50
    enc = torch.randn(b, t, 768)
    logp = torch.log_softmax(torch.randn(b, t, v), -1)
    vals, idx = logp.topk(8, -1)
    mask = torch.ones(b, 1, t, dtype=torch.bool)
    mask[1, 0, 5:] = False
    assert enc_mse(enc, enc.half(), mask) < 1e-5
    assert enc_cos(enc, enc, mask) < 1e-5
    assert abs(float(topk_kl(logp, idx, vals, mask))) < 1e-5
    other = torch.log_softmax(torch.randn(b, t, v), -1)
    assert float(topk_kl(other, idx, vals, mask)) > 0
    q = torch.full((b, t), 0.7)
    assert torch.isfinite(vis_bce(q, torch.rand(b, t), mask))
    batch = {"mask": mask, "t_enc": enc.half(), "t_idx": idx, "t_logp": vals.half(), "visible": torch.ones(b, t)}
    total, parts = total_loss({"enc": enc + 0.1, "logp": other, "q": q}, batch)
    assert torch.isfinite(total) and set(parts) == {"enc_mse", "enc_cos", "ctc_kl", "vis_bce"}


# --------------------------------------------------------------------------- data

def _fake_cache(tmp: Path, n_groups=4, per=2, t=12) -> list[dict]:
    """Synthetic cached chunks + teacher targets from a small random ORIGINAL model."""
    (tmp / "chunks").mkdir(parents=True)
    (tmp / "teacher").mkdir()
    torch.manual_seed(0)
    teacher = VSRModel(**SMALL).eval()
    rows = []
    for g in range(n_groups):
        for k in range(per):
            name = f"g{g}_c{k}"
            crops = _crops(t, seed=10 * g + k)
            np.savez_compressed(tmp / "chunks" / f"{name}.npz", crops=crops,
                                eye_px=np.full(t, 50.0, np.float32), face_present=np.ones(t, bool))
            np.savez(tmp / "teacher" / f"{name}.npz", **teacher_targets(teacher, crops, topk=8))
            rows.append({"chunk": name, "utterance_id": name, "group": f"g{g}", "start_frame": 0,
                         "frames": t, "transcript": ""})
    with open(tmp / "index.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def test_dataset_items_collate_and_same_damage_for_same_seed(tmp_path):
    rows = _fake_cache(tmp_path)
    ds = DamagedChunks(tmp_path, tmp_path / "teacher", rows, DamageConfig(p_clean=0.0), seed=3)
    it = ds[0]
    assert it["video"].shape == (12, 1, 88, 88) and it["t_enc"].shape == (12, 768)
    assert it["t_idx"].shape == (12, 8) and it["face_px"].shape == (12,)
    again = DamagedChunks(tmp_path, tmp_path / "teacher", rows, DamageConfig(p_clean=0.0), seed=3)[0]
    assert torch.equal(it["video"], again["video"])              # robust and plain runs see the same damage
    short = dict(ds[1])
    for k in ("video", "face_px", "visible", "missing", "t_enc", "t_idx", "t_logp"):
        short[k] = short[k][:7]
    b = collate([it, short])
    assert b["video"].shape == (2, 12, 1, 88, 88) and b["mask"][1, 0, 7:].sum() == 0
    assert b["lengths"].tolist() == [12, 7]


def test_split_is_by_group_and_deterministic():
    groups = [f"video{i}" for i in range(200)]
    val = [g for g in groups if is_val(g, 0.1)]
    assert val == [g for g in groups if is_val(g, 0.1)] and 5 <= len(val) <= 40


# --------------------------------------------------------------------------- model + training

def test_student_forward_switched_off_equals_original():
    torch.manual_seed(0)
    base = VSRModel(**SMALL).eval()
    student = build_student(None, "robust", "cpu", model_kwargs=SMALL)
    student.load_state_dict({k: v for k, v in base.state_dict().items() if not k.startswith("decoder.")},
                            strict=False)
    student.eval()
    video = torch.randn(1, 10, 1, 88, 88)
    batch = {"video": video, "face_px": torch.full((1, 10), 30.0), "mask": torch.ones(1, 1, 10, dtype=torch.bool)}
    with torch.no_grad():
        out = student_forward(student, batch, ckpt=False)
        assert torch.equal(out["enc"], base.encode(video))
        assert torch.equal(out["logp"], base.ctc(base.encode(video)))


def test_plain_budget_is_encoder_layernorms():
    student = build_student(None, "plain", "cpu", model_kwargs=SMALL)
    names = [n for n, p in student.named_parameters() if p.requires_grad]
    assert names and all(plain_trainable(n) for n in names)
    full = VSRModel()
    n_full = sum(p.numel() for n, p in full.named_parameters() if plain_trainable(n))
    assert n_full == 93_696                                     # vs robust 98,190


def _cfg(tmp, mode, out, steps):
    return load_config(None, {"weights": "", "model_kwargs": SMALL, "cache_dir": str(tmp),
                              "teacher_dir": str(tmp / "teacher"), "out_dir": str(out), "mode": mode,
                              "device": "cpu", "fp16": False, "batch_size": 2, "grad_accum": 1,
                              "max_steps": steps, "warmup_steps": 1, "num_workers": 0, "log_every": 1,
                              "save_every": 1, "eval_every": 1, "val_fraction": 0.25, "lr": 1e-2})


@pytest.mark.parametrize("mode", ["robust", "plain"])
def test_tiny_training_changes_only_the_trainable_part(tmp_path, mode):
    _fake_cache(tmp_path / "cache")
    out = tmp_path / mode
    torch.manual_seed(0)
    before = build_student(None, mode, "cpu", model_kwargs=SMALL).state_dict()
    res = train(_cfg(tmp_path / "cache", mode, out, 2), resume=False, log=lambda *_: None)
    assert res["step"] == 2
    ck = torch.load(out / "last.pt", weights_only=False)
    changed = [k for k, v in ck["trainable"].items() if not torch.equal(v, before[k])]
    assert changed, "nothing trained"
    if mode == "robust":
        assert all(k.startswith("ext_") for k in ck["trainable"])
    else:
        assert all(plain_trainable(k) for k in ck["trainable"])
    lines = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]
    assert any("enc_mse" in x for x in lines) and any("val" in x for x in lines)
    assert all(np.isfinite(x["enc_mse"]) for x in lines if "enc_mse" in x)


def test_resume_continues_from_last_checkpoint(tmp_path):
    _fake_cache(tmp_path / "cache")
    out = tmp_path / "run"
    train(_cfg(tmp_path / "cache", "robust", out, 2), resume=False, log=lambda *_: None)
    msgs = []
    res = train(_cfg(tmp_path / "cache", "robust", out, 3), resume=True, log=msgs.append)
    assert res["step"] == 3 and any("resumed" in m for m in msgs)
    ck = torch.load(out / "last.pt", weights_only=False)
    assert ck["step"] == 3


def test_fit_test_script_cpu_smoke():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gpu_fit_test.py"), "--device", "cpu",
                        "--random-weights", "--steps", "1", "--frames", "6", "--no-ladder"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    recs = [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]
    step = [x for x in recs if "sec_per_step" in x]
    assert step and step[0]["loss_finite"]
    assert any(x.get("trainable") == 98_190 for x in recs)


@pytest.mark.skipif(not (CKPT.exists() and GRID.exists()), reason="needs data/weights and data/grid/s14")
def test_real_cache_and_teacher_on_one_grid_clip(tmp_path):
    from scribelake_lips.model_ext import load_robust
    from scribelake_lips.train.data import build_cache, load_chunk, load_sources
    clips = [c for c in load_sources([GRID]) if c.utterance_id.endswith("bbad9n")]
    rows = build_cache(clips, tmp_path, chunk_seconds=4.0, log=lambda *_: None)
    assert rows and rows[0]["frames"] == 75 and rows[0]["transcript"]   # 3 s clip = one chunk
    # GRID mpg_6000 reports r_frame_rate 50 (MPEG field rate) but holds 75 frames in 3 s:
    # the track is 25 fps either way; source_fps is what probe_video reports.
    assert rows[0]["fps"] == 25 and rows[0]["source_fps"] > 0
    ch = load_chunk(tmp_path, rows[0]["chunk"])
    assert ch["crops"].shape == (75, 96, 96, 3) and np.isfinite(ch["eye_px"]).all()
    model, _ = load_robust(CKPT)
    tg = teacher_targets(model, ch["crops"], topk=32)
    assert tg["enc"].shape == (75, 768) and tg["topk_idx"].shape == (75, 32)
    ref = np.load(ROOT / "data" / "reference_outputs" / "bbad9n.npz") \
        if (ROOT / "data" / "reference_outputs" / "bbad9n.npz").exists() else None
    if ref is not None and "encoder_out" in ref.files:
        assert np.abs(tg["enc"].astype(np.float32) - ref["encoder_out"]).max() < 1e-2   # fp16 storage


def test_manifest_heldout_lines_are_never_loaded_for_training(tmp_path):
    from scribelake_lips.train.data import load_sources
    (tmp_path / "a.mp4").write_bytes(b"")
    lines = [{"utterance_id": "u1", "video_path": "a.mp4", "transcript": "hello", "start": 0.0, "end": 2.0,
              "speaker": "spk1", "split": "train"},
             {"utterance_id": "u2", "video_path": "a.mp4", "transcript": "bye", "start": 2.0, "end": 4.0,
              "speaker": "spk2", "split": "heldout"}]
    m = tmp_path / "manifest.jsonl"
    m.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    clips = load_sources([m])
    assert [c.utterance_id.split("/")[-1] for c in clips] == ["u1"]
    assert clips[0].group.endswith("spk1")


# ---- data-prep bugs found in review (2027-01-01) ----------------------------------------

def test_manifest_paths_resolve_from_the_manifest_folder(tmp_path, monkeypatch):
    """build_train_manifest writes paths the loader finds (was data/data/ami/...)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_train_manifest import manifest_row
    from scribelake_lips.train.data import load_sources

    monkeypatch.chdir(tmp_path)
    video = tmp_path / "data" / "ami" / "amicorpus" / "ES2002a" / "video" / "ES2002a.Closeup1.avi"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"x")
    out = Path("data/train_manifest.jsonl")
    row = {"utterance_id": "ami/ES2002a/A/00000", "video_path": "data/ami/amicorpus/ES2002a/video/ES2002a.Closeup1.avi",
           "start": 1.0, "end": 3.0, "transcript": "hello", "source": "ami", "speaker": "FEE005", "split": "train"}
    out.write_text(json.dumps(manifest_row(row, out)) + "\n", encoding="utf-8")
    clips = load_sources([out])
    assert len(clips) == 1
    assert Path(clips[0].video_path).resolve() == video.resolve()


def test_failed_clip_is_not_marked_done(tmp_path):
    """A clip that fails is logged to failed.txt and retried later, not marked done."""
    from scribelake_lips.train.data import SourceClip, build_cache

    bad = SourceClip("x/missing", tmp_path / "nope.mp4", "", group="x")
    with pytest.raises(RuntimeError, match="every clip failed"):
        build_cache([bad], tmp_path / "cache", log=lambda *_: None)
    done = tmp_path / "cache" / "done.txt"
    assert not done.exists() or "x/missing" not in done.read_text(encoding="utf-8")
    assert "x/missing" in (tmp_path / "cache" / "failed.txt").read_text(encoding="utf-8")
