"""Damage operations for the lips stress test, and the "true" mouth geometry.

Everything works on RAW video frames ([H, W, 3] uint8 RGB, 25 fps), BEFORE face
detection, so a damaged clip stresses the face detector AND the lip model, like a
real far-away or covered face would.

Where is the mouth, really?
  We run the reference face detector on the CLEAN clip (4 points per frame: eyes,
  nose, mouth centre), fill gaps and smooth exactly like the pipeline does, and
  map the mean face's 20 lip points (20words_mean_face.npy, points 48-67) into
  the frame with the same similarity transform the pipeline uses to straighten
  the face (only the other way round). That gives, per frame:
    mouth width = distance between the mouth corners (mean-face points 48 and 54)
    mouth box   = the box around the 20 lip points
  These are ESTIMATES from the 4 detector points (eyes, nose tip, mouth centre),
  not hand-marked lips: the detector has NO mouth-corner points. Two sizes are kept:
    eye distance  px between the two (smoothed) eye points: a direct measurement.
    mouth width   45.03 px x s, where s is the scale of the similarity transform
                  from the mean face to the frame (fitted on all 4 points with
                  LMEDS, like the pipeline's straightening, only the other way
                  round) and 45.03 px is the mean-face mouth width (points 48-54).
                  So it is "how many source pixels the model's mouth crop is made
                  from", the quantity that matters for detail. It is NOT exactly
                  0.8293 x eye distance (the mean-face ratio 45.03 / 54.29), because
                  the fit also uses the nose and mouth points; the measured ratio
                  per clip is reported in docs/STRESS_TEST.md.
  The mouth box is the box around the 20 mean-face lip points mapped with that same
  transform, i.e. the same 4-point straightening the mouth crop uses, run backwards. For reference: in the
  straightened 256 x 256 picture the model's crop is cut from, the mean-face mouth
  is 45.03 px wide (eye distance 54.29 px). So a source mouth narrower than about
  45 px is stretched UP before the model sees it.

Conditions (CONDITIONS below; every random choice uses a fixed seed):
  clean                 no change (the decoded frames themselves)
  distance  N px        shrink the whole frame so the mouth is N px wide and paste it
                        centred on a flat canvas of the original size (a far camera)
  block_left / block_bottom f
                        a dark solid block covers fraction f of the mouth box, from the
                        left side / from the bottom (a microphone, a hand edge, a caption)
  blob f                a skin-coloured, soft-edged ellipse enters from the bottom right
                        and covers fraction f of the mouth box (hand-like)
  window f              block_left with fraction f, but only during 1 s in the middle
                        of the clip (a hand passing in front)
  blur k                Gaussian blur of the mouth area, sigma = k x mouth width
  jpeg q                every frame through JPEG quality q
  h264 crf              the whole clip through H.264 (libx264, yuv420p) at that CRF
  drop r                fraction r of frames frozen (replaced by the previous frame),
                        each frame picked at random
  burst r               fraction r frozen in runs of 5 frames (0.2 s gaps)
  gap1s                 one 1 s freeze in the middle of the clip (a stalled stream)
  combo N px + f        distance N px, then block_left f
  block_left_100        control: the whole mouth box covered, whole clip
  block_big_100         control: the mouth box grown 1.5x around its centre, fully covered

Head turn (side view) is NOT simulated: it cannot be faked convincingly from a front
view, so it is an untested gap (see docs/STRESS_TEST.md).
"""

from __future__ import annotations

import functools
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ..preprocess.face import FULL_RANGE, SHORT_RANGE, FaceDetector
from ..preprocess.mouth import MEAN_FACE_PATH, interpolate_landmarks, load_stable_reference, smooth_landmarks
from ..preprocess.video import iter_frames

MEAN_FACE = np.load(MEAN_FACE_PATH)            # [68, 2] in the 256 x 256 straightened picture
LIP_POINTS = MEAN_FACE[48:68]                  # 20 lip points
CORNER_A, CORNER_B = 0, 6                      # points 48 and 54 inside LIP_POINTS
ALIGNED_MOUTH_WIDTH = float(np.linalg.norm(MEAN_FACE[54] - MEAN_FACE[48]))  # 45.03 px
ALIGNED_EYE_DISTANCE = float(np.linalg.norm(MEAN_FACE[42:48].mean(0) - MEAN_FACE[36:42].mean(0)))  # 54.29 px
MOUTH_PER_EYE = ALIGNED_MOUTH_WIDTH / ALIGNED_EYE_DISTANCE  # 0.8293

BLOCK_COLOUR = (30, 30, 30)                    # dark grey, like a microphone / dark object
CANVAS_SAMPLE = 8                              # border pixels used for the distance canvas colour
WINDOW_S = 1.0                                 # length of the temporal occlusion window
BASE_SEED = 1234


# --------------------------------------------------------------------------- conditions

@dataclass(frozen=True)
class Condition:
    """One damage setting. `kind` picks the operation, the other fields are its levels."""

    name: str
    kind: str
    family: str
    target_px: float | None = None     # distance, combo
    fraction: float | None = None      # block_*, blob, window, combo (share of the mouth box covered)
    sigma_rel: float | None = None     # blur
    quality: int | None = None         # jpeg
    crf: int | None = None             # h264
    rate: float | None = None          # drop

    def params(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


def _build_conditions() -> list[Condition]:
    c = [Condition("clean", "clean", "clean")]
    c += [Condition(f"distance_{n}px", "distance", "distance", target_px=n) for n in (40, 25, 15, 10)]
    c += [Condition(f"block_left_{int(f * 100)}", "block_left", "block_left", fraction=f)
          for f in (0.25, 0.5, 0.75, 0.9)]
    c += [Condition(f"block_bottom_{int(f * 100)}", "block_bottom", "block_bottom", fraction=f)
          for f in (0.5, 0.75)]
    c += [Condition(f"blob_{int(f * 100)}", "blob", "blob", fraction=f) for f in (0.25, 0.5, 0.75, 0.9)]
    c += [Condition(f"window1s_{int(f * 100)}", "window", "window", fraction=f) for f in (0.75, 1.0)]
    c += [Condition(f"blur_{k}", "blur", "blur", sigma_rel=k) for k in (0.05, 0.1, 0.2)]
    c += [Condition(f"jpeg_q{q}", "jpeg", "jpeg", quality=q) for q in (20, 10)]
    c += [Condition(f"h264_crf{q}", "h264", "h264", crf=q) for q in (35, 45)]
    c += [Condition(f"drop_{int(r * 100)}", "drop", "drop", rate=r) for r in (0.1, 0.3)]
    c += [Condition(f"burst_{int(r * 100)}", "burst", "drop", rate=r) for r in (0.1, 0.3)]
    c += [Condition("gap1s", "gap", "drop", rate=None)]
    c += [Condition(f"combo_{n}px_block{int(f * 100)}", "combo", "combo", target_px=n, fraction=f)
          for n in (25, 15) for f in (0.5, 0.75)]
    # Controls (added after the first runs): the whole mouth box covered for the whole clip,
    # and the box grown 1.5x (lips + surroundings) fully covered, to check how much the
    # model still reads from what is left outside the estimated box.
    c += [Condition("block_left_100", "block_left", "control", fraction=1.0)]
    c += [Condition("block_big_100", "block_big", "control", fraction=1.0)]
    return c


CONDITIONS: list[Condition] = _build_conditions()
BY_NAME = {c.name: c for c in CONDITIONS}


# --------------------------------------------------------------------------- geometry

@dataclass
class MouthGeometry:
    """Where the mouth is in each frame of the CLEAN clip (see module docstring)."""

    raw: list                     # per frame [4, 2] int points from the detector, or None
    landmarks: np.ndarray         # [T, 4, 2] float, gaps filled (NaN if no face anywhere)
    face_present: np.ndarray      # [T] bool, the detector really saw a face
    lips: np.ndarray              # [T, 20, 2] float, mean-face lip points mapped into the frame
    width: np.ndarray             # [T] float, mouth width px = 45.03 x scale of mean-face -> frame fit
    eye: np.ndarray               # [T] float, eye distance in px (smoothed detector points)
    box: np.ndarray               # [T, 4] float x0, y0, x1, y1 around the lips
    model_selection: int | None
    frame_hw: tuple[int, int]
    extra: dict = field(default_factory=dict)

    @property
    def median_eye(self) -> float:
        e = self.eye[self.face_present]
        return float(np.median(e)) if e.size else float("nan")

    @property
    def median_width(self) -> float:
        w = self.width[self.face_present]
        return float(np.median(w)) if w.size else float("nan")


def detect_reference(frames: Sequence[np.ndarray]) -> tuple[list, int | None]:
    """The pipeline's detection rule on in-memory frames: full range, short range if nothing."""
    with FaceDetector(FULL_RANGE) as det:
        raw = [det(f) for f in frames]
    if raw and all(r is None for r in raw):
        with FaceDetector(SHORT_RANGE) as det:
            raw = [det(f) for f in frames]
        if all(r is None for r in raw):
            return raw, None
        return raw, SHORT_RANGE
    return raw, FULL_RANGE


def lips_from_landmarks(filled: Sequence[np.ndarray]) -> np.ndarray:
    """[T, 20, 2] lip points: mean face -> frame with the (inverse) straightening transform.

    Uses the same smoothed points and the same OpenCV estimator (LMEDS) as
    preprocess/mouth.py, only from the mean face to the frame.
    """
    stable = load_stable_reference()
    out = np.zeros((len(filled), LIP_POINTS.shape[0], 2))
    for i in range(len(filled)):
        smoothed = smooth_landmarks(filled, i)
        m = cv2.estimateAffinePartial2D(stable, np.asarray(smoothed, dtype=np.float64), method=cv2.LMEDS)[0]
        out[i] = LIP_POINTS @ m[:, :2].T + m[:, 2]
    return out


def geometry_from_raw(raw: list, model_selection: int | None, frame_hw: tuple[int, int]) -> MouthGeometry:
    t = len(raw)
    face_present = np.array([r is not None for r in raw], dtype=bool)
    filled = interpolate_landmarks(raw)
    if filled is None:
        nan = np.full((t,), np.nan)
        return MouthGeometry(raw, np.full((t, 4, 2), np.nan), face_present, np.full((t, 20, 2), np.nan),
                             nan, nan.copy(), np.full((t, 4), np.nan), None, frame_hw)
    filled = [np.asarray(x, dtype=np.float64) for x in filled]
    lips = lips_from_landmarks(filled)
    width = np.linalg.norm(lips[:, CORNER_B] - lips[:, CORNER_A], axis=1)
    box = np.concatenate([lips.min(axis=1), lips.max(axis=1)], axis=1)
    smoothed = np.stack([smooth_landmarks(filled, i) for i in range(t)])
    eye = np.linalg.norm(smoothed[:, 1] - smoothed[:, 0], axis=1)
    return MouthGeometry(raw, np.stack(filled), face_present, lips, width, eye, box, model_selection, frame_hw)


def clean_geometry(frames: Sequence[np.ndarray]) -> MouthGeometry:
    raw, sel = detect_reference(frames)
    return geometry_from_raw(raw, sel, frames[0].shape[:2] if len(frames) else (0, 0))


# --------------------------------------------------------------------------- operations

def _canvas_colour(frame: np.ndarray) -> np.ndarray:
    b = CANVAS_SAMPLE
    border = np.concatenate([frame[:b].reshape(-1, 3), frame[-b:].reshape(-1, 3),
                             frame[:, :b].reshape(-1, 3), frame[:, -b:].reshape(-1, 3)])
    return np.median(border, axis=0).astype(np.uint8)


def shrink_frames(frames: Sequence[np.ndarray], scale: float) -> tuple[list[np.ndarray], tuple]:
    """Shrink every frame by `scale` (INTER_AREA) and paste it centred on a flat canvas.

    Returns (frames, (sx, sy, ox, oy)) so points map as x' = x * sx + ox, y' = y * sy + oy.
    The canvas colour is the median border colour of the first frame (one colour per clip).
    """
    h, w = frames[0].shape[:2]
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    ox, oy = (w - nw) // 2, (h - nh) // 2
    colour = _canvas_colour(frames[0])
    out = []
    for f in frames:
        small = cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.empty_like(f)
        canvas[:] = colour
        canvas[oy:oy + nh, ox:ox + nw] = small
        out.append(canvas)
    return out, (nw / w, nh / h, ox, oy)


def map_geometry(geom: MouthGeometry, sx: float, sy: float, ox: float, oy: float) -> MouthGeometry:
    """The clean geometry after a shrink-and-paste (see shrink_frames)."""
    def m(p):
        p = np.array(p, dtype=np.float64)
        p[..., 0] = p[..., 0] * sx + ox
        p[..., 1] = p[..., 1] * sy + oy
        return p
    raw = [None if r is None else m(r) for r in geom.raw]
    box = geom.box.copy()
    box[:, [0, 2]] = box[:, [0, 2]] * sx + ox
    box[:, [1, 3]] = box[:, [1, 3]] * sy + oy
    lips = m(geom.lips)
    width = np.linalg.norm(lips[:, CORNER_B] - lips[:, CORNER_A], axis=1)
    return MouthGeometry(raw, m(geom.landmarks), geom.face_present.copy(), lips, width, geom.eye * (sx + sy) / 2, box,
                         geom.model_selection, geom.frame_hw)


def _int_box(box: np.ndarray, hw: tuple[int, int]) -> tuple[int, int, int, int]:
    h, w = hw
    x0, y0, x1, y1 = box
    x0, y0 = int(np.clip(np.floor(x0), 0, w)), int(np.clip(np.floor(y0), 0, h))
    x1, y1 = int(np.clip(np.ceil(x1), 0, w)), int(np.clip(np.ceil(y1), 0, h))
    return x0, y0, x1, y1


def block(frame: np.ndarray, box: np.ndarray, fraction: float, side: str) -> tuple[np.ndarray, float]:
    """Cover `fraction` of the mouth box with a dark block from `side`. Returns (frame, visible share)."""
    x0, y0, x1, y1 = _int_box(box, frame.shape[:2])
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0:
        return frame, float("nan")
    out = frame.copy()
    if side == "left":
        cw = int(round(fraction * bw))
        out[y0:y1, x0:x0 + cw] = BLOCK_COLOUR
        covered = cw / bw
    elif side == "bottom":
        ch = int(round(fraction * bh))
        out[y1 - ch:y1, x0:x1] = BLOCK_COLOUR
        covered = ch / bh
    else:
        raise ValueError(side)
    return out, 1.0 - covered


# Blob shape in "box units" (the mouth box is the unit square): an ellipse 1.3 x 1.0
# box sizes, tilted 30 degrees, moving in from the bottom right along the diagonal.
_BLOB_AXES = (0.65, 0.5)
_BLOB_ANGLE = 30.0
_GRID = 96


def _blob_cover(t: float) -> float:
    """Share of the unit box covered when the blob centre is at (0.5, 0.5) + t * (1, 1)."""
    u = (np.arange(_GRID) + 0.5) / _GRID
    xx, yy = np.meshgrid(u, u)
    cx = cy = 0.5 + t
    a = np.deg2rad(_BLOB_ANGLE)
    dx, dy = xx - cx, yy - cy
    rx = dx * np.cos(a) + dy * np.sin(a)
    ry = -dx * np.sin(a) + dy * np.cos(a)
    return float(((rx / _BLOB_AXES[0]) ** 2 + (ry / _BLOB_AXES[1]) ** 2 <= 1).mean())


@functools.lru_cache(maxsize=64)
def blob_offset(fraction: float) -> float:
    """Where to put the blob centre so it covers `fraction` of the box (bisection)."""
    lo, hi = 0.0, 1.5        # t = 0 covers the most, t = 1.5 covers nothing
    for _ in range(40):
        mid = (lo + hi) / 2
        if _blob_cover(mid) > fraction:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def skin_colour(frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Median colour of a small patch at the nose tip (point 2): skin of this person."""
    eye = float(np.linalg.norm(landmarks[1] - landmarks[0]))
    r = max(2, int(round(0.12 * eye)))
    x, y = int(round(landmarks[2][0])), int(round(landmarks[2][1]))
    h, w = frame.shape[:2]
    patch = frame[max(0, y - r):min(h, y + r), max(0, x - r):min(w, x + r)].reshape(-1, 3)
    return np.median(patch, axis=0) if patch.size else np.array([180, 140, 120], float)


def blob(frame: np.ndarray, box: np.ndarray, fraction: float, colour: np.ndarray) -> tuple[np.ndarray, float]:
    """Skin-coloured soft ellipse covering about `fraction` of the mouth box."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if bw <= 1 or bh <= 1:
        return frame, float("nan")
    t = blob_offset(fraction)
    cx, cy = x0 + (0.5 + t) * bw, y0 + (0.5 + t) * bh
    h, w = frame.shape[:2]
    mask = np.zeros((h, w), np.float32)
    # The ellipse is defined in box units; with a non-square box that is an affine stretch,
    # so draw it on a fine polygon instead of cv2.ellipse.
    a = np.deg2rad(_BLOB_ANGLE)
    s = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    ex, ey = _BLOB_AXES[0] * np.cos(s), _BLOB_AXES[1] * np.sin(s)
    px = cx + (ex * np.cos(a) - ey * np.sin(a)) * bw
    py = cy + (ex * np.sin(a) + ey * np.cos(a)) * bh
    cv2.fillPoly(mask, [np.round(np.stack([px, py], 1) * 16).astype(np.int32)], 1.0, lineType=cv2.LINE_AA, shift=4)
    hard = mask > 0.5
    ix0, iy0, ix1, iy1 = _int_box(box, (h, w))
    inside = hard[iy0:iy1, ix0:ix1]
    visible = 1.0 - float(inside.mean()) if inside.size else float("nan")
    soft = cv2.GaussianBlur(mask, (0, 0), max(0.6, 0.04 * bw))[..., None]
    out = (frame.astype(np.float32) * (1 - soft) + colour.astype(np.float32) * soft)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), visible


def blur_mouth(frame: np.ndarray, box: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur inside the mouth box grown by 50 %, with a soft edge."""
    x0, y0, x1, y1 = box
    cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 1.5, (y1 - y0) * 1.5
    h, w = frame.shape[:2]
    mask = np.zeros((h, w), np.float32)
    cv2.rectangle(mask, (int(cx - bw / 2), int(cy - bh / 2)), (int(cx + bw / 2), int(cy + bh / 2)), 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, 0.15 * bw))[..., None]
    blurred = cv2.GaussianBlur(frame, (0, 0), max(0.1, sigma)).astype(np.float32)
    out = frame.astype(np.float32) * (1 - mask) + blurred * mask
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def jpeg(frame: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def write_video(frames: Sequence[np.ndarray], path: Path, fps: float = 25.0, codec: Sequence[str] = ()) -> Path:
    """Write RGB frames with ffmpeg. Default codec = lossless RGB H.264 (libx264rgb, -qp 0)."""
    h, w = frames[0].shape[:2]
    codec = list(codec) or ["-c:v", "libx264rgb", "-qp", "0", "-preset", "veryfast", "-pix_fmt", "rgb24"]
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-", *codec, str(path)]
    proc = subprocess.run(cmd, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames),
                          capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors="replace"))
    return Path(path)


def h264(frames: Sequence[np.ndarray], crf: int, fps: float = 25.0) -> list[np.ndarray]:
    """Round trip through lossy H.264 (libx264, yuv420p, preset medium) at `crf`."""
    with tempfile.TemporaryDirectory() as tmp:
        p = write_video(frames, Path(tmp) / "x.mp4", fps,
                        ["-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p"])
        out = list(iter_frames(p, fps))
    if len(out) != len(frames):  # keep one frame per input frame
        out = (out + [out[-1]] * len(frames))[:len(frames)]
    return out


BURST_LEN = 5


def drop_frames(frames: Sequence[np.ndarray], rate: float | None, seed: int,
                pattern: str = "random", fps: float = 25.0) -> tuple[list[np.ndarray], np.ndarray]:
    """Freeze frames (repeat the previous one). pattern: random | burst | gap (one 1 s gap)."""
    rng = np.random.default_rng(seed)
    t = len(frames)
    if pattern == "random":
        frozen = rng.random(t) < rate
    elif pattern == "burst":
        frozen = np.zeros(t, bool)
        n_runs = int(round(rate * t / BURST_LEN))
        starts = rng.permutation(np.arange(1, max(2, t - BURST_LEN)))  # random, non-overlapping where possible
        for a in starts:
            if n_runs == 0:
                break
            if not frozen[max(0, a - 1):a + BURST_LEN + 1].any():
                frozen[a:a + BURST_LEN] = True
                n_runs -= 1
    elif pattern == "gap":
        n = int(round(WINDOW_S * fps))
        a = max(1, t // 2 - n // 2)
        frozen = np.zeros(t, bool)
        frozen[a:a + n] = True
    else:
        raise ValueError(pattern)
    frozen[0] = False
    out = []
    for i, f in enumerate(frames):
        out.append(out[-1] if frozen[i] else f)
    return out, frozen


# --------------------------------------------------------------------------- one condition

def clip_seed(clip_id: str, cond: Condition) -> int:
    """Deterministic seed per (clip, condition)."""
    import zlib
    return BASE_SEED + zlib.crc32(f"{clip_id}|{cond.name}".encode()) % 100_000


def apply_condition(frames: Sequence[np.ndarray], geom: MouthGeometry, cond: Condition,
                    clip_id: str = "", fps: float = 25.0):
    """Damage a clip. Returns (frames, geometry in the damaged frames, labels) or None if
    the condition does not apply (e.g. the clean mouth is already smaller than the target).

    labels: per frame mouth_width_px, visible_fraction, frozen; plus scale / skip notes.
    """
    t = len(frames)
    seed = clip_seed(clip_id, cond)
    out = list(frames)
    g = geom
    visible = np.ones(t)
    frozen = np.zeros(t, dtype=bool)
    notes: dict = {"seed": seed}

    if cond.kind in ("distance", "combo"):
        w0 = geom.median_width
        if not np.isfinite(w0):
            return None
        scale = cond.target_px / w0
        notes.update(clean_median_mouth_px=w0, clean_median_eye_px=geom.median_eye, scale=scale,
                     target_eye_px=cond.target_px / MOUTH_PER_EYE)
        if scale >= 1.0:
            return None  # clean mouth already this small or smaller: nothing to shrink
        out, (sx, sy, ox, oy) = shrink_frames(out, scale)
        g = map_geometry(geom, sx, sy, ox, oy)

    if cond.kind == "block_big":
        for i in range(t):
            if np.all(np.isfinite(g.box[i])):
                x0, y0, x1, y1 = g.box[i]
                cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, 0.75 * (x1 - x0), 0.75 * (y1 - y0)
                out[i], _ = block(out[i], np.array([cx - hw, cy - hh, cx + hw, cy + hh]), 1.0, "left")
                visible[i] = 0.0
    elif cond.kind in ("block_left", "block_bottom", "combo", "window"):
        side = "bottom" if cond.kind == "block_bottom" else "left"
        if cond.kind == "window":
            mid = t / 2.0
            n = int(round(WINDOW_S * fps))
            a = max(0, int(round(mid - n / 2)))
            active = np.zeros(t, bool)
            active[a:a + n] = True
            notes.update(window_frames=[a, min(t, a + n)])
        else:
            active = np.ones(t, bool)
        for i in range(t):
            if active[i] and np.all(np.isfinite(g.box[i])):
                out[i], visible[i] = block(out[i], g.box[i], cond.fraction, side)
    elif cond.kind == "blob":
        for i in range(t):
            if np.all(np.isfinite(g.box[i])):
                colour = skin_colour(frames[i], geom.landmarks[i])
                out[i], visible[i] = blob(out[i], g.box[i], cond.fraction, colour)
    elif cond.kind == "blur":
        for i in range(t):
            if np.all(np.isfinite(g.box[i])):
                out[i] = blur_mouth(out[i], g.box[i], cond.sigma_rel * g.width[i])
        notes.update(sigma_px_median=float(np.nanmedian(cond.sigma_rel * g.width)))
    elif cond.kind == "jpeg":
        out = [jpeg(f, cond.quality) for f in out]
    elif cond.kind == "h264":
        out = h264(out, cond.crf, fps)
    elif cond.kind in ("drop", "burst", "gap"):
        pattern = {"drop": "random", "burst": "burst", "gap": "gap"}[cond.kind]
        out, frozen = drop_frames(out, cond.rate, seed, pattern, fps)
    elif cond.kind not in ("clean", "distance"):
        raise ValueError(cond.kind)

    labels = {
        "condition": cond.name, "params": cond.params(), **notes,
        "clean_face_present": geom.face_present.astype(int).tolist(),
        "eye_distance_px": [None if not np.isfinite(x) else round(float(x), 2) for x in g.eye],
        "mouth_width_px": [None if not np.isfinite(x) else round(float(x), 2) for x in g.width],
        "mouth_width_note": "45.03 px x scale of the 4-point mean-face -> frame similarity fit (LMEDS); no lip-corner points exist",
        "visible_fraction": [None if not np.isfinite(x) else round(float(x), 4) for x in visible],
        "frozen": frozen.astype(int).tolist(),
    }
    return out, g, labels
