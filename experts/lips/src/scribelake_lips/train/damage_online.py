"""Online damage for TRAINING: cheap, crop-level, with known labels.

Why not reuse stress/damage.py directly?  The stress test damages the RAW video
frames and then runs MediaPipe again, so the face detector is stressed too.  That is
the right way to TEST, but far too slow to do for every training sample.  For
training we cache the clean 96x96 mouth crops once and damage the crops:

    distance   crop downscaled to the resolution a face of `face_px` eye distance
               would give in the straightened (mean-face) picture, then upscaled back
               with bilinear interpolation (the same kind of upsampling warpAffine does
               in the real pipeline), plus a small random shift per frame that stands
               in for landmark error on small faces.
    occlusion  a dark block from one side, or a skin-coloured ellipse (hand-like),
               covering a known share of the MOUTH BOX; whole clip or a time window.
    blur       Gaussian blur of the crop.
    jpeg       JPEG compression of the crop.
    drop       frames replaced by the previous kept frame (random or in bursts),
               marked as missing.

Known differences from raw-frame damage (state them when reporting results):
  * no face-detector failures and no real landmark error (only the random shift);
  * the crop is already straightened, so distance only removes detail;
  * a block covering the mouth box in the crop matches the stress test's block in the
    frame only up to the straightening transform.
The trained model is therefore TESTED with the raw-frame stress test
(scripts/eval_student.py), which keeps train and test damage different on purpose.

Labels per frame:
  face_px   eye distance in raw pixels the (damaged) face would have
  visible   share of the mouth box not covered (0 for dropped frames)
  missing   True for dropped frames
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from ..stress.damage import ALIGNED_EYE_DISTANCE, LIP_POINTS

CROP = 96
# Mouth box inside the 96x96 crop: the mean-face lip points with the mouth centre at the
# crop centre (cut_patch centres the crop on the mouth-centre point of the straightened
# face, which is the mean of these same 20 points).
_LIPS_IN_CROP = LIP_POINTS - LIP_POINTS.mean(axis=0) + CROP / 2.0
MOUTH_BOX = (float(_LIPS_IN_CROP[:, 0].min()), float(_LIPS_IN_CROP[:, 1].min()),
             float(_LIPS_IN_CROP[:, 0].max()), float(_LIPS_IN_CROP[:, 1].max()))  # ~ (25.9, 38.6, 70.9, 59.0)
BLOCK_COLOUR = (30, 30, 30)
SIDES = ("left", "right", "bottom", "top")


@dataclass
class DamageConfig:
    """Probabilities and ranges of the online damage (see the json config)."""

    p_clean: float = 0.15                 # chance a sample gets no damage at all
    p_distance: float = 0.5
    face_px_min: float = 8.0              # smallest eye distance in raw px (mouth ~ 0.83 x this)
    jitter_frac_max: float = 0.08         # landmark-error stand-in: shift sigma up to this x aligned eye distance
    p_occlude: float = 0.5
    occ_min: float = 0.1
    occ_max: float = 1.0
    occ_kinds: tuple = ("block", "blob")
    p_window: float = 0.4                 # occlusion only during a time window (else whole clip)
    window_s: tuple = (0.4, 1.5)
    p_blur: float = 0.2
    blur_sigma: tuple = (0.5, 3.0)        # pixels in the 96 crop
    p_jpeg: float = 0.2
    jpeg_quality: tuple = (10, 40)
    p_drop: float = 0.3
    drop_rate: tuple = (0.05, 0.3)
    p_burst: float = 0.5                  # given a drop: bursts (else random frames)
    burst_len: tuple = (3, 12)
    fps: float = 25.0

    @classmethod
    def from_dict(cls, d: dict | None) -> "DamageConfig":
        d = dict(d or {})
        for k in ("occ_kinds", "window_s", "blur_sigma", "jpeg_quality", "drop_rate", "burst_len"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)


def _box_mask(box=MOUTH_BOX, size: int = CROP) -> np.ndarray:
    x0, y0, x1, y1 = box
    m = np.zeros((size, size), bool)
    m[int(np.floor(y0)):int(np.ceil(y1)) + 1, int(np.floor(x0)):int(np.ceil(x1)) + 1] = True
    return m


BOX_MASK = _box_mask()


def downscale(frame: np.ndarray, scale: float) -> np.ndarray:
    """Remove detail: shrink to round(96*scale) with INTER_AREA, back to 96 with bilinear."""
    if scale >= 1.0:
        return frame
    n = max(2, int(round(CROP * scale)))
    small = cv2.resize(frame, (n, n), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (CROP, CROP), interpolation=cv2.INTER_LINEAR)


def shift(frame: np.ndarray, dx: float, dy: float) -> np.ndarray:
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame, m, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def block_mask(fraction: float, side: str) -> np.ndarray:
    """Cover `fraction` of the mouth box from one side (the cover extends to the crop edge)."""
    x0, y0, x1, y1 = MOUTH_BOX
    m = np.zeros((CROP, CROP), bool)
    if side == "left":
        m[:, : int(round(x0 + fraction * (x1 - x0)))] = True
    elif side == "right":
        m[:, int(round(x1 - fraction * (x1 - x0))):] = True
    elif side == "bottom":
        m[int(round(y1 - fraction * (y1 - y0))):, :] = True
    elif side == "top":
        m[: int(round(y0 + fraction * (y1 - y0))), :] = True
    else:
        raise ValueError(side)
    return m


def blob_mask(fraction: float, rng: np.random.Generator) -> np.ndarray:
    """A hand-like ellipse entering from a random lower corner, sized so about `fraction`
    of the mouth box is covered (found by a short search on the ellipse offset)."""
    yy, xx = np.mgrid[0:CROP, 0:CROP]
    x0, y0, x1, y1 = MOUTH_BOX
    cx_box, cy_box = (x0 + x1) / 2, (y0 + y1) / 2
    right = rng.random() < 0.5
    ax, ay = 0.9 * (x1 - x0), 1.4 * (y1 - y0)            # ellipse half axes
    best, best_err = None, 9.0
    for t in np.linspace(-1.5, 1.5, 61):                  # t = how far the ellipse has come in
        cx = cx_box + (1 if right else -1) * (1.0 - t) * (x1 - x0)
        cy = cy_box + (1.0 - t) * (y1 - y0)
        m = ((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2 <= 1.0
        err = abs(m[BOX_MASK].mean() - fraction)
        if err < best_err:
            best, best_err = m, err
    return best


def visible_fraction(mask: np.ndarray) -> float:
    return float(1.0 - mask[BOX_MASK].mean())


def _skin(frame: np.ndarray) -> np.ndarray:
    """Colour of the cheeks: mean of the crop's upper corners (above the mouth box)."""
    patch = np.concatenate([frame[:12, :12].reshape(-1, 3), frame[:12, -12:].reshape(-1, 3)])
    return patch.mean(axis=0)


def drop_pattern(t: int, rate: float, burst: bool, burst_len: tuple, rng: np.random.Generator) -> np.ndarray:
    """Which frames are dropped. Frame 0 is never dropped (something must be repeated)."""
    gone = np.zeros(t, bool)
    want = int(round(rate * t))
    if want <= 0 or t < 2:
        return gone
    if not burst:
        gone[1 + rng.choice(t - 1, size=min(want, t - 1), replace=False)] = True
        return gone
    tries = 0
    while gone.sum() < want and tries < 100:
        n = int(rng.integers(burst_len[0], burst_len[1] + 1))
        a = int(rng.integers(1, max(2, t - n + 1)))
        gone[a:a + n] = True
        tries += 1
    return gone


def damage_clip(crops: np.ndarray, eye_px: np.ndarray, rng: np.random.Generator,
                cfg: DamageConfig) -> tuple[np.ndarray, dict]:
    """crops [T, 96, 96, 3] uint8 RGB (clean), eye_px [T] raw eye distance of the clean face.

    Returns (damaged crops, labels) with labels = {face_px [T] float32, visible [T] float32,
    missing [T] bool, params dict}.
    """
    t = crops.shape[0]
    out = crops.copy()
    face_px = np.asarray(eye_px, dtype=np.float32).copy()
    visible = np.ones(t, np.float32)
    missing = np.zeros(t, bool)
    params: dict = {}
    if t == 0 or rng.random() < cfg.p_clean:
        return out, {"face_px": face_px, "visible": visible, "missing": missing, "params": {"clean": True}}

    # 1. distance
    clean_px = float(np.nanmedian(face_px)) if np.isfinite(face_px).any() else ALIGNED_EYE_DISTANCE
    if rng.random() < cfg.p_distance and clean_px > cfg.face_px_min:
        target = float(np.exp(rng.uniform(np.log(cfg.face_px_min), np.log(clean_px))))
        k = target / clean_px
        # Detail the straightened crop can hold, as a share of 96 px: a face whose eye
        # distance is below the mean face's 54.29 px was already upsampled. Only shrink
        # further when the target holds less detail than the clean clip already does.
        scale = min(1.0, target / ALIGNED_EYE_DISTANCE)
        if scale >= min(1.0, clean_px / ALIGNED_EYE_DISTANCE):
            scale = 1.0
        jitter = rng.uniform(0.0, cfg.jitter_frac_max) * ALIGNED_EYE_DISTANCE * min(1.0, cfg.face_px_min * 2 / target)
        for i in range(t):
            f = downscale(out[i], scale)
            if jitter > 0:
                f = shift(f, rng.normal(0, jitter), rng.normal(0, jitter))
            out[i] = f
        face_px = face_px * k
        params.update(target_face_px=round(target, 2), scale=round(scale, 4), jitter_px=round(jitter, 3))

    # 2. occlusion
    if rng.random() < cfg.p_occlude:
        frac = float(rng.uniform(cfg.occ_min, cfg.occ_max))
        kind = str(rng.choice(list(cfg.occ_kinds)))
        active = np.ones(t, bool)
        if rng.random() < cfg.p_window:
            n = max(1, int(round(rng.uniform(*cfg.window_s) * cfg.fps)))
            a = int(rng.integers(0, max(1, t - n + 1)))
            active = np.zeros(t, bool)
            active[a:a + n] = True
            params["window"] = [a, min(t, a + n)]
        if kind == "block":
            side = str(rng.choice(SIDES))
            mask = block_mask(frac, side)
            colour = np.array(BLOCK_COLOUR, np.float32)
            params.update(occlusion="block", side=side)
        else:
            mask = blob_mask(frac, rng)
            colour = None
            params.update(occlusion="blob")
        vis = visible_fraction(mask)
        for i in np.flatnonzero(active):
            c = colour if colour is not None else _skin(crops[i])
            out[i][mask] = c.astype(np.uint8)
            visible[i] = vis
        params["occluded_fraction"] = round(1.0 - vis, 4)

    # 3. blur / jpeg (detail loss, the mouth is still "visible")
    if rng.random() < cfg.p_blur:
        s = float(rng.uniform(*cfg.blur_sigma))
        for i in range(t):
            out[i] = cv2.GaussianBlur(out[i], (0, 0), s)
        params["blur_sigma"] = round(s, 3)
    if rng.random() < cfg.p_jpeg:
        q = int(rng.integers(cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1))
        for i in range(t):
            ok, buf = cv2.imencode(".jpg", out[i][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
            out[i] = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
        params["jpeg_quality"] = q

    # 4. frame drops (stream freezes / lost face): repeat the previous kept frame
    if rng.random() < cfg.p_drop:
        rate = float(rng.uniform(*cfg.drop_rate))
        burst = rng.random() < cfg.p_burst
        gone = drop_pattern(t, rate, burst, cfg.burst_len, rng)
        for i in np.flatnonzero(gone):
            out[i] = out[i - 1]
        missing |= gone
        visible[gone] = 0.0
        params.update(drop_rate=round(rate, 3), burst=bool(burst), dropped=int(gone.sum()))

    return out, {"face_px": face_px.astype(np.float32), "visible": visible, "missing": missing, "params": params}
