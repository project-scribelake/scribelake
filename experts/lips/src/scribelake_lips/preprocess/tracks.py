"""Follow ONE person through a video (face tracking).  OUR addition, not in the reference.

Why: the reference keeps one face per frame by a quirky rule (in practice the
LAST face in MediaPipe's list, see face.py).  With two people on screen that
choice can flip from one person to the other between frames, and the mouth
crop jumps between two mouths.

What we do instead, simply:
1. Every frame gives a list of faces (box + 4 points), see FaceDetector.detect_all.
2. Link faces into "tracks" (one track = one person on screen), frame by frame:
   a face joins a track if its box overlaps the track's last box enough
   (IoU >= MIN_IOU), or its centre is close (less than half a box width away),
   and the track was seen at most MAX_GAP_FRAMES frames ago.  Best overlaps are
   linked first; a face that fits no track starts a new one.
3. Inside each shot, choose the MAIN track: the one with the largest
   "screen presence" = sum over its frames of the box area (pixels).  So a big
   face that is on screen for a long time wins over a small or short one.
4. Frames where the main person is not seen become "no face" (None), so the
   normal gap filling and `face_present` handle them.

Tracks never continue across a scene cut (a new shot = new tracks).

IoU ("intersection over union") = overlap area / area covered by either box;
1 = same box, 0 = no overlap.  MIN_IOU = 0.3 and the 2 s gap are OUR choices
(simple, common values for slow-moving talking heads).  Known limits: if one
person leaves and another person appears at the same spot within 2 s, they are
joined into one track; "biggest on screen" is not always the person speaking.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_IOU = 0.3  # our choice (see module docstring)
MAX_GAP_FRAMES = 50  # our choice: 2 s at 25 fps; a person may look away this long and keep their track


@dataclass
class Face:
    """One face found in one frame."""

    box: np.ndarray  # [4] float: x, y, width, height in pixels
    points: np.ndarray  # [4, 2] int: right eye, left eye, nose tip, mouth centre (like the reference)
    score: float = 1.0  # detector confidence


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap of two (x, y, w, h) boxes: 0 (none) .. 1 (identical)."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return float(inter / union) if union > 0 else 0.0


def _close(a: np.ndarray, b: np.ndarray) -> bool:
    """True if the box centres are less than half a box width apart."""
    ca = np.array([a[0] + a[2] / 2, a[1] + a[3] / 2])
    cb = np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])
    return float(np.linalg.norm(ca - cb)) < 0.5 * max(a[2], b[2])


def link_tracks(faces_per_frame: list[list[Face]], shots: list[tuple[int, int]] | None = None,
                min_iou: float = MIN_IOU, max_gap: int = MAX_GAP_FRAMES) -> list[np.ndarray]:
    """Give every face a track number.

    Output: one int array per frame, `ids[t][k]` = track of face k in frame t.
    Tracks restart at every shot start in `shots` (default: one shot).
    """
    n = len(faces_per_frame)
    shot_starts = {s for s, _ in (shots or [(0, n)])}
    ids: list[np.ndarray] = []
    last_box: dict[int, np.ndarray] = {}  # track id -> its latest box
    last_seen: dict[int, int] = {}  # track id -> frame where it was last seen
    next_id = 0
    for t, faces in enumerate(faces_per_frame):
        if t in shot_starts:  # new shot: forget all open tracks
            last_box, last_seen = {}, {}
        open_tracks = [k for k in last_box if t - last_seen[k] <= max_gap]
        # every (overlap, track, face) pair that is allowed to link
        pairs = []
        for j, face in enumerate(faces):
            for k in open_tracks:
                overlap = iou(last_box[k], face.box)
                if overlap >= min_iou or _close(last_box[k], face.box):
                    pairs.append((overlap, k, j))
        pairs.sort(key=lambda p: (-p[0], p[1], p[2]))  # best overlap first
        frame_ids = np.full(len(faces), -1, dtype=np.int64)
        used_tracks = set()
        for _, k, j in pairs:
            if frame_ids[j] == -1 and k not in used_tracks:
                frame_ids[j] = k
                used_tracks.add(k)
        for j in range(len(faces)):
            if frame_ids[j] == -1:  # nobody fits: a new person
                frame_ids[j] = next_id
                next_id += 1
        for j, face in enumerate(faces):
            last_box[int(frame_ids[j])] = np.asarray(face.box, dtype=np.float64)
            last_seen[int(frame_ids[j])] = t
        ids.append(frame_ids)
    return ids


def choose_main_tracks(faces_per_frame: list[list[Face]], ids: list[np.ndarray],
                       shots: list[tuple[int, int]] | None = None) -> np.ndarray:
    """Pick the main person per shot.  Returns [T] int: track id used in each frame, -1 = none.

    Rule: inside a shot, the track with the largest sum of box areas wins
    (ties: the lower track id, i.e. the one that appeared first).
    """
    n = len(faces_per_frame)
    chosen = np.full(n, -1, dtype=np.int64)
    for start, stop in shots or [(0, n)]:
        presence: dict[int, float] = {}
        for t in range(start, stop):
            for face, k in zip(faces_per_frame[t], ids[t]):
                presence[int(k)] = presence.get(int(k), 0.0) + float(face.box[2] * face.box[3])
        if not presence:
            continue
        main = min(presence, key=lambda k: (-presence[k], k))
        for t in range(start, stop):
            if main in ids[t]:
                chosen[t] = main
    return chosen


def main_person_landmarks(faces_per_frame: list[list[Face]], shots: list[tuple[int, int]] | None = None
                          ) -> tuple[list[np.ndarray | None], np.ndarray]:
    """Points of the main person per frame (None where they are not seen) + track id per frame."""
    ids = link_tracks(faces_per_frame, shots)
    chosen = choose_main_tracks(faces_per_frame, ids, shots)
    landmarks: list[np.ndarray | None] = []
    for t, faces in enumerate(faces_per_frame):
        if chosen[t] < 0:
            landmarks.append(None)
        else:
            j = int(np.flatnonzero(ids[t] == chosen[t])[0])
            landmarks.append(np.asarray(faces[j].points))
    return landmarks, chosen
