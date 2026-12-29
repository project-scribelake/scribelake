"""Step 1 of the lips pipeline: video file -> list of RGB pictures (frames).

What happens, simply:
1. `probe_video` asks ffprobe how big the pictures are and how many come per second.
2. `iter_frames` asks ffmpeg to decode the video and send us raw pictures
   (3 bytes per pixel: red, green, blue) through a pipe, one frame at a time.
   We never hold the whole video in memory here, so long YouTube videos are fine.

Frame rate.  The lip-reading model (Auto-AVSR) was trained on LRS3 clips at
25 frames per second (auto_avsr/preparation/preprocess_lrs2lrs3.py lines 223
and 293: `video_fps=25`).  The reference reads a video with
`torchvision.io.read_video(path, pts_unit="sec")` and keeps every decoded frame;
it never changes the frame rate (auto_avsr/preparation/data/data_module.py,
`load_video`).  We do the same when the video already is 25 fps (every frame is
passed through, nothing dropped or repeated).  For other rates (30, 50, 60 fps,
variable-rate phone videos) we add ffmpeg's `fps=25` filter, which picks the
nearest frame for each 1/25 s step.  This is OUR addition (the reference would
just feed e.g. 30 fps frames to a 25 fps model, so mouths move too slowly).

Other small differences from the reference, on purpose:
- ffmpeg turns phone videos the right way up (rotation metadata); PyAV, used
  by torchvision, does not.
- Frame times are `index / 25` seconds, counted from the first frame.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np

# Frame rate the Auto-AVSR model expects (LRS3 is 25 fps; see module docstring).
MODEL_FPS = 25


@dataclass
class VideoInfo:
    """Basic facts about a video file (from ffprobe)."""

    width: int  # picture width in pixels, after rotation
    height: int  # picture height in pixels, after rotation
    source_fps: float  # frames per second stored in the file (0.0 if unknown)
    duration_s: float  # length in seconds (0.0 if unknown)


@dataclass
class VideoFrames:
    """All decoded frames of a (short) video, held in memory."""

    frames: np.ndarray  # [T, H, W, 3] uint8, RGB
    times: np.ndarray  # [T] float64, seconds from the first frame
    fps: float  # frame rate of `frames`
    info: VideoInfo


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True)
    except FileNotFoundError as e:
        raise RuntimeError(f"{cmd[0]} was not found on PATH") from e


def probe_video(path: str | Path) -> VideoInfo:
    """Ask ffprobe for the size, frame rate and length of the first video stream.

    Raises FileNotFoundError if the file is missing and RuntimeError if it has no
    video stream or ffprobe cannot read it.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"video file not found: {path}")
    result = _run([
        "ffprobe", "-v", "error", "-select_streams", "V:0",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,duration:"
        "stream_side_data=rotation:stream_tags=rotate:format=duration",
        "-of", "json", str(path),
    ])
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {result.stderr.decode(errors='replace').strip()}")
    data = json.loads(result.stdout.decode() or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"no video stream found in {path}")
    s = streams[0]
    width, height = int(s["width"]), int(s["height"])

    # Phone videos often say "rotate by 90 degrees"; ffmpeg then swaps width and height.
    rotation = 0.0
    for side in s.get("side_data_list") or []:
        if "rotation" in side:
            rotation = float(side["rotation"])
    if "rotate" in (s.get("tags") or {}):
        rotation = float(s["tags"]["rotate"])
    if int(round(abs(rotation))) % 180 == 90:
        width, height = height, width

    def _rate(text: str | None) -> float:
        try:
            r = Fraction(text)
            return float(r) if r > 0 else 0.0
        except (TypeError, ValueError, ZeroDivisionError):
            return 0.0

    fps = _rate(s.get("r_frame_rate")) or _rate(s.get("avg_frame_rate"))
    duration = s.get("duration") or (data.get("format") or {}).get("duration") or 0.0
    return VideoInfo(width=width, height=height, source_fps=fps, duration_s=float(duration))


def _ffmpeg_command(path: Path, info: VideoInfo, fps: float) -> list[str]:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:V:0"]
    if abs(info.source_fps - fps) < 1e-6:
        # Same rate as the model wants: keep every decoded frame, like the reference.
        cmd += ["-fps_mode", "passthrough"]
    else:
        # Our addition: resample to the model rate (nearest frame per 1/fps step).
        cmd += ["-vf", f"fps={fps}"]
    # bilinear = the scaler setting PyAV (used by torchvision.io.read_video) uses for
    # its YUV -> RGB conversion, so the RGB pixels match the reference.
    cmd += ["-sws_flags", "bilinear", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    return cmd


def iter_frames(path: str | Path, fps: float = MODEL_FPS, info: VideoInfo | None = None) -> Iterator[np.ndarray]:
    """Yield the video's frames one by one, each [H, W, 3] uint8 RGB, at `fps`.

    Frame i is shown at time i / fps seconds.  Raises RuntimeError if ffmpeg fails.
    """
    path = Path(path)
    info = info or probe_video(path)
    frame_bytes = info.width * info.height * 3
    with tempfile.TemporaryFile() as err:
        try:
            proc = subprocess.Popen(_ffmpeg_command(path, info, fps), stdout=subprocess.PIPE, stderr=err)
        except FileNotFoundError as e:
            raise RuntimeError("ffmpeg was not found on PATH") from e
        finished = False
        try:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    finished = True  # end of video (a cut-off last frame is dropped)
                    break
                yield np.frombuffer(buf, dtype=np.uint8).reshape(info.height, info.width, 3)
        finally:
            if not finished and proc.poll() is None:  # the caller stopped early: stop ffmpeg
                proc.kill()
            proc.stdout.close()
            code = proc.wait()
        if finished and code != 0:
            err.seek(0)
            raise RuntimeError(f"ffmpeg failed to decode {path}: {err.read().decode(errors='replace').strip()}")


def read_video(path: str | Path, fps: float = MODEL_FPS) -> VideoFrames:
    """Decode the whole video into memory.  Use for short clips; long videos: `iter_frames`."""
    info = probe_video(path)
    frames = list(iter_frames(path, fps, info))
    array = np.stack(frames) if frames else np.zeros((0, info.height, info.width, 3), np.uint8)
    times = np.arange(len(frames), dtype=np.float64) / fps
    return VideoFrames(frames=array, times=times, fps=float(fps), info=info)
