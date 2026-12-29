"""Step 0: run the ORIGINAL Auto-AVSR lip reader on a few GRID videos.

Run:  .venv/Scripts/python scripts/reference_run.py [--count 5]
Needs: data/reference/auto_avsr (the cloned original code), data/weights/READY,
       data/grid/READY, and the "reference" extra installed.

Nothing here is our own model code: every step calls the original code, in
the same order as its tutorial `tutorials/inference.ipynb`
(InferencePipeline with detector="mediapipe"):
  1. read the video as RGB frames               (torchvision.io.read_video)
  2. find 4 face points per frame               (preparation/detectors/mediapipe/detector.py)
  3. fill in missing frames, smooth, align to the mean face, cut 96x96 mouth
                                                (preparation/detectors/mediapipe/video_process.py,
                                                 VideoProcess(convert_gray=False))
  4. /255, centre crop 88, grey, normalise      (datamodule/transforms.py VideoTransform("test"))
  5. front-end -> proj_encoder -> encoder -> beam search (lightning.py ModelModule.forward)
We only add "taps": we keep every in-between result and save it, so our own
rebuild (workers 2 and 3) can be compared number by number.

Output (git-ignored): data/reference_outputs/<video_id>.npz and .json,
described in data/reference_outputs/README.txt, and the marker READY.
"""

import argparse
import copy
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data" / "reference" / "auto_avsr"
CKPT = ROOT / "data" / "weights" / "vsr_trlrs2lrs3vox2avsp_base.pth"
GRID = ROOT / "data" / "grid" / "s14"
OUT = ROOT / "data" / "reference_outputs"

BEAM_SIZE = 40      # get_beam_search_decoder defaults in lightning.py
CTC_WEIGHT = 0.1
LM_WEIGHT = 0.0     # no language model
PENALTY = 0.0       # length bonus weight


def wer(ref: str, hyp: str) -> tuple:
    """Word error rate: (word edits needed to turn hyp into ref) / (words in ref)."""
    r, h = ref.lower().split(), hyp.lower().split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


def read_video(path: Path):
    """Step 1, exactly as the tutorial: torchvision.io.read_video(..., pts_unit="sec").

    Newer torchvision versions removed read_video; then we fall back to PyAV,
    the library read_video itself used, decoding every frame to RGB 24-bit.
    """
    import torchvision

    if hasattr(torchvision.io, "read_video"):
        try:
            video, _, info = torchvision.io.read_video(str(path), pts_unit="sec")
            return video.numpy(), float(info.get("video_fps", 0.0)), "torchvision.io.read_video(pts_unit='sec')"
        except Exception as exc:  # removed backend etc.
            print(f"  torchvision.io.read_video failed ({exc!r}), using PyAV")
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate)
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
    return np.stack(frames), fps, "av (PyAV) decode, frame.to_ndarray(format='rgb24')"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=5)
    args_cli = parser.parse_args()

    sys.path.insert(0, str(REF))  # the original code imports "espnet", "datamodule", ...
    import argparse as ap
    import cv2
    import mediapipe
    import torchvision

    from datamodule.transforms import VideoTransform
    from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
    from lightning import ModelModule, get_beam_search_decoder
    from preparation.detectors.mediapipe.detector import LandmarksDetector
    from preparation.detectors.mediapipe.video_process import VideoProcess

    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)

    # the model, as in InferencePipeline.__init__
    model_args = ap.Namespace(modality="video")
    t0 = time.perf_counter()
    module = ModelModule(model_args)
    state = torch.load(str(CKPT), map_location="cpu", weights_only=True)
    module.model.load_state_dict(state)
    module.eval()
    load_s = time.perf_counter() - t0
    model = module.model

    landmarks_detector = LandmarksDetector()
    video_process = VideoProcess(convert_gray=False)
    video_transform = VideoTransform(subset="test")

    truth = dict(line.split(" ", 1) for line in (GRID / "sentences.txt").read_text().splitlines() if line)
    ids = sorted(truth)[: args_cli.count]
    summary = []
    for vid in ids:
        path = GRID / f"{vid}.mpg"
        print(f"{vid}: {truth[vid]}")
        timings = {}

        t = time.perf_counter()
        frames, fps, reader = read_video(path)                     # T x H x W x 3 uint8 RGB
        timings["read_video_s"] = time.perf_counter() - t

        # step 2: the detector's __call__ tries full range first, short range if nothing found.
        # We call its two halves ourselves only to record WHICH one was used; same result.
        t = time.perf_counter()
        raw = landmarks_detector.detect(frames, landmarks_detector.full_range_detector)
        detector_used = "full_range (model_selection=1)"
        if all(lm is None for lm in raw):
            raw = landmarks_detector.detect(frames, landmarks_detector.short_range_detector)
            detector_used = "short_range (model_selection=0)"
        timings["detect_s"] = time.perf_counter() - t
        detected = np.array([lm is not None for lm in raw])
        raw_arr = np.stack([lm if lm is not None else np.full((4, 2), -1) for lm in raw]).astype(np.int64)

        # step 3 (VideoProcess changes the list in place, so give it a copy)
        t = time.perf_counter()
        filled = video_process.interpolate_landmarks(copy.deepcopy(raw))
        crops = video_process(frames, copy.deepcopy(raw))          # T x 96 x 96 x 3 uint8
        timings["crop_s"] = time.perf_counter() - t

        # step 4
        x = torch.tensor(crops).permute((0, 3, 1, 2))              # T x 3 x 96 x 96
        x = video_transform(x)                                     # T x 1 x 88 x 88 float

        # step 5, same calls as ModelModule.forward, with taps
        t = time.perf_counter()
        with torch.no_grad():
            front = model.frontend(x.unsqueeze(0))                 # 1 x T x 512
            proj = model.proj_encoder(front)                       # 1 x T x 768
            enc, _ = model.encoder(proj, None)                     # 1 x T x 768
            ctc_logp = model.ctc.log_softmax(enc)                  # 1 x T x 5049
        timings["network_s"] = time.perf_counter() - t

        t = time.perf_counter()
        with torch.no_grad():
            beam = get_beam_search_decoder(model, module.token_list, ctc_weight=CTC_WEIGHT,
                                           lm_weight=LM_WEIGHT, penalty=PENALTY, beam_size=BEAM_SIZE)
            nbest = beam(enc.squeeze(0))
            best = nbest[0].asdict()
        timings["beam_search_s"] = time.perf_counter() - t
        yseq = np.array(list(map(int, best["yseq"])), dtype=np.int64)  # <sos> ... <eos>
        text = module.text_transform.post_process(torch.tensor(yseq[1:])).replace("<eos>", "")

        # decoder logits for the chosen words (teacher forcing on yseq[:-1])
        with torch.no_grad():
            ys_in = torch.tensor(yseq[:-1]).unsqueeze(0)
            ys_mask = subsequent_mask(ys_in.size(1)).unsqueeze(0)
            dec_logits, _ = model.decoder(ys_in, ys_mask, enc, None)   # 1 x L x 5049
        timings["total_s"] = sum(timings.values())

        errors, nref = wer(truth[vid], text)
        np.savez_compressed(
            OUT / f"{vid}.npz",
            frames_rgb_shape=np.array(frames.shape),
            landmarks_raw=raw_arr,
            landmarks_detected=detected,
            landmarks_filled=np.stack(filled).astype(np.float64),
            mouth_crops_uint8=crops,
            model_input=x.numpy(),
            frontend_out=front.squeeze(0).numpy(),
            proj_out=proj.squeeze(0).numpy(),
            encoder_out=enc.squeeze(0).numpy(),
            ctc_log_probs=ctc_logp.squeeze(0).numpy(),
            decoder_logits=dec_logits.squeeze(0).numpy(),
            token_ids=yseq,
        )
        info = {
            "video_id": vid,
            "video_file": str(path.relative_to(ROOT)).replace("\\", "/"),
            "text": text,
            "true_sentence": truth[vid],
            "word_errors": errors,
            "ref_words": nref,
            "wer": errors / nref,
            "beam_score": float(best["score"]),
            "beam_scores": {k: float(v) for k, v in best["scores"].items()},
            "fps": fps,
            "frame_count": int(frames.shape[0]),
            "frame_size_hw": [int(frames.shape[1]), int(frames.shape[2])],
            "frames_detected": int(detected.sum()),
            "detector": f"mediapipe face_detection, {detector_used}, min_detection_confidence=0.5",
            "video_reader": reader,
            "crop": {"aligned_frame": [256, 256], "mouth_patch": [96, 96], "center_crop": 88,
                     "window_margin": 12, "mouth_points_idx": [3, 4], "convert_gray_in_crop": False,
                     "grayscale": "torchvision.transforms.Grayscale after CenterCrop"},
            "normalisation": {"scale": "x / 255", "mean": 0.421, "std": 0.165},
            "decoding": {"beam_size": BEAM_SIZE, "ctc_weight": CTC_WEIGHT, "lm": "off",
                         "lm_weight": LM_WEIGHT, "length_bonus": PENALTY,
                         "decoder_weight": 1 - CTC_WEIGHT, "pre_beam_score_key": "decoder"},
            "timings_cpu_s": timings,
            "model_load_s": load_s,
            "torch_threads": torch.get_num_threads(),
        }
        (OUT / f"{vid}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"  -> {text!r}   WER {errors}/{nref}   {timings['total_s']:.1f} s")
        summary.append(info)

    env = {
        "command": "scripts/reference_run.py --count %d" % args_cli.count,
        "checkpoint": CKPT.name,
        "reference_commit": (ROOT / "data" / "reference" / "COMMIT.txt").read_text().split("commit : ")[1].split()[0],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "mediapipe": mediapipe.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "cpu": platform.processor(),
        "videos": [
            {k: s[k] for k in ("video_id", "text", "true_sentence", "wer")} | {"total_s": s["timings_cpu_s"]["total_s"]}
            for s in summary
        ],
        "mean_wer": sum(s["word_errors"] for s in summary) / sum(s["ref_words"] for s in summary),
    }
    (OUT / "summary.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    (OUT / "READY").touch()
    print(f"mean WER {env['mean_wer']:.3f}; outputs in {OUT}")


if __name__ == "__main__":
    main()
