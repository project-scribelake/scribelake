# ScribeLake v2

ScribeLake v2 is a video content auditing platform. Given a video, it automatically finds the moments that break a platform's content policy and reports each one with a start time, end time, violation type and confidence score.

It looks for three kinds of violations:

- **Copyrighted background music**
- **Banned spoken words**
- **Banned visuals**

A swappable **policy profile** (YouTube, or another platform) maps each finding to an action: **flag**, **warn** or **allow**.

> Status: early design. Tech choices below are suggestions, not decisions. Items marked **Open** are not yet settled.

## How it works

ScribeLake is built in three layers.

### 1. Expert models (isolated)

Three independent models, each useful on its own:

| Expert | Input | Output |
|---|---|---|
| Voice | Audio | Speech-to-text transcript with word-level timestamps |
| Lips | Video frames | Lip-reading text (video-to-text) |
| Music | Audio | Copyright matches for background music |

### 2. Cross-modal model

A model on top of the experts, trained on video, audio and text together. It checks whether the voice, text and lip evidence agree and produces **one verdict per moment**.

### 3. Platform

- **Storage:** lakehouse (PySpark, Delta Lake)
- **Backend:** Python, with a REST API and a background job queue
- **Front end:** web app with upload, a timeline of flags, clickable timestamps, phrase search and metrics

## Standard record format

Every finding, from any layer, is stored in one shared record shape:

| Field | Description |
|---|---|
| `video_id` | Identifier of the source video |
| `start` | Start time of the moment |
| `end` | End time of the moment |
| `modality` | Source modality (voice, lips, music, visual, cross-modal) |
| `violation_type` | Kind of violation found |
| `voice_evidence` | Evidence flag from the voice expert |
| `text_evidence` | Evidence flag from the text/transcript |
| `lip_evidence` | Evidence flag from the lips expert |
| `confidence` | Confidence score for the finding |

**Open:** exact field types, time units, and the full list of violation types.

## Architecture

![ScribeLake architecture diagram](docs/architecture.png)

## Research contributions

### Cross-modal freezing

During training, a layer in one modality is frozen only when (a) it is stable and (b) freezing it does not hurt the other modalities. Features from frozen layers are cached so they are not recomputed. The goal is to cut training time while keeping accuracy equal.

Prior art to compare against: AutoFreeze, Egeria, FreezeOut, UDI, OGM-GE.

**Open:** novelty is not yet proven; it needs to be shown against the methods above.

### Training dataset pipeline

A custom pipeline that builds a unique training dataset with three-evidence labels (voice, text, lips) and controlled hard cases, such as:

- Music playing over speech
- Background noise
- Dubbed audio

## Research opportunities (literature check, December 2026)

Result of a web literature check. Paper existence, titles and abstracts of the papers marked "read" were verified on arXiv. Everything else comes from search snippets and is **unverified**. "Not found" means a handful of searches found nothing, which is not proof that nobody has done it. Read the papers before writing any novelty claim.

### What is already published (do not claim as new)

| Idea | Prior work |
|---|---|
| Stability-based layer freezing | Egeria (read, https://arxiv.org/abs/2201.06227), AutoFreeze (https://arxiv.org/abs/2102.01386), SmartFRZ (https://arxiv.org/abs/2401.16720), FreezeOut |
| Caching the outputs of frozen layers | Egeria caches and prefetches them (read). AutoFreeze caches too. |
| Caching with data augmentation | Addressed for vision in https://arxiv.org/abs/2508.15033 (read). Whether it carries over to audio and transformers is **open**. |
| Lip or video features added to Whisper | Whisper-Flamingo (https://arxiv.org/abs/2406.10082), AV-HuBERT, Auto-AVSR |
| Reducing Whisper hallucination on non-speech | Calm-Whisper (https://arxiv.org/abs/2505.12969) |

**ICEFROG** (the framework named in the abstract) is "IceFrog: A Layer-Elastic Scheduling System for Deep Learning Training in GPU Clusters", IEEE TPDS 2025, https://tianweiz07.github.io/Papers/25-tpds.pdf. It is a cluster job scheduler that uses freezing as one tool. It is not a multimodal freezing criterion. Cite it loosely. Its text could not be read, so whether it covers SAM or a tensor pre-loader is unchecked.

### Possible contributions

| # | Contribution | Closest prior work | Novelty risk | Effort |
|---|---|---|---|---|
| 1 | **Cross-modal freezing gate**: freeze layer L of modality A only if A is stable and the other modality's loss does not rise. Nothing like it was found. The closest is UDI (https://arxiv.org/abs/2509.02281), which freezes an anchor modality for balance and not for training cost. | Egeria, UDI | Medium for the gate, high for the caching and generic framing | 3 to 4 weeks |
| 2 | **Layer-sensitivity map of the Whisper encoder**: which layers can be frozen without hurting WER or the fusion result. Also feeds #1. | Pashto fine-tuning study (read, https://arxiv.org/abs/2604.06507) | Low | 1 week |
| 3 | **Three-evidence benchmark** with per-slice results (music over speech, noise, dubbing). The separate pieces exist (MUSAN, lip-sync datasets), but the combination was not found. | MUSAN, lip-sync deepfake sets | Medium-low | 2 to 4 weeks |
| 4 | **Lip and audio disagreement** as a per-moment evidence signal for dubbed audio | LipFD, AV-Lip-Sync+ (unverified) | Medium | 2 to 3 weeks |
| 5 | **Calibrated per-moment confidence** for fused verdicts (the record needs a 0 to 1 score) | C-Whisper (unverified) | Medium | 1 to 2 weeks |
| 6 | **SAM with freezing** as an ablation: does SAM make stability-based freezing safer? | Unverified | Low as an ablation | 1 to 2 weeks |

### Risks found

- **Freezing may not pay off at base size.** A Pashto fine-tuning study (read) found a frozen encoder (2 of 6 layers) 14.76 WER points worse than full fine-tuning on whisper-base. Pashto is absent from Whisper's pretraining, so this may not carry over to English, but it must be measured early.
- **Fusion can lose to audio alone.** One benchmark snippet reported audio-visual fusion hurting on GRID. The core must beat each expert alone, so test this early.

## Roadmap

| Chunk | Scope |
|---|---|
| C1 | Standard record format and labels |
| C2 | Repository setup |
| C3 to C6 | The three expert models (voice, lips, music) |
| C7 to C12 | Cross-modal model and cross-modal freezing |
| C13 to C15 | Dataset pipeline |
| C16 to C17 | Policy profile and application |

## Open questions

- Final tech stack (all choices above are suggestions)
- Record schema details and violation taxonomy
- Which platforms beyond YouTube get policy profiles first
- Evaluation metrics and baselines for the freezing method
