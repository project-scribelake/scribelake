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

```mermaid
flowchart LR
    subgraph FE["Front End"]
        FE1["Login"]
        FE2["Upload"]
        FE3["Timeline"]
        FE4["Flags"]
        FE5["Search"]
    end

    API["REST API"]

    subgraph BE["Back End"]
        BE1["Request management"]
        BE2["Status"]
    end

    subgraph JOB["Background Job"]
        J1["Queue"] --> J2["Ingest"] --> J3["Expert models<br/>(voice, lips, music)"] --> J4["Cross-modal model"] --> J5["Policy profile"]
    end

    subgraph DATA["Data Layer"]
        D1["Lakehouse"]
        D2["Database"]
        D3["Video store"]
        D4["Training assets"]
    end

    FE --> API
    API --> BE
    API --> JOB
    BE --> DATA
    JOB --> DATA
```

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
