# EventPilot Dataset Guide

<p align="center">
  <img src="../assets/data_pipeline.png" alt="EventPilot Data Pipeline" width="100%">
</p>

The EventPilot benchmark is hosted on Hugging Face at [`dylanorange/EventPilot`](https://huggingface.co/datasets/dylanorange/EventPilot). The release is **self-contained**: it ships all question files together with every HDF5 event stream and RGB frame they reference in one unified format, so you do not need to download any of the eight source datasets separately.

## 1. Overview & Source Datasets

EventPilot contains **1,763,327 question-answer pairs** across **21 question types** organized into **6 driving-loop families** (**1,474,822** training and **288,505** test questions). Train and test splits are strictly separated at the **sequence level** so sequences never overlap.

| Dataset | Event Source | Train / Test Sequences | Train Questions | Test Questions | Total |
|---|---|---:|---:|---:|---:|
| **DSEC** (+ DSEC-3DOD) | Real (640×480) | 27 / 7 | 27,722 | 7,998 | 35,720 |
| **M3ED** | Real (1280×720 → 640×360) | 10 / 2 | 308,692 | 111,061 | 419,753 |
| **PEOD** | Real (1280×720 → 640×360) | 99 / 19 | 437,545 | 90,949 | 528,494 |
| **DDD20** | Real (DAVIS346, 346×260) | 19 / 5 | 27,354 | 4,992 | 32,346 |
| **EvTTC** | Real (1280×720 → 640×360) | 21 / 11 | 5,588 | 2,576 | 8,164 |
| **CoSEC** | Real (1200×624 → 600×312) | 8 / 4 | 13,548 | 4,067 | 17,615 |
| **nuScenes** | Simulated via v2e (640×360) | 780 / 70 | 148,597 | 14,304 | 162,901 |
| **Argoverse 2** | Simulated via v2e (640×360) | 766 / 84 | 505,776 | 52,558 | 558,334 |
| **Total** | **6 Real + 2 Simulated** | **1,730 / 202** | **1,474,822** | **288,505** | **1,763,327** |

## 2. Question Families & Types

| Family | Train / Test | Question Type | Example Question | Answer Type | Sources |
|---|---:|---|---|---|---|
| **1. 2D Object Motion** | 412,054 / 62,576 | Horizontal motion | Did target A move left, right, or stay about the same? | Choice | CoSEC, PEOD |
| | | Scale change | Did target A's box get larger, smaller, or stay the same? | Choice | CoSEC, PEOD |
| **2. 3D Object State** | 669,484 / 122,808 | Object class | What is target A? | Choice | CoSEC |
| | | Distance | How far is target A from our car? | Number (m) | CoSEC, DSEC |
| | | Closer target | Which is closer, target A or target B? | Choice | DSEC |
| | | Pair distance | How far apart are target A and target B? | Number (m) | DSEC |
| | | Heading | Is target A facing the same, opposite, or crossing direction? | Choice | DSEC, M3ED, nuScenes, AV2 |
| | | Ground speed | What was target A's average ground speed? | Number (m/s) | M3ED |
| | | Future distance change | How will the distance to target A change in 1 s? | Number (m) | M3ED |
| | | Motion state | Is target A moving or stationary? | Choice | CoSEC, M3ED |
| **3. Ego Motion & Interaction** | 168,484 / 41,066 | Ego motion | Was our car speeding up/slowing down, or how far did it turn? | Choice / Number (deg) | M3ED, nuScenes, AV2 |
| | | Closing speed | How fast was target A approaching our car? | Number (m/s) | M3ED |
| | | Time to collision | How many seconds until we reach target A (or is TTC < 3 s)? | Number (s) / Choice | EvTTC |
| **4. Traffic Events** | 94,084 / 17,293 | Lane entry | Did target A move from a neighboring lane into ours? | Choice | AV2 |
| | | Path entry | Did target A enter our driving path ahead? | Choice | M3ED |
| | | Occupancy conflict | Will our car and target A overlap within 3 s? | Choice | M3ED, AV2 |
| | | Emergence | Did target A newly emerge from behind another object? | Choice | M3ED, PEOD |
| | | Lane assignment | Which lane is target A in? | Choice | AV2 |
| **5. Ego Planning** | 109,040 / 15,125 | Waypoints | Predict six future positions of our car over the next 3 s. | 6 Waypoints (m) | M3ED, DDD20, nuScenes, AV2 |
| | | Future motion | Predict the speed and turning trend over the next 3 s. | JSON | M3ED, nuScenes, AV2 |
| **6. Hard-to-See Targets** | 21,676 / 29,637 | Presence & class | Is there a vehicle or person in region A (and which class)? | Choice | DSEC, M3ED, PEOD |

## 3. Directory Layout

After downloading from Hugging Face and extracting the tar archives into `data_root/`:

```text
EventPilot_data/
├── questions/
│   ├── train/<dataset>.jsonl            # Training questions (with sampling weights)
│   ├── test/<dataset>.jsonl             # All questions on held-out test sequences
│   ├── planning/train/<dataset>.jsonl   # Planner training questions (102,231 rows)
│   └── eval/
│       ├── eval.jsonl                   # Evaluation set: 4,608 questions (Clean / Real Adverse / Degraded)
│       ├── test.jsonl                   # Balanced test set: 9,088 questions (6 question families)
│       └── planning_test.jsonl          # Open-loop planning test set (Clean / Real Adverse / Degraded)
└── data_root/
    └── <dataset>/<group>/<sequence>/
        ├── events.h5                    # Event stream (or events_ds2.h5 for high-res sensors)
        └── rgb/NNNNNN.png|jpg           # Referenced RGB frames (or APS grayscale for DDD20)
```

Frames not referenced by any question, raw per-sequence annotations (3D boxes, tracks, LiDAR, poses), and raw downloads of the source datasets are not included in the release.

## 4. Evaluation Sets

Three curated evaluation lists live in `questions/eval/` and can be evaluated directly with `scripts/evaluate.sh`:

1. **`eval.jsonl` (4,608 questions, Imaging Robustness):** Tests real-event questions with adverse recordings across three matched parts sharing identical groups and answer distributions:
   - **Clean:** Normal clear RGB frames.
   - **Real Adverse:** Naturally dark, backlit, or overexposed recordings.
   - **Degraded:** Clean frames corrupted with synthetic low light, overexposure, or motion blur.
2. **`test.jsonl` (9,088 questions, Broad Capability):** Class-balanced evaluation across all six driving-loop families, with blank-frame guessable questions filtered out.
3. **`planning_test.jsonl` (Open-Loop Planning):** Trajectory planning on nuScenes, Argoverse 2, M3ED, and DDD20 conditioned only on a navigation command (without ego status), across **Clean**, **Real Adverse** (M3ED & DDD20), and **Degraded** parts. For evaluation with ego status, the full `E1` rows in `questions/test/<dataset>.jsonl` provide both `question` (with ego status) and `question_no_ego` (navigation command only).

Synthetic degradations use a fixed per-question seed (`degradation.seed`), ensuring every evaluated model sees the exact same degraded pixels.

## 5. Further Information

- **File formats, JSONL schema, `task` ID mapping, and scoring rules:** See [`docs/benchmark_details.md`](benchmark_details.md).
- **Benchmark construction code & methodology:** The full conversion and question-generation pipeline is released in [`dataprep/`](../dataprep/README.md) (`dataprep/convert/` and `dataprep/questions/`), with complete design details, filtering criteria, and sampling weights documented in the [paper](https://eventpilot-drive.github.io/EventPilot.pdf) and supplementary material.
- **Licensing:** EventPilot question annotations are released under CC BY-NC-SA 4.0, and the derived media follow the non-commercial research licenses of the source datasets listed on the [Hugging Face dataset page](https://huggingface.co/datasets/dylanorange/EventPilot).
