# Data Format & Scoring Reference

This document is a developer reference for reading EventPilot's HDF5 event streams and JSONL question files, mapping internal `task` IDs, and reproducing the scoring rules. For an overview of the benchmark and evaluation sets, see [`docs/data.md`](data.md).

## 1. Event & Frame Files

All media paths stored in the JSONL files are relative to `EVENTPILOT_DATA` (`data_root/`).

- **HDF5 event streams (`events.h5`, `events_ds2.h5`):** Store `events/x`, `events/y` (pixel coordinates), `events/t` (non-decreasing microseconds), `events/p` (`0` = darker, `1` = brighter), a millisecond lookup index `ms_to_idx`, and metadata attributes `width`, `height`, and `t_offset`. High-resolution sensors (M3ED, PEOD, EvTTC, CoSEC) use 2× downsampled `events_ds2.h5` files.
- **Dataset-specific handling:**
  - **DSEC:** Uses `rectify_map.h5` for on-the-fly event rectification and adds `t_offset` when `add_file_offset` is true.
  - **DDD20:** Camera is mounted upside down; rows set `inputs.rotate180: true` so both frames and events are rotated 180° on load.
- **Reference loaders:** See [`eventpilot/events.py`](../eventpilot/events.py), [`eventpilot/frames.py`](../eventpilot/frames.py), and [`eventpilot/dataset.py`](../eventpilot/dataset.py).

## 2. Question JSONL Schema

Each line of a `.jsonl` file is a self-contained JSON object:

```json
{
  "id": "ec2b16ab9aad5ec950cecaf6b15723fb",
  "dataset": "cosec",
  "split": "test",
  "sequence": "Village_Day_001",
  "time_us": 10615088,
  "task": "B1",
  "variant": null,
  "question": "At the current time, how far is target A from our car, in meters?\nOutput only the number with 1 decimal places, without units.",
  "answer": "16.0",
  "metric": "distance",
  "truth": 16.0,
  "inputs": {
    "frames": [
      {"path": "cosec/test/Village_Day_001/rgb/000088.png", "time_us": 10126433, "targets": []},
      {"path": "cosec/test/Village_Day_001/rgb/000089.png", "time_us": 10246733, "targets": []},
      {"path": "cosec/test/Village_Day_001/rgb/000091.png", "time_us": 10407941, "targets": []},
      {
        "path": "cosec/test/Village_Day_001/rgb/000093.png",
        "time_us": 10615088,
        "targets": [{"name": "A", "box": [131.86, 222.30, 342.97, 394.31]}]
      }
    ],
    "events": {
      "path": "cosec/test/Village_Day_001/events_ds2.h5",
      "window_us": [10115088, 10615088],
      "size": [600, 312]
    },
    "rgb_to_event": [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]]
  }
}
```

### Field Reference

| Field | Description |
|---|---|
| `id`, `dataset`, `split`, `sequence`, `time_us` | Sample ID, dataset (`dsec`, `m3ed`, `peod`, `ddd20`, `evttc`, `cosec`, `nuscenes`, `av2`), benchmark split (`train` / `test`), sequence name, and current timestamp $t$ (µs). |
| `task`, `variant` | Internal task code (see Section 3) and optional sub-variant (`C1`: `speed_trend`, `turn_angle`; `C3`: `ttc`, `under_3s`, plus `_no_box`; `F7`: `presence`, `class`). |
| `question`, `answer` | Prompt and reference answer text. |
| `question_no_ego` | *(Planning rows only)* Prompt omitting ego status (navigation command only). |
| `metric`, `truth`, `options` | Scoring type, ground-truth value, and valid option letters (for `choice`). |
| `evidence` | *(Planning rows only)* Current ego speed and yaw rate (`ego_state`). |
| `inputs.frames` | Four RGB frames with `path`, `time_us`, and per-frame `targets` (`name`, `box` `[x0, y0, x1, y1]` or `point` `[x, y]` in RGB pixels). |
| `inputs.events` | `path`, half-open `(start, end]` `window_us`, sensor `size`, and optional `rectify_map` / `add_file_offset`. |
| `inputs.rgb_to_event` | 3×3 matrix mapping RGB pixels to event-file pixels. |
| `inputs.rotate180` | Set for upside-down DDD20 recordings. |
| `weight` | *(Train rows only)* Precomputed per-question sampling weight used by `train.py`. |
| `part`, `degradation` | *(Eval lists only)* Imaging condition (`clean`, `real_adverse`, `degraded`) and deterministic RGB degradation spec (`kind`, `level`, `seed`). |

## 3. Task ID Mapping

The `task` field in the released JSONL files retains the original internal codes (so numbering is not consecutive across retained types). The leading letter (`A`–`F`) identifies the question family used during aggregation in [`eventpilot/scoring.py`](../eventpilot/scoring.py).

| Family | Prefix | `task` Codes |
|---|---|---|
| 1. 2D Object Motion | `A` | `A1` (Horizontal motion), `A2` (Scale change) |
| 2. 3D Object State | `B` | `B0` (Class), `B1` (Distance), `B3` (Closer target), `B4` (Pair distance), `B6` (Heading), `B8` (Ground speed), `B12` (Future distance change), `B13` (Motion state) |
| 3. Ego Motion & Interaction | `C` | `C1` (Ego motion), `C2` (Closing speed), `C3` (Time to collision) |
| 4. Traffic Events | `D` | `D1` (Lane entry), `D2` (Path entry), `D4` (Occupancy conflict), `D6` (Emergence), `D7` (Lane assignment) |
| 5. Ego Planning | `E` | `E1` (Waypoints), `E2` (Future motion) |
| 6. Hard-to-See Targets | `F` | `F7` (Presence & class) |

## 4. Scoring Rules

Evaluation metrics are implemented in [`eventpilot/scoring.py`](../eventpilot/scoring.py). Each evaluation part or family reports the macro-average accuracy over its `(dataset, task, variant)` groups.

| `metric` | Rule |
|---|---|
| `choice` | Exact match against valid option letter. |
| `json` | Parsed JSON dictionary equals `truth`. |
| `distance` | $\lvert \hat{y} - y \rvert \le 0.25\,\lvert y \rvert$ |
| `speed` | $\lvert \hat{y} - y \rvert \le 0.5\text{ m/s}$ if $\lvert y \rvert < 1$, else $\le 0.20\,\lvert y \rvert$ |
| `ttc` | $\lvert \hat{y} - y \rvert \le 0.20\,\lvert y \rvert$ |
| `distance_change` | $\lvert \hat{y} - y \rvert \le 1.0\text{ m}$ |
| `angle` | $\lvert \hat{y} - y \rvert \le 10.0^\circ$ |
| `trajectory` | ST-P3 L2 error (m): cumulative mean L2 over 1 s (first 2 waypoints), 2 s (first 4), 3 s (all 6), and their average. |

For dataset conversion and question-generation code, see [`dataprep/`](../dataprep/README.md); full methodology details (v2e simulation parameters, ground-truth thresholds, filtering criteria, and training sampling weights) are described in the [paper](https://eventpilot-drive.github.io/EventPilot.pdf) and supplementary material.
