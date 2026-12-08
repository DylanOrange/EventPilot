# Building EventPilot from Source Datasets

This folder provides the full data-construction pipeline for readers who want to inspect how the benchmark was created or rebuild questions directly from the eight source datasets. It runs in two stages:

1. **Convert (`convert/`):** Standardizes each source download into one folder per sequence containing RGB frames, event streams, camera calibration, and ground-truth labels.
2. **Generate (`questions/`):** Computes question-answer pairs from the converted sequences in the exact released JSONL format and IDs.

Because later curation steps (sequence splits in `data/splits.json`, manual visual review, target-size filtering, sampling weights, and evaluation-set balancing; see [`docs/data.md`](../docs/data.md)) are shipped as fixed data, the generated questions form a superset of the released benchmark. Use `questions/compare.py` to verify that every released question is reproduced.

## Setup

Install the extra data-processing packages on top of the main environment:

```bash
pip install pandas pyarrow opencv-python numba
pip install nuscenes-devkit  # required for nuScenes conversion
```

To simulate events for nuScenes and Argoverse 2, also install [v2e](https://github.com/SensorsINI/v2e) and download its `SuperSloMo39.ckpt` checkpoint.

## 1. Download Source Datasets

| Dataset | What to download |
|---|---|
| [DSEC](https://dsec.ifi.uzh.ch/) | Train and test event, image, and calibration zip archives |
| [DSEC-3DOD](https://github.com/mickeykang16/Ev3DOD) | Released 3D box annotations ([Hugging Face](https://huggingface.co/datasets/mickeykang/DSEC-3DOD)) |
| [M3ED](https://m3ed.io/) | Car sequences (`<sequence>_data.h5` and `<sequence>_pose_gt.h5`) |
| [PEOD](https://arxiv.org/abs/2511.08140) | Event recordings (`.dat`), RGB frames, and 2D box annotations |
| [DDD20](https://sites.google.com/view/davis-driving-dataset-2020/home) | The 24 recordings listed in `data/convert_ddd20.json` |
| [EvTTC](https://nail-hnu.github.io/EvTTC/) | All sequences |
| [CoSEC](https://cosec.org.cn/download/) | Labelled training sequences (events, images, timestamps, intrinsics, depth, detections) |
| [nuScenes](https://www.nuscenes.org/) | `v1.0-trainval` metadata and `CAM_FRONT` sample and sweep images |
| [Argoverse 2](https://www.argoverse.org/av2.html) | Sensor dataset `train` and `val` logs, including each log's `map/` folder |

## 2. Convert Raw Recordings

### Real Event Datasets

Each converter writes sequences to `<root>/<dataset>/<group>/<sequence>/` with frames (`rgb/`), event files (`events.h5` and 2× downsampled `events_ds2.h5` for high-resolution sensors), `calib.json`, and `labels/` (DSEC keeps its native `images/` and `events/` layout; see [`docs/benchmark_details.md`](../docs/benchmark_details.md) for the exact file formats):

```bash
python -m dataprep.convert.dsec extract --zips <DSEC zips> --out <root>
python -m dataprep.convert.dsec labels --labels <DSEC-3DOD annotations> --calibration <DSEC calibration zips> --out <root>
python -m dataprep.convert.m3ed --raw <M3ED> --out <root>
python -m dataprep.convert.peod --raw <PEOD> --out <root>
python -m dataprep.convert.ddd20 --raw <DDD20> --out <root> [--md5 md5sums.txt]
python -m dataprep.convert.evttc --raw <EvTTC> --out <root>
python -m dataprep.convert.cosec --raw <CoSEC> --out <root>
```

### Simulated Event Datasets (nuScenes & Argoverse 2)

For nuScenes and Argoverse 2, events are simulated causally from front-camera frames with v2e in three steps (the first two run on CPU; the third runs on GPU):

```bash
# 1. Build scene manifest (frame paths, poses, calibration, day/night flag)
python -m dataprep.convert.v2e prepare --dataset nuscenes --raw <nuScenes> --out <root> --split train

# 2. Export per-scene frames, ego poses, annotations, and calibration
python -m dataprep.convert.v2e scene-files --dataset nuscenes --raw <nuScenes> --out <root> --split train

# 3. Run causal SuperSloMo interpolation and v2e event simulation (GPU)
python -m dataprep.convert.v2e simulate --dataset nuscenes --raw <nuScenes> --out <root> --split train \
    --slomo /path/to/SuperSloMo39.ckpt
```

Repeat with `--split val` and `--dataset av2` as needed. For full simulation settings (per-scene sensor parameter ranges, exposure compensation, night denoising, and exact v2e setup), see the paper and [`convert/v2e.py`](convert/v2e.py).

### M3ED 3D Boxes

M3ED does not ship 3D bounding boxes, so `convert/m3ed.py` only converts frames, events, and ego poses. To generate M3ED questions about other road users (`B6`, `B8`, `B12`, `B13`, `C2`, `D2`, `D4`, `D6`, `F7`), place your own tracked 3D boxes in each sequence as `labels/boxes3d.npy` (or `labels/boxes3d_filled.npy`, read first when present), stored as a NumPy structured array:

| Field | Type | Description |
|---|---|---|
| `t` | `uint64` | Timestamp in microseconds on the converted sequence clock |
| `track_id` | `uint32` | Unique object ID within the sequence |
| `class_id` | `uint8` | `0` = car, `1` = pedestrian |
| `x`, `y`, `z` | `float32` | Box center (m) in the left event camera frame (`x` right, `y` down, `z` forward) |
| `l`, `w`, `h` | `float32` | Box length (along heading), width, and height (m) |
| `yaw` | `float32` | Heading in the `x-z` plane (radians; `0` along `+z`, positive toward `+x`) |
| `score` | `float32` | Detection confidence (boxes with `source == 0` or `score >= 0.5` are used) |
| `source` | `uint8` | `0` = manual box, `1` = detector box |

## 3. Generate Questions

### Raw Annotation Layout (`--raw`)

Some generators read extra ground truth (DSEC-3DOD annotations, M3ED poses/calibration, nuScenes tables, Argoverse 2 annotations and HD maps) directly from `--raw <downloads>` using the following layout:

```text
<downloads>/
├── dsec3dod/<chunk>/<chunk>_fov_bbox_lidar_check.pkl
├── m3ed/<sequence>/<sequence>_{data,pose_gt}.h5
├── nuscenes/v1.0-trainval/*.json
└── av2/<split>/<log>/
```

### Run Question Generation

```bash
python -m dataprep.questions.build \
    --root <root> \
    --raw <downloads> \
    --splits dataprep/data/splits.json \
    --dataset m3ed \
    --tasks B8,B12,B13,C2 \
    --out generated/m3ed.jsonl
```

Available generators (each module's docstring documents the exact rule for its question types):

| Question Types | Datasets | Module |
|---|---|---|
| `A1`, `A2` | PEOD | `questions/motion2d.py` |
| `A1`, `A2`, `B0`, `B1`, `B13` | CoSEC | `questions/cosec.py` |
| `B1`, `B3`, `B4`, `B6` | DSEC | `questions/dsec.py` |
| `B6`, `B8`, `B12`, `B13`, `C2`, `D2`, `D4` | M3ED | `questions/m3ed.py` |
| `B6`, `D1`, `D4`, `D7` | Argoverse 2 (`B6` also nuScenes) | `questions/simulated.py` |
| `C1`, `E1`, `E2` | M3ED, nuScenes, Argoverse 2 (`E1` also DDD20) | `questions/ego.py` |
| `C3` | EvTTC | `questions/evttc.py` |
| `D6` | M3ED, PEOD | `questions/emergence.py` |
| `F7` | DSEC, M3ED, PEOD | `questions/hidden.py` |

### Hard-to-See Targets (`F7`)

Because `F7` selects annotated objects missed by an RGB detector, first run the RT-DETR detector (`PekingU/rtdetr_r50vd`) on GPU for each of `dsec`, `m3ed`, and `peod`:

```bash
python -m dataprep.questions.hidden_detect --root <root> --raw <downloads> --dataset peod
```

Detections are saved to `dataprep/data/f7_detections/` and read automatically by `questions/hidden.py`.

## 4. Verify Against Released Questions

Compare any generated `.jsonl` file against the released benchmark questions by ID:

```bash
python -m dataprep.questions.compare generated/m3ed.jsonl questions/train/m3ed.jsonl questions/test/m3ed.jsonl
```

The script verifies that every released question for the generated sequences and types matches field for field (excluding `split` and `weight`, which are assigned during final curation).
