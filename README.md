<div align="center">

<h1>EventPilot: Event Cameras for<br>Dynamic Driving Reasoning and Planning</h1>

<p>
  Dongyue Lu<sup>1,2</sup> &nbsp;&middot;&nbsp;
  Guian Fang<sup>1</sup> &nbsp;&middot;&nbsp;
  Ao Liang<sup>1</sup> &nbsp;&middot;&nbsp;
  Wei Chow<sup>1</sup><br>
  Lingdong Kong<sup>1,3</sup> &nbsp;&middot;&nbsp;
  Camille Simon Chane<sup>4</sup> &nbsp;&middot;&nbsp;
  Wei Tsang Ooi<sup>1,2</sup>
</p>

<p>
  <sup>1</sup>National University of Singapore &nbsp;&nbsp;
  <sup>2</sup>IPAL, CNRS IRL 2955, Singapore &nbsp;&nbsp;
  <sup>3</sup>CNRS@CREATE<br>
  <sup>4</sup>ETIS UMR 8051, CY Cergy Paris University, ENSEA, CNRS, France
</p>

[![Project Page](https://img.shields.io/badge/Project%20Page-EventPilot-2B74B9?logo=googlechrome&logoColor=white)](https://eventpilot-drive.github.io/)
[![Paper](https://img.shields.io/badge/Paper-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white)](https://eventpilot-drive.github.io/EventPilot.pdf)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/dylanorange/EventPilot)
[![Models](https://img.shields.io/badge/Checkpoints-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/dylanorange/EventPilot-models)
[![License](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)

<p><strong>A large-scale benchmark and vision-language model for<br>dynamic driving reasoning and planning with event cameras.</strong></p>

<img src="assets/teaser.png" alt="EventPilot Overview" width="100%">

</div>

## Overview

Short-horizon driving decisions depend on fine-grained motion: how fast a vehicle is approaching, whether a pedestrian is about to step into our path, or where the ego car will be three seconds from now. Conventional RGB frames lose these motion cues under low light, glare, and fast motion, whereas event cameras capture asynchronous brightness changes with microsecond temporal resolution and high dynamic range.

**EventPilot** brings event streams into a vision-language model for autonomous driving:

- **Large-Scale Benchmark (1.76M Q&A pairs, 21 types):** Covers six driving-loop question families (*2D Object Motion*, *3D Object State*, *Ego Motion & Interaction*, *Traffic Events*, *Ego Planning*, and *Hard-to-See Targets*). All answers are computed directly from geometric and physical ground truth (3D boxes, tracks, ego poses, HD maps, vehicle signals, and measured TTC) across **eight driving datasets** (six real event-camera datasets plus two large-scale datasets with simulated events).
- **Adverse-Condition Evaluation:** Tests the same question types across **Clean**, **Real Adverse** (night, glare, overexposure), and **Degraded** (low light, overexposure, motion blur) frames to quantify what events contribute when RGB degrades.
- **Single-Stage Event VLM & Planner:** Fuses an RVT event encoder into Qwen3.5-9B in a single training stage, with no separate event-language alignment stage, and supports open-loop trajectory planning via a lightweight waypoint head.

## Model Architecture

<p align="center">
  <img src="assets/architecture.png" alt="EventPilot Model Architecture" width="100%">
</p>

Given four RGB frames and the synchronized event stream over the same observation window, EventPilot grounds event motion in the pretrained VLM at two scales:

1. **Local Event Injection:** Samples multi-step RVT features at the exact image locations of the current frame's visual tokens, normalizes them, and adds them through a learnable scalar gate. This attaches motion directly to each object while preserving the VLM's pretrained token layout.
2. **Global Temporal Tokens:** Summarizes each 50 ms event step across the full field of view into one compact token to capture scene-level dynamics such as ego acceleration and turning.

During training, the Qwen3.5-9B vision encoder is kept frozen while the language model is adapted with LoRA, trained jointly with the RVT event encoder, fusion layers, and (for planning) waypoint head.

## Quick Start

### 1. Installation

Tested with Python 3.11 and CUDA 12.8:

```bash
conda create -n eventpilot python=3.11 -y
conda activate eventpilot
pip install -r requirements.txt
pip install huggingface_hub  # provides the `hf` CLI for downloading data and checkpoints
```

### 2. Data Preparation

The benchmark is hosted on [Hugging Face](https://huggingface.co/datasets/dylanorange/EventPilot). It is **self-contained**: every question, event file, and RGB frame is pre-packaged in a unified format (about 1.8 TB after extraction), so you do not need to download the eight source datasets separately.

```bash
hf download dylanorange/EventPilot --repo-type dataset --local-dir EventPilot_data
cd EventPilot_data
mkdir -p data_root
for f in data/*/*.tar; do tar -xf "$f" -C data_root; done
```

After extraction, the directory looks like this:

```text
EventPilot_data/
├── questions/
│   ├── train/<dataset>.jsonl            # Training questions (1.47M)
│   ├── test/<dataset>.jsonl             # Full test-sequence questions (289K)
│   ├── planning/train/<dataset>.jsonl   # Planner training questions (102K)
│   └── eval/
│       ├── eval.jsonl                   # Evaluation set (Clean / Real Adverse / Degraded)
│       ├── test.jsonl                   # Balanced test set (6 question families)
│       └── planning_test.jsonl          # Open-loop planning test set
└── data_root/
    └── <dataset>/<group>/<sequence>/    # HDF5 events, RGB frames, calibration
```

Set the environment variables before running evaluation or training:

```bash
export EVENTPILOT_DATA=/path/to/EventPilot_data/data_root
export QUESTIONS=/path/to/EventPilot_data/questions
export QWEN_PATH=/path/to/Qwen3.5-9B  # optional; defaults to Qwen/Qwen3.5-9B on Hugging Face
```

For dataset statistics, question families, and evaluation sets, see [`docs/data.md`](docs/data.md). For file formats, JSONL schema, and scoring rules, see [`docs/benchmark_details.md`](docs/benchmark_details.md).

To rebuild the questions from the original source datasets instead, see [`dataprep/README.md`](dataprep/README.md); training and evaluation do not need it.

### 3. Download Checkpoints

We release three trained checkpoints on [Hugging Face](https://huggingface.co/dylanorange/EventPilot-models):

```bash
hf download dylanorange/EventPilot-models --local-dir checkpoints
```

| Model | Checkpoint | Inputs | Config |
|---|---|---|---|
| **EventPilot (RGB + Event)** | `checkpoints/rgb_event/checkpoint.pt` | 4 RGB frames + events | [`configs/eventpilot.yaml`](configs/eventpilot.yaml) |
| **EventPilot (Event only)** | `checkpoints/event/checkpoint.pt` | Events only (targets drawn on gray frames) | [`configs/eventpilot_events.yaml`](configs/eventpilot_events.yaml) |
| **EventPilot Planner** | `checkpoints/planning/checkpoint.pt` | 4 RGB frames + events + waypoint head | [`configs/planning.yaml`](configs/planning.yaml) |

## Evaluation

`scripts/evaluate.sh` shards a question list across all visible GPUs (`NPROC` defaults to the GPU count from `nvidia-smi`), runs inference, and merges predictions and scores:

```bash
# Make sure EVENTPILOT_DATA and QUESTIONS are exported first
bash scripts/evaluate.sh checkpoints/rgb_event/checkpoint.pt "$QUESTIONS/eval/eval.jsonl" results/rgb_event
bash scripts/evaluate.sh checkpoints/rgb_event/checkpoint.pt "$QUESTIONS/eval/test.jsonl" results/rgb_event
bash scripts/evaluate.sh checkpoints/planning/checkpoint.pt "$QUESTIONS/eval/planning_test.jsonl" results/planning
```

To evaluate the event-only model, replace `checkpoints/rgb_event/checkpoint.pt` with `checkpoints/event/checkpoint.pt`.

Each run writes:
- `results/<run>/predictions_<list>.jsonl`: per-question model predictions
- `results/<run>/scores_<list>.json`: summary and per-group metrics

Scoring rules for every question type (multiple choice, tolerance-based numeric metrics, and ST-P3 trajectory L2 error) are implemented in [`eventpilot/scoring.py`](eventpilot/scoring.py).

## Benchmark Results

### Dynamic Driving Reasoning

Accuracy (%) of the released checkpoints on the **Evaluation Set** (`eval.jsonl`: Clean, Real Adverse, Degraded) and the **Test Set** (`test.jsonl`: average across the six question families):

| Model | Clean | Real Adverse | Degraded | Test Avg. |
|---|---:|---:|---:|---:|
| **EventPilot (RGB + Event)** | **72.6** | **71.4** | **69.5** | **68.4** |
| **EventPilot (Event only)** | 69.3 | 66.2 | 69.0 | 64.4 |

Per-family accuracy (%) on `test.jsonl`:

| Model | 2D Motion | 3D State | Ego & Interaction | Traffic Events | Planning | Hard-to-See |
|---|---:|---:|---:|---:|---:|---:|
| **EventPilot (RGB + Event)** | **70.7** | **69.8** | 75.8 | 65.6 | **39.3** | **89.3** |
| **EventPilot (Event only)** | 68.8 | 63.6 | **77.4** | **68.7** | 25.7 | 82.1 |

### Open-Loop Planning

Average trajectory L2 error (meters, averaged over 1 s, 2 s, and 3 s horizons) on `planning_test.jsonl`, conditioned **only on a navigation command** (without ego status):

| Dataset | Clean | Real Adverse | Degraded |
|---|---:|---:|---:|
| nuScenes | 0.73 | – | 0.87 |
| Argoverse 2 | 0.89 | – | 1.02 |
| M3ED | 0.73 | 0.56 | 0.81 |
| DDD20 | 3.83 | 4.90 | 3.53 |

## Training

### 1. Download RVT-B Pretrained Weights

The event encoder initializes from the official [RVT-B](https://github.com/uzh-rpg/RVT) weights trained on the Prophesee 1 Mpx dataset:

```bash
mkdir -p checkpoints
wget -O checkpoints/rvt-b.ckpt https://download.ifi.uzh.ch/rpg/RVT/checkpoints/1mpx/rvt-b.ckpt
```

### 2. Launch Training

Use `torchrun` with one of the three configs in `configs/`:

```bash
# RGB + Event reasoning model
torchrun --nproc-per-node 8 train.py --config configs/eventpilot.yaml --questions "$QUESTIONS" --output runs/rgb_event

# Event-only reasoning model
torchrun --nproc-per-node 8 train.py --config configs/eventpilot_events.yaml --questions "$QUESTIONS" --output runs/event

# RGB + Event planner with waypoint head
torchrun --nproc-per-node 8 train.py --config configs/planning.yaml --questions "$QUESTIONS" --output runs/planning
```

- **Multi-GPU scaling:** Gradient accumulation automatically adjusts to `--nproc-per-node` so the effective batch size stays fixed at 64 (as long as `64` is divisible by `nproc_per_node × samples_per_gpu`).
- **Checkpoints & Resuming:** Checkpoints are saved to `runs/<name>/step-XXXXXX/checkpoint.pt`. Pass `--resume <checkpoint.pt>` to continue an interrupted run.

## Repository Structure

```text
EventPilot/
├── assets/                   # Overview and architecture figures
├── configs/                  # Training configs (RGB+Event, Event-only, Planning)
├── dataprep/                 # Rebuilding the benchmark from the source datasets (optional)
├── docs/
│   ├── data.md               # Dataset guide (sources, task families, eval sets)
│   └── benchmark_details.md  # File formats, JSONL schema, task IDs, and scoring rules
├── eventpilot/
│   ├── bank.py               # Lazy JSONL index and question list reader
│   ├── dataset.py            # PyTorch Dataset assembling frames, events, and geometry
│   ├── degradation.py        # Low-light, overexposure, and motion-blur degradations
│   ├── events.py             # HDF5 event windowing and 50 ms histogram binning
│   ├── frames.py             # Frame loading, target overlays, and RGB-to-event mapping
│   ├── scoring.py            # Unified evaluation metrics across all 21 question types
│   └── model/                # EventPilot, RVT backbone, EventFusion, Qwen wrapper, PlanHead
├── scripts/
│   └── evaluate.sh           # Multi-GPU sharded evaluation launcher
├── train.py                  # Distributed training entry point
├── evaluate.py               # Sharded evaluation and result aggregation
└── requirements.txt          # Python dependencies
```

## Acknowledgements

EventPilot builds on [Qwen3.5](https://github.com/QwenLM), [RVT](https://github.com/uzh-rpg/RVT), and [v2e](https://github.com/SensorsINI/v2e). The benchmark is derived from [DSEC](https://dsec.ifi.uzh.ch/), [DSEC-3DOD](https://github.com/mickeykang16/Ev3DOD), [M3ED](https://m3ed.io/), [PEOD](https://arxiv.org/abs/2511.08140), [DDD20](https://sites.google.com/view/davis-driving-dataset-2020/home), [EvTTC](https://nail-hnu.github.io/EvTTC/), [CoSEC](https://cosec.org.cn/download/), [nuScenes](https://www.nuscenes.org/), and [Argoverse 2](https://www.argoverse.org/av2.html).

## Citation

If you find EventPilot useful in your research, please consider citing our [paper](https://eventpilot-drive.github.io/EventPilot.pdf):

```bibtex
@misc{lu2026eventpilot,
  title={EventPilot: Event Cameras for Dynamic Driving Reasoning and Planning},
  author={Dongyue Lu and Guian Fang and Ao Liang and Wei Chow and Lingdong Kong and Camille Simon Chane and Wei Tsang Ooi},
  year={2026},
  url={https://eventpilot-drive.github.io/}
}
```

## License

- **Code:** Released under the [Apache-2.0 License](LICENSE). `eventpilot/model/rvt.py` re-implements RVT (MIT License) and loads its released weights.
- **Data & Models:** Follow the non-commercial research licenses of the respective source datasets, listed on the [Hugging Face dataset page](https://huggingface.co/datasets/dylanorange/EventPilot).
