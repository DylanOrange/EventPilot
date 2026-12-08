"""Evaluate a checkpoint on a test list (sharded across GPUs, then merged); see scripts/evaluate.sh."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from eventpilot import degradation, scoring
from eventpilot.bank import read_list
from eventpilot.dataset import QuestionDataset, first, worker_threads
from eventpilot.model import EventPilot
from eventpilot.model.eventpilot import encode

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class Prepared(Dataset):
    """All CPU work of one question, including the RGB degradation, in the loader processes."""

    def __init__(self, dataset: QuestionDataset, processor, order: list[int], rgb: bool) -> None:
        self.dataset, self.processor, self.order, self.rgb = dataset, processor, order, rgb

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, n: int):
        i = self.order[n]
        sample = self.dataset[i]
        row = sample["row"]
        images = EventPilot.render(sample, degradation.test_params(row.get("degradation")), "cpu", self.rgb)
        return i, sample, images, encode(self.processor, sample, images, row["question"])


def run_shard(args, shard_path: Path) -> None:
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = EventPilot.build(args.qwen, cfg["plan_head"], cfg["lora_rank"], cfg["lora_alpha"], device)
    model.load_trained_state(state["model"])
    model.eval()
    rows = read_list(args.list)
    dataset = QuestionDataset(rows, args.data_root, max_side=cfg["image_max_side"])
    order = list(range(len(rows)))[args.shard::args.num_shards]
    loader = DataLoader(Prepared(dataset, model.processor, order, cfg["rgb"]), batch_size=1, collate_fn=first, num_workers=args.workers,
                        prefetch_factor=4 if args.workers else None, worker_init_fn=worker_threads)
    records, start = [], time.time()
    for n, (i, sample, images, encoded) in enumerate(loader):
        encoded = {k: v.to(device, non_blocking=True) for k, v in encoded.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            records.append((i, model.answer(sample, images, encoded)))
        if n % 50 == 0:
            print(f"shard {args.shard}: {n}/{len(order)} {(n + 1) / (time.time() - start):.2f} questions/s", flush=True)
    tmp = shard_path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(records))
    tmp.rename(shard_path)


def merge(args, shard_dir: Path, out_dir: Path, name: str) -> None:
    paths = [shard_dir / f"shard_{s:04d}.pkl" for s in range(args.num_shards)]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} shards missing, e.g. {missing[:5]}")
    rows = read_list(args.list)
    predictions = dict(r for p in paths for r in pickle.loads(p.read_bytes()))
    if sorted(predictions) != list(range(len(rows))):
        raise ValueError("the shards do not cover the list exactly once")
    with (out_dir / f"predictions_{name}.jsonl").open("w") as f:
        for i, row in enumerate(rows):
            f.write(json.dumps({"id": row["id"], "dataset": row["dataset"], "task": row["task"],
                                "variant": row.get("variant"), "part": row["part"], "answer": row["answer"],
                                "prediction": predictions[i]}) + "\n")
    scores = scoring.summarize((row, predictions[i]) for i, row in enumerate(rows))
    (out_dir / f"scores_{name}.json").write_text(json.dumps(scores, indent=1))
    for part, value in scores["parts"].items():
        print(f"{name} {part}: {100 * value:.1f}", flush=True)
    if scores["average"] is not None:
        print(f"{name} families: " + " ".join(f"{k} {100 * v:.1f}" for k, v in scores["families"].items())
              + f" | average {100 * scores['average']:.1f}", flush=True)
    for dataset, parts in scores["planning"].items():
        print(f"{name} {dataset} L2 avg (m): " + " ".join(f"{p} {v['avg']:.2f}" for p, v in parts.items()
                                                          if v["avg"] is not None), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--list", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--data-root", default=os.environ.get("EVENTPILOT_DATA"))
    p.add_argument("--qwen", default=os.environ.get("QWEN_PATH", "Qwen/Qwen3.5-9B"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=6, help="loader processes")
    p.add_argument("--merge", action="store_true")
    args = p.parse_args()
    name = Path(args.list).stem
    out_dir = Path(args.output)
    shard_dir = out_dir / f"shards_{name}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge(args, shard_dir, out_dir, name)
        return
    shard_path = shard_dir / f"shard_{args.shard:04d}.pkl"
    if not shard_path.exists():
        run_shard(args, shard_path)


if __name__ == "__main__":
    main()
