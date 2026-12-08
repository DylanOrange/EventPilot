"""Run RT-DETR on frames with dark or low-contrast annotated targets and save detections for F7 generation."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from PIL import Image

from .hidden import DATA, candidate_frames
from .rows import Sequence

MODEL, REVISION = "PekingU/rtdetr_r50vd", "df939e661d8c52e80608d1ec566561aabd25a4e7"
SCORE = .25


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--raw", type=Path, help="original downloads (the M3ED calibration)")
    p.add_argument("--dataset", required=True, choices=("peod", "m3ed", "dsec"))
    p.add_argument("--out", type=Path)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    import torch
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
    revision = REVISION if a.model == MODEL else None
    model = RTDetrForObjectDetection.from_pretrained(a.model, revision=revision).eval().to(a.device)
    processor = RTDetrImageProcessor.from_pretrained(a.model, revision=revision)
    out = a.out or DATA / "f7_detections" / f"{a.dataset}.jsonl.gz"
    out.parent.mkdir(parents=True, exist_ok=True)

    def run(batch, f):
        images = [Image.open(a.root / path).convert("RGB") for _, _, path in batch]
        inputs = processor(images=images, return_tensors="pt").to(a.device)
        with torch.inference_mode():
            pred = model(**inputs)
        sizes = torch.tensor([[im.height, im.width] for im in images], device=a.device)
        for (name, t, _), d in zip(batch, processor.post_process_object_detection(pred, threshold=SCORE, target_sizes=sizes)):
            f.write(json.dumps({"sequence": name, "time_us": t, "boxes": d["boxes"].cpu().tolist(),
                                "labels": d["labels"].cpu().tolist(), "scores": d["scores"].cpu().tolist()}) + "\n")

    with gzip.open(out, "wt") as f:
        batch = []
        for group in sorted(p for p in (a.root / a.dataset).iterdir() if p.is_dir()):
            for d in sorted(group.iterdir()):
                if not (d / "labels").is_dir():
                    continue
                seq = Sequence(a.root, a.dataset, group.name, d.name, a.raw)
                for t, frames, _, _ in candidate_frames(seq):
                    batch.append((seq.name, t, frames[-1]["path"]))
                    if len(batch) == a.batch:
                        run(batch, f)
                        batch = []
        if batch:
            run(batch, f)
    print(out)


if __name__ == "__main__":
    main()
