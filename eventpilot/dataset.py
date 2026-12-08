"""Question rows as model inputs: frames, targets, event histograms and the image-to-event map."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import Dataset

from eventpilot.events import histogram_cells, num_steps
from eventpilot.frames import image_to_event, load_frames


def resolve(inputs: dict[str, Any], data_root: str | Path) -> dict[str, Any]:
    """``inputs`` with its paths joined to the data root."""
    root = Path(data_root)
    events = dict(inputs["events"], path=str(root / inputs["events"]["path"]))
    if events.get("rectify_map"):
        events["rectify_map"] = str(root / events["rectify_map"])
    frames = [dict(f, path=str(root / f["path"])) for f in inputs["frames"]]
    return dict(inputs, events=events, frames=frames)


class QuestionDataset(Dataset):
    """Rows (a TrainIndex or a test list) -> unmarked frames, targets, event cells and geometry."""

    def __init__(self, rows: Sequence[dict[str, Any]], data_root: str | Path, max_side: int = 768) -> None:
        self.rows, self.data_root, self.max_side = rows, data_root, max_side
        self._rectify_cache: dict = {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        row = self.rows[i]
        inputs = resolve(row["inputs"], self.data_root)
        rotate = bool(inputs.get("rotate180"))
        images, to_image, _ = load_frames(inputs["frames"], rotate, self.max_side)
        events = inputs["events"]
        steps = num_steps(events["window_us"])
        cells, counts = histogram_cells(events, rotate, self._rectify_cache)
        return {
            "row": row,
            "images": images,
            "to_image": to_image,
            "targets": [f.get("targets", []) for f in inputs["frames"]],
            "frame_times_us": [int(f["time_us"]) for f in inputs["frames"]],
            "window_us": tuple(map(int, events["window_us"])),
            "num_steps": steps,
            "image_to_event": image_to_event(inputs["rgb_to_event"], tuple(events["size"]), rotate, to_image[-1]),
            "event_cells": torch.from_numpy(cells),
            "event_counts": torch.from_numpy(counts),
        }


def first(batch: list) -> Any:
    return batch[0]


def worker_threads(_: int) -> None:
    torch.set_num_threads(1)

