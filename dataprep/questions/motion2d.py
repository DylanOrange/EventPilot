"""Generate PEOD 2D image-motion questions (A1 horizontal motion, A2 scale change) from tracked 2D boxes."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .rows import Sequence, question_id, row, select_frames

WINDOW = 500000
A1_TEXT = "Over the last 0.5 s, did target A move left, right, or stay about the same in the image?"
A2_TEXT = "Over the last 0.5 s, did target A's box get larger, smaller, or stay about the same?"
OPTIONS = {
    "peod": {"A1": ("Left", "Right", "Approximately unchanged"), "A2": ("Increase", "Decrease", "Approximately unchanged")},
}

TASKS = {"peod": ("A1", "A2")}


def choice_question(text: str, options) -> str:
    return text + "\n" + "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(options)) + "\nOutput only the option letter."


def xyxy(box_xywh):
    x, y, w, h = box_xywh
    return [x, y, x + w, y + h]


def peod_questions(seq: Sequence, split: str, tasks=("A1", "A2")):
    tracks = np.load(seq.dir / "labels" / "tracks.npy", allow_pickle=False)
    width, height = Image.open(sorted((seq.dir / "rgb").glob("*.png"))[0]).size
    rgb_t, rgb_paths = seq.rgb()
    on_frame = {int(t) for t in rgb_t}
    previous = {}  # (t, t0) -> (track id, box) of the last object asked about at t
    for tid in np.unique(tracks["track_id"]):
        tr = np.sort(tracks[tracks["track_id"] == tid], order="t")
        for cur in tr:
            t = int(cur["t"])
            if t not in on_frame:
                continue
            t0 = t - WINDOW
            idx = int(np.searchsorted(tr["t"], t0))
            if idx >= len(tr) or int(tr["t"][0]) > t0:
                continue
            right = tr[idx]
            left = tr[idx] if int(right["t"]) == t0 else tr[idx - 1]
            gap = int(right["t"]) - int(left["t"])
            if gap > 150000:
                continue
            alpha = (t0 - int(left["t"])) / gap if gap else 0.
            prev = {k: (float(left[k]) * (1 - alpha) + float(right[k]) * alpha) for k in ("x", "y", "w", "h")}
            window = tr[(tr["t"] >= left["t"]) & (tr["t"] <= cur["t"])]
            if len(window) < 4 or np.max(np.diff(window["t"].astype("i8"))) > 150000:
                continue
            if any(float(r["x"]) <= 1 or float(r["y"]) <= 1 or float(r["x"] + r["w"]) >= width - 1
                   or float(r["y"] + r["h"]) >= height - 1 for r in window):
                continue
            dx = (float(cur["x"] + cur["w"] / 2) - float(prev["x"] + prev["w"] / 2)) / width
            area = float(cur["w"] * cur["h"]) / float(prev["w"] * prev["h"])
            box = [float(cur[k]) for k in ("x", "y", "w", "h")]
            refs = [{"name": "A", "track_id": int(tid), "bbox_xywh": box}]
            other = previous.get((t, t0))
            if other and other[0] != int(tid):
                refs.append({"name": "B", "track_id": other[0], "bbox_xywh": other[1]})
            previous[(t, t0)] = (int(tid), box)
            if t0 < int(rgb_t[0]) or t > int(rgb_t[-1]):
                continue
            frames = select_frames(rgb_t, rgb_paths, t, WINDOW)
            if frames is None:
                continue
            marks = [{"name": r["name"], "box": xyxy(r["bbox_xywh"])} for r in refs]
            answers = {"A1": 1 if dx > .02 else 0 if dx < -.02 else 2,
                       "A2": 0 if area > 1.2 else 1 if area < 1 / 1.2 else 2}
            for task in ("A1", "A2"):
                if task not in tasks:
                    continue
                q = choice_question(A1_TEXT if task == "A1" else A2_TEXT, OPTIONS["peod"][task])
                letter = "ABC"[answers[task]]
                yield row(id=question_id(task, None, seq.dataset, seq.group, seq.name, t, refs, None, q),
                          seq=seq, split=split, t_us=t, task=task, variant=None, question=q, answer=letter,
                          metric="choice", truth=letter, options=["A", "B", "C"], frames=frames, window_us=WINDOW,
                          targets=marks)


def questions(seq: Sequence, split: str, tasks=("A1", "A2")):
    if seq.dataset == "peod":
        yield from peod_questions(seq, split, tasks)
