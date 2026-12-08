"""Generate CoSEC object questions (A1, A2, B0, B1, B13) from manually annotated 2D boxes and depth."""

from __future__ import annotations

import json

import numpy as np

from .rows import ID_SCHEMA_COSEC, Sequence, digest, row, select_frames

TASKS = {"cosec": ("A1", "A2", "B0", "B1", "B13")}
WINDOW = 500000
WIDTH, HEIGHT = 1200, 624
MAX_GAP = 250000
# The split a sequence had when its questions were written, if it changed later; it is part of the question id.
ID_SPLIT = {"Suburbs_Night_006": "test"}
VARIANTS = {"B0": "target_class", "B13": "manual_motion_state", "B1": "manual_region_filtered_depth",
            "A1": "image_direction", "A2": "box_area_change"}
B0_TEXT = "At the current time, what is target A?"
B13_TEXT = ("At the current time, is target A moving or stationary? (ignore our own motion)\n"
            "A. Moving\nB. Stationary\nOutput only the option letter.")
B1_TEXT = ("At the current time, how far is target A from our car, in meters?\n"
           "Output only the number with 1 decimal places, without units.")
A1_TEXT = ("Over the last 0.5 s, did target A move left, right, or stay about the same in the image?\n"
           "A. Left\nB. Right\nC. Stay about the same\nOutput only the option letter.")
A2_TEXT = ("Over the last 0.5 s, did target A's box get larger, smaller, or stay about the same?\n"
           "A. Larger\nB. Smaller\nC. Stay about the same\nOutput only the option letter.")


def cosec_id(split: str, sequence: str, t_us: int, task: str, targets: list[dict]) -> str:
    identity = [ID_SCHEMA_COSEC, "cosec", split, sequence, t_us, task, VARIANTS[task], targets]
    return digest(json.dumps(identity, sort_keys=True))


def past_box(track: np.ndarray, t: int):
    """The box at t - 0.5 s interpolated on the track, or None if the last 0.5 s is not covered well enough."""
    start = t - WINDOW
    idx = int(np.searchsorted(track["t"], start))
    if idx == 0 or idx >= len(track):
        return None
    left, right = track[idx - 1], track[idx]
    gap = int(right["t"]) - int(left["t"])
    if gap > MAX_GAP:
        return None
    history = track[(track["t"] >= left["t"]) & (track["t"] <= t)]
    if len(history) < 4 or np.max(np.diff(history["t"].astype("i8"))) > MAX_GAP:
        return None
    if any(r["x"] <= 1 or r["y"] <= 1 or r["x"] + r["w"] >= WIDTH - 1 or r["y"] + r["h"] >= HEIGHT - 1 for r in history):
        return None
    alpha = (start - int(left["t"])) / gap if gap else 0.
    return {k: float(left[k]) * (1 - alpha) + float(right[k]) * alpha for k in ("x", "y", "w", "h")}


def questions(seq: Sequence, split: str, tasks=TASKS["cosec"]):
    if not (seq.dir / "labels" / "tracks.npy").exists():
        return
    rgb_t, rgb_paths = seq.rgb()
    on_frame = {int(t) for t in rgb_t}
    tracks = np.load(seq.dir / "labels" / "tracks.npy")
    attributes = {(int(r["t"]), int(r["track_id"])): r for r in np.load(seq.dir / "labels" / "targets.npy")}
    classes = json.loads((seq.dir / "labels" / "classes.json").read_text())
    b0_text = (B0_TEXT + "\n" + "\n".join(f"{chr(65 + i)}. {classes[str(i)]}" for i in sorted(map(int, classes)))
               + "\nOutput only the option letter.")
    b0_options = [chr(65 + i) for i in sorted(map(int, classes))]
    k_inv = np.linalg.inv(np.array(seq.calib()["intrinsics"]["Co_Rect_L"]["K"]))
    by_track = {int(tid): np.sort(tracks[tracks["track_id"] == tid], order="t") for tid in np.unique(tracks["track_id"])}
    id_split = ID_SPLIT.get(seq.name, split)
    for b in tracks:
        t, tid = int(b["t"]), int(b["track_id"])
        if t - WINDOW < int(rgb_t[0]) or t not in on_frame:
            continue
        frames = select_frames(rgb_t, rgb_paths, t, WINDOW)
        if frames is None:
            continue
        x, y, w, h = (float(b[k]) for k in ("x", "y", "w", "h"))
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > WIDTH or y + h > HEIGHT:
            continue
        box = [x, y, x + w, y + h]
        refs = [dict(name="A", track_id=tid, rgb_box_xyxy=box, event_box_xyxy=[x / 2, y / 2, (x + w) / 2, (y + h) / 2])]
        a = attributes[(t, tid)]
        found = [("B0", b0_text, chr(65 + int(b["class_id"])), "choice", b0_options)]
        if int(a["moving"]) in (0, 1):
            found.append(("B13", B13_TEXT, "A" if int(a["moving"]) == 1 else "B", "choice", ["A", "B"]))
        depth = float(a["depth_m"])
        if np.isfinite(depth) and depth > 0:
            found.append(("B1", B1_TEXT, f"{depth * np.linalg.norm(k_inv @ np.array([x + w / 2, y + h / 2, 1.])):.1f}",
                          "distance", None))
        prev = past_box(by_track[tid], t)
        if prev is not None:
            dx = (x + w / 2 - prev["x"] - prev["w"] / 2) / WIDTH
            ratio = w * h / (prev["w"] * prev["h"])
            found.append(("A1", A1_TEXT, "A" if dx < -.02 else "B" if dx > .02 else "C", "choice", ["A", "B", "C"]))
            found.append(("A2", A2_TEXT, "A" if ratio > 1.2 else "B" if ratio < 1 / 1.2 else "C", "choice", ["A", "B", "C"]))
        for task, text, answer, metric, options in found:
            if task not in tasks:
                continue
            yield row(id=cosec_id(id_split, seq.name, t, task, refs), seq=seq, split=split, t_us=t, task=task,
                      variant=None, question=text, answer=answer, metric=metric,
                      truth=answer if options else float(answer), options=options, frames=frames, window_us=WINDOW,
                      targets=[{"name": "A", "box": box}])
