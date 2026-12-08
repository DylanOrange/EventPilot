"""Generate time-to-collision questions (C3) from EvTTC measurements and reviewed target boxes."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (decoder for the compressed event files)
import numpy as np

from .rows import Sequence, question_id, row, select_frames

TASKS = {"evttc": ("C3",)}
WINDOW = 500000
MAX_TTC_OFFSET = 25000
UNBOXED_SPACING = 250000
REVIEW = Path(__file__).resolve().parents[1] / "data" / "evttc_c3.json"
# Variant names written in the released rows, and the names used inside the question id.
VARIANTS = {("ttc", True): "boxed_official_ttc", ("under_3s", True): "boxed_within_3s",
            ("ttc_no_box", False): "unboxed_official_ttc", ("under_3s_no_box", False): "unboxed_within_3s"}
TTC_TEXT = ("At the current time, if {target} and our car keep their current relative speed, how many seconds until we "
            "reach {object}?\nOutput only the number with 2 decimal places, without units.")
UNDER_3S_TEXT = ("At the current time, will we reach {target} within 3 s if the relative speed stays the same?\n"
                 "A. Yes\nB. No\nOutput only the option letter.")
BOX_REFERENCE = "source_box_selected_with_visual_audited_sequence_rule"

# Box selection and consistency limits.
AREA_RATIO = (.08, 12.)
MAX_CENTRE_DISTANCE = .35  # fraction of the image diagonal
AMBIGUITY_MARGIN = .35
JUMP_CENTRE = (.12, .20)  # allowed centre jump (fraction of the diagonal): base + per second
JUMP_LOG_SIZE = (.45, 2.)  # allowed |log| change of width or height: base + per second
LOCAL_RADIUS = 5
TTC_DECLINE, DISTANCE_DECLINE, AREA_SHRINK = .10, .02, .25


@lru_cache(maxsize=None)
def review() -> dict:
    return json.loads(REVIEW.read_text())["sequences"]


def official(ttc: np.ndarray, t_us: int) -> dict | None:
    """The official measurement nearest to t (within 25 ms, earlier one on a tie), or None if it is not usable."""
    times = ttc["t"].astype(np.int64)
    j = int(np.searchsorted(times, t_us))
    near = min((i for i in (j - 1, j) if 0 <= i < len(ttc)), key=lambda i: (abs(int(times[i]) - t_us), int(times[i]) > t_us))
    if abs(int(times[near]) - t_us) > MAX_TTC_OFFSET:
        return None
    values = {k: float(ttc[near][k]) for k in ("ttc_s", "distance_m", "rel_speed_mps")}
    if not all(math.isfinite(v) for v in values.values()):
        return None
    if values["ttc_s"] < 0 or values["rel_speed_mps"] <= 0 or values["distance_m"] < 0:
        return None
    return values


def geometry(box) -> np.ndarray:
    x0, y0, x1, y1 = map(float, box)
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])


def valid_box(box) -> bool:
    x0, y0, x1, y1 = map(float, box)
    return all(math.isfinite(v) for v in box) and x1 > x0 and y1 > y0


def select_box(candidates: list[dict], reference: np.ndarray, image_size) -> dict | None:
    """The candidate closest to the interpolated anchor box, if it is within the limits and clearly the closest."""
    diagonal = math.hypot(*image_size)
    scored = []
    for c in candidates:
        if not valid_box(c["box"]):
            continue
        g = geometry(c["box"])
        ratio = float(g[2] * g[3] / (reference[2] * reference[3]))
        centre = float(np.linalg.norm(g[:2] - reference[:2]) / diagonal)
        if not AREA_RATIO[0] <= ratio <= AREA_RATIO[1] or centre > MAX_CENTRE_DISTANCE:
            continue
        score = 4 * centre + abs(math.log(ratio)) + .5 * abs(math.log((g[2] / g[3]) / (reference[2] / reference[3])))
        scored.append((score, c["index"], c))
    scored.sort(key=lambda s: (s[0], s[1]))
    if not scored or (len(scored) > 1 and scored[1][0] - scored[0][0] < AMBIGUITY_MARGIN):
        return None
    return scored[0][2]


def consistent(frames: list[dict], image_size) -> None:
    """Mark frames whose selected box is consistent with neighbours and does not shrink as TTC and distance fall."""
    good = [f for f in frames if f["box"] is not None]
    diagonal = math.hypot(*image_size)
    for f in frames:
        f["ok"] = f["box"] is not None
    for a, b in zip(good, good[1:]):
        dt = (b["t"] - a["t"]) / 1e6
        ga, gb = geometry(a["box"]), geometry(b["box"])
        jump = np.linalg.norm(gb[:2] - ga[:2]) / diagonal > JUMP_CENTRE[0] + JUMP_CENTRE[1] * dt
        jump = jump or np.max(np.abs(np.log(gb[2:] / ga[2:]))) > JUMP_LOG_SIZE[0] + JUMP_LOG_SIZE[1] * dt
        if jump:
            a["ok"] = b["ok"] = False
    for i, f in enumerate(good):
        window = [p for p in good[max(0, i - LOCAL_RADIUS):i + LOCAL_RADIUS + 1] if p["official"]]
        if len(window) < 5:
            continue
        a, b = window[0], window[-1]
        oa, ob = a["official"], b["official"]
        ga, gb = geometry(a["box"]), geometry(b["box"])
        if (oa["rel_speed_mps"] > 0 and ob["rel_speed_mps"] > 0 and ob["ttc_s"] < oa["ttc_s"] * (1 - TTC_DECLINE)
                and ob["distance_m"] < oa["distance_m"] * (1 - DISTANCE_DECLINE)
                and gb[2] * gb[3] < ga[2] * ga[3] * (1 - AREA_SHRINK)):
            f["ok"] = False


def boxed_frames(seq: Sequence, times: np.ndarray, ttc: np.ndarray, decision: dict) -> list[tuple[int, int, list]]:
    """(frame index, box index, box) of every frame whose target box is selected by the rule."""
    boxes = np.load(seq.dir / "labels" / "boxes2d.npy")
    image_size = json.loads((seq.dir / "calib.json").read_text())["rgb_size"]
    anchors = decision["anchors"]
    anchor_t = np.array([a["t_us"] for a in anchors])
    anchor_g = np.array([geometry(a["rgb_box_xyxy"]) for a in anchors])
    classes = {a["class"] for a in anchors}
    groups = {a["source_group"] for a in anchors}
    frames = []
    for index in sorted(set(map(int, boxes["rgb_index"]))):
        t = int(times[index])
        reference = np.array([np.interp(t, anchor_t, anchor_g[:, j]) for j in range(4)])
        candidates = [dict(index=int(i), box=[float(boxes[i][k]) for k in ("x0", "y0", "x1", "y1")])
                      for i in np.flatnonzero(boxes["rgb_index"] == index)
                      if str(boxes[i]["class"]) in classes and int(boxes[i]["source_group"]) in groups]
        choice = select_box(candidates, reference, image_size)
        frames.append(dict(frame=index, t=t, box=choice and choice["box"], index=choice and choice["index"],
                           official=official(ttc, t)))
    consistent(frames, image_size)
    by_frame = {f["frame"]: f for f in frames}
    if any(by_frame[a["rgb_index"]]["index"] != a["box_index"] for a in anchors):
        return []  # the rule does not reproduce the confirmed target: no boxed questions in this sequence
    exceptions = set(decision["boxed_exceptions"])
    return [(f["frame"], f["index"], f["box"]) for f in frames
            if f["box"] is not None and (f["ok"] or f["frame"] in exceptions)]


def questions(seq: Sequence, split: str, tasks=("C3",)):
    decision = review().get(seq.name)
    if decision is None or "C3" not in tasks:
        return
    times, paths = seq.rgb()
    ttc = np.load(seq.dir / "labels" / "ttc.npy")
    with h5py.File(seq.dir / seq.events_name, "r") as f:
        first, last = int(f["events/t"][0]), int(f["events/t"][-1])

    def frames_at(t):
        if t - WINDOW < first or t > last:
            return None
        return select_frames(times, paths, t, WINDOW)

    def pair(t, measured, frames, box=None, box_index=None, frame=None):
        boxed = box is not None
        if boxed:
            target = ttc_object = "target A"
        else:
            dummy = seq.name.startswith("CP")  # pedestrian-dummy scenarios
            target = decision.get("unboxed_phrase") or ("the pedestrian ahead" if dummy else "the car ahead of us")
            ttc_object = "them" if dummy else "it"
        refs = ([{"name": "A", "rgb_box_xyxy": box, "reference_t_us": t, "reference_type": BOX_REFERENCE}]
                if boxed else [])
        ids = [f"rgb:{frame}:box:{box_index}"] if boxed else []
        marks = [{"name": "A", "box": box}] if boxed else None
        value = float(f"{measured['ttc_s']:.2f}")
        letter = "A" if measured["ttc_s"] < 3 else "B"
        for variant, q, answer, metric, truth, options in (
                ("ttc" if boxed else "ttc_no_box", TTC_TEXT.format(target=target, object=ttc_object),
                 f"{value:.2f}", "ttc", value, None),
                ("under_3s" if boxed else "under_3s_no_box", UNDER_3S_TEXT.format(target=target),
                 letter, "choice", letter, ["A", "B"])):
            yield row(id=question_id("C3", VARIANTS[variant, boxed], seq.dataset, seq.group, seq.name, t, refs, ids, q),
                      seq=seq, split=split, t_us=t, task="C3", variant=variant, question=q, answer=answer, metric=metric,
                      truth=truth, options=options, frames=frames, window_us=WINDOW, targets=marks)

    if decision["boxed"]:
        for frame, box_index, box in boxed_frames(seq, times, ttc, decision):
            t = int(times[frame])
            measured, frames = official(ttc, t), frames_at(t)
            if measured and frames:
                yield from pair(t, measured, frames, box, box_index, frame)
    last_t = None
    for t in map(int, times):
        if not any(lo <= t <= hi for lo, hi in decision["unboxed_intervals_us"]):
            continue
        measured, frames = official(ttc, t), frames_at(t)
        if not (measured and frames) or (last_t is not None and t - last_t < UNBOXED_SPACING):
            continue
        last_t = t
        yield from pair(t, measured, frames)
