"""Generate occlusion-emergence questions (D6) from PEOD 2D tracks and M3ED 3D tracks."""

from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache

import h5py
import hdf5plugin  # noqa: F401  (decoder for the compressed event files)
import numpy as np

from .rows import Sequence, question_id, row, select_frames

TASKS = {"peod": ("D6",), "m3ed": ("D6",)}
WINDOW = 500000
QUESTION = ("In the last 0.5 s, did target A emerge from behind another object?\nA. Yes\nB. No\n"
            "Output only the option letter.")
VARIANT_ID = "rule_derived_emergence"  # variant name inside the question id

# Candidate rule.
EDGE_MARGIN = 2.0
GAP = 150000  # largest gap between annotations of a continuous track
HISTORY = 1000000  # annotations and occluder track continuous over the last 1 s
RGB_AFTER = 50000  # question frame at most 50 ms after the annotation
NEGATIVE_SPACING = 500000
# Confirmation rule.
TICK_TOLERANCE = 100000
VELOCITY_HORIZON = 300000
GRID = 16
MIN_AFTER_OBS, MIN_AFTER_SPAN_MS = 3, 290.
HIDDEN_THEN_MIN, SEEN_IOU, VISIBLE_THEN_MAX = .95, .3, .5
DUPLICATE_IOU, DUPLICATE_BEV_M, SOURCE_RUN_MIN = .5, 1., 3


def iou(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    lo, hi = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    inter = float(np.prod(np.maximum(hi - lo, 0)))
    union = float(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter)
    return inter / union if union > 0 else 0.


def at_edge(box, size, margin=EDGE_MARGIN) -> bool:
    return box[0] <= margin or box[1] <= margin or box[2] >= size[0] - margin or box[3] >= size[1] - margin


def corners(b) -> np.ndarray:
    """The 8 corners of a yaw-only cuboid label (camera frame, y down)."""
    pts = np.array([[x * float(b["w"]) / 2, y * float(b["h"]) / 2, z * float(b["l"]) / 2]
                    for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    c, s = np.cos(float(b["yaw"])), np.sin(float(b["yaw"]))
    return pts @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T + [float(b[k]) for k in ("x", "y", "z")]


def project(points, K, T=None) -> np.ndarray | None:
    """Image points of 3D points, moved by T first if given (None if a point is within 0.1 m of the camera plane)."""
    if T is not None:
        points = points @ T[:3, :3].T + T[:3, 3]
    if np.min(points[:, 2]) <= .1:
        return None
    xy = points @ K.T
    xy = xy[:, :2] / xy[:, 2:]
    return xy if np.isfinite(xy).all() else None


def rect_poly(b) -> np.ndarray:
    return np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], float)


def hull(points) -> np.ndarray:
    """Convex hull (monotone chain)."""
    pts = sorted(set(map(tuple, np.asarray(points, float).tolist())))
    if len(pts) < 3:
        return np.asarray(pts, float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], float)


def inside(poly, X, Y) -> np.ndarray:
    """Points (X, Y) inside a convex polygon (boundary included)."""
    poly = np.asarray(poly, float)
    if len(poly) < 3:
        return np.zeros(np.shape(X), bool)
    edges = list(zip(poly, np.roll(poly, -1, axis=0)))
    sign = 1. if sum(a[0] * b[1] - b[0] * a[1] for a, b in edges) >= 0 else -1.
    ok = np.ones(np.shape(X), bool)
    for (x0, y0), (x1, y1) in edges:
        ok &= sign * ((x1 - x0) * (Y - y0) - (y1 - y0) * (X - x0)) >= -1e-9
    return ok


def cover(poly, others, n=GRID) -> float:
    """Fraction of the region ``poly`` inside the union of the regions ``others``."""
    poly = np.asarray(poly, float)
    if not len(others) or len(poly) < 3:
        return 0.
    (x0, y0), (x1, y1) = poly.min(0), poly.max(0)
    if x1 <= x0 or y1 <= y0:
        return 0.
    X, Y = np.meshgrid(x0 + (np.arange(n) + .5) / n * (x1 - x0), y0 + (np.arange(n) + .5) / n * (y1 - y0))
    m = inside(poly, X, Y)
    if not m.any():
        return 0.
    hit = np.zeros(X.shape, bool)
    for o in others:
        hit |= inside(o, X, Y)
    return float((hit & m).sum() / m.sum())


@lru_cache(maxsize=None)
def m3ed_calibration(seq: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Intrinsics of the RGB camera and the transform from the left event camera (label frame) to it."""
    if seq.raw is None:
        raise ValueError("--raw is required to read M3ED calibration files")
    nested = seq.raw / "m3ed" / seq.name / f"{seq.name}_data.h5"
    path = nested if nested.exists() else seq.raw / "m3ed" / f"{seq.name}_data.h5"
    with h5py.File(path, "r") as f:
        T = np.linalg.inv(f["ovc/rgb/calib/T_to_prophesee_left"][:])
        fx, fy, cx, cy = f["ovc/rgb/calib/intrinsics"][:]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), T


def m3ed_boxes(seq: Sequence) -> np.ndarray:
    """Human boxes and confident detector boxes (score >= 0.5) of an M3ED sequence."""
    path = seq.dir / "labels" / "boxes3d_filled.npy"
    if not path.exists():
        path = seq.dir / "labels" / "boxes3d.npy"
    a = np.load(path)
    return a[(a["source"] == 0) | (a["score"] >= .5)]


class Labels:
    """Sequence annotation boxes indexed by annotation timestamp ("tick") and by track ID."""

    def __init__(self, seq: Sequence) -> None:
        self.dataset = seq.dataset
        calib = json.loads((seq.dir / "calib.json").read_text())
        self.center, source = {}, defaultdict(set)
        if seq.dataset == "peod":
            arr = np.load(seq.dir / "labels" / "tracks.npy")
            self.size = tuple(calib["rgb_size"])
            ticks = seq.rgb()[0]
        else:
            arr = m3ed_boxes(seq)
            K, T = m3ed_calibration(seq)
            H = np.diag([.5, .5, 1.]) @ np.asarray(calib["rgb_to_event"])
            self.size = (1280, 800)
            ticks = np.unique(arr["t"]).astype("i8")
        self.frames = {int(t): [] for t in ticks}
        for r in arr:
            t = int(r["t"])
            if seq.dataset == "peod":
                x, y, w, h = (float(r[k]) for k in ("x", "y", "w", "h"))
                box = [x, y, x + w, y + h]
                b = dict(rgb_box=box, event_box=box, depth=None, source=0, poly=rect_poly(box))
            else:
                source[t].add(int(r["source"]))
                self.center[(t, int(r["track_id"]))] = (float(r["x"]), float(r["z"]))
                uv = project(corners(r), K, T)
                if uv is None:
                    continue
                box = np.r_[uv.min(0), uv.max(0)].tolist()
                ends = np.array([[box[0], box[1], 1], [box[2], box[3], 1]]) @ H.T
                b = dict(rgb_box=box, event_box=(ends[:, :2] / ends[:, 2:]).reshape(-1).tolist(), depth=float(r["z"]),
                         source=int(r["source"]), poly=hull(uv))
            self.frames[t].append(dict(b, track_id=int(r["track_id"]), class_id=int(r["class_id"])))
        self.ticks = np.array(sorted(self.frames), "i8")
        # M3ED: source of each tick (0 human, 1 detector, 2 mixed, -1 none)
        self.tick_source = {int(t): (min(source[int(t)]) if len(source[int(t)]) == 1 else 2) if source[int(t)] else -1
                            for t in self.ticks} if seq.dataset == "m3ed" else {int(t): 0 for t in self.ticks}
        tracks = defaultdict(list)
        for t in self.ticks:
            for b in self.frames[int(t)]:
                tracks[b["track_id"]].append((int(t), b))
        self.times = {k: np.array([t for t, _ in v], "i8") for k, v in tracks.items()}
        self.boxes = {k: [b for _, b in v] for k, v in tracks.items()}

    def continuous(self, tid, t, duration=HISTORY) -> bool:
        """The track is observed at t and over the preceding ``duration`` without a gap over 150 ms."""
        a = self.times[tid]
        k = np.searchsorted(a, t - duration, side="right") - 1
        j = np.searchsorted(a, t, side="right")
        return bool(k >= 0 and j > k and a[j - 1] == t and np.max(np.diff(a[k:j]), initial=0) <= GAP)


def nearby(a, b) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    scale = max(np.linalg.norm(a[2:] - a[:2]), np.linalg.norm(b[2:] - b[:2]))
    return iou(a, b) > .05 or np.linalg.norm((a[:2] + a[2:]) / 2 - (b[:2] + b[2:]) / 2) < scale


def nearer(o, box, depth, dataset) -> bool:
    """Box ``o`` is nearer to the camera than a target with this box and depth."""
    if dataset == "peod":
        return o["rgb_box"][3] > box[3] + 2.
    return o["depth"] is not None and depth is not None and o["depth"] < depth - .5


def occludes(o, a) -> bool:
    ob, ab = o["rgb_box"], a["rgb_box"]
    cx, cy = (ab[0] + ab[2]) / 2, (ab[1] + ab[3]) / 2
    return iou(ab, ob) > .1 or (ob[0] <= cx <= ob[2] and ob[1] <= cy <= ob[3])


def candidates(labels: Labels, rgb_t: np.ndarray, usable):
    """Yield candidate tuples (frame_t, label_t, box, occluder_track, kind) for 'yes', 'edge', and 'continuous' cases."""
    ends = [(times[-1], tid, labels.boxes[tid][-1]) for tid, times in labels.times.items()]
    last_negative = {}
    for t0 in map(int, labels.ticks):
        k = np.searchsorted(labels.ticks, t0 - HISTORY, side="right") - 1
        j = np.searchsorted(labels.ticks, t0, side="right")
        if k < 0 or np.max(np.diff(labels.ticks[k:j]), initial=0) > GAP:
            continue
        i = int(np.searchsorted(rgb_t, t0))
        if i >= len(rgb_t) or rgb_t[i] - t0 > RGB_AFTER:
            continue
        t = int(rgb_t[i])
        if not usable(t):
            continue
        boxes = labels.frames[t0]
        for a in boxes:
            tid = a["track_id"]
            if t0 == int(labels.times[tid][0]):
                if any(oid != tid and t0 - HISTORY <= end < t0 and nearby(a["rgb_box"], b["rgb_box"])
                       for end, oid, b in ends):
                    continue  # a track that just ended nearby may be the same object
                if at_edge(a["rgb_box"], labels.size):
                    yield t, t0, a, None, "edge"
                    continue
                behind = [o for o in boxes if o["track_id"] != tid and labels.continuous(o["track_id"], t0)
                          and occludes(o, a) and nearer(o, a["rgb_box"], a["depth"], labels.dataset)]
                if behind:
                    yield t, t0, a, max(behind, key=lambda o: iou(a["rgb_box"], o["rgb_box"]))["track_id"], "yes"
            elif labels.continuous(tid, t0):
                if t0 - last_negative.get(tid, -10 ** 9) < NEGATIVE_SPACING:
                    continue
                last_negative[tid] = t0
                yield t, t0, a, None, "continuous"


def confirmed(labels: Labels, t0: int, a: dict, occluder: int | None, kind: str) -> bool:
    """The tightened check of a candidate against the tracks around t0."""
    ds, tid = labels.dataset, a["track_id"]
    box, depth, poly = a["rgb_box"], a["depth"], a["poly"]
    times = labels.times[tid]
    k0 = int(np.searchsorted(times, t0))
    after, last = 0, t0  # contiguous observations after t0
    for t in times[k0 + 1:]:
        if t - last > GAP:
            break
        after, last = after + 1, int(t)
    if after < MIN_AFTER_OBS or (last - t0) / 1e3 < MIN_AFTER_SPAN_MS:
        return False
    tk = int(labels.ticks[int(np.argmin(np.abs(labels.ticks - (t0 - WINDOW))))])  # the annotation 0.5 s ago
    if abs(tk - (t0 - WINDOW)) > TICK_TOLERANCE:
        return False
    others_t0 = [b for b in labels.frames[t0] if b["track_id"] != tid]
    if max((iou(box, b["rgb_box"]) for b in others_t0), default=0.) >= DUPLICATE_IOU:
        return False
    if ds == "m3ed":
        c = labels.center.get((t0, tid))
        bev = [float(np.hypot(c[0] - o[0], c[1] - o[1])) for b in others_t0
               for o in [labels.center.get((t0, b["track_id"]))] if o is not None] if c is not None else []
        if bev and min(bev) < DUPLICATE_BEV_M:
            return False
    others_tk = [b for b in labels.frames[tk] if b["track_id"] != tid]
    if kind == "continuous":
        k = int(np.argmin(np.abs(times - tk)))  # the target itself observed 0.5 s ago
        if abs(int(times[k]) - tk) > GAP // 2:
            return False
        own = labels.boxes[tid][k]
        nearer_then = [b["poly"] for b in others_tk if nearer(b, own["rgb_box"], own["depth"], ds)]
        return cover(own["poly"], nearer_then) <= VISIBLE_THEN_MAX
    # Region moved back by the image velocity measured over the next 0.3 s.
    vx = vy = 0.
    nxt = list(zip(times[k0 + 1:k0 + 1 + after], labels.boxes[tid][k0 + 1:k0 + 1 + after]))
    if nxt:
        tn, bn = min(nxt, key=lambda x: abs(int(x[0]) - t0 - VELOCITY_HORIZON))
        b1, dtn = bn["rgb_box"], (int(tn) - t0) / 1e6
        vx = ((b1[0] + b1[2]) - (box[0] + box[2])) / 2 / dtn
        vy = ((b1[1] + b1[3]) - (box[1] + box[3])) / 2 / dtn
    dt = (t0 - tk) / 1e6
    hidden_then = cover(poly - np.array([vx * dt, vy * dt]),
                        [b["poly"] for b in others_tk if nearer(b, box, depth, ds)])
    if kind == "edge":
        return hidden_then <= VISIBLE_THEN_MAX
    if ds == "m3ed":  # t0 must be at least the fourth tick in a row from the same annotation source
        i0, run = int(np.searchsorted(labels.ticks, t0)), 0
        while i0 - run - 1 >= 0 and labels.tick_source[int(labels.ticks[i0 - run - 1])] == labels.tick_source[t0]:
            run += 1
        if run < SOURCE_RUN_MIN:
            return False
    same_class = [b for b in others_tk if b["class_id"] == a["class_id"] and b["track_id"] != occluder]
    if max((iou(box, b["rgb_box"]) for b in same_class), default=0.) >= SEEN_IOU:
        return False
    i0 = int(np.searchsorted(labels.ticks, t0))
    if i0 > 0 and max((iou(box, b["rgb_box"]) for b in labels.frames[int(labels.ticks[i0 - 1])]
                       if b["class_id"] == a["class_id"] and b["track_id"] not in (tid, occluder)), default=0.) >= SEEN_IOU:
        return False
    return hidden_then >= HIDDEN_THEN_MIN


@lru_cache(maxsize=None)
def m3ed_tracks(seq: Sequence) -> dict:
    a = m3ed_boxes(seq)
    return {int(tid): np.sort(a[a["track_id"] == tid], order="t") for tid in np.unique(a["track_id"])}


def m3ed_box_at(seq: Sequence, tid: int, t: int, size=(1280, 800)) -> list | None:
    """Interpolated M3ED cuboid at time ``t`` projected and clipped to the image, or None if unavailable."""
    boxes = m3ed_tracks(seq)[tid]
    ts = boxes["t"].astype(np.int64)
    i = int(np.searchsorted(ts, t))
    if i < len(ts) and int(ts[i]) == t:
        j, weight = i, 0.
    elif 0 < i < len(ts) and int(ts[i] - ts[i - 1]) <= GAP:
        j, weight = i - 1, float((t - int(ts[i - 1])) / int(ts[i] - ts[i - 1]))
    else:
        return None
    right, left = boxes[i], boxes[j]
    center = np.array([float(left[k]) * (1 - weight) + float(right[k]) * weight for k in ("x", "y", "z")])
    l, w, h = (float(right[k]) for k in ("l", "w", "h"))
    yaw = float(right["yaw"])
    if not np.isfinite(np.r_[center, l, w, h, yaw]).all() or min(l, w, h) <= 0:
        return None
    K, T = m3ed_calibration(seq)
    offsets = np.array([[x * w / 2, y * h / 2, z * l / 2] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    c, s = np.cos(yaw), np.sin(yaw)
    pts = (offsets @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T + center) @ T[:3, :3].T + T[:3, 3]
    if np.min(pts[:, 2]) <= .1:
        return None
    uv = pts @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    if not np.isfinite(uv).all():
        return None
    clipped = np.clip(np.r_[uv.min(0), uv.max(0)], [0, 0, 0, 0], [size[0], size[1], size[0], size[1]])
    return clipped.tolist() if clipped[2] > clipped[0] and clipped[3] > clipped[1] else None


def event_bounds(seq: Sequence) -> tuple[int, int]:
    with h5py.File(seq.dir / seq.events_name, "r") as f:
        return int(f["events/t"][0]), int(f["events/t"][-1])


def questions(seq: Sequence, split: str, tasks=("D6",)):
    if "D6" not in tasks:
        return
    labels = Labels(seq)
    rgb_t, rgb_paths = seq.rgb()
    first, last = event_bounds(seq)

    def usable(t):
        return first <= t - WINDOW and t <= last and select_frames(rgb_t, rgb_paths, t, WINDOW) is not None

    for t, t0, a, occluder, kind in candidates(labels, rgb_t, usable):
        if not confirmed(labels, t0, a, occluder, kind):
            continue
        box = a["rgb_box"] if seq.dataset == "peod" else m3ed_box_at(seq, a["track_id"], t)
        if box is None:
            continue
        refs = [{"name": "A", "track_id": a["track_id"], "rgb_bbox_xyxy": a["rgb_box"],
                 "event_bbox_xyxy": a["event_box"], "reference_t_us": t0}]
        answer = "A" if kind == "yes" else "B"
        yield row(id=question_id("D6", VARIANT_ID, seq.dataset, seq.group, seq.name, t, refs, [a["track_id"]], QUESTION),
                  seq=seq, split=split, t_us=t, task="D6", variant=None, question=QUESTION, answer=answer,
                  metric="choice", truth=answer, options=["A", "B"], frames=select_frames(rgb_t, rgb_paths, t, WINDOW),
                  window_us=WINDOW, targets=[{"name": "A", "box": box}])
