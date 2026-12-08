"""Generate hard-to-see target questions (F7) for low-contrast targets missed by RT-DETR but visible in events."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (decoder for the compressed event files)
import numpy as np
from PIL import Image

from .emergence import Labels, corners, iou, project
from .rows import Sequence, question_id, row, select_frames

TASKS = {"peod": ("F7",), "m3ed": ("F7",), "dsec": ("F7",)}
DATA = Path(__file__).resolve().parents[1] / "data"
WINDOW = 500000
EVENT_WINDOW = 50000
RGB_AFTER = 50000
MIN_HEIGHT, EDGE_MARGIN, MIN_PIXELS = 40., 2., 40
MATCH_IOU = .3
MIN_EVENTS = 10
ATTEMPTS = 192
MAX_PHOTOMETRIC_DELTA = 20.
RELEVANT_COCO = {0, 1, 2, 3, 5, 6, 7}  # person, bicycle, car, motorcycle, bus, train, truck
RGB_SIZE = {"peod": (1280, 720), "m3ed": (1280, 800), "dsec": (1440, 1080)}
CLASS_TEXT = "At the current time, what is target A?\nA. Vehicle\nB. {person}\nOutput only the option letter."
PERSON = {"peod": "Person", "m3ed": "Pedestrian", "dsec": "Pedestrian"}
PRESENCE_TEXT = ("At the current time, is there a vehicle or a person in region A?\nA. Yes\nB. No\n"
                 "Output only the option letter.")
# Variant names used in question IDs and seeding for negative-frame sampling.
VARIANT_ID = {"class": "class_on_rgb_hard_subset", "presence": "presence_on_rgb_hard_subset"}
NO_REFERENCE = "same_split_geometry_matched_empty_annotation_region"
SEED = {"dsec": 20261029, "m3ed": 20261029, "peod": 20261030}


@lru_cache(maxsize=None)
def settings() -> dict:
    return json.loads((DATA / "f7.json").read_text())


@lru_cache(maxsize=None)
def detections(dataset: str) -> dict:
    """(sequence, time) -> detector boxes and COCO labels on that frame."""
    out = {}
    with gzip.open(DATA / "f7_detections" / f"{dataset}.jsonl.gz", "rt") as f:
        for line in f:
            d = json.loads(line)
            out[d["sequence"], d["time_us"]] = (d["boxes"], d["labels"])
    return out


def id_split(seq: Sequence) -> str:
    """Split written into the ids of positives: the folder, DSEC held-out sequences are 'test'."""
    return "test" if seq.dataset == "dsec" and seq.name in settings()["test_sequences"]["dsec"] else seq.group


def pool_split(seq: Sequence) -> str:
    """Split within which No regions are matched (PEOD: the benchmark split)."""
    if seq.dataset == "peod":
        return "test" if seq.name in settings()["test_sequences"]["peod"] else "train"
    return id_split(seq)


def annotations(seq: Sequence) -> dict:
    """Annotation time -> boxes (track_id, class_id, rgb_box, event_box, source)."""
    if seq.dataset != "dsec":
        return Labels(seq).frames
    boxes = np.load(seq.dir / "labels" / "boxes3d.npy")
    cal = json.loads((seq.dir / "calib.json").read_text())
    K1, K0, T = (np.asarray(cal[k]) for k in ("K_camRect1", "K_camRect0", "T_camRect1_camRect0"))
    frames = {int(t): [] for t in np.unique(boxes["t"])}
    for r in boxes:
        pts = corners(r)
        uv, ev = project(pts, K1, T), project(pts, K0)
        if uv is None or ev is None:
            continue
        frames[int(r["t"])].append(dict(track_id=int(r["track_id"]), class_id=int(r["class_id"]), source=0,
                                        rgb_box=np.r_[uv.min(0), uv.max(0)].tolist(),
                                        event_box=np.r_[ev.min(0), ev.max(0)].tolist()))
    return frames


class Events:
    """Event reader for F7 targets (full-res aligned events for PEOD; rectified raw events for DSEC)."""

    def __init__(self, seq: Sequence) -> None:
        self.path = seq.dir / ("events.h5" if seq.dataset == "peod" else seq.events_name)
        self.rectify = seq.dir / "events/left/rectify_map.h5" if seq.dataset == "dsec" else None
        with h5py.File(self.path, "r") as f:
            # DSEC stores times relative to t_offset; the others store absolute times.
            self.shift = int(f["t_offset"][()]) if seq.dataset == "dsec" else 0
            self.bounds = (int(f["events/t"][0]) + self.shift, int(f["events/t"][-1]) + self.shift)
            self.size = (int(f.attrs["width"]), int(f.attrs["height"])) if "width" in f.attrs else None

    def xy(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates of the events in (t - 50 ms, t]."""
        with h5py.File(self.path, "r") as f:
            off = int(f["t_offset"][()]) if "t_offset" in f else int(f.attrs.get("t_offset", 0))
            if "ms_to_idx" in f:
                idx = f["ms_to_idx"]
                start = max(0, min(len(idx) - 1, (t - EVENT_WINDOW - off) // 1000))
                end = max(0, min(len(idx) - 1, (t - off) // 1000 + 2))
                lo, hi = int(idx[start]), int(idx[end]) if end < len(idx) - 1 else len(f["events/t"])
                times = f["events/t"][lo:hi].astype("i8") + self.shift
                keep = (times > t - EVENT_WINDOW) & (times <= t)
                x, y = f["events/x"][lo:hi][keep].astype(int), f["events/y"][lo:hi][keep].astype(int)
            else:
                lo = first_at_least(f["events/t"], t - EVENT_WINDOW - self.shift + 1)
                hi = first_at_least(f["events/t"], t - self.shift + 1)
                x, y = f["events/x"][lo:hi].astype(int), f["events/y"][lo:hi].astype(int)
        if self.rectify is not None:
            with h5py.File(self.rectify, "r") as f:
                uv = f["rectify_map"][:][y, x]
            x, y = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
        return x, y

    @property
    def file(self) -> h5py.File:
        if not hasattr(self, "_file"):
            self._file = h5py.File(self.path, "r")
        return self._file

    @lru_cache(maxsize=None)
    def window(self, t: int) -> tuple[int, int]:
        """Index range of the events in (t - 50 ms, t] (stored clock)."""
        lo, hi = t - EVENT_WINDOW - self.shift, t - self.shift
        f = self.file
        times, n = f["events/t"], len(f["events/t"])
        if "ms_to_idx" in f and len(f["ms_to_idx"]):
            ix = f["ms_to_idx"]
            off = int(f["t_offset"][()]) if "t_offset" in f else int(f.attrs.get("t_offset", 0))
            candidates = []
            for origin in {0, off}:  # the millisecond index may count from 0 or from t_offset
                l, r = (lo - origin) // 1000, (hi - origin) // 1000 + 1
                s = int(ix[max(0, min(len(ix) - 1, l))]) if l < len(ix) else n
                e = int(ix[max(0, r)]) if r < len(ix) else n
                if 0 <= s <= e <= n:
                    candidates.append((s, e))
            if candidates:  # read every candidate bracket and its neighbours at once
                start = min(max(0, s - 1) for s, _ in candidates)
                block = np.asarray(times[start:min(n, max(e for _, e in candidates) + 1)], dtype=np.int64)
                brackets = [(s, e) for s, e in candidates
                            if (s == 0 or block[s - 1 - start] <= lo) and (e == n or block[e - start] > hi)]
                if brackets:
                    a, b = min(brackets, key=lambda p: p[1] - p[0])
                    inner = block[a - start:b - start]
                    return a + int(np.searchsorted(inner, lo, side="right")), a + int(np.searchsorted(inner, hi, side="right"))
        a = first_above(times, lo)
        return a, first_above(times, hi, a)

    @lru_cache(maxsize=24)
    def counts(self, t: int) -> np.ndarray:
        """Integral image of the event counts in (t - 50 ms, t] (pixel-aligned files)."""
        a, b = self.window(t)
        w, h = self.size
        x, y = self.file["events/x"][a:b].astype("i8"), self.file["events/y"][a:b].astype("i8")
        keep = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        counts = np.bincount(y[keep] * w + x[keep], minlength=w * h).reshape(h, w)
        return np.pad(counts.cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def first_at_least(times, value) -> int:
    lo, hi = 0, len(times)
    while lo < hi:
        mid = (lo + hi) // 2
        if int(times[mid]) < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


def first_above(times, value, lo=0, hi=None) -> int:
    hi = len(times) if hi is None else hi
    while lo < hi:
        mid = (lo + hi) // 2
        if int(times[mid]) <= value:
            lo = mid + 1
        else:
            hi = mid
    return lo


@lru_cache(maxsize=None)
def event_files(seq: Sequence) -> Events:
    return Events(seq)


@lru_cache(maxsize=32)
def gray(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"))


def roi_stats(path: Path, box) -> tuple[float, float] | None:
    """Mean and standard deviation of the gray crop (None if it has fewer than 40 pixels)."""
    a = gray(path)
    x0, y0, x1, y1 = (int(v) for v in box)
    crop = a[max(0, y0):min(a.shape[0], y1), max(0, x0):min(a.shape[1], x1)]
    return (float(crop.mean()), float(crop.std())) if crop.size >= MIN_PIXELS else None


def dark(stats, dataset) -> bool:
    th = settings()["rgb"][dataset]
    return stats[0] <= th["mean"] or stats[1] <= th["contrast"]


def reliable(box, size) -> bool:
    return bool(np.isfinite(box).all() and box[3] - box[1] >= MIN_HEIGHT and box[2] > box[0]
                and not (box[0] <= EDGE_MARGIN or box[1] <= EDGE_MARGIN or box[2] >= size[0] - EDGE_MARGIN
                         or box[3] >= size[1] - EDGE_MARGIN))


def candidate_frames(seq: Sequence):
    """Frames with dark or flat annotated targets: (time, frames, all boxes, [(box, (mean, std))])."""
    rgb_t, rgb_paths = seq.rgb()
    size = RGB_SIZE[seq.dataset]
    events = event_files(seq)
    for t0, boxes in sorted(annotations(seq).items()):
        manual = [b for b in boxes if b["source"] == 0 and b["class_id"] in (0, 1) and reliable(b["rgb_box"], size)]
        if not manual:
            continue
        i = int(np.searchsorted(rgb_t, t0))
        if i >= len(rgb_t) or rgb_t[i] - t0 > RGB_AFTER:
            continue
        t = int(rgb_t[i])
        if t - WINDOW < events.bounds[0] or t > events.bounds[1]:
            continue
        frames = select_frames(rgb_t, rgb_paths, t, WINDOW)
        if frames is None:
            continue
        image = Image.open(seq.root / frames[-1]["path"]).convert("L")
        items = []
        for b in manual:
            crop = np.asarray(image.crop(tuple(map(int, b["rgb_box"]))), dtype=float)
            if crop.size >= MIN_PIXELS:
                items.append((b, (float(crop.mean()), float(crop.std()))))
        items = [x for x in items if dark(x[1], seq.dataset)]
        if items:
            yield t, frames, boxes, items


def scan(seq: Sequence) -> tuple[list, list]:
    """Positives and pool frames of one sequence."""
    found = detections(seq.dataset)
    events = event_files(seq)
    positives, pool = [], []
    for t, frames, boxes, items in candidate_frames(seq):
        det_boxes, det_labels = found[seq.name, t]
        missed = [(b, s) for b, s in items if max((iou(b["rgb_box"], d) for d in det_boxes), default=0.) < MATCH_IOU]
        frame = dict(seq=seq, t=t, frames=frames, gt=[b["rgb_box"] for b in boxes],
                     det=[d for d, label in zip(det_boxes, det_labels) if int(label) in RELEVANT_COCO])
        if not missed:
            continue
        pool.append(frame)
        ex, ey = events.xy(t)
        for b, _ in missed:
            x0, y0, x1, y1 = b["event_box"]
            n = int(((ex >= x0) & (ex < x1) & (ey >= y0) & (ey < y1)).sum())
            if n >= MIN_EVENTS and n / max(1., (x1 - x0) * (y1 - y0)) >= settings()["event_density"][seq.dataset]:
                positives.append(dict(seq=seq, t=t, frames=frames, box=b))
    return positives, pool


def dilate(boxes, relative) -> np.ndarray:
    a = np.asarray(boxes, float).reshape(-1, 4)
    if len(a):
        pad = np.maximum(2., np.maximum(a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]) * relative)
        a = a + np.stack([-pad, -pad, pad, pad], axis=1)
    return a


def overlap(box, others) -> bool:
    return bool(len(others) and np.any((np.minimum(others[:, 2], box[2]) > np.maximum(others[:, 0], box[0]))
                                       & (np.minimum(others[:, 3], box[3]) > np.maximum(others[:, 1], box[1]))))


def merge_pool(frames: list, dataset: str) -> dict:
    """Group pool frames by split with all annotations and detections mapped to each frame."""
    by_path = {}
    for f in frames:
        key = f["frames"][-1]["path"]
        if key not in by_path:
            by_path[key] = dict(f, gt={}, det={})
        q = by_path[key]
        for box in f["gt"]:
            q["gt"].setdefault(tuple(round(v, 2) for v in box), box)
        for box in f["det"]:
            q["det"].setdefault(tuple(round(v, 2) for v in box), box)
    pools = defaultdict(list)
    for _, q in sorted(by_path.items()):
        q["gt"] = dilate(list(q["gt"].values()), .05)
        q["det"] = dilate(list(q["det"].values()), 0.)
        pools[pool_split(q["seq"])].append(q)
    if dataset == "peod":
        for split in pools.values():
            split.sort(key=lambda q: (q["seq"].name, q["t"], q["frames"][-1]["path"]))
    return pools


def benchmark_size_ok(box, dataset) -> bool:
    """Short side >= 20 px at a 768 px long side and more than 2 px inside the image (the PEOD benchmark filter)."""
    w, h = RGB_SIZE[dataset]
    short = min(box[2] - box[0], box[3] - box[1]) * min(1., 768. / max(w, h))
    return short >= 20. and min(box[0], box[1], w - box[2], h - box[3]) >= 2.


def match(positive: dict, seed_id: str, pool: list, used: set) -> tuple | None:
    """The pool frame and box of the No region for a positive (None if no frame qualifies)."""
    seq, box = positive["seq"], positive["box"]["rgb_box"]
    ds, rgb_path = seq.dataset, positive["frames"][-1]["path"]
    mean, std = positive["stats_roi"]
    rng = np.random.default_rng(int(hashlib.sha256(f"{SEED[ds]}:{seed_id}".encode()).hexdigest()[:16], 16))
    w, h = RGB_SIZE[ds]
    for k in (rng.choice(len(pool), size=min(ATTEMPTS, len(pool)), replace=False) if pool else []):
        f = pool[int(k)]
        path = f["frames"][-1]["path"]
        if path == rgb_path or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
            continue
        if overlap(box, f["gt"]) or overlap(box, f["det"]):
            continue
        stats = roi_stats(f["seq"].root / path, box)
        if stats is None or not dark(stats, ds) or abs(stats[0] - mean) > MAX_PHOTOMETRIC_DELTA \
                or abs(stats[1] - std) > MAX_PHOTOMETRIC_DELTA:
            continue
        events = event_files(f["seq"])
        a, b = events.window(f["t"])
        if b - a < MIN_EVENTS:
            continue
        if ds == "peod":  # pixel-aligned events: the region itself must show events
            c = events.counts(f["t"])
            x0, y0, x1, y1 = (int(math.ceil(v)) for v in box)
            x0, x1, y0, y1 = max(0, x0), min(events.size[0], x1), max(0, y0), min(events.size[1], y1)
            n = int(c[y1, x1] - c[y0, x1] - c[y1, x0] + c[y0, x0])
            if n < MIN_EVENTS or n / max(1., (box[2] - box[0]) * (box[3] - box[1])) < settings()["event_density"][ds]:
                continue
        key = (path, tuple(math.floor(v) for v in box))
        if key in used:
            return None
        used.add(key)
        return f, list(box)
    return None


def positive_refs(p: dict, old_keys: bool = False) -> list:
    b = p["box"]
    rgb, event = ("rgb_bbox_xyxy", "event_bbox_xyxy") if old_keys else ("rgb_box_xyxy", "event_box_xyxy")
    return [{"name": "A", "track_id": b["track_id"], rgb: b["rgb_box"], event: b["event_box"], "reference_t_us": p["t"]}]


@lru_cache(maxsize=None)
def dataset_rows(root: Path, dataset: str, raw: Path | None) -> dict:
    """Every F7 question of the dataset, by sequence name."""
    seqs = [Sequence(root, dataset, g.name, d.name, raw) for g in sorted((root / dataset).iterdir()) if g.is_dir()
            for d in sorted(g.iterdir()) if (d / "labels").is_dir()]
    positives, frames = [], []
    for seq in seqs:
        p, f = scan(seq)
        positives += p
        frames += f
    pools = merge_pool(frames, dataset)
    class_q, presence_q = CLASS_TEXT.format(person=PERSON[dataset]), PRESENCE_TEXT
    out = defaultdict(list)
    for p in positives:
        seq, b = p["seq"], p["box"]
        p["stats_roi"] = roi_stats(seq.root / p["frames"][-1]["path"], b["rgb_box"])
        refs, tid = positive_refs(p), [b["track_id"]]
        p["class_id"] = question_id("F7", VARIANT_ID["class"], dataset, id_split(seq), seq.name, p["t"], refs, tid, class_q)
        p["presence_id"] = question_id("F7", VARIANT_ID["presence"], dataset, id_split(seq), seq.name, p["t"], refs, tid,
                                       presence_q)
        p["seed_id"] = p["presence_id"] if dataset == "peod" else question_id(
            "F7", VARIANT_ID["class"], dataset, id_split(seq), seq.name, p["t"], positive_refs(p, old_keys=True), tid, class_q)
        letter = "A" if b["class_id"] == 0 else "B"
        marks = [{"name": "A", "box": b["rgb_box"]}]
        for variant, q, answer, qid in (("class", class_q, letter, p["class_id"]), ("presence", presence_q, "A", p["presence_id"])):
            out[seq.name].append(dict(id=qid, seq=seq, t_us=p["t"], task="F7", variant=variant, question=q, answer=answer,
                                      metric="choice", truth=answer, options=["A", "B"], frames=p["frames"],
                                      window_us=WINDOW, targets=marks))
    donors = positives
    if dataset == "peod":
        donors = sorted((p for p in positives if benchmark_size_ok(p["box"]["rgb_box"], dataset)), key=lambda p: p["seed_id"])
    used = set()
    for p in donors:
        found = match(p, p["seed_id"], pools.get(pool_split(p["seq"]), []), used)
        if found is None:
            continue
        f, box = found
        seq = f["seq"]
        refs = [{"name": "A", "rgb_box_xyxy": box, "event_box_xyxy": list(box) if dataset == "peod" else None,
                 "reference_t_us": f["t"], "reference_type": NO_REFERENCE}]
        out[seq.name].append(dict(id=question_id("F7", VARIANT_ID["presence"], dataset, pool_split(seq), seq.name, f["t"],
                                                 refs, [], presence_q),
                                  seq=seq, t_us=f["t"], task="F7", variant="presence", question=presence_q, answer="B",
                                  metric="choice", truth="B", options=["A", "B"], frames=f["frames"], window_us=WINDOW,
                                  targets=[{"name": "A", "box": box}]))
    return dict(out)


def questions(seq: Sequence, split: str, tasks=("F7",)):
    if "F7" not in tasks:
        return
    for r in dataset_rows(seq.root, seq.dataset, seq.raw).get(seq.name, []):
        yield row(split=split, **{k: v for k, v in r.items() if k != "seq"}, seq=seq)
