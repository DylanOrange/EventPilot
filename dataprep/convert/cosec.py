"""Convert CoSEC sequences into events, RGB frames, 2D tracks, depth targets, and calibration."""

from __future__ import annotations

import argparse
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

import cv2
import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

from .common import downsample, link_or_copy, write_json

SPLITS = Path(__file__).resolve().parents[1] / "data" / "splits.json"
WIDTH, HEIGHT = 1200, 624
CLASSES = ["car", "person", "rider", "truck", "bus", "train", "motorcycle", "bicycle"]
TRACK = [("t", "u8"), ("x", "f4"), ("y", "f4"), ("w", "f4"), ("h", "f4"), ("class_id", "u1"),
         ("class_confidence", "f4"), ("track_id", "u4")]
TARGET = [("t", "u8"), ("track_id", "u4"), ("class_id", "u1"), ("depth_m", "f4"), ("valid_depth_pixels", "u4"),
          ("moving", "i1")]
ZIPS = ("img_co_left", "depth_co", "segment_co", "detection_co")


def extract(src: Path) -> None:
    """Extract the zips of a sequence to ``extracted/<name>/`` (once)."""
    for name in ZIPS:
        path = src / f"{name}.zip"
        if not path.exists() or (src / "extracted" / name).exists():
            continue
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                p = PurePosixPath(info.filename)
                if p.is_absolute() or ".." in p.parts:
                    raise ValueError(f"unsafe member {info.filename} in {path}")
            z.extractall(src / "extracted" / name)


def data_dir(src: Path, kind: str) -> Path:
    return src / "extracted" / kind / kind


def labels(src: Path, out: Path, times: np.ndarray) -> dict:
    seg, det, depth = data_dir(src, "segment_co"), data_dir(src, "detection_co"), data_dir(src, "depth_co")
    if not seg.exists() and not det.exists():
        return {"boxes": 0}
    tracks, targets, provenance, active, next_id = [], [], [], {}, 0
    for frame, t in enumerate(times):
        p, mode = seg / f"{frame:06d}.json", "polygon"
        if not p.exists():
            p, mode = det / f"{frame:06d}.json", "rectangle"
        if not p.exists():
            continue
        a = json.loads(p.read_text())
        assert a["imageWidth"] == WIDTH and a["imageHeight"] == HEIGHT
        groups = {}
        for i, s in enumerate(a["shapes"]):
            if s["label"] not in CLASSES:
                continue
            gid = s.get("group_id")
            groups.setdefault((s["label"], gid if gid is not None else f"unlinked_{i}"), []).append(s)
        objects = []
        d = cv2.imread(str(depth / f"{frame:06d}.png"), cv2.IMREAD_UNCHANGED)
        for (name, gid), shapes in groups.items():
            pts = np.concatenate([np.asarray(s["points"], float) for s in shapes])
            lo, hi = pts.min(0), pts.max(0)
            if np.any(hi <= lo):
                continue
            mask = np.zeros((HEIGHT, WIDTH), np.uint8)
            for s in shapes:
                xy = np.rint(s["points"]).astype("i4")
                if s["shape_type"] == "polygon":
                    cv2.fillPoly(mask, [xy], 1)
                elif s["shape_type"] == "rectangle":
                    cv2.rectangle(mask, tuple(xy[0]), tuple(xy[1]), 1, -1)
                else:
                    raise ValueError(s["shape_type"])
            vals = d[(mask > 0) & (d > 0)].astype(float) / 256 if d is not None else np.array([])
            state = {(s.get("description") or "").strip().lower() for s in shapes}
            moving = 1 if state == {"moving"} else (0 if state == {"stationary"} else -1)
            objects.append({"box": np.r_[lo, hi], "class": CLASSES.index(name),
                            "depth": float(np.median(vals)) if len(vals) else float("nan"), "valid": len(vals),
                            "moving": moving, "group": gid})
        ids = np.full(len(objects), -1, int)
        old = [(tid, v) for tid, v in active.items() if frame - v["frame"] <= 3]
        if objects and old:
            cost = np.full((len(old), len(objects)), 1e6)
            for i, (_, v) in enumerate(old):
                for j, obj in enumerate(objects):
                    if v["class"] != obj["class"]:
                        continue
                    a_, b_ = v["box"], obj["box"]
                    inter = np.prod(np.maximum(0, np.minimum(a_[2:], b_[2:]) - np.maximum(a_[:2], b_[:2])))
                    union = np.prod(a_[2:] - a_[:2]) + np.prod(b_[2:] - b_[:2]) - inter
                    iou = inter / max(union, 1e-6)
                    if iou >= .2:
                        cost[i, j] = 1 - iou
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e6:
                    ids[j] = old[i][0]
        for j, o in enumerate(objects):
            if ids[j] < 0:
                ids[j], next_id = next_id, next_id + 1
            tid = int(ids[j])
            active[tid] = {**o, "frame": frame}
            x, y, x2, y2 = o["box"]
            tracks.append((int(t), x, y, x2 - x, y2 - y, o["class"], 1., tid))
            targets.append((int(t), tid, o["class"], o["depth"], o["valid"], o["moving"]))
            provenance.append({"frame": frame, "t": int(t), "track_id": tid, "source_group": o["group"], "region": mode,
                               "source_json": str(p.relative_to(src))})
        active = {k: v for k, v in active.items() if frame - v["frame"] <= 3}
    out.mkdir(exist_ok=True)
    np.save(out / "tracks.npy", np.array(tracks, dtype=TRACK))
    np.save(out / "targets.npy", np.array(targets, dtype=TARGET))
    write_json(out / "classes.json", dict(enumerate(CLASSES)))
    write_json(out / "source_records.json", provenance)
    return {"boxes": len(tracks), "tracks": next_id}


def convert(raw: Path, out: Path, seq: str, split: str) -> dict:
    src = raw / seq
    extract(src)
    dst = out / "cosec" / split / seq
    dst.mkdir(parents=True, exist_ok=True)
    times = np.loadtxt(src / "timestamps.txt", dtype="i8", ndmin=1)
    assert np.all(np.diff(times) > 0) and np.all(times >= 0)
    intr = json.loads((src / "intrinsics.json").read_text())
    assert intr["Co_Rect_L"]["resolution"] == [HEIGHT, WIDTH]
    with h5py.File(src / "events_co_left.h5") as f, h5py.File(dst / "events.h5", "w") as g:
        n = len(f["t"])
        assert n > 0 and all(len(f[k]) == n for k in "xypt")
        ds = {k: g.create_dataset("events/" + k, (n,), dtype=dt, chunks=(min(n, 1_000_000),), compression="lzf")
              for k, dt in (("x", "u2"), ("y", "u2"), ("t", "i8"), ("p", "u1"))}
        last = -1
        for lo in range(0, n, 1_000_000):
            a = {k: f[k][lo:lo + 1_000_000] for k in "xypt"}
            assert a["t"][0] >= last and np.all(np.diff(a["t"]) >= 0)
            assert np.all(a["x"] < WIDTH) and np.all(a["y"] < HEIGHT) and np.isin(a["p"], [0, 1]).all()
            last = int(a["t"][-1])
            for k in ds:
                ds[k][lo:lo + len(a[k])] = a[k]
        ts = ds["t"][:]
        idx = np.searchsorted(ts, np.arange(int(ts[-1] // 1000) + 2, dtype="i8") * 1000)
        g.create_dataset("ms_to_idx", data=idx.astype("u8"), compression="lzf")
        g.attrs.update(t_offset=0, width=WIDTH, height=HEIGHT, source="cosec", is_simulated=False, simulator="")
        source_index = f["ms_to_idx"][:]
        check = np.linspace(0, min(len(source_index), len(idx)) - 1, 100, dtype=int)
        assert np.array_equal(source_index[check], idx[check]), "source ms_to_idx convention differs"
        t0, t1 = int(f["t"][0]), int(f["t"][-1])
    downsample(dst / "events.h5")
    frames = sorted(p for p in data_dir(src, "img_co_left").iterdir() if p.is_file())
    assert len(frames) == len(times)
    (dst / "rgb").mkdir(exist_ok=True)
    for p in frames:
        link_or_copy(p, dst / "rgb" / p.name)
    np.savetxt(dst / "rgb_timestamps.txt", times, fmt="%d")
    extrinsics = src / "extrinsics.json"
    write_json(dst / "calib.json", {
        "event_size": [WIDTH, HEIGHT], "rgb_size": [WIDTH, HEIGHT], "alignment": "pixel", "event_to_rgb": None,
        "intrinsics": intr, "extrinsics": json.loads(extrinsics.read_text()) if extrinsics.exists() else None,
        "notes": "Already rectified Co_Rect_L; original extrinsic units preserved, not normalized."})
    lab = labels(src, dst / "labels", times)
    write_json(dst / "meta.json", {"source": "cosec", "split": split, "sequence": seq, "duration_s": (t1 - t0) / 1e6,
                                   "conditions": ["night" if "_Night_" in seq else "day"], "alignment": "pixel"})
    return {"sequence": seq, "events": n, "frames": len(frames), **lab}


def run(job):
    return convert(*job)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", required=True, type=Path, help="folder with one sub-folder per CoSEC sequence")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    splits = json.loads(SPLITS.read_text())["cosec"]
    with ProcessPoolExecutor(a.workers) as pool:
        for info in pool.map(run, [(a.raw, a.out, seq, split) for seq, split in sorted(splits.items())]):
            print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
