"""Convert PEOD sequences into HDF5 events, linked RGB frames, and Hungarian-matched 2D object tracks."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from .common import EventWriter, downsample, link_or_copy, write_json

EXCLUSIONS = Path(__file__).resolve().parents[1] / "data" / "convert_peod_exclusions.json"
WIDTH, HEIGHT = 1280, 720
REORDER_WINDOW_US = 10_000
TRACK_DTYPE = np.dtype([("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1"),
                        ("class_confidence", "<f4"), ("track_id", "<u4")])
GROUP_ORDER = {"test_challenge": 0, "test_normal": 1, "train": 2}


def dat_header(path: Path) -> dict:
    """Header of a Prophesee DAT file of 8-byte CD records (event types 0 and 12)."""
    fields, lines = {}, []
    with open(path, "rb") as f:
        while True:
            position = f.tell()
            prefix = f.read(2)
            f.seek(position)
            if prefix != b"% ":
                break
            line = f.readline(8192)
            if not line.endswith(b"\n"):
                raise ValueError("malformed DAT header")
            decoded = line.decode("ascii").strip()
            lines.append(decoded)
            words = decoded.split()
            if len(words) >= 3 and words[1] in ("Width", "Height"):
                fields[words[1].lower()] = int(words[2])
        if not lines:
            raise ValueError("DAT file without header")
        record = f.read(2)
        if len(record) != 2 or record[0] not in (0, 12) or record[1] != 8:
            raise ValueError(f"unsupported DAT type/size: {record!r}")
        fields.update(offset=f.tell(), event_type=record[0], record_size=record[1], header=lines)
    size = Path(path).stat().st_size - fields["offset"]
    if size % 8:
        raise ValueError("truncated DAT record")
    fields["event_count"] = size // 8
    if not fields["event_count"]:
        raise ValueError("empty DAT stream")
    return fields


def iter_dat(path: Path, chunk_size: int = 1_000_000, reorder_window_us: int = REORDER_WINDOW_US):
    """Decode CD records in chunks and stably sort events up to ``reorder_window_us`` out of order."""
    header = dat_header(path)
    maximum, pending = -1, None
    with open(path, "rb") as f:
        f.seek(header["offset"])
        while True:
            packed = np.fromfile(f, dtype=np.dtype([("t", "<u4"), ("bits", "<u4")]), count=chunk_size)
            if not len(packed):
                break
            t = packed["t"].astype(np.int64)
            running = np.maximum(np.maximum.accumulate(t), maximum)
            lag = int((running - t).max())
            if lag > reorder_window_us:
                raise ValueError(f"DAT timestamp lateness {lag} us exceeds {reorder_window_us} us in {path}")
            maximum = int(running[-1])
            bits = packed["bits"]
            chunk = {"t": t, "x": (bits & 0x3fff).astype(np.uint16), "y": ((bits >> 14) & 0x3fff).astype(np.uint16),
                     "p": ((bits >> 28) & 1).astype(np.uint8)}
            if pending is not None:
                chunk = {k: np.concatenate((pending[k], chunk[k])) for k in chunk}
            if np.any(np.diff(chunk["t"]) < 0):
                order = np.argsort(chunk["t"], kind="stable")
                chunk = {k: v[order] for k, v in chunk.items()}
            split = int(np.searchsorted(chunk["t"], maximum - reorder_window_us, side="left"))
            if split:
                yield {k: v[:split] for k, v in chunk.items()}
            pending = {k: v[split:] for k, v in chunk.items()}
    if pending is not None and len(pending["t"]):
        yield pending


def write_events(dat: Path, destination: Path) -> dict:
    header = dat_header(dat)
    if (header.get("width"), header.get("height")) != (WIDTH, HEIGHT):
        raise ValueError("unexpected DAT resolution")
    writer, first = None, None
    for chunk in iter_dat(dat):
        if np.any(chunk["x"] >= WIDTH) or np.any(chunk["y"] >= HEIGHT):
            raise ValueError("event outside the image")
        if writer is None:
            first = int(chunk["t"][0])
            writer = EventWriter(destination, WIDTH, HEIGHT, (first // 1000) * 1000, "peod")
        writer.append(chunk)
    if writer.count != header["event_count"]:
        raise ValueError("event count changed while ordering")
    writer.close(base=(first // 1000) * 1000)
    return {"event_count": header["event_count"]}


def check_coverage(dat: Path, frame_times: np.ndarray) -> None:
    """The frames must lie within the event recording (first and last DAT record)."""
    header = dat_header(dat)
    with open(dat, "rb") as f:
        f.seek(header["offset"])
        first = int(np.fromfile(f, dtype="<u4", count=1)[0])
        f.seek(-8, 2)
        last = int(np.fromfile(f, dtype="<u4", count=1)[0])
    if frame_times[0] < first or frame_times[-1] > last:
        raise ValueError(f"frames outside the event recording in {dat}")


def natural_key(value: str):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", value)]


def read_frames(annotation_path: Path, csv_path: Path, rgb_dir: Path):
    """Annotation, images in natural file-name order and their timestamps (checked against the PNG files)."""
    coco = json.loads(annotation_path.read_text())
    images = sorted(coco["images"], key=lambda im: natural_key(im["file_name"]))
    if len({im["id"] for im in images}) != len(images):
        raise ValueError("duplicate image ids")
    with open(csv_path, newline="") as f:
        rows = list(csv.reader(f))
    if any(len(r) != 2 for r in rows):
        raise ValueError("expected two columns in the timestamp CSV")
    timestamps = np.array([int(r[1]) for r in rows], dtype=np.int64)
    if len(timestamps) != len(images):
        raise ValueError(f"{len(timestamps)} timestamps for {len(images)} annotated frames")
    if np.any(timestamps < 0) or np.any(np.diff(timestamps) <= 0):
        raise ValueError("frame clock is negative or not increasing")
    if {p.name for p in rgb_dir.glob("*.png")} != {im["file_name"] for im in images}:
        raise ValueError("PNG files differ from the annotated frames")
    return coco, images, timestamps


def iou_matrix(a, b) -> np.ndarray:
    a, b = np.asarray(a, dtype=float).reshape(-1, 4), np.asarray(b, dtype=float).reshape(-1, 4)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
    inter = np.prod(np.maximum(hi - lo, 0), axis=-1)
    union = np.prod(a[:, 2:], axis=-1)[:, None] + np.prod(b[:, 2:], axis=-1)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def associate(coco: dict, images: list, timestamps: np.ndarray, threshold: float = 0.3, max_gap: int = 2):
    """Link the annotated boxes into tracks per class; returns the box rows and the class names."""
    categories = {int(c["id"]): c["name"] for c in coco["categories"]}
    grouped = defaultdict(list)
    for ann in coco["annotations"]:
        box = np.asarray(ann["bbox"], dtype=float)
        if ann["category_id"] not in categories or not np.isfinite(box).all() or np.any(box[2:] <= 0):
            raise ValueError(f"invalid annotation: {ann}")
        grouped[ann["image_id"]].append(ann)
    active, rows, next_id = {}, [], 0
    for frame, (im, timestamp) in enumerate(zip(images, timestamps)):
        active = {k: v for k, v in active.items() if frame - v["frame"] <= max_gap + 1}
        anns = grouped[im["id"]]
        assigned = {}
        for category in sorted(categories):
            indices = [i for i, ann in enumerate(anns) if ann["category_id"] == category]
            previous = [k for k, v in active.items() if v["class_id"] == category]
            if not indices or not previous:
                continue
            overlaps = iou_matrix([active[k]["bbox"] for k in previous], [anns[i]["bbox"] for i in indices])
            # Invalid links cost more than all valid ones together: most links first, then the highest IoU.
            cost = np.where(overlaps >= threshold, 1 - overlaps, min(overlaps.shape) + 1.)
            for r, c in zip(*linear_sum_assignment(cost)):
                if overlaps[r, c] >= threshold:
                    assigned[indices[c]] = previous[r]
        for i, ann in enumerate(anns):
            track_id = assigned.get(i)
            if track_id is None:
                track_id, next_id = next_id, next_id + 1
            active[track_id] = {"frame": frame, "class_id": ann["category_id"], "bbox": ann["bbox"]}
            rows.append((int(timestamp), *ann["bbox"], ann["category_id"], 1., track_id))
    return np.array(rows, dtype=TRACK_DTYPE), categories


def discover(raw: Path) -> list[dict]:
    result = []
    for annotation in sorted((raw / "Annotations").rglob("*.json")):
        relative = annotation.relative_to(raw / "Annotations")
        if relative.parts[0] == "train":
            group, source = "train", Path("train") / relative.name
        else:
            group, source = "_".join(relative.parts[:-1]).replace("nromal", "normal"), relative
        result.append({"group": group, "sequence": annotation.stem, "annotations": annotation,
                       "dat": raw / "event" / source.with_suffix(".dat"),
                       "timestamps": raw / "timestamp" / source.with_suffix(".csv"),
                       "rgb": raw / "rgb" / source.with_suffix(""), "condition": relative.parent.name})
    result.sort(key=lambda s: (GROUP_ORDER[s["group"]], s["sequence"]))
    excluded = {(e["split"], e["sequence"]) for e in json.loads(EXCLUSIONS.read_text())["sequences"]}
    return [s for s in result if (s["group"], s["sequence"]) not in excluded]


def conditions(item: dict) -> list[str]:
    if item["group"] == "test_challenge":
        return ["adverse"]
    if item["group"] == "test_normal":
        return ["normal"]
    return {"challenge": ["adverse"], "normal": ["normal"], "motion_blur": ["motion_blur"]}.get(item["condition"], [])


def convert(item: dict, out: Path) -> dict:
    coco, images, ts = read_frames(item["annotations"], item["timestamps"], item["rgb"])
    dst = out / "peod" / item["group"] / item["sequence"]
    (dst / "rgb").mkdir(parents=True, exist_ok=False)
    check_coverage(item["dat"], ts)
    stats = write_events(item["dat"], dst / "events.h5")
    downsample(dst / "events.h5")
    frames = []
    for index, im in enumerate(images):
        original = item["rgb"] / im["file_name"]
        with Image.open(original) as image:
            if image.size != (WIDTH, HEIGHT):
                raise ValueError(f"unexpected frame size: {original}")
        link_or_copy(original, dst / "rgb" / f"{index:06d}.png")
        frames.append({"original": im["file_name"], "canonical": f"{index:06d}.png", "image_id": im["id"]})
    np.savetxt(dst / "rgb_timestamps.txt", ts, fmt="%d")
    write_json(dst / "rgb_frames.json", frames)
    tracks, classes = associate(coco, images, ts)
    (dst / "labels").mkdir()
    np.save(dst / "labels" / "tracks.npy", tracks)
    write_json(dst / "labels" / "classes.json", classes)
    write_json(dst / "calib.json", {"event_size": [WIDTH, HEIGHT], "rgb_size": [WIDTH, HEIGHT], "alignment": "pixel",
                                    "event_to_rgb": None, "notes": "Coaxial pixel alignment per PEOD README."})
    write_json(dst / "meta.json", {"source": "peod", "split": item["group"], "sequence": item["sequence"],
                                   "conditions": conditions(item), "license": "MIT (per the PEOD README)",
                                   "tracking": {"method": "class-wise Hungarian IoU", "iou_threshold": 0.3,
                                                "max_missing_frames": 2}})
    return {"sequence": item["sequence"], "group": item["group"], "frames": len(images), "boxes": len(tracks), **stats}


def run(job):
    return convert(*job)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--sequences", nargs="*")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    items = [s for s in discover(a.raw) if not a.sequences or s["sequence"] in a.sequences]
    with ProcessPoolExecutor(a.workers) as pool:
        for info in pool.map(run, [(s, a.out) for s in items]):
            print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
