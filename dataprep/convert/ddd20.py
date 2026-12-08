"""Convert DDD20 DAVIS346 recordings into clock-aligned events, APS frames, CAN ego labels, and the steering model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from .common import EventWriter, write_json

RECORDINGS = Path(__file__).resolve().parents[1] / "data" / "convert_ddd20.json"
WIDTH, HEIGHT = 346, 260
DT = np.dtype([("t", "<i8"), ("x", "<u2"), ("y", "<u2"), ("p", "u1")])
SIGNALS = {"vehicle_speed": ("speed", 1 / 3.6), "steering_wheel_angle": ("steer", 1.),
           "accelerator_pedal_position": ("throttle", .01), "brake_pedal_status": ("brake", 1.),
           "latitude": ("lat", 1.), "longitude": ("lon", 1.), "heading": ("heading", 1.)}
MAX_CAN_GAP_US = 500_000


def packet(header, payload):
    """Decode one packet: type, device timestamps, events or APS frames, and the number of invalid events."""
    typ, src, size, toff, overflow, cap, num, valid = struct.unpack("<hhiiiiii", bytes(header))
    if not (0 <= valid <= num <= cap and size > 0 and len(payload) >= num * size and overflow >= 0):
        raise ValueError(("invalid packet header", typ, size, cap, num, valid, len(payload)))
    b = np.frombuffer(bytes(payload), dtype=np.uint8, count=num * size).reshape(num, size)
    if not num:
        return typ, np.empty(0, dtype="i8"), None, 0
    words = b[:, :4].copy().view("<u4").ravel()
    mask = (words & 1) != 0
    if int(mask.sum()) != valid:
        raise ValueError(("valid count mismatch", valid, int(mask.sum())))
    b, words = b[mask], words[mask]
    if not len(b):
        return typ, np.empty(0, dtype="i8"), None, num - valid
    ts = b[:, toff:toff + 4].copy().view("<u4").ravel().astype("i8") + (int(overflow) << 31)
    if typ == 1:
        ev = np.empty(len(b), DT)
        ev["t"] = ts
        ev["x"], ev["y"], ev["p"] = (words >> 17) & 0x7fff, (words >> 2) & 0x7fff, (words >> 1) & 1
        return typ, ts, ev, num - valid
    if typ == 2:
        frames = []
        for row in b:
            h = row[:36].copy().view("<u4")
            w, hgt, channels = int(h[5]), int(h[6]), (int(h[0]) >> 1) & 7
            if (w, hgt, channels) != (WIDTH, HEIGHT, 1) or int(h[7]) or int(h[8]):
                raise ValueError(("unexpected APS geometry", h.tolist()))
            t = (int(h[3]) + int(h[4])) // 2 + (int(overflow) << 31)
            pixels = row[36:36 + w * hgt * 2].copy().view("<u2").reshape(hgt, w)
            frames.append((t, (pixels >> 8).astype("u1")))
        return typ, np.array([f[0] for f in frames], dtype="i8"), frames, num - valid
    return typ, ts, None, num - valid


def clock_model(pairs) -> dict:
    """Robust affine map from device to host time: median offsets in 10 s bins, median of pairwise slopes."""
    a = np.asarray(pairs, dtype="i8")
    dev, host = a[:, 0], a[:, 1]
    anchor = int(dev[0])
    offsets = host - dev
    off = int(np.median(offsets))
    x, y = (dev - anchor).astype("f8"), (offsets - off).astype("f8")
    bins = (x // 10_000_000).astype("i8")
    bx = np.array([float(np.median(x[bins == k])) for k in np.unique(bins)])
    by = np.array([float(np.median(y[bins == k])) for k in np.unique(bins)])
    slope, intercept = 0., float(np.median(y))
    if len(bx) >= 3:
        slope = float(np.median([(by[j] - by[i]) / (bx[j] - bx[i]) for i in range(len(bx)) for j in range(i + 1, len(bx))]))
        intercept = float(np.median(by - slope * bx))
    residual = y - (intercept + slope * x)
    return dict(device_anchor_us=anchor, offset_anchor_us=off, intercept_us=intercept, slope=slope,
                drift_ppm=slope * 1e6, offset_min_us=int(offsets.min()), offset_max_us=int(offsets.max()),
                residual_p01_p50_p99_us=np.percentile(residual, [1, 50, 99]).tolist(), n_packets=len(a))


def clock_breaks(pairs) -> list[int]:
    """Sustained steps of the host-device offset (isolated receive stalls are not steps)."""
    a = np.asarray(pairs, dtype="i8")
    off = a[:, 1] - a[:, 0]
    cuts = [0]
    for i in np.flatnonzero(np.abs(np.diff(off)) > 500_000) + 1:
        before, after = off[max(cuts[-1], i - 50):i], off[i:min(len(off), i + 20)]
        if len(before) < 10 or len(after) < 10:
            continue
        if np.ptp(np.percentile(after, [10, 90])) < 250_000 and abs(np.median(after) - np.median(before)) > 500_000:
            cuts.append(int(i))
    return cuts + [len(a)]


def map_clock(t, m: dict):
    t = np.asarray(t, dtype="i8")
    return t + m["offset_anchor_us"] + np.rint(m["intercept_us"] + m["slope"] * (t - m["device_anchor_us"])).astype("i8")


def signal_data(f: h5py.File) -> dict:
    """Every recorded CAN signal as (host time, value) rows in time order."""
    arrays = {}
    for key in f:
        if key == "dvs" or "data" not in f[key]:
            continue
        a = f[key]["data"][:]
        if a.ndim != 2 or a.shape[1] != 2:
            continue
        a = a[np.isfinite(a[:, 0]) & (a[:, 0] > 0)]
        if len(a):
            a = a[np.argsort(a[:, 0].astype("i8"), kind="stable")]
        arrays[key] = a
    return arrays


def sparse_ego(arrays: dict, origin: int) -> np.ndarray:
    names = ["speed", "steer", "throttle", "brake"] + [dst for src, (dst, _) in SIGNALS.items()
                                                       if dst in ("lat", "lon", "heading") and len(arrays.get(src, []))]
    parts = []
    for src, (dst, scale) in SIGNALS.items():
        a = arrays.get(src, [])
        if not len(a) or dst not in names:
            continue
        rows = np.empty(len(a), dtype=[("t", "<u8")] + [(k, "<f8") for k in names])
        for k in names:
            rows[k] = np.nan
        t = a[:, 0].astype("i8") - origin
        if np.any(t < 0):
            raise ValueError("negative CAN time")
        rows["t"], rows[dst] = t, a[:, 1] * scale
        parts.append(rows)
    if not parts:
        raise ValueError("no CAN observations")
    ego = np.concatenate(parts)
    return ego[np.argsort(ego["t"], kind="stable")]


def zero_runs(mask: np.ndarray) -> list:
    edges = np.diff(np.r_[False, mask, False].astype("i1"))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def convert(raw: Path, out: Path, name: str, split: str) -> dict:
    dst = out / "ddd20" / split / name
    (dst / "rgb").mkdir(parents=True, exist_ok=False)
    (dst / "labels").mkdir()
    events, frames, pairsets, packet_rows, counts, last, seg = [], [], [[]], [], Counter(), None, 0
    with h5py.File(raw / f"{name}.hdf5", "r") as f:
        arrays = signal_data(f)
        host = f["dvs/timestamp"][:]
        active = np.flatnonzero(host > 0)
        for start in range(0, int(active[-1]) + 1, 512):
            for j, row in enumerate(f["dvs/data"][start:start + 512]):
                idx = start + j
                if host[idx] <= 0:
                    continue
                typ, ts, data, _ = packet(row[1], row[2])
                counts[str(typ)] += 1
                if not len(ts):
                    continue
                if typ == 1:
                    if last is not None and int(ts[0]) < last - 1_000_000:  # the device clock was reset
                        seg += 1
                        pairsets.append([])
                    last = int(ts[0])
                    pairsets[seg].append((int(ts[0]), int(host[idx])))
                    events.append(data)
                    packet_rows.append(idx)
                elif typ == 2:
                    frames.extend((int(t), im, idx) for t, im in data)
    models, model_of_packet, model_start_rows, uncertain, base = [], [], [], [], 0
    for pairs in pairsets:
        cuts = clock_breaks(pairs)
        for left, right in zip(cuts[:-1], cuts[1:]):
            models.append(clock_model(pairs[left:right]))
            model_start_rows.append(packet_rows[base + left])
            model_of_packet.extend([len(models) - 1] * (right - left))
        base += len(pairs)
    for j, (a, mi) in enumerate(zip(events, model_of_packet)):
        a["t"] = map_clock(a["t"], models[mi])
        residual = int(host[packet_rows[j]]) - int(a["t"][0])
        if abs(residual) > 250_000:
            uncertain.append(dict(packet_row=int(packet_rows[j]), host_residual_us=residual,
                                  mapped_host_start_us=int(a["t"][0]), mapped_host_end_us=int(a["t"][-1])))
    ev = np.concatenate(events)
    del events
    ft = np.array([int(map_clock(t, models[max(0, int(np.searchsorted(model_start_rows, row, side="right")) - 1)]))
                   for t, _, row in frames], dtype="i8")
    origin = min(int(ev["t"].min()), int(ft.min()), *(int(a[:, 0].min()) for a in arrays.values() if len(a)))
    ev["t"] -= origin
    ft -= origin
    if np.any(ev["t"][1:] < ev["t"][:-1]):
        ev = ev[np.argsort(ev["t"], kind="stable")]
    if np.any(ev["x"] >= WIDTH) or np.any(ev["y"] >= HEIGHT):
        raise ValueError("event outside the sensor")
    frame_order = np.argsort(ft, kind="stable")
    ft = ft[frame_order]
    for i, j in enumerate(frame_order):
        Image.fromarray(frames[j][1]).save(dst / "rgb" / f"{i:06d}.png")
    del frames
    np.savetxt(dst / "rgb_timestamps.txt", ft, fmt="%d")
    ego = sparse_ego(arrays, origin)
    np.save(dst / "labels" / "ego.npy", ego, allow_pickle=False)
    writer = EventWriter(dst / "events.h5", WIDTH, HEIGHT, origin, "ddd20", extra_attrs={
        "timestamp_convention": "relative_us; original_host_us = t + t_offset",
        "ms_to_idx_convention": "searchsorted(events/t,k*1000,side=left)"})
    writer.append({k: ev[k] for k in DT.names})
    writer.close(base=0)
    with h5py.File(dst / "events.h5", "r") as f:
        index = f["ms_to_idx"][:]
    can_ranges = {}
    for k in ego.dtype.names[1:]:
        ts = ego["t"][np.isfinite(ego[k])]
        can_ranges[k] = [int(ts[0]), int(ts[-1])] if len(ts) else None
    write_json(dst / "coverage.json", dict(
        sequence=name, event_range_us=[int(ev["t"][0]), int(ev["t"][-1])], aps_range_us=[int(ft[0]), int(ft[-1])],
        can_ranges_us=can_ranges,
        event_empty_intervals_ge1s_us=[[int(a) * 1000, int(b) * 1000] for a, b in zero_runs(np.diff(index) == 0) if b - a >= 1000],
        aps_gaps_gt1s_us=[[int(ft[i]), int(ft[i + 1])] for i in np.flatnonzero(np.diff(ft) > 1_000_000)],
        clock_uncertain_intervals_us=[[p["mapped_host_start_us"] - origin, p["mapped_host_end_us"] - origin] for p in uncertain]))
    write_json(dst / "clock.json", dict(segments=models, device_resets=len(pairsets) - 1,
                                        clock_discontinuities=len(models) - len(pairsets),
                                        model_start_packet_rows=model_start_rows, uncertain_packets=uncertain,
                                        aps_timestamp="middle of exposure", t_offset=origin))
    write_json(dst / "calib.json", dict(event_size=[WIDTH, HEIGHT], rgb_size=[WIDTH, HEIGHT], alignment="pixel",
                                        event_to_rgb=None, notes="Same DAVIS sensor, native pixel orientation."))
    duration = max(int(ev["t"][-1]), int(ft[-1]), int(ego["t"][-1])) / 1e6
    write_json(dst / "meta.json", dict(source="ddd20", split=split, sequence=name, duration_s=duration,
                                       aps_conversion="uint16 right shift 8"))
    return dict(sequence=name, split=split, events=len(ev), frames=len(ft), packets=dict(counts))


def signal(ego: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(ego[name])
    t, v = ego["t"][ok].astype(np.int64), ego[name][ok].astype(np.float64)
    order = np.argsort(t, kind="stable")
    return t[order], v[order]


def covered(ts: np.ndarray, t0: int, t1: int) -> bool:
    if len(ts) == 0 or ts[0] > t0 or ts[-1] < t1:
        return False
    pts = np.concatenate([[t0], ts[(ts >= t0) & (ts <= t1)], [t1]])
    return bool(np.diff(pts).max() <= MAX_CAN_GAP_US)


def gps_heading_pairs(ego: np.ndarray) -> list[tuple]:
    """(t0, t1, clockwise heading change in rad) over ~5 s GPS spans driven above 8 m/s."""
    tl, lat = signal(ego, "lat")
    tn, lon = signal(ego, "lon")
    if len(tl) < 20 or len(tn) < 20:
        return []
    t = tl
    lon_i = np.interp(t, tn, lon)
    east = np.radians(lon_i - lon_i[0]) * 6_371_000 * math.cos(math.radians(lat[0]))
    north = np.radians(lat - lat[0]) * 6_371_000
    out = []
    for i in range(1, len(t) - 6):
        j = i + 5
        d0 = np.hypot(east[i] - east[i - 1], north[i] - north[i - 1])
        d1 = np.hypot(east[j] - east[j - 1], north[j] - north[j - 1])
        dt0, dt1 = (t[i] - t[i - 1]) / 1e6, (t[j] - t[j - 1]) / 1e6
        if dt0 <= 0 or dt1 <= 0 or d0 / dt0 < 8 or d1 / dt1 < 8:
            continue
        h0 = math.atan2(east[i] - east[i - 1], north[i] - north[i - 1])
        h1 = math.atan2(east[j] - east[j - 1], north[j] - north[j - 1])
        out.append((int((t[i - 1] + t[i]) // 2), int((t[j - 1] + t[j]) // 2), (h1 - h0 + math.pi) % (2 * math.pi) - math.pi))
    return out


def fit_k(seq_dirs) -> dict:
    """Steering model yaw_rate = k * speed * steer (rad), fitted to GPS heading changes."""
    xs, ys = [], []
    for d in seq_dirs:
        ego = np.load(d / "labels" / "ego.npy")
        ts, tv = signal(ego, "speed")
        ss, sv = signal(ego, "steer")
        for t0, t1, dh in gps_heading_pairs(ego):
            if covered(ts, t0, t1) and covered(ss, t0, t1):
                grid = np.arange(t0, t1, 50_000) + 25_000
                xs.append(float(np.sum(np.interp(grid, ts, tv) * np.radians(np.interp(grid, ss, sv))) * 50_000 / 1e6))
                ys.append(dh)
    x, y = np.asarray(xs), np.asarray(ys)
    keep = np.abs(x) > 1.0                                       # spans with turning
    k = float(np.median(y[keep] / x[keep]))
    resid = y[keep] - k * x[keep]
    return {"k": k, "n_pairs": int(len(x)), "n_turning": int(keep.sum()),
            "equivalent_ratio_x_wheelbase_m": round(1 / k, 2) if k else None,
            "resid_deg_median_abs": round(float(np.degrees(np.median(np.abs(resid)))), 2),
            "sign_agreement": round(float(np.mean(np.sign(y[keep]) == np.sign(x[keep]))), 3)}


def check_md5(path: Path, expected: str) -> None:
    md5 = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            md5.update(block)
    if md5.hexdigest() != expected:
        raise ValueError(f"MD5 mismatch: {path}")


def run(job):
    return convert(*job)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", required=True, type=Path, help="folder with the extracted <rec>.hdf5 files")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--md5", type=Path, help="official md5sums.txt")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    table = json.loads(RECORDINGS.read_text())
    jobs = [(a.raw, a.out, rec, split) for split in ("train", "test") for rec in table[split]]
    if a.md5:
        sums = {Path(line.split()[-1]).name: line.split()[0] for line in a.md5.read_text().splitlines() if line.strip()}
        for _, _, rec, _ in jobs:
            check_md5(a.raw / f"{rec}.hdf5", sums[f"{rec}.hdf5"])
    with ProcessPoolExecutor(a.workers) as pool:
        for info in pool.map(run, jobs):
            print(json.dumps(info), flush=True)
    fit = fit_k(sorted((a.out / "ddd20" / "train").iterdir()))
    write_json(a.out / "ddd20" / "labels_summary.json", {"steering_fit": fit})
    print("steering fit", json.dumps(fit), flush=True)


if __name__ == "__main__":
    main()
