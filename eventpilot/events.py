"""Event windows: read (start, end] from an HDF5 event file and bin it into 50 ms histograms for RVT."""

from __future__ import annotations

import math
from typing import Any

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401  (registers the compression filters of some source datasets)
except ImportError:
    pass

STEP_US = 50_000
BINS = 10                 # time bins per step and polarity
INPUT_HW = (512, 640)     # encoder input (height, width)
STEPS_PER_WINDOW = 10     # 0.5 s windows; map questions use 2 s (40 steps)
MAX_STEPS = 40
COUNT_CLIP = 10           # per-cell count clip
CELLS_PER_STEP = 2 * BINS * INPUT_HW[0] * INPUT_HW[1]

Events = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def num_steps(window_us) -> int:
    duration = int(window_us[1]) - int(window_us[0])
    if duration <= 0 or duration % STEP_US:
        raise ValueError(f"event window {window_us} is not a whole number of 50 ms steps")
    return duration // STEP_US


def _upper_bound(ts, value: int, lo: int, hi: int) -> int:
    """First index in [lo, hi) whose timestamp is > value (binary search on the HDF5 dataset)."""
    while lo < hi:
        mid = (lo + hi) // 2
        if int(ts[mid]) <= value:
            lo = mid + 1
        else:
            hi = mid
    return lo


def window_bounds(h5: h5py.File, start: int, end: int) -> tuple[int, int]:
    """Indices of the events with start < t <= end, searched through the millisecond index."""
    ts = h5["events/t"]
    n = len(ts)
    if not n:
        return 0, 0
    lo, hi = 0, n
    if "ms_to_idx" in h5 and len(h5["ms_to_idx"]):
        index = h5["ms_to_idx"]
        offset = _file_offset(h5)
        brackets = []
        for origin in {0, offset}:
            first, last = (start - origin) // 1000, (end - origin) // 1000 + 1
            a = int(index[max(0, min(len(index) - 1, first))]) if first < len(index) else n
            b = int(index[max(0, last)]) if last < len(index) else n
            if 0 <= a <= b <= n and (a == 0 or int(ts[a - 1]) <= start) and (b == n or int(ts[b]) > end):
                brackets.append((a, b))
        if brackets:
            lo, hi = min(brackets, key=lambda ab: ab[1] - ab[0])
    left = _upper_bound(ts, start, lo, hi)
    return left, _upper_bound(ts, end, left, hi)


def _file_offset(h5: h5py.File) -> int:
    if "t_offset" in h5:
        return int(h5["t_offset"][()])
    return int(h5.attrs.get("t_offset", 0))


def read_window(spec: dict[str, Any], rotate180: bool = False, rectify_cache: dict | None = None
                ) -> tuple[Events, tuple[int, int]]:
    """Events (x, y, t, p) of a window in the question's clock, and the sensor size."""
    start, end = map(int, spec["window_us"])
    with h5py.File(spec["path"], "r") as h5:
        shift = _file_offset(h5) if spec.get("add_file_offset") else 0
        a, b = window_bounds(h5, start - shift, end - shift)
        t = np.asarray(h5["events/t"][a:b], dtype=np.int64) + shift
        x = np.asarray(h5["events/x"][a:b], dtype=np.int64)
        y = np.asarray(h5["events/y"][a:b], dtype=np.int64)
        p = np.asarray(h5["events/p"][a:b], dtype=np.int64)
    width, height = map(int, spec["size"])
    if spec.get("rectify_map"):
        cache = {} if rectify_cache is None else rectify_cache
        if spec["rectify_map"] not in cache:
            with h5py.File(spec["rectify_map"], "r") as h5:
                cache[spec["rectify_map"]] = np.asarray(h5["rectify_map"])
        mapping = cache[spec["rectify_map"]]
        keep = (x >= 0) & (x < mapping.shape[1]) & (y >= 0) & (y < mapping.shape[0])
        x, y, t, p = x[keep], y[keep], t[keep], p[keep]
        xy = mapping[y, x]
        x, y = np.rint(xy[:, 0]), np.rint(xy[:, 1])
    if rotate180:
        x, y = width - 1 - x, height - 1 - y
    return (x, y, t, p), (width, height)


def histogram_cells(spec: dict[str, Any], rotate180: bool = False, rectify_cache: dict | None = None
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Non-empty cells of the window's histograms [steps, 20, H, W] and their clipped counts."""
    (x, y, t, p), (width, height) = read_window(spec, rotate180, rectify_cache)
    start, end = map(int, spec["window_us"])
    steps = num_steps((start, end))
    h, w = INPUT_HW
    scale = min(w / width, h / height)
    valid = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y, t, p = x[valid].astype(np.int64), y[valid].astype(np.int64), t[valid], p[valid]
    sx, sy = np.floor(x * scale).astype(np.int64), np.floor(y * scale).astype(np.int64)
    keep = (t > start) & (t <= end) & (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h) & ((p == 0) | (p == 1))
    relative = t[keep] - start - 1
    channel = p[keep] * BINS + (relative % STEP_US) * BINS // STEP_US
    cell = (relative // STEP_US) * (2 * BINS) + channel
    if scale > 1:
        # Each sensor pixel fills the input pixels that map back to it (nearest neighbour), edge cells included.
        nx = np.floor(np.arange(min(w, math.ceil(width * scale))) / scale).astype(np.int64)
        ny = np.floor(np.arange(min(h, math.ceil(height * scale))) / scale).astype(np.int64)
        ax, bx = np.searchsorted(nx, x[keep], side="left"), np.searchsorted(nx, x[keep], side="right")
        ay, by = np.searchsorted(ny, y[keep], side="left"), np.searchsorted(ny, y[keep], side="right")
        parts = []
        for dy in range(math.ceil(scale)):
            for dx in range(math.ceil(scale)):
                ok = (ax + dx < bx) & (ay + dy < by)
                parts.append((cell[ok] * h + ay[ok] + dy) * w + ax[ok] + dx)
        flat = np.concatenate(parts)
    else:
        flat = (cell * h + sy[keep]) * w + sx[keep]
    counts = np.bincount(flat.astype(np.int64), minlength=steps * CELLS_PER_STEP)
    if counts.size > steps * CELLS_PER_STEP:
        raise ValueError("event cell outside the histogram")
    cells = np.flatnonzero(counts)
    return cells, np.minimum(counts[cells], COUNT_CLIP).astype(np.uint8)
