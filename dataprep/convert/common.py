"""Shared helpers for dataset converters: HDF5 event writer, millisecond index, and 2x integrate-and-fire downsampler."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import h5py
import numba
import numpy as np

EVENT_DTYPES = (("x", "u2"), ("y", "u2"), ("t", "i8"), ("p", "u1"))
CHUNK = 1_000_000
DOWNSAMPLE_BLOCK = 20_000_000


def write_json(path: str | Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def link_or_copy(src: Path, dst: Path) -> None:
    """Hard link a source file into the output (copy when they are on different file systems)."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def ms_index(t: np.ndarray, base: int, end: int | None = None) -> np.ndarray:
    """Index of the first event at or after ``base + k * 1000`` us, k = 0 .. (end - base) // 1000 + 1."""
    end = int(t[-1]) if end is None else int(end)
    return np.searchsorted(t, base + np.arange((end - base) // 1000 + 2, dtype=np.int64) * 1000).astype("u8")


def ms_index_chunked(t: h5py.Dataset, base: int, end: int) -> np.ndarray:
    """``ms_index`` over an event time dataset read in chunks (the arrays of a long recording do not fit in memory)."""
    grid = base + np.arange((end - base) // 1000 + 2, dtype=np.int64) * 1000
    index = np.full(len(grid), len(t), dtype=np.uint64)
    cursor = 0
    for start in range(0, len(t), CHUNK):
        ts = t[start:start + CHUNK]
        stop = int(np.searchsorted(grid, ts[-1], side="right"))
        if stop > cursor:
            index[cursor:stop] = start + np.searchsorted(ts, grid[cursor:stop], side="left")
            cursor = stop
    return index


class EventWriter:
    """Append events chunk by chunk to a new ``events.h5``; ``close`` writes the millisecond index."""

    def __init__(self, path: str | Path, width: int, height: int, t_offset: int, source: str,
                 simulator: str = "", is_simulated: bool = False, extra_attrs: dict | None = None) -> None:
        self.f = h5py.File(path, "x")
        self.f.attrs.update(t_offset=np.int64(t_offset), width=width, height=height, source=source,
                            is_simulated=is_simulated, simulator=simulator, **(extra_attrs or {}))
        self.ds = {k: self.f.create_dataset(f"events/{k}", (0,), maxshape=(None,), chunks=(CHUNK,), compression="lzf",
                                            dtype=dt) for k, dt in EVENT_DTYPES}
        self.count = 0

    def append(self, events: dict) -> None:
        n = len(events["t"])
        if not n:
            return
        for k, ds in self.ds.items():
            ds.resize((self.count + n,))
            ds[self.count:] = events[k]
        self.count += n

    def close(self, base: int, end: int | None = None) -> None:
        """Write ``ms_to_idx`` from ``base`` to ``end`` (default: the last event) and close the file."""
        t = self.ds["t"]
        end = int(t[-1]) if end is None else end
        self.f.create_dataset("ms_to_idx", data=ms_index_chunked(t, base, end), compression="lzf")
        self.f.close()


@numba.jit(nopython=True, cache=True)
def _filter_events_resize(x, y, p, mask, change_map, fx, fy):
    for index in range(len(x)):
        x_low = x[index] // fx
        y_low = y[index] // fy
        change_map[y_low, x_low] += p[index] * 1.0 / (fx * fy)
        if abs(change_map[y_low, x_low]) >= 1:
            mask[index] = True
            change_map[y_low, x_low] -= p[index]
    return mask, change_map


def downsample(src: str | Path, dst: str | Path | None = None, factor: int = 2) -> int:
    """Write an integrate-and-fire downsampled copy of ``src`` (default ``events_ds2.h5``) and return the event count."""
    src = Path(src)
    dst = Path(dst) if dst else src.with_name(f"events_ds{factor}.h5")
    tmp = dst.with_suffix(".h5.tmp")
    with h5py.File(src, "r") as f:
        attrs = dict(f.attrs)
        width, height = int(attrs["width"]), int(attrs["height"])
        total = len(f["events/t"])
        change_map = np.zeros((height // factor, width // factor), np.float32)
        with h5py.File(tmp, "w") as out:
            ds = {k: out.create_dataset(f"events/{k}", (0,), maxshape=(None,), chunks=(CHUNK,), compression="lzf",
                                        dtype=dt) for k, dt in EVENT_DTYPES}
            n_out = 0
            for start in range(0, total, DOWNSAMPLE_BLOCK):
                stop = min(start + DOWNSAMPLE_BLOCK, total)
                x = f["events/x"][start:stop].astype(np.int64)
                y = f["events/y"][start:stop].astype(np.int64)
                p = 2 * f["events/p"][start:stop].astype(np.int64).clip(0, 1) - 1
                t = f["events/t"][start:stop].astype(np.int64)
                keep = (x < (width // factor) * factor) & (y < (height // factor) * factor)
                mask = np.zeros(len(x), np.bool_)
                mask, change_map = _filter_events_resize(x, y, p, mask, change_map, factor, factor)
                mask &= keep
                sel = {"x": (x[mask] // factor).astype("u2"), "y": (y[mask] // factor).astype("u2"),
                       "t": t[mask], "p": ((p[mask] + 1) // 2).astype("u1")}
                m = int(mask.sum())
                for k, d in ds.items():
                    d.resize((n_out + m,))
                    d[n_out:] = sel[k]
                n_out += m
            ts = ds["t"][:]
            offset = int(attrs.get("t_offset", 0))
            n_ms = int((ts[-1] - offset) // 1000) + 2 if n_out else 1
            out.create_dataset("ms_to_idx", compression="lzf",
                               data=np.searchsorted(ts, offset + np.arange(n_ms, dtype=np.int64) * 1000).astype("u8"))
            out.attrs.update({**attrs, "width": width // factor, "height": height // factor,
                              "downsampling": f"integrate-and-fire x{factor} (RVT/FlexEvent); source {src.name}",
                              "source_events": total})
    tmp.rename(dst)
    return n_out


def frame_name(index: int, suffix: str = ".png") -> str:
    return f"{index:06d}{suffix}"
