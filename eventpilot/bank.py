"""The question bank: training rows with sampling weights, read lazily, and test lists. Format: docs/benchmark_details.md."""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np


def _scan(args: tuple[int, str]) -> tuple[int, list[int], list[float]]:
    file_id, path = args
    offsets, weights, offset = [], [], 0
    with open(path, "rb") as f:
        for line in f:
            offsets.append(offset)
            weights.append(float(json.loads(line)["weight"]))
            offset += len(line)
    return file_id, offsets, weights


class TrainIndex:
    """Byte offsets and sampling weights of every training row; rows are read lazily."""

    def __init__(self, files: list[str], file_id: np.ndarray, offset: np.ndarray, weight: np.ndarray) -> None:
        self.files, self.file_id, self.offset, self.weight = files, file_id, offset, weight
        self._handles: dict[int, Any] = {}

    @classmethod
    def build(cls, train_dir: str | Path, cache_dir: str | Path) -> "TrainIndex":
        files = sorted(str(p) for p in Path(train_dir).glob("*.jsonl"))
        if not files:
            raise FileNotFoundError(f"no training pools in {train_dir}")
        key = json.dumps([(f, os.path.getsize(f), int(os.path.getmtime(f))) for f in files])
        cache = Path(cache_dir) / f"train_index_{hashlib.sha256(key.encode()).hexdigest()[:16]}.npz"
        if cache.exists():
            z = np.load(cache)
            return cls(files, z["file_id"], z["offset"], z["weight"])
        with ProcessPoolExecutor(max_workers=min(len(files), 32)) as pool:
            parts = sorted(pool.map(_scan, enumerate(files)))
        file_id = np.concatenate([np.full(len(o), i, np.int16) for i, o, _ in parts])
        offset = np.concatenate([np.asarray(o, np.int64) for _, o, _ in parts])
        weight = np.concatenate([np.asarray(w, np.float64) for _, _, w in parts])
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.npz")
        np.savez(tmp, file_id=file_id, offset=offset, weight=weight)
        os.replace(tmp, cache)
        return cls(files, file_id, offset, weight)

    def __len__(self) -> int:
        return len(self.offset)

    def __getitem__(self, i: int) -> dict[str, Any]:
        fid = int(self.file_id[i])
        if fid not in self._handles:
            self._handles[fid] = open(self.files[fid], "rb")
        f = self._handles[fid]
        f.seek(int(self.offset[i]))
        return json.loads(f.readline())

    def __getstate__(self):  # loader workers open their own file handles
        return {**self.__dict__, "_handles": {}}


def read_list(path: str | Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f]
