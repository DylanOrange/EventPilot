"""Helpers for building released question rows: sequence metadata, 4-frame inputs, event windows, and SHA-256 IDs."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

# Hash inputs for released question IDs; changing any of these strings changes the IDs.
ID_SCHEMA = "qa_v4_revised_20261028_v1"
ID_SCHEMA_COSEC = "qa_v4_revised_20261028"
ID_REWRITE = "policy_20261104"
ID_GEOMETRY = "geometry_v1_20261028"
ID_DATASET = {"av2": "v2e_av2", "nuscenes": "v2e_nuscenes", "ddd20": "ddd20_derived", "dsec": "dsec3dod"}
SIMULATED = ("av2", "nuscenes")
DOWNSAMPLED = ("m3ed", "peod", "evttc", "cosec")  # 1280x720 or 1200x624 sensors, read at half resolution
# DSEC keeps its original folder layout, rectification map, and t_offset-relative event times.
DSEC = dict(timestamps="images/timestamps.txt", frames="images/left/rectified/{:06d}.png",
            events="events/left/events.h5", rectify_map="events/left/rectify_map.h5", event_size=(640, 480))


class Sequence:
    """One sequence folder and the files every generator needs."""

    def __init__(self, root: str | Path, dataset: str, group: str, name: str, raw: str | Path | None = None) -> None:
        self.root, self.dataset, self.group, self.name = Path(root), dataset, group, name
        self.raw = Path(raw) if raw else None
        self.rel = Path(dataset) / group / name
        self.dir = self.root / self.rel

    @property
    def simulated(self) -> bool:
        return self.dataset in SIMULATED

    @lru_cache(maxsize=None)
    def rgb(self) -> tuple[np.ndarray, list[str]]:
        """Frame times (us) and frame paths relative to the root, in time order."""
        if self.dataset == "dsec":
            ts = np.loadtxt(self.dir / DSEC["timestamps"], dtype="i8", ndmin=1)
            return ts, [str(self.rel / DSEC["frames"].format(i)) for i in range(len(ts))]
        ts = np.loadtxt(self.dir / "rgb_timestamps.txt", dtype="i8", ndmin=1)
        suffix = ".jpg" if self.simulated else ".png"
        return ts, [str(self.rel / "rgb" / f"{i:06d}{suffix}") for i in range(len(ts))]

    @lru_cache(maxsize=None)
    def ego(self) -> np.ndarray:
        return np.load(self.dir / "labels" / "ego.npy")

    @lru_cache(maxsize=None)
    def calib(self) -> dict:
        return json.loads((self.dir / "calib.json").read_text())

    @property
    def events_name(self) -> str:
        if self.dataset == "dsec":
            return DSEC["events"]
        return "events_ds2.h5" if self.dataset in DOWNSAMPLED else "events.h5"

    @lru_cache(maxsize=None)
    def event_size(self) -> tuple[int, int]:
        if self.dataset == "dsec":
            return DSEC["event_size"]
        with h5py.File(self.dir / self.events_name, "r") as f:
            return int(f.attrs["width"]), int(f.attrs["height"])

    @lru_cache(maxsize=None)
    def rgb_to_event(self) -> list[list[float]]:
        """3x3 map from RGB pixels to pixels of the event file read for the questions."""
        cal = self.calib()
        if cal.get("rgb_to_event") is not None:
            h = np.asarray(cal["rgb_to_event"], np.float64)
        elif "K_camRect0" in cal:  # DSEC: rectified frame camera (camRect1) to rectified event camera (camRect0)
            r10 = np.asarray(cal["T_camRect1_camRect0"])[:3, :3]
            h = np.asarray(cal["K_camRect0"]) @ np.linalg.inv(r10) @ np.linalg.inv(np.asarray(cal["K_camRect1"]))
            return h.tolist()
        elif tuple(cal.get("rgb_size", ())) == tuple(cal["event_size"]):
            h = np.eye(3)  # same sensor for frames and events (DDD20)
        else:
            raise ValueError(f"no RGB-to-event map in {self.dir / 'calib.json'}")
        native, size = tuple(cal["event_size"]), self.event_size()
        if native != size:
            h = np.diag([size[0] / native[0], size[1] / native[1], 1.0]) @ h
        return h.tolist()


def select_frames(ts: np.ndarray, paths: list[str], t_us: int, window_us: int, count: int = 4) -> list[dict]:
    """The real frames nearest to ``count`` evenly spaced times in [t - window, t]; None if they are not distinct."""
    start, end = t_us - window_us, t_us
    valid = np.flatnonzero((ts >= start) & (ts <= end))
    if len(valid) < count:
        return None
    chosen = [int(valid[np.argmin(abs(ts[valid] - target))]) for target in np.linspace(start, end, count)]
    if len(set(chosen)) != count:
        return None
    return [{"path": paths[k], "time_us": int(ts[k]), "targets": []} for k in chosen]


def question_id(task: str, variant: str | None, dataset: str, group: str, sequence: str, t_us: int,
                targets, target_ids, question: str) -> str:
    """Deterministic SHA-256 question ID matching the released question bank."""
    identity = [ID_SCHEMA, task, variant, ID_DATASET.get(dataset, dataset), group, sequence, int(t_us), targets,
                target_ids, question]
    return digest(json.dumps(identity, sort_keys=True))


def hash_id(*parts) -> str:
    """Hash of a list of plain values (compact JSON); also used as a deterministic sort key."""
    return digest(json.dumps(parts, separators=(",", ":")))


def rewritten_id(*parts) -> str:
    """Id of a question rewritten after it was first written: a hash of the rewrite tag and what it was made from."""
    return hash_id(ID_REWRITE, *parts)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def row(*, id: str, seq: Sequence, split: str, t_us: int, task: str, variant: str | None, question: str,
        answer: str, metric: str, truth, frames: list[dict], window_us: int, question_no_ego: str | None = None,
        options: list[str] | None = None, evidence: dict | None = None, targets: list[dict] | None = None) -> OrderedDict:
    """Build one question row in the released JSONL schema with targets marked on the current frame."""
    if targets:
        frames = frames[:-1] + [dict(frames[-1], targets=targets)]
    out = OrderedDict(id=id, dataset=seq.dataset, split=split, sequence=seq.name, time_us=int(t_us), task=task,
                      variant=variant, question=question)
    if question_no_ego is not None:
        out["question_no_ego"] = question_no_ego
    out.update(answer=answer, metric=metric, truth=truth)
    if options is not None:
        out["options"] = options
    if evidence is not None:
        out["evidence"] = evidence
    events = OrderedDict(path=str(seq.rel / seq.events_name), window_us=[int(t_us) - window_us, int(t_us)],
                         size=list(seq.event_size()))
    if seq.dataset == "dsec":
        events.update(rectify_map=str(seq.rel / DSEC["rectify_map"]), add_file_offset=True)
    out["inputs"] = OrderedDict(frames=frames, events=events, rgb_to_event=seq.rgb_to_event())
    if seq.dataset == "ddd20":
        out["inputs"]["rotate180"] = True  # the DDD20 camera is mounted upside down
    return out


def dumps(r: dict) -> str:
    return json.dumps(r, separators=(",", ":"))
