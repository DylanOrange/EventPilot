"""CLI entry point to generate EventPilot questions for a dataset from converted sequences."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from pathlib import Path

from .rows import Sequence, dumps

MODULES = ("motion2d", "ego", "cosec", "dsec", "m3ed", "simulated", "evttc", "emergence", "hidden")


def generators(dataset: str, tasks) -> list:
    """The modules that write the requested question types for this dataset."""
    found, covered = [], set()
    for name in MODULES:
        if importlib.util.find_spec(f"{__package__}.{name}") is None:
            continue
        module = importlib.import_module(f"{__package__}.{name}")
        mine = set(module.TASKS.get(dataset, ())) & set(tasks)
        if mine & covered:
            raise ValueError(f"{sorted(mine & covered)} of {dataset} written by two modules")
        if mine:
            found.append(module)
            covered |= mine
    if set(tasks) - covered:
        raise ValueError(f"no generator for {sorted(set(tasks) - covered)} on {dataset}")
    return found


def sequences(root: Path, dataset: str, raw: Path | None):
    for group in sorted(p.name for p in (root / dataset).iterdir() if p.is_dir()):
        for d in sorted((root / dataset / group).iterdir()):
            if (d / "labels").is_dir():
                yield Sequence(root, dataset, group, d.name, raw)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--dataset", required=True)
    p.add_argument("--tasks", required=True, help="comma-separated question types, e.g. C1,E1,E2")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--raw", type=Path, help="folder of the original datasets")
    p.add_argument("--splits", type=Path, help="JSON {dataset: {sequence: split}}")
    p.add_argument("--sequences", help="comma-separated subset of sequence names")
    a = p.parse_args()
    tasks = tuple(a.tasks.split(","))
    splits = json.loads(a.splits.read_text()).get(a.dataset, {}) if a.splits else {}
    only = set(a.sequences.split(",")) if a.sequences else None
    modules = generators(a.dataset, tasks)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with a.out.open("w") as f:
        for seq in sequences(a.root, a.dataset, a.raw):
            if only and seq.name not in only:
                continue
            for module in modules:
                for r in module.questions(seq, splits.get(seq.name, seq.group), tasks):
                    f.write(dumps(r) + "\n")
                    n += 1
    print(f"{a.out}: {n} questions")


if __name__ == "__main__":
    main()
