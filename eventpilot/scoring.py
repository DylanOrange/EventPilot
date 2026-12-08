"""Answer scoring: accuracy per test part and question family, and trajectory L2 as in ST-P3."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Any, Iterable

FIRST_NUMBER = re.compile(r"(?<![\w.])[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
TOLERANCE_METRICS = ("distance", "speed", "ttc", "distance_change", "angle", "time")


def parse_number(text: str) -> float | None:
    match = FIRST_NUMBER.search(str(text))
    if match is None:
        return None
    value = float(match.group())
    return value if math.isfinite(value) else None


def parse_trajectory(text: str) -> list[list[float]] | None:
    try:
        points = json.loads(str(text).strip())
    except (ValueError, TypeError):
        return None
    if not isinstance(points, list) or len(points) != 6 or any(not isinstance(p, list) or len(p) != 2 for p in points):
        return None
    if not all(type(v) in (int, float) and math.isfinite(v) for p in points for v in p):
        return None
    return [[float(v) for v in p] for p in points]


def tolerance(metric: str, truth: float) -> float:
    y = abs(truth)
    return {"distance": 0.25 * y, "speed": 0.5 if y < 1 else 0.2 * y, "ttc": 0.2 * y, "distance_change": 1.0,
            "angle": 10.0, "time": 0.1}[metric]


def score(prediction: str, question: dict[str, Any]) -> dict[str, Any]:
    """Score one prediction against a question row."""
    metric, truth = question["metric"], question["truth"]
    if metric == "choice":
        value = str(prediction).strip()
        ok = value in question["options"]
        return {"metric": metric, "parse_ok": ok, "correct": ok and value == truth}
    if metric == "json":
        try:
            value = json.loads(str(prediction).strip())
        except (ValueError, TypeError):
            return {"metric": metric, "parse_ok": False, "correct": False}
        return {"metric": metric, "parse_ok": isinstance(value, dict), "correct": isinstance(value, dict) and value == truth}
    if metric == "trajectory":
        points = parse_trajectory(prediction)
        if points is None:
            return {"metric": metric, "parse_ok": False, "correct": None}
        l2 = [math.hypot(p[0] - g[0], p[1] - g[1]) for p, g in zip(points, truth)]
        horizons = [sum(l2[:n]) / n for n in (2, 4, 6)]  # waypoints are 0.5 s apart
        return {"metric": metric, "parse_ok": True, "correct": None,
                "l2": {"1s": horizons[0], "2s": horizons[1], "3s": horizons[2], "avg": sum(horizons) / 3}}
    if metric not in TOLERANCE_METRICS:
        raise ValueError(f"unknown metric {metric!r}")
    if metric == "time" and re.match(r"^\s*no\b", str(prediction), re.I):
        return {"metric": metric, "parse_ok": True, "correct": truth == "no"}
    value = parse_number(prediction)
    if value is None:
        return {"metric": metric, "parse_ok": False, "correct": False}
    if truth == "no":
        return {"metric": metric, "parse_ok": True, "correct": False}
    error = abs(value - truth)
    return {"metric": metric, "parse_ok": True, "correct": error <= tolerance(metric, truth) + 1e-12,
            "absolute_error": error}


def group_key(question: dict[str, Any]) -> str:
    return "/".join([question["dataset"], question["task"]] + ([question["variant"]] if question.get("variant") else []))


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(pairs: Iterable[tuple[dict[str, Any], str]]) -> dict[str, Any]:
    """Scores of one test list: accuracy per ``parts`` and ``families`` with their ``average``, and ``planning`` L2."""
    cells: dict[tuple[str, str], list[bool]] = defaultdict(list)
    l2: dict[tuple[str, str], list[dict]] = defaultdict(list)
    failures: dict[tuple[str, str], int] = defaultdict(int)
    for question, prediction in pairs:
        s = score(prediction, question)
        if s["metric"] == "trajectory":
            key = (question["dataset"], question["part"])
            if s["parse_ok"]:
                l2[key].append(s["l2"])
            else:
                failures[key] += 1
        else:
            cells[(question["part"], group_key(question))].append(bool(s["correct"]))
    accuracy = {cell: sum(v) / len(v) for cell, v in cells.items()}
    parts = sorted({part for part, _ in accuracy})
    families = {}
    for family in "ABCDEF":
        value = _mean([a for (_, group), a in accuracy.items() if group.split("/")[1][0] == family])
        if value is not None:
            families[family] = value
    planning: dict[str, dict] = defaultdict(dict)
    for (dataset, part) in sorted(set(l2) | set(failures)):
        errors = l2[(dataset, part)]
        planning[dataset][part] = {"n": len(errors) + failures[(dataset, part)], "parse_failures": failures[(dataset, part)],
                                   **{k: _mean([e[k] for e in errors]) for k in ("1s", "2s", "3s", "avg")}}
    return {"parts": {p: _mean([a for (q, _), a in accuracy.items() if q == p]) for p in parts},
            "families": families, "average": _mean(list(families.values())) if len(families) == 6 else None,
            "planning": dict(planning),
            "groups": {f"{p}/{g}": {"n": len(cells[(p, g)]), "accuracy": a} for (p, g), a in sorted(accuracy.items())}}
