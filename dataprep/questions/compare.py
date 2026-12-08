"""Verify generated question JSONL files against the released question bank by ID and field values."""

from __future__ import annotations

import argparse
import collections
import json


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("generated")
    p.add_argument("released", nargs="+")
    a = p.parse_args()
    generated = {}
    with open(a.generated) as f:
        for line in f:
            r = json.loads(line)
            generated[r["id"]] = r
    tasks = {r["task"] for r in generated.values()}
    sequences = {r["sequence"] for r in generated.values()}
    released = {}
    for path in a.released:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r["task"] in tasks and r["sequence"] in sequences:
                    released[r["id"]] = r
    missing, differ = collections.Counter(), collections.Counter()
    example = {}
    for key, r in released.items():
        g = generated.get(key)
        if g is None:
            missing[r["task"]] += 1
            example.setdefault("missing", key)
            continue
        for field in (set(r) | set(g)) - {"split", "weight"}:
            if r.get(field) != g.get(field):
                differ[field] += 1
                example.setdefault(field, key)
    print(f"released {len(released)}, generated {len(generated)}, "
          f"generated but not released {sum(k not in released for k in generated)}")
    for task, n in sorted(missing.items()):
        print(f"  {task}: {n} released questions not generated")
    for field, n in sorted(differ.items()):
        print(f"  field {field} differs in {n} questions")
    for what, key in example.items():
        print(f"  e.g. {what}: {key}")
    print("all released questions reproduced" if not missing and not differ else "differences found")


if __name__ == "__main__":
    main()
