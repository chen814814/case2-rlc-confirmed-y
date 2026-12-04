"""Public factor-only design; all private values stay on the server.

Restoration of a three-component state leads to a pair, and restoration of a
pair leads to a single. All are explicitly in the design. Three nonoverlapping
factor cohorts keep these related states within train, val or test.
"""
from __future__ import annotations

from collections import Counter, deque
from itertools import combinations, product
import argparse
import json
from pathlib import Path

PARTS = ("Rf1", "Lf1", "Cf1", "Rf2", "Lf2", "Cf2")
COHORTS = ("train", "val", "test")
# Each split covers mild, moderate and strong offsets. None of these exact
# nonnominal factors occurs among the original confirmed 24 or N0001.
RLC = {p: ((.93, .73, .47, .87, .67, .43, .81, .57, .39)
           if p.startswith("C") else
           (1.12, 1.32, 1.62, 1.18, 1.38, 1.68, 1.23, 1.43, 1.73))
       for p in PARTS}
TRIPLE_LEVELS = ((0, 0, 0), (1, 1, 1), (2, 2, 2),
                 (0, 1, 2), (0, 2, 1), (1, 0, 2),
                 (1, 2, 0), (2, 0, 1), (2, 1, 0),
                 (0, 0, 1), (1, 1, 2), (2, 2, 0))


def key(factors):
    return tuple(factors.get(p, 1.0) for p in PARTS)


def make_rows():
    rows = {}
    for cohort_index, cohort in enumerate(COHORTS):
        levels = range(3 * cohort_index, 3 * cohort_index + 3)
        for part in PARTS:
            for level in levels:
                factors = {part: RLC[part][level]}
                rows[key(factors)] = (factors, cohort)
        for a, b in combinations(PARTS, 2):
            for ia, ib in product(levels, repeat=2):
                factors = {a: RLC[a][ia], b: RLC[b][ib]}
                rows[key(factors)] = (factors, cohort)
        for parts in combinations(PARTS, 3):
            for levels3 in TRIPLE_LEVELS:
                factors = {p: RLC[p][3 * cohort_index + level]
                           for p, level in zip(parts, levels3)}
                rows[key(factors)] = (factors, cohort)
    assert len(rows) == 1179
    for factors, cohort in rows.values():
        for component in factors:
            restored = {k: v for k, v in factors.items() if k != component}
            if restored:
                assert key(restored) in rows
                assert rows[key(restored)][1] == cohort
    return rows


def order_rows(rows):
    buckets = {}
    weights = {"train": .65, "val": .15, "test": .20}
    for size in (1, 2, 3):
        groups = {}
        for factors, cohort in rows.values():
            if len(factors) == size:
                groups.setdefault((cohort, tuple(factors)), []).append((factors, cohort))
        for group in groups.values():
            group.sort(key=lambda item: (
                sum((RLC[p].index(item[0][p]) % 3 - 1) ** 2 for p in item[0]),
                tuple(RLC[p].index(item[0][p]) for p in item[0])))
        queues = {k: deque(v) for k, v in sorted(groups.items())}
        selected = []
        while any(queues.values()):
            counts = Counter(c for _, c in selected)
            cover = Counter((c, p) for f, c in selected for p in f)

            def design_penalty(family):
                cohort, components = family
                existing = [f for f, c in selected if c == cohort]
                if size == 3 and sum(len({p[0] for p in f}) == 3 for f in existing) < .4 * (len(existing) + 1):
                    return len({p[0] for p in components}) != 3
                if size == 2 and sum(any(p.endswith('1') for p in f) and
                                     any(p.endswith('2') for p in f) for f in existing) < .5 * (len(existing) + 1):
                    return not (any(p.endswith('1') for p in components) and
                                any(p.endswith('2') for p in components))
                return False

            families = [family for family, queue in queues.items() if queue]
            families.sort(key=lambda family: (
                counts[family[0]] / weights[family[0]], design_penalty(family),
                sum(cover[(family[0], p)] for p in family[1]),
                max(cover[(family[0], p)] for p in family[1]), family))
            selected.append(queues[families[0]].popleft())
        buckets[size] = deque(selected)
    ordered = []
    while any(buckets.values()):
        for size in (1, 2, 3, 2, 3, 3):
            if buckets[size]:
                ordered.append(buckets[size].popleft())
    return ordered


def make_plan():
    rows = make_rows()
    ordered = order_rows(rows)
    assert len(ordered) == len(rows)
    return dict(
        schema="hwc_public_factor_design_v2", components=list(PARTS),
        target_combined_confirmed_Y=300,
        candidates=[dict(id=f"V{i:04d}", factors=f, cohort=cohort,
                         restored_keys={p: list(key({k: v for k, v in f.items() if k != p}))
                                        for p in f})
                    for i, (f, cohort) in enumerate(ordered, 1)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).resolve().parent.parent / "data_v2" / "factor_plan.json")
    path = parser.parse_args().output
    path.parent.mkdir(parents=True, exist_ok=True)
    plan = make_plan()
    path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(path, dict(Counter(len(r["factors"]) for r in plan["candidates"])))
