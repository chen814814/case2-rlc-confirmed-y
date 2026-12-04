"""Plan and verify held-out restoration comparisons for Case2."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def factor_key(factors):
    return tuple(sorted(factors.items()))


def child_keys(row):
    factors = row["factors"]
    return {part: factor_key({k: v for k, v in factors.items() if k != part})
            for part in factors}


def restored_truth(outcomes):
    indexed = {(o["cohort"], factor_key(o["factors"])): o for o in outcomes}
    result = []
    for base in outcomes:
        factors = base["factors"]
        if len(factors) < 2:
            continue
        children = {part: indexed.get((base["cohort"], key))
                    for part, key in child_keys(base).items()}
        if any(child is None for child in children.values()):
            status, best = "missing_confirmed_restoration_child", None
        else:
            winners = [part for part, child in children.items()
                       if child["lambda_low"] > base["lambda_high"] and
                       all(part == other or child["lambda_low"] > peer["lambda_high"]
                           for other, peer in children.items())]
            status = "strict_first" if len(winners) == 1 else "overlapping_or_non_improving"
            best = winners[0] if len(winners) == 1 else None
        result.append(dict(base=base["state_id"], cohort=base["cohort"],
                           changed=list(factors), status=status, best=best,
                           children={p: v["state_id"] if v else None
                                     for p, v in children.items()}))
    return result


def rank_audit(truth, minimum, minimum_triples):
    held_out = [row for row in truth if row["cohort"] == "test"]
    strict = [row for row in held_out if row["status"] == "strict_first"]
    by_size = Counter(str(len(row["changed"])) for row in strict)
    return dict(passed=len(strict) >= minimum and by_size["3"] >= minimum_triples,
                minimum_strict=minimum, minimum_strict_triples=minimum_triples,
                test_groups=len(held_out), strict_test_groups=len(strict),
                strict_test_by_cardinality=dict(by_size),
                test_status_counts=dict(Counter(row["status"] for row in held_out)),
                test_winners=dict(Counter(row["best"] for row in strict)))


def schedule(candidates, minimum, minimum_triples):
    """Keep the frozen candidate IDs and split slots. Run test children first."""
    if not 0 < minimum_triples <= minimum:
        raise ValueError("Require 0 < minimum_strict_triples <= minimum_strict")
    if len({row["id"] for row in candidates}) != len(candidates):
        raise ValueError("Duplicate IDs in frozen candidate pool")
    # N0001 is the separate Pilot. All designed rows have one to three changes.
    design = [row for row in candidates if row["id"] != "N0001"]
    indexed = {factor_key(row["factors"]): row for row in design}
    if len(indexed) != len(design):
        raise ValueError("Duplicate physical factor state in frozen candidate pool")
    for row in design:
        for key in child_keys(row).values():
            if key and (key not in indexed or indexed[key]["cohort"] != row["cohort"]):
                raise ValueError(f"Missing or cross-split recovery control for {row['id']}: {key}")
    test = [row for row in design if row["cohort"] == "test"]
    ordered = {}

    def add(row):
        if row["id"] in ordered:
            return
        for key in child_keys(row).values():
            if key:
                add(indexed[key])
        ordered[row["id"]] = row

    # Reuse early moderate offsets across families. This closes triple groups
    # before scheduling the long tail of test pairs and triples.
    triples = [row for row in test if len(row["factors"]) == 3]
    first_triples = triples[:max(minimum_triples * 3, 12)]
    for row in first_triples + test:
        add(row)
    replacement = iter(ordered.values())
    queue = [next(replacement) if row["cohort"] == "test" and row["id"] != "N0001"
             else row for row in candidates]

    def coverage(rows):
        keys = {factor_key(row["factors"]) for row in rows if row["cohort"] == "test"}
        groups = Counter(str(len(row["factors"])) for row in rows
                         if row["cohort"] == "test" and len(row["factors"]) >= 2
                         and all(key in keys for key in child_keys(row).values()))
        return {"2": groups["2"], "3": groups["3"]}

    before, after, full = coverage(candidates[:276]), coverage(queue[:276]), coverage(queue)
    if sum(full.values()) < minimum or full["3"] < minimum_triples:
        raise ValueError("Holdout candidate pool cannot meet the rank count policy")
    positions = {row["id"]: position for position, row in enumerate(queue, 1)}
    test_groups = [dict(base=row["id"], factors=row["factors"],
                        planned_position=positions[row["id"]],
                        controls={part: indexed[key]["id"]
                                  for part, key in child_keys(row).items()})
                   for row in queue if row["cohort"] == "test" and len(row["factors"]) >= 2]
    return dict(schema="hwc_v2_restoration_schedule_v1",
                candidate_ids=[row["id"] for row in queue],
                test_restoration_groups=test_groups,
                minimum_strict=minimum, minimum_strict_triples=minimum_triples,
                closed_test_groups_first_276_before=before,
                closed_test_groups_first_276_after=after,
                closed_test_groups_full_pool=full)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", type=Path)
    mode.add_argument("--check", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-strict", type=int, default=20)
    parser.add_argument("--min-triples", type=int, default=5)
    args = parser.parse_args()
    if args.plan:
        candidates = json.loads(args.plan.read_text(encoding="utf-8-sig"))["candidates"]
        plan = schedule(candidates, args.min_strict, args.min_triples)
        with NamedTemporaryFile(mode="w", dir=args.output.parent, encoding="utf-8",
                                delete=False) as temporary:
            temporary.write(json.dumps(plan, indent=2) + "\n")
        temp_path = Path(temporary.name)
        try:
            temp_path.replace(args.output)
        finally:
            temp_path.unlink(missing_ok=True)
        print(json.dumps({k: v for k, v in plan.items()
                          if k not in {"candidate_ids", "test_restoration_groups"}}))
        return 0
    plan = json.loads(args.check.read_text(encoding="utf-8-sig"))
    excluded_file = args.results / "feature_excluded.json"
    excluded = (json.loads(excluded_file.read_text(encoding="utf-8-sig"))["state_ids"]
                if excluded_file.is_file() else [])
    outcomes = [json.loads(p.read_text(encoding="utf-8-sig"))
                for p in (args.results / "outcomes").glob("*.json")]
    truth = restored_truth([row for row in outcomes if row["status"] == "confirmed"
                            and row["state_id"] not in excluded])
    audit = rank_audit(truth, plan["minimum_strict"], plan["minimum_strict_triples"])
    print(json.dumps(audit))
    return 0 if audit["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
