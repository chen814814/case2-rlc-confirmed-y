"""Read-only audit of the currently completed V2 Y samples.

Runs independently of the >=300 target. Never writes to the live campaign.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np


def main(base: Path) -> dict:
    root = base / "v2"
    code = root / "code"
    sys.path.insert(0, str(code / "assemble_v2"))
    from assemble import FEATURE_OPTIONS, PER_SAMPLE, new_sample, sha
    from rlc_features import COMPONENTS, QUANTITIES, graph_schema

    for path in (root / "results" / "identity.json",
                 root / "results" / "pilot_verified.json",
                 root / "results" / "pilot_graph_verified.json"):
        if not path.is_file():
            raise ValueError(f"Missing frozen identity or pilot evidence: {path}")

    protocol = json.loads((code / "data" / "protocol.json").read_text(encoding="utf-8-sig"))
    originals = json.loads((code / "data" / "old_confirmed_24.json").read_text(encoding="utf-8-sig"))
    old_path = code / "data" / "old_confirmed_24_graphs.npz"
    with np.load(old_path, allow_pickle=False) as f:
        old = {name: f[name] for name in f.files}
    issues = []
    if (len(originals) != 24 or len(old["sample_id"]) != 24 or
            not np.all(old["label_tier"] == "confirmed") or
            set(map(str, old["physical_hash"])) !=
            {str(item["physical_hash"]) for item in originals}):
        issues.append({"state": "original_24", "reason": "Original graph/label identity mismatch"})

    meta = graph_schema()
    edge = meta["edge_index"]
    edge = edge[:, np.all(edge < len(QUANTITIES) + len(COMPONENTS), axis=0)]
    for name, expected in (("quantity_names", meta["quantity_names"]),
                           ("mechanism_names", COMPONENTS),
                           ("quantity_feature_names", meta["quantity_feature_names"]),
                           ("mechanism_feature_names", meta["mechanism_feature_names"]),
                           ("edge_index", edge),
                           ("quantity_edge_index", meta["quantity_edge_index"])):
        if name not in old or not np.array_equal(old[name], np.asarray(expected)):
            issues.append({"state": "original_24", "reason": f"Graph schema mismatch: {name}"})
    for name in PER_SAMPLE:
        if name not in old or old[name].shape[0] != 24:
            issues.append({"state": "original_24", "reason": f"Missing/invalid array: {name}"})
    for name in ("Xq", "Xm", "C", "Xq_virtual", "Xm_virtual", "C_virtual",
                 "Y_lower", "Y_upper", "Y_midpoint"):
        if name in old and not np.isfinite(old[name]).all():
            issues.append({"state": "original_24", "reason": f"Nonfinite values: {name}"})

    files = sorted((root / "results" / "outcomes").glob("*.json"))
    outcomes = [json.loads(f.read_text(encoding="utf-8-sig")) for f in files]
    confirmed = [o for o in outcomes if o.get("status") == "confirmed"]
    if not any(o.get("state_id") == "N0001" for o in confirmed):
        issues.append({"state": "N0001", "reason": "Pilot terminal outcome missing"})
    good = []
    provenance = []
    old_hashes = set(map(str, old.get("physical_hash", [])))
    seen_hashes = set()
    for outcome in confirmed:
        state = str(outcome.get("state_id", "unknown"))
        try:
            row, sources = new_sample(outcome, root, protocol["nominal"],
                                      protocol["observation"], FEATURE_OPTIONS)
            if row["physical_hash"] in old_hashes or row["physical_hash"] in seen_hashes:
                raise ValueError("Duplicate physical state against original or new confirmed Y")
            for name in PER_SAMPLE:
                if np.asarray(row[name]).shape != old[name].shape[1:]:
                    raise ValueError(f"Graph array shape mismatch: {name}")
            seen_hashes.add(row["physical_hash"])
            good.append(row)
            provenance.append(sources)
        except Exception as exc:
            issues.append({"state": state, "reason": str(exc)})

    partition = Counter(map(str, old.get("partition", [])))
    partition.update(str(x["partition"]) for x in good)
    result = {
        "schema": "hwc_v2_current_confirmed_audit_v1",
        "status": "PASS_ALL_CURRENT_SAMPLES" if not issues else "BLOCKED_SAMPLE_ISSUES",
        "formal_target_status": "PENDING" if len(good) + 24 < 300 else "REQUIRES_FULL_ASSEMBLY",
        "original_confirmed": 24,
        "new_confirmed_outcomes": len(confirmed),
        "new_verified_graphs": len(good),
        "current_verified_total": 24 + len(good) if not issues else None,
        "terminal_outcomes": len(outcomes),
        "partitions": dict(partition),
        "verified_state_ids": [p["state"] for p in provenance],
        "issues": issues,
        "old_graph_sha256": sha(old_path),
        "feature_extractor_sha256": sha(code / "assemble_v2" / "rlc_features.py"),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("D:/HWC"))
    args = parser.parse_args()
    try:
        report = main(args.base)
    except Exception as exc:
        report = {"schema": "hwc_v2_current_confirmed_audit_v1",
                  "status": "BLOCKED_AUDIT_ERROR", "issues": [str(exc)]}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(0 if report["status"] == "PASS_ALL_CURRENT_SAMPLES" else 1)
