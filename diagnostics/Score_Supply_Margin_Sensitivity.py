"""Score local first- and second-order supply-margin sensitivity on the frozen paper splits."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import fmean
import sys

import numpy as np
from scipy.stats import rankdata

from supply_margin_cases import case1_samples, case2_samples, require
from supply_margin_models import perturbation


FRACTIONS = (0.01, 0.02, 0.05)
PRIMARY = 0.02
TIE_ATOL = 1e-9
SUBSETS = ("single", "multiple", "combined")


def detail(sample, part, model, fraction, base, restored, gain, stencil=None):
    bounds = sample.measured_gain_bounds.get(part)
    row = dict(state_id=sample.state_id, method=model, step_fraction=fraction,
               test_kind=sample.group, reference_best=sample.winner, component=part,
               estimate=sample.observed[part], reference_parameter=sample.nominal[part],
               lambda_base=base.loading, lambda_base_limit=base.active,
               lambda_restored=base.loading + gain, lambda_direct_restored=restored.loading,
               lambda_direct_limit=restored.active, predicted_delta_lambda=gain,
               measured_gain_lower=bounds[0] if bounds else None,
               measured_gain_upper=bounds[1] if bounds else None,
               measured_gain_midpoint=bounds[2] if bounds else None,
               all_parameters_identified=sample.identified)
    if stencil:
        row.update(h=stencil.step, lambda_minus=stencil.minus.loading, lambda_plus=stencil.plus.loading,
                   minus_limit=stencil.minus.active, plus_limit=stencil.plus.active,
                   first_derivative=stencil.first_derivative, second_derivative=stencil.second_derivative,
                   stencil_limit_switch=len({base.active, stencil.minus.active, stencil.plus.active}) > 1)
    return row


def add_ranks(rows):
    order = sorted(rows, key=lambda row: (-row["predicted_delta_lambda"], row["component"]))
    lead = order[0]["predicted_delta_lambda"]
    tied = lead - order[1]["predicted_delta_lambda"] <= TIE_ATOL
    for rank, row in enumerate(order, 1):
        row.update(rank=rank, top_score_tie=tied, top1_hit=(
            rank == 1 and row["component"] == row["reference_best"] if row["reference_best"] else None))
    return order


def evaluate(samples):
    rows = []
    y_errors = []
    for sample in samples:
        state = sample.observed
        base = sample.capacity(state)
        restored = {part: sample.capacity({**state, part: nominal})
                    for part, nominal in sample.nominal.items()}
        rows.extend(add_ranks([
            detail(sample, part, "LocalExactRestore", None, base, limit, limit.loading - base.loading)
            for part, limit in restored.items()
        ]))
        for fraction in FRACTIONS:
            stencils = {part: perturbation(sample.capacity, state, base, part, nominal, fraction)
                        for part, nominal in sample.nominal.items()}
            for method, attr in (("SensitivityOrder1", "first_gain"), ("SensitivityOrder2", "second_gain")):
                rows.extend(add_ranks([
                    detail(sample, part, method, fraction, base, restored[part], getattr(stencil, attr), stencil)
                    for part, stencil in stencils.items()
                ]))
        lo, hi, midpoint = sample.y
        y = 1/base.loading
        y_errors.append((abs(y - midpoint), max(lo-y, y-hi, 0.0)))
    return rows, {"n": len(samples), "midpoint_mae": fmean(row[0] for row in y_errors),
                  "interval_mae": fmean(row[1] for row in y_errors)}


def accuracy(rows, kind):
    subset = [r for r in rows if r["rank"] == 1 and r["reference_best"]
              and (kind == "combined" or r["test_kind"] == kind)]
    n = len(subset)
    hits = sum(r["top1_hit"] for r in subset)
    return {"n": n, "hits": hits, "top1": hits/n,
            "unique_top1": sum(r["top1_hit"] and not r["top_score_tie"] for r in subset)/n,
            "top_score_ties": sum(r["top_score_tie"] for r in subset)}


def gain_agreement(rows):
    paired = [r for r in rows if r["measured_gain_midpoint"] is not None]
    by_state = {}
    for row in paired:
        by_state.setdefault(row["state_id"], []).append(row)
    correlations = []
    for group in by_state.values():
        pred = rankdata([r["predicted_delta_lambda"] for r in group])
        truth = rankdata([r["measured_gain_midpoint"] for r in group])
        if np.ptp(pred) > 0 and np.ptp(truth) > 0:
            correlations.append(float(np.corrcoef(pred, truth)[0, 1]))
    return {"n_measured_actions": len(paired), "n_measured_states": len(by_state),
            "gain_midpoint_mae": fmean(abs(r["predicted_delta_lambda"] - r["measured_gain_midpoint"])
                                      for r in paired),
            "gain_interval_mae": fmean(max(r["measured_gain_lower"] - r["predicted_delta_lambda"],
                                           r["predicted_delta_lambda"] - r["measured_gain_upper"], 0.0)
                                      for r in paired),
            "spearman_mean": fmean(correlations) if correlations else None,
            "spearman_defined_states": len(correlations)}


def metrics(rows, y):
    by_method = {}
    for row in rows:
        by_method.setdefault((row["method"], row["step_fraction"]), []).append(row)
    return [dict(method=method, step_fraction=fraction,
                 primary=method == "LocalExactRestore" or fraction == PRIMARY,
                 Y=y, top1={kind: accuracy(group, kind) for kind in SUBSETS},
                 gain=gain_agreement(group),
                 stencil_limit_switches=sum(r.get("stencil_limit_switch", False) for r in group),
                 nonpositive_repaired_lambda=sum(r["lambda_restored"] <= 0 for r in group))
            for (method, fraction), group in by_method.items()]


def published_pmgnn(report, case, fresh):
    saved = report["models"]["MGNN"]
    ranking = saved["repair"] if case == "case1" else saved
    result = {k: {"n_per_seed": ranking[k]["n_per_seed"],
                  "mean_top1": ranking[k]["mean_top1"],
                  "hits_by_seed": ranking[k]["hits_by_seed"]} for k in SUBSETS}
    for k in SUBSETS:
        require(result[k]["n_per_seed"] == fresh[k]["n"], f"{case} original PMGNN scoring count changed")
    y = saved["Y_mean"] if case == "case1" else {
        "MAE": saved["midpoint_MAE"]["mean"], "interval_MAE": saved["interval_MAE"]["mean"]}
    return {"seeds": report["seeds"], "top1": result, "Y": y}


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("D:/HWC"))
    parser.add_argument("--case", choices=("case1", "case2", "all"), default="all")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    source = Path(__file__).resolve().parents[1]
    output = (args.output or base / "analysis" /
              ("supply_margin_sensitivity_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).resolve()
    if output.exists():
        raise ValueError(f"Output must be a new directory: {output}")

    cases = ("case1", "case2") if args.case == "all" else (args.case,)
    result = {
        "scope": "Taylor recovery gains in the same estimated local physical models as the paper baseline",
        "capacity_models": {
            "case1": "Single-bus ideal-CPL equilibrium, voltage floor and local stability",
            "case2": "Two isolated measured-bus RL-C-CPL equivalents with voltage, current and local stability limits",
        },
        "prediction_equations": {
            "order1": "D * (theta_ref - theta_hat)",
            "order2": "D * (theta_ref - theta_hat) + 0.5 * H * (theta_ref - theta_hat)^2",
        },
        "information": "degraded observations, reference component values and known design/operating settings",
        "primary_step_fraction_of_nominal": PRIMARY, "other_step_fractions": [f for f in FRACTIONS if f != PRIMARY],
        "tie_rule": "Descending gain, then component name. Near-ties are recorded separately.",
        "tie_atol_lambda": TIE_ATOL,
        "reference": "Frozen held-out single identities and strict independently simulated multi-fault winners",
        "Y": "All three new rows share the same local physical prediction for the degraded state.",
        "gain_interval": "Conservative restored-minus-degraded bracket; midpoint ranking used only for Spearman.",
        "cases": {},
    }
    predictions, table = [], []
    for case in cases:
        print(f"Checking frozen inputs and physical baseline for {case}...", flush=True)
        samples, hashes, archived = case1_samples(base, source) if case == "case1" else case2_samples(base)
        rows, y = evaluate(samples)
        report = metrics(rows, y)
        pmgnn = published_pmgnn(archived, case, report[0]["top1"])
        result["cases"][case] = {"inputs": hashes, "methods": report, "existing_PMGNN": pmgnn}
        predictions.extend({"case": case, **row} for row in rows)
        for row in report:
            top1 = row["top1"]
            table.append(dict(case=case, method=row["method"], step_fraction=row["step_fraction"],
                              primary=row["primary"], y_count=y["n"], y_midpoint_mae=y["midpoint_mae"],
                              y_interval_mae=y["interval_mae"],
                              **{f"{k}_{m}": top1[k][m] for k in SUBSETS
                                 for m in ("n", "hits", "top1", "unique_top1", "top_score_ties")},
                              **row["gain"], stencil_limit_switches=row["stencil_limit_switches"],
                              nonpositive_repaired_lambda=row["nonpositive_repaired_lambda"]))
            if row["primary"]:
                print(f"{case} {row['method']}: " + ", ".join(
                    f"{k} {top1[k]['hits']}/{top1[k]['n']}" for k in SUBSETS))
        print(f"{case} saved PMGNN ({len(pmgnn['seeds'])} seeds): "
              + ", ".join(f"{k} {pmgnn['top1'][k]['mean_top1']:.1%}" for k in SUBSETS))
        table.append(dict(case=case, method="PMGNN_saved", primary=True, seeds=len(pmgnn["seeds"]),
                          y_count=y["n"], y_midpoint_mae=pmgnn["Y"]["MAE"],
                          y_interval_mae=pmgnn["Y"]["interval_MAE"],
                          **{f"{k}_n": pmgnn["top1"][k]["n_per_seed"] for k in SUBSETS},
                          **{f"{k}_top1": pmgnn["top1"][k]["mean_top1"] for k in SUBSETS}))

    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "sensitivity_scores.csv", predictions)
    write_csv(output / "sensitivity_metrics.csv", table)
    (output / "sensitivity_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Report: {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError) as exc:
        sys.exit(f"Supply margin sensitivity: {exc}")
