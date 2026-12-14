"""Read the two frozen manuscript cohorts and their separate scoring references."""
from collections import Counter
import csv
from dataclasses import dataclass
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Callable

import numpy as np

from supply_margin_models import (CASE1_PARTS, CASE2_PARTS, LEGACY_BISECTION_WIDTH, Limit,
                                  case1_capacity, case2_capacity)


CASE2_SHA = "884c55f0152857b0fcf0147f5b89787854afb9ab3b3255603b05e99c4a1ed4c8"


@dataclass(frozen=True)
class Sample:
    state_id: str
    observed: dict
    nominal: dict
    capacity: Callable[[dict], Limit]
    y: tuple
    group: str
    winner: str
    measured_gain_bounds: dict
    identified: bool


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index_csv(path, key):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {r[key]: r for r in rows}
    require(len(result) == len(rows), f"Duplicate {key} in {path}")
    return result


def stable_bracket(values):
    lo, hi = map(float, values)
    require(0 < lo < hi < math.inf, f"Invalid loading bracket: {values}")
    return lo, hi


def measured_gains(base, restored, winner):
    lo, hi = stable_bracket(base)
    children = {part: stable_bracket(value) for part, value in restored.items()}
    require(len(children) > 1 and winner in children and children[winner][0] > hi
            and all(part == winner or children[winner][0] > bound[1]
                    for part, bound in children.items()),
            "Independent recovery brackets disagree with the frozen strict winner")
    return {part: (child_lo - hi, child_hi - lo,
                   (child_lo + child_hi - lo - hi) / 2)
            for part, (child_lo, child_hi) in children.items()}


def validated_sample(sample, previous_base, previous_gains, atol):
    observed, nominal = sample.observed, sample.nominal
    lower, upper, midpoint = sample.y
    require(math.isfinite(midpoint) and 0 < lower <= midpoint <= upper < math.inf,
            f"Invalid measured Y for {sample.state_id}")
    capacity = sample.capacity
    base = capacity(observed).loading
    require(math.isclose(base, previous_base, rel_tol=0, abs_tol=atol),
            f"Observed-state physical boundary changed for {sample.state_id}: {base} vs {previous_base}")
    for part, reference in nominal.items():
        recovered = capacity({**observed, part: reference}).loading
        require(math.isclose(recovered - base, previous_gains[part], rel_tol=0, abs_tol=atol),
                f"Physical recovery gain changed for {sample.state_id}/{part}")
    return sample


def sample_counts(samples, n_y, n_single, n_multiple):
    counts = Counter(s.group for s in samples if s.winner)
    require(len(samples) == n_y and len({s.state_id for s in samples}) == n_y
            and counts == {"single": n_single, "multiple": n_multiple},
            f"Frozen cohort differs: {len(samples)} Y samples, {dict(counts)} rank cases")


def case1_samples(base, source):
    sys.path.insert(0, str(source / "case1_200"))
    sys.path.insert(0, str(source / "case1_followup"))
    from Score_Case1_Holdout import equilibrium_capacity
    from dataset_tools.pipeline import NOMINAL

    holdout = base / "case1/boundary_followup_v1/holdout7"
    final = holdout / "evaluation/measured_start_physics"
    report = read(final / "holdout_comparison.json")
    training = base / "case1/bulk200_v1/comparison/training_config.json"
    plan = read(holdout / "plan.json")
    boundaries = read(holdout / "boundaries.json")
    observations = index_csv(final / "holdout_measured_start_inputs.csv", "configuration")
    labels = index_csv(holdout / "sample_audit.csv", "configuration_id")
    order_path = final / "holdout_repair_orders.csv"
    require(report["status"] == "COMPLETE" and report["cohort"] == plan["cohort"] == "holdout7"
            and (report["train_states"], report["val_states"]) == (160, 20)
            and report["replay"] == "measured_degraded_initial_state"
            and report["training_snapshot_sha256"] == read(training)["data_sha256"]
            and len(labels) == 70 and set(labels) == set(plan["primary"])
            and set(observations) == {key for key, row in labels.items() if row["accepted_y"] == "True"},
            "Expected the frozen Case 1 measured-start result and 70 planned holdout configurations")
    reference = {}
    with order_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] == "PhysicalEquilibrium" and row["replay"] == "measured_start":
                key, winner = row["configuration"], row["true_best"]
                require(reference.setdefault(key, winner) == winner, f"Inconsistent Case 1 rank truth: {key}")
    require(set(reference) <= set(observations)
            and {key for key, winner in reference.items() if winner}
            == {key for key, row in labels.items() if row["scorable"] == "True"},
            "Measured-start and audited Case 1 rank cohorts disagree")
    design = NOMINAL["case1"]
    nominal = {k: design[k] for k in CASE1_PARTS}
    roles = dict(zip(CASE1_PARTS, ("restore_line_damping", "restore_bus_capacitance"), strict=True))
    aliases = {**{k: k for k in nominal}, **{role: part for part, role in roles.items()}}
    samples = []
    for key, row in observations.items():
        label = labels[key]
        group = "multiple" if label["fault"] == "dual" else "single"
        winner = reference.get(key, "")
        bracket = stable_bracket((label["lambda_lower"], label["lambda_upper"]))
        observed = {part: float(np.clip(float(row[f"estimated_{part}"]), .1*value, 10*value))
                    for part, value in nominal.items()}
        capacity = partial(case1_capacity, source_voltage=float(row["measured_Vsrc"]),
                           base_power=float(row["measured_Pref"]), inductance=design["Ls"],
                           floor=design["Vsrc"]*plan["protocol"]["supply_test"]["min_voltage_fraction"],
                           cap=max(plan["coarse_grid"]), equilibrium=equilibrium_capacity)
        if winner:
            target = label["strict_preferred_repair"] if group == "multiple" else label["injected_component"]
            require(aliases.get(target) == winner, f"Inconsistent Case 1 reference winner for {key}")
        gains = {}
        if winner and group == "multiple":
            controls = plan["primary"][key]["repairs"]
            restored = {}
            for part, role in roles.items():
                child = boundaries[controls[role]]
                require(child["status"] == "confirmed", f"Unverified Case 1 recovery: {key}/{part}")
                restored[part] = child["lambda_bracket"]
            gains = measured_gains(bracket, restored, winner)
        previous = float(row["physics_base_lambda"])
        prior_gains = {part: float(row[f"physics_{part}_lambda"]) - previous for part in nominal}
        y = (1/bracket[1], 1/bracket[0], float(label["y"]))
        require(math.isclose(y[2], 2/sum(bracket), abs_tol=1e-12), f"Invalid Case 1 Y for {key}")
        sample = Sample(key, observed, nominal, capacity, y, group if winner else "", winner, gains, True)
        samples.append(validated_sample(sample, previous, prior_gains, atol=1e-9))
    sample_counts(samples, 64, 24, 31)
    return samples, {"training_snapshot_sha256": report["training_snapshot_sha256"],
                     "holdout_features_sha256": digest(holdout / "confirmed_features.npz"),
                     "ranking_report_sha256": digest(order_path),
                     "inputs_sha256": digest(final / "holdout_measured_start_inputs.csv")}, report


def measured_case2(test_ids, by_id, repair, split, outcomes):
    """Resolve measured restoration truth entirely in the frozen test cohort."""
    strict = {state: row["best"] for state, row in repair.items() if row["kind"] == "multiple"}
    archived = {entry["base"]: entry for entry in split.get("strict_test_truth", [])}
    observed = {}
    if not strict.keys() <= archived.keys():
        by_factors = {}
        for state in sorted(test_ids):
            path = outcomes / f"{state}.json"
            if not path.is_file():
                continue
            row = read(path)
            require(row["status"] == "confirmed" and row["state_id"] == state,
                    f"Unexpected Case 2 outcome: {path}")
            key = tuple(sorted(row["factors"].items()))
            require(key not in by_factors, f"Ambiguous Case 2 restoration factors: {state}")
            observed[state], by_factors[key] = row, row

    def check(record):
        state = record["state_id"]
        require(state in test_ids, f"Case 2 restoration is outside the test cohort: {state}")
        limits = stable_bracket((record["lambda_low"], record["lambda_high"]))
        require(np.allclose(limits, by_id[state], atol=1e-8, rtol=1e-6),
                f"Case 2 recovery interval differs from frozen Y: {state}")
        return limits

    result = {}
    for state, winner in strict.items():
        if state in archived:
            record = archived[state]
            require(record["best"] == winner, f"Archived Case 2 winner changed: {state}")
            children = record["children"]
        else:
            factors = observed[state]["factors"]
            children = {part: by_factors[tuple(sorted((k, v) for k, v in factors.items() if k != part))]
                        for part in factors}
            check(observed[state])
        require(set(children) <= set(CASE2_PARTS), f"Unknown Case 2 recovery candidates: {state}")
        result[state] = measured_gains(by_id[state], {part: check(row) for part, row in children.items()}, winner)
    return result


def case2_samples(base):
    snap = base / "analysis/full400_20261206_203614"
    comparison = base / "trial_original_models_400_20261206_213353"
    physical = base / "analysis/physical_baseline_400_20261207_164627_309444"
    audit, split, report, baseline = (read(p) for p in (
        snap / "audit.json", comparison / "split_audit.json",
        comparison / "summary.json", physical / "physical_summary.json"))
    archive = snap / "snapshot.npz"
    require(all(d["snapshot_sha256"] == CASE2_SHA for d in (audit, split, report, baseline))
            and digest(archive) == CASE2_SHA and audit["status"] == "PASS_ALL_CURRENT_SAMPLES",
            "Expected the audited Case 2 400-configuration snapshot")
    code = base / "v2/code"
    protocol = code / "data/protocol.json"
    feature_code = code / "assemble_v2/rlc_features.py"
    require(digest(protocol) == baseline["protocol_sha256"]
            and digest(feature_code) == audit["feature_extractor_sha256"] == baseline["feature_extractor_sha256"],
            "Case 2 protocol or frozen feature extraction source changed")
    design = read(protocol)["nominal"]
    labels = {row["state_id"]: row for row in split["repair_cases"]}
    states = [f"OLD_{i}" for i in range(audit["original_confirmed"])]
    states.extend(row["state"] for row in audit["observation_and_endpoint_provenance"])
    assignments = split["assignments"]
    test = {state for state, part in assignments.items() if part == "test"}
    prior = index_csv(physical / "physical_predictions.csv", "state_id")
    require(len(states) == len(set(states)) == 400 and set(states) == set(assignments)
            and Counter(assignments.values()) == {"train": 315, "val": 40, "test": 45}
            and set(prior) == test and labels.keys() <= test and len(labels) == len(split["repair_cases"])
            and Counter(r["kind"] for r in labels.values()) == {"single": 7, "multiple": 15}
            and all(r["best"] in CASE2_PARTS for r in labels.values()),
            "The Case 2 paper split, baseline and reference cases disagree")
    data_keys = ("Xq", "Xm", "C", "Y_lower", "Y_upper", "Y_midpoint",
                 "physical_hash", "quantity_names", "quantity_feature_names",
                 "mechanism_names", "mechanism_feature_names")
    with np.load(archive, allow_pickle=False) as saved:
        data = {key: saved[key] for key in data_keys}
    require(len(set(map(str, data["physical_hash"]))) == 400, "Duplicate Case 2 physical configurations")
    q_names = list(map(str, data["quantity_names"]))
    m_names = list(map(str, data["mechanism_names"]))
    q_mean = list(map(str, data["quantity_feature_names"])).index("base_mean")
    m_features = list(map(str, data["mechanism_feature_names"]))
    m_shift, m_valid = (m_features.index(k) for k in ("inferred_relative_shift", "fit_available"))
    m_indices = [m_names.index(k) for k in CASE2_PARTS]
    y_by_id = {state: tuple(float(data[key][i]) for key in ("Y_lower", "Y_upper", "Y_midpoint"))
               for i, state in enumerate(states) if state in test}
    by_id = {state: (1/hi, 1/lo) for state, (lo, hi, _) in y_by_id.items()}
    truth = measured_case2(test, by_id, labels, split, base / "v2/results/outcomes")
    nominal = {part: float(design[part]) for part in CASE2_PARTS}
    samples = []
    for i, state in enumerate(states):
        if state not in test:
            continue
        q, m, condition = data["Xq"][i], data["Xm"][i], data["C"][i]
        valid = m[m_indices, m_valid] > 0.5
        fits = m[m_indices, m_shift]
        observed = {part: float(np.clip(nominal[part] * (1 + float(shift) if ok else 1),
                                        .1*nominal[part], 10*nominal[part]))
                    for part, shift, ok in zip(CASE2_PARTS, fits, valid, strict=True)}
        known = {**design, "Imax1": 50.0*float(condition[2]), "Imax2": 50.0*float(condition[3])}
        buses = tuple(float(q[q_names.index(f"Vbus{k}"), q_mean])*design["Vnom"] for k in (1, 2))
        powers = tuple(float(q[q_names.index(f"Pref{k}"), q_mean])*1400.0 for k in (1, 2))
        capacity = partial(case2_capacity, known=known, buses=buses, powers=powers)
        label, old = labels.get(state, {}), prior[state]
        require(old["physical_hash"] == str(data["physical_hash"][i])
                and old["reference_best"] == label.get("best", "")
                and old["test_kind"] == label.get("kind", "") and np.allclose(
                    [float(old[k]) for k in ("Y_lower", "Y_upper", "Y_midpoint")], y_by_id[state]),
                f"Saved Case 2 baseline does not match {state}")
        prior_gains = {part: float(old[f"delta_lambda_{part}"]) for part in nominal}
        sample = Sample(state, observed, nominal, capacity, y_by_id[state], label.get("kind", ""),
                        label.get("best", ""), truth.get(state, {}), bool(valid.all()))
        samples.append(validated_sample(sample, float(old["predicted_lambda"]), prior_gains,
                                        atol=LEGACY_BISECTION_WIDTH + 1e-9))
    sample_counts(samples, 45, 7, 15)
    return samples, {"snapshot_sha256": CASE2_SHA, "split_sha256": digest(comparison / "split_audit.json"),
                     "physical_predictions_sha256": digest(physical / "physical_predictions.csv"),
                     "protocol_sha256": digest(protocol)}, report
