"""Local supply-margin models and one-parameter Taylor restoration."""
from dataclasses import dataclass
import math


CASE1_PARTS = ("Rs", "Cdc")
CASE2_PARTS = ("Rf1", "Lf1", "Cf1", "Rf2", "Lf2", "Cf2")
LEGACY_BISECTION_WIDTH = (4.0 - 0.05) / (2**20)


@dataclass(frozen=True)
class Limit:
    loading: float
    active: str


@dataclass(frozen=True)
class Sensitivity:
    step: float
    minus: Limit
    plus: Limit
    first_derivative: float
    second_derivative: float
    first_gain: float
    second_gain: float


def perturbation(capacity, state, base, part, reference, fraction):
    """Differentiate with every other estimated parameter held fixed."""
    center = state[part]
    h = fraction * reference
    if not (0 < h < center):
        raise ValueError(f"Nonpositive lower perturbation for {part}: {center} - {h}")
    minus = capacity({**state, part: center - h})
    plus = capacity({**state, part: center + h})
    left = base.loading - minus.loading
    right = plus.loading - base.loading
    slope = (left + right) / (2 * h)
    curvature = (right - left) / h**2
    delta = reference - center
    first = slope * delta
    return Sensitivity(h, minus, plus, slope, curvature, first,
                       first + 0.5 * curvature * delta**2)


def case1_capacity(state, source_voltage, base_power, inductance, floor, cap, equilibrium):
    r, c = state["Rs"], state["Cdc"]
    loading = equilibrium(source_voltage, base_power, r, inductance, c, floor, cap)
    if loading == 0.05:
        return Limit(loading, "search_floor")
    if loading == cap:
        return Limit(loading, "search_ceiling")
    _, active = max((floor, "voltage"), (source_voltage / 2, "equilibrium"),
                    (source_voltage / (1 + r*r*c/inductance), "local_stability"))
    return Limit(loading, active)


def feeder_capacity(r, l, c, bus, power, voltage_floor, current_limit, tau, rp):
    """Continuous boundary of the existing Case 2 high-branch RL-C-CPL model.

    For q = P*lambda/v**2, a=R/L, b=1/L, c0=1/C, d=1/(Rp*C),
    f=1/tau, the characteristic coefficients are
    A1=a+d+f, A2=A2(0)-c0*f*q, A3=A3(0)-a*c0*f*q.
    The high equilibrium branch already enforces A3 > 0. A1*A2-A3
    decreases linearly in q, so the Routh-Hurwitz boundary is explicit.
    """
    values = (r, l, c, bus, power, voltage_floor, current_limit, tau, rp)
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("Nonpositive or nonfinite Case 2 physical model input")
    a, b, c0, d, f = r/l, 1/l, 1/c, 1/(rp*c), 1/tau
    a1 = a + d + f
    q_limit = ((d + f) * (d*f + a*a1) + b*c0*(a + d)) / ((d + f)*c0*f)
    v, active = max((bus / 2, "equilibrium"), (voltage_floor, "voltage"),
                    (bus - r * current_limit, "current"),
                    (bus / (1 + r * q_limit), "local_stability"))
    loading = (bus - v) * v / (r * power)
    if loading <= 0.05:
        return Limit(0.05, f"search_floor/{active}")
    if loading >= 4.0:
        return Limit(4.0, "search_ceiling")
    return Limit(loading, active)


def case2_capacity(state, known, buses, powers):
    results = []
    for i, (bus, power) in enumerate(zip(buses, powers, strict=True), 1):
        r, l, c = (state[f"{name}{i}"] for name in ("Rf", "Lf", "Cf"))
        limit = feeder_capacity(r, l, c, bus, power, 0.8*known["Vnom"],
                                 known[f"Imax{i}"], known[f"Tau{i}"], known["Rp"])
        results.append(Limit(limit.loading, f"feeder{i}/{limit.active}"))
    return min(results, key=lambda limit: limit.loading)
