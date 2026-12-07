"""Single-bus counterpart to the Case2 local virtual repair replay."""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import lsim


def restore_traces(record, job, nominal):
    """Infer R and C from baseline measurements and replay each nominal replacement."""
    missing = (None, None)
    protocol = job["protocol"]
    pulse = protocol["supply_test"]["observation_pulse"]
    raw_t = np.asarray(record["time"], dtype=float).reshape(-1)
    dt = protocol["Ts"]
    t = np.arange(0, protocol["sample_end"] + dt / 2, dt)
    if len(raw_t) < 2 or raw_t[0] > t[0] or raw_t[-1] < t[-1]:
        return missing
    keys = ("Vsrc", "Vbus", "Isrc", "Icpl", "Icap", "Pref")
    signals = {name: np.interp(t, raw_t, np.asarray(record[name]).reshape(-1)) for name in keys}
    vs, v, i, load, cap, p = (signals[name] for name in keys)
    if not np.isfinite([vs, v, i, load, cap, p]).all() or np.min(v) < .2 * nominal["Vsrc"]:
        return missing

    inductance = nominal["Ls"]
    # Windowed integration avoids differentiating measured signals during identification.
    stride = max(1, round(.001 / dt))
    nodes = np.arange(0, len(t), stride)
    integral = lambda x: cumulative_trapezoid(x, t, initial=0)[nodes]
    regressors = (np.diff(integral(i)), np.diff(v[nodes]))
    responses = (np.diff(integral(vs - v)) - inductance * np.diff(i[nodes]),
                 np.diff(integral(cap)))
    if any(np.dot(x, x) < 1e-12 for x in regressors):
        return missing
    resistance, capacitance = [float(np.dot(x, y) / np.dot(x, x))
                               for x, y in zip(regressors, responses)]
    if not (.1 * nominal["Rs"] <= resistance <= 10 * nominal["Rs"]
            and .1 * nominal["Cdc"] <= capacitance <= 10 * nominal["Cdc"]):
        return missing

    pre = (t >= pulse["start"] / 2) & (t < pulse["start"])
    vs0, v0, i0, p0 = (float(x[pre].mean()) for x in (vs, v, i, p))
    forcing = np.column_stack((vs - vs0, p - p0, np.ones(len(t))))

    def replay(r, c):
        a = np.array([[-r / inductance, -1 / inductance],
                      [1 / c, p0 / (c * v0**2)]])
        b = np.array([[1 / inductance, 0, (vs0 - r * i0 - v0) / inductance],
                      [0, -1 / (c * v0), (i0 - p0 / v0) / c]])
        if max(np.linalg.eigvals(a).real) > 50:
            raise ValueError("Local replay outside validity range")
        return lsim((a, b, np.eye(2), np.zeros((2, 3))), forcing, t, interp=False)[1]

    try:
        base = replay(resistance, capacitance)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return missing

    restored = []
    for params in ((nominal["Rs"], capacitance), (resistance, nominal["Cdc"])):
        try:
            di, dv = (replay(*params) - base).T
            voltage = v + dv
            if (not np.isfinite([di, dv]).all() or np.max(np.abs(dv)) > .25 * nominal["Vsrc"]
                    or np.min(voltage) < .2 * nominal["Vsrc"]):
                raise ValueError("Virtual observation outside voltage guard")
            di_load = p / voltage - p / v
            limit = np.interp(t, raw_t, np.asarray(record["limit"]).reshape(-1))
            restored.append(dict(signals, time=t, Vbus=voltage, Isrc=i + di,
                                 Icpl=load + di_load, Icap=cap + di - di_load, limit=limit))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            restored.append(None)
    return tuple(restored)
