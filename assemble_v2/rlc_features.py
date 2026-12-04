"""RLC observations -> fixed graph inputs, using only nominal design constants."""
from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import lsim

COMPONENTS = ('Rf1', 'Lf1', 'Cf1', 'Rf2', 'Lf2', 'Cf2')
QUANTITIES = ('Vbus1', 'Vbus2', 'V1', 'V2', 'Ifeed1', 'Ifeed2',
              'I1', 'I2', 'Icap1', 'Icap2', 'Itru', 'Pref1', 'Pref2')
MECHANISMS = COMPONENTS + ('cpl1_response', 'cpl2_response', 'common_supply')
Q_WIDTH = 10
M_WIDTH = 6


def graph_schema():
    # All indices refer to measured quantity nodes; no actual degraded parameter is a node input.
    links = [[0, 2, 4], [0, 2, 4], [2, 4, 6, 8],
             [1, 3, 5], [1, 3, 5], [3, 5, 7, 9],
             [2, 6, 11], [3, 7, 12], [0, 1, 4, 5, 10]]
    physical = [(0, 2), (0, 4), (2, 4), (2, 6), (2, 8), (6, 11),
                (1, 3), (1, 5), (3, 5), (3, 7), (3, 9), (7, 12),
                (0, 10), (1, 10)]
    edges = list(physical)
    for i, neighbours in enumerate(links):
        edges.extend((q, len(QUANTITIES) + i) for q in neighbours)
    both = sorted(set(edges + [(b, a) for a, b in edges]))
    q_edges = sorted(set(physical + [(b, a) for a, b in physical]))
    return dict(quantity_names=list(QUANTITIES), mechanism_names=list(MECHANISMS),
                quantity_feature_names=['base_mean', 'base_std', 'pulse1_mean', 'pulse1_std',
                                        'pulse1_min', 'pulse1_max', 'pulse2_mean', 'pulse2_std',
                                        'pulse2_min', 'pulse2_max'],
                mechanism_feature_names=['inferred_relative_shift', 'fit_available',
                                         'nominal_balance_RMS', 'nominal_balance_mean',
                                         'response_amplitude', 'identification_rcond'],
                edge_index=np.asarray(both, dtype=np.int64).T,
                quantity_edge_index=np.asarray(q_edges, dtype=np.int64).T)


def _trace(record):
    t = np.asarray(record['time'], dtype=float).reshape(-1)
    if len(t) < 40 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('Invalid observation time axis')
    signals = {}
    for name in QUANTITIES:
        x = np.asarray(record[name], dtype=float).reshape(-1)
        if x.shape != t.shape or not np.isfinite(x).all():
            raise ValueError(f'Invalid measured signal: {name}')
        signals[name] = x
    return t, signals


def _window(t, lo, hi):
    if t[0] > lo + 1e-10 or t[-1] < hi - 1e-10:
        raise ValueError('Observation does not cover the fixed feature window')
    use = (t >= lo) & (t <= hi)
    if np.count_nonzero(use) < 10:
        raise ValueError('Too few observation samples')
    return use


def extract_features(record, nominal, observation, options):
    """Never read record.parameters: those belong to simulation/QC, not X."""
    t, s = _trace(record)
    scales = [nominal['Vnom']] * 4 + [nominal['Imax1'], nominal['Imax2']] * 3 + [150., 1400., 1400.]
    base = _window(t, *observation['baseline_window'])
    windows = [_window(t, *w) for w in observation['response_windows']]
    q = []
    for name, scale in zip(QUANTITIES, scales):
        x = s[name] / scale
        row = [np.mean(x[base]), np.std(x[base])]
        for w in windows:
            row.extend([np.mean(x[w]), np.std(x[w]), np.min(x[w]), np.max(x[w])])
        q.append(row)
    q = np.asarray(q)
    dt = float(np.median(np.diff(t)))
    if np.max(np.abs(np.diff(t) - dt)) > max(1e-10, dt * 1e-5):
        raise ValueError('Integral identification requires uniform samples')
    lag = max(2, round(options['integral_window_s'] / dt))
    j = np.arange(lag, len(t), max(1, lag // 2))
    i = j - lag
    select = (t[i] >= observation['baseline_window'][0]) & (t[j] <= max(w[1] for w in observation['response_windows']))
    i, j = i[select], j[select]
    if len(i) < 20:
        raise ValueError('Too few integral identification windows')
    h = t[j] - t[i]

    def integral(x):
        z = cumulative_trapezoid(x, t, initial=0.)
        return z[j] - z[i]

    mechanisms = np.zeros((len(MECHANISMS), M_WIDTH))
    estimates, details = {}, {}
    for k in (1, 2):
        n = str(k)
        v, vb, current, load = (s[x + n] for x in ('V', 'Vbus', 'Ifeed', 'I'))
        pref = s['Pref' + n]
        ir = integral(current)
        di = current[j] - current[i]
        drop = integral(vb - v)
        design = np.column_stack((ir, di))
        norm = np.linalg.norm(design, axis=0)
        scaled = design / np.maximum(norm, 1e-20)
        singular = np.linalg.svd(scaled, compute_uv=False)
        rcond = float(singular[-1] / max(singular[0], 1e-20))
        fit = np.linalg.lstsq(scaled, drop, rcond=None)[0] / np.maximum(norm, 1e-20)
        available = (rcond >= options['minimum_identification_rcond'] and np.all(norm > 1e-12)
                     and np.isfinite(fit).all() and np.all(fit > 0))
        rn, ln, cn = ('Rf' + n, 'Lf' + n, 'Cf' + n)
        estimates[rn], estimates[ln] = fit if available else (nominal[rn], nominal[ln])
        residual = (drop - nominal[rn] * ir - nominal[ln] * di) / (h * nominal['Vnom'])
        dv = v[j] - v[i]
        charge = integral(current - load - v / nominal['Rp'])
        cfit = float(dv @ charge / max(dv @ dv, 1e-30))
        cavail = (np.max(np.abs(dv)) >= options['minimum_capacitor_excitation_V']
                  and np.isfinite(cfit) and cfit > 0)
        estimates[cn] = cfit if cavail else nominal[cn]
        cresidual = (charge - nominal[cn] * dv) / (h * nominal['Imax' + n])
        response = np.concatenate([np.flatnonzero(w) for w in windows])
        dynamic = float(np.std(current[response]) / nominal['Imax' + n])
        for offset, name in enumerate((rn, ln, cn)):
            valid = cavail if offset == 2 else available
            resid = cresidual if offset == 2 else residual
            mechanisms[3 * (k - 1) + offset] = [
                estimates[name] / nominal[name] - 1 if valid else 0., float(valid),
                np.sqrt(np.mean(resid ** 2)), np.mean(resid), dynamic,
                1. if offset == 2 and valid else rcond if valid else 0.]
        cpl_residual = (nominal['Tau' + n] * (load[j] - load[i])
                        + integral(load - pref / np.maximum(v, 1.))) / (h * nominal['Imax' + n])
        mechanisms[5 + k] = [0., 1., np.sqrt(np.mean(cpl_residual ** 2)),
                             np.mean(cpl_residual), np.std(load[response]) / nominal['Imax' + n], 0.]
        details[n] = dict(RL_available=bool(available), C_available=bool(cavail),
                          rcond=rcond, fit_residual_V=float(np.sqrt(np.mean((drop - design @ fit) ** 2 / h ** 2))),
                          mean_bus_voltage=float(np.mean(vb[base])),
                          mean_power_command=float(np.mean(pref[base])))
    # Other APN loads/storage exist. No fabricated Itru=Ifeed1+Ifeed2 residual.
    mechanisms[8] = [0., 0., 0., np.mean(s['Itru'][base]) / 150.,
                     np.std(s['Itru'][np.logical_or.reduce(windows)]) / 150., 0.]
    if not np.isfinite(q).all() or not np.isfinite(mechanisms).all():
        raise ValueError('Nonfinite graph inputs')
    drop = [float(np.mean((s['Vbus' + str(k)] - s['V' + str(k)])[base])) for k in (1, 2)]
    return q, mechanisms, dict(estimates=estimates, branches=details,
                              voltage_drop_scores=np.repeat(drop, 3).tolist(),
                              joint_residual_scores=mechanisms[:6, 2].tolist())


def physical_baseline(diagnostics, nominal):
    """Identified, isolated RL-C-CPL capacity reference, including CPL lag.

    This approximation omits shared-APN source dynamics. It uses measured bus
    voltage and inferred RLC, never the injected ground-truth component values.
    """
    estimates = diagnostics['estimates']

    def capacity(params):
        caps = []
        for k in (1, 2):
            n = str(k)
            r, l, c = [params[x + n] for x in ('Rf', 'Lf', 'Cf')]
            e = diagnostics['branches'][n]['mean_bus_voltage']
            power = diagnostics['branches'][n]['mean_power_command']

            def passes(lam):
                disc = e * e - 4 * r * power * lam
                if disc <= 0:
                    return False
                v = (e + np.sqrt(disc)) / 2
                if v < .8 * nominal['Vnom'] or power * lam / v > nominal['Imax' + n]:
                    return False
                tau = nominal['Tau' + n]
                jac = [[-r / l, -1 / l, 0], [1 / c, -1 / (nominal['Rp'] * c), -1 / c],
                       [0, -power * lam / (tau * v * v), -1 / tau]]
                return np.max(np.linalg.eigvals(jac).real) <= 0

            lo, hi = .05, 4.
            if not passes(lo):
                caps.append(lo)
                continue
            if passes(hi):
                caps.append(hi)
                continue
            for _ in range(20):
                mid = (lo + hi) / 2
                if passes(mid):
                    lo = mid
                else:
                    hi = mid
            caps.append((lo + hi) / 2)
        return min(caps)

    # Fixed, broad identification guard independent of labels or method performance.
    guarded = {k: float(np.clip(estimates[k], .1 * nominal[k], 10 * nominal[k])) for k in COMPONENTS}
    base = capacity(guarded)
    scores = []
    for name in COMPONENTS:
        scores.append(capacity({**guarded, name: nominal[name]}) - base)
    return dict(Y=1 / base, scores=scores,
                identification_available=all(x['RL_available'] and x['C_available']
                                             for x in diagnostics['branches'].values()))


def virtual_features(record, nominal, observation, options, diagnostics):
    """Common pre-intervention inputs for EVERY learned method.

    Infer RLC from the base observation, replace one inferred component with
    nominal, propagate a local linear RL-C-CPL model under the measured bus
    forcing, and add its predicted difference to the observed trace. This is
    an approximate virtual intervention; actual repairs remain independent
    Simulink label jobs. The shared upstream bus and other APN loads are held
    at their observed values. No true changed parameter or repair trace is read.
    """
    t, s = _trace(record)
    base = _window(t, *observation['baseline_window'])
    selected = np.flatnonzero((t >= observation['baseline_window'][0]) &
                              (t <= max(w[1] for w in observation['response_windows'])))
    times = t[selected] - t[selected[0]]
    outputs, valid = [], []
    for candidate in COMPONENTS:
        k = candidate[-1]
        detail = diagnostics['branches'][k]
        names = ['Rf' + k, 'Lf' + k, 'Cf' + k]
        estimates = {n: diagnostics['estimates'][n] for n in names}
        available = detail['RL_available'] and detail['C_available'] and all(
            .1 * nominal[n] <= estimates[n] <= 10 * nominal[n] for n in names)
        virtual = {'time': t.copy(), **{n: v.copy() for n, v in s.items()}}
        if available:
            i0, v0, j0, vb0, power = [float(np.mean(s[n][base])) for n in
                                      ('Ifeed' + k, 'V' + k, 'I' + k, 'Vbus' + k, 'Pref' + k)]
            u = np.column_stack((s['Vbus' + k][selected] - vb0,
                                 s['Pref' + k][selected] - power, np.ones(len(times))))

            def propagate(params):
                r, l, c = [params[n] for n in names]
                tau, rp = nominal['Tau' + k], nominal['Rp']
                a = np.array([[-r / l, -1 / l, 0], [1 / c, -1 / (rp * c), -1 / c],
                              [0, -power / (tau * v0 ** 2), -1 / tau]])
                b = np.array([[1 / l, 0, (vb0 - r * i0 - v0) / l],
                              [0, 0, (i0 - j0 - v0 / rp) / c],
                              [0, 1 / (tau * v0), (power / v0 - j0) / tau]])
                if np.max(np.linalg.eigvals(a).real) > 50:
                    raise ValueError('Virtual model outside bounded local response range')
                return lsim((a, b, np.eye(3), np.zeros((3, 3))), u, times, interp=False)[1]

            try:
                corrected = propagate({**estimates, candidate: nominal[candidate]}) - propagate(estimates)
                if not np.isfinite(corrected).all() or np.max(np.abs(corrected[:, 1])) > .25 * nominal['Vnom']:
                    raise ValueError('Virtual voltage correction exceeds fixed local validity guard')
                for index, name in enumerate(('Ifeed' + k, 'V' + k, 'I' + k)):
                    virtual[name][selected] += corrected[:, index]
                # Capacitor-branch KCL under the local model; upstream APN signals remain observed.
                virtual['Icap' + k][selected] += (corrected[:, 0] - corrected[:, 2]
                                                 - corrected[:, 1] / nominal['Rp'])
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                available = False
        q, m, _ = extract_features(virtual if available else record, nominal, observation, options)
        outputs.append((q, m))
        valid.append(bool(available))
    return np.asarray([o[0] for o in outputs]), np.asarray([o[1] for o in outputs]), np.asarray(valid)
