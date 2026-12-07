"""Case 1 confirmed supply-margin bounds."""
import numpy as np


def loading_boundary(lambdas, states):
    """First resolved transition on a sampled load ray, with honest bounds."""
    out = dict(valid=False, lambda_crit=None, inverse_lambda=None,
               lambda_bracket=None, inverse_bracket=None, reason='unresolved')
    lam = np.asarray(lambdas, dtype=float)
    if (len(lam) != len(states) or len(lam) < 2 or not np.isfinite(lam).all()
            or np.any(lam <= 0) or np.any(np.diff(lam) <= 0)):
        out['reason'] = 'invalid_load_grid'
        return out
    stable = [i for i, s in enumerate(states) if s == 'stable']
    unstable = [i for i, s in enumerate(states) if s == 'unstable']
    if not unstable:
        out['reason'] = 'right_censored' if len(stable) == len(lam) else 'unknown_points'
        return out
    first = unstable[0]
    if any(i > first for i in stable):
        out['reason'] = 'nonmonotone_stability'
        return out
    if first == 0:
        out['reason'] = 'left_censored'
        return out
    if any(s != 'stable' for s in states[:first]):
        out['reason'] = 'unknown_before_first_transition'
        return out
    lo, hi = float(lam[first-1]), float(lam[first])
    out.update(valid=True, lambda_crit=(lo+hi)/2, inverse_lambda=2/(lo+hi),
               lambda_bracket=[lo, hi], inverse_bracket=[1/hi, 1/lo], reason='bracketed_grid_estimate')
    return out
