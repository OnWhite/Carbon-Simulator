"""Statistics over training seeds.

Episodes of one trained policy are not independent evidence about a method:
they share that policy. So episodes are averaged first, and the uncertainty is
computed across independently trained policies.
"""
import numpy as np
from scipy import stats


def interval(per_seed, confidence=0.95):
    """Mean and t-interval over one value per training seed."""
    x = np.asarray(per_seed, dtype=float)
    mean = float(x.mean())
    if len(x) < 2:
        return mean, float("nan"), float("nan")
    half = stats.t.ppf(0.5 + confidence / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return mean, float(mean - half), float(mean + half)


def difference(a, b, confidence=0.95):
    """Welch interval for mean(b) - mean(a); variances may differ."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = float(b.mean() - a.mean())
    if min(len(a), len(b)) < 2:
        return diff, float("nan"), float("nan")
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    if va + vb == 0:
        return diff, diff, diff
    dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = stats.t.ppf(0.5 + confidence / 2, dof) * np.sqrt(va + vb)
    return diff, float(diff - half), float(diff + half)
