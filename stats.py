"""Paired statistics over flies, used for every comparison in the project."""
import numpy as np
from scipy.stats import wilcoxon

SESOI_R = 0.02     # smallest effect of interest for hidden-region r
SESOI_R2 = 0.01    # and for one-step R^2


def hodges_lehmann(d):
    d = np.asarray(d, float)
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2))


def paired(a, b, n_boot=10_000, seed=0):
    """a - b over flies: Wilcoxon p, Hodges-Lehmann estimate, 95% bootstrap interval, median."""
    d = np.asarray(a) - np.asarray(b)
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue)
    rng = np.random.default_rng(seed)
    boots = [hodges_lehmann(d[rng.integers(0, len(d), len(d))]) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {'p': p, 'hl': hodges_lehmann(d), 'ci': [float(lo), float(hi)], 'median': float(np.median(d))}


def supported(s, sesoi=SESOI_R):
    """The decision rule: p < 0.05, median >= the smallest effect of interest, interval above 0."""
    return s['p'] < 0.05 and s['median'] >= sesoi and s['ci'][0] > 0


def significant(s):
    return s['p'] < 0.05 and s['ci'][0] > 0


def holm(pvals):
    p = np.asarray(pvals, float)
    adj = np.empty(len(p)); run = 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - rank) * p[i])); adj[i] = run
    return adj


def fz(x, axis=0):
    """Fisher-z mean of correlations."""
    return np.tanh(np.mean(np.arctanh(np.clip(x, -0.999999, 0.999999)), axis=axis))
