"""Statistics shared by the experiment scripts.

  * median_ci: percentile-bootstrap confidence interval of the median over
    Monte-Carlo trials (the curves of the paper show medians).
  * paired_test: two-sided Wilcoxon signed-rank test of the paired per-trial
    differences of two methods that processed the same data, together with
    the fraction of trials in which the first method is better (lower).
"""
import numpy as np
from scipy.stats import wilcoxon

N_BOOT = 10000


def median_ci(values, level=0.95, n_boot=N_BOOT, seed=0):
    """(low, high) bootstrap percentile interval of the median of `values`."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    meds = np.median(x[rng.randint(0, x.size, size=(n_boot, x.size))], axis=1)
    a = (1 - level) / 2
    return float(np.quantile(meds, a)), float(np.quantile(meds, 1 - a))


def median_with_ci(values, **kw):
    lo, hi = median_ci(values, **kw)
    return {"median": float(np.nanmedian(values)), "ci_low": lo, "ci_high": hi}


def paired_test(a, b, lower_is_better=True):
    """Wilcoxon signed-rank test of a vs. b over paired trials.
    Returns {"p": two-sided p-value, "better_frac": fraction of trials in which
    a is better than b, "median_diff": median of (b - a) if lower is better}."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = (b - a) if lower_is_better else (a - b)  # > 0: a better
    if a.size == 0:
        return {"p": float("nan"), "better_frac": float("nan"), "median_diff": float("nan"), "n": 0}
    p = 1.0 if np.all(d == 0) else float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    return {"p": p, "better_frac": float(np.mean(d > 0)), "median_diff": float(np.median(d)), "n": int(a.size)}


def errorbar_args(stats_list):
    """Asymmetric yerr for matplotlib from a list of median_with_ci dicts."""
    med = np.array([s["median"] for s in stats_list])
    lo = np.array([s["ci_low"] for s in stats_list])
    hi = np.array([s["ci_high"] for s in stats_list])
    return med, np.vstack([med - lo, hi - med])
