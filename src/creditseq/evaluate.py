"""Evaluation metrics shared by every model in the project.

The AmEx competition metric M = 0.5 * (G + D):
  G = normalized Gini coefficient
  D = share of all defaults captured in the riskiest 4% of customers
Both use weights: non-defaults get weight 20 because AmEx subsampled them at 5%,
so the metric is computed as if on the original (un-subsampled) population.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

NEG_WEIGHT = 20


def _sorted_weights(y_true, y_pred):
    y_true = np.asarray(y_true)
    order = np.argsort(-np.asarray(y_pred), kind="mergesort")   # riskiest first
    y = y_true[order]
    w = np.where(y == 0, NEG_WEIGHT, 1)
    return y, w


def top4_capture(y_true, y_pred) -> float:
    """D: fraction of defaults captured in the top 4% (by weight) of predictions."""
    y, w = _sorted_weights(y_true, y_pred)
    cutoff = int(0.04 * w.sum())
    in_top = np.cumsum(w) <= cutoff
    return y[in_top].sum() / y.sum()


def _weighted_gini(y_true, y_pred) -> float:
    y, w = _sorted_weights(y_true, y_pred)
    random = np.cumsum(w / w.sum())
    lorentz = np.cumsum(y * w) / (y * w).sum()
    return ((lorentz - random) * w).sum()


def normalized_gini(y_true, y_pred) -> float:
    """G: weighted Gini of the predictions divided by the Gini of a perfect model."""
    return _weighted_gini(y_true, y_pred) / _weighted_gini(y_true, y_true)


def amex_metric(y_true, y_pred) -> float:
    return 0.5 * (normalized_gini(y_true, y_pred) + top4_capture(y_true, y_pred))


def bootstrap_compare(y_true, preds: dict, baseline: str, n_boot: int = 500,
                      seed: int = 42, metrics=("auc", "amex_metric")):
    """Bootstrap 95% CIs for each model's metrics and for each model's difference vs `baseline`.

    Differences are PAIRED: every resample draws the same customers for all models,
    so the CI of (model - baseline) reflects only the models' differences, not
    the luck of which customers landed in the test set.
    Returns a DataFrame indexed by model.
    """
    import pandas as pd
    fns = {"auc": roc_auc_score, "amex_metric": amex_metric,
           "top4_capture": top4_capture, "gini_weighted": normalized_gini}
    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    draws = {m: {k: [] for k in metrics} for m in preds}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y_true[idx]
        for m, p in preds.items():
            pb = np.asarray(p)[idx]
            for k in metrics:
                draws[m][k].append(fns[k](yb, pb))

    rows = {}
    for m, p in preds.items():
        row = {}
        for k in metrics:
            d = np.array(draws[m][k])
            row[k] = fns[k](y_true, np.asarray(p))
            row[f"{k}_lo"], row[f"{k}_hi"] = np.percentile(d, [2.5, 97.5])
            diff = d - np.array(draws[baseline][k])
            row[f"{k}_diff_vs_{baseline}"] = row[k] - fns[k](y_true, np.asarray(preds[baseline]))
            row[f"{k}_diff_lo"], row[f"{k}_diff_hi"] = np.percentile(diff, [2.5, 97.5])
        rows[m] = row
    return pd.DataFrame(rows).T


def score_all(y_true, y_pred) -> dict:
    """All headline metrics for one set of predictions."""
    auc = roc_auc_score(y_true, y_pred)
    return {
        "auc": auc,
        "gini_unweighted": 2 * auc - 1,
        "gini_weighted": normalized_gini(y_true, y_pred),
        "top4_capture": top4_capture(y_true, y_pred),
        "amex_metric": amex_metric(y_true, y_pred),
    }