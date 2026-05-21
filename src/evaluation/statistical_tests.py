"""Statistical comparison utilities for experiment results."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats


def _parse_fold_scores(value) -> list[float]:
    if isinstance(value, list):
        return [float(v) for v in value]
    if isinstance(value, str):
        import ast
        return [float(v) for v in ast.literal_eval(value)]
    return [float(value)]


def wilcoxon_pairwise(
    results_df: pd.DataFrame,
    metric_col: str = "f1_macro_mean",
    experiment_col: str = "experiment_id",
    fold_col: str = "fold_f1_macro",
) -> pd.DataFrame:
    """Pairwise Wilcoxon signed-rank tests on fold-level metrics."""
    rows = []
    exp_ids = results_df[experiment_col].unique()
    for a, b in itertools.combinations(exp_ids, 2):
        fa = _parse_fold_scores(results_df.loc[results_df[experiment_col] == a, fold_col].iloc[0])
        fb = _parse_fold_scores(results_df.loc[results_df[experiment_col] == b, fold_col].iloc[0])
        if len(fa) != len(fb) or len(fa) < 3:
            continue
        try:
            stat, p = stats.wilcoxon(fa, fb)
        except ValueError:
            stat, p = np.nan, 1.0
        mean_a = results_df.loc[results_df[experiment_col] == a, metric_col].values[0]
        mean_b = results_df.loc[results_df[experiment_col] == b, metric_col].values[0]
        rows.append({
            "model_a": a,
            "model_b": b,
            "metric": metric_col,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "delta": mean_a - mean_b,
            "statistic": stat,
            "p_value": p,
            "significant_005": p < 0.05 if not np.isnan(p) else False,
        })
    return pd.DataFrame(rows)


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """McNemar test for two classifiers on same samples."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0, "statistic": 0.0}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    p = 1 - stats.chi2.cdf(stat, 1)
    return {"b": b, "c": c, "p_value": p, "statistic": stat}


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    scores = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        try:
            scores.append(metric_fn(y_true[idx], y_pred[idx]))
        except Exception:
            continue
    if not scores:
        return np.nan, np.nan, np.nan
    lo = np.percentile(scores, 100 * alpha / 2)
    hi = np.percentile(scores, 100 * (1 - alpha / 2))
    return float(np.mean(scores)), float(lo), float(hi)


def compare_feature_groups(
    df: pd.DataFrame,
    important_features: list[str],
    unimportant_features: list[str],
    group_col: str = "tool_condition",
) -> pd.DataFrame:
    """Mann-Whitney U test for important vs unimportant features by class."""
    rows = []
    for feat in important_features + unimportant_features:
        if feat not in df.columns:
            continue
        g0 = df.loc[df[group_col] == "unworn", feat].dropna()
        g1 = df.loc[df[group_col] == "worn", feat].dropna()
        if len(g0) < 10 or len(g1) < 10:
            continue
        stat, p = stats.mannwhitneyu(g0, g1, alternative="two-sided")
        rows.append({
            "feature": feat,
            "group": "important" if feat in important_features else "unimportant",
            "unworn_mean": g0.mean(),
            "worn_mean": g1.mean(),
            "mean_diff": g1.mean() - g0.mean(),
            "unworn_std": g0.std(),
            "worn_std": g1.std(),
            "p_value": p,
            "significant_005": p < 0.05,
        })
    return pd.DataFrame(rows)
