"""Run staged experiment grid and save artifacts for Streamlit dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_merged_dataset
from src.data.preprocessor import PreprocessConfig
from src.evaluation.statistical_tests import bootstrap_ci, mcnemar_test, wilcoxon_pairwise
from src.models.trainer import ExperimentConfig, compute_metrics, run_experiment
from sklearn.metrics import f1_score


RESULTS_DIR = ROOT / "results"


def build_experiment_grid() -> list[ExperimentConfig]:
    experiments: list[ExperimentConfig] = []

    base_preps = [
        PreprocessConfig(process_filter="all", invalid_filter="none", outlier_method="none", scaling="robust", feature_set="extended"),
        PreprocessConfig(process_filter="active_only", invalid_filter="none", outlier_method="none", scaling="robust", feature_set="extended"),
        PreprocessConfig(process_filter="active_only", invalid_filter="moderate", outlier_method="iqr_15", scaling="robust", feature_set="extended"),
        PreprocessConfig(process_filter="exclude_prep", invalid_filter="moderate", outlier_method="iqr_15", scaling="robust", feature_set="extended_meta"),
        PreprocessConfig(process_filter="active_only", invalid_filter="moderate", outlier_method="winsorize", scaling="robust", feature_set="extended_meta"),
    ]

    stage1 = [
        ("dummy", "none", {}),
        ("logistic", "balanced", {}),
        ("random_forest", "balanced", {}),
        ("lightgbm", "balanced", {}),
    ]

    for i, prep in enumerate(base_preps[:2]):
        for model, sampling, params in stage1:
            experiments.append(ExperimentConfig(
                experiment_id=f"S1_{model}_prep{i}",
                model_name=model,
                preprocess=prep,
                sampling=sampling,
                model_params=params,
            ))

    best_prep = base_preps[2]
    samplings = ["none", "balanced", "smote", "borderline", "undersample", "smote_tomek"]
    for sampling in samplings:
        experiments.append(ExperimentConfig(
            experiment_id=f"S2_lgbm_{sampling}",
            model_name="lightgbm",
            preprocess=best_prep,
            sampling=sampling,
        ))

    top_prep = base_preps[4]
    for model in ["lightgbm", "xgboost", "hist_gbm", "random_forest"]:
        experiments.append(ExperimentConfig(
            experiment_id=f"S3_{model}_tuned",
            model_name=model,
            preprocess=top_prep,
            sampling="balanced",
            model_params={"n_estimators": 500, "learning_rate": 0.03} if model in {"lightgbm", "xgboost"} else {},
        ))

    experiments.append(ExperimentConfig(
        experiment_id="S4_lgbm_optuna_like",
        model_name="lightgbm",
        preprocess=top_prep,
        sampling="smote",
        model_params={
            "n_estimators": 600,
            "learning_rate": 0.03,
            "num_leaves": 63,
            "min_child_samples": 10,
            "subsample": 0.85,
            "colsample_bytree": 0.75,
            "reg_alpha": 0.5,
            "reg_lambda": 1.0,
        },
    ))

    return experiments


def config_to_row(config: ExperimentConfig, metrics: dict, fold_metrics: pd.DataFrame) -> dict:
    p = config.preprocess
    row = {
        "experiment_id": config.experiment_id,
        "model_name": config.model_name,
        "process_filter": p.process_filter,
        "invalid_filter": p.invalid_filter,
        "outlier_method": p.outlier_method,
        "scaling": p.scaling,
        "feature_set": p.feature_set,
        "sampling": config.sampling,
        **{k: v for k, v in metrics.items()},
        "fold_f1_macro": fold_metrics["f1_macro"].tolist(),
    }
    return row


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "oof_predictions").mkdir(exist_ok=True)

    print("Loading dataset...")
    df = load_merged_dataset()

    experiments = build_experiment_grid()
    results_rows = []
    oof_store = {}
    importance_store = {}

    for i, config in enumerate(experiments):
        print(f"[{i+1}/{len(experiments)}] Running {config.experiment_id}...")
        out = run_experiment(df, config)
        row = config_to_row(config, out["metrics"], out["fold_metrics"])
        results_rows.append(row)
        oof_store[config.experiment_id] = out["oof"]
        importance_store[config.experiment_id] = out["importance"]

    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(RESULTS_DIR / "experiment_results.csv", index=False)

    best_id = results_df.sort_values("f1_macro_mean", ascending=False).iloc[0]["experiment_id"]
    results_df["is_best"] = results_df["experiment_id"] == best_id

    stats_df = wilcoxon_pairwise(results_df)
    stats_df.to_csv(RESULTS_DIR / "statistical_comparisons.csv", index=False)

    top_ids = results_df.nlargest(5, "f1_macro_mean")["experiment_id"].tolist()
    mcnemar_rows = []
    for j in range(len(top_ids)):
        for k in range(j + 1, len(top_ids)):
            a, b = top_ids[j], top_ids[k]
            ya = oof_store[a]["y_true"].values
            pa = oof_store[a]["y_pred"].values
            pb = oof_store[b]["y_pred"].values
            m = mcnemar_test(ya, pa, pb)
            mcnemar_rows.append({"model_a": a, "model_b": b, **m})
    pd.DataFrame(mcnemar_rows).to_csv(RESULTS_DIR / "mcnemar_tests.csv", index=False)

    best_oof = oof_store[best_id]
    best_oof.to_csv(RESULTS_DIR / "oof_predictions" / f"{best_id}_oof.csv", index=False)
    importance_store[best_id].to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    y_true = best_oof["y_true"].values
    y_pred = best_oof["y_pred"].values
    mean_f1, lo, hi = bootstrap_ci(
        y_true, y_pred,
        lambda yt, yp: f1_score(yt, yp, average="macro"),
    )
    bootstrap_report = {
        "best_experiment_id": best_id,
        "f1_macro_bootstrap_mean": mean_f1,
        "f1_macro_ci_lower": lo,
        "f1_macro_ci_upper": hi,
    }
    with open(RESULTS_DIR / "bootstrap_ci.json", "w", encoding="utf-8") as f:
        json.dump(bootstrap_report, f, indent=2)

    meta = {
        "best_experiment_id": best_id,
        "n_experiments": len(experiments),
        "best_metrics": results_df.loc[results_df["experiment_id"] == best_id].iloc[0].to_dict(),
    }
    with open(RESULTS_DIR / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)

    for eid, imp in importance_store.items():
        imp.to_csv(RESULTS_DIR / "importance" / f"{eid}.csv", index=False) if (RESULTS_DIR / "importance").mkdir(exist_ok=True) or True else None

    imp_dir = RESULTS_DIR / "importance"
    imp_dir.mkdir(exist_ok=True)
    for eid, imp in importance_store.items():
        imp.to_csv(imp_dir / f"{eid}.csv", index=False)

    print(f"Done. Best experiment: {best_id}")
    print(f"F1 macro (mean): {results_df.loc[results_df['experiment_id']==best_id, 'f1_macro_mean'].values[0]:.4f}")


if __name__ == "__main__":
    main()
