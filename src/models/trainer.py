"""Model training with Stratified Group K-Fold and OOF predictions."""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import ADASYN, BorderlineSMOTE, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.loader import encode_target
from src.data.preprocessor import FoldPreprocessor, PreprocessConfig, _apply_process_filter, _invalid_mask


@dataclass
class ExperimentConfig:
    experiment_id: str
    model_name: str
    preprocess: PreprocessConfig
    sampling: str = "none"
    model_params: dict = field(default_factory=dict)


def _make_model(name: str, params: dict | None = None):
    params = params or {}
    if name == "dummy":
        return DummyClassifier(strategy="stratified", random_state=42)
    if name == "logistic":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=1000,
                class_weight=params.get("class_weight", "balanced"),
                C=params.get("C", 1.0),
                random_state=42,
            )),
        ])
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=params.get("n_estimators", 300),
            max_depth=params.get("max_depth", 12),
            class_weight=params.get("class_weight", "balanced"),
            random_state=42,
            n_jobs=-1,
        )
    if name == "hist_gbm":
        return HistGradientBoostingClassifier(
            max_depth=params.get("max_depth", 8),
            learning_rate=params.get("learning_rate", 0.05),
            max_iter=params.get("max_iter", 300),
            random_state=42,
        )
    if name == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=params.get("n_estimators", 400),
            learning_rate=params.get("learning_rate", 0.05),
            num_leaves=params.get("num_leaves", 31),
            max_depth=params.get("max_depth", -1),
            min_child_samples=params.get("min_child_samples", 20),
            subsample=params.get("subsample", 0.8),
            colsample_bytree=params.get("colsample_bytree", 0.8),
            reg_alpha=params.get("reg_alpha", 0.1),
            reg_lambda=params.get("reg_lambda", 0.1),
            class_weight=params.get("class_weight", "balanced"),
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        )
    if name == "xgboost":
        return xgb.XGBClassifier(
            n_estimators=params.get("n_estimators", 400),
            learning_rate=params.get("learning_rate", 0.05),
            max_depth=params.get("max_depth", 6),
            min_child_weight=params.get("min_child_weight", 3),
            subsample=params.get("subsample", 0.8),
            colsample_bytree=params.get("colsample_bytree", 0.8),
            reg_alpha=params.get("reg_alpha", 0.1),
            reg_lambda=params.get("reg_lambda", 1.0),
            scale_pos_weight=params.get("scale_pos_weight", 1.0),
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model: {name}")


def _apply_sampling(X: np.ndarray, y: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
    if method in {"none", "balanced"}:
        return X, y
    samplers = {
        "smote": SMOTE(random_state=42),
        "borderline": BorderlineSMOTE(random_state=42),
        "adasyn": ADASYN(random_state=42),
        "undersample": RandomUnderSampler(random_state=42),
        "smote_tomek": SMOTETomek(random_state=42),
    }
    if method not in samplers:
        raise ValueError(f"Unknown sampling: {method}")
    return samplers[method].fit_resample(X, y)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        matthews_corrcoef,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_worn": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "precision_worn": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_worn": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
        "pr_auc": average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
    }


def _filter_df(df: pd.DataFrame, config: PreprocessConfig) -> pd.DataFrame:
    filtered = _apply_process_filter(df, config.process_filter)
    inv = _invalid_mask(filtered, config.invalid_filter)
    return filtered.loc[~inv].copy()


def run_experiment(df: pd.DataFrame, config: ExperimentConfig, n_splits: int = 5) -> dict:
    y_all = encode_target(df["tool_condition"]).values
    groups = df["experiment_id"].values

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_prob = np.full(len(df), np.nan)
    oof_pred = np.full(len(df), np.nan)
    fold_metrics = []
    importances: list[np.ndarray] = []
    feature_names_ref: list[str] = []

    params = dict(config.model_params)
    if config.sampling == "balanced":
        params["class_weight"] = "balanced"

    for fold, (train_idx, test_idx) in enumerate(sgkf.split(df, y_all, groups)):
        df_train = df.iloc[train_idx]
        df_test = df.iloc[test_idx]

        preproc = FoldPreprocessor(config.preprocess)
        X_train, X_test, feat_names = preproc.fit_transform(df_train, df_test)
        feature_names_ref = feat_names

        train_filtered = _filter_df(df_train, config.preprocess)
        test_filtered = _filter_df(df_test, config.preprocess)
        y_train = encode_target(train_filtered["tool_condition"]).values
        y_test = encode_target(test_filtered["tool_condition"]).values
        test_global_idx = test_filtered["global_row_id"].values

        X_res, y_res = _apply_sampling(X_train, y_train, config.sampling)
        model = _make_model(config.model_name, params)
        try:
            model.fit(X_res, y_res)
        except Exception:
            X_res, y_res = X_train, y_train
            model = _make_model(config.model_name, params)
            model.fit(X_res, y_res)

        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)

        oof_prob[test_global_idx] = prob
        oof_pred[test_global_idx] = pred
        fold_metrics.append(compute_metrics(y_test, pred, prob))

        if hasattr(model, "feature_importances_"):
            importances.append(model.feature_importances_)
        elif isinstance(model, Pipeline) and hasattr(model.named_steps["clf"], "coef_"):
            importances.append(np.abs(model.named_steps["clf"].coef_[0]))

    valid = ~np.isnan(oof_prob)
    overall = compute_metrics(y_all[valid], oof_pred[valid].astype(int), oof_prob[valid])
    fold_df = pd.DataFrame(fold_metrics)
    for col in fold_df.columns:
        overall[f"{col}_mean"] = fold_df[col].mean()
        overall[f"{col}_std"] = fold_df[col].std()

    if importances:
        imp_array = np.vstack([
            np.asarray(imp).reshape(1, -1) if np.asarray(imp).ndim == 1 else np.asarray(imp)
            for imp in importances
        ])
        imp_mean = imp_array.mean(axis=0).ravel()
    else:
        imp_mean = np.zeros(len(feature_names_ref))
    n = min(len(feature_names_ref), len(imp_mean))
    importance_df = pd.DataFrame({
        "feature": feature_names_ref[:n],
        "importance": imp_mean[:n],
    }).sort_values("importance", ascending=False)

    oof_df = df.loc[valid, [
        "global_row_id", "experiment_id", "row_id", "tool_condition",
        "feedrate", "clamp_pressure", "Machining_Process",
    ]].copy()
    oof_df["y_true"] = y_all[valid]
    oof_df["y_pred"] = oof_pred[valid].astype(int)
    oof_df["prob_worn"] = oof_prob[valid]
    oof_df["correct"] = (oof_df["y_true"] == oof_df["y_pred"]).astype(int)
    oof_df["margin"] = np.abs(oof_df["prob_worn"] - 0.5)
    oof_df["error_type"] = "correct"
    oof_df.loc[(oof_df["y_true"] == 0) & (oof_df["y_pred"] == 1), "error_type"] = "FP"
    oof_df.loc[(oof_df["y_true"] == 1) & (oof_df["y_pred"] == 0), "error_type"] = "FN"

    return {
        "config": config,
        "metrics": overall,
        "fold_metrics": fold_df,
        "oof": oof_df,
        "importance": importance_df,
    }
