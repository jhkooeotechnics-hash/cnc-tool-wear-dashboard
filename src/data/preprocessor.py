"""Preprocessing and feature engineering pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.data.loader import ACTIVE_PROCESSES, EXCLUDE_PROCESSES, SENSOR_COLS


@dataclass
class PreprocessConfig:
    process_filter: str = "all"  # all | active_only | exclude_prep
    invalid_filter: str = "none"  # none | moderate | strict
    outlier_method: str = "none"  # none | iqr_15 | iqr_30 | zscore_3 | winsorize
    scaling: str = "robust"  # none | standard | robust
    feature_set: str = "extended"  # raw | extended | extended_meta
    add_process_onehot: bool = True


def _invalid_mask(df: pd.DataFrame, level: str) -> pd.Series:
    if level == "none":
        return pd.Series(False, index=df.index)
    feed50 = df["M1_CURRENT_FEEDRATE"] == 50
    x198 = df["X1_ActualPosition"] == 198
    if level == "moderate":
        return feed50 | x198
    if level == "strict":
        prog = df["M1_CURRENT_PROGRAM_NUMBER"] != 0
        return feed50 | x198 | prog
    raise ValueError(f"Unknown invalid_filter: {level}")


def _apply_process_filter(df: pd.DataFrame, process_filter: str) -> pd.DataFrame:
    if process_filter == "all":
        return df.copy()
    if process_filter == "active_only":
        return df[df["Machining_Process"].isin(ACTIVE_PROCESSES)].copy()
    if process_filter == "exclude_prep":
        exclude = EXCLUDE_PROCESSES | {"Prep", "Repositioning"}
        return df[~df["Machining_Process"].isin(exclude)].copy()
    raise ValueError(f"Unknown process_filter: {process_filter}")


def _build_tracking_error_features(df: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("X1", "ActualPosition", "CommandPosition"),
        ("X1", "ActualVelocity", "CommandVelocity"),
        ("Y1", "ActualVelocity", "CommandVelocity"),
        ("Z1", "ActualVelocity", "CommandVelocity"),
        ("S1", "ActualVelocity", "CommandVelocity"),
        ("X1", "CurrentFeedback", "OutputCurrent"),
    ]
    out = pd.DataFrame(index=df.index)
    for axis, actual_suffix, cmd_suffix in pairs:
        actual = f"{axis}_{actual_suffix}"
        cmd = f"{axis}_{cmd_suffix}"
        if actual in df.columns and cmd in df.columns:
            out[f"err_{axis}_{actual_suffix}"] = df[actual] - df[cmd]
    return out


PROCESS_CATEGORIES = sorted({
    "Layer 1 Up", "Layer 1 Down", "Layer 2 Up", "Layer 2 Down",
    "Layer 3 Up", "Layer 3 Down", "Prep", "Repositioning",
    "Starting", "End", "end",
})


def build_feature_matrix(
    df: pd.DataFrame,
    config: PreprocessConfig,
    process_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build feature matrix from raw dataframe (before scaling/outlier)."""
    parts = []
    feature_names: list[str] = []

    if config.feature_set in {"raw", "extended", "extended_meta"}:
        sensor = df[SENSOR_COLS].copy()
        parts.append(sensor)
        feature_names.extend(SENSOR_COLS)

    if config.feature_set in {"extended", "extended_meta"}:
        err = _build_tracking_error_features(df)
        parts.append(err)
        feature_names.extend(err.columns.tolist())

    if config.feature_set == "extended_meta":
        meta = df[["feedrate", "clamp_pressure"]].copy()
        parts.append(meta)
        feature_names.extend(["feedrate", "clamp_pressure"])

    if config.add_process_onehot:
        proc = pd.get_dummies(df["Machining_Process"], prefix="proc")
        if process_columns is None:
            process_columns = [f"proc_{p}" for p in PROCESS_CATEGORIES]
        proc = proc.reindex(columns=process_columns, fill_value=0)
        parts.append(proc)
        feature_names.extend(process_columns)

    X = pd.concat(parts, axis=1)
    return X, feature_names


def _clip_outliers_train(X_train: pd.DataFrame, X_test: pd.DataFrame, method: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_tr = X_train.copy()
    X_te = X_test.copy()
    numeric = X_tr.select_dtypes(include=[np.number]).columns

    if method == "none":
        return X_tr, X_te

    for col in numeric:
        series = X_tr[col]
        if method == "iqr_15":
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        elif method == "iqr_30":
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - 3.0 * iqr, q3 + 3.0 * iqr
        elif method == "zscore_3":
            mu, sigma = series.mean(), series.std()
            if sigma == 0 or np.isnan(sigma):
                continue
            lo, hi = mu - 3 * sigma, mu + 3 * sigma
        elif method == "winsorize":
            lo, hi = series.quantile(0.01), series.quantile(0.99)
        else:
            raise ValueError(f"Unknown outlier method: {method}")
        X_tr[col] = series.clip(lo, hi)
        X_te[col] = X_te[col].clip(lo, hi)
    return X_tr, X_te


@dataclass
class FoldPreprocessor:
    config: PreprocessConfig
    imputer_: SimpleImputer | None = field(default=None, init=False)
    scaler_: StandardScaler | RobustScaler | None = field(default=None, init=False)
    feature_names_: list[str] = field(default_factory=list, init=False)

    def fit_transform(self, df_train: pd.DataFrame, df_test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
        train = _apply_process_filter(df_train, self.config.process_filter)
        test = _apply_process_filter(df_test, self.config.process_filter)

        inv_train = _invalid_mask(train, self.config.invalid_filter)
        inv_test = _invalid_mask(test, self.config.invalid_filter)
        train = train.loc[~inv_train]
        test = test.loc[~inv_test]

        process_columns = [f"proc_{p}" for p in PROCESS_CATEGORIES]
        X_train, names = build_feature_matrix(train, self.config, process_columns)
        X_test, _ = build_feature_matrix(test, self.config, process_columns)
        X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

        self.feature_names_ = names

        self.imputer_ = SimpleImputer(strategy="median")
        X_train_imp = pd.DataFrame(
            self.imputer_.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index,
        )
        X_test_imp = pd.DataFrame(
            self.imputer_.transform(X_test),
            columns=X_test.columns,
            index=X_test.index,
        )

        X_train_clip, X_test_clip = _clip_outliers_train(
            X_train_imp, X_test_imp, self.config.outlier_method
        )

        if self.config.scaling == "none":
            self.scaler_ = None
            return X_train_clip.values, X_test_clip.values, X_train_clip.columns.tolist()

        self.scaler_ = RobustScaler() if self.config.scaling == "robust" else StandardScaler()
        X_tr = self.scaler_.fit_transform(X_train_clip)
        X_te = self.scaler_.transform(X_test_clip)
        return X_tr, X_te, X_train_clip.columns.tolist()
