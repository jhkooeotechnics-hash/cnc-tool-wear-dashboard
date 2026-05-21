"""Load artifacts for Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DATA = ROOT / "data"


def load_experiment_results() -> pd.DataFrame:
    path = RESULTS / "experiment_results.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_statistical_comparisons() -> pd.DataFrame:
    path = RESULTS / "statistical_comparisons.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_mcnemar_tests() -> pd.DataFrame:
    path = RESULTS / "mcnemar_tests.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_bootstrap_ci() -> dict:
    path = RESULTS / "bootstrap_ci.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_run_metadata() -> dict:
    path = RESULTS / "run_metadata.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_best_oof() -> pd.DataFrame:
    meta = load_run_metadata()
    best_id = meta.get("best_experiment_id")
    if not best_id:
        return pd.DataFrame()
    path = RESULTS / "oof_predictions" / f"{best_id}_oof.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_feature_importance() -> pd.DataFrame:
    path = RESULTS / "feature_importance.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_raw_merged() -> pd.DataFrame:
    from src.data.loader import load_merged_dataset
    return load_merged_dataset()
