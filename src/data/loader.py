"""Data loading utilities for CNC tool wear dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SENSOR_COLS = [
    "X1_ActualPosition", "X1_ActualVelocity", "X1_ActualAcceleration",
    "X1_CommandPosition", "X1_CommandVelocity", "X1_CommandAcceleration",
    "X1_CurrentFeedback", "X1_DCBusVoltage", "X1_OutputCurrent",
    "X1_OutputVoltage", "X1_OutputPower",
    "Y1_ActualPosition", "Y1_ActualVelocity", "Y1_ActualAcceleration",
    "Y1_CommandPosition", "Y1_CommandVelocity", "Y1_CommandAcceleration",
    "Y1_CurrentFeedback", "Y1_DCBusVoltage", "Y1_OutputCurrent",
    "Y1_OutputVoltage", "Y1_OutputPower",
    "Z1_ActualPosition", "Z1_ActualVelocity", "Z1_ActualAcceleration",
    "Z1_CommandPosition", "Z1_CommandVelocity", "Z1_CommandAcceleration",
    "Z1_CurrentFeedback", "Z1_DCBusVoltage", "Z1_OutputCurrent",
    "Z1_OutputVoltage",
    "S1_ActualPosition", "S1_ActualVelocity", "S1_ActualAcceleration",
    "S1_CommandPosition", "S1_CommandVelocity", "S1_CommandAcceleration",
    "S1_CurrentFeedback", "S1_DCBusVoltage", "S1_OutputCurrent",
    "S1_OutputVoltage", "S1_OutputPower", "S1_SystemInertia",
    "M1_CURRENT_PROGRAM_NUMBER", "M1_sequence_number", "M1_CURRENT_FEEDRATE",
]

ACTIVE_PROCESSES = {
    "Layer 1 Up", "Layer 1 Down", "Layer 2 Up", "Layer 2 Down",
    "Layer 3 Up", "Layer 3 Down",
}

EXCLUDE_PROCESSES = {"Starting", "end", "End"}


def load_train_meta(data_dir: Path | None = None) -> pd.DataFrame:
    data_dir = data_dir or DATA_DIR
    return pd.read_csv(data_dir / "train.csv")


def load_merged_dataset(data_dir: Path | None = None) -> pd.DataFrame:
    """Load all experiment time-series rows merged with experiment metadata."""
    data_dir = data_dir or DATA_DIR
    meta = load_train_meta(data_dir)
    frames = []
    for exp_no in range(1, 19):
        exp_path = data_dir / f"experiment_{exp_no:02d}.csv"
        df = pd.read_csv(exp_path)
        row = meta.loc[meta["No"] == exp_no].iloc[0]
        df["experiment_id"] = exp_no
        df["tool_condition"] = row["tool_condition"]
        df["feedrate"] = row["feedrate"]
        df["clamp_pressure"] = row["clamp_pressure"]
        df["machining_finalized"] = row["machining_finalized"]
        df["passed_visual_inspection"] = row["passed_visual_inspection"]
        df["row_id"] = range(len(df))
        frames.append(df)
    merged = pd.concat(frames, ignore_index=True)
    merged["row_id"] = merged.groupby("experiment_id").cumcount()
    merged["global_row_id"] = merged.index
    return merged


def encode_target(y: pd.Series) -> pd.Series:
    return y.map({"unworn": 0, "worn": 1})
