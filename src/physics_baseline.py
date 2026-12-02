from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import BuildingConfig


def load_telemetry(path: Path | str, required_columns: set[str]) -> pd.DataFrame:
    """Load CSV/Parquet telemetry with strict schema validation and UTC sorting."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"File does not exist: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_path)
    elif suffix == ".parquet":
        df = pd.read_parquet(file_path)
    else:
        raise ValueError(f"Unsupported file extension: {file_path.suffix}")

    all_required = required_columns | {"timestamp"}
    missing = all_required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="raise")
    sort_cols = ["building_id", "timestamp"] if "building_id" in df.columns else ["timestamp"]
    df = df.sort_values(by=sort_cols).reset_index(drop=True)
    return df


def reindex_uniform_grid(df: pd.DataFrame, freq: str = "1min") -> pd.DataFrame:
    """Reindex single-building telemetry onto a uniform UTC grid so gaps become NaNs."""
    if df.empty:
        raise ValueError("Input DataFrame is empty")
    if "timestamp" not in df.columns:
        raise ValueError("Missing 'timestamp' column")

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="raise")
    df = df.set_index("timestamp").sort_index()

    if df.index.has_duplicates:
        raise ValueError("Duplicate timestamps detected")

    uniform_index = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq=freq,
        tz="UTC",
    )
    df = df.reindex(uniform_index)
    df.index.name = "timestamp"
    return df.reset_index()


def compute_physics_baseline(
    df: pd.DataFrame,
    reference_cfg: BuildingConfig,
) -> pd.DataFrame:
    """Compute ideal Carnot-based reference demand and expected electrical load."""
    required = {"t_aussen_c"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns for physics baseline: {sorted(missing)}")

    df = df.copy()
    delta_t_env = np.maximum(0.0, reference_cfg.t_indoor_c - df["t_aussen_c"])

    # Ideal heating demand and reference heating curve setpoint
    df["q_demand_expected_kw"] = reference_cfg.h_loss_kw_per_k * delta_t_env
    df["t_vl_ref_c"] = (
        reference_cfg.t_base_c + reference_cfg.heating_curve_slope * delta_t_env
    )

    # Ideal Carnot COP based on reference supply temperature
    t_vl_ref_k = df["t_vl_ref_c"] + 273.15
    t_out_k = df["t_aussen_c"] + 273.15
    lift_k = np.maximum(8.0, t_vl_ref_k - t_out_k)
    df["cop_expected"] = np.clip(
        reference_cfg.eta_carnot * (t_vl_ref_k / lift_k),
        1.5,
        6.2,
    )

    # Expected electrical power (standby 0.08 kW when heating demand is zero)
    df["p_el_expected_kw"] = np.where(
        df["q_demand_expected_kw"] > 0.1,
        df["q_demand_expected_kw"] / df["cop_expected"],
        0.08,
    )

    if "p_el_kw" in df.columns:
        df["p_el_excess_kw"] = np.maximum(0.0, df["p_el_kw"] - df["p_el_expected_kw"])
    else:
        df["p_el_excess_kw"] = np.nan

    return df