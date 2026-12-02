from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import BuildingConfig
from src.physics_baseline import compute_physics_baseline, reindex_uniform_grid


def clean_sensor_spikes(
    df: pd.DataFrame,
    t_min_c: float = -30.0,
    t_max_c: float = 95.0,
    p_max_kw: float = 35.0,
) -> pd.DataFrame:
    """Replace unphysical single-sample sensor spikes with NaN before diagnostics."""
    df = df.copy()
    for col in ("t_vl_c", "t_rl_c", "t_aussen_c"):
        if col in df.columns:
            invalid_t = (df[col] < t_min_c) | (df[col] > t_max_c)
            df.loc[invalid_t, col] = np.nan

    if "p_el_kw" in df.columns:
        invalid_p = (df["p_el_kw"] < 0.0) | (df["p_el_kw"] > p_max_kw)
        df.loc[invalid_p, "p_el_kw"] = np.nan

    return df


def flag_frozen_power_sensor(
    df: pd.DataFrame,
    window_minutes: int = 60,
    eps_p: float = 1e-4,
    eps_dt: float = 0.2,
) -> pd.DataFrame:
    """Detect frozen power sensor plateaus on a uniform 1-minute UTC grid."""
    required = {"timestamp", "p_el_kw", "t_vl_c", "t_rl_c"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if window_minutes < 1:
        raise ValueError("window_minutes must be >= 1")
    if eps_p < 0 or eps_dt < 0:
        raise ValueError("Thresholds must be non-negative")

    df = reindex_uniform_grid(df, freq="1min")
    df["delta_t_k"] = df["t_vl_c"] - df["t_rl_c"]

    power_std = df["p_el_kw"].rolling(window_minutes, min_periods=window_minutes).std()
    delta_t_std = df["delta_t_k"].rolling(window_minutes, min_periods=window_minutes).std()
    power_mean = df["p_el_kw"].rolling(window_minutes, min_periods=window_minutes).mean()

    df["is_sensor_frozen"] = (
        (power_std <= eps_p)
        & (delta_t_std > eps_dt)
        & (power_mean > eps_p)
    ).fillna(False)

    return df


def flag_takten(
    df: pd.DataFrame,
    max_starts_per_hour: int = 3,
    p_standby_kw: float = 0.2,
) -> pd.DataFrame:
    """Detect compressor short-cycling (Takten) from power rising edges, or thermal fallback."""
    df = df.copy()
    has_power = "p_el_kw" in df.columns and df["p_el_kw"].notna().sum() > 60

    if has_power:
        is_comp_on = (df["p_el_kw"] > p_standby_kw).fillna(False)
        was_comp_on = is_comp_on.shift(1, fill_value=False)
        is_start = (~was_comp_on & is_comp_on).astype(float)
        is_start = is_start.where(df["p_el_kw"].notna())
    elif {"t_vl_c", "t_rl_c"}.issubset(df.columns):
        # Fallback when power sensor is completely dead: detect rising edges in Spreizung
        delta_t = df["t_vl_c"] - df["t_rl_c"]
        is_heating = (delta_t > 2.0).fillna(False)
        was_heating = is_heating.shift(1, fill_value=False)
        is_start = (~was_heating & is_heating).astype(float)
        is_start = is_start.where(delta_t.notna())
    else:
        raise ValueError("Need either p_el_kw or (t_vl_c, t_rl_c) to detect Takten")

    df["starts_last_60min"] = is_start.rolling(window=60, min_periods=60).sum()
    df["is_takten"] = (df["starts_last_60min"] > max_starts_per_hour).fillna(False)
    return df


def flag_heizstab(
    df: pd.DataFrame,
    comp_el_ceiling_kw: float = 6.5,
) -> pd.DataFrame:
    """Flag backup electric heater (COP=1) activity via q_heater_kw or power ceiling."""
    df = df.copy()
    if "q_heater_kw" in df.columns and df["q_heater_kw"].notna().any():
        df["is_heizstab_active"] = (df["q_heater_kw"] > 0.2).fillna(False)
    elif "p_el_kw" in df.columns:
        df["is_heizstab_active"] = (df["p_el_kw"] > comp_el_ceiling_kw).fillna(False)
    else:
        df["is_heizstab_active"] = False
    return df


def flag_heating_curve_fault(
    df: pd.DataFrame,
    tolerance_k: float = 3.5,
) -> pd.DataFrame:
    """Flag systematically elevated supply temperatures above the reference heating curve."""
    df = df.copy()
    if {"t_vl_c", "t_vl_ref_c"}.issubset(df.columns):
        rolling_vl = df["t_vl_c"].rolling(window=60, min_periods=30).mean()
        rolling_ref = df["t_vl_ref_c"].rolling(window=60, min_periods=30).mean()
        df["is_heating_curve_high"] = ((rolling_vl - rolling_ref) > tolerance_k).fillna(False)
    else:
        df["is_heating_curve_high"] = False
    return df


def detect_sensor_mode(df: pd.DataFrame) -> str:
    """Determine available diagnostic observability mode."""
    has_power = "p_el_kw" in df.columns and df["p_el_kw"].notna().sum() > 60
    has_temp = (
        {"t_vl_c", "t_rl_c"}.issubset(df.columns)
        and df["t_vl_c"].notna().sum() > 60
        and df["t_rl_c"].notna().sum() > 60
    )
    if has_power and has_temp:
        return "full"
    if has_power:
        return "power_only"
    if has_temp:
        return "thermal_only"
    raise ValueError("All power and temperature sensors are completely missing")


def run_diagnostics(
    df: pd.DataFrame,
    reference_cfg: BuildingConfig,
    electricity_price_eur_per_kwh: float = 0.30,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Run cleaning, baseline comparison, fault flags, and kWh waste quantification."""
    df_clean = clean_sensor_spikes(df)
    mode = detect_sensor_mode(df_clean)

    if mode == "full":
        df_diag = flag_frozen_power_sensor(df_clean)
    else:
        df_diag = reindex_uniform_grid(df_clean, freq="1min")
        df_diag["delta_t_k"] = (
            df_diag["t_vl_c"] - df_diag["t_rl_c"]
            if {"t_vl_c", "t_rl_c"}.issubset(df_diag.columns)
            else np.nan
        )
        df_diag["is_sensor_frozen"] = False

    df_diag = compute_physics_baseline(df_diag, reference_cfg=reference_cfg)
    df_diag = flag_takten(df_diag)
    df_diag = flag_heizstab(df_diag)
    df_diag = flag_heating_curve_fault(df_diag)

    # Mask frozen power samples before integrating wasted electrical energy
    valid_power = df_diag["p_el_excess_kw"].where(~df_diag["is_sensor_frozen"], 0.0).fillna(0.0)
    wasted_kwh = float(valid_power.sum() / 60.0)
    total_kwh = float(
        df_diag["p_el_kw"].where(~df_diag["is_sensor_frozen"]).fillna(0.0).sum() / 60.0
    )

    building_id = (
        str(df_diag["building_id"].dropna().iloc[0])
        if "building_id" in df_diag.columns and df_diag["building_id"].notna().any()
        else "unknown"
    )

    summary: dict[str, object] = {
        "building_id": building_id,
        "sensor_mode": mode,
        "missing_minutes": int(df_diag["p_el_kw"].isna().sum()),
        "frozen_sensor_minutes": int(df_diag["is_sensor_frozen"].sum()),
        "takten_minutes": int(df_diag["is_takten"].sum()),
        "heizstab_minutes": int(df_diag["is_heizstab_active"].sum()),
        "high_curve_minutes": int(df_diag["is_heating_curve_high"].sum()),
        "total_consumption_kwh": round(total_kwh, 2),
        "wasted_energy_kwh": round(wasted_kwh, 2),
        "estimated_waste_eur": round(wasted_kwh * electricity_price_eur_per_kwh, 2),
    }

    return df_diag, summary