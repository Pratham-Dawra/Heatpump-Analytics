from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.config import BuildingConfig, DEFAULT_BUILDINGS
from src.diagnostics import (
    flag_frozen_power_sensor,
    flag_takten,
    run_diagnostics,
)
from src.forecast_model import (
    build_forecast_dataset,
    evaluate_forecast_model,
    resample_hourly,
)
from src.generate_data import save_telemetry, simulate_building
from src.physics_baseline import load_telemetry


def test_save_and_load_telemetry_fail_fast(tmp_path: Path) -> None:
    empty_df = pd.DataFrame()
    with pytest.raises(ValueError):
        save_telemetry(empty_df, tmp_path / "empty.csv")

    valid_df = pd.DataFrame(
        {
            "timestamp": ["2026-01-12T00:00:00Z", "2026-01-12T00:01:00Z"],
            "p_el_kw": [2.1, 2.2],
        }
    )
    bad_ext = tmp_path / "bad.json"
    with pytest.raises(ValueError):
        save_telemetry(valid_df, bad_ext)
    assert not bad_ext.exists()  # No filesystem side-effect on invalid input

    out_file = save_telemetry(valid_df, tmp_path / "ok.parquet")
    loaded = load_telemetry(out_file, required_columns={"p_el_kw"})
    assert len(loaded) == 2


def test_frozen_sensor_ignores_dropout_gap_false_positives() -> None:
    # 58-minute gap between 00:01 and 01:00 with identical power values on both sides
    timestamps = pd.to_datetime(
        ["2026-01-12T00:00:00Z", "2026-01-12T00:01:00Z", "2026-01-12T01:00:00Z"],
        utc=True,
    )
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "p_el_kw": [3.0, 3.0, 3.0],
            "t_vl_c": [40.0, 42.0, 45.0],
            "t_rl_c": [35.0, 35.5, 36.0],
        }
    )
    flagged = flag_frozen_power_sensor(df, window_minutes=60)
    assert not flagged["is_sensor_frozen"].any()


def test_takten_detection_triggers_on_frequent_starts() -> None:
    idx = pd.date_range("2026-01-12T00:00:00Z", periods=90, freq="1min", tz="UTC")
    # Toggle compressor ON every 10 minutes -> 6 starts per hour (> max_starts_per_hour=3)
    power = np.array([3.5 if (i % 10) < 4 else 0.08 for i in range(90)])
    df = pd.DataFrame({"timestamp": idx, "p_el_kw": power})

    res = flag_takten(df, max_starts_per_hour=3)
    assert res["is_takten"].iloc[-1]


def test_sensor_outage_graceful_degradation() -> None:
    ref_cfg = DEFAULT_BUILDINGS[0]
    df_sim = simulate_building(ref_cfg, days=2, seed=7)

    # Edge case 1: All temperature sensors dead (NaN), power sensor healthy
    df_no_temp = df_sim.copy()
    df_no_temp[["t_vl_c", "t_rl_c"]] = np.nan
    _, summary_power_only = run_diagnostics(df_no_temp, reference_cfg=ref_cfg)
    assert summary_power_only["sensor_mode"] == "power_only"

    # Edge case 2: Power sensor dead (NaN), temperature sensors healthy
    df_no_power = df_sim.copy()
    df_no_power["p_el_kw"] = np.nan
    _, summary_thermal_only = run_diagnostics(df_no_power, reference_cfg=ref_cfg)
    assert summary_thermal_only["sensor_mode"] == "thermal_only"


def test_forecast_pipeline_chronological_cv() -> None:
    ref_cfg = DEFAULT_BUILDINGS[0]
    df_sim = simulate_building(ref_cfg, days=14, seed=11)
    hourly = resample_hourly(df_sim)
    X, y = build_forecast_dataset(hourly, horizon_hours=24)

    metrics = evaluate_forecast_model(X, y, n_splits=3, gap_hours=24)
    assert metrics["ridge_mae_kw"] > 0
    assert metrics["ridge_mae_kw"] < metrics["baseline_mae_kw"]