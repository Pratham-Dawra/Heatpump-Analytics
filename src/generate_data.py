from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import BuildingConfig, DEFAULT_BUILDINGS


def save_telemetry(df: pd.DataFrame, output_path: Path | str) -> Path:
    """Validate DataFrame and write telemetry to CSV or Parquet."""
    if df is None or df.empty:
        raise ValueError("DataFrame is empty")

    path = Path(output_path)
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".parquet"}:
        raise ValueError(f"Unsupported file extension: {output_path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        df.to_parquet(path, index=False)

    return path


def generate_weather_and_schedule(
    index: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic winter outdoor temperature [C] and occupancy factor s(t)."""
    n = len(index)
    hours_elapsed = np.arange(n, dtype=float) / 60.0
    hour_of_day = index.hour.to_numpy() + index.minute.to_numpy() / 60.0

    # Diurnal wave + multi-day cold snap around days 5-9
    diurnal = 3.2 * np.sin(2.0 * np.pi * (hour_of_day - 9.0) / 24.0)
    cold_snap = -6.5 * np.exp(-0.5 * ((hours_elapsed - 168.0) / 36.0) ** 2)
    weather_noise = rng.normal(0.0, 0.25, size=n)
    t_aussen_c = 4.5 + diurnal + cold_snap + weather_noise

    # Usage capacity factor s(t): night setback (0.80) vs morning/evening peaks (1.15)
    s_usage = np.where((hour_of_day >= 23.0) | (hour_of_day < 5.5), 0.80, 1.0)
    morning_peak = 0.18 * np.exp(-0.5 * ((hour_of_day - 7.5) / 1.5) ** 2)
    evening_peak = 0.22 * np.exp(-0.5 * ((hour_of_day - 19.5) / 2.0) ** 2)
    s_usage = s_usage + morning_peak + evening_peak

    return t_aussen_c, s_usage


def simulate_building(
    cfg: BuildingConfig,
    days: int = 14,
    seed: int = 42,
    start_time: str = "2026-01-12 00:00:00+00:00",
) -> pd.DataFrame:
    """Simulate 1-minute coupled building, buffer tank, and heat pump physics."""
    if days < 1:
        raise ValueError("days must be >= 1")

    rng = np.random.default_rng(seed)
    index = pd.date_range(start=start_time, periods=days * 1440, freq="1min", tz="UTC")
    n = len(index)
    dt_sec = 60.0

    t_aussen_c, s_usage = generate_weather_and_schedule(index, rng)

    # Space heating demand: Q_space = H * max(0, T_in - T_out) * s(t)
    delta_t_env = np.maximum(0.0, cfg.t_indoor_c - t_aussen_c)
    q_demand_kw = cfg.h_loss_kw_per_k * delta_t_env * s_usage

    # Heating curve setpoint: T_VL_soll = T_base + m * max(0, T_in - T_out)
    t_vl_soll_c = cfg.t_base_c + cfg.heating_curve_slope * delta_t_env

    # Allocate state arrays
    t_tank_c = np.empty(n, dtype=float)
    t_vl_c = np.empty(n, dtype=float)
    t_rl_c = np.empty(n, dtype=float)
    q_hp_kw = np.empty(n, dtype=float)
    q_heater_kw = np.empty(n, dtype=float)
    p_el_kw = np.empty(n, dtype=float)
    cop_actual = np.empty(n, dtype=float)

    t_tank_curr = float(t_vl_soll_c[0])
    comp_on = True
    minutes_since_start = 10

    for i in range(n):
        t_set = float(t_vl_soll_c[i])
        q_dem = float(q_demand_kw[i])
        t_out = float(t_aussen_c[i])

        # Hysteresis switching logic on buffer tank temperature
        if comp_on and t_tank_curr >= t_set + cfg.hysteresis_k:
            comp_on = False
            minutes_since_start = 0
        elif not comp_on and t_tank_curr <= t_set - cfg.hysteresis_k:
            comp_on = True
            minutes_since_start = 1

        if comp_on:
            # Modulate between p_th_min and p_th_max to track demand + tank recovery
            recovery_kw = max(0.0, (t_set - t_tank_curr) * cfg.c_tank_kj_per_k / 600.0)
            target_th = q_dem + recovery_kw
            p_th_min = cfg.p_th_max_kw * cfg.p_th_min_ratio
            q_hp = float(np.clip(target_th, p_th_min, cfg.p_th_max_kw))
            minutes_since_start += 1
        else:
            q_hp = 0.0

        # Electric backup heater (Heizstab, COP = 1) activates if demand exceeds HP capacity
        # or tank drops significantly below setpoint
        deficit_kw = max(0.0, q_dem - cfg.p_th_max_kw)
        if t_tank_curr < t_set - (cfg.hysteresis_k + 1.5):
            deficit_kw = max(deficit_kw, (t_set - t_tank_curr) * 1.5)
        q_aux = float(np.clip(deficit_kw, 0.0, cfg.p_heater_max_kw))

        # Buffer tank ODE: C_tank * dT/dt = Q_hp + Q_heater - Q_demand
        d_temp = ((q_hp + q_aux - q_dem) * dt_sec) / cfg.c_tank_kj_per_k
        t_tank_curr = float(np.clip(t_tank_curr + d_temp, 20.0, 75.0))

        # Hydraulic circuit: T_VL = T_RL + Q_total / (m_dot * c_p)
        q_total_th = q_hp + q_aux
        t_rl = t_tank_curr - 0.5 * (q_dem / cfg.m_dot_c_kw_per_k)
        t_vl = t_rl + (q_total_th / cfg.m_dot_c_kw_per_k)

        # Carnot COP with realistic temperature lift and transient startup loss
        t_vl_k = t_vl + 273.15
        t_out_k = t_out + 273.15
        lift_k = max(8.0, t_vl_k - t_out_k)
        carnot_cop = cfg.eta_carnot * (t_vl_k / lift_k)

        if comp_on:
            startup_factor = 1.0 - cfg.startup_penalty * np.exp(
                -minutes_since_start / cfg.startup_tau_min
            )
            eff_cop = float(np.clip(carnot_cop * startup_factor, 1.4, 6.2))
            p_comp_el = q_hp / eff_cop
        else:
            eff_cop = 0.0
            p_comp_el = 0.08  # Standby electronics & circulation pump [kW]

        p_total_el = p_comp_el + q_aux  # Heizstab has COP = 1.0

        t_tank_c[i] = t_tank_curr
        t_vl_c[i] = t_vl
        t_rl_c[i] = t_rl
        q_hp_kw[i] = q_hp
        q_heater_kw[i] = q_aux
        p_el_kw[i] = p_total_el
        cop_actual[i] = eff_cop

    df = pd.DataFrame(
        {
            "timestamp": index,
            "building_id": cfg.building_id,
            "fault_scenario": cfg.fault_scenario,
            "t_aussen_c": t_aussen_c,
            "t_vl_soll_c": t_vl_soll_c,
            "t_vl_c": t_vl_c + rng.normal(0.0, 0.08, size=n),
            "t_rl_c": t_rl_c + rng.normal(0.0, 0.08, size=n),
            "q_demand_kw": q_demand_kw,
            "q_th_kw": q_hp_kw + q_heater_kw,
            "q_heater_kw": q_heater_kw,
            "p_el_kw": np.maximum(0.05, p_el_kw + rng.normal(0.0, 0.02, size=n)),
            "cop_actual": cop_actual,
        }
    )

    return inject_glitches(df, cfg=cfg, rng=rng)


def inject_glitches(
    df: pd.DataFrame,
    cfg: BuildingConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Inject minor sensor spikes across all buildings and major glitches in Building 6."""
    df = df.copy()
    n = len(df)

    # Small sporadic sensor spikes (1-minute telemetry noise in real Modbus/M-Bus buses)
    spike_count = max(4, n // 4000)
    t_spike_idx = rng.choice(n, size=spike_count, replace=False)
    p_spike_idx = rng.choice(n, size=spike_count, replace=False)
    df.loc[t_spike_idx, "t_vl_c"] += rng.choice([-18.0, 25.0], size=spike_count)
    df.loc[p_spike_idx, "p_el_kw"] += rng.uniform(12.0, 20.0, size=spike_count)

    if cfg.fault_scenario == "sensor_glitches":
        # 1. Frozen electrical power sensor for 2.5 hours (150 minutes)
        freeze_start = 4 * 1440 + 600
        freeze_end = freeze_start + 150
        frozen_val = float(df.loc[freeze_start, "p_el_kw"])
        df.loc[freeze_start:freeze_end, "p_el_kw"] = frozen_val

        # 2. Second frozen plateau of 2 hours (120 minutes)
        freeze_start_2 = 10 * 1440 + 300
        freeze_end_2 = freeze_start_2 + 120
        df.loc[freeze_start_2:freeze_end_2, "p_el_kw"] = float(
            df.loc[freeze_start_2, "p_el_kw"]
        )

        # 3. Timestamp dropouts (55-minute and 35-minute communication losses)
        drop_mask = np.zeros(n, dtype=bool)
        drop_mask[6 * 1440 + 120 : 6 * 1440 + 175] = True
        drop_mask[11 * 1440 + 800 : 11 * 1440 + 835] = True
        df = df.loc[~drop_mask].reset_index(drop=True)

    return df


def generate_all_buildings(
    output_dir: Path | str = "data/raw",
    days: int = 14,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate and persist telemetry files for all configured buildings."""
    out_dir = Path(output_dir)
    saved_paths: dict[str, Path] = {}

    for idx, cfg in enumerate(DEFAULT_BUILDINGS):
        df_b = simulate_building(cfg=cfg, days=days, seed=seed + idx)
        file_path = out_dir / f"{cfg.building_id.lower()}.parquet"
        saved_paths[cfg.building_id] = save_telemetry(df_b, file_path)

    return saved_paths


if __name__ == "__main__":
    paths = generate_all_buildings()
    for b_id, p in paths.items():
        print(f"Generated {b_id}: {p}")