from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DEFAULT_BUILDINGS
from src.diagnostics import run_diagnostics
from src.forecast_model import (
    build_forecast_dataset,
    evaluate_forecast_model,
    fit_and_predict_latest,
    resample_hourly,
)
from src.generate_data import generate_all_buildings
from src.physics_baseline import load_telemetry

st.set_page_config(page_title="vaestro | Heat Pump Telemetry & Forecast", layout="wide")
st.title("Physics-Informed Heat Pump Telemetry & Forecasting")
st.caption(
    "Proof-of-Concept Pipeline (Synthetic Multi-Family Building Telemetry calibrated to physical models)"
)

DATA_DIR = Path("data/raw")
REFERENCE_CFG = DEFAULT_BUILDINGS[0]


@st.cache_data
def load_all_diagnostics() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    if not DATA_DIR.exists() or not any(DATA_DIR.glob("*.parquet")):
        generate_all_buildings(output_dir=DATA_DIR, days=14, seed=42)

    diag_frames: dict[str, pd.DataFrame] = {}
    summaries: list[dict[str, object]] = []

    for cfg in DEFAULT_BUILDINGS:
        path = DATA_DIR / f"{cfg.building_id.lower()}.parquet"
        raw_df = load_telemetry(
            path,
            required_columns={"building_id", "t_aussen_c", "t_vl_c", "t_rl_c", "p_el_kw"},
        )
        df_diag, summary = run_diagnostics(raw_df, reference_cfg=REFERENCE_CFG)
        diag_frames[cfg.building_id] = df_diag
        summaries.append(summary)

    summary_df = pd.DataFrame(summaries).sort_values(
        by="wasted_energy_kwh", ascending=False
    )
    return diag_frames, summary_df


diag_frames, summary_df = load_all_diagnostics()

st.subheader("1. Portfolio Fleet Ranking (Economic & Energetic Impact)")
st.dataframe(summary_df, use_container_width=True, hide_index=True)

selected_building = st.selectbox(
    "Select Building for Telemetry & 24h Load Forecast:",
    options=[cfg.building_id for cfg in DEFAULT_BUILDINGS],
)
df_b = diag_frames[selected_building]

st.subheader(f"2. Operational Telemetry & Automated Fault Flags — {selected_building}")
fig_power = go.Figure()
fig_power.add_trace(
    go.Scatter(
        x=df_b["timestamp"],
        y=df_b["p_el_kw"],
        name="Measured P_el [kW]",
        line=dict(color="#1f77b4", width=1),
    )
)
fig_power.add_trace(
    go.Scatter(
        x=df_b["timestamp"],
        y=df_b["p_el_expected_kw"],
        name="Physics Baseline P_el [kW]",
        line=dict(color="#2ca02c", width=1.5, dash="dash"),
    )
)

takten_pts = df_b[df_b["is_takten"]]
if not takten_pts.empty:
    fig_power.add_trace(
        go.Scatter(
            x=takten_pts["timestamp"],
            y=takten_pts["p_el_kw"],
            mode="markers",
            name="Takten Flag (>3 starts/h)",
            marker=dict(color="#ff7f0e", size=4),
        )
    )

frozen_pts = df_b[df_b["is_sensor_frozen"]]
if not frozen_pts.empty:
    fig_power.add_trace(
        go.Scatter(
            x=frozen_pts["timestamp"],
            y=frozen_pts["p_el_kw"],
            mode="markers",
            name="Frozen Sensor Flag",
            marker=dict(color="#d62728", size=5),
        )
    )

fig_power.update_layout(height=400, xaxis_title="Timestamp (UTC)", yaxis_title="Power [kW]")
st.plotly_chart(fig_power, use_container_width=True)

st.subheader("3. Leakage-Free 24-Hour Electrical Load Forecast (Ridge vs. Persistence)")
hourly = resample_hourly(df_b)
X, y = build_forecast_dataset(hourly, horizon_hours=24)
metrics = evaluate_forecast_model(X, y, n_splits=4, gap_hours=24)
pred_df = fit_and_predict_latest(X, y, test_hours=48, gap_hours=24)

col1, col2, col3 = st.columns(3)
col1.metric("Ridge 24h MAE [kW]", f"{metrics['ridge_mae_kw']:.3f}")
col2.metric("24h Persistence MAE [kW]", f"{metrics['baseline_mae_kw']:.3f}")
col3.metric("Ridge 24h RMSE [kW]", f"{metrics['ridge_rmse_kw']:.3f}")

fig_fc = go.Figure()
fig_fc.add_trace(
    go.Scatter(x=pred_df.index, y=pred_df["actual_kw"], name="Actual Load [kW]")
)
fig_fc.add_trace(
    go.Scatter(
        x=pred_df.index,
        y=pred_df["ridge_pred_kw"],
        name="Ridge 24h Forecast [kW]",
        line=dict(dash="dash"),
    )
)
fig_fc.update_layout(height=350, xaxis_title="Target Timestamp (UTC)", yaxis_title="Load [kW]")
st.plotly_chart(fig_fc, use_container_width=True)