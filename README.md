# Physics-Informed Heat Pump Telemetry Analytics & Forecasting

A modular Python proof-of-concept pipeline for automated fault diagnostics, energy waste quantification, and 24-hour electrical load forecasting in multi-family residential heat pump installations.

> **Note on Data:** Telemetry is generated synthetically using coupled first-principles equations (heating curve, Carnot COP with startup losses, and a dynamic buffer tank ODE) to demonstrate deterministic fault isolation and leakage-free time-series modeling ready to calibrate against real Modbus/M-Bus field data.

## Simulated Building Fleet (14 Days @ 1-Minute Resolution)
1. **Building 1 (Healthy):** Properly sized compressor, tuned heating curve, normal hysteresis.
2. **Building 2 (Oversized HP + Steep Curve):** Frequent compressor starts with transient startup COP penalties.
3. **Building 3 (Undersized HP):** Frequent electric backup heater (*Heizstab*, $\text{COP} = 1$) activation during cold periods.
4. **Building 4 (Low Hysteresis):** Narrow buffer-tank controller deadband causing excessive switching (*Takten*).
5. **Building 5 (High Base Temperature):** Elevated *Heizkurve* parallel shift raising $T_{\text{VL}}$ and lowering Carnot COP.
6. **Building 6 (Sensor Glitches):** Frozen power plateaus ($\Delta P = 0$ while $\Delta T$ varies), sensor spikes, and timestamp dropouts.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.generate_data
pytest -v
streamlit run app.py