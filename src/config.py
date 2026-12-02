from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

FaultScenario = Literal[
    "healthy",
    "oversized_hp",
    "undersized_hp",
    "low_hysteresis",
    "high_t_base",
    "sensor_glitches",
]


@dataclass(frozen=True)
class BuildingConfig:
    """Immutable physical and control parameters for a multi-family building."""

    building_id: str
    description: str
    fault_scenario: FaultScenario
    h_loss_kw_per_k: float  # Building heat transfer coefficient H [kW/K]
    t_indoor_c: float = 20.0
    t_base_c: float = 22.0  # Heating curve base temperature at T_out = T_in
    heating_curve_slope: float = 1.1  # Steilheit m [-]
    p_th_max_kw: float = 16.0  # Max compressor thermal output [kW]
    p_th_min_ratio: float = 0.30  # Minimum modulation fraction [-]
    p_heater_max_kw: float = 9.0  # Electric backup heater (Heizstab) [kW]
    eta_carnot: float = 0.45  # Second-law quality factor (Guetegrad) [-]
    startup_penalty: float = 0.35  # Fractional COP drop right after start [-]
    startup_tau_min: float = 4.0  # Thermal warm-up time constant [min]
    c_tank_kj_per_k: float = 1255.0  # ~300 L buffer tank thermal capacity [kJ/K]
    hysteresis_k: float = 2.5  # Controller deadband around T_VL_soll [K]
    m_dot_c_kw_per_k: float = 1.4  # Hydraulic capacity rate m_dot * c_p [kW/K]

    def __post_init__(self) -> None:
        if not self.building_id.strip():
            raise ValueError("building_id must be non-empty")
        if self.h_loss_kw_per_k <= 0:
            raise ValueError("h_loss_kw_per_k must be positive")
        if self.heating_curve_slope <= 0:
            raise ValueError("heating_curve_slope must be positive")
        if self.p_th_max_kw <= 0:
            raise ValueError("p_th_max_kw must be positive")
        if not 0 < self.p_th_min_ratio <= 1.0:
            raise ValueError("p_th_min_ratio must be in (0, 1]")
        if not 0 < self.eta_carnot <= 1.0:
            raise ValueError("eta_carnot must be in (0, 1]")
        if self.c_tank_kj_per_k <= 0 or self.hysteresis_k <= 0:
            raise ValueError("c_tank_kj_per_k and hysteresis_k must be positive")
        if self.m_dot_c_kw_per_k <= 0:
            raise ValueError("m_dot_c_kw_per_k must be positive")


DEFAULT_BUILDINGS: tuple[BuildingConfig, ...] = (
    BuildingConfig(
        building_id="Building_1_Healthy",
        description="Healthy baseline (well-sized HP, tuned heating curve)",
        fault_scenario="healthy",
        h_loss_kw_per_k=0.45,
        t_base_c=22.0,
        heating_curve_slope=1.10,
        p_th_max_kw=16.0,
        hysteresis_k=2.5,
    ),
    BuildingConfig(
        building_id="Building_2_Oversized_SteepCurve",
        description="Oversized heat pump + steep heating curve -> short cycling & startup losses",
        fault_scenario="oversized_hp",
        h_loss_kw_per_k=0.45,
        t_base_c=22.0,
        heating_curve_slope=1.55,
        p_th_max_kw=28.0,
        p_th_min_ratio=0.40,
        startup_penalty=0.45,
        hysteresis_k=2.0,
    ),
    BuildingConfig(
        building_id="Building_3_Undersized_Heizstab",
        description="Undersized heat pump -> frequent COP=1 electric backup heater operation",
        fault_scenario="undersized_hp",
        h_loss_kw_per_k=0.50,
        t_base_c=22.0,
        heating_curve_slope=1.10,
        p_th_max_kw=8.5,
        p_heater_max_kw=12.0,
        hysteresis_k=2.5,
    ),
    BuildingConfig(
        building_id="Building_4_LowHysteresis",
        description="Narrow controller hysteresis band -> excessive compressor switching (Takten)",
        fault_scenario="low_hysteresis",
        h_loss_kw_per_k=0.45,
        t_base_c=22.0,
        heating_curve_slope=1.10,
        p_th_max_kw=16.0,
        hysteresis_k=0.55,
    ),
    BuildingConfig(
        building_id="Building_5_HighBaseTemp",
        description="Elevated heating curve base temperature -> systematically high T_VL & lower COP",
        fault_scenario="high_t_base",
        h_loss_kw_per_k=0.45,
        t_base_c=29.0,
        heating_curve_slope=1.10,
        p_th_max_kw=16.0,
        hysteresis_k=2.5,
    ),
    BuildingConfig(
        building_id="Building_6_SensorGlitches",
        description="Frozen power sensor plateau (2.5h), temperature/power spikes, and timestamp dropouts",
        fault_scenario="sensor_glitches",
        h_loss_kw_per_k=0.45,
        t_base_c=22.0,
        heating_curve_slope=1.10,
        p_th_max_kw=16.0,
        hysteresis_k=2.5,
    ),
)