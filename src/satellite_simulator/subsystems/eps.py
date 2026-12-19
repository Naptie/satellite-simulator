"""Notebook EPS generation and storage at 1 Hz, with an explicit rail boundary.

The fixed model is an uncalibrated simulation profile. Cell indices below are
zero-based in reference/system_simulator; no reference files are read at runtime.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import timedelta
from math import cos, exp, isclose, radians, sqrt
from random import Random
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from ..faults import (
    FaultContext,
    FaultEffect,
    FaultManager,
    Hook,
    register_eps_faults,
    register_pcdm_faults,
)
from ..interfaces import (
    SCHEMA_VERSION,
    AttitudeTruth,
    Command,
    EpsInputs,
    Event,
    HealthReport,
    LoadRequest,
    ModuleConfig,
    ModuleInputs,
    ModuleSnapshot,
    ModuleState,
    ParameterSource,
    PortMessage,
    PowerGrantSet,
    PublicPort,
    Quality,
    RandomStreams,
    StepContext,
    StepResult,
    require_int,
    require_number,
    stable_seed,
)
from ..simulator import IdealPowerSupply
from .pcdm import (
    EPS_FULL_MODEL_ID,
    PCDM_DEFAULT_RETRY_PERIOD_S,
    PCDM_FLIGHT_SOURCE,
    PCDM_SOURCE,
    PCDM_TELEMETRY_UNITS,
    PcdmController,
    PcdmFrame,
    PcdmModeThresholds,
    PcdmRailSpec,
    PcdmState,
    default_lumelite_rails,
    mode_thresholds_from_dict,
    mode_thresholds_to_dict,
    rail_spec_from_dict,
    rail_spec_to_dict,
)

__all__ = [
    "EPS",
    "EPS_FULL_MODEL_ID",
    "EPS_FULL_TELEMETRY_UNITS",
    "eps_config",
    "eps_full_config",
    "register_eps_faults",
    "register_pcdm_faults",
    "soc_voltage_interpolation",
]

MODEL_ID = "eps.generation-storage.reference-1hz.v1"
SOURCE = "reference/system_simulator/FullSatDataGeneration.ipynb cells[1,2,6,8,9]"

# FullSatDataGeneration cells 6 and 8. Electrical calculations retain the
# notebook's mV, mA and mAh internally. Pmp in mV*mA is converted to W once.
legacy_dt = 60
sunfov = radians(60)
adcs_point_error = 1  # degrees
PV_parallel = (4, 4, 4, 4, 3)
PV_series = (4, 4, 4, 4, 4)
SP_multiplier = 1.7
Voc = 0.5 * (2700 + 2616)
Isc = 0.5 * (457 + 455.5)
Vmp = 0.5 * (2411 + 2345)
Imp = 0.5 * (442.8 + 442.1)
voc_dt, isc_dt, vmp_dt, imp_dt = -6.35, 0.305, -6.75, 0.195
Tref_sp, c2k = 298.15, 273.15
mppt_eff = 0.98
SP_Heat_Rate, SP_Cool_Rate = 4 / legacy_dt, 5 / legacy_dt
EPS_buck_min, EPS_buck_max = 88, 95
EPS_ChargeDis_min, EPS_ChargeDis_max = 85, 91
Batt_num, batt_cap = 4, 6800
batt_soc_array = (100, 85, 20, 0)
batt_v_array = (4150, 3900, 3450, 2500)
cell_balance_threshold = (50, 20, 50, 100)  # start/stop mV, min/max mA
Heater_On_Thres, Heater_Off_Thres = 0, 12
Heat_Rate = 0.4 / legacy_dt
ocp_value = 16660

# DataLabel.csv rows 123-176, using the PARAM pairs selected in nominal cell 9.
# MCU reports use PARAM_3/4. The NoReset variant's PARAM_2 cells are blank.
BMM_MCU_range = (25, 30)
AOM_MCU_range = (26, 31)
BMM_PCB_range = (22, 28)
AOM_PCB_range = (21, 29)
SP_range = (-15, 55)
heater_ranges = ((18, 21), (45, 55))
channel_ranges = {
    "EPS_BMM_I_PS_SDC_IN": (37, 41),
    "EPS_BMM_I_PS_5V": (3, 4),
    "EPS_BMM_I_PS_3V3": (20, 23),
    "EPS_BMM_I_PS_MCU_3V3": (6, 7),
    "EPS_BMM_V_PS_SDC_IN": (16560, 16840),
    "EPS_BMM_V_PS_12V": (12361, 12397),
    "EPS_BMM_V_PS_5V": (5092, 5098),
    "EPS_BMM_V_PS_3V3": (3388, 3391),
    "EPS_BMM_V_PS_MCU_3V3": (3374, 3386),
    "EPS_AOM_I-PS-3V3-MCU": (12, 16),
    "EPS_AOM_I-PS-5V": (4, 7),
    "EPS_AOM_I-PS-12V": (1, 3),
    "EPS_AOM_V-PS-3V3-MCU": (3471, 3473),
    "EPS_AOM_V-PS-5V": (5506, 5510),
    "EPS_AOM_V-PS-12V": (5638, 5642),
}

# FaultGeneratorNoReset cell 10, BMMOverheat, shutdown observations only.
shutdown_ranges = {
    "EPS_BMM_I_PS_12V_HEATER": (5, 15),
    **{
        f"EPS_BMM_V_PS_{key}": (10, 25)
        for key in ("MCU_3V3", "12V", "5V", "3V3", "SYS", "BATT_IN")
    },
    **{f"EPS_BMM_I_PS_{key}": (5, 10) for key in ("5V", "3V3", "MCU_3V3", "BATT")},
}

TELEMETRY_UNITS = MappingProxyType(
    {
        "EPS_BMM_utc-time-toset": "UTC",
        "EPS_BMM_groundpass_mode": "1",
        "EPS_BMM_MCU-RESET-COUNT": "1",
        "EPS_BMM_MCU-TOTAL-UPTIME": "s",
        "EPS_BMM_force-reset-count": "1",
        "EPS_BMM_SESSION-UPTIME": "s",
        "EPS_BMM_FREERTOS-SESSION-TIME": "s",
        "EPS_BMM_MCU-TEMP": "LTU",
        **{f"EPS_BMM_PCB-T{i}": "LTU" for i in range(1, 7)},
        **{
            key: "mA" if key.startswith(("EPS_BMM_I_", "EPS_AOM_I-")) else "mV"
            for key in channel_ranges
        },
        "EPS_BMM_V_PS_OCP": "mV",
        "EPS_BMM_I_PS_12V_HEATER": "mA",
        "EPS_AOM_MCU_TEMP": "LTU",
        "EPS_AOM_RESET-COUNT": "1",
        "EPS_AOM_TOTAL-UPTIME": "s",
        "EPS_AOM_SESSION-UPTIME": "s",
        "EPS_AOM_FREERTOS-SESSION-TIME": "s",
        **{f"EPS_AOM_PCB_T{i}": "LTU" for i in range(1, 7)},
        **{f"EPS_AOM_SP_T{i}": "degC" for i in range(1, 13)},
        "EPS_BMM_I_PS_BATT": "mA",
        "EPS_BMM_Pack_V": "mV",
        **{f"EPS_AOM_V-PV-CH{i}": "mV" for i in range(1, 6)},
        **{f"EPS_AOM_I-PV-CH{i}": "mA" for i in range(1, 6)},
        "EPS_AOM_V-PS-UNREG": "mV",
        **{f"EPS_BMM_Cell_Temp_{i}": "degC" for i in range(1, 5)},
        "EPS_BMM_Avg_Cell_Temp": "degC",
        **{f"EPS_BMM_Cell_{i}_V": "mV" for i in range(1, 5)},
        **{f"EPS_BMM_Cell_{i}_I(DoNotUse)": "mAh" for i in range(1, 5)},
        "EPS_BMM_V_PS_BATT_IN": "mV",
        "EPS_BMM_V_PS_UNREG": "mV",
        "EPS_BMM_V_PS_SYS": "mV",
        "EPS_BMM_Cell_Bal": "1",
        "PV_LowEfficiency": "1",
        "BMM_Reset": "1",
        "BMM_OverHeat": "1",
        "bmm_off": "1",
        "isHeat": "1",
        "point_accuracy": "1",
        "Batt_soc": "1",
        "cell_charge_status": "1",
        "pack_voltage_v": "V",
        "interval_mean_pack_current_a": "A",
        "interval_mean_pv_power_w": "W",
        "interval_mean_generation_power_w": "W",
        "interval_mean_curtailed_power_w": "W",
        "interval_mean_load_power_w": "W",
        "interval_mean_internal_power_w": "W",
        "interval_mean_battery_power_w": "W",
        "interval_mean_pack_power_w": "W",
        "interval_mean_cell_loss_w": "W",
        "interval_mean_losses_w": "W",
        "interval_mean_balance_current_a": "A",
    }
)


EPS_FULL_TELEMETRY_UNITS: Mapping[str, str] = MappingProxyType(
    {**TELEMETRY_UNITS, **PCDM_TELEMETRY_UNITS}
)


def eps_config(
    rail_voltages_v: Mapping[str, float] | None = None,
    *,
    rail_source: str | None = None,
    notebook_pointing: bool = True,
    initial_conditions: ModuleState | None = None,
) -> ModuleConfig:
    """Build the reference profile. Supply explicit bench rails for external loads."""
    if rail_voltages_v and not rail_source:
        raise ValueError("EPS rail voltages require a scenario source")
    return ModuleConfig(
        "EPS",
        MODEL_ID,
        parameters={
            "rail_voltages_v": dict(rail_voltages_v or {}),
            "notebook_pointing": notebook_pointing,
        },
        parameter_sources={
            "rail_voltages_v": ParameterSource(
                rail_source or "No external rails", "rail_voltages_v", "V"
            ),
            "notebook_pointing": ParameterSource(
                SOURCE, "adcs_point_error, sunfov", "1"
            ),
        },
        required_environment_fields=("eclipse",)
        if notebook_pointing
        else ("eclipse", "sun_direction_gcrf_unit"),
        initial_conditions=initial_conditions or {},
        telemetry_units=TELEMETRY_UNITS,
    )


def eps_full_config(
    rails: Sequence[PcdmRailSpec] | None = None,
    *,
    rail_source: str | None = None,
    notebook_pointing: bool = True,
    pwr_fault_retry_period_s: int = PCDM_DEFAULT_RETRY_PERIOD_S,
    mode_thresholds: PcdmModeThresholds | None = None,
    mode_source: str | None = None,
    initial_conditions: ModuleState | None = None,
) -> ModuleConfig:
    """Build the full AOM/BMM + PCDM EPS configuration with explicit provenance."""
    resolved_rails = tuple(rails) if rails is not None else default_lumelite_rails()
    if not resolved_rails:
        raise ValueError("full EPS requires at least one configured PCDM rail")
    if rails is not None and not rail_source:
        raise ValueError("custom PCDM rails require an explicit rail_source")
    if mode_thresholds is not None and not mode_source:
        raise ValueError("mode_thresholds requires an explicit mode_source")
    require_int(pwr_fault_retry_period_s, "pwr_fault_retry_period_s", minimum=0)
    serialized_rails = tuple(rail_spec_to_dict(spec) for spec in resolved_rails)
    serialized_modes = (
        None if mode_thresholds is None else mode_thresholds_to_dict(mode_thresholds)
    )
    return ModuleConfig(
        "EPS",
        EPS_FULL_MODEL_ID,
        parameters={
            "rails": serialized_rails,
            "notebook_pointing": notebook_pointing,
            "pwr_fault_retry_period_s": pwr_fault_retry_period_s,
            "mode_thresholds": serialized_modes,
        },
        parameter_sources={
            "rails": ParameterSource(
                rail_source or f"{PCDM_SOURCE}; {PCDM_FLIGHT_SOURCE}",
                "PcdmRailSpec[]",
                "V/A",
            ),
            "notebook_pointing": ParameterSource(
                SOURCE, "adcs_point_error, sunfov", "1"
            ),
            "pwr_fault_retry_period_s": ParameterSource(
                PCDM_FLIGHT_SOURCE, "EPS_PCDM_PWR-FLT-RETRY-PERIOD", "s"
            ),
            "mode_thresholds": ParameterSource(
                mode_source or (PCDM_FLIGHT_SOURCE if mode_thresholds else "disabled"),
                "M1/M2/M3_ENTRY/EXIT",
                "V",
            ),
        },
        required_environment_fields=("eclipse",)
        if notebook_pointing
        else ("eclipse", "sun_direction_gcrf_unit"),
        initial_conditions=initial_conditions or {},
        telemetry_units=EPS_FULL_TELEMETRY_UNITS,
    )


def soc_voltage_interpolation(soc_now: float) -> float:
    """Cell voltage in mV. The public SoC fraction indexes the legacy percent table."""
    require_number(soc_now, "SoC", minimum=0)
    if soc_now > 1:
        raise ValueError("SoC must be a fraction in [0, 1]")
    return float(np.interp(100 * soc_now, batt_soc_array[::-1], batt_v_array[::-1]))


@dataclass(frozen=True, slots=True)
class _State:
    sample_seed: int
    disturbance_seed: int
    Batt_I_now: tuple[float, ...]
    bmm_session_uptime: int
    bmm_freertos_session_uptime: int
    bmm_mcu_total_uptime: int
    aom_session_uptime: int
    aom_freertos_session_uptime: int
    aom_total_uptime: int
    model_id: str = MODEL_ID
    bmm_mcu_reset_count: int = 0
    heartbeat_counter: int = 0
    cell_balance_status: int = 0  # one-based lowest cell; zero means idle
    Cell_Temp: float = 10
    isHeat: bool = False
    BMM_PCB_T_Now: float = 20
    AOM_PCB_T_Now: float = 20
    AOM_SP_T_Now: float = 0
    Batt_soc: tuple[float, ...] = field(init=False)
    Batt_V_now: tuple[float, ...] = field(init=False)

    def __post_init__(self):
        if not isinstance(self.Batt_I_now, tuple) or len(self.Batt_I_now) != Batt_num:
            raise ValueError("EPS requires four cell capacities")
        for value in self.Batt_I_now:
            require_number(value, "Batt_I_now", minimum=0)
        soc = tuple(value / batt_cap for value in self.Batt_I_now)
        object.__setattr__(self, "Batt_soc", soc)
        object.__setattr__(
            self, "Batt_V_now", tuple(map(soc_voltage_interpolation, soc))
        )

    @classmethod
    def restore(
        cls, state: ModuleState, *, expected_model_id: str = MODEL_ID
    ) -> _State:
        data: dict[str, Any] = dict(state)
        if data.keys() != cls.__dataclass_fields__.keys():
            raise ValueError("incomplete EPS state")
        Batt_V_now, Batt_soc = data.pop("Batt_V_now"), data.pop("Batt_soc")
        for key, value in data.items():
            if key in ("Cell_Temp", "BMM_PCB_T_Now", "AOM_PCB_T_Now", "AOM_SP_T_Now"):
                require_number(value, key)
            elif key not in ("model_id", "Batt_I_now", "isHeat"):
                require_int(value, key, minimum=0)
        saved = cls(**data)
        if (
            saved.model_id != expected_model_id
            or type(saved.isHeat) is not bool
            or saved.cell_balance_status > Batt_num
            or not SP_range[0] <= saved.AOM_SP_T_Now <= SP_range[1]
        ):
            raise ValueError("invalid EPS state")
        if saved.Batt_soc != Batt_soc or saved.Batt_V_now != Batt_V_now:
            raise ValueError("EPS state disagrees with cell charge")
        return saved


def _initial_state(
    config: ModuleConfig, rng: RandomStreams, *, model_id: str = MODEL_ID
) -> _State:
    initial = config.initial_conditions
    if initial.keys() - {"batt_soc", "Cell_Temp", "AOM_SP_T_Now", "isHeat"}:
        raise ValueError("unknown EPS initial condition")
    batt_soc = initial.get("batt_soc", 0.90)
    values = batt_soc if isinstance(batt_soc, tuple) else (batt_soc,) * Batt_num
    if len(values) != Batt_num:
        raise ValueError("batt_soc must be a fraction or four cell fractions")
    charge = []
    for value in values:
        if not isinstance(value, (int, float)):
            raise TypeError("invalid initial cell SoC")
        require_number(value, "batt_soc", minimum=0)
        charge.append(value * batt_cap)
    state = _State(
        rng.measurement.getrandbits(128),
        rng.disturbance.getrandbits(128),
        tuple(charge),
        bmm_session_uptime=rng.initial.randint(0, 2),
        bmm_freertos_session_uptime=rng.initial.randint(0, 2),
        bmm_mcu_total_uptime=rng.initial.randint(0, 2),
        aom_session_uptime=rng.initial.randint(0, 2),
        aom_freertos_session_uptime=rng.initial.randint(0, 2),
        aom_total_uptime=rng.initial.randint(0, 2),
        model_id=model_id,
    )
    return _State.restore(
        {**asdict(state), **{k: v for k, v in initial.items() if k != "batt_soc"}},
        expected_model_id=model_id,
    )


@dataclass(frozen=True, slots=True)
class _Array:
    point_accuracy: float
    Vmp_v: tuple[float, ...]
    Imp_v: tuple[float, ...]
    Voc_v: tuple[float, ...]
    Isc_v: tuple[float, ...]
    Power_Gen: float
    effects: tuple[FaultEffect, ...]


def _pointing(
    context: StepContext,
    attitude: AttitudeTruth | None,
    notebook_pointing: bool,
    state: _State,
) -> float:
    if context.environment.eclipse is None:
        raise ValueError("EPS requires eclipse status")
    if attitude is None:
        if not notebook_pointing:
            raise ValueError("EPS requires step-start attitude truth")
        # Nominal cell 9 rotates a Sun-pointing frame by the same X and Y error.
        rng = Random(
            stable_seed(
                state.disturbance_seed, "point_error", str(context.t_s // legacy_dt)
            )
        )
        point_error = radians(rng.randrange(adcs_point_error * 100) / 100)
        sun_z = -(cos(point_error) ** 2)
    else:
        sun = context.environment.sun_direction_gcrf_unit
        if attitude.state_t_s != context.t_s or sun is None:
            raise ValueError("EPS requires current attitude and GCRF Sun direction")
        q = attitude.q_gcrf_to_body_xyzw
        v, w = q[:3], q[3]
        # Third row of the interface standard's passive GCRF-to-body rotation.
        sun_z = float(
            (
                (w * w - v @ v) * sun[2]
                + 2 * v[2] * (v @ sun)
                - 2 * w * np.cross(v, sun)[2]
            )
            / (q @ q)
        )
    if context.environment.eclipse or -sun_z < cos(sunfov):
        return 0.0
    return min(1.0, abs(sun_z))


def _generation(
    SP_sensors: tuple[float, ...], point_accuracy: float, faults: FaultContext
) -> _Array:
    # Only sensors 1..10 feed the five channel pairs in nominal cell 9.
    SP_T = tuple((SP_sensors[i] + SP_sensors[i + 1]) / 2 for i in range(0, 10, 2))
    SP_dTemp = tuple(temp + c2k - Tref_sp for temp in SP_T)
    Vmp_v = tuple(n * (Vmp + d * vmp_dt) for n, d in zip(PV_series, SP_dTemp))
    Imp_v = tuple(n * (Imp + d * imp_dt) for n, d in zip(PV_parallel, SP_dTemp))
    Voc_v = tuple(n * (Voc + d * voc_dt) for n, d in zip(PV_series, SP_dTemp))
    Isc_v = tuple(n * (Isc + d * isc_dt) for n, d in zip(PV_parallel, SP_dTemp))
    Pmp = sum(voltage * current for voltage, current in zip(Vmp_v, Imp_v)) / 1e6
    applied = FaultManager.apply(
        faults,
        Hook.GENERATION,
        "PV",
        {
            "Power_Gen": point_accuracy * mppt_eff * Pmp,
            "point_accuracy": point_accuracy,
        },
    )
    Power_Gen = applied.effective_payload["Power_Gen"]
    if not isinstance(Power_Gen, (float, int)):
        raise TypeError("invalid EPS generation hook result")
    return _Array(
        point_accuracy, Vmp_v, Imp_v, Voc_v, Isc_v, Power_Gen, applied.effects
    )


def _pv_reports(
    array: _Array, Pout: float, eff_charge: float, full: bool, rng: Random
) -> dict[str, int]:
    # SP_multiplier and the load-point approximation affect legacy ADC reports
    # only. Never multiply the energy budget by the reporting scale.
    SP_V, SP_I = array.Vmp_v, array.Imp_v
    reduced = any(effect.applied for effect in array.effects)
    if array.Power_Gen == 0:
        SP_V = SP_I = (0.0,) * len(PV_series)
    elif reduced or (full and array.Power_Gen - Pout >= 1):
        # FaultGenerator cell 1 (reduced) or charge_simulator's update_PV.
        total_number = sum(s * p for s, p in zip(PV_series, PV_parallel))
        Pgen_Error = array.point_accuracy * mppt_eff * eff_charge
        target = array.Power_Gen if reduced else Pout / Pgen_Error
        power_per_cell = target * 1e6 / total_number
        Iload = sum(array.Isc_v) / len(SP_I)
        Vload = power_per_cell / Iload
        vmp = sum(array.Vmp_v) / len(SP_V)
        if Vload > vmp:
            # Algebraic equivalent of the first step above the Imp crossing.
            imp = sum(array.Imp_v) / len(SP_I)
            voc = sum(array.Voc_v) / len(SP_V)
            Vload = min(voc, (int(power_per_cell / imp * 1000) + 1) / 1000)
            Iload = power_per_cell / Vload
            SP_I = (Iload,) * len(SP_I)
        else:
            SP_I = (Iload,) * len(SP_I) if reduced else array.Isc_v
        SP_V = (Vload,) * len(SP_V)
    return {
        **{
            f"EPS_AOM_V-PV-CH{i}": int(v * SP_multiplier) for i, v in enumerate(SP_V, 1)
        },
        **{f"EPS_AOM_I-PV-CH{i}": int(a) for i, a in enumerate(SP_I, 1)},
        "EPS_AOM_V-PS-UNREG": int(
            sum(SP_V) / len(SP_V) * SP_multiplier + rng.randint(5, 100)
        ),
    }


@dataclass(frozen=True, slots=True)
class _Bmm:
    temperature: int
    overheat: bool
    off: bool
    reset: bool
    session: int
    effects: tuple[FaultEffect, ...]
    fault_id: str | None = None


def _bmm(state: _State, faults: FaultContext) -> _Bmm:
    # Both variants assign case 10 to the BMM. The registry makes the two
    # mutually exclusive while allowing an independent PV episode.
    spec = next((s for s in faults.active_specs if s.target_component == "BMM"), None)
    applied = FaultManager.apply(
        faults,
        Hook.COMPONENT_STATE,
        "BMM",
        {
            "entry": spec is not None and spec.fault_id in faults.entered_fault_ids,
            "bmm_action": "normal",
        },
    )
    action = applied.effective_payload["bmm_action"]
    k = faults.t_s
    recovery = spec is not None and k == spec.end_s - 1
    sample_s = spec.start_s if spec and action == "overheat" and not recovery else k
    temperature = Random(
        stable_seed(state.sample_seed, "BMM_MCU", str(sample_s))
    ).randint(*BMM_MCU_range)
    result = _Bmm(
        temperature, False, False, False, state.bmm_session_uptime, applied.effects
    )
    if spec is None:
        return result
    episode = Random(stable_seed(state.disturbance_seed, spec.fault_id, spec.seed_key))
    if action == "reset":
        # FaultGenerator cell 10 increments the count only on entry.
        return replace(
            result, reset=True, session=episode.randint(0, 5), fault_id=spec.fault_id
        )
    if action != "overheat":
        return result
    if recovery and spec.duration_s > 1:
        # The final index is already a fresh report with session zero.
        return replace(result, reset=True, session=0, fault_id=spec.fault_id)
    # FaultGeneratorNoReset cell 10: one sampled target and ramp/hold split
    # per episode. Durations are seconds, including short injected pulses.
    elapsed = k - spec.start_s
    upper_temp = episode.randint(800, 850) / 10
    temperature_step = max(1, int(episode.randint(250, 300) / 1000 * spec.duration_s))
    maintain_step = int(episode.randint(150, 200) / 1000 * spec.duration_s)
    progress = min(1.0, (elapsed + 1) / temperature_step)
    temperature = int(temperature + (upper_temp - temperature) * progress)
    shutdown_start = temperature_step + maintain_step
    off = elapsed >= shutdown_start and not recovery
    session = state.bmm_session_uptime
    if elapsed == shutdown_start:
        # Shutdown repeats the previous reported uptime, including on entry.
        session = max(0, session - 1)
    return _Bmm(
        temperature,
        temperature > 80 or elapsed >= temperature_step,
        off,
        recovery,
        0 if recovery else session,
        applied.effects,
        spec.fault_id,
    )


def _internal_power(raw: dict[str, int], rng: Random) -> tuple[float, float]:
    # Cell 9: mV*mA -> W. As in COMM, normalize buck percentages to fractions.
    BMM_3V3buck, BMM_5Vbuck, AOM_3V3buck, AOM_5Vbuck = (
        rng.randint(EPS_buck_min, EPS_buck_max) / 100 for _ in range(4)
    )
    BMM_Power = (
        raw["EPS_BMM_V_PS_12V"] * raw["EPS_BMM_I_PS_12V_HEATER"]
        + raw["EPS_BMM_V_PS_SDC_IN"] * raw["EPS_BMM_I_PS_SDC_IN"]
        + raw["EPS_BMM_V_PS_MCU_3V3"] * raw["EPS_BMM_I_PS_MCU_3V3"] / BMM_3V3buck
        + raw["EPS_BMM_V_PS_5V"] * raw["EPS_BMM_I_PS_5V"] / BMM_5Vbuck
        + raw["EPS_BMM_V_PS_3V3"] * raw["EPS_BMM_I_PS_3V3"] / BMM_3V3buck
    ) / 1e6
    AOM_Power = (
        raw["EPS_AOM_V-PS-3V3-MCU"] * raw["EPS_AOM_I-PS-3V3-MCU"] / AOM_3V3buck
        + raw["EPS_AOM_V-PS-5V"] * raw["EPS_AOM_I-PS-5V"] / AOM_5Vbuck
        + raw["EPS_AOM_V-PS-12V"] * raw["EPS_AOM_I-PS-12V"]
    ) / 1e6
    return AOM_Power, BMM_Power


@dataclass(frozen=True, slots=True)
class _Cells:
    cell_balance_status: int
    balance_I: tuple[float, ...]
    loss_I: tuple[float, ...]
    max_discharge_w: float
    max_charge_w: float


def _cell_limits(state: _State, k: int, off: bool) -> _Cells:
    # FullSatDataGeneration cell 2 and FaultGenerator cell 1. Recompute minIdx
    # also while balancing, as in reduce_charge_simulator.
    if off:
        return _Cells(0, (0.0,) * Batt_num, (0.0,) * Batt_num, 0, 0)
    Batt_V_now = state.Batt_V_now
    start, stop, low, high = cell_balance_threshold
    minimum = min(Batt_V_now)
    active = max(Batt_V_now) - minimum >= (stop if state.cell_balance_status else start)
    status = Batt_V_now.index(minimum) + 1 if active else 0
    # Hold each legacy parasitic current for its 60 s interval; integrate at 1 Hz.
    rng = Random(stable_seed(state.disturbance_seed, "extra_I", str(k // legacy_dt)))
    balance_I, loss_I, discharge, charge = [], [], [], []
    for voltage, capacity in zip(Batt_V_now, state.Batt_I_now):
        dV = voltage - minimum
        bleed = (
            min(high, low + dV / start * (high - low)) if active and dV >= stop else 0.0
        )
        b, sample, sigma = rng.randint(0, 25), rng.randint(0, 1000) / 1000, 0.25
        f = exp(-(sample**2) / (2 * sigma**2)) / sigma**2
        extra_I = b if f <= 0.5 else 0
        loss = min(bleed + extra_I, capacity * 3600)
        balance_I.append(min(bleed, loss))
        loss_I.append(loss)
        # Equal power shares, bounded by the weakest cell over this second.
        discharge.append((capacity * 3600 - loss) * voltage / 1e6)
        charge.append((batt_cap - capacity) * 3600 * voltage / 1e6)
    return _Cells(
        status,
        tuple(balance_I),
        tuple(loss_I),
        Batt_num * min(discharge),
        Batt_num * min(charge),
    )


def charge_simulator(
    state: _State, cells: _Cells, Pused: float, isHeat: bool
) -> tuple[tuple[float, ...], float]:
    """Integrate exactly one second. Pused is signed pack terminal power in W."""
    Pbatt = Pused * 1e6 / Batt_num
    Batt_I, Batt_dtemp = [], []
    # At legacy dt=60 the two notebook dt factors yield 0.0025 per mAh
    # above 100 mA. Integrate that charge only once at the new time step.
    chargedis_thres = 100
    tempup_gradient, tempdown_gradient = 0.0025 / 3600, -0.35 / legacy_dt
    for capacity, voltage, loss in zip(
        state.Batt_I_now, state.Batt_V_now, cells.loss_I
    ):
        current = Pbatt / voltage + loss
        Batt_I.append(min(batt_cap, max(0.0, capacity - current / 3600)))
        Batt_dI = abs(current)
        Batt_dtemp.append(
            (Batt_dI - chargedis_thres) * tempup_gradient
            if Batt_dI >= chargedis_thres
            else tempdown_gradient
        )
    Cell_Temp = state.Cell_Temp + sum(Batt_dtemp) / Batt_num + isHeat * Heat_Rate
    return tuple(Batt_I), Cell_Temp


@dataclass(frozen=True, slots=True)
class _Frame:
    plan: PowerGrantSet
    array: _Array
    bmm: _Bmm
    cells: _Cells
    raw: dict[str, int]
    SP_sensors: tuple[float, ...]
    isHeat: bool
    powered: bool
    eff_discharge: float
    eff_charge: float
    internal_w: float
    pcdm_frame: PcdmFrame | None = None


def _settle(frame: _Frame, state: _State, load_w: float) -> dict[str, float]:
    # Cell 9 divides Total_Power by eff_discharge before charge_simulator.
    # eff_charge enters Pgen_Error only, not a second generation multiplier.
    Pout = (load_w + frame.internal_w) / frame.eff_discharge
    Power_Gen = frame.array.Power_Gen
    harvested = min(Power_Gen, Pout + frame.cells.max_charge_w)
    Pused = Pout - harvested
    if Pused > frame.cells.max_discharge_w + 1e-10:
        raise ValueError("EPS settlement exceeds available battery power")
    pv_w = harvested / mppt_eff
    cell_loss = sum(v * i for v, i in zip(state.Batt_V_now, frame.cells.loss_I)) / 1e6
    losses = (pv_w - harvested) + (Pout - load_w - frame.internal_w) + cell_loss
    battery_w = Pused + cell_loss
    return {
        "interval_mean_pv_power_w": pv_w,
        "interval_mean_generation_power_w": Power_Gen,
        "interval_mean_curtailed_power_w": (Power_Gen - harvested) / mppt_eff,
        "interval_mean_load_power_w": load_w,
        "interval_mean_internal_power_w": frame.internal_w,
        "interval_mean_pack_power_w": Pused,
        "interval_mean_battery_power_w": battery_w,
        "interval_mean_cell_loss_w": cell_loss,
        "interval_mean_losses_w": losses,
    }


def _advance(
    state: _State, frame: _Frame, ledger: Mapping[str, float], k: int
) -> _State:
    bmm = frame.bmm
    Pused = ledger["interval_mean_pack_power_w"]
    Batt_I_now, Cell_Temp = charge_simulator(state, frame.cells, Pused, frame.isHeat)
    # Verify the actual charge change at the interval's starting voltages.
    # Silent capacity clipping would otherwise leave the power ledger balanced.
    stored_w = sum(
        (before - after) * 3600 * voltage / 1e6
        for before, after, voltage in zip(
            state.Batt_I_now, Batt_I_now, state.Batt_V_now
        )
    )
    expected_w = ledger["interval_mean_battery_power_w"]
    if not isclose(stored_w, expected_w, abs_tol=1e-9):
        raise ValueError("EPS charge change does not balance the power ledger")
    rng = Random(stable_seed(state.disturbance_seed, "PCB", str(k)))

    def walk(value: float, bounds: tuple[int, int]) -> float:
        # Preserve increment variance per elapsed minute.
        delta = rng.randint(-1000, 1000) / 1000 / sqrt(legacy_dt)
        return min(bounds[1], max(bounds[0], value + delta))

    delta = SP_Heat_Rate if frame.array.point_accuracy else -SP_Cool_Rate
    SP_temp = min(SP_range[1], max(SP_range[0], state.AOM_SP_T_Now + delta))
    aom_powered = frame.internal_w > 0
    return replace(
        state,
        Batt_I_now=Batt_I_now,
        Cell_Temp=Cell_Temp,
        isHeat=frame.isHeat,
        cell_balance_status=frame.cells.cell_balance_status,
        BMM_PCB_T_Now=walk(state.BMM_PCB_T_Now, BMM_PCB_range),
        AOM_PCB_T_Now=walk(state.AOM_PCB_T_Now, AOM_PCB_range),
        AOM_SP_T_Now=SP_temp,
        bmm_mcu_reset_count=state.bmm_mcu_reset_count + bmm.reset,
        bmm_session_uptime=bmm.session + frame.powered,
        bmm_mcu_total_uptime=state.bmm_mcu_total_uptime + frame.powered,
        bmm_freertos_session_uptime=state.bmm_freertos_session_uptime + frame.powered,
        aom_total_uptime=state.aom_total_uptime + aom_powered,
        aom_session_uptime=state.aom_session_uptime + aom_powered,
        aom_freertos_session_uptime=state.aom_freertos_session_uptime + aom_powered,
        heartbeat_counter=state.heartbeat_counter + frame.powered,
    )


def _reports(
    context: StepContext,
    state: _State,
    frame: _Frame,
    Pused: float,
    load_w: float,
    faults: FaultContext,
) -> dict[str, object]:
    rng = Random(stable_seed(state.sample_seed, "reports", str(context.t_s)))
    bmm = frame.bmm
    PBatt_V = sum(state.Batt_V_now)
    PBatt_I = Pused * 1e6 / PBatt_V
    PS_BMM_Unreg = PBatt_V - rng.randint(5, 50)
    PS_SYS = PS_BMM_Unreg - rng.randint(5, 50)
    bmm_time = context.timestamp_utc - timedelta(seconds=rng.randint(0, 5))
    cell_charge_status = tuple(value >= batt_cap for value in state.Batt_I_now)
    Pout = (load_w + frame.internal_w) / frame.eff_discharge
    raw: dict[str, object] = {
        **frame.raw,
        **_pv_reports(
            frame.array, Pout, frame.eff_charge, any(cell_charge_status), rng
        ),
        "EPS_BMM_utc-time-toset": bmm_time.strftime("%Y-%m-%dT%H:%M:%S"),
        "EPS_BMM_groundpass_mode": context.environment.ground_station_visible,
        "EPS_BMM_MCU-RESET-COUNT": state.bmm_mcu_reset_count + bmm.reset,
        "EPS_BMM_MCU-TOTAL-UPTIME": state.bmm_mcu_total_uptime,
        "EPS_BMM_force-reset-count": 0,
        "EPS_BMM_SESSION-UPTIME": bmm.session,
        "EPS_BMM_FREERTOS-SESSION-TIME": state.bmm_freertos_session_uptime,
        "EPS_BMM_MCU-TEMP": bmm.temperature,
        "EPS_BMM_V_PS_OCP": ocp_value,
        "EPS_AOM_MCU_TEMP": rng.randint(*AOM_MCU_range),
        "EPS_AOM_RESET-COUNT": 0,
        "EPS_AOM_TOTAL-UPTIME": state.aom_total_uptime,
        "EPS_AOM_SESSION-UPTIME": state.aom_session_uptime,
        "EPS_AOM_FREERTOS-SESSION-TIME": state.aom_freertos_session_uptime,
        **{f"EPS_AOM_SP_T{i}": temp for i, temp in enumerate(frame.SP_sensors, 1)},
        "EPS_BMM_I_PS_BATT": int(PBatt_I),
        "EPS_BMM_Pack_V": int(PBatt_V),
        "EPS_BMM_Avg_Cell_Temp": state.Cell_Temp,
        "EPS_BMM_V_PS_BATT_IN": int(PBatt_V),
        "EPS_BMM_V_PS_UNREG": int(PS_BMM_Unreg),
        "EPS_BMM_V_PS_SYS": int(PS_SYS),
        "EPS_BMM_Cell_Bal": frame.cells.cell_balance_status,
        "PV_LowEfficiency": any(e.applied for e in frame.array.effects),
        "BMM_Reset": any(s.fault_type == "bmm_reset" for s in faults.active_specs),
        "BMM_OverHeat": bmm.overheat,
        "bmm_off": bmm.off,
        "isHeat": frame.isHeat,
        "point_accuracy": frame.array.point_accuracy,
        "Batt_soc": state.Batt_soc,
        "cell_charge_status": cell_charge_status,
        "pack_voltage_v": PBatt_V / 1000,
        "interval_mean_pack_current_a": PBatt_I / 1000,
        "interval_mean_balance_current_a": tuple(
            i / 1000 for i in frame.cells.balance_I
        ),
    }
    for i in range(1, 7):
        raw[f"EPS_BMM_PCB-T{i}"] = state.BMM_PCB_T_Now + rng.randint(-100, 100) / 100
        raw[f"EPS_AOM_PCB_T{i}"] = state.AOM_PCB_T_Now + rng.randint(-100, 100) / 100
    for i, (voltage, capacity) in enumerate(zip(state.Batt_V_now, state.Batt_I_now), 1):
        raw[f"EPS_BMM_Cell_{i}_V"] = int(voltage)
        raw[f"EPS_BMM_Cell_{i}_I(DoNotUse)"] = int(capacity)
        raw[f"EPS_BMM_Cell_Temp_{i}"] = state.Cell_Temp + rng.randint(-100, 100) / 100
    if bmm.off:
        failure = Random(
            stable_seed(state.disturbance_seed, bmm.fault_id, str(context.t_s))
        )
        raw.update(
            {name: failure.randint(*bounds) for name, bounds in shutdown_ranges.items()}
        )
    return raw


def _ports(
    k: int,
    available: int,
    state: _State,
    powered: bool,
    telemetry: ModuleState,
    *,
    power_cycle_port: PortMessage | None = None,
) -> dict[str, PublicPort]:
    quality = Quality.VALID if powered else Quality.INVALID
    status = "ON" if powered else "OFF"
    ports: dict[str, PublicPort] = {
        "health": HealthReport(
            "EPS",
            k,
            available,
            powered,
            quality,
            "EPS",
            powered,
            status,
            state.heartbeat_counter,
            state.bmm_mcu_reset_count,
        ),
    }
    if telemetry:
        # Flight ports carry measurements, never the injection labels or truth.
        reports = {
            key: value
            for key, value in telemetry.items()
            if key.startswith("EPS_") and "DoNotUse" not in key and value is not None
        }
        ports["telemetry"] = PortMessage("EPS", k, available, powered, quality, reports)
        supply_payload: dict[str, object] = {
            "powered": powered,
            "pack_voltage_v": telemetry["pack_voltage_v"],
            "generation_power_w": telemetry["interval_mean_generation_power_w"],
        }
        if "pcdm_op_mode" in telemetry:
            supply_payload["pcdm_op_mode"] = telemetry["pcdm_op_mode"]
            supply_payload["unreg_voltage_v"] = telemetry["pcdm_unreg_voltage_v"]
            supply_payload["active_rail_count"] = telemetry["pcdm_active_rail_count"]
        ports["supply_status"] = PortMessage(
            "EPS",
            k,
            available,
            True,
            Quality.VALID,
            supply_payload,
        )
    if power_cycle_port is not None:
        ports["power_cycle_events"] = power_cycle_port
    return ports


class EPS:
    """AOM/BMM model with optional PCDM distribution and one-second settlement."""

    MODEL_ID = MODEL_ID
    FULL_MODEL_ID = EPS_FULL_MODEL_ID
    TELEMETRY_UNITS = TELEMETRY_UNITS
    FULL_TELEMETRY_UNITS = EPS_FULL_TELEMETRY_UNITS

    def __init__(self) -> None:
        self._snapshot: ModuleSnapshot | None = None
        self._frame: _Frame | None = None
        self._pending: tuple[StepResult, _State, PcdmState | None] | None = None
        self._pcdm: PcdmController | None = None
        self._pcdm_state: PcdmState | None = None
        self._model_id: str = MODEL_ID

    def _serialize_state(
        self, gen_state: _State, pcdm_state: PcdmState | None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = asdict(gen_state)
        if pcdm_state is not None:
            payload["pcdm"] = pcdm_state.to_dict()
        return payload

    def _restore_state(self, raw_state: ModuleState) -> tuple[_State, PcdmState | None]:
        if self._pcdm is None:
            return _State.restore(raw_state, expected_model_id=MODEL_ID), None
        data = dict(raw_state)
        if "pcdm" not in data:
            raise ValueError("full EPS state requires pcdm section")
        raw_pcdm = data.pop("pcdm")
        if not isinstance(raw_pcdm, Mapping):
            raise TypeError("pcdm state must be a mapping")
        gen_state = _State.restore(data, expected_model_id=EPS_FULL_MODEL_ID)
        pcdm_state = PcdmState.from_dict(raw_pcdm, set(self._pcdm.rail_ids))
        return gen_state, pcdm_state

    def initialize(
        self,
        config: ModuleConfig,
        rng: RandomStreams,
        initial_state: ModuleState | None = None,
    ) -> ModuleSnapshot:
        if (config.module_id, config.schema_version) != ("EPS", SCHEMA_VERSION):
            raise ValueError("EPS requires its declared module and schema")
        if config.noise_config or config.power_ports:
            raise ValueError("EPS requires internal loads and no noise_config")
        if config.model_id == MODEL_ID:
            if config.telemetry_units != TELEMETRY_UNITS:
                raise ValueError(
                    "EPS requires its reference telemetry schema and internal loads"
                )
            if config.parameters.keys() != {"rail_voltages_v", "notebook_pointing"}:
                raise ValueError("invalid EPS parameters")
            rails, pointing = (
                config.parameters["rail_voltages_v"],
                config.parameters["notebook_pointing"],
            )
            if not isinstance(rails, Mapping) or type(pointing) is not bool:
                raise ValueError("invalid EPS rail or pointing parameters")
            if (
                config.parameter_sources["rail_voltages_v"].unit != "V"
                or config.parameter_sources["notebook_pointing"].unit != "1"
            ):
                raise ValueError("invalid EPS parameter units")
            required = (
                {"eclipse"} if pointing else {"eclipse", "sun_direction_gcrf_unit"}
            )
            if not required.issubset(config.required_environment_fields):
                raise ValueError(
                    "EPS configuration must declare its required environment fields"
                )
            self._rails: IdealPowerSupply | None = IdealPowerSupply(rails)
            self._pcdm = None
            self._model_id = MODEL_ID
            self._notebook_pointing = pointing
            state = _initial_state(config, rng, model_id=MODEL_ID)
            pcdm_state: PcdmState | None = None
            if initial_state is not None:
                state, pcdm_state = self._restore_state(initial_state)
        elif config.model_id == EPS_FULL_MODEL_ID:
            if config.telemetry_units != EPS_FULL_TELEMETRY_UNITS:
                raise ValueError("full EPS requires EPS_FULL_TELEMETRY_UNITS")
            expected_keys = {
                "rails",
                "notebook_pointing",
                "pwr_fault_retry_period_s",
                "mode_thresholds",
            }
            if config.parameters.keys() != expected_keys:
                raise ValueError("invalid full EPS parameters")
            raw_rails = config.parameters["rails"]
            pointing = config.parameters["notebook_pointing"]
            retry_s = config.parameters["pwr_fault_retry_period_s"]
            raw_modes = config.parameters["mode_thresholds"]
            if not isinstance(raw_rails, (tuple, list)) or not raw_rails:
                raise ValueError("full EPS requires a non-empty sequence of rails")
            if type(pointing) is not bool:
                raise ValueError("notebook_pointing must be a boolean")
            require_int(cast(int, retry_s), "pwr_fault_retry_period_s", minimum=0)
            rail_specs = tuple(
                rail_spec_from_dict(cast(Mapping[str, object], item))
                for item in raw_rails
            )
            mode_thresholds = (
                None
                if raw_modes is None
                else mode_thresholds_from_dict(cast(Mapping[str, object], raw_modes))
            )
            if (
                config.parameter_sources["notebook_pointing"].unit != "1"
                or config.parameter_sources["pwr_fault_retry_period_s"].unit != "s"
            ):
                raise ValueError("invalid full EPS parameter units")
            required = (
                {"eclipse"} if pointing else {"eclipse", "sun_direction_gcrf_unit"}
            )
            if not required.issubset(config.required_environment_fields):
                raise ValueError(
                    "EPS configuration must declare its required environment fields"
                )
            self._rails = None
            self._pcdm = PcdmController(
                rail_specs,
                pwr_fault_retry_period_s=cast(int, retry_s),
                mode_thresholds=mode_thresholds,
            )
            self._model_id = EPS_FULL_MODEL_ID
            self._notebook_pointing = pointing
            state = _initial_state(config, rng, model_id=EPS_FULL_MODEL_ID)
            pcdm_state = self._pcdm.initial_state()
            if initial_state is not None:
                state, pcdm_state = self._restore_state(initial_state)
        else:
            raise ValueError(f"unsupported EPS model_id: {config.model_id}")

        self._rng = rng
        self._initial = ModuleSnapshot(
            "EPS",
            0,
            self._serialize_state(state, pcdm_state),
            _ports(0, 0, state, True, {}),
            rng.get_state(),
        )
        return self.reset()

    def get_state(self) -> ModuleSnapshot:
        if self._snapshot is None:
            raise RuntimeError("initialize EPS before use")
        return self._snapshot

    def reset(
        self, initial_state: ModuleSnapshot | ModuleState | None = None
    ) -> ModuleSnapshot:
        if not hasattr(self, "_initial"):
            raise RuntimeError("initialize EPS before use")
        if initial_state is None:
            saved = self._initial
        elif isinstance(initial_state, ModuleSnapshot):
            saved = initial_state
        else:
            state, pcdm_state = self._restore_state(initial_state)
            saved = replace(
                self._initial,
                state=self._serialize_state(state, pcdm_state),
                next_ports=_ports(0, 0, state, True, {}),
            )
        if saved.module_id != "EPS" or saved.schema_version != SCHEMA_VERSION:
            raise ValueError("incompatible EPS snapshot")
        restored, restored_pcdm = self._restore_state(saved.state)
        self._rng.set_state(saved.rng_state)
        self._state = restored
        self._pcdm_state = restored_pcdm
        self._snapshot, self._frame, self._pending = saved, None, None
        return saved

    def _check(self, context: StepContext, faults: FaultContext) -> None:
        if self.get_state().state_t_s != context.t_s or (
            faults.module_id,
            faults.t_s,
        ) != ("EPS", context.t_s):
            raise ValueError(
                "EPS requires its committed second and matching fault frame"
            )

    def estimate_power(
        self, context: StepContext, inputs: ModuleInputs, faults: FaultContext
    ) -> tuple[LoadRequest, ...]:
        self._check(context, faults)
        # Both boards and the heater are upstream of the rail boundary.
        return ()

    def resolve_power(
        self,
        context: StepContext,
        attitude_truth_at_k: AttitudeTruth | None,
        requests: tuple[LoadRequest, ...],
        commands: tuple[Command, ...],
        subsystem_health: Mapping[str, HealthReport],
        faults: FaultContext,
    ) -> PowerGrantSet:
        self._check(context, faults)
        state, k = self._state, context.t_s
        point_accuracy = _pointing(
            context, attitude_truth_at_k, self._notebook_pointing, state
        )
        # Indexed draws make repeated plans pure with respect to all three streams.
        rng = Random(stable_seed(state.sample_seed, "boards", str(k)))
        SP_sensors = tuple(
            state.AOM_SP_T_Now + rng.randint(-100, 100) / 100 for _ in range(12)
        )
        array = _generation(SP_sensors, point_accuracy, faults)
        bmm = _bmm(state, faults)
        cells = _cell_limits(state, k, bmm.off)
        isHeat = not bmm.off and (
            state.Cell_Temp <= Heater_On_Thres
            or (state.isHeat and state.Cell_Temp < Heater_Off_Thres)
        )
        raw = {name: rng.randint(*bounds) for name, bounds in channel_ranges.items()}
        raw["EPS_BMM_I_PS_12V_HEATER"] = rng.randint(*heater_ranges[isHeat])
        AOM_Power, BMM_Power = _internal_power(raw, rng)
        eff_charge = rng.randint(EPS_ChargeDis_min, EPS_ChargeDis_max) / 100
        eff_discharge = rng.randint(EPS_ChargeDis_min, EPS_ChargeDis_max) / 100
        budget = (array.Power_Gen + cells.max_discharge_w) * eff_discharge

        pcdm_frame: PcdmFrame | None = None
        if self._pcdm is None:
            internal = AOM_Power + (0 if bmm.off else BMM_Power)
            powered = not bmm.off and budget >= internal
            assert self._rails is not None
            # The generation/storage boundary supplies configured rails as a group.
            # The distribution model owns switching and load-priority policies.
            rails = self._rails.resolve_power(
                context,
                attitude_truth_at_k,
                requests,
                commands,
                subsystem_health,
                faults,
            )
            requested = sum(grant.power_limit_w for grant in rails.grants.values())
            grants = rails.grants
            reason = "eps_reference"
            if not powered or requested > budget - internal:
                reason = "bmm_off" if bmm.off else "insufficient_energy"
                grants = {
                    key: replace(
                        grant,
                        enabled=False,
                        voltage_v=0,
                        power_limit_w=0,
                        reason=reason,
                    )
                    for key, grant in grants.items()
                }
            plan = PowerGrantSet(k, grants, array.Power_Gen, internal, reason)
        else:
            assert self._pcdm_state is not None
            pcdm_w, raw_3v3 = self._pcdm.internal_power_and_raw(state.sample_seed, k)
            internal = AOM_Power + (0.0 if bmm.off else (BMM_Power + pcdm_w))
            powered = not bmm.off and budget >= internal
            available_external_w = max(0.0, budget - internal) if powered else 0.0
            pack_voltage_v = sum(state.Batt_V_now) / 1000.0
            pcdm_frame = self._pcdm.plan(
                k=k,
                state=self._pcdm_state,
                sample_seed=state.sample_seed,
                requests=requests,
                commands=commands,
                faults=faults,
                bus_powered=powered,
                bmm_off=bmm.off,
                pack_voltage_v=pack_voltage_v,
                available_external_w=available_external_w,
                generation_power_w=array.Power_Gen,
                total_internal_power_w=internal,
                pcdm_internal_w=pcdm_w,
                raw_3v3=raw_3v3,
            )
            plan = pcdm_frame.plan

        self._frame = _Frame(
            plan,
            array,
            bmm,
            cells,
            raw,
            SP_sensors,
            isHeat and powered,
            powered,
            eff_discharge,
            eff_charge,
            min(internal, budget),
            pcdm_frame=pcdm_frame,
        )
        return plan

    def step(
        self, context: StepContext, inputs: ModuleInputs, faults: FaultContext
    ) -> StepResult:
        self._check(context, faults)
        frame = self._frame
        if (
            not isinstance(inputs, EpsInputs)
            or frame is None
            or inputs.power_plan is not frame.plan
        ):
            raise ValueError("EPS settlement requires the current resolved plan")
        k, state = context.t_s, self._state
        load_w = sum(draw.interval_mean_power_w for draw in inputs.actual_power_draws)
        ledger = _settle(frame, state, load_w)
        telemetry = _reports(
            context, state, frame, ledger["interval_mean_pack_power_w"], load_w, faults
        )
        telemetry.update(ledger)
        next_state = _advance(state, frame, ledger, k)
        quality = {
            key: Quality.UNSUPPORTED if value is None else Quality.VALID
            for key, value in telemetry.items()
        }
        bmm = frame.bmm
        if not frame.powered:
            for name, value in telemetry.items():
                if value is None:
                    continue
                if bmm.off and name in shutdown_ranges:
                    quality[name] = Quality.DEGRADED
                elif name.startswith("EPS_BMM_") or (
                    frame.internal_w == 0 and name.startswith("EPS_AOM_")
                ):
                    quality[name] = Quality.INVALID

        events: list[Event] = []
        detected_list: list[str] = (
            [bmm.fault_id] if bmm.temperature > 80 and bmm.fault_id else []
        )
        effects: tuple[FaultEffect, ...] = frame.array.effects + bmm.effects
        next_pcdm_state: PcdmState | None = None
        power_cycle_port: PortMessage | None = None

        if self._pcdm is None:
            events.extend(
                Event(
                    f"EPS:{k}:reject:{i}",
                    k,
                    "EPS",
                    "BMM",
                    "command_rejected",
                    "WARNING",
                    {"command_id": cmd.command_id, "reason": "unsupported_command"},
                )
                for i, cmd in enumerate(inputs.commands)
            )
        else:
            assert self._pcdm_state is not None and frame.pcdm_frame is not None
            actual_draws_by_load = {
                draw.load_id: draw.interval_mean_power_w
                for draw in inputs.actual_power_draws
            }
            bmm_unreg_mv = float(cast(int, telemetry["EPS_BMM_V_PS_UNREG"]))
            pcdm_result = self._pcdm.settle_and_advance(
                frame=frame.pcdm_frame,
                state=self._pcdm_state,
                sample_seed=state.sample_seed,
                disturbance_seed=state.disturbance_seed,
                bmm_unreg_mv=bmm_unreg_mv,
                delivered_load_w=load_w,
                total_spacecraft_w=load_w + frame.internal_w,
                bus_powered=frame.powered,
                actual_draws_by_load=actual_draws_by_load,
                faults=faults,
            )
            telemetry.update(pcdm_result.telemetry)
            quality.update(pcdm_result.quality)
            events.extend(pcdm_result.events)
            for fid in pcdm_result.detected_fault_ids:
                if fid not in detected_list:
                    detected_list.append(fid)
            effects = effects + pcdm_result.effects
            next_pcdm_state = pcdm_result.next_state
            power_cycle_port = pcdm_result.power_cycle_port

        if bmm.reset and bmm.fault_id:
            events.append(
                Event(
                    f"EPS:{k}:reset",
                    k,
                    "EPS",
                    "BMM",
                    "bmm_reset",
                    "INFO",
                    cause_fault_ids=(bmm.fault_id,),
                )
            )
        result = StepResult(
            "EPS",
            k,
            k + 1,
            telemetry,
            quality,
            self._serialize_state(next_state, next_pcdm_state),
            _ports(
                k,
                k + 1,
                next_state,
                frame.powered,
                telemetry,
                power_cycle_port=power_cycle_port,
            ),
            events=tuple(events),
            fault_effects=effects,
            detected_fault_ids=tuple(detected_list),
        )
        self._pending = result, next_state, next_pcdm_state
        return result

    def commit(self, result: StepResult) -> ModuleSnapshot:
        if self._pending is None or self._pending[0] is not result:
            raise ValueError("EPS commit requires the exact staged result, once")
        snapshot = ModuleSnapshot(
            "EPS",
            result.state_t_s,
            result.next_state,
            result.next_ports,
            self.get_state().rng_state,
        )
        self._state = self._pending[1]
        self._pcdm_state = self._pending[2]
        self._snapshot, self._pending, self._frame = snapshot, None, None
        return snapshot
