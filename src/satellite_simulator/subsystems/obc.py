"""On-Board Computer (OBC) subsystem model including GNSS receiver and antenna."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
from random import Random
from types import MappingProxyType
from typing import cast

import numpy as np

from ..faults import (
    EffectDomain,
    FaultContext,
    FaultDefinition,
    FaultEffect,
    FaultManager,
    Hook,
    Payload,
)
from ..interfaces import (
    SCHEMA_VERSION,
    Command,
    Event,
    Frame,
    HealthReport,
    LoadRequest,
    ModuleConfig,
    ModuleInputs,
    ModuleSnapshot,
    ModuleState,
    NavigationSample,
    Packet,
    PacketReceipt,
    PortMessage,
    PowerDraw,
    PowerGrant,
    PublicPort,
    Quality,
    RandomStreams,
    StepContext,
    StepResult,
    Vector,
    freeze,
    require_int,
    require_number,
    vector,
)

OBC_MODEL_ID = "obc-lumelite-1hz-v1"
OBC_POWER_PORTS: tuple[str, ...] = ("OBC.12V",)
_GPS_EPOCH_UTC = datetime(1980, 1, 6, tzinfo=UTC)
_GPS_WEEK_MS = 604_800_000
_DISPATCH_TARGETS = ("COMM", "ADCS", "EPS")
_FRAME_ENV_FIELDS = {
    Frame.GCRF: ("position_gcrf_m", "velocity_gcrf_m_s"),
    Frame.TEME: ("position_teme_m", "velocity_teme_m_s"),
    Frame.ITRF: ("position_itrf_m", "velocity_itrf_m_s"),
}

OBC_TELEMETRY_UNITS: Mapping[str, str] = MappingProxyType(
    {
        "operating_state": "state",
        "responsive": "bool",
        "active_mcu": "id",
        "standby_dsp_operational": "bool",
        "enter_leop": "bool",
        "uptime_s": "s",
        "session_uptime_s": "s",
        "heartbeat_counter": "count",
        "reset_count": "count",
        "watchdog_reset_count": "count",
        "clock_offset_s": "s",
        "obc_utc_time_unix_s": "s",
        "sdc1_voltage_v": "V",
        "sdc2_voltage_v": "V",
        "frtc_voltage_v": "V",
        "spifl_voltage_v": "V",
        "gnss_powered": "bool",
        "gnss_pos_valid": "bool",
        "gnss_lock_state": "state",
        "gnss_voltage_v": "V",
        "gnss_current_a": "A",
        "gnss_antenna_voltage_v": "V",
        "gnss_gps_time_unix_s": "s",
        "gnss_gps_week": "week",
        "gnss_gps_tow_ms": "ms",
        "gnss_position_m": "m",
        "gnss_velocity_m_s": "m/s",
        "gnss_frame": "frame",
        "command_queue_depth": "count",
        "commands_executed_count": "count",
        "commands_dispatched_count": "count",
        "commands_rejected_count": "count",
        "downlink_packets_generated_count": "count",
        "downlink_packets_acked_count": "count",
        "peer_unresponsive_count": "count",
        "interval_mean_power_w": "W",
        "interval_mean_current_a": "A",
    }
)

OBC_REQUIRED_PARAMETERS: frozenset[str] = frozenset(
    {
        "rail_id",
        "min_operating_voltage_v",
        "power_priority",
        "buck_efficiency_min",
        "buck_efficiency_max",
        "dsp_voltage_v",
        "dsp_active_current_min_a",
        "dsp_active_current_max_a",
        "dsp_idle_current_min_a",
        "dsp_idle_current_max_a",
        "peripheral_current_a",
        "sdc1_voltage_min_v",
        "sdc1_voltage_max_v",
        "sdc2_voltage_min_v",
        "sdc2_voltage_max_v",
        "frtc_voltage_min_v",
        "frtc_voltage_max_v",
        "spifl_voltage_min_v",
        "spifl_voltage_max_v",
        "gnss_voltage_min_v",
        "gnss_voltage_max_v",
        "gnss_current_min_a",
        "gnss_current_max_a",
        "gnss_antenna_voltage_min_v",
        "gnss_antenna_voltage_max_v",
        "gnss_antenna_current_a",
        "gnss_fault_voltage_max_v",
        "gnss_fault_current_max_a",
        "gnss_frame",
        "gnss_utc_leap_seconds",
        "gnss_position_noise_std_m",
        "gnss_velocity_noise_std_m_s",
        "gnss_loss_output_mode",
        "clock_drift_ppm",
        "clock_jitter_s",
        "time_sync_interval_s",
        "mcu_switch_retry_s",
        "watchdog_timeout_s",
        "hk_packet_interval_s",
        "hk_packet_size_bytes",
    }
)

_FROZEN_TELEMETRY_KEYS = tuple(
    key
    for key in OBC_TELEMETRY_UNITS
    if key
    not in (
        "operating_state",
        "responsive",
        "interval_mean_power_w",
        "interval_mean_current_a",
    )
)
_OBC_STATE_KEYS: frozenset[str] = frozenset(
    {
        "active_mcu",
        "gnss_powered",
        "enter_leop",
        "clock_offset_s",
        "uptime_s",
        "session_uptime_s",
        "heartbeat_counter",
        "reset_count",
        "watchdog_reset_count",
        "watchdog_timer_s",
        "was_unpowered",
        "original_mcu_before_fault",
        "mcu_switch_elapsed_s",
        "scheduled_commands",
        "processed_command_ids",
        "commands_executed_count",
        "commands_dispatched_count",
        "commands_rejected_count",
        "downlink_packets_generated_count",
        "downlink_packets_acked_count",
        "last_valid_navigation",
        "last_responsive_telemetry",
    }
)


@dataclass(frozen=True, slots=True)
class _ObcParams:
    load_id: str
    rail_id: str
    min_operating_voltage_v: float
    power_priority: int
    buck_efficiency_min: float
    buck_efficiency_max: float
    dsp_voltage_v: float
    dsp_active_current_min_a: float
    dsp_active_current_max_a: float
    dsp_idle_current_min_a: float
    dsp_idle_current_max_a: float
    peripheral_current_a: float
    sdc1_voltage_min_v: float
    sdc1_voltage_max_v: float
    sdc2_voltage_min_v: float
    sdc2_voltage_max_v: float
    frtc_voltage_min_v: float
    frtc_voltage_max_v: float
    spifl_voltage_min_v: float
    spifl_voltage_max_v: float
    gnss_voltage_min_v: float
    gnss_voltage_max_v: float
    gnss_current_min_a: float
    gnss_current_max_a: float
    gnss_antenna_voltage_min_v: float
    gnss_antenna_voltage_max_v: float
    gnss_antenna_current_a: float
    gnss_fault_voltage_max_v: float
    gnss_fault_current_max_a: float
    gnss_frame: Frame
    gnss_utc_leap_seconds: int
    gnss_position_noise_std_m: float
    gnss_velocity_noise_std_m_s: float
    gnss_loss_output_mode: str
    clock_drift_ppm: float
    clock_jitter_s: float
    time_sync_interval_s: int
    mcu_switch_retry_s: int
    watchdog_timeout_s: int
    hk_packet_interval_s: int
    hk_packet_size_bytes: int


@dataclass(frozen=True, slots=True)
class _PendingStep:
    result: StepResult
    rng_state: Mapping[str, tuple]


def _require_range(
    low: float,
    high: float,
    low_name: str,
    high_name: str,
    *,
    minimum: float = 0.0,
    maximum: float | None = None,
) -> tuple[float, float]:
    require_number(low, low_name, minimum=minimum)
    require_number(high, high_name, minimum=minimum)
    if low > high:
        raise ValueError(f"{low_name} must be <= {high_name}")
    if maximum is not None and high > maximum:
        raise ValueError(f"{high_name} must be <= {maximum}")
    return float(low), float(high)


def _float_param(params: Mapping[str, object], key: str) -> float:
    value = cast(float, params[key])
    require_number(value, key)
    return float(value)


def _int_param(
    params: Mapping[str, object], key: str, *, minimum: int | None = None
) -> int:
    value = cast(int, params[key])
    require_int(value, key, minimum=minimum)
    return value


def _bool_value(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be Boolean")
    return value


def _parse_params(config: ModuleConfig) -> _ObcParams:
    if config.module_id != "OBC":
        raise ValueError("ObcModel requires module_id='OBC'")
    if config.model_id != OBC_MODEL_ID:
        raise ValueError(f"ObcModel requires model_id={OBC_MODEL_ID!r}")
    if config.schema_version != SCHEMA_VERSION:
        raise ValueError(f"ObcModel requires schema_version={SCHEMA_VERSION!r}")
    if set(config.power_ports) != set(OBC_POWER_PORTS):
        raise ValueError(f"ObcModel requires power_ports={OBC_POWER_PORTS!r}")
    if config.noise_config:
        raise ValueError("ObcModel does not accept a separate noise_config")
    params = config.parameters
    missing = sorted(OBC_REQUIRED_PARAMETERS - params.keys())
    if missing:
        raise ValueError(f"OBC configuration is missing parameters: {missing}")
    unknown = sorted(params.keys() - OBC_REQUIRED_PARAMETERS)
    if unknown:
        raise ValueError(f"OBC configuration has unknown parameters: {unknown}")

    rail_id = params["rail_id"]
    if not isinstance(rail_id, str) or not rail_id:
        raise ValueError("rail_id must be a nonempty string")

    min_v = _float_param(params, "min_operating_voltage_v")
    if min_v <= 0:
        raise ValueError("min_operating_voltage_v must be positive")
    priority = _int_param(params, "power_priority")

    buck_min, buck_max = _require_range(
        _float_param(params, "buck_efficiency_min"),
        _float_param(params, "buck_efficiency_max"),
        "buck_efficiency_min",
        "buck_efficiency_max",
        minimum=0.0,
        maximum=1.0,
    )
    if buck_min <= 0:
        raise ValueError("buck_efficiency_min must be positive")

    dsp_v = _float_param(params, "dsp_voltage_v")
    if dsp_v <= 0:
        raise ValueError("dsp_voltage_v must be positive")
    dsp_op_min, dsp_op_max = _require_range(
        _float_param(params, "dsp_active_current_min_a"),
        _float_param(params, "dsp_active_current_max_a"),
        "dsp_active_current_min_a",
        "dsp_active_current_max_a",
    )
    dsp_idle_min, dsp_idle_max = _require_range(
        _float_param(params, "dsp_idle_current_min_a"),
        _float_param(params, "dsp_idle_current_max_a"),
        "dsp_idle_current_min_a",
        "dsp_idle_current_max_a",
    )
    peripheral_i = _float_param(params, "peripheral_current_a")
    require_number(peripheral_i, "peripheral_current_a", minimum=0.0)

    sdc1_min, sdc1_max = _require_range(
        _float_param(params, "sdc1_voltage_min_v"),
        _float_param(params, "sdc1_voltage_max_v"),
        "sdc1_voltage_min_v",
        "sdc1_voltage_max_v",
    )
    sdc2_min, sdc2_max = _require_range(
        _float_param(params, "sdc2_voltage_min_v"),
        _float_param(params, "sdc2_voltage_max_v"),
        "sdc2_voltage_min_v",
        "sdc2_voltage_max_v",
    )
    frtc_min, frtc_max = _require_range(
        _float_param(params, "frtc_voltage_min_v"),
        _float_param(params, "frtc_voltage_max_v"),
        "frtc_voltage_min_v",
        "frtc_voltage_max_v",
    )
    spifl_min, spifl_max = _require_range(
        _float_param(params, "spifl_voltage_min_v"),
        _float_param(params, "spifl_voltage_max_v"),
        "spifl_voltage_min_v",
        "spifl_voltage_max_v",
    )
    gnss_v_min, gnss_v_max = _require_range(
        _float_param(params, "gnss_voltage_min_v"),
        _float_param(params, "gnss_voltage_max_v"),
        "gnss_voltage_min_v",
        "gnss_voltage_max_v",
    )
    gnss_i_min, gnss_i_max = _require_range(
        _float_param(params, "gnss_current_min_a"),
        _float_param(params, "gnss_current_max_a"),
        "gnss_current_min_a",
        "gnss_current_max_a",
    )
    ant_v_min, ant_v_max = _require_range(
        _float_param(params, "gnss_antenna_voltage_min_v"),
        _float_param(params, "gnss_antenna_voltage_max_v"),
        "gnss_antenna_voltage_min_v",
        "gnss_antenna_voltage_max_v",
    )
    ant_i = _float_param(params, "gnss_antenna_current_a")
    require_number(ant_i, "gnss_antenna_current_a", minimum=0.0)
    fault_v_max = _float_param(params, "gnss_fault_voltage_max_v")
    require_number(fault_v_max, "gnss_fault_voltage_max_v", minimum=0.0)
    fault_i_max = _float_param(params, "gnss_fault_current_max_a")
    require_number(fault_i_max, "gnss_fault_current_max_a", minimum=0.0)

    raw_frame = params["gnss_frame"]
    if not isinstance(raw_frame, str):
        raise TypeError("gnss_frame must be a Frame string")
    gnss_frame = Frame(raw_frame)
    required_env = set(_FRAME_ENV_FIELDS[gnss_frame])
    if not required_env <= set(config.required_environment_fields):
        raise ValueError(
            f"OBC required_environment_fields must include {sorted(required_env)}"
        )

    if config.telemetry_units and dict(config.telemetry_units) != dict(
        OBC_TELEMETRY_UNITS
    ):
        raise ValueError(
            "OBC telemetry_units must match OBC_TELEMETRY_UNITS when supplied"
        )

    leap_s = _int_param(params, "gnss_utc_leap_seconds", minimum=0)
    pos_noise = _float_param(params, "gnss_position_noise_std_m")
    require_number(pos_noise, "gnss_position_noise_std_m", minimum=0.0)
    vel_noise = _float_param(params, "gnss_velocity_noise_std_m_s")
    require_number(vel_noise, "gnss_velocity_noise_std_m_s", minimum=0.0)
    loss_mode = params["gnss_loss_output_mode"]
    if loss_mode not in ("stale", "invalid"):
        raise ValueError("gnss_loss_output_mode must be 'stale' or 'invalid'")

    clock_drift = _float_param(params, "clock_drift_ppm")
    clock_jitter = _float_param(params, "clock_jitter_s")
    require_number(clock_jitter, "clock_jitter_s", minimum=0.0)
    time_sync_interval = _int_param(params, "time_sync_interval_s", minimum=0)
    mcu_switch_retry = _int_param(params, "mcu_switch_retry_s", minimum=1)
    watchdog_timeout = _int_param(params, "watchdog_timeout_s", minimum=0)
    hk_interval = _int_param(params, "hk_packet_interval_s", minimum=0)
    hk_size = _int_param(params, "hk_packet_size_bytes", minimum=1)

    return _ObcParams(
        load_id=config.power_ports[0],
        rail_id=rail_id,
        min_operating_voltage_v=min_v,
        power_priority=priority,
        buck_efficiency_min=buck_min,
        buck_efficiency_max=buck_max,
        dsp_voltage_v=dsp_v,
        dsp_active_current_min_a=dsp_op_min,
        dsp_active_current_max_a=dsp_op_max,
        dsp_idle_current_min_a=dsp_idle_min,
        dsp_idle_current_max_a=dsp_idle_max,
        peripheral_current_a=peripheral_i,
        sdc1_voltage_min_v=sdc1_min,
        sdc1_voltage_max_v=sdc1_max,
        sdc2_voltage_min_v=sdc2_min,
        sdc2_voltage_max_v=sdc2_max,
        frtc_voltage_min_v=frtc_min,
        frtc_voltage_max_v=frtc_max,
        spifl_voltage_min_v=spifl_min,
        spifl_voltage_max_v=spifl_max,
        gnss_voltage_min_v=gnss_v_min,
        gnss_voltage_max_v=gnss_v_max,
        gnss_current_min_a=gnss_i_min,
        gnss_current_max_a=gnss_i_max,
        gnss_antenna_voltage_min_v=ant_v_min,
        gnss_antenna_voltage_max_v=ant_v_max,
        gnss_antenna_current_a=ant_i,
        gnss_fault_voltage_max_v=fault_v_max,
        gnss_fault_current_max_a=fault_i_max,
        gnss_frame=gnss_frame,
        gnss_utc_leap_seconds=leap_s,
        gnss_position_noise_std_m=pos_noise,
        gnss_velocity_noise_std_m_s=vel_noise,
        gnss_loss_output_mode=loss_mode,
        clock_drift_ppm=clock_drift,
        clock_jitter_s=clock_jitter,
        time_sync_interval_s=time_sync_interval,
        mcu_switch_retry_s=mcu_switch_retry,
        watchdog_timeout_s=watchdog_timeout,
        hk_packet_interval_s=hk_interval,
        hk_packet_size_bytes=hk_size,
    )


def _gps_week_and_tow_ms(timestamp_utc: datetime, leap_seconds: int) -> tuple[int, int]:
    delta = timestamp_utc - _GPS_EPOCH_UTC
    elapsed_ms = (
        delta.days * 86_400_000
        + delta.seconds * 1_000
        + delta.microseconds // 1_000
        + leap_seconds * 1_000
    )
    if elapsed_ms < 0:
        raise ValueError("timestamp_utc precedes GPS epoch")
    week, tow_ms = divmod(elapsed_ms, _GPS_WEEK_MS)
    return int(week), int(tow_ms)


def _sample_uniform(rng: Random, low: float, high: float) -> float:
    return low if low == high else rng.uniform(low, high)


def _add_vector_noise(rng: Random, base: Vector, std: float) -> Vector:
    if std == 0.0:
        return base
    noise = np.array([rng.gauss(0.0, std) for _ in range(3)], dtype=np.float64)
    return vector(base + noise, "gnss_noisy_vector")


def _extract_uplink_commands(inputs: ModuleInputs) -> tuple[Command, ...]:
    port = inputs.previous_ports.get("COMM", {}).get("uplink_commands")
    if isinstance(port, PortMessage) and port.valid:
        if not isinstance(port.payload, tuple):
            raise ValueError("COMM.uplink_commands requires a tuple of Command")
        if any(not isinstance(item, Command) for item in port.payload):
            raise TypeError("COMM.uplink_commands requires Command values")
        return port.payload
    return ()


def _extract_downlink_receipts(inputs: ModuleInputs) -> tuple[PacketReceipt, ...]:
    port = inputs.previous_ports.get("COMM", {}).get("downlink_receipts")
    if isinstance(port, PortMessage) and port.valid:
        if not isinstance(port.payload, tuple):
            raise ValueError("COMM.downlink_receipts requires a tuple of PacketReceipt")
        if any(not isinstance(item, PacketReceipt) for item in port.payload):
            raise TypeError("COMM.downlink_receipts requires PacketReceipt values")
        return port.payload
    return ()


def _peer_health_summary(
    inputs: ModuleInputs,
) -> tuple[dict[str, dict[str, object]], int]:
    summary: dict[str, dict[str, object]] = {}
    unresponsive = 0
    for peer, ports in inputs.previous_ports.items():
        report = ports.get("health")
        if isinstance(report, HealthReport):
            summary[peer] = {
                "responsive": report.responsive,
                "operating_state": report.operating_state,
                "heartbeat_counter": report.heartbeat_counter,
                "reset_count": report.reset_count,
                "sample_t_s": report.sample_t_s,
                "quality": str(report.quality),
            }
            if not report.responsive:
                unresponsive += 1
    return summary, unresponsive


def _build_initial_state(
    initial_conditions: Mapping[str, object],
    override: ModuleState | None,
) -> dict[str, object]:
    if not initial_conditions.keys() <= _OBC_STATE_KEYS:
        raise ValueError("unsupported OBC initial condition")
    if override is not None and not override.keys() <= _OBC_STATE_KEYS:
        raise ValueError("unsupported OBC initial state")
    source: Mapping[str, object] = (
        override if override is not None else initial_conditions
    )
    active_mcu = _int_param({"active_mcu": source.get("active_mcu", 1)}, "active_mcu")
    if active_mcu not in (1, 2):
        raise ValueError("active_mcu must be 1 or 2")
    gnss_powered = _bool_value(source.get("gnss_powered", True), "gnss_powered")
    enter_leop = _bool_value(source.get("enter_leop", False), "enter_leop")
    clock_offset_s = _float_param(
        {"clock_offset_s": source.get("clock_offset_s", 0.0)}, "clock_offset_s"
    )
    uptime_s = _int_param(
        {"uptime_s": source.get("uptime_s", 0)}, "uptime_s", minimum=0
    )
    session_uptime_s = _int_param(
        {"session_uptime_s": source.get("session_uptime_s", 0)},
        "session_uptime_s",
        minimum=0,
    )
    heartbeat_counter = _int_param(
        {"heartbeat_counter": source.get("heartbeat_counter", 0)},
        "heartbeat_counter",
        minimum=0,
    )
    reset_count = _int_param(
        {"reset_count": source.get("reset_count", 0)}, "reset_count", minimum=0
    )
    watchdog_reset_count = _int_param(
        {"watchdog_reset_count": source.get("watchdog_reset_count", 0)},
        "watchdog_reset_count",
        minimum=0,
    )
    raw_orig_mcu = source.get("original_mcu_before_fault")
    if raw_orig_mcu is not None and (
        type(raw_orig_mcu) is not int or raw_orig_mcu not in (1, 2)
    ):
        raise ValueError("original_mcu_before_fault must be None, 1, or 2")
    raw_sched = source.get("scheduled_commands", ())
    if (
        isinstance(raw_sched, (str, bytes))
        or not isinstance(raw_sched, Sequence)
        or any(not isinstance(item, Command) for item in raw_sched)
    ):
        raise ValueError("scheduled_commands must be a sequence of Command")
    raw_proc = source.get("processed_command_ids", ())
    if (
        isinstance(raw_proc, (str, bytes))
        or not isinstance(raw_proc, Sequence)
        or any(not isinstance(item, str) or not item for item in raw_proc)
    ):
        raise ValueError("processed_command_ids must be a sequence of nonempty strings")
    last_valid_nav = source.get("last_valid_navigation")
    if last_valid_nav is not None and not isinstance(last_valid_nav, Mapping):
        raise ValueError("last_valid_navigation must be a mapping or None")
    last_resp_telem = source.get("last_responsive_telemetry")
    if last_resp_telem is not None and not isinstance(last_resp_telem, Mapping):
        raise ValueError("last_responsive_telemetry must be a mapping or None")
    return {
        "active_mcu": active_mcu,
        "gnss_powered": gnss_powered,
        "enter_leop": enter_leop,
        "clock_offset_s": clock_offset_s,
        "uptime_s": uptime_s,
        "session_uptime_s": session_uptime_s,
        "heartbeat_counter": heartbeat_counter,
        "reset_count": reset_count,
        "watchdog_reset_count": watchdog_reset_count,
        "watchdog_timer_s": _int_param(
            {"watchdog_timer_s": source.get("watchdog_timer_s", 0)},
            "watchdog_timer_s",
            minimum=0,
        ),
        "was_unpowered": _bool_value(
            source.get("was_unpowered", False), "was_unpowered"
        ),
        "original_mcu_before_fault": raw_orig_mcu,
        "mcu_switch_elapsed_s": _int_param(
            {"mcu_switch_elapsed_s": source.get("mcu_switch_elapsed_s", 0)},
            "mcu_switch_elapsed_s",
            minimum=0,
        ),
        "scheduled_commands": tuple(raw_sched),
        "processed_command_ids": tuple(sorted(raw_proc)),
        "commands_executed_count": _int_param(
            {"commands_executed_count": source.get("commands_executed_count", 0)},
            "commands_executed_count",
            minimum=0,
        ),
        "commands_dispatched_count": _int_param(
            {"commands_dispatched_count": source.get("commands_dispatched_count", 0)},
            "commands_dispatched_count",
            minimum=0,
        ),
        "commands_rejected_count": _int_param(
            {"commands_rejected_count": source.get("commands_rejected_count", 0)},
            "commands_rejected_count",
            minimum=0,
        ),
        "downlink_packets_generated_count": _int_param(
            {
                "downlink_packets_generated_count": source.get(
                    "downlink_packets_generated_count", 0
                )
            },
            "downlink_packets_generated_count",
            minimum=0,
        ),
        "downlink_packets_acked_count": _int_param(
            {
                "downlink_packets_acked_count": source.get(
                    "downlink_packets_acked_count", 0
                )
            },
            "downlink_packets_acked_count",
            minimum=0,
        ),
        "last_valid_navigation": last_valid_nav,
        "last_responsive_telemetry": last_resp_telem,
    }


def _initial_ports(state: Mapping[str, object], frame: Frame) -> dict[str, PublicPort]:
    return {
        "health": HealthReport(
            "OBC",
            0,
            0,
            True,
            Quality.VALID,
            "OBC",
            True,
            "NOMINAL",
            int(cast(int, state["heartbeat_counter"])),
            int(cast(int, state["reset_count"])),
        ),
        "navigation": NavigationSample(
            "OBC",
            0,
            0,
            False,
            Quality.INVALID,
            None,
            None,
            None,
            None,
            None,
            frame,
            False,
            False,
            "INITIALIZING",
        ),
        "commands_by_target": PortMessage(
            "OBC",
            0,
            0,
            True,
            Quality.VALID,
            {target: () for target in _DISPATCH_TARGETS},
        ),
        "downlink_packets": PortMessage("OBC", 0, 0, True, Quality.VALID, ()),
    }


def _stale_or_invalid_nav(
    last_nav: Mapping[str, object] | None,
    k: int,
    frame: Frame,
    lock_state: str,
    loss_mode: str,
) -> NavigationSample:
    if loss_mode == "stale" and last_nav is not None:
        return NavigationSample(
            "OBC",
            int(cast(int, last_nav["sample_t_s"])),
            k + 1,
            False,
            Quality.STALE,
            cast(datetime, last_nav["reported_time_utc"]),
            int(cast(int, last_nav["gps_week"])),
            int(cast(int, last_nav["gps_tow_ms"])),
            cast(Vector, last_nav["position_m"]),
            cast(Vector, last_nav["velocity_m_s"]),
            Frame(cast(str, last_nav["frame"])),
            False,
            False,
            lock_state,
        )
    return NavigationSample(
        "OBC",
        k,
        k + 1,
        False,
        Quality.INVALID,
        None,
        None,
        None,
        None,
        None,
        frame,
        False,
        False,
        lock_state,
    )


class ObcModel:
    """1 Hz OBC subsystem model (MCU redundancy, local clock, commands, HK, GNSS)."""

    MODEL_ID = OBC_MODEL_ID
    TELEMETRY_UNITS = OBC_TELEMETRY_UNITS
    POWER_PORTS = OBC_POWER_PORTS

    def __init__(self) -> None:
        self._config: ModuleConfig | None = None
        self._params: _ObcParams | None = None
        self._rng: RandomStreams | None = None
        self._initial: ModuleSnapshot | None = None
        self._committed: ModuleSnapshot | None = None
        self._pending: _PendingStep | None = None

    def _require_initialized(
        self,
    ) -> tuple[ModuleConfig, _ObcParams, RandomStreams, ModuleSnapshot]:
        if (
            self._config is None
            or self._params is None
            or self._rng is None
            or self._committed is None
        ):
            raise RuntimeError("ObcModel must be initialized before use")
        return self._config, self._params, self._rng, self._committed

    def initialize(
        self,
        config: ModuleConfig,
        rng: RandomStreams,
        initial_state: ModuleState | None = None,
    ) -> ModuleSnapshot:
        params = _parse_params(config)
        state = _build_initial_state(config.initial_conditions, initial_state)
        ports = _initial_ports(state, params.gnss_frame)
        snapshot = ModuleSnapshot(
            "OBC",
            0,
            state,
            ports,
            rng.get_state(),
            config.schema_version,
        )
        self._config = config
        self._params = params
        self._rng = rng
        self._initial = snapshot
        self._committed = snapshot
        self._pending = None
        return snapshot

    def get_state(self) -> ModuleSnapshot:
        return self._require_initialized()[3]

    def reset(
        self, initial_state: ModuleSnapshot | ModuleState | None = None
    ) -> ModuleSnapshot:
        config, params, rng, _ = self._require_initialized()
        assert self._initial is not None
        self._pending = None
        if initial_state is None:
            snapshot = self._initial
            rng.set_state(snapshot.rng_state)
            self._committed = snapshot
            return snapshot
        if isinstance(initial_state, ModuleSnapshot):
            if (
                initial_state.module_id != "OBC"
                or initial_state.schema_version != config.schema_version
                or initial_state.state.keys() != _OBC_STATE_KEYS
            ):
                raise ValueError("incompatible OBC snapshot")
            _build_initial_state({}, initial_state.state)
            rng.set_state(initial_state.rng_state)
            self._committed = initial_state
            return initial_state
        state = _build_initial_state(config.initial_conditions, initial_state)
        rng.set_state(self._initial.rng_state)
        snapshot = ModuleSnapshot(
            "OBC",
            0,
            state,
            _initial_ports(state, params.gnss_frame),
            rng.get_state(),
            config.schema_version,
        )
        self._committed = snapshot
        return snapshot

    @staticmethod
    def _check_context(
        context: StepContext, faults: FaultContext, committed: ModuleSnapshot
    ) -> None:
        if committed.state_t_s != context.t_s or (faults.module_id, faults.t_s) != (
            "OBC",
            context.t_s,
        ):
            raise ValueError("OBC context must match its committed second")

    def estimate_power(
        self, context: StepContext, inputs: ModuleInputs, faults: FaultContext
    ) -> Sequence[LoadRequest]:
        _, params, _, committed = self._require_initialized()
        self._check_context(context, faults, committed)
        state = committed.state
        k = context.t_s

        # Pure evaluation of MCU and GNSS fault state for worst-case budget sizing.
        mcu_app = FaultManager.apply(
            faults,
            Hook.COMPONENT_STATE,
            "MCU",
            {
                "responsive": True,
                "standby_dsp_operational": True,
                "mcu_switch_failed": False,
            },
        )
        standby_ok = mcu_app.effective_payload["standby_dsp_operational"] is True

        # Check whether GNSS is currently enabled or will be enabled by a due command.
        gnss_powered = bool(state["gnss_powered"])
        if mcu_app.effective_payload["responsive"] is True:
            incoming = (
                *cast(tuple[Command, ...], state["scheduled_commands"]),
                *inputs.commands,
                *_extract_uplink_commands(inputs),
            )
            for cmd in incoming:
                if (
                    cmd.target == "OBC"
                    and cmd.kind == "set_gnss_power"
                    and cmd.execute_at_s <= k
                    and (cmd.expires_at_s is None or k <= cmd.expires_at_s)
                    and cmd.payload.get("enabled") is True
                ):
                    gnss_powered = True

        dsp_max_i = params.dsp_active_current_max_a + (
            params.dsp_idle_current_max_a if standby_ok else 0.0
        )
        dsp_max_w = params.dsp_voltage_v * dsp_max_i
        peripheral_max_w = (
            params.sdc1_voltage_max_v
            + params.sdc2_voltage_max_v
            + params.frtc_voltage_max_v
            + params.spifl_voltage_max_v
        ) * params.peripheral_current_a
        obc_bus_max_w = (dsp_max_w + peripheral_max_w) / params.buck_efficiency_min

        gnss_max_w = 0.0
        if gnss_powered:
            rx_app = FaultManager.apply(
                faults,
                Hook.COMPONENT_STATE,
                "GNSS",
                {"receiver_operational": True},
            )
            ant_app = FaultManager.apply(
                faults,
                Hook.COMPONENT_STATE,
                "GNSS.ANT",
                {"antenna_operational": True},
            )
            rx_ok = rx_app.effective_payload["receiver_operational"] is True
            ant_ok = ant_app.effective_payload["antenna_operational"] is True
            if rx_ok:
                gnss_max_w += (
                    params.gnss_voltage_max_v * params.gnss_current_max_a
                ) / params.buck_efficiency_min
                if ant_ok:
                    gnss_max_w += (
                        params.gnss_antenna_voltage_max_v
                        * params.gnss_antenna_current_a
                    ) / params.buck_efficiency_min
            else:
                gnss_max_w += (
                    params.gnss_fault_voltage_max_v * params.gnss_fault_current_max_a
                ) / params.buck_efficiency_min

        requested_w = obc_bus_max_w + gnss_max_w
        return (
            LoadRequest(
                params.load_id,
                "OBC",
                params.rail_id,
                requested_w,
                params.min_operating_voltage_v,
                params.power_priority,
            ),
        )

    def step(
        self, context: StepContext, inputs: ModuleInputs, faults: FaultContext
    ) -> StepResult:
        _, params, rng, committed = self._require_initialized()
        self._check_context(context, faults, committed)
        if self._pending is not None:
            raise RuntimeError("ObcModel cannot step again before commit or reset")

        if set(inputs.power_grants) != {params.load_id}:
            raise ValueError(f"OBC requires exactly power grant {params.load_id!r}")
        grant = inputs.power_grants[params.load_id]
        if grant.load_id != params.load_id or grant.rail_id != params.rail_id:
            raise ValueError(f"{params.load_id}: wrong power load or rail")

        prior_rng_state = rng.get_state()
        try:
            result = self._compute_step(context, inputs, faults, grant, params, rng)
            staged_rng_state = rng.get_state()
        finally:
            rng.set_state(prior_rng_state)

        self._pending = _PendingStep(result=result, rng_state=staged_rng_state)
        return result

    def commit(self, result: StepResult) -> ModuleSnapshot:
        config, _, rng, _ = self._require_initialized()
        if self._pending is None or result is not self._pending.result:
            raise RuntimeError("ObcModel commit requires the exact staged StepResult")
        rng.set_state(self._pending.rng_state)
        snapshot = ModuleSnapshot(
            "OBC",
            result.state_t_s,
            result.next_state,
            result.next_ports,
            rng.get_state(),
            config.schema_version,
        )
        self._committed = snapshot
        self._pending = None
        return snapshot

    def _compute_step(
        self,
        context: StepContext,
        inputs: ModuleInputs,
        faults: FaultContext,
        grant: PowerGrant,
        params: _ObcParams,
        rng: RandomStreams,
    ) -> StepResult:
        assert self._committed is not None
        k = context.t_s
        state = dict(self._committed.state)
        events: list[Event] = []
        effects: list[FaultEffect] = []

        def emit(
            tag: str,
            component_id: str,
            kind: str,
            severity: str,
            details: Mapping[str, object] | None = None,
            cause_fault_ids: tuple[str, ...] = (),
        ) -> None:
            events.append(
                Event(
                    f"OBC:{k}:{len(events)}:{tag}",
                    k,
                    "OBC",
                    component_id,
                    kind,
                    severity,
                    details or {},
                    cause_fault_ids,
                )
            )

        peer_health, peer_unresponsive_count = _peer_health_summary(inputs)

        # Unpowered branch: simulated power loss (not a runtime exception).
        if (
            not grant.enabled
            or grant.voltage_v < params.min_operating_voltage_v
            or grant.power_limit_w <= 0.0
        ):
            if not bool(state["was_unpowered"]):
                emit(
                    "power_loss",
                    "OBC.PWR",
                    "power_loss",
                    "WARNING",
                    {"reason": grant.reason, "voltage_v": grant.voltage_v},
                )
            next_state = {
                **state,
                "was_unpowered": True,
                "session_uptime_s": 0,
                "watchdog_timer_s": 0,
                "original_mcu_before_fault": None,
                "mcu_switch_elapsed_s": 0,
                "scheduled_commands": (),
            }
            nav_port = NavigationSample(
                "OBC",
                k,
                k + 1,
                False,
                Quality.INVALID,
                None,
                None,
                None,
                None,
                None,
                params.gnss_frame,
                False,
                False,
                "UNPOWERED",
            )
            health_port = HealthReport(
                "OBC",
                k,
                k + 1,
                False,
                Quality.INVALID,
                "OBC",
                False,
                "UNPOWERED",
                int(cast(int, state["heartbeat_counter"])),
                int(cast(int, state["reset_count"])),
            )
            ports: dict[str, PublicPort] = {
                "health": health_port,
                "navigation": nav_port,
                "commands_by_target": PortMessage(
                    "OBC",
                    k,
                    k + 1,
                    False,
                    Quality.INVALID,
                    {target: () for target in _DISPATCH_TARGETS},
                ),
                "downlink_packets": PortMessage(
                    "OBC", k, k + 1, False, Quality.INVALID, ()
                ),
            }
            telemetry: dict[str, object] = {
                "operating_state": "UNPOWERED",
                "responsive": False,
                "active_mcu": int(cast(int, state["active_mcu"])),
                "standby_dsp_operational": False,
                "enter_leop": bool(state["enter_leop"]),
                "uptime_s": int(cast(int, state["uptime_s"])),
                "session_uptime_s": 0,
                "heartbeat_counter": int(cast(int, state["heartbeat_counter"])),
                "reset_count": int(cast(int, state["reset_count"])),
                "watchdog_reset_count": int(cast(int, state["watchdog_reset_count"])),
                "clock_offset_s": None,
                "obc_utc_time_unix_s": None,
                "sdc1_voltage_v": 0.0,
                "sdc2_voltage_v": 0.0,
                "frtc_voltage_v": 0.0,
                "spifl_voltage_v": 0.0,
                "gnss_powered": False,
                "gnss_pos_valid": False,
                "gnss_lock_state": "UNPOWERED",
                "gnss_voltage_v": 0.0,
                "gnss_current_a": 0.0,
                "gnss_antenna_voltage_v": 0.0,
                "gnss_gps_time_unix_s": None,
                "gnss_gps_week": None,
                "gnss_gps_tow_ms": None,
                "gnss_position_m": None,
                "gnss_velocity_m_s": None,
                "gnss_frame": str(params.gnss_frame),
                "command_queue_depth": 0,
                "commands_executed_count": int(
                    cast(int, state["commands_executed_count"])
                ),
                "commands_dispatched_count": int(
                    cast(int, state["commands_dispatched_count"])
                ),
                "commands_rejected_count": int(
                    cast(int, state["commands_rejected_count"])
                ),
                "downlink_packets_generated_count": int(
                    cast(int, state["downlink_packets_generated_count"])
                ),
                "downlink_packets_acked_count": int(
                    cast(int, state["downlink_packets_acked_count"])
                ),
                "peer_unresponsive_count": peer_unresponsive_count,
                "interval_mean_power_w": 0.0,
                "interval_mean_current_a": 0.0,
            }
            quality = {
                key: (
                    Quality.INVALID
                    if value is None
                    else (
                        Quality.VALID
                        if key
                        in (
                            "operating_state",
                            "responsive",
                            "interval_mean_power_w",
                            "interval_mean_current_a",
                            "sdc1_voltage_v",
                            "sdc2_voltage_v",
                            "frtc_voltage_v",
                            "spifl_voltage_v",
                            "gnss_voltage_v",
                            "gnss_current_a",
                            "gnss_antenna_voltage_v",
                            "gnss_powered",
                            "gnss_pos_valid",
                            "gnss_lock_state",
                            "gnss_frame",
                        )
                        else Quality.STALE
                    )
                )
                for key, value in telemetry.items()
            }
            return StepResult(
                "OBC",
                k,
                k + 1,
                telemetry,
                quality,
                next_state,
                ports,
                (PowerDraw(params.load_id, k, k + 1, 0.0, 0.0),),
                tuple(events),
                tuple(effects),
            )

        # Powered branch: handle cold boot recovery if previously unpowered.
        reset_count = int(cast(int, state["reset_count"]))
        watchdog_reset_count = int(cast(int, state["watchdog_reset_count"]))
        uptime_s = int(cast(int, state["uptime_s"]))
        session_uptime_s = int(cast(int, state["session_uptime_s"]))
        heartbeat_counter = int(cast(int, state["heartbeat_counter"]))
        watchdog_timer_s = int(cast(int, state["watchdog_timer_s"]))
        active_mcu = int(cast(int, state["active_mcu"]))
        gnss_powered = bool(state["gnss_powered"])
        enter_leop = bool(state["enter_leop"])
        clock_offset_s = float(cast(float, state["clock_offset_s"]))
        original_mcu_before_fault = cast(int | None, state["original_mcu_before_fault"])
        mcu_switch_elapsed_s = int(cast(int, state["mcu_switch_elapsed_s"]))
        scheduled_commands = list(
            cast(tuple[Command, ...], state["scheduled_commands"])
        )
        processed_ids = set(cast(tuple[str, ...], state["processed_command_ids"]))
        cmd_exec_count = int(cast(int, state["commands_executed_count"]))
        cmd_disp_count = int(cast(int, state["commands_dispatched_count"]))
        cmd_rej_count = int(cast(int, state["commands_rejected_count"]))
        pkt_gen_count = int(cast(int, state["downlink_packets_generated_count"]))
        pkt_ack_count = int(cast(int, state["downlink_packets_acked_count"]))
        last_valid_nav = cast(
            Mapping[str, object] | None, state["last_valid_navigation"]
        )
        last_resp_telem = cast(
            Mapping[str, object] | None, state["last_responsive_telemetry"]
        )

        if bool(state["was_unpowered"]):
            reset_count += 1
            session_uptime_s = 0
            watchdog_timer_s = 0
            emit("power_on_reset", "OBC.MCU", "power_on_reset", "INFO")

        # 1. Apply MCU component_state faults (obc_no_response, obc_dsp_failure).
        mcu_app = FaultManager.apply(
            faults,
            Hook.COMPONENT_STATE,
            "MCU",
            {
                "responsive": True,
                "standby_dsp_operational": True,
                "mcu_switch_failed": False,
            },
        )
        effects.extend(mcu_app.effects)
        responsive = mcu_app.effective_payload["responsive"] is True
        standby_dsp_ok = mcu_app.effective_payload["standby_dsp_operational"] is True
        mcu_switch_failed = mcu_app.effective_payload["mcu_switch_failed"] is True
        mcu_causes = tuple(ef.fault_id for ef in mcu_app.effects if ef.applied)

        # 2. Compute electrical rail samples & power draw (always physical when powered).
        sdc1_v = _sample_uniform(
            rng.disturbance, params.sdc1_voltage_min_v, params.sdc1_voltage_max_v
        )
        sdc2_v = _sample_uniform(
            rng.disturbance, params.sdc2_voltage_min_v, params.sdc2_voltage_max_v
        )
        frtc_v = _sample_uniform(
            rng.disturbance, params.frtc_voltage_min_v, params.frtc_voltage_max_v
        )
        spifl_v = _sample_uniform(
            rng.disturbance, params.spifl_voltage_min_v, params.spifl_voltage_max_v
        )
        obc_buck = _sample_uniform(
            rng.disturbance, params.buck_efficiency_min, params.buck_efficiency_max
        )
        dsp_active_i = _sample_uniform(
            rng.disturbance,
            params.dsp_active_current_min_a,
            params.dsp_active_current_max_a,
        )
        dsp_idle_i = (
            _sample_uniform(
                rng.disturbance,
                params.dsp_idle_current_min_a,
                params.dsp_idle_current_max_a,
            )
            if standby_dsp_ok
            else 0.0
        )
        obc_bus_w = (
            params.dsp_voltage_v * (dsp_active_i + dsp_idle_i)
            + (sdc1_v + sdc2_v + frtc_v + spifl_v) * params.peripheral_current_a
        ) / obc_buck

        # 3. Unresponsive OBC path: freeze software telemetry, increment watchdog.
        if not responsive:
            gnss_w = 0.0
            if gnss_powered:
                rx_app = FaultManager.apply(
                    faults,
                    Hook.COMPONENT_STATE,
                    "GNSS",
                    {"receiver_operational": True},
                )
                ant_app = FaultManager.apply(
                    faults,
                    Hook.COMPONENT_STATE,
                    "GNSS.ANT",
                    {"antenna_operational": True},
                )
                effects.extend(rx_app.effects)
                effects.extend(ant_app.effects)
                rx_ok = rx_app.effective_payload["receiver_operational"] is True
                ant_ok = ant_app.effective_payload["antenna_operational"] is True
                gnss_buck_3v3 = _sample_uniform(
                    rng.disturbance,
                    params.buck_efficiency_min,
                    params.buck_efficiency_max,
                )
                gnss_buck_5v = _sample_uniform(
                    rng.disturbance,
                    params.buck_efficiency_min,
                    params.buck_efficiency_max,
                )
                if rx_ok:
                    gnss_v_s = _sample_uniform(
                        rng.disturbance,
                        params.gnss_voltage_min_v,
                        params.gnss_voltage_max_v,
                    )
                    gnss_i_s = _sample_uniform(
                        rng.disturbance,
                        params.gnss_current_min_a,
                        params.gnss_current_max_a,
                    )
                    gnss_w = gnss_v_s * gnss_i_s / gnss_buck_3v3
                    if ant_ok:
                        ant_v_s = _sample_uniform(
                            rng.disturbance,
                            params.gnss_antenna_voltage_min_v,
                            params.gnss_antenna_voltage_max_v,
                        )
                        gnss_w += ant_v_s * params.gnss_antenna_current_a / gnss_buck_5v
                else:
                    gnss_v_s = _sample_uniform(
                        rng.disturbance, 0.0, params.gnss_fault_voltage_max_v
                    )
                    gnss_i_s = _sample_uniform(
                        rng.disturbance, 0.0, params.gnss_fault_current_max_a
                    )
                    gnss_w = gnss_v_s * gnss_i_s / gnss_buck_3v3
            actual_w = min(obc_bus_w + gnss_w, grant.power_limit_w)
            actual_i = actual_w / grant.voltage_v

            watchdog_timer_s += 1
            emit(
                "unresponsive",
                "OBC.MCU",
                "obc_unresponsive",
                "ERROR",
                {"watchdog_timer_s": watchdog_timer_s},
                mcu_causes,
            )
            next_session_uptime = session_uptime_s + 1
            if (
                params.watchdog_timeout_s > 0
                and watchdog_timer_s >= params.watchdog_timeout_s
            ):
                reset_count += 1
                watchdog_reset_count += 1
                watchdog_timer_s = 0
                next_session_uptime = 0
                scheduled_commands = []
                emit(
                    "watchdog_reset",
                    "OBC.WDT",
                    "watchdog_reset",
                    "WARNING",
                    {"reset_count": reset_count},
                    mcu_causes,
                )

            nav_port = _stale_or_invalid_nav(
                last_valid_nav,
                k,
                params.gnss_frame,
                "OBC_UNRESPONSIVE",
                params.gnss_loss_output_mode,
            )
            health_port = HealthReport(
                "OBC",
                k,
                k + 1,
                False,
                Quality.INVALID,
                "OBC",
                False,
                "UNRESPONSIVE",
                heartbeat_counter,
                reset_count,
            )
            ports = {
                "health": health_port,
                "navigation": nav_port,
                "commands_by_target": PortMessage(
                    "OBC",
                    k,
                    k + 1,
                    False,
                    Quality.INVALID,
                    {target: () for target in _DISPATCH_TARGETS},
                ),
                "downlink_packets": PortMessage(
                    "OBC", k, k + 1, False, Quality.INVALID, ()
                ),
            }

            telemetry = {
                "operating_state": "UNRESPONSIVE",
                "responsive": False,
                "interval_mean_power_w": actual_w,
                "interval_mean_current_a": actual_i,
            }
            quality: dict[str, Quality] = {
                "operating_state": Quality.VALID,
                "responsive": Quality.VALID,
                "interval_mean_power_w": Quality.VALID,
                "interval_mean_current_a": Quality.VALID,
            }
            for key in _FROZEN_TELEMETRY_KEYS:
                if last_resp_telem is not None and last_resp_telem[key] is not None:
                    telemetry[key] = last_resp_telem[key]
                    quality[key] = Quality.STALE
                else:
                    telemetry[key] = None
                    quality[key] = Quality.INVALID

            next_state = {
                **state,
                "was_unpowered": False,
                "uptime_s": uptime_s + 1,
                "session_uptime_s": next_session_uptime,
                "heartbeat_counter": heartbeat_counter,
                "reset_count": reset_count,
                "watchdog_reset_count": watchdog_reset_count,
                "watchdog_timer_s": watchdog_timer_s,
                "scheduled_commands": tuple(scheduled_commands),
                "last_valid_navigation": last_valid_nav,
                "last_responsive_telemetry": last_resp_telem,
            }
            return StepResult(
                "OBC",
                k,
                k + 1,
                telemetry,
                quality,
                next_state,
                ports,
                (PowerDraw(params.load_id, k, k + 1, actual_w, actual_i),),
                tuple(events),
                tuple(effects),
            )

        # 4. Responsive OBC path: reset watchdog timer & handle DSP failure state machine.
        watchdog_timer_s = 0
        if not standby_dsp_ok or mcu_switch_failed:
            if original_mcu_before_fault is None:
                original_mcu_before_fault = active_mcu
                active_mcu = 2 if active_mcu == 1 else 1
                mcu_switch_elapsed_s = 0
                emit(
                    "dsp_failure",
                    "OBC.MCU",
                    "dsp_failure",
                    "ERROR",
                    {
                        "from_mcu": original_mcu_before_fault,
                        "attempted_mcu": active_mcu,
                    },
                    mcu_causes,
                )
            else:
                mcu_switch_elapsed_s += 1
                if (
                    mcu_switch_failed
                    and mcu_switch_elapsed_s == params.mcu_switch_retry_s
                    and active_mcu != original_mcu_before_fault
                ):
                    active_mcu = original_mcu_before_fault
                    emit(
                        "mcu_switch_failed",
                        "OBC.MCU",
                        "mcu_switch_failed",
                        "ERROR",
                        {"fallback_mcu": active_mcu},
                        mcu_causes,
                    )
        else:
            original_mcu_before_fault = None
            mcu_switch_elapsed_s = 0

        # 5. Track downlink receipts from COMM.
        for receipt in _extract_downlink_receipts(inputs):
            if receipt.status.upper() in ("ACK", "DELIVERED", "SENT", "OK"):
                pkt_ack_count += 1

        # 6. Process incoming commands (scenario + COMM uplink) & command hook.
        queued_ids = {cmd.command_id for cmd in scheduled_commands}
        for cmd in (*inputs.commands, *_extract_uplink_commands(inputs)):
            if cmd.command_id in processed_ids or cmd.command_id in queued_ids:
                cmd_rej_count += 1
                emit(
                    "cmd_dup",
                    "OBC.SCHEDULER",
                    "command_rejected",
                    "WARNING",
                    {"command_id": cmd.command_id, "reason": "duplicate"},
                )
                continue
            if cmd.expires_at_s is not None and k > cmd.expires_at_s:
                processed_ids.add(cmd.command_id)
                cmd_rej_count += 1
                emit(
                    "cmd_exp",
                    "OBC.SCHEDULER",
                    "command_rejected",
                    "WARNING",
                    {"command_id": cmd.command_id, "reason": "expired"},
                )
                continue
            scheduled_commands.append(cmd)
            queued_ids.add(cmd.command_id)

        cmd_app = FaultManager.apply(
            faults, Hook.COMMAND, "SCHEDULER", {"allow_dispatch": True}
        )
        effects.extend(cmd_app.effects)
        allow_dispatch = cmd_app.effective_payload["allow_dispatch"] is True
        cmd_fault_causes = tuple(ef.fault_id for ef in cmd_app.effects if ef.applied)

        due_commands = sorted(
            (cmd for cmd in scheduled_commands if cmd.execute_at_s <= k),
            key=lambda item: (item.execute_at_s, item.command_id),
        )
        remaining_commands = [cmd for cmd in scheduled_commands if cmd.execute_at_s > k]

        dispatched_by_target: dict[str, list[Command]] = {
            target: [] for target in _DISPATCH_TARGETS
        }
        force_sync_time = False
        force_downlink = False
        hardware_reset_requested = False

        for cmd in due_commands:
            processed_ids.add(cmd.command_id)
            if cmd.expires_at_s is not None and k > cmd.expires_at_s:
                cmd_rej_count += 1
                emit(
                    "cmd_exp_due",
                    "OBC.SCHEDULER",
                    "command_rejected",
                    "WARNING",
                    {"command_id": cmd.command_id, "reason": "expired"},
                )
                continue
            if not allow_dispatch:
                cmd_rej_count += 1
                emit(
                    "cmd_blocked",
                    "OBC.SCHEDULER",
                    "command_blocked",
                    "WARNING",
                    {"command_id": cmd.command_id, "reason": "command_fault"},
                    cmd_fault_causes,
                )
                continue

            if cmd.target == "OBC":
                if cmd.kind == "set_gnss_power":
                    enabled_val = cmd.payload.get("enabled")
                    if type(enabled_val) is not bool:
                        cmd_rej_count += 1
                        emit(
                            "cmd_bad_payload",
                            "OBC.SCHEDULER",
                            "command_rejected",
                            "WARNING",
                            {"command_id": cmd.command_id, "reason": "invalid_payload"},
                        )
                    else:
                        gnss_powered = enabled_val
                        cmd_exec_count += 1
                        emit(
                            "gnss_power_cmd",
                            "OBC.GNSS",
                            "gnss_power_changed",
                            "INFO",
                            {"command_id": cmd.command_id, "enabled": gnss_powered},
                        )
                elif cmd.kind == "switch_mcu":
                    req_mcu = cmd.payload.get("mcu")
                    if req_mcu is None:
                        target_mcu = 2 if active_mcu == 1 else 1
                    elif type(req_mcu) is int and req_mcu in (1, 2):
                        target_mcu = req_mcu
                    else:
                        cmd_rej_count += 1
                        emit(
                            "cmd_bad_mcu",
                            "OBC.SCHEDULER",
                            "command_rejected",
                            "WARNING",
                            {"command_id": cmd.command_id, "reason": "invalid_mcu"},
                        )
                        continue
                    if mcu_switch_failed:
                        cmd_rej_count += 1
                        emit(
                            "cmd_mcu_fail",
                            "OBC.MCU",
                            "mcu_switch_failed",
                            "ERROR",
                            {"command_id": cmd.command_id, "requested_mcu": target_mcu},
                            mcu_causes,
                        )
                    else:
                        active_mcu = target_mcu
                        cmd_exec_count += 1
                        emit(
                            "mcu_switched",
                            "OBC.MCU",
                            "mcu_switched",
                            "INFO",
                            {"command_id": cmd.command_id, "active_mcu": active_mcu},
                        )
                elif cmd.kind == "set_leop":
                    leop_val = cmd.payload.get("enabled")
                    if type(leop_val) is not bool:
                        cmd_rej_count += 1
                        emit(
                            "cmd_bad_leop",
                            "OBC.SCHEDULER",
                            "command_rejected",
                            "WARNING",
                            {"command_id": cmd.command_id, "reason": "invalid_payload"},
                        )
                    else:
                        enter_leop = leop_val
                        cmd_exec_count += 1
                elif cmd.kind == "sync_time":
                    force_sync_time = True
                    cmd_exec_count += 1
                elif cmd.kind == "request_downlink":
                    force_downlink = True
                    cmd_exec_count += 1
                elif cmd.kind in ("hardware_reset", "power_cycle"):
                    hardware_reset_requested = True
                    cmd_exec_count += 1
                    emit(
                        "hw_reset",
                        "OBC.MCU",
                        "hardware_reset",
                        "INFO",
                        {"command_id": cmd.command_id},
                    )
                elif cmd.kind == "forward":
                    fwd_target = cmd.payload.get("forward_target")
                    fwd_kind = cmd.payload.get("forward_kind")
                    fwd_payload = cmd.payload.get("forward_payload", {})
                    if (
                        not isinstance(fwd_target, str)
                        or fwd_target not in _DISPATCH_TARGETS
                        or not isinstance(fwd_kind, str)
                        or not fwd_kind
                        or not isinstance(fwd_payload, Mapping)
                    ):
                        cmd_rej_count += 1
                        emit(
                            "cmd_bad_fwd",
                            "OBC.SCHEDULER",
                            "command_rejected",
                            "WARNING",
                            {"command_id": cmd.command_id, "reason": "invalid_forward"},
                        )
                    else:
                        exec_s = cmd.payload.get("execute_at_s", k + 1)
                        exp_s = cmd.payload.get("expires_at_s")
                        if type(exec_s) is not int or exec_s < k:
                            cmd_rej_count += 1
                            emit(
                                "cmd_bad_fwd_time",
                                "OBC.SCHEDULER",
                                "command_rejected",
                                "WARNING",
                                {
                                    "command_id": cmd.command_id,
                                    "reason": "invalid_execute_at_s",
                                },
                            )
                            continue
                        fwd_exec_s = max(k + 1, exec_s)
                        if exp_s is not None and (
                            type(exp_s) is not int or exp_s < fwd_exec_s
                        ):
                            cmd_rej_count += 1
                            emit(
                                "cmd_bad_fwd_exp",
                                "OBC.SCHEDULER",
                                "command_rejected",
                                "WARNING",
                                {
                                    "command_id": cmd.command_id,
                                    "reason": "invalid_expires_at_s",
                                },
                            )
                            continue
                        forwarded = Command(
                            f"{cmd.command_id}:fwd",
                            "OBC",
                            fwd_target,
                            fwd_kind,
                            k,
                            fwd_exec_s,
                            exp_s,
                            cast(Mapping[str, object], fwd_payload),
                        )
                        dispatched_by_target[fwd_target].append(forwarded)
                        cmd_disp_count += 1
                        emit(
                            "cmd_fwd",
                            "OBC.SCHEDULER",
                            "command_dispatched",
                            "INFO",
                            {
                                "command_id": forwarded.command_id,
                                "target": fwd_target,
                            },
                        )
                else:
                    cmd_rej_count += 1
                    emit(
                        "cmd_unknown",
                        "OBC.SCHEDULER",
                        "command_rejected",
                        "WARNING",
                        {"command_id": cmd.command_id, "reason": "unsupported_kind"},
                    )
            elif cmd.target in _DISPATCH_TARGETS:
                dispatched_by_target[cmd.target].append(cmd)
                cmd_disp_count += 1
                emit(
                    "cmd_route",
                    "OBC.SCHEDULER",
                    "command_dispatched",
                    "INFO",
                    {"command_id": cmd.command_id, "target": cmd.target},
                )
            else:
                cmd_rej_count += 1
                emit(
                    "cmd_bad_target",
                    "OBC.SCHEDULER",
                    "command_rejected",
                    "WARNING",
                    {"command_id": cmd.command_id, "reason": "unknown_target"},
                )

        if hardware_reset_requested:
            reset_count += 1
            remaining_commands = []

        # 7. GNSS receiver, antenna, power & navigation measurement.
        gnss_v = 0.0
        gnss_i = 0.0
        ant_v = 0.0
        gnss_w = 0.0
        gnss_pos_valid = False
        gnss_lock_state = "POWERED_OFF"
        nav_port: NavigationSample
        gnss_quality = Quality.VALID

        if gnss_powered:
            rx_app = FaultManager.apply(
                faults,
                Hook.COMPONENT_STATE,
                "GNSS",
                {"receiver_operational": True},
            )
            ant_app = FaultManager.apply(
                faults,
                Hook.COMPONENT_STATE,
                "GNSS.ANT",
                {"antenna_operational": True},
            )
            effects.extend(rx_app.effects)
            effects.extend(ant_app.effects)
            rx_ok = rx_app.effective_payload["receiver_operational"] is True
            ant_ok = ant_app.effective_payload["antenna_operational"] is True
            rx_causes = tuple(ef.fault_id for ef in rx_app.effects if ef.applied)
            ant_causes = tuple(ef.fault_id for ef in ant_app.effects if ef.applied)

            gnss_buck_3v3 = _sample_uniform(
                rng.disturbance,
                params.buck_efficiency_min,
                params.buck_efficiency_max,
            )
            gnss_buck_5v = _sample_uniform(
                rng.disturbance,
                params.buck_efficiency_min,
                params.buck_efficiency_max,
            )

            if not rx_ok:
                gnss_v = _sample_uniform(
                    rng.disturbance, 0.0, params.gnss_fault_voltage_max_v
                )
                gnss_i = _sample_uniform(
                    rng.disturbance, 0.0, params.gnss_fault_current_max_a
                )
                ant_v = _sample_uniform(
                    rng.disturbance, 0.0, params.gnss_fault_voltage_max_v
                )
                gnss_w = gnss_v * gnss_i / gnss_buck_3v3
                gnss_lock_state = "RECEIVER_FAULT"
                emit(
                    "gnss_rx_fail",
                    "OBC.GNSS",
                    "gnss_receiver_fault",
                    "ERROR",
                    {"voltage_v": gnss_v, "current_a": gnss_i},
                    rx_causes,
                )
                nav_port = _stale_or_invalid_nav(
                    last_valid_nav,
                    k,
                    params.gnss_frame,
                    gnss_lock_state,
                    params.gnss_loss_output_mode,
                )
            elif not ant_ok:
                gnss_v = _sample_uniform(
                    rng.disturbance,
                    params.gnss_voltage_min_v,
                    params.gnss_voltage_max_v,
                )
                gnss_i = _sample_uniform(
                    rng.disturbance,
                    params.gnss_current_min_a,
                    params.gnss_current_max_a,
                )
                ant_v = _sample_uniform(
                    rng.disturbance, 0.0, params.gnss_fault_voltage_max_v
                )
                gnss_w = gnss_v * gnss_i / gnss_buck_3v3
                gnss_lock_state = "ANTENNA_FAULT"
                emit(
                    "gnss_ant_fail",
                    "OBC.GNSS.ANT",
                    "gnss_antenna_fault",
                    "ERROR",
                    {"antenna_voltage_v": ant_v},
                    ant_causes,
                )
                nav_port = _stale_or_invalid_nav(
                    last_valid_nav,
                    k,
                    params.gnss_frame,
                    gnss_lock_state,
                    params.gnss_loss_output_mode,
                )
            else:
                gnss_v = _sample_uniform(
                    rng.disturbance,
                    params.gnss_voltage_min_v,
                    params.gnss_voltage_max_v,
                )
                gnss_i = _sample_uniform(
                    rng.disturbance,
                    params.gnss_current_min_a,
                    params.gnss_current_max_a,
                )
                ant_v = _sample_uniform(
                    rng.disturbance,
                    params.gnss_antenna_voltage_min_v,
                    params.gnss_antenna_voltage_max_v,
                )
                gnss_w = (
                    gnss_v * gnss_i / gnss_buck_3v3
                    + ant_v * params.gnss_antenna_current_a / gnss_buck_5v
                )

                pos_field, vel_field = _FRAME_ENV_FIELDS[params.gnss_frame]
                env_pos = cast(Vector | None, getattr(context.environment, pos_field))
                env_vel = cast(Vector | None, getattr(context.environment, vel_field))
                if env_pos is None or env_vel is None:
                    raise ValueError(
                        f"OBC GNSS requires environment {pos_field} and {vel_field}"
                    )
                noisy_pos = _add_vector_noise(
                    rng.measurement, env_pos, params.gnss_position_noise_std_m
                )
                noisy_vel = _add_vector_noise(
                    rng.measurement, env_vel, params.gnss_velocity_noise_std_m_s
                )
                sensor_app = FaultManager.apply(
                    faults,
                    Hook.SENSOR_OUTPUT,
                    "GNSS",
                    {
                        "locked": True,
                        "position_m": noisy_pos,
                        "velocity_m_s": noisy_vel,
                    },
                )
                effects.extend(sensor_app.effects)
                locked = sensor_app.effective_payload["locked"] is True
                sensor_causes = tuple(
                    ef.fault_id for ef in sensor_app.effects if ef.applied
                )

                if locked:
                    eff_pos = vector(
                        cast(Vector, sensor_app.effective_payload["position_m"]),
                        "gnss_position_m",
                    )
                    eff_vel = vector(
                        cast(Vector, sensor_app.effective_payload["velocity_m_s"]),
                        "gnss_velocity_m_s",
                    )
                    degraded = any(
                        ef.applied
                        and set(ef.affected_fields) & {"position_m", "velocity_m_s"}
                        for ef in sensor_app.effects
                    )
                    gnss_quality = Quality.DEGRADED if degraded else Quality.VALID
                    week, tow_ms = _gps_week_and_tow_ms(
                        context.timestamp_utc, params.gnss_utc_leap_seconds
                    )
                    gnss_pos_valid = True
                    gnss_lock_state = "LOCKED"
                    nav_port = NavigationSample(
                        "OBC",
                        k,
                        k + 1,
                        True,
                        gnss_quality,
                        context.timestamp_utc,
                        week,
                        tow_ms,
                        eff_pos,
                        eff_vel,
                        params.gnss_frame,
                        True,
                        True,
                        gnss_lock_state,
                    )
                    last_valid_nav = freeze(
                        {
                            "sample_t_s": k,
                            "reported_time_utc": context.timestamp_utc,
                            "gps_week": week,
                            "gps_tow_ms": tow_ms,
                            "position_m": eff_pos,
                            "velocity_m_s": eff_vel,
                            "frame": str(params.gnss_frame),
                        }
                    )
                else:
                    gnss_lock_state = "NO_LOCK"
                    emit(
                        "gnss_lock_lost",
                        "OBC.GNSS",
                        "gnss_lock_lost",
                        "WARNING",
                        {"output_mode": params.gnss_loss_output_mode},
                        sensor_causes,
                    )
                    nav_port = _stale_or_invalid_nav(
                        last_valid_nav,
                        k,
                        params.gnss_frame,
                        gnss_lock_state,
                        params.gnss_loss_output_mode,
                    )
        else:
            nav_port = NavigationSample(
                "OBC",
                k,
                k + 1,
                False,
                Quality.INVALID,
                None,
                None,
                None,
                None,
                None,
                params.gnss_frame,
                False,
                False,
                "POWERED_OFF",
            )

        # 8. Enforce power grant limit (shed/clamp cleanly if EPS throttled power).
        total_w = obc_bus_w + gnss_w
        power_limited = False
        if total_w > grant.power_limit_w:
            power_limited = True
            emit(
                "power_limited",
                "OBC.PWR",
                "power_limited",
                "WARNING",
                {"desired_w": total_w, "limit_w": grant.power_limit_w},
            )
            total_w = grant.power_limit_w
        actual_i = total_w / grant.voltage_v

        # 9. OBC local clock reading at t_k and propagation to t_{k+1}.
        obc_utc_unix_s = context.timestamp_utc.timestamp() + clock_offset_s
        next_clock_offset = clock_offset_s + params.clock_drift_ppm * 1e-6
        if params.clock_jitter_s > 0.0:
            jitter = rng.disturbance.gauss(0.0, params.clock_jitter_s)
            if isfinite(jitter):
                next_clock_offset += jitter

        next_session_uptime = 0 if hardware_reset_requested else session_uptime_s + 1
        auto_sync_due = (
            params.time_sync_interval_s > 0
            and next_session_uptime > 0
            and next_session_uptime % params.time_sync_interval_s == 0
        )
        if (force_sync_time or auto_sync_due) and gnss_pos_valid:
            next_clock_offset = 0.0
            emit(
                "time_synced",
                "OBC.CLOCK",
                "time_synced",
                "INFO",
                {"previous_offset_s": clock_offset_s},
            )
        elif force_sync_time and not gnss_pos_valid:
            emit(
                "time_sync_skipped",
                "OBC.CLOCK",
                "time_sync_skipped",
                "WARNING",
                {"reason": gnss_lock_state},
            )

        # 10. Determine operating state & generate housekeeping downlink packets.
        operating_state = (
            "DEGRADED"
            if (
                not standby_dsp_ok
                or mcu_switch_failed
                or power_limited
                or (gnss_powered and not gnss_pos_valid)
            )
            else "NOMINAL"
        )
        next_heartbeat = heartbeat_counter + 1

        packets: list[Packet] = []
        periodic_hk_due = (
            params.hk_packet_interval_s > 0 and k % params.hk_packet_interval_s == 0
        )
        if periodic_hk_due or force_downlink:
            pkt_gen_count += 1
            packets.append(
                Packet(
                    f"obc-hk-{k}-{pkt_gen_count}",
                    "OBC",
                    "ground",
                    k,
                    params.hk_packet_size_bytes,
                    {
                        "operating_state": operating_state,
                        "active_mcu": active_mcu,
                        "gnss_lock_state": gnss_lock_state,
                        "peer_health": peer_health,
                    },
                )
            )

        # 11. Assemble telemetry, quality, ports, and next state.
        nav_telem_quality = nav_port.quality
        telemetry = {
            "operating_state": operating_state,
            "responsive": True,
            "active_mcu": active_mcu,
            "standby_dsp_operational": standby_dsp_ok,
            "enter_leop": enter_leop,
            "uptime_s": uptime_s,
            "session_uptime_s": session_uptime_s,
            "heartbeat_counter": next_heartbeat,
            "reset_count": reset_count,
            "watchdog_reset_count": watchdog_reset_count,
            "clock_offset_s": clock_offset_s,
            "obc_utc_time_unix_s": obc_utc_unix_s,
            "sdc1_voltage_v": sdc1_v,
            "sdc2_voltage_v": sdc2_v,
            "frtc_voltage_v": frtc_v,
            "spifl_voltage_v": spifl_v,
            "gnss_powered": gnss_powered,
            "gnss_pos_valid": gnss_pos_valid,
            "gnss_lock_state": gnss_lock_state,
            "gnss_voltage_v": gnss_v,
            "gnss_current_a": gnss_i,
            "gnss_antenna_voltage_v": ant_v,
            "gnss_gps_time_unix_s": (
                nav_port.reported_time_utc.timestamp()
                if nav_port.reported_time_utc is not None
                else None
            ),
            "gnss_gps_week": nav_port.gps_week,
            "gnss_gps_tow_ms": nav_port.gps_tow_ms,
            "gnss_position_m": nav_port.position_m,
            "gnss_velocity_m_s": nav_port.velocity_m_s,
            "gnss_frame": str(nav_port.frame),
            "command_queue_depth": len(remaining_commands),
            "commands_executed_count": cmd_exec_count,
            "commands_dispatched_count": cmd_disp_count,
            "commands_rejected_count": cmd_rej_count,
            "downlink_packets_generated_count": pkt_gen_count,
            "downlink_packets_acked_count": pkt_ack_count,
            "peer_unresponsive_count": peer_unresponsive_count,
            "interval_mean_power_w": total_w,
            "interval_mean_current_a": actual_i,
        }
        nav_fields = {
            "gnss_gps_time_unix_s",
            "gnss_gps_week",
            "gnss_gps_tow_ms",
            "gnss_position_m",
            "gnss_velocity_m_s",
        }
        quality = {}
        for key, value in telemetry.items():
            if key in nav_fields:
                quality[key] = Quality.INVALID if value is None else nav_telem_quality
            elif key in ("interval_mean_power_w", "interval_mean_current_a") and (
                power_limited
            ):
                quality[key] = Quality.DEGRADED
            else:
                quality[key] = Quality.VALID

        health_quality = (
            Quality.DEGRADED if operating_state == "DEGRADED" else Quality.VALID
        )
        ports = {
            "health": HealthReport(
                "OBC",
                k,
                k + 1,
                True,
                health_quality,
                "OBC",
                True,
                operating_state,
                next_heartbeat,
                reset_count,
            ),
            "navigation": nav_port,
            "commands_by_target": PortMessage(
                "OBC",
                k,
                k + 1,
                True,
                Quality.VALID,
                {
                    target: tuple(commands)
                    for target, commands in dispatched_by_target.items()
                },
            ),
            "downlink_packets": PortMessage(
                "OBC", k, k + 1, True, Quality.VALID, tuple(packets)
            ),
        }

        frozen_snapshot = {key: telemetry[key] for key in _FROZEN_TELEMETRY_KEYS}
        next_state = {
            "active_mcu": active_mcu,
            "gnss_powered": gnss_powered,
            "enter_leop": enter_leop,
            "clock_offset_s": next_clock_offset,
            "uptime_s": uptime_s + 1,
            "session_uptime_s": next_session_uptime,
            "heartbeat_counter": next_heartbeat,
            "reset_count": reset_count,
            "watchdog_reset_count": watchdog_reset_count,
            "watchdog_timer_s": watchdog_timer_s,
            "was_unpowered": False,
            "original_mcu_before_fault": original_mcu_before_fault,
            "mcu_switch_elapsed_s": mcu_switch_elapsed_s,
            "scheduled_commands": tuple(remaining_commands),
            "processed_command_ids": tuple(sorted(processed_ids)),
            "commands_executed_count": cmd_exec_count,
            "commands_dispatched_count": cmd_disp_count,
            "commands_rejected_count": cmd_rej_count,
            "downlink_packets_generated_count": pkt_gen_count,
            "downlink_packets_acked_count": pkt_ack_count,
            "last_valid_navigation": last_valid_nav,
            "last_responsive_telemetry": frozen_snapshot,
        }
        return StepResult(
            "OBC",
            k,
            k + 1,
            telemetry,
            quality,
            next_state,
            ports,
            (PowerDraw(params.load_id, k, k + 1, total_w, actual_i),),
            tuple(events),
            tuple(effects),
        )


def _no_parameters(parameters: Payload) -> None:
    if parameters:
        raise ValueError("this OBC fault takes no parameters")


def _clear_bool(key: str):
    def handler(nominal: Payload, parameters: Payload, rng: Random) -> Payload:
        if type(nominal.get(key)) is not bool:
            raise ValueError(f"OBC fault hook requires Boolean field {key!r}")
        return {key: False}

    return handler


def _dsp_failure_handler(nominal: Payload, parameters: Payload, rng: Random) -> Payload:
    if (
        type(nominal.get("standby_dsp_operational")) is not bool
        or type(nominal.get("mcu_switch_failed")) is not bool
    ):
        raise ValueError("obc_dsp_failure hook requires Boolean DSP status fields")
    return {"standby_dsp_operational": False, "mcu_switch_failed": True}


def register_obc_faults(manager: FaultManager) -> FaultManager:
    """Register the 6 OBC and GNSS fault definitions on a FaultManager.

    ``default_fault_manager`` already registers all 6 OBC and GNSS faults;
    this helper idempotently populates bare ``FaultManager(seed)`` instances
    and skips definitions already present in ``manager``.
    """
    manifest = manager.definition_manifest()
    definitions = (
        FaultDefinition(
            "gnss_lock_loss",
            "OBC",
            frozenset({"GNSS"}),
            EffectDomain.MEASUREMENT,
            Hook.SENSOR_OUTPUT,
            frozenset({"locked"}),
            _no_parameters,
            _clear_bool("locked"),
            model_version=SCHEMA_VERSION,
        ),
        FaultDefinition(
            "gnss_antenna_failure",
            "OBC",
            frozenset({"GNSS.ANT"}),
            EffectDomain.PHYSICAL,
            Hook.COMPONENT_STATE,
            frozenset({"antenna_operational"}),
            _no_parameters,
            _clear_bool("antenna_operational"),
            model_version=SCHEMA_VERSION,
        ),
        FaultDefinition(
            "gnss_receiver_failure",
            "OBC",
            frozenset({"GNSS"}),
            EffectDomain.PHYSICAL,
            Hook.COMPONENT_STATE,
            frozenset({"receiver_operational"}),
            _no_parameters,
            _clear_bool("receiver_operational"),
            model_version=SCHEMA_VERSION,
        ),
        FaultDefinition(
            "obc_dsp_failure",
            "OBC",
            frozenset({"MCU"}),
            EffectDomain.PHYSICAL,
            Hook.COMPONENT_STATE,
            frozenset({"standby_dsp_operational", "mcu_switch_failed"}),
            _no_parameters,
            _dsp_failure_handler,
            model_version=SCHEMA_VERSION,
        ),
        FaultDefinition(
            "obc_no_response",
            "OBC",
            frozenset({"MCU"}),
            EffectDomain.PHYSICAL,
            Hook.COMPONENT_STATE,
            frozenset({"responsive"}),
            _no_parameters,
            _clear_bool("responsive"),
            model_version=SCHEMA_VERSION,
        ),
        FaultDefinition(
            "obc_command_drop",
            "OBC",
            frozenset({"SCHEDULER"}),
            EffectDomain.PHYSICAL,
            Hook.COMMAND,
            frozenset({"allow_dispatch"}),
            _no_parameters,
            _clear_bool("allow_dispatch"),
            model_version=SCHEMA_VERSION,
        ),
    )
    # FaultManager.register() raises on duplicate fault_type; skip items already
    # in the manifest (such as gnss_lock_loss from default_fault_manager) so the
    # remaining 5 OBC/GNSS faults are added idempotently.
    for definition in definitions:
        if definition.fault_type not in manifest:
            manager.register(definition)
    return manager
