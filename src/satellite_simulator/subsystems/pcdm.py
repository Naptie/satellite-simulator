"""PCDM power distribution, switching, protection and telemetry at 1 Hz.

Implements the Power Control and Distribution Module (PCDM) downstream of the
AOM/BMM unregulated bus. All default numerical ranges reference the legacy
60-second simulator (`FullSatDataGeneration.ipynb` cell 9, `DataLabel.csv`)
or the Lumelite-4 EPS telemetry sheet (`EPS_parameters_202410091538.csv`);
no external files are read at runtime.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite, sqrt
from random import Random
from types import MappingProxyType
from typing import cast

from ..faults import (
    FaultContext,
    FaultEffect,
    FaultManager,
    Hook,
)
from ..interfaces import (
    AttitudeTruth,
    Command,
    Event,
    HealthReport,
    LoadRequest,
    PortMessage,
    PowerGrant,
    PowerGrantSet,
    Quality,
    StepContext,
    require_int,
    require_number,
    stable_seed,
)

__all__ = [
    "EPS_FULL_MODEL_ID",
    "PCDM_DEFAULT_RETRY_PERIOD_S",
    "PCDM_MODEL_ID",
    "PCDM_SOURCE",
    "PCDM_TELEMETRY_UNITS",
    "PcdmController",
    "PcdmFrame",
    "PcdmModeThresholds",
    "PcdmRailSpec",
    "PcdmSettlement",
    "PcdmState",
    "StandalonePcdmSupply",
    "default_lumelite_mode_thresholds",
    "default_lumelite_rails",
    "mode_thresholds_from_dict",
    "mode_thresholds_to_dict",
    "rail_spec_from_dict",
    "rail_spec_to_dict",
]

PCDM_MODEL_ID = "eps.pcdm.reference-1hz.v1"
EPS_FULL_MODEL_ID = "eps.full.reference-1hz.v1"
PCDM_SOURCE = (
    "reference/system_simulator/FullSatDataGeneration.ipynb cell[9]; "
    "DataLabel.csv rows[108-122,177-194,224-225]"
)
PCDM_FLIGHT_SOURCE = (
    "EPS_parameters_202410091538.csv "
    "(M1/M2/M3_ENTRY/EXIT, I_PS_12V/5V_PAYL_limit, PWR-FLT-RETRY-PERIOD)"
)

_LEGACY_DT = 60
_EPS_BUCK_MIN = 88
_EPS_BUCK_MAX = 95

# DataLabel.csv rows 177-178 and 191-194 (legacy uncalibrated simulation profile).
PCDM_MCU_RANGE: tuple[int, int] = (24, 30)
PCDM_PCB_RANGE: tuple[int, int] = (22, 34)
PCDM_3V3_RANGES: Mapping[str, tuple[int, int]] = MappingProxyType(
    {
        "EPS_PCDM_I-PS-3V3": (10, 15),
        "EPS_PCDM_I-PS-3V3-MCU": (13, 18),
        "EPS_PCDM_V-PS-3V3": (3471, 3512),
        "EPS_PCDM_V-PS-3V3-MCU": (3471, 3474),
    }
)

# Flight telemetry EPS_PCDM_PWR-FLT-RETRY-PERIOD = 300000 ms (300 s).
PCDM_DEFAULT_RETRY_PERIOD_S = 300

# Legacy branch names written by FullSatDataGeneration.ipynb cell 9.
_LEGACY_12V_BRANCHES = ("ADCS", "CIM", "OBC", "S-BAND", "THR", "UHF")

PCDM_TELEMETRY_UNITS: Mapping[str, str] = MappingProxyType(
    {
        **{f"EPS_PCDM_V-PS-12V-{name}": "mV" for name in _LEGACY_12V_BRANCHES},
        **{f"EPS_PCDM_I-PS-12V-{name}": "mA" for name in _LEGACY_12V_BRANCHES},
        "EPS_PCDM_V-PS-5V-TK": "mV",
        "EPS_PCDM_I-PS-5V-TK": "mA",
        "EPS_PCDM_TK-ENABLE": "1",
        "EPS_PCDM_V-PS-3V3": "mV",
        "EPS_PCDM_V-PS-3V3-MCU": "mV",
        "EPS_PCDM_I-PS-3V3": "mA",
        "EPS_PCDM_I-PS-3V3-MCU": "mA",
        "EPS_PCDM_V-UNREG-IN": "mV",
        "EPS_PCDM_I-UNREG-IN": "mA",
        "EPS_PCDM_MCU_TEMP": "LTU",
        **{f"EPS_PCDM_PCB_T{i}": "LTU" for i in range(1, 7)},
        "EPS_PCDM_Primary-Bus": "1",
        "EPS_PCM_OBC-MCU-SEL": "1",
        "EPS_PCM_ADCS-MCU-SEL": "1",
        "EPS_PCDM_RESET-COUNT": "1",
        "EPS_PCDM_TOTAL-UPTIME": "s",
        "EPS_PCDM_SESSION-UPTIME": "s",
        "EPS_PCDM_FREERTOS-SESSION-TIME": "s",
        # Structured SI PCDM telemetry
        "pcdm_internal_power_w": "W",
        "pcdm_delivered_power_w": "W",
        "pcdm_unreg_voltage_v": "V",
        "pcdm_unreg_current_a": "A",
        "pcdm_op_mode": "1",
        "pcdm_active_rail_count": "1",
        "pcdm_shed_load_count": "1",
        "pcdm_ocp_trip_count": "1",
        "pcdm_rail_enabled_count": "1",
        "pcdm_rail_fault_total": "1",
    }
)


@dataclass(frozen=True, slots=True)
class PcdmRailSpec:
    """Configuration for one regulated PCDM output branch."""

    rail_id: str
    nominal_voltage_v: float
    voltage_min_v: float
    voltage_max_v: float
    off_voltage_v: float = 0.0
    current_limit_a: float | None = None
    initially_enabled: bool = True
    switchable: bool = True
    legacy_branch: str | None = None

    def __post_init__(self) -> None:
        if not self.rail_id or not isinstance(self.rail_id, str):
            raise ValueError("rail_id must be a non-empty string")
        require_number(self.nominal_voltage_v, "nominal_voltage_v", minimum=0.0)
        require_number(self.voltage_min_v, "voltage_min_v", minimum=0.0)
        require_number(self.voltage_max_v, "voltage_max_v", minimum=0.0)
        require_number(self.off_voltage_v, "off_voltage_v", minimum=0.0)
        if self.nominal_voltage_v <= 0:
            raise ValueError(f"{self.rail_id}: nominal_voltage_v must be positive")
        if not (self.voltage_min_v <= self.nominal_voltage_v <= self.voltage_max_v):
            raise ValueError(
                f"{self.rail_id}: nominal_voltage_v must lie within [voltage_min_v, voltage_max_v]"
            )
        if self.current_limit_a is not None:
            require_number(self.current_limit_a, "current_limit_a", minimum=0.0)
            if self.current_limit_a <= 0:
                raise ValueError(f"{self.rail_id}: current_limit_a must be positive")
        if (
            type(self.initially_enabled) is not bool
            or type(self.switchable) is not bool
        ):
            raise ValueError(
                f"{self.rail_id}: initially_enabled and switchable must be booleans"
            )
        if self.legacy_branch is not None and not isinstance(self.legacy_branch, str):
            raise ValueError(f"{self.rail_id}: legacy_branch must be a string or None")


def rail_spec_to_dict(spec: PcdmRailSpec) -> dict[str, object]:
    """Serialize a PcdmRailSpec into a freeze-compatible dict."""
    return {
        "rail_id": spec.rail_id,
        "nominal_voltage_v": float(spec.nominal_voltage_v),
        "voltage_min_v": float(spec.voltage_min_v),
        "voltage_max_v": float(spec.voltage_max_v),
        "off_voltage_v": float(spec.off_voltage_v),
        "current_limit_a": (
            None if spec.current_limit_a is None else float(spec.current_limit_a)
        ),
        "initially_enabled": spec.initially_enabled,
        "switchable": spec.switchable,
        "legacy_branch": spec.legacy_branch,
    }


def rail_spec_from_dict(data: Mapping[str, object]) -> PcdmRailSpec:
    """Validate and deserialize a PcdmRailSpec from a mapping."""
    expected = {
        "rail_id",
        "nominal_voltage_v",
        "voltage_min_v",
        "voltage_max_v",
        "off_voltage_v",
        "current_limit_a",
        "initially_enabled",
        "switchable",
        "legacy_branch",
    }
    if data.keys() != expected:
        raise ValueError(
            f"rail spec keys must match {sorted(expected)}, got {sorted(data.keys())}"
        )
    limit = data["current_limit_a"]
    legacy = data["legacy_branch"]
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, (int, float))
    ):
        raise ValueError("current_limit_a must be numeric or None")
    if legacy is not None and not isinstance(legacy, str):
        raise ValueError("legacy_branch must be a string or None")
    rail_id = data["rail_id"]
    if not isinstance(rail_id, str):
        raise TypeError("rail_id must be a string")
    return PcdmRailSpec(
        rail_id=rail_id,
        nominal_voltage_v=float(cast(float, data["nominal_voltage_v"])),
        voltage_min_v=float(cast(float, data["voltage_min_v"])),
        voltage_max_v=float(cast(float, data["voltage_max_v"])),
        off_voltage_v=float(cast(float, data["off_voltage_v"])),
        current_limit_a=None if limit is None else float(limit),
        initially_enabled=cast(bool, data["initially_enabled"]),
        switchable=cast(bool, data["switchable"]),
        legacy_branch=legacy,
    )


def default_lumelite_rails(*, include_payload: bool = True) -> tuple[PcdmRailSpec, ...]:
    """Return the reference Lumelite-4 regulated rails with documented ranges.

    Voltages match `DataLabel.csv` rows 108-122; payload OCP limits (2.0 A on
    12V-PAYL, 3.0 A on 5V-PAYL) match `EPS_parameters_202410091538.csv`.
    """
    rails = [
        PcdmRailSpec(
            "12V-OBC",
            12.540,
            12.538,
            12.542,
            switchable=True,
            legacy_branch="OBC",
        ),
        PcdmRailSpec(
            "12V-CIM",
            12.540,
            12.538,
            12.542,
            switchable=True,
            legacy_branch="CIM",
        ),
        PcdmRailSpec(
            "12V-UHF",
            12.696,
            12.694,
            12.698,
            switchable=True,
            legacy_branch="UHF",
        ),
        PcdmRailSpec(
            "12V-SBAND",
            12.540,
            12.538,
            12.542,
            switchable=True,
            legacy_branch="S-BAND",
        ),
        PcdmRailSpec(
            "12V-ADCS",
            12.540,
            12.538,
            12.542,
            switchable=True,
            legacy_branch="ADCS",
        ),
        PcdmRailSpec(
            "12V-THR",
            12.540,
            12.538,
            12.542,
            off_voltage_v=0.118,
            switchable=True,
            legacy_branch="THR",
        ),
        PcdmRailSpec(
            "5V-TK",
            5.166,
            5.160,
            5.172,
            off_voltage_v=0.220,
            switchable=True,
            legacy_branch="5V-TK",
        ),
    ]
    if include_payload:
        rails.extend(
            [
                PcdmRailSpec(
                    "12V-PAYL",
                    12.540,
                    12.538,
                    12.542,
                    current_limit_a=2.0,
                    switchable=True,
                ),
                PcdmRailSpec(
                    "5V-PAYL",
                    5.000,
                    4.970,
                    5.037,
                    current_limit_a=3.0,
                    switchable=True,
                ),
            ]
        )
    return tuple(rails)


@dataclass(frozen=True, slots=True)
class PcdmModeThresholds:
    """Pack-voltage hysteresis thresholds for PCDM modes M0..M3 (V)."""

    m1_entry_v: float
    m1_exit_v: float
    m2_entry_v: float
    m2_exit_v: float
    m3_entry_v: float
    m3_exit_v: float
    mode_max_priority: Mapping[int, int]

    def __post_init__(self) -> None:
        for name in (
            "m1_entry_v",
            "m1_exit_v",
            "m2_entry_v",
            "m2_exit_v",
            "m3_entry_v",
            "m3_exit_v",
        ):
            require_number(getattr(self, name), name, minimum=0.0)
        if not (self.m3_entry_v < self.m2_entry_v < self.m1_entry_v):
            raise ValueError("mode entry thresholds must satisfy m3 < m2 < m1")
        if not (
            self.m1_entry_v < self.m1_exit_v
            and self.m2_entry_v < self.m2_exit_v
            and self.m3_entry_v < self.m3_exit_v
        ):
            raise ValueError("mode exit voltage must exceed entry voltage")
        if set(self.mode_max_priority.keys()) != {0, 1, 2, 3}:
            raise ValueError(
                "mode_max_priority must define limits for modes 0, 1, 2, 3"
            )
        clean_map: dict[int, int] = {}
        for mode, limit in self.mode_max_priority.items():
            require_int(mode, "mode")
            require_int(limit, f"mode_max_priority[{mode}]", minimum=0)
            clean_map[mode] = limit
        object.__setattr__(self, "mode_max_priority", MappingProxyType(clean_map))


def default_lumelite_mode_thresholds(
    mode_max_priority: Mapping[int, int] | None = None,
) -> PcdmModeThresholds:
    """Flight-telemetry mode hysteresis from `EPS_parameters_202410091538.csv`.

    M1: 14.4 / 15.4 V, M2: 14.0 / 14.8 V, M3: 13.6 / 14.2 V.
    Default priority caps allow all priorities in M0 (<=99), critical+bus in
    M1 (<=2), critical only in M2 (<=1), and essential lifeline only in M3 (<=0).
    """
    caps = (
        dict(mode_max_priority)
        if mode_max_priority is not None
        else {0: 99, 1: 2, 2: 1, 3: 0}
    )
    return PcdmModeThresholds(
        m1_entry_v=14.4,
        m1_exit_v=15.4,
        m2_entry_v=14.0,
        m2_exit_v=14.8,
        m3_entry_v=13.6,
        m3_exit_v=14.2,
        mode_max_priority=caps,
    )


def mode_thresholds_to_dict(thresholds: PcdmModeThresholds) -> dict[str, object]:
    """Serialize PcdmModeThresholds into a freeze-compatible mapping."""
    return {
        "m1_entry_v": thresholds.m1_entry_v,
        "m1_exit_v": thresholds.m1_exit_v,
        "m2_entry_v": thresholds.m2_entry_v,
        "m2_exit_v": thresholds.m2_exit_v,
        "m3_entry_v": thresholds.m3_entry_v,
        "m3_exit_v": thresholds.m3_exit_v,
        "mode_max_priority": {
            str(k): int(v) for k, v in sorted(thresholds.mode_max_priority.items())
        },
    }


def mode_thresholds_from_dict(data: Mapping[str, object]) -> PcdmModeThresholds:
    """Validate and deserialize PcdmModeThresholds from a mapping."""
    expected = {
        "m1_entry_v",
        "m1_exit_v",
        "m2_entry_v",
        "m2_exit_v",
        "m3_entry_v",
        "m3_exit_v",
        "mode_max_priority",
    }
    if data.keys() != expected:
        raise ValueError(
            f"mode_thresholds keys must match {sorted(expected)}, got {sorted(data.keys())}"
        )
    raw_caps = data["mode_max_priority"]
    if not isinstance(raw_caps, Mapping):
        raise TypeError("mode_max_priority must be a mapping")
    caps: dict[int, int] = {}
    for k, v in raw_caps.items():
        try:
            mode = int(k)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid mode key: {k!r}") from exc
        if isinstance(v, bool) or not isinstance(v, int):
            raise TypeError(f"mode_max_priority[{k!r}] must be an integer")
        caps[mode] = v
    return PcdmModeThresholds(
        m1_entry_v=float(cast(float, data["m1_entry_v"])),
        m1_exit_v=float(cast(float, data["m1_exit_v"])),
        m2_entry_v=float(cast(float, data["m2_entry_v"])),
        m2_exit_v=float(cast(float, data["m2_exit_v"])),
        m3_entry_v=float(cast(float, data["m3_entry_v"])),
        m3_exit_v=float(cast(float, data["m3_exit_v"])),
        mode_max_priority=caps,
    )


@dataclass(frozen=True, slots=True)
class PcdmState:
    """Committed mutable state owned by the PCDM distribution controller."""

    rail_enabled: Mapping[str, bool]
    rail_ocp_tripped: Mapping[str, bool]
    rail_ocp_retry_remaining_s: Mapping[str, int]
    rail_fault_counts: Mapping[str, int]
    rail_power_cycle_off_s: Mapping[str, int]
    pcdm_op_mode: int = 0
    pcdm_primary_bus: int = 0
    obc_mcu_select: int = 1
    adcs_mcu_select: int = 1
    pcdm_reset_count: int = 0
    pcdm_total_uptime: int = 0
    pcdm_session_uptime: int = 0
    pcdm_freertos_session_uptime: int = 0
    pcdm_pcb_temp_ltu: float = 25.0
    processed_command_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "rail_enabled",
            "rail_ocp_tripped",
            "rail_ocp_retry_remaining_s",
            "rail_fault_counts",
            "rail_power_cycle_off_s",
        ):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(
            self, "processed_command_ids", tuple(self.processed_command_ids)
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "rail_enabled": dict(self.rail_enabled),
            "rail_ocp_tripped": dict(self.rail_ocp_tripped),
            "rail_ocp_retry_remaining_s": dict(self.rail_ocp_retry_remaining_s),
            "rail_fault_counts": dict(self.rail_fault_counts),
            "rail_power_cycle_off_s": dict(self.rail_power_cycle_off_s),
            "pcdm_op_mode": self.pcdm_op_mode,
            "pcdm_primary_bus": self.pcdm_primary_bus,
            "obc_mcu_select": self.obc_mcu_select,
            "adcs_mcu_select": self.adcs_mcu_select,
            "pcdm_reset_count": self.pcdm_reset_count,
            "pcdm_total_uptime": self.pcdm_total_uptime,
            "pcdm_session_uptime": self.pcdm_session_uptime,
            "pcdm_freertos_session_uptime": self.pcdm_freertos_session_uptime,
            "pcdm_pcb_temp_ltu": self.pcdm_pcb_temp_ltu,
            "processed_command_ids": self.processed_command_ids,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object], rail_ids: set[str]) -> PcdmState:
        expected = set(cls.__dataclass_fields__.keys())
        if data.keys() != expected:
            raise ValueError("incomplete PCDM state")
        rail_enabled = _check_bool_rail_map(
            data["rail_enabled"], "rail_enabled", rail_ids
        )
        rail_ocp_tripped = _check_bool_rail_map(
            data["rail_ocp_tripped"], "rail_ocp_tripped", rail_ids
        )
        rail_ocp_retry = _check_int_rail_map(
            data["rail_ocp_retry_remaining_s"], "rail_ocp_retry_remaining_s", rail_ids
        )
        rail_faults = _check_int_rail_map(
            data["rail_fault_counts"], "rail_fault_counts", rail_ids
        )
        rail_pc = _check_int_rail_map(
            data["rail_power_cycle_off_s"], "rail_power_cycle_off_s", rail_ids
        )
        for key in (
            "pcdm_op_mode",
            "pcdm_primary_bus",
            "obc_mcu_select",
            "adcs_mcu_select",
            "pcdm_reset_count",
            "pcdm_total_uptime",
            "pcdm_session_uptime",
            "pcdm_freertos_session_uptime",
        ):
            require_int(cast(int, data[key]), key, minimum=0)
        mode = cast(int, data["pcdm_op_mode"])
        if mode not in (0, 1, 2, 3):
            raise ValueError("pcdm_op_mode must be in {0, 1, 2, 3}")
        for mcu_key in ("obc_mcu_select", "adcs_mcu_select"):
            if cast(int, data[mcu_key]) not in (1, 2):
                raise ValueError(f"{mcu_key} must be 1 or 2")
        pcb_temp = cast(float, data["pcdm_pcb_temp_ltu"])
        require_number(pcb_temp, "pcdm_pcb_temp_ltu")
        if not (PCDM_PCB_RANGE[0] <= pcb_temp <= PCDM_PCB_RANGE[1]):
            raise ValueError("pcdm_pcb_temp_ltu out of bounds")
        proc_raw = data["processed_command_ids"]
        if not isinstance(proc_raw, (tuple, list)) or any(
            not isinstance(item, str) or not item for item in proc_raw
        ):
            raise ValueError(
                "processed_command_ids must be a tuple of non-empty strings"
            )
        return cls(
            rail_enabled=rail_enabled,
            rail_ocp_tripped=rail_ocp_tripped,
            rail_ocp_retry_remaining_s=rail_ocp_retry,
            rail_fault_counts=rail_faults,
            rail_power_cycle_off_s=rail_pc,
            pcdm_op_mode=mode,
            pcdm_primary_bus=cast(int, data["pcdm_primary_bus"]),
            obc_mcu_select=cast(int, data["obc_mcu_select"]),
            adcs_mcu_select=cast(int, data["adcs_mcu_select"]),
            pcdm_reset_count=cast(int, data["pcdm_reset_count"]),
            pcdm_total_uptime=cast(int, data["pcdm_total_uptime"]),
            pcdm_session_uptime=cast(int, data["pcdm_session_uptime"]),
            pcdm_freertos_session_uptime=cast(
                int, data["pcdm_freertos_session_uptime"]
            ),
            pcdm_pcb_temp_ltu=float(pcb_temp),
            processed_command_ids=tuple(proc_raw),
        )


def _check_bool_rail_map(raw: object, name: str, rail_ids: set[str]) -> dict[str, bool]:
    if not isinstance(raw, Mapping) or set(raw.keys()) != rail_ids:
        raise ValueError(f"{name} must cover exactly configured rail IDs")
    out: dict[str, bool] = {}
    for k, v in raw.items():
        if type(v) is not bool:
            raise ValueError(f"{name}[{k!r}] must be a boolean")
        out[k] = v
    return out


def _check_int_rail_map(raw: object, name: str, rail_ids: set[str]) -> dict[str, int]:
    if not isinstance(raw, Mapping) or set(raw.keys()) != rail_ids:
        raise ValueError(f"{name} must cover exactly configured rail IDs")
    out: dict[str, int] = {}
    for k, v in raw.items():
        require_int(cast(int, v), f"{name}[{k!r}]", minimum=0)
        out[k] = cast(int, v)
    return out


@dataclass(frozen=True, slots=True)
class _CommandOutcome:
    command_id: str
    accepted: bool
    event_kind: str
    severity: str
    details: Mapping[str, object]
    power_cycle_rail: str | None = None


@dataclass(frozen=True, slots=True)
class PcdmFrame:
    """Pure step-preview produced during resolve_power() and settled in step()."""

    k: int
    plan: PowerGrantSet
    internal_power_w: float
    raw_3v3: Mapping[str, int]
    rail_enabled: Mapping[str, bool]
    rail_ocp_tripped: Mapping[str, bool]
    rail_ocp_retry_remaining_s: Mapping[str, int]
    rail_fault_counts: Mapping[str, int]
    rail_power_cycle_off_s: Mapping[str, int]
    newly_tripped_rails: tuple[str, ...]
    recovered_ocp_rails: tuple[str, ...]
    fault_tripped_rails: tuple[str, ...]
    brownout_voltages: Mapping[str, float]
    power_cycle_restored_rails: tuple[str, ...]
    power_cycle_started_rails: tuple[str, ...]
    effective_mode: int
    mode_changed_from: int | None
    obc_mcu_select: int
    adcs_mcu_select: int
    shed_load_count: int
    processed_command_ids: tuple[str, ...]
    command_outcomes: tuple[_CommandOutcome, ...]
    effects: tuple[FaultEffect, ...]


@dataclass(frozen=True, slots=True)
class PcdmSettlement:
    """Finalized PCDM telemetry, events, state and ports for StepResult."""

    telemetry: dict[str, object]
    quality: dict[str, Quality]
    next_state: PcdmState
    events: tuple[Event, ...]
    detected_fault_ids: tuple[str, ...]
    power_cycle_port: PortMessage | None
    effects: tuple[FaultEffect, ...]


def _next_mode_with_hysteresis(
    current_mode: int, pack_voltage_v: float, th: PcdmModeThresholds
) -> int:
    """Evaluate next operational mode using flight-telemetry hysteresis."""
    if not isfinite(pack_voltage_v):
        return current_mode
    mode = current_mode
    # Step down into more restrictive modes on low voltage.
    if pack_voltage_v < th.m3_entry_v:
        mode = max(mode, 3)
    elif pack_voltage_v < th.m2_entry_v:
        mode = max(mode, 2)
    elif pack_voltage_v < th.m1_entry_v:
        mode = max(mode, 1)
    # Step back up once voltage clears exit threshold.
    if mode == 3 and pack_voltage_v >= th.m3_exit_v:
        mode = 2
    if mode == 2 and pack_voltage_v >= th.m2_exit_v:
        mode = 1
    if mode == 1 and pack_voltage_v >= th.m1_exit_v:
        mode = 0
    return mode


class PcdmController:
    """Deterministic, pure-planning controller for the Lumelite-4 PCDM."""

    def __init__(
        self,
        rails: Sequence[PcdmRailSpec],
        *,
        pwr_fault_retry_period_s: int = PCDM_DEFAULT_RETRY_PERIOD_S,
        mode_thresholds: PcdmModeThresholds | None = None,
    ) -> None:
        if not rails:
            raise ValueError("PCDM requires at least one configured rail")
        rail_map: dict[str, PcdmRailSpec] = {}
        for spec in rails:
            if spec.rail_id in rail_map:
                raise ValueError(f"duplicate PCDM rail ID: {spec.rail_id}")
            rail_map[spec.rail_id] = spec
        require_int(pwr_fault_retry_period_s, "pwr_fault_retry_period_s", minimum=0)
        self.rails: Mapping[str, PcdmRailSpec] = MappingProxyType(rail_map)
        self.rail_ids: frozenset[str] = frozenset(rail_map.keys())
        self.pwr_fault_retry_period_s = pwr_fault_retry_period_s
        self.mode_thresholds = mode_thresholds

    def initial_state(self) -> PcdmState:
        return PcdmState(
            rail_enabled={
                rail_id: spec.initially_enabled for rail_id, spec in self.rails.items()
            },
            rail_ocp_tripped={rail_id: False for rail_id in self.rails},
            rail_ocp_retry_remaining_s={rail_id: 0 for rail_id in self.rails},
            rail_fault_counts={rail_id: 0 for rail_id in self.rails},
            rail_power_cycle_off_s={rail_id: 0 for rail_id in self.rails},
        )

    def internal_power_and_raw(
        self, sample_seed: int, k: int
    ) -> tuple[float, dict[str, int]]:
        """Deterministic 3.3 V & 3.3 V MCU self-consumption (pure, indexed RNG)."""
        rng = Random(stable_seed(sample_seed, "pcdm_boards", str(k)))
        raw = {name: rng.randint(*bounds) for name, bounds in PCDM_3V3_RANGES.items()}
        buck = rng.randint(_EPS_BUCK_MIN, _EPS_BUCK_MAX) / 100
        power_w = (
            raw["EPS_PCDM_V-PS-3V3"] * raw["EPS_PCDM_I-PS-3V3"]
            + raw["EPS_PCDM_V-PS-3V3-MCU"] * raw["EPS_PCDM_I-PS-3V3-MCU"]
        ) / (buck * 1e6)
        return power_w, raw

    def plan(
        self,
        *,
        k: int,
        state: PcdmState,
        sample_seed: int,
        requests: tuple[LoadRequest, ...],
        commands: tuple[Command, ...],
        faults: FaultContext,
        bus_powered: bool,
        bmm_off: bool,
        pack_voltage_v: float,
        available_external_w: float,
        generation_power_w: float | None,
        total_internal_power_w: float,
        pcdm_internal_w: float,
        raw_3v3: Mapping[str, int],
    ) -> PcdmFrame:
        """Compute power grants and preview next PCDM state without mutating state."""
        rail_enabled = dict(state.rail_enabled)
        rail_ocp_tripped = dict(state.rail_ocp_tripped)
        rail_ocp_retry = dict(state.rail_ocp_retry_remaining_s)
        rail_fault_counts = dict(state.rail_fault_counts)
        rail_pc = dict(state.rail_power_cycle_off_s)
        obc_mcu = state.obc_mcu_select
        adcs_mcu = state.adcs_mcu_select
        processed = list(state.processed_command_ids)
        seen = set(processed)

        recovered_ocp: list[str] = []
        pc_restored: list[str] = []
        pc_started: list[str] = []
        command_outcomes: list[_CommandOutcome] = []

        # 1. Tick active OCP retry and power-cycle countdowns at step start.
        if bus_powered:
            for rail_id in sorted(self.rail_ids):
                if rail_ocp_tripped[rail_id] and rail_ocp_retry[rail_id] > 0:
                    rail_ocp_retry[rail_id] -= 1
                    if rail_ocp_retry[rail_id] == 0:
                        rail_ocp_tripped[rail_id] = False
                        recovered_ocp.append(rail_id)
                if rail_pc[rail_id] > 0:
                    rail_pc[rail_id] -= 1
                    if rail_pc[rail_id] == 0:
                        pc_restored.append(rail_id)

        # 2. Evaluate voltage-mode hysteresis before applying explicit overrides.
        effective_mode = state.pcdm_op_mode
        if bus_powered and self.mode_thresholds is not None:
            effective_mode = _next_mode_with_hysteresis(
                effective_mode, pack_voltage_v, self.mode_thresholds
            )

        # 3. Preview commands due at step k (sorted deterministically by command_id).
        for cmd in sorted(commands, key=lambda c: c.command_id):
            if cmd.command_id in seen:
                command_outcomes.append(
                    _CommandOutcome(
                        cmd.command_id,
                        False,
                        "command_rejected",
                        "WARNING",
                        {"command_id": cmd.command_id, "reason": "duplicate_command"},
                    )
                )
                continue
            if cmd.expires_at_s is not None and k > cmd.expires_at_s:
                seen.add(cmd.command_id)
                processed.append(cmd.command_id)
                command_outcomes.append(
                    _CommandOutcome(
                        cmd.command_id,
                        False,
                        "command_rejected",
                        "WARNING",
                        {"command_id": cmd.command_id, "reason": "expired_command"},
                    )
                )
                continue
            if cmd.execute_at_s > k:
                # Command not yet due; leave un-processed until execute_at_s.
                continue

            seen.add(cmd.command_id)
            processed.append(cmd.command_id)
            if not bus_powered:
                command_outcomes.append(
                    _CommandOutcome(
                        cmd.command_id,
                        False,
                        "command_rejected",
                        "WARNING",
                        {"command_id": cmd.command_id, "reason": "bus_unpowered"},
                    )
                )
                continue

            if cmd.kind == "set_rail_switch":
                rid = cmd.payload.get("rail_id")
                en = cmd.payload.get("enabled")
                if (
                    not isinstance(rid, str)
                    or rid not in self.rails
                    or type(en) is not bool
                ):
                    command_outcomes.append(
                        _CommandOutcome(
                            cmd.command_id,
                            False,
                            "command_rejected",
                            "WARNING",
                            {"command_id": cmd.command_id, "reason": "invalid_payload"},
                        )
                    )
                elif not self.rails[rid].switchable:
                    command_outcomes.append(
                        _CommandOutcome(
                            cmd.command_id,
                            False,
                            "command_rejected",
                            "WARNING",
                            {
                                "command_id": cmd.command_id,
                                "reason": "rail_not_switchable",
                                "rail_id": rid,
                            },
                        )
                    )
                else:
                    rail_enabled[rid] = en
                    command_outcomes.append(
                        _CommandOutcome(
                            cmd.command_id,
                            True,
                            "rail_switch",
                            "INFO",
                            {
                                "command_id": cmd.command_id,
                                "rail_id": rid,
                                "enabled": en,
                            },
                        )
                    )
            elif cmd.kind == "power_cycle_rail":
                rid = cmd.payload.get("rail_id")
                off_s = cmd.payload.get("off_duration_s", 1)
                if (
                    not isinstance(rid, str)
                    or rid not in self.rails
                    or type(off_s) is not int
                    or off_s < 1
                ):
                    command_outcomes.append(
                        _CommandOutcome(
                            cmd.command_id,
                            False,
                            "command_rejected",
                            "WARNING",
                            {"command_id": cmd.command_id, "reason": "invalid_payload"},
                        )
                    )
                elif not self.rails[rid].switchable:
                    command_outcomes.append(
                        _CommandOutcome(
                            cmd.command_id,
                            False,
                            "command_rejected",
                            "WARNING",
                            {
                                "command_id": cmd.command_id,
                                "reason": "rail_not_switchable",
                                "rail_id": rid,
                            },
                        )
                    )
                else:
                    rail_pc[rid] = off_s
                    rail_ocp_tripped[rid] = False
                    rail_ocp_retry[rid] = 0
                    pc_started.append(rid)
                    command_outcomes.append(
                        _CommandOutcome(
                            cmd.command_id,
                            True,
                            "power_cycle_started",
                            "WARNING",
                            {
                                "command_id": cmd.command_id,
                                "rail_id": rid,
                                "off_duration_s": off_s,
                            },
                            power_cycle_rail=rid,
                        )
                    )
            elif cmd.kind == "clear_rail_fault":
                rid = cmd.payload.get("rail_id")
                if not isinstance(rid, str) or rid not in self.rails:
                    command_outcomes.append(
                        _CommandOutcome(
                            cmd.command_id,
                            False,
                            "command_rejected",
                            "WARNING",
                            {"command_id": cmd.command_id, "reason": "invalid_payload"},
                        )
                    )
                else:
                    was_tripped = rail_ocp_tripped[rid]
                    rail_ocp_tripped[rid] = False
                    rail_ocp_retry[rid] = 0
                    if was_tripped and rid not in recovered_ocp:
                        recovered_ocp.append(rid)
                    command_outcomes.append(
                        _CommandOutcome(
                            cmd.command_id,
                            True,
                            "rail_fault_cleared",
                            "INFO",
                            {
                                "command_id": cmd.command_id,
                                "rail_id": rid,
                                "was_tripped": was_tripped,
                            },
                        )
                    )
            elif cmd.kind == "select_mcu":
                target = cmd.payload.get("target")
                mcu = cmd.payload.get("mcu")
                if target not in ("OBC", "ADCS") or mcu not in (1, 2):
                    command_outcomes.append(
                        _CommandOutcome(
                            cmd.command_id,
                            False,
                            "command_rejected",
                            "WARNING",
                            {"command_id": cmd.command_id, "reason": "invalid_payload"},
                        )
                    )
                else:
                    if target == "OBC":
                        obc_mcu = cast(int, mcu)
                    else:
                        adcs_mcu = cast(int, mcu)
                    command_outcomes.append(
                        _CommandOutcome(
                            cmd.command_id,
                            True,
                            "mcu_selected",
                            "INFO",
                            {
                                "command_id": cmd.command_id,
                                "target": target,
                                "mcu": mcu,
                            },
                        )
                    )
            elif cmd.kind == "set_pcdm_mode":
                new_mode = cmd.payload.get("mode")
                if type(new_mode) is not int or new_mode not in (0, 1, 2, 3):
                    command_outcomes.append(
                        _CommandOutcome(
                            cmd.command_id,
                            False,
                            "command_rejected",
                            "WARNING",
                            {"command_id": cmd.command_id, "reason": "invalid_payload"},
                        )
                    )
                else:
                    effective_mode = new_mode
                    command_outcomes.append(
                        _CommandOutcome(
                            cmd.command_id,
                            True,
                            "pcdm_mode_command",
                            "INFO",
                            {"command_id": cmd.command_id, "mode": new_mode},
                        )
                    )
            else:
                command_outcomes.append(
                    _CommandOutcome(
                        cmd.command_id,
                        False,
                        "command_rejected",
                        "WARNING",
                        {"command_id": cmd.command_id, "reason": "unsupported_command"},
                    )
                )

        # 4. Apply PCDM power-supply faults via FaultManager.apply (pure).
        applied = FaultManager.apply(
            faults,
            Hook.POWER_SUPPLY,
            "PCDM",
            {
                "tripped_rails": (),
                "brownout_voltages": {},
            },
        )
        raw_tripped = applied.effective_payload["tripped_rails"]
        raw_brownout = applied.effective_payload["brownout_voltages"]
        if not isinstance(raw_tripped, tuple) or not isinstance(raw_brownout, Mapping):
            raise TypeError("invalid PCDM fault hook payload")
        fault_tripped = frozenset(cast(tuple[str, ...], raw_tripped))
        brownout_voltages: dict[str, float] = {
            str(rid): float(cast(float, val)) for rid, val in raw_brownout.items()
        }

        # 5. Validate request rail IDs and allocate grants by (priority, load_id).
        for req in requests:
            if req.rail_id not in self.rails:
                raise ValueError(f"unknown PCDM rail ID: {req.rail_id}")

        remaining_w = available_external_w if bus_powered else 0.0
        rail_allocated_a: dict[str, float] = {rail_id: 0.0 for rail_id in self.rails}
        newly_tripped: list[str] = []
        grants: dict[str, PowerGrant] = {}
        shed_count = 0
        rng_v = Random(stable_seed(sample_seed, "pcdm_rails", str(k)))
        rail_voltages: dict[str, float] = {}
        for rid in sorted(self.rail_ids):
            spec = self.rails[rid]
            if rid in brownout_voltages:
                rail_voltages[rid] = brownout_voltages[rid]
            elif spec.voltage_min_v == spec.voltage_max_v:
                rail_voltages[rid] = spec.nominal_voltage_v
            else:
                low_mv = round(spec.voltage_min_v * 1000)
                high_mv = round(spec.voltage_max_v * 1000)
                rail_voltages[rid] = rng_v.randint(low_mv, high_mv) / 1000.0

        max_priority = (
            self.mode_thresholds.mode_max_priority[effective_mode]
            if self.mode_thresholds is not None
            else None
        )

        for req in sorted(requests, key=lambda r: (r.priority, r.load_id)):
            rid = req.rail_id
            spec = self.rails[rid]
            rail_v = rail_voltages[rid]
            if not bus_powered:
                reason = "bmm_off" if bmm_off else "insufficient_energy"
                grants[req.load_id] = PowerGrant(
                    req.load_id, rid, False, 0.0, 0.0, reason
                )
                shed_count += 1
            elif rid in fault_tripped:
                grants[req.load_id] = PowerGrant(
                    req.load_id, rid, False, 0.0, 0.0, "pcdm_fault_trip"
                )
                shed_count += 1
            elif rail_ocp_tripped[rid]:
                grants[req.load_id] = PowerGrant(
                    req.load_id, rid, False, 0.0, 0.0, "overcurrent_trip"
                )
                shed_count += 1
            elif rail_pc[rid] > 0:
                grants[req.load_id] = PowerGrant(
                    req.load_id, rid, False, 0.0, 0.0, "power_cycle"
                )
                shed_count += 1
            elif not rail_enabled[rid]:
                grants[req.load_id] = PowerGrant(
                    req.load_id, rid, False, 0.0, 0.0, "rail_disabled"
                )
                shed_count += 1
            elif max_priority is not None and req.priority > max_priority:
                grants[req.load_id] = PowerGrant(
                    req.load_id, rid, False, 0.0, 0.0, "mode_load_shed"
                )
                shed_count += 1
            elif rail_v <= 0.0 or rail_v < req.min_operating_voltage_v:
                grants[req.load_id] = PowerGrant(
                    req.load_id, rid, False, rail_v, 0.0, "undervoltage"
                )
                shed_count += 1
            elif (
                spec.current_limit_a is not None
                and rail_allocated_a[rid] + req.requested_power_w / rail_v
                > spec.current_limit_a + 1e-12
            ):
                # A shared switch opens for every accepted load on the branch.
                # Return the reserved watts before considering later requests.
                for load_id, prior in grants.items():
                    if prior.rail_id == rid and prior.enabled:
                        remaining_w += prior.power_limit_w
                        grants[load_id] = PowerGrant(
                            load_id, rid, False, 0.0, 0.0, "overcurrent_trip"
                        )
                        shed_count += 1
                rail_allocated_a[rid] = 0.0
                rail_ocp_tripped[rid] = True
                rail_ocp_retry[rid] = self.pwr_fault_retry_period_s
                rail_fault_counts[rid] += 1
                if rid not in newly_tripped:
                    newly_tripped.append(rid)
                grants[req.load_id] = PowerGrant(
                    req.load_id, rid, False, 0.0, 0.0, "overcurrent_trip"
                )
                shed_count += 1
            elif req.requested_power_w > remaining_w + 1e-12:
                grants[req.load_id] = PowerGrant(
                    req.load_id, rid, False, rail_v, 0.0, "load_shed"
                )
                shed_count += 1
            else:
                remaining_w = max(0.0, remaining_w - req.requested_power_w)
                rail_allocated_a[rid] += req.requested_power_w / rail_v
                grants[req.load_id] = PowerGrant(
                    req.load_id,
                    rid,
                    True,
                    rail_v,
                    req.requested_power_w,
                    "pcdm_granted",
                )

        # Preserve request insertion order inside PowerGrantSet mapping.
        ordered_grants = {req.load_id: grants[req.load_id] for req in requests}
        plan_reason = "pcdm_reference"
        if not bus_powered:
            plan_reason = "bmm_off" if bmm_off else "insufficient_energy"
        elif shed_count > 0:
            plan_reason = "pcdm_partial_shed"
        plan = PowerGrantSet(
            k, ordered_grants, generation_power_w, total_internal_power_w, plan_reason
        )

        return PcdmFrame(
            k=k,
            plan=plan,
            internal_power_w=pcdm_internal_w,
            raw_3v3=MappingProxyType(dict(raw_3v3)),
            rail_enabled=MappingProxyType(rail_enabled),
            rail_ocp_tripped=MappingProxyType(rail_ocp_tripped),
            rail_ocp_retry_remaining_s=MappingProxyType(rail_ocp_retry),
            rail_fault_counts=MappingProxyType(rail_fault_counts),
            rail_power_cycle_off_s=MappingProxyType(rail_pc),
            newly_tripped_rails=tuple(newly_tripped),
            recovered_ocp_rails=tuple(recovered_ocp),
            fault_tripped_rails=tuple(sorted(fault_tripped)),
            brownout_voltages=MappingProxyType(brownout_voltages),
            power_cycle_restored_rails=tuple(pc_restored),
            power_cycle_started_rails=tuple(pc_started),
            effective_mode=effective_mode,
            mode_changed_from=(
                state.pcdm_op_mode if effective_mode != state.pcdm_op_mode else None
            ),
            obc_mcu_select=obc_mcu,
            adcs_mcu_select=adcs_mcu,
            shed_load_count=shed_count,
            processed_command_ids=tuple(processed),
            command_outcomes=tuple(command_outcomes),
            effects=applied.effects,
        )

    def settle_and_advance(
        self,
        *,
        frame: PcdmFrame,
        state: PcdmState,
        sample_seed: int,
        disturbance_seed: int,
        bmm_unreg_mv: float,
        delivered_load_w: float,
        total_spacecraft_w: float,
        bus_powered: bool,
        actual_draws_by_load: Mapping[str, float],
        faults: FaultContext,
    ) -> PcdmSettlement:
        """Finalize PCDM telemetry, events, ports and next committed state."""
        k = frame.k
        rng_m = Random(stable_seed(sample_seed, "pcdm_reports", str(k)))
        rng_d = Random(stable_seed(disturbance_seed, "pcdm_pcb", str(k)))

        # Compute actual per-rail power delivered from metered PowerDraw objects.
        rail_power_w: dict[str, float] = {rid: 0.0 for rid in self.rails}
        rail_has_enabled_grant: dict[str, bool] = {rid: False for rid in self.rails}
        for load_id, grant in frame.plan.grants.items():
            if grant.enabled:
                rail_has_enabled_grant[grant.rail_id] = True
            rail_power_w[grant.rail_id] += actual_draws_by_load.get(load_id, 0.0)

        # Unregulated input: FullSatDataGeneration cell 9 line 624-626.
        if bus_powered and bmm_unreg_mv > 0:
            pcdm_unreg_mv = max(0.0, bmm_unreg_mv - rng_m.randint(50, 70))
            pcdm_unreg_ma = (
                int(total_spacecraft_w * 1e6 / pcdm_unreg_mv)
                if pcdm_unreg_mv > 0
                else 0
            )
        else:
            pcdm_unreg_mv = 0.0
            pcdm_unreg_ma = 0

        # Build legacy branch voltages/currents (12V + 5V-TK).
        branch_to_rail = {
            spec.legacy_branch: spec
            for spec in self.rails.values()
            if spec.legacy_branch is not None
        }
        telemetry: dict[str, object] = {}
        quality: dict[str, Quality] = {}

        for branch in _LEGACY_12V_BRANCHES:
            v_key = f"EPS_PCDM_V-PS-12V-{branch}"
            i_key = f"EPS_PCDM_I-PS-12V-{branch}"
            spec = branch_to_rail.get(branch)
            if spec is None:
                telemetry[v_key] = None
                telemetry[i_key] = None
                quality[v_key] = Quality.UNSUPPORTED
                quality[i_key] = Quality.UNSUPPORTED
                continue
            rid = spec.rail_id
            active = (
                bus_powered
                and frame.rail_enabled[rid]
                and not frame.rail_ocp_tripped[rid]
                and frame.rail_power_cycle_off_s[rid] == 0
                and rid not in frame.fault_tripped_rails
            )
            if not active:
                v_mv = round(spec.off_voltage_v * 1000) if bus_powered else 0
                i_ma = 0
            elif rid in frame.brownout_voltages:
                v_mv = round(frame.brownout_voltages[rid] * 1000)
                i_ma = round(rail_power_w[rid] * 1e6 / v_mv) if v_mv > 0 else 0
            else:
                low_mv = round(spec.voltage_min_v * 1000)
                high_mv = round(spec.voltage_max_v * 1000)
                v_mv = rng_m.randint(low_mv, high_mv) if low_mv < high_mv else low_mv
                i_ma = round(rail_power_w[rid] * 1e6 / v_mv) if v_mv > 0 else 0
            telemetry[v_key] = v_mv
            telemetry[i_key] = i_ma
            quality[v_key] = Quality.VALID if bus_powered else Quality.INVALID
            quality[i_key] = Quality.VALID if bus_powered else Quality.INVALID

        tk_spec = branch_to_rail.get("5V-TK")
        if tk_spec is None:
            for key in (
                "EPS_PCDM_V-PS-5V-TK",
                "EPS_PCDM_I-PS-5V-TK",
                "EPS_PCDM_TK-ENABLE",
            ):
                telemetry[key] = None
                quality[key] = Quality.UNSUPPORTED
        else:
            rid = tk_spec.rail_id
            active = (
                bus_powered
                and frame.rail_enabled[rid]
                and not frame.rail_ocp_tripped[rid]
                and frame.rail_power_cycle_off_s[rid] == 0
                and rid not in frame.fault_tripped_rails
            )
            if not active:
                v_mv = round(tk_spec.off_voltage_v * 1000) if bus_powered else 0
                i_ma = 0
            elif rid in frame.brownout_voltages:
                v_mv = round(frame.brownout_voltages[rid] * 1000)
                i_ma = round(rail_power_w[rid] * 1e6 / v_mv) if v_mv > 0 else 0
            else:
                low_mv = round(tk_spec.voltage_min_v * 1000)
                high_mv = round(tk_spec.voltage_max_v * 1000)
                v_mv = rng_m.randint(low_mv, high_mv) if low_mv < high_mv else low_mv
                i_ma = round(rail_power_w[rid] * 1e6 / v_mv) if v_mv > 0 else 0
            telemetry["EPS_PCDM_V-PS-5V-TK"] = v_mv
            telemetry["EPS_PCDM_I-PS-5V-TK"] = i_ma
            # Canonical boolean convention (interface-standard.md): True = enabled.
            telemetry["EPS_PCDM_TK-ENABLE"] = active
            for key in (
                "EPS_PCDM_V-PS-5V-TK",
                "EPS_PCDM_I-PS-5V-TK",
                "EPS_PCDM_TK-ENABLE",
            ):
                quality[key] = Quality.VALID if bus_powered else Quality.INVALID

        # Internal 3.3 V rails, MCU temp and PCB walk.
        for key, value in frame.raw_3v3.items():
            telemetry[key] = value if bus_powered else 0
            quality[key] = Quality.VALID if bus_powered else Quality.INVALID

        telemetry["EPS_PCDM_V-UNREG-IN"] = round(pcdm_unreg_mv)
        telemetry["EPS_PCDM_I-UNREG-IN"] = pcdm_unreg_ma
        quality["EPS_PCDM_V-UNREG-IN"] = (
            Quality.VALID if bus_powered else Quality.INVALID
        )
        quality["EPS_PCDM_I-UNREG-IN"] = (
            Quality.VALID if bus_powered else Quality.INVALID
        )

        telemetry["EPS_PCDM_MCU_TEMP"] = rng_m.randint(*PCDM_MCU_RANGE)
        quality["EPS_PCDM_MCU_TEMP"] = Quality.VALID if bus_powered else Quality.INVALID
        for i in range(1, 7):
            key = f"EPS_PCDM_PCB_T{i}"
            telemetry[key] = state.pcdm_pcb_temp_ltu + rng_m.randint(-100, 100) / 100
            quality[key] = Quality.VALID if bus_powered else Quality.INVALID

        telemetry["EPS_PCDM_Primary-Bus"] = state.pcdm_primary_bus
        telemetry["EPS_PCM_OBC-MCU-SEL"] = frame.obc_mcu_select
        telemetry["EPS_PCM_ADCS-MCU-SEL"] = frame.adcs_mcu_select
        telemetry["EPS_PCDM_RESET-COUNT"] = state.pcdm_reset_count
        telemetry["EPS_PCDM_TOTAL-UPTIME"] = state.pcdm_total_uptime
        telemetry["EPS_PCDM_SESSION-UPTIME"] = state.pcdm_session_uptime
        telemetry["EPS_PCDM_FREERTOS-SESSION-TIME"] = state.pcdm_freertos_session_uptime
        for key in (
            "EPS_PCDM_Primary-Bus",
            "EPS_PCM_OBC-MCU-SEL",
            "EPS_PCM_ADCS-MCU-SEL",
            "EPS_PCDM_RESET-COUNT",
            "EPS_PCDM_TOTAL-UPTIME",
            "EPS_PCDM_SESSION-UPTIME",
            "EPS_PCDM_FREERTOS-SESSION-TIME",
        ):
            quality[key] = Quality.VALID if bus_powered else Quality.INVALID

        active_rail_count = sum(
            1
            for rid in self.rails
            if bus_powered
            and frame.rail_enabled[rid]
            and not frame.rail_ocp_tripped[rid]
            and frame.rail_power_cycle_off_s[rid] == 0
            and rid not in frame.fault_tripped_rails
        )
        enabled_rail_count = sum(1 for en in frame.rail_enabled.values() if en)
        ocp_trip_count = sum(1 for t in frame.rail_ocp_tripped.values() if t)
        rail_fault_total = sum(frame.rail_fault_counts.values())

        si_fields: dict[str, object] = {
            "pcdm_internal_power_w": frame.internal_power_w if bus_powered else 0.0,
            "pcdm_delivered_power_w": delivered_load_w,
            "pcdm_unreg_voltage_v": pcdm_unreg_mv / 1000.0,
            "pcdm_unreg_current_a": pcdm_unreg_ma / 1000.0,
            "pcdm_op_mode": frame.effective_mode,
            "pcdm_active_rail_count": active_rail_count,
            "pcdm_shed_load_count": frame.shed_load_count,
            "pcdm_ocp_trip_count": ocp_trip_count,
            "pcdm_rail_enabled_count": enabled_rail_count,
            "pcdm_rail_fault_total": rail_fault_total,
        }
        for key, value in si_fields.items():
            telemetry[key] = value
            quality[key] = Quality.VALID

        # Events & detected fault IDs.
        events: list[Event] = []
        for idx, outcome in enumerate(frame.command_outcomes):
            events.append(
                Event(
                    f"EPS:{k}:pcdm_cmd:{idx}",
                    k,
                    "EPS",
                    "PCDM",
                    outcome.event_kind,
                    outcome.severity,
                    outcome.details,
                )
            )
        for rid in frame.newly_tripped_rails:
            events.append(
                Event(
                    f"EPS:{k}:ocp_trip:{rid}",
                    k,
                    "EPS",
                    f"PCDM.{rid}",
                    "overcurrent_trip",
                    "ERROR",
                    {
                        "rail_id": rid,
                        "fault_count": frame.rail_fault_counts[rid],
                        "retry_period_s": self.pwr_fault_retry_period_s,
                    },
                )
            )
        for rid in frame.recovered_ocp_rails:
            events.append(
                Event(
                    f"EPS:{k}:ocp_recover:{rid}",
                    k,
                    "EPS",
                    f"PCDM.{rid}",
                    "overcurrent_recovered",
                    "INFO",
                    {"rail_id": rid},
                )
            )
        for rid in frame.power_cycle_restored_rails:
            events.append(
                Event(
                    f"EPS:{k}:pc_restore:{rid}",
                    k,
                    "EPS",
                    f"PCDM.{rid}",
                    "power_cycle_restored",
                    "INFO",
                    {"rail_id": rid},
                )
            )
        if frame.mode_changed_from is not None:
            events.append(
                Event(
                    f"EPS:{k}:mode",
                    k,
                    "EPS",
                    "PCDM",
                    "pcdm_mode_changed",
                    "INFO"
                    if frame.effective_mode < frame.mode_changed_from
                    else "WARNING",
                    {
                        "from_mode": frame.mode_changed_from,
                        "to_mode": frame.effective_mode,
                    },
                )
            )

        detected: list[str] = []
        for eff in frame.effects:
            if eff.applied and eff.fault_id not in detected:
                detected.append(eff.fault_id)

        power_cycle_port: PortMessage | None = None
        if frame.power_cycle_started_rails or frame.power_cycle_restored_rails:
            power_cycle_port = PortMessage(
                "EPS",
                k,
                k + 1,
                True,
                Quality.VALID,
                {
                    "started_rails": frame.power_cycle_started_rails,
                    "restored_rails": frame.power_cycle_restored_rails,
                },
            )

        # Advance PCB walk temperature by 1/sqrt(60) per second.
        pcb_delta = rng_d.randint(-1000, 1000) / 1000 / sqrt(_LEGACY_DT)
        next_pcb_temp = min(
            PCDM_PCB_RANGE[1],
            max(PCDM_PCB_RANGE[0], state.pcdm_pcb_temp_ltu + pcb_delta),
        )
        inc = 1 if bus_powered else 0
        next_state = PcdmState(
            rail_enabled=frame.rail_enabled,
            rail_ocp_tripped=frame.rail_ocp_tripped,
            rail_ocp_retry_remaining_s=frame.rail_ocp_retry_remaining_s,
            rail_fault_counts=frame.rail_fault_counts,
            rail_power_cycle_off_s=frame.rail_power_cycle_off_s,
            pcdm_op_mode=frame.effective_mode,
            pcdm_primary_bus=state.pcdm_primary_bus,
            obc_mcu_select=frame.obc_mcu_select,
            adcs_mcu_select=frame.adcs_mcu_select,
            pcdm_reset_count=state.pcdm_reset_count,
            pcdm_total_uptime=state.pcdm_total_uptime + inc,
            pcdm_session_uptime=(state.pcdm_session_uptime + 1) if bus_powered else 0,
            pcdm_freertos_session_uptime=(
                (state.pcdm_freertos_session_uptime + 1) if bus_powered else 0
            ),
            pcdm_pcb_temp_ltu=next_pcb_temp,
            processed_command_ids=frame.processed_command_ids,
        )

        # Suppress unused warning on faults parameter (kept for symmetry with EPS step hook).
        _ = faults
        _ = rail_has_enabled_grant
        return PcdmSettlement(
            telemetry=telemetry,
            quality=quality,
            next_state=next_state,
            events=tuple(events),
            detected_fault_ids=tuple(detected),
            power_cycle_port=power_cycle_port,
            effects=frame.effects,
        )


class StandalonePcdmSupply:
    """PowerSupply adapter wrapping PcdmController for standalone distribution tests."""

    def __init__(
        self,
        rails: Sequence[PcdmRailSpec],
        *,
        available_external_w: float = 100.0,
        pack_voltage_v: float = 16.0,
        pwr_fault_retry_period_s: int = PCDM_DEFAULT_RETRY_PERIOD_S,
        mode_thresholds: PcdmModeThresholds | None = None,
        seed: int = 0,
    ) -> None:
        require_number(available_external_w, "available_external_w", minimum=0.0)
        require_number(pack_voltage_v, "pack_voltage_v", minimum=0.0)
        self.controller = PcdmController(
            rails,
            pwr_fault_retry_period_s=pwr_fault_retry_period_s,
            mode_thresholds=mode_thresholds,
        )
        self.available_external_w = float(available_external_w)
        self.pack_voltage_v = float(pack_voltage_v)
        self.state = self.controller.initial_state()
        self.seed = seed
        self.last_frame: PcdmFrame | None = None

    def resolve_power(
        self,
        context: StepContext,
        attitude_truth_at_k: AttitudeTruth | None,
        requests: tuple[LoadRequest, ...],
        commands: tuple[Command, ...],
        subsystem_health: Mapping[str, HealthReport],
        faults: FaultContext,
    ) -> PowerGrantSet:
        _ = (attitude_truth_at_k, subsystem_health)
        internal_w, raw_3v3 = self.controller.internal_power_and_raw(
            self.seed, context.t_s
        )
        frame = self.controller.plan(
            k=context.t_s,
            state=self.state,
            sample_seed=self.seed,
            requests=requests,
            commands=commands,
            faults=faults,
            bus_powered=self.pack_voltage_v > 0.0,
            bmm_off=False,
            pack_voltage_v=self.pack_voltage_v,
            available_external_w=self.available_external_w,
            generation_power_w=None,
            total_internal_power_w=internal_w,
            pcdm_internal_w=internal_w,
            raw_3v3=raw_3v3,
        )
        self.last_frame = frame
        return frame.plan

    def advance(
        self,
        *,
        actual_draws_by_load: Mapping[str, float],
        faults: FaultContext,
    ) -> PcdmSettlement:
        if self.last_frame is None:
            raise RuntimeError("call resolve_power before advance")
        frame = self.last_frame
        delivered_w = sum(actual_draws_by_load.values())
        settlement = self.controller.settle_and_advance(
            frame=frame,
            state=self.state,
            sample_seed=self.seed,
            disturbance_seed=self.seed,
            bmm_unreg_mv=self.pack_voltage_v * 1000.0,
            delivered_load_w=delivered_w,
            total_spacecraft_w=delivered_w + frame.internal_power_w,
            bus_powered=self.pack_voltage_v > 0.0,
            actual_draws_by_load=actual_draws_by_load,
            faults=faults,
        )
        self.state = settlement.next_state
        self.last_frame = None
        return settlement
