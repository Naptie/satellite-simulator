"""Shared types and validation for the one-second simulator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from hashlib import sha256
from math import isclose, isfinite
from numbers import Real
from random import Random
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, overload, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from .environment import EnvironmentState
    from .faults import FaultContext, FaultEffect


MODULE_ORDER = ("COMM", "OBC", "ADCS", "EPS")
DT_S = 1.0
SCHEMA_VERSION = "1.1"
Vector = NDArray[np.float64]


class Quality(StrEnum):
    VALID = "VALID"
    DEGRADED = "DEGRADED"
    STALE = "STALE"
    INVALID = "INVALID"
    UNSUPPORTED = "UNSUPPORTED"


class Frame(StrEnum):
    GCRF = "GCRF"
    TEME = "TEME"
    ITRF = "ITRF"


def require_int(value: int, name: str, *, minimum: int | None = None) -> None:
    if type(value) is not int or (minimum is not None and value < minimum):
        bound = "" if minimum is None else f" >= {minimum}"
        raise ValueError(f"{name} must be an integer{bound}")


def require_number(value: float, name: str, *, minimum: float | None = None) -> None:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not isfinite(value)
        or (minimum is not None and value < minimum)
    ):
        bound = "" if minimum is None else f" >= {minimum}"
        raise ValueError(f"{name} must be a finite number{bound}")


def require_utc(value: datetime, name: str = "timestamp_utc") -> None:
    if not isinstance(value, datetime) or value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be a timezone-aware UTC datetime")


def _immutable_array(array: NDArray) -> NDArray:
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def vector(value: ArrayLike, name: str, *, length: int = 3) -> Vector:
    arr = np.asarray(value)
    if arr.shape != (length,) or arr.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a finite numeric vector of shape ({length},)")
    arr = arr.astype(np.float64, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite")
    return _immutable_array(arr)


def unit_vector(
    value: ArrayLike, name: str, *, length: int, tolerance: float
) -> Vector:
    require_number(tolerance, "normalization tolerance", minimum=0)
    if tolerance >= 1:
        raise ValueError("normalization tolerance must be less than one")
    arr = vector(value, name, length=length)
    if not isclose(float(np.linalg.norm(arr)), 1.0, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{name} must have norm one within {tolerance}")
    return arr


@overload
def freeze(value: Mapping[str, object]) -> Mapping[str, object]: ...
@overload
def freeze(value: object) -> object: ...
def freeze(value: object) -> object:
    """Detach public data from mutable model-owned containers."""
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("shared mappings require string keys")
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf" or not np.isfinite(value).all():
            raise ValueError("shared arrays must be numeric and finite")
        return _immutable_array(value)
    if isinstance(value, np.generic):
        return freeze(value.item())
    if value is None or isinstance(
        value, (str, bool, int, float, datetime, Command, Packet, PacketReceipt)
    ):
        if isinstance(value, float) and not isfinite(value):
            raise ValueError("shared values must be finite")
        if isinstance(value, datetime):
            require_utc(value)
        return value
    raise TypeError(f"unsupported shared value: {type(value).__name__}")


def stable_seed(seed: int, *identifiers: str | None) -> int:
    key = repr((seed, *identifiers)).encode("utf-8")
    return int.from_bytes(sha256(key).digest(), "big")


class RandomStreams:
    NAMES = ("initial", "measurement", "disturbance")

    def __init__(self, seed: int, module_id: str):
        require_int(seed, "seed")
        self.initial, self.measurement, self.disturbance = (
            Random(stable_seed(seed, "module", module_id, name)) for name in self.NAMES
        )

    def get_state(self) -> Mapping[str, tuple]:
        return MappingProxyType(
            {name: getattr(self, name).getstate() for name in self.NAMES}
        )

    def set_state(self, state: Mapping[str, tuple]) -> None:
        if set(state) != set(self.NAMES):
            raise ValueError("random snapshot must include all three model streams")
        for name in self.NAMES:
            getattr(self, name).setstate(state[name])


@dataclass(frozen=True, slots=True)
class ParameterSource:
    source: str
    variable: str
    unit: str

    def __post_init__(self):
        if not all((self.source, self.variable, self.unit)):
            raise ValueError("parameter provenance requires source, variable and unit")


@dataclass(frozen=True, slots=True)
class ModuleConfig:
    module_id: str
    model_id: str
    schema_version: str = SCHEMA_VERSION
    parameters: Mapping[str, object] = field(default_factory=dict)
    parameter_sources: Mapping[str, ParameterSource] = field(default_factory=dict)
    initial_conditions: Mapping[str, object] = field(default_factory=dict)
    noise_config: Mapping[str, object] = field(default_factory=dict)
    power_ports: tuple[str, ...] = ()
    required_environment_fields: tuple[str, ...] = ()
    telemetry_units: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if (
            self.module_id not in MODULE_ORDER
            or not self.model_id
            or not self.schema_version
        ):
            raise ValueError(
                "module configuration requires a known module, model and schema"
            )
        if self.parameters.keys() != self.parameter_sources.keys() or not all(
            isinstance(source, ParameterSource)
            for source in self.parameter_sources.values()
        ):
            raise ValueError(
                f"{self.module_id}: each parameter needs explicit provenance"
            )
        for key in ("parameters", "initial_conditions", "noise_config"):
            object.__setattr__(self, key, freeze(getattr(self, key)))
        object.__setattr__(
            self, "parameter_sources", MappingProxyType(dict(self.parameter_sources))
        )
        if any(
            not isinstance(key, str) or not key or not isinstance(unit, str) or not unit
            for key, unit in self.telemetry_units.items()
        ):
            raise ValueError(
                f"{self.module_id}: telemetry units must map field names to nonempty strings"
            )
        object.__setattr__(
            self, "telemetry_units", MappingProxyType(dict(self.telemetry_units))
        )
        for key in ("power_ports", "required_environment_fields"):
            values = tuple(getattr(self, key))
            if len(set(values)) != len(values) or any(not item for item in values):
                raise ValueError(f"{self.module_id}: {key} must contain unique names")
            object.__setattr__(self, key, values)


@dataclass(frozen=True, slots=True)
class StepContext:
    run_id: str
    step_index: int
    t_s: int
    timestamp_utc: datetime
    environment: EnvironmentState
    dt_s: float = DT_S

    def __post_init__(self):
        require_int(self.step_index, "step_index", minimum=0)
        require_int(self.t_s, "t_s", minimum=0)
        require_utc(self.timestamp_utc)
        require_number(self.dt_s, "dt_s")
        if not self.run_id or self.step_index != self.t_s or self.dt_s != DT_S:
            raise ValueError(
                "step context must identify one second on the master clock"
            )
        if (self.environment.t_s, self.environment.timestamp_utc) != (
            self.t_s,
            self.timestamp_utc,
        ):
            raise ValueError("environment sample time does not match the master clock")


@dataclass(frozen=True, slots=True)
class Command:
    command_id: str
    source: str
    target: str
    kind: str
    issued_t_s: int
    execute_at_s: int
    expires_at_s: int | None = None
    payload: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if not all((self.command_id, self.source, self.target, self.kind)):
            raise ValueError("command must identify its source, target, ID and kind")
        require_int(self.issued_t_s, "issued_t_s", minimum=0)
        require_int(self.execute_at_s, "execute_at_s", minimum=self.issued_t_s)
        if self.expires_at_s is not None:
            require_int(self.expires_at_s, "expires_at_s", minimum=self.execute_at_s)
        object.__setattr__(self, "payload", freeze(self.payload))


@dataclass(frozen=True, slots=True)
class Packet:
    packet_id: str
    source: str
    destination: str
    created_t_s: int
    size_bytes: int
    payload: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        require_int(self.created_t_s, "packet created_t_s", minimum=0)
        require_int(self.size_bytes, "packet size_bytes", minimum=1)
        if not all((self.packet_id, self.source, self.destination)):
            raise ValueError("packet requires an ID, source and destination")
        object.__setattr__(self, "payload", freeze(self.payload))


@dataclass(frozen=True, slots=True)
class PacketReceipt:
    packet_id: str
    status: str
    transmitted_bytes: int
    sample_t_s: int
    reason: str

    def __post_init__(self):
        require_int(self.transmitted_bytes, "transmitted_bytes", minimum=0)
        require_int(self.sample_t_s, "receipt sample_t_s", minimum=0)
        if not all((self.packet_id, self.status, self.reason)):
            raise ValueError("packet receipt requires an ID, status and reason")


@dataclass(frozen=True, slots=True)
class Message:
    source: str
    sample_t_s: int
    available_t_s: int
    valid: bool
    quality: Quality

    def __post_init__(self):
        require_int(self.sample_t_s, "sample_t_s", minimum=0)
        require_int(self.available_t_s, "available_t_s", minimum=self.sample_t_s)
        object.__setattr__(self, "quality", Quality(self.quality))
        if (
            not self.source
            or type(self.valid) is not bool
            or self.valid != (self.quality in (Quality.VALID, Quality.DEGRADED))
        ):
            raise ValueError("message source, validity and quality must agree")


@dataclass(frozen=True, slots=True)
class PortMessage(Message):
    payload: object

    def __post_init__(self):
        Message.__post_init__(self)
        object.__setattr__(self, "payload", freeze(self.payload))


@dataclass(frozen=True, slots=True)
class HealthReport(Message):
    module_id: str
    responsive: bool
    operating_state: str
    heartbeat_counter: int
    reset_count: int

    def __post_init__(self):
        Message.__post_init__(self)
        if (
            self.source != self.module_id
            or type(self.responsive) is not bool
            or not self.operating_state
        ):
            raise ValueError("invalid health report")
        require_int(self.heartbeat_counter, "heartbeat_counter", minimum=0)
        require_int(self.reset_count, "reset_count", minimum=0)


@dataclass(frozen=True, slots=True)
class NavigationSample(Message):
    reported_time_utc: datetime | None
    gps_week: int | None
    gps_tow_ms: int | None
    position_m: Vector | None
    velocity_m_s: Vector | None
    frame: Frame
    position_valid: bool
    velocity_valid: bool
    lock_state: str

    def __post_init__(self):
        Message.__post_init__(self)
        object.__setattr__(self, "frame", Frame(self.frame))
        if not self.lock_state:
            raise ValueError("navigation must declare its lock state")
        if self.reported_time_utc is not None:
            require_utc(self.reported_time_utc, "reported_time_utc")
        if (self.gps_week is None) != (self.gps_tow_ms is None):
            raise ValueError("GPS week and time of week must be supplied together")
        if self.gps_week is not None:
            require_int(self.gps_week, "gps_week", minimum=0)
        if self.gps_tow_ms is not None:
            require_int(self.gps_tow_ms, "gps_tow_ms", minimum=0)
            if self.gps_tow_ms >= 604_800_000:
                raise ValueError(
                    "GPS time of week must be less than a week in milliseconds"
                )
        for name, valid in (
            ("position_m", self.position_valid),
            ("velocity_m_s", self.velocity_valid),
        ):
            value = getattr(self, name)
            if type(valid) is not bool or (valid and (value is None or not self.valid)):
                raise ValueError(
                    f"{name} validity disagrees with the navigation sample"
                )
            if value is not None:
                object.__setattr__(self, name, vector(value, name))


@dataclass(frozen=True, slots=True)
class AttitudeTruth:
    state_t_s: int
    q_gcrf_to_body_xyzw: Vector
    omega_body_rad_s: Vector
    quaternion_norm_tolerance: float

    def __post_init__(self):
        require_int(self.state_t_s, "state_t_s", minimum=0)
        name = "q_gcrf_to_body_xyzw"
        object.__setattr__(
            self,
            name,
            unit_vector(
                self.q_gcrf_to_body_xyzw,
                name,
                length=4,
                tolerance=self.quaternion_norm_tolerance,
            ),
        )
        object.__setattr__(
            self, "omega_body_rad_s", vector(self.omega_body_rad_s, "omega_body_rad_s")
        )


@dataclass(frozen=True, slots=True)
class Event:
    event_id: str
    t_s: int
    module_id: str
    component_id: str
    kind: str
    severity: str
    details: Mapping[str, object] = field(default_factory=dict)
    cause_fault_ids: tuple[str, ...] = ()

    def __post_init__(self):
        require_int(self.t_s, "event time", minimum=0)
        if not all(
            (self.event_id, self.module_id, self.component_id, self.kind, self.severity)
        ):
            raise ValueError(
                "event requires an ID, owner, component, kind and severity"
            )
        object.__setattr__(self, "details", freeze(self.details))
        object.__setattr__(self, "cause_fault_ids", tuple(self.cause_fault_ids))


@dataclass(frozen=True, slots=True)
class LoadRequest:
    load_id: str
    owner: str
    rail_id: str
    requested_power_w: float
    min_operating_voltage_v: float
    priority: int

    def __post_init__(self):
        if (
            self.owner not in (*MODULE_ORDER, "PAYLOAD")
            or not self.load_id
            or not self.rail_id
        ):
            raise ValueError("load request requires a known owner, ID and rail")
        if self.owner == "PAYLOAD" and not self.load_id.startswith("PAYLOAD."):
            raise ValueError("payload load IDs must start with PAYLOAD.")
        require_number(self.requested_power_w, "requested_power_w", minimum=0)
        require_number(
            self.min_operating_voltage_v, "min_operating_voltage_v", minimum=0
        )
        require_int(self.priority, "priority")


@dataclass(frozen=True, slots=True)
class PowerGrant:
    load_id: str
    rail_id: str
    enabled: bool
    voltage_v: float
    power_limit_w: float
    reason: str

    def __post_init__(self):
        require_number(self.voltage_v, "voltage_v", minimum=0)
        require_number(self.power_limit_w, "power_limit_w", minimum=0)
        if (
            not all((self.load_id, self.rail_id, self.reason))
            or type(self.enabled) is not bool
        ):
            raise ValueError("invalid power grant")
        if (not self.enabled and self.power_limit_w != 0) or (
            self.enabled and self.voltage_v <= 0
        ):
            raise ValueError(f"{self.load_id}: power grant conflicts with rail state")


@dataclass(frozen=True, slots=True)
class PowerDraw:
    load_id: str
    interval_start_s: int
    interval_end_s: int
    interval_mean_power_w: float
    interval_mean_current_a: float

    def __post_init__(self):
        require_int(self.interval_start_s, "interval_start_s", minimum=0)
        require_int(self.interval_end_s, "interval_end_s", minimum=1)
        if not self.load_id or self.interval_end_s != self.interval_start_s + 1:
            raise ValueError("power draw must cover one second and identify its load")
        require_number(self.interval_mean_power_w, "interval_mean_power_w", minimum=0)
        require_number(
            self.interval_mean_current_a, "interval_mean_current_a", minimum=0
        )


@dataclass(frozen=True, slots=True)
class PowerGrantSet:
    step_index: int
    grants: Mapping[str, PowerGrant]
    generation_power_w: float | None
    internal_power_budget_w: float | None
    reason: str

    def __post_init__(self):
        require_int(self.step_index, "step_index", minimum=0)
        for name in ("generation_power_w", "internal_power_budget_w"):
            if (value := getattr(self, name)) is not None:
                require_number(value, name, minimum=0)
        if not self.reason or any(
            key != grant.load_id for key, grant in self.grants.items()
        ):
            raise ValueError("invalid power plan")
        object.__setattr__(self, "grants", MappingProxyType(dict(self.grants)))


PublicPort = Message | AttitudeTruth
ModuleState = Mapping[str, object]


@dataclass(frozen=True, slots=True)
class ModuleSnapshot:
    module_id: str
    state_t_s: int
    state: ModuleState
    next_ports: Mapping[str, PublicPort]
    rng_state: Mapping[str, tuple]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        require_int(self.state_t_s, "state_t_s", minimum=0)
        object.__setattr__(self, "state", freeze(self.state))
        object.__setattr__(self, "next_ports", MappingProxyType(dict(self.next_ports)))
        object.__setattr__(self, "rng_state", freeze(self.rng_state))


@dataclass(frozen=True, slots=True)
class ModuleInputs:
    commands: tuple[Command, ...] = ()
    power_grants: Mapping[str, PowerGrant] = field(default_factory=dict)
    previous_ports: Mapping[str, Mapping[str, PublicPort]] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "commands", tuple(self.commands))
        object.__setattr__(
            self, "power_grants", MappingProxyType(dict(self.power_grants))
        )
        object.__setattr__(
            self,
            "previous_ports",
            MappingProxyType(
                {
                    key: MappingProxyType(dict(ports))
                    for key, ports in self.previous_ports.items()
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class EpsInputs(ModuleInputs):
    attitude_truth_at_k: AttitudeTruth | None = None
    load_requests: tuple[LoadRequest, ...] = ()
    actual_power_draws: tuple[PowerDraw, ...] = ()
    subsystem_health: Mapping[str, HealthReport] = field(default_factory=dict)
    power_plan: PowerGrantSet | None = None

    def __post_init__(self):
        ModuleInputs.__post_init__(self)
        object.__setattr__(self, "load_requests", tuple(self.load_requests))
        object.__setattr__(self, "actual_power_draws", tuple(self.actual_power_draws))
        object.__setattr__(
            self, "subsystem_health", MappingProxyType(dict(self.subsystem_health))
        )


@dataclass(frozen=True, slots=True)
class StepResult:
    module_id: str
    sample_t_s: int
    state_t_s: int
    telemetry: Mapping[str, object]
    quality: Mapping[str, Quality]
    next_state: ModuleState
    next_ports: Mapping[str, PublicPort] = field(default_factory=dict)
    power_draws: tuple[PowerDraw, ...] = ()
    events: tuple[Event, ...] = ()
    fault_effects: tuple[FaultEffect, ...] = ()
    detected_fault_ids: tuple[str, ...] = ()

    def __post_init__(self):
        require_int(self.sample_t_s, "sample_t_s", minimum=0)
        require_int(self.state_t_s, "state_t_s", minimum=1)
        if (
            self.state_t_s != self.sample_t_s + 1
            or self.telemetry.keys() != self.quality.keys()
        ):
            raise ValueError(
                "step result requires next-second state and quality for every telemetry field"
            )
        quality = {key: Quality(value) for key, value in self.quality.items()}
        for key, value in self.telemetry.items():
            if not key or (
                value is None and quality[key] in (Quality.VALID, Quality.DEGRADED)
            ):
                raise ValueError(f"{self.module_id}: invalid quality for {key!r}")
            if value is not None and quality[key] == Quality.UNSUPPORTED:
                raise ValueError(
                    f"{self.module_id}: unsupported telemetry {key!r} must be None"
                )
        object.__setattr__(self, "quality", MappingProxyType(quality))
        object.__setattr__(self, "telemetry", freeze(self.telemetry))
        object.__setattr__(self, "next_state", freeze(self.next_state))
        object.__setattr__(self, "next_ports", MappingProxyType(dict(self.next_ports)))
        for key in ("power_draws", "events", "fault_effects", "detected_fault_ids"):
            object.__setattr__(self, key, tuple(getattr(self, key)))


class Module(Protocol):
    def initialize(
        self,
        config: ModuleConfig,
        rng: RandomStreams,
        initial_state: ModuleState | None = None,
    ) -> ModuleSnapshot: ...

    def get_state(self) -> ModuleSnapshot: ...

    def estimate_power(
        self, context: StepContext, inputs: ModuleInputs, faults: FaultContext
    ) -> Sequence[LoadRequest]: ...

    def step(
        self, context: StepContext, inputs: ModuleInputs, faults: FaultContext
    ) -> StepResult: ...

    def commit(self, result: StepResult) -> ModuleSnapshot: ...

    def reset(
        self, initial_state: ModuleSnapshot | ModuleState | None = None
    ) -> ModuleSnapshot: ...


@runtime_checkable
class PowerSupply(Protocol):
    def resolve_power(
        self,
        context: StepContext,
        attitude_truth_at_k: AttitudeTruth | None,
        requests: tuple[LoadRequest, ...],
        commands: tuple[Command, ...],
        subsystem_health: Mapping[str, HealthReport],
        faults: FaultContext,
    ) -> PowerGrantSet: ...


class EpsModule(Module, PowerSupply, Protocol):
    pass
