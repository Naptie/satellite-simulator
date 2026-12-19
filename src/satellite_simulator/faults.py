"""Time-triggered, owner-scoped fault registration and application."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from random import Random
from types import MappingProxyType

import numpy as np

from .interfaces import (
    MODULE_ORDER,
    SCHEMA_VERSION,
    Event,
    StepContext,
    StepResult,
    freeze,
    require_int,
    require_number,
    stable_seed,
)


class Hook(StrEnum):
    COMPONENT_STATE = "component_state"
    COMMAND = "command"
    SENSOR_OUTPUT = "sensor_output"
    ACTUATOR_INPUT = "actuator_input"
    GENERATION = "generation"
    POWER_SUPPLY = "power_supply"
    LINK = "link"
    TELEMETRY = "telemetry"


class EffectDomain(StrEnum):
    PHYSICAL = "PHYSICAL"
    MEASUREMENT = "MEASUREMENT"
    LINK = "LINK"
    TELEMETRY = "TELEMETRY"


class Recovery(StrEnum):
    AUTO = "AUTO"
    RESET_REQUIRED = "RESET_REQUIRED"
    LATCHED = "LATCHED"


class Composition(StrEnum):
    EXCLUSIVE = "EXCLUSIVE"
    ADD = "ADD"
    MULTIPLY = "MULTIPLY"


@dataclass(frozen=True, slots=True)
class FaultSpec:
    fault_id: str
    target_module: str
    target_component: str
    fault_type: str
    effect_domain: EffectDomain
    hook: Hook
    start_s: int
    duration_s: int
    parameters: Mapping[str, object] = field(default_factory=dict)
    recovery: Recovery = Recovery.AUTO
    priority: int = 0
    composition: Composition = Composition.EXCLUSIVE
    seed_key: str | None = None

    def __post_init__(self):
        if self.target_module not in MODULE_ORDER or not all(
            (self.fault_id, self.target_component, self.fault_type)
        ):
            raise ValueError("fault requires an ID, type, module and component")
        require_int(self.start_s, "fault start_s", minimum=0)
        require_int(self.duration_s, "fault duration_s", minimum=1)
        require_int(self.priority, "fault priority")
        for key, enum in (
            ("effect_domain", EffectDomain),
            ("hook", Hook),
            ("recovery", Recovery),
            ("composition", Composition),
        ):
            object.__setattr__(self, key, enum(getattr(self, key)))
        object.__setattr__(self, "parameters", freeze(self.parameters))
        if self.seed_key is None:
            object.__setattr__(self, "seed_key", self.fault_id)
        elif not self.seed_key:
            raise ValueError("fault seed_key cannot be empty")

    @property
    def end_s(self) -> int:
        return self.start_s + self.duration_s


Payload = Mapping[str, object]
Handler = Callable[[Payload, Payload, Random], Payload]


@dataclass(frozen=True, slots=True)
class FaultDefinition:
    fault_type: str
    target_module: str
    components: frozenset[str]
    effect_domain: EffectDomain
    hook: Hook
    affected_fields: frozenset[str]
    validate_parameters: Callable[[Payload], None]
    handler: Handler
    composition: Composition = Composition.EXCLUSIVE
    supported_recovery: frozenset[Recovery] = frozenset({Recovery.AUTO})
    model_version: str = SCHEMA_VERSION

    def __post_init__(self):
        object.__setattr__(self, "components", frozenset(self.components))
        object.__setattr__(self, "affected_fields", frozenset(self.affected_fields))
        object.__setattr__(self, "effect_domain", EffectDomain(self.effect_domain))
        object.__setattr__(self, "hook", Hook(self.hook))
        object.__setattr__(self, "composition", Composition(self.composition))
        object.__setattr__(
            self,
            "supported_recovery",
            frozenset(map(Recovery, self.supported_recovery)),
        )
        if (
            not self.fault_type
            or not self.model_version
            or self.target_module not in MODULE_ORDER
            or not self.components
            or not self.affected_fields
            or not all(self.components | self.affected_fields)
        ):
            raise ValueError(
                "fault definition requires a type, owner, components and fields"
            )
        allowed = {
            Hook.SENSOR_OUTPUT: EffectDomain.MEASUREMENT,
            Hook.LINK: EffectDomain.LINK,
            Hook.TELEMETRY: EffectDomain.TELEMETRY,
        }
        if allowed.get(self.hook, EffectDomain.PHYSICAL) != self.effect_domain:
            raise ValueError(f"{self.fault_type}: domain does not match hook")


@dataclass(frozen=True, slots=True)
class FaultEffect:
    fault_id: str
    hook: Hook
    component_id: str
    applied: bool
    reason: str
    affected_fields: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "hook", Hook(self.hook))
        object.__setattr__(self, "affected_fields", tuple(self.affected_fields))
        if not self.reason or self.applied != bool(self.affected_fields):
            raise ValueError(
                "fault effect must explain whether it modified declared fields"
            )


@dataclass(frozen=True, slots=True)
class FaultApplication:
    effective_payload: Payload
    effects: tuple[FaultEffect, ...]


@dataclass(frozen=True, slots=True)
class FaultContext:
    module_id: str
    t_s: int
    active_specs: tuple[FaultSpec, ...]
    entered_fault_ids: tuple[str, ...]
    exited_fault_ids: tuple[str, ...]
    _seed: int = field(repr=False)
    _definitions: Mapping[str, FaultDefinition] = field(repr=False)


@dataclass(frozen=True, slots=True)
class FaultFrame:
    t_s: int
    active_specs: tuple[FaultSpec, ...]
    events: tuple[Event, ...]


@dataclass(frozen=True, slots=True)
class FaultStepRecord:
    scheduled_active_fault_ids: tuple[str, ...]
    applied_fault_ids: tuple[str, ...]
    detected_fault_ids: tuple[str, ...]
    labels: Mapping[str, bool]
    effects: tuple[FaultEffect, ...]
    events: tuple[Event, ...]


def _equal(left, right) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return bool(np.array_equal(left, right))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _equal(left[key], right[key]) for key in left
        )
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(
            _equal(a, b) for a, b in zip(left, right)
        )
    return bool(left == right)


class FaultManager:
    def __init__(self, seed: int):
        require_int(seed, "fault seed")
        self.seed = seed
        self._definitions: dict[str, FaultDefinition] = {}
        self._specs: tuple[FaultSpec, ...] = ()
        self._by_id: dict[str, FaultSpec] = {}
        self._edges: dict[int, tuple[Event, ...]] = {}
        self._frame: FaultFrame | None = None
        self._next_step = 0
        self._configured = False

    def register(self, definition: FaultDefinition) -> None:
        if self._configured or definition.fault_type in self._definitions:
            raise ValueError(
                f"cannot register {definition.fault_type!r} in this registry"
            )
        self._definitions[definition.fault_type] = definition

    def definition_manifest(self) -> Mapping[str, object]:
        return {
            kind: {
                "model_version": definition.model_version,
                "target_module": definition.target_module,
                "components": definition.components,
                "hook": definition.hook,
                "domain": definition.effect_domain,
                "affected_fields": definition.affected_fields,
                "composition": definition.composition,
                "recovery": definition.supported_recovery,
            }
            for kind, definition in self._definitions.items()
        }

    def configure(self, specs: Sequence[FaultSpec]) -> None:
        if self._configured:
            raise RuntimeError("fault manager is already configured")
        checked: dict[str, FaultSpec] = {}
        edges: dict[int, list[Event]] = {}
        for spec in sorted(specs, key=lambda item: (item.priority, item.fault_id)):
            if spec.fault_id in checked:
                raise ValueError(f"duplicate fault ID: {spec.fault_id}")
            definition = self._definitions.get(spec.fault_type)
            if definition is None:
                raise ValueError(f"unregistered fault type: {spec.fault_type}")
            if (
                spec.target_module != definition.target_module
                or spec.target_component not in definition.components
                or spec.effect_domain != definition.effect_domain
                or spec.hook != definition.hook
                or spec.composition != definition.composition
            ):
                raise ValueError(
                    f"{spec.fault_id}: target, hook, domain or composition does not match its definition"
                )
            if (
                spec.recovery != Recovery.AUTO
                or spec.recovery not in definition.supported_recovery
            ):
                raise ValueError(
                    f"{spec.fault_id}: recovery {spec.recovery} is not implemented"
                )
            definition.validate_parameters(spec.parameters)
            for other in checked.values():
                if (
                    (other.target_module, other.target_component, other.hook)
                    != (spec.target_module, spec.target_component, spec.hook)
                    or max(other.start_s, spec.start_s) >= min(other.end_s, spec.end_s)
                    or not (
                        self._definitions[other.fault_type].affected_fields
                        & definition.affected_fields
                    )
                ):
                    continue
                if (
                    spec.composition == Composition.EXCLUSIVE
                    or spec.composition != other.composition
                ):
                    raise ValueError(
                        f"incompatible overlapping faults: {other.fault_id}, {spec.fault_id}"
                    )
            checked[spec.fault_id] = spec
            for second, kind in (
                (spec.start_s, "fault_enter"),
                (spec.end_s, "fault_exit"),
            ):
                edges.setdefault(second, []).append(
                    Event(
                        f"{kind}:{spec.fault_id}",
                        second,
                        spec.target_module,
                        spec.target_component,
                        kind,
                        "INFO",
                        cause_fault_ids=(spec.fault_id,),
                    )
                )
        self._by_id = checked
        self._specs = tuple(checked.values())
        self._edges = {key: tuple(value) for key, value in edges.items()}
        self._configured = True

    def begin_step(self, context: StepContext) -> FaultFrame:
        if (
            not self._configured
            or self._frame is not None
            or context.step_index != self._next_step
        ):
            raise RuntimeError("fault manager requires the next unopened master step")
        self._frame = FaultFrame(
            context.t_s,
            tuple(
                spec for spec in self._specs if spec.start_s <= context.t_s < spec.end_s
            ),
            self._edges.get(context.t_s, ()),
        )
        return self._frame

    def for_module(self, frame: FaultFrame, module_id: str) -> FaultContext:
        if frame is not self._frame or module_id not in MODULE_ORDER:
            raise ValueError(
                "fault context must refer to the current frame and a known module"
            )
        specs = tuple(
            spec for spec in frame.active_specs if spec.target_module == module_id
        )
        return FaultContext(
            module_id,
            frame.t_s,
            specs,
            tuple(
                event.cause_fault_ids[0]
                for event in frame.events
                if event.module_id == module_id and event.kind == "fault_enter"
            ),
            tuple(
                event.cause_fault_ids[0]
                for event in frame.events
                if event.module_id == module_id and event.kind == "fault_exit"
            ),
            self.seed,
            MappingProxyType(
                {spec.fault_type: self._definitions[spec.fault_type] for spec in specs}
            ),
        )

    @staticmethod
    def apply(
        context: FaultContext, hook: Hook, component_id: str, nominal: Payload
    ) -> FaultApplication:
        hook = Hook(hook)
        effective = freeze(nominal)
        effects = []
        for spec in context.active_specs:
            if spec.hook != hook or spec.target_component != component_id:
                continue
            definition = context._definitions[spec.fault_type]
            rng = Random(
                stable_seed(
                    context._seed,
                    "fault",
                    spec.fault_id,
                    spec.seed_key,
                    str(context.t_s),
                )
            )
            patch = dict(definition.handler(effective, spec.parameters, rng))
            if (
                not patch.keys() <= definition.affected_fields
                or not patch.keys() <= effective.keys()
            ):
                raise ValueError(
                    f"{spec.fault_id}: handler changed undeclared or unavailable fields"
                )
            changed = tuple(
                sorted(
                    key
                    for key, value in patch.items()
                    if not _equal(effective[key], value)
                )
            )
            effective = freeze({**effective, **patch})
            effects.append(
                FaultEffect(
                    spec.fault_id,
                    hook,
                    component_id,
                    bool(changed),
                    "applied" if changed else "no_change",
                    changed,
                )
            )
        return FaultApplication(effective, tuple(effects))

    def preview_step(self, results: Sequence[StepResult]) -> FaultStepRecord:
        if self._frame is None:
            raise RuntimeError("no open fault frame")
        active = {spec.fault_id: spec for spec in self._frame.active_specs}
        effects: dict[str, list[FaultEffect]] = {}
        detected = set()
        for result in results:
            for effect in result.fault_effects:
                spec = active.get(effect.fault_id)
                if (
                    spec is None
                    or spec.target_module != result.module_id
                    or spec.hook != effect.hook
                    or spec.target_component != effect.component_id
                    or not set(effect.affected_fields)
                    <= self._definitions[spec.fault_type].affected_fields
                ):
                    raise ValueError(
                        f"{result.module_id}: invalid fault effect {effect.fault_id}"
                    )
                group = effects.setdefault(effect.fault_id, [])
                if effect not in group:
                    group.append(effect)
            detected.update(result.detected_fault_ids)
        if not detected <= self._by_id.keys():
            raise ValueError(
                f"detected fault IDs not in the plan: {sorted(detected - self._by_id.keys())}"
            )
        applied = tuple(
            key
            for key in active
            if any(effect.applied for effect in effects.get(key, ()))
        )
        applied_types = {active[key].fault_type for key in applied}
        for key, spec in active.items():
            if key not in effects:
                effects[key] = [
                    FaultEffect(
                        key, spec.hook, spec.target_component, False, "hook_not_reached"
                    )
                ]
        return FaultStepRecord(
            tuple(active),
            applied,
            tuple(sorted(detected)),
            MappingProxyType(
                {
                    f"fault.{kind}": kind in applied_types
                    for kind in sorted(self._definitions)
                }
            ),
            tuple(effect for key in active for effect in effects[key]),
            self._frame.events,
        )

    def end_step(self, results: Sequence[StepResult]) -> FaultStepRecord:
        record = self.preview_step(results)
        self._next_step += 1
        self._frame = None
        return record

    def restore(self, next_step: int) -> None:
        require_int(next_step, "fault next_step", minimum=0)
        self._next_step = next_step
        self._frame = None


def _no_parameters(parameters: Payload) -> None:
    if parameters:
        raise ValueError("this fault takes no parameters")


def _clear_flag(key: str) -> Handler:
    def handler(nominal: Payload, parameters: Payload, rng: Random) -> Payload:
        if type(nominal.get(key)) is not bool:
            raise ValueError(f"fault hook requires Boolean field {key!r}")
        return {key: False}

    return handler


def default_fault_manager(seed: int) -> FaultManager:
    manager = FaultManager(seed)
    for kind, module, component, hook, domain, key in (
        (
            "gnss_lock_loss",
            "OBC",
            "GNSS",
            Hook.SENSOR_OUTPUT,
            EffectDomain.MEASUREMENT,
            "locked",
        ),
        (
            "gnss_antenna_failure",
            "OBC",
            "GNSS.ANT",
            Hook.COMPONENT_STATE,
            EffectDomain.PHYSICAL,
            "antenna_operational",
        ),
        (
            "gnss_receiver_failure",
            "OBC",
            "GNSS",
            Hook.COMPONENT_STATE,
            EffectDomain.PHYSICAL,
            "receiver_operational",
        ),
        (
            "obc_no_response",
            "OBC",
            "MCU",
            Hook.COMPONENT_STATE,
            EffectDomain.PHYSICAL,
            "responsive",
        ),
        (
            "obc_command_drop",
            "OBC",
            "SCHEDULER",
            Hook.COMMAND,
            EffectDomain.PHYSICAL,
            "allow_dispatch",
        ),
        (
            "cim_no_response",
            "COMM",
            "CIM",
            Hook.COMPONENT_STATE,
            EffectDomain.PHYSICAL,
            "responsive",
        ),
        ("uhf_link_down", "COMM", "UHF", Hook.LINK, EffectDomain.LINK, "available"),
    ):
        manager.register(
            FaultDefinition(
                kind,
                module,
                frozenset({component}),
                domain,
                hook,
                frozenset({key}),
                _no_parameters,
                _clear_flag(key),
            )
        )
    manager.register(
        FaultDefinition(
            "obc_dsp_failure",
            "OBC",
            frozenset({"MCU"}),
            EffectDomain.PHYSICAL,
            Hook.COMPONENT_STATE,
            frozenset({"standby_dsp_operational", "mcu_switch_failed"}),
            _no_parameters,
            _obc_dsp_failure,
        )
    )
    for kind, component, key in (
        ("uhf_device_failure", "UHF", "operational"),
        ("sband_device_failure", "SBAND", "operational"),
    ):
        manager.register(
            FaultDefinition(
                kind,
                "COMM",
                frozenset({component}),
                EffectDomain.PHYSICAL,
                Hook.COMPONENT_STATE,
                frozenset({key}),
                _no_parameters,
                _clear_flag(key),
                model_version="comm-reference-v2",
            )
        )
    manager.register(
        FaultDefinition(
            "cim_reset",
            "COMM",
            frozenset({"CIM"}),
            EffectDomain.PHYSICAL,
            Hook.COMPONENT_STATE,
            frozenset({"reset_requested"}),
            _no_parameters,
            _request_reset,
            model_version="comm-reference-v2",
        )
    )
    manager.register(
        FaultDefinition(
            "sband_overheat",
            "COMM",
            frozenset({"SBAND_PAB", "SBAND_BB"}),
            EffectDomain.PHYSICAL,
            Hook.COMPONENT_STATE,
            frozenset({"heating"}),
            _no_parameters,
            _request_heating,
            model_version="comm-reference-v2",
        )
    )
    register_eps_faults(manager)
    return register_pcdm_faults(manager)


def _loweff(parameters: Payload) -> float:
    # FaultGeneratorNoReset.ipynb, cell 22, NoSolarPower(loweff=0.2).
    value = parameters.get("loweff", 0.2)
    if parameters.keys() - {"loweff"} or not isinstance(value, (int, float)):
        raise ValueError("pv_low_efficiency accepts only a numeric loweff")
    require_number(value, "loweff", minimum=0)
    if value > 1:
        raise ValueError("loweff must be a fraction in [0, 1]")
    return float(value)


def _validate_pv(parameters: Payload) -> None:
    _loweff(parameters)


def _no_solar_power(nominal: Payload, parameters: Payload, rng: Random) -> Payload:
    power, pointing = nominal["Power_Gen"], nominal["point_accuracy"]
    if not isinstance(power, (float, int)) or not isinstance(pointing, (float, int)):
        raise TypeError("PV hook requires Power_Gen and point_accuracy")
    return {"Power_Gen": power * _loweff(parameters) if pointing > 0.5 else 0.0}


def _bmm_reset(nominal: Payload, parameters: Payload, rng: Random) -> Payload:
    return {"bmm_action": "reset"} if nominal["entry"] else {}


def _bmm_overheat(nominal: Payload, parameters: Payload, rng: Random) -> Payload:
    return {"bmm_action": "overheat"}


def register_eps_faults(manager: FaultManager) -> FaultManager:
    """Add the two alternative BMM episodes and the independent PV fault."""
    manifest = manager.definition_manifest()
    for kind, component, hook, key, validate, handler in (
        (
            "pv_low_efficiency",
            "PV",
            Hook.GENERATION,
            "Power_Gen",
            _validate_pv,
            _no_solar_power,
        ),
        (
            "bmm_reset",
            "BMM",
            Hook.COMPONENT_STATE,
            "bmm_action",
            _no_parameters,
            _bmm_reset,
        ),
        (
            "bmm_overheat",
            "BMM",
            Hook.COMPONENT_STATE,
            "bmm_action",
            _no_parameters,
            _bmm_overheat,
        ),
    ):
        if kind not in manifest:
            manager.register(
                FaultDefinition(
                    kind,
                    "EPS",
                    frozenset({component}),
                    EffectDomain.PHYSICAL,
                    hook,
                    frozenset({key}),
                    validate,
                    handler,
                    model_version="eps-reference-v1",
                )
            )
    return manager


def _validate_pcdm_trip(parameters: Payload) -> None:
    rail_id = parameters.get("rail_id")
    if parameters.keys() != {"rail_id"} or not isinstance(rail_id, str) or not rail_id:
        raise ValueError("pcdm_rail_trip requires only a non-empty string rail_id")


def _pcdm_rail_trip(nominal: Payload, parameters: Payload, rng: Random) -> Payload:
    _ = rng
    current = nominal.get("tripped_rails")
    if not isinstance(current, tuple):
        raise TypeError("PCDM hook requires tuple tripped_rails")
    rail_id = parameters["rail_id"]
    if not isinstance(rail_id, str) or not rail_id:
        raise ValueError("rail_id must be a non-empty string")
    return {"tripped_rails": tuple(sorted({*current, rail_id}))}


def _validate_pcdm_brownout(parameters: Payload) -> None:
    if parameters.keys() != {"rail_id", "voltage_v"}:
        raise ValueError("pcdm_rail_brownout requires rail_id and voltage_v")
    rail_id = parameters["rail_id"]
    voltage_v = parameters["voltage_v"]
    if not isinstance(rail_id, str) or not rail_id:
        raise ValueError("rail_id must be a non-empty string")
    if isinstance(voltage_v, bool) or not isinstance(voltage_v, (int, float)):
        raise TypeError("voltage_v must be numeric")
    require_number(float(voltage_v), "voltage_v", minimum=0.0)


def _pcdm_rail_brownout(nominal: Payload, parameters: Payload, rng: Random) -> Payload:
    _ = rng
    current = nominal.get("brownout_voltages")
    if not isinstance(current, Mapping):
        raise TypeError("PCDM hook requires mapping brownout_voltages")
    rail_id = parameters["rail_id"]
    voltage_v = parameters["voltage_v"]
    if not isinstance(rail_id, str) or not isinstance(voltage_v, (int, float)):
        raise TypeError("invalid pcdm_rail_brownout parameters")
    return {"brownout_voltages": {**current, rail_id: float(voltage_v)}}


def register_pcdm_faults(manager: FaultManager) -> FaultManager:
    """Register physical PCDM distribution faults idempotently."""
    manifest = manager.definition_manifest()
    for kind, key, validate, handler in (
        (
            "pcdm_rail_trip",
            "tripped_rails",
            _validate_pcdm_trip,
            _pcdm_rail_trip,
        ),
        (
            "pcdm_rail_brownout",
            "brownout_voltages",
            _validate_pcdm_brownout,
            _pcdm_rail_brownout,
        ),
    ):
        if kind not in manifest:
            manager.register(
                FaultDefinition(
                    kind,
                    "EPS",
                    frozenset({"PCDM"}),
                    EffectDomain.PHYSICAL,
                    Hook.POWER_SUPPLY,
                    frozenset({key}),
                    validate,
                    handler,
                    model_version="pcdm-reference-v1",
                )
            )
    return manager


def _obc_dsp_failure(nominal: Payload, parameters: Payload, rng: Random) -> Payload:
    if (
        type(nominal.get("standby_dsp_operational")) is not bool
        or type(nominal.get("mcu_switch_failed")) is not bool
    ):
        raise ValueError("obc_dsp_failure hook requires Boolean DSP status fields")
    return {"standby_dsp_operational": False, "mcu_switch_failed": True}


def _request_reset(nominal: Payload, parameters: Payload, rng: Random) -> Payload:
    # The owner exposes an entry pulse; repeated active samples do not reset again.
    return {"reset_requested": nominal["entry"]}


def _request_heating(nominal: Payload, parameters: Payload, rng: Random) -> Payload:
    return {"heating": nominal["powered"]}
