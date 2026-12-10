"""One-second scheduling, supply coordination and system checkpoints."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from hashlib import sha256
from math import isclose
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, Self, cast

from .environment import Environment, EnvironmentConfig, EnvironmentState
from .faults import (
    FaultContext,
    FaultManager,
    FaultSpec,
    FaultStepRecord,
    default_fault_manager,
)
from .interfaces import (
    DT_S,
    MODULE_ORDER,
    SCHEMA_VERSION,
    AttitudeTruth,
    Command,
    EpsInputs,
    Event,
    HealthReport,
    LoadRequest,
    Message,
    Module,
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
    PowerGrantSet,
    PowerSupply,
    PublicPort,
    RandomStreams,
    StepContext,
    StepResult,
    require_int,
    require_number,
    require_utc,
)
from .telemetry import OutputConfig, OutputSnapshot, TelemetryWriter, json_value

PORT_ROUTES = MappingProxyType(
    {
        **{
            (module, "health"): tuple(peer for peer in MODULE_ORDER if peer != module)
            for module in MODULE_ORDER
        },
        **{
            (module, "telemetry"): ("OBC",)
            for module in MODULE_ORDER
            if module != "OBC"
        },
        ("COMM", "uplink_commands"): ("OBC",),
        ("COMM", "downlink_receipts"): ("OBC",),
        ("OBC", "navigation"): ("ADCS",),
        ("OBC", "commands_by_target"): ("COMM", "ADCS", "EPS"),
        ("OBC", "downlink_packets"): ("COMM",),
        ("ADCS", "attitude_truth"): ("EPS",),
        ("ADCS", "attitude_estimate"): ("OBC",),
        ("EPS", "supply_status"): ("COMM", "OBC", "ADCS"),
        ("EPS", "power_cycle_events"): ("COMM", "OBC", "ADCS"),
    }
)

_PORT_TYPES = {
    "health": HealthReport,
    "navigation": NavigationSample,
    "attitude_truth": AttitudeTruth,
    "attitude_estimate": Message,
}
_SEQUENCE_PORT_TYPES = {
    "uplink_commands": Command,
    "downlink_packets": Packet,
    "downlink_receipts": PacketReceipt,
}


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    commands: tuple[Command, ...] = ()
    payload_requests: tuple[LoadRequest, ...] = ()
    initial_ports: Mapping[str, Mapping[str, PublicPort]] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "commands", tuple(self.commands))
        object.__setattr__(self, "payload_requests", tuple(self.payload_requests))
        object.__setattr__(
            self,
            "initial_ports",
            MappingProxyType(
                {
                    module: MappingProxyType(dict(ports))
                    for module, ports in self.initial_ports.items()
                }
            ),
        )
        if len({cmd.command_id for cmd in self.commands}) != len(self.commands):
            raise ValueError("scenario commands must have unique IDs")
        if len({request.load_id for request in self.payload_requests}) != len(
            self.payload_requests
        ) or any(req.owner != "PAYLOAD" for req in self.payload_requests):
            raise ValueError(
                "scenario payload requests must identify unique PAYLOAD loads"
            )


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    start_utc: datetime
    duration_s: int
    module_configs: Mapping[str, ModuleConfig]
    seed: int = 0
    environment_config: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    fault_specs: tuple[FaultSpec, ...] = ()
    scenario_config: ScenarioConfig = field(default_factory=ScenarioConfig)
    output_config: OutputConfig = field(default_factory=OutputConfig)
    run_mode: str = "integrated"
    run_id: str = "simulation"
    dt_s: float = DT_S
    input_latency_steps: int = 1

    def __post_init__(self):
        require_utc(self.start_utc, "start_utc")
        require_int(self.duration_s, "duration_s", minimum=1)
        require_int(self.seed, "seed")
        require_int(self.input_latency_steps, "input_latency_steps", minimum=1)
        require_number(self.dt_s, "dt_s")
        if not self.run_id or self.dt_s != DT_S or self.input_latency_steps != 1:
            raise ValueError(
                "simulation requires one-second steps and one-step message latency"
            )
        if self.run_mode not in ("integrated", "standalone"):
            raise ValueError(f"unknown run mode: {self.run_mode}")
        if not self.module_configs or any(
            key != cfg.module_id for key, cfg in self.module_configs.items()
        ):
            raise ValueError("module configurations must be keyed by module ID")
        if self.run_mode == "standalone" and len(self.module_configs) != 1:
            raise ValueError("standalone mode requires one module configuration")
        if any(
            fault.target_module not in self.module_configs for fault in self.fault_specs
        ):
            raise ValueError("fault targets must be configured modules")
        if any(
            cmd.target not in self.module_configs
            for cmd in self.scenario_config.commands
        ):
            raise ValueError("scenario commands must target configured modules")
        object.__setattr__(
            self, "module_configs", MappingProxyType(dict(self.module_configs))
        )
        object.__setattr__(self, "fault_specs", tuple(self.fault_specs))


class InputProvider(Protocol):
    """Provide deterministic inputs from the supplied time and local snapshot."""

    def get_inputs(
        self, module_id: str, context: StepContext, prior_snapshot: ModuleSnapshot
    ) -> ModuleInputs: ...


class EnvironmentProvider(Protocol):
    """Deterministic offline samples; metadata must identify all replay inputs."""

    @property
    def metadata(self) -> Mapping[str, object]: ...

    @property
    def supported_fields(self) -> frozenset[str]: ...

    def sample(self, t_s: int, timestamp_utc: datetime) -> EnvironmentState: ...


class IdealPowerSupply:
    """An explicit rail-voltage stub with no generation or storage model."""

    def __init__(self, rail_voltages_v: Mapping[str, float]):
        for rail, voltage in rail_voltages_v.items():
            if not rail:
                raise ValueError("stub rail ID cannot be empty")
            require_number(voltage, f"{rail} voltage", minimum=0)
        self.rail_voltages_v = MappingProxyType(dict(rail_voltages_v))

    def resolve_power(
        self,
        context: StepContext,
        attitude_truth_at_k: AttitudeTruth | None,
        requests: tuple[LoadRequest, ...],
        commands: tuple[Command, ...],
        subsystem_health: Mapping[str, HealthReport],
        faults: FaultContext,
    ) -> PowerGrantSet:
        grants = {}
        for request in requests:
            if request.rail_id not in self.rail_voltages_v:
                raise ValueError(f"no stub voltage set for rail {request.rail_id}")
            voltage = self.rail_voltages_v[request.rail_id]
            enabled = voltage > 0 and voltage >= request.min_operating_voltage_v
            grants[request.load_id] = PowerGrant(
                request.load_id,
                request.rail_id,
                enabled,
                voltage,
                request.requested_power_w if enabled else 0,
                "ideal_supply" if enabled else "undervoltage",
            )
        return PowerGrantSet(context.step_index, grants, None, None, "ideal_supply")


@dataclass(frozen=True, slots=True)
class SystemSnapshot:
    config_signature: str
    step_index: int
    modules: Mapping[str, ModuleSnapshot]
    output: OutputSnapshot


@dataclass(frozen=True, slots=True)
class SystemStepResult:
    context: StepContext
    module_results: Mapping[str, StepResult]
    power: PowerGrantSet
    power_draws: tuple[PowerDraw, ...]
    faults: FaultStepRecord
    events: tuple[Event, ...]
    telemetry_record: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class RunSummary:
    run_id: str
    completed_steps: int
    end_reason: str
    output_paths: tuple[Path, ...]
    final_snapshot: SystemSnapshot
    metadata: Mapping[str, object]


def _validate_ports(
    source: str, ports: Mapping[str, PublicPort], state_t_s: int
) -> None:
    for key, port in ports.items():
        if (source, key) not in PORT_ROUTES or not isinstance(
            port, _PORT_TYPES.get(key, PortMessage)
        ):
            raise ValueError(f"{source}.{key}: undeclared port or invalid value type")
        if isinstance(port, AttitudeTruth):
            if port.state_t_s != state_t_s:
                raise ValueError(f"{source}.{key}: truth is not at the state time")
            continue
        if (
            port.source != source
            or port.available_t_s != state_t_s
            or port.sample_t_s > max(0, state_t_s - 1)
        ):
            raise ValueError(
                f"{source}.{key}: port does not respect the one-second delay"
            )
        if not isinstance(port, PortMessage):
            continue
        if key in _SEQUENCE_PORT_TYPES and (
            not isinstance(port.payload, tuple)
            or any(
                not isinstance(item, _SEQUENCE_PORT_TYPES[key]) for item in port.payload
            )
        ):
            raise ValueError(f"{source}.{key}: invalid message payload")
        if key == "commands_by_target":
            payload = port.payload
            if not isinstance(payload, Mapping):
                raise ValueError("commands_by_target payload must be a mapping")
            for target, commands in payload.items():
                if (
                    target not in PORT_ROUTES[source, key]
                    or not isinstance(commands, tuple)
                    or any(
                        not isinstance(cmd, Command)
                        or cmd.target != target
                        or cmd.issued_t_s > port.sample_t_s
                        for cmd in commands
                    )
                ):
                    raise ValueError(
                        "commands_by_target contains invalid commands or a mismatched target"
                    )


def _routed_ports(
    ports: Mapping[str, Mapping[str, PublicPort]],
    target: str,
) -> dict[str, dict[str, PublicPort]]:
    visible: dict[str, dict[str, PublicPort]] = {}
    for source, values in ports.items():
        for key, port in values.items():
            if target not in PORT_ROUTES[source, key]:
                continue
            if key == "commands_by_target" and isinstance(port, PortMessage):
                # Already validated by _validate_ports as a mapping of target to commands.
                commands = cast(Mapping[str, tuple[Command, ...]], port.payload)
                port = replace(port, payload={target: commands.get(target, ())})
            visible.setdefault(source, {})[key] = port
    return visible


def _validate_grants(
    plan: PowerGrantSet, requests: Mapping[str, LoadRequest], step: int
) -> None:
    if plan.step_index != step or plan.grants.keys() != requests.keys():
        raise ValueError("power plan must cover exactly this step's requested loads")
    for key, grant in plan.grants.items():
        request = requests[key]
        if (
            grant.rail_id != request.rail_id
            or grant.power_limit_w > request.requested_power_w
            or (grant.enabled and grant.voltage_v < request.min_operating_voltage_v)
        ):
            raise ValueError(f"{key}: power grant conflicts with the load request")


def _validate_draws(
    draws: Sequence[PowerDraw],
    load_ids: set[str],
    plan: PowerGrantSet,
    owner: str,
) -> None:
    draw_ids = {draw.load_id for draw in draws}
    if draw_ids != load_ids or len(draw_ids) != len(draws):
        raise ValueError(f"{owner}: every requested load requires exactly one draw")
    for draw in draws:
        grant = plan.grants[draw.load_id]
        power, current, voltage = (
            draw.interval_mean_power_w,
            draw.interval_mean_current_a,
            grant.voltage_v,
        )
        if (
            draw.interval_start_s != plan.step_index
            or power > grant.power_limit_w
            or (not grant.enabled and (power != 0 or current != 0))
            or (
                grant.enabled
                and not isclose(current, power / voltage, rel_tol=1e-9, abs_tol=1e-12)
            )
        ):
            raise ValueError(
                f"{draw.load_id}: power draw violates the interval or grant"
            )


class Simulation:
    def __init__(
        self,
        config: SimulationConfig,
        modules: Mapping[str, Module],
        *,
        input_provider: InputProvider | None = None,
        supply: PowerSupply | None = None,
        fault_manager: FaultManager | None = None,
        environment_provider: EnvironmentProvider | None = None,
        initial_states: Mapping[str, ModuleState] | None = None,
    ):
        if modules.keys() != config.module_configs.keys():
            raise ValueError("provide exactly the configured subsystem instances")
        if "EPS" in modules:
            if supply is not None or not isinstance(modules["EPS"], PowerSupply):
                raise ValueError(
                    "configured EPS must resolve power itself, without a supply stub"
                )
            supply = modules["EPS"]
        self.config = config
        self._modules = {key: modules[key] for key in MODULE_ORDER if key in modules}
        self._input_provider = input_provider
        self._supply = supply
        self._environment: EnvironmentProvider
        if environment_provider is None:
            environment = Environment()
            environment.initialize(config.environment_config)
            self._environment = environment
        else:
            if config.environment_config != EnvironmentConfig():
                raise ValueError(
                    "use either environment_provider or environment_config"
                )
            self._environment = environment_provider
        initial_states = dict(initial_states or {})
        if not initial_states.keys() <= modules.keys():
            raise ValueError("initial states must target configured modules")
        self._faults = (
            fault_manager
            if fault_manager is not None
            else default_fault_manager(config.seed)
        )
        if self._faults.seed != config.seed:
            raise ValueError("fault manager seed does not match the simulation")
        self._faults.configure(config.fault_specs)
        self._commands: dict[int, list[Command]] = {}
        for cmd in config.scenario_config.commands:
            self._commands.setdefault(cmd.issued_t_s, []).append(cmd)
        for source, ports in config.scenario_config.initial_ports.items():
            _validate_ports(source, ports, 0)
        for key, cfg in config.module_configs.items():
            missing = (
                set(cfg.required_environment_fields)
                - self._environment.supported_fields
            )
            if missing:
                raise ValueError(
                    f"{key}: environment does not provide {sorted(missing)}"
                )
        self._committed = {}
        for key, model in self._modules.items():
            cfg = config.module_configs[key]
            snapshot = model.initialize(
                cfg, RandomStreams(config.seed, key), initial_states.get(key)
            )
            self._validate_snapshot(key, snapshot, 0)
            if (
                snapshot.next_ports.keys()
                & config.scenario_config.initial_ports.get(key, {}).keys()
            ):
                raise ValueError(
                    f"{key}: scenario cannot replace model-owned initial ports"
                )
            self._committed[key] = snapshot
        supply_metadata: dict[str, object] | None = None
        if self._supply is not None:
            supply_metadata = {"type": type(self._supply).__qualname__}
            if isinstance(self._supply, IdealPowerSupply):
                supply_metadata["rail_voltages_v"] = self._supply.rail_voltages_v
        metadata = {
            "start_utc": config.start_utc,
            "duration_s": config.duration_s,
            "run_id": config.run_id,
            "dt_s": config.dt_s,
            "input_latency_steps": config.input_latency_steps,
            "seed": config.seed,
            "run_mode": config.run_mode,
            "coordinate_convention": "SI TEME/GCRF/ITRF; GCRF to body xyzw",
            "modules": config.module_configs,
            "environment_config": config.environment_config,
            "environment_data": self._environment.metadata,
            "environment_provider": type(self._environment).__qualname__,
            "initial_states": initial_states,
            "fault_specs": config.fault_specs,
            "fault_definitions": self._faults.definition_manifest(),
            "scenario": config.scenario_config,
            "power_supply": supply_metadata,
            "input_provider": type(input_provider).__qualname__
            if input_provider is not None
            else None,
        }
        signature = json.dumps(
            json_value({**metadata, "schema_version": SCHEMA_VERSION}),
            sort_keys=True,
            allow_nan=False,
        )
        self._config_signature = sha256(signature.encode("utf-8")).hexdigest()
        self._writer = TelemetryWriter(config.output_config, metadata)
        self._step_index = 0
        self._failed = False
        self._stepping = False

    def _validate_snapshot(self, key: str, snapshot: ModuleSnapshot, step: int) -> None:
        cfg = self.config.module_configs[key]
        if (
            snapshot.module_id != key
            or snapshot.state_t_s != step
            or snapshot.schema_version != cfg.schema_version
            or snapshot.rng_state.keys() != set(RandomStreams.NAMES)
        ):
            raise ValueError(
                f"{key}: snapshot does not match the module, step, schema or RNG contract"
            )
        _validate_ports(key, snapshot.next_ports, step)

    def _inputs(self, context: StepContext) -> dict[str, ModuleInputs]:
        ports = {key: snapshot.next_ports for key, snapshot in self._committed.items()}
        if context.t_s == 0:
            for source, initial in self.config.scenario_config.initial_ports.items():
                ports[source] = {**ports.get(source, {}), **initial}
        inputs = {}
        for module_id, snapshot in self._committed.items():
            external = (
                self._input_provider.get_inputs(module_id, context, snapshot)
                if self._input_provider is not None
                else ModuleInputs()
            )
            for source, values in external.previous_ports.items():
                _validate_ports(source, values, context.t_s)
                if source in self._modules:
                    raise ValueError(
                        "external inputs cannot replace a configured module's ports"
                    )
            merged = dict(ports)
            for source, values in external.previous_ports.items():
                merged[source] = {**merged.get(source, {}), **values}
            visible = _routed_ports(merged, module_id)
            messages = [
                cmd
                for cmd in self._commands.get(context.t_s, ())
                if cmd.target == module_id
            ]
            messages.extend(external.commands)
            dispatched = visible.get("OBC", {}).get("commands_by_target")
            if isinstance(dispatched, PortMessage) and dispatched.valid:
                messages.extend(
                    cast(Mapping[str, tuple[Command, ...]], dispatched.payload)[
                        module_id
                    ]
                )
            if any(
                cmd.target != module_id or cmd.issued_t_s > context.t_s
                for cmd in messages
            ):
                raise ValueError(
                    f"{module_id}: input contains a future or misrouted command"
                )
            inputs[module_id] = replace(
                external, commands=tuple(messages), previous_ports=visible
            )
        return inputs

    def _step(self, context: StepContext) -> SystemStepResult:
        k = context.t_s
        frame = self._faults.begin_step(context)
        faults = {key: self._faults.for_module(frame, key) for key in self._modules}
        inputs = self._inputs(context)
        eps = inputs.get("EPS", EpsInputs())
        if not isinstance(eps, EpsInputs):
            eps = EpsInputs(
                commands=eps.commands,
                power_grants=eps.power_grants,
                previous_ports=eps.previous_ports,
            )
        attitude = eps.previous_ports.get("ADCS", {}).get("attitude_truth")
        if "EPS" in inputs and "ADCS" in inputs and attitude is None:
            raise ValueError("ADCS did not publish the attitude truth required by EPS")
        if attitude is None:
            attitude = eps.attitude_truth_at_k
        if attitude is not None and (
            not isinstance(attitude, AttitudeTruth) or attitude.state_t_s != k
        ):
            raise ValueError("EPS requires ADCS truth at the step start")
        health = {
            key: port
            for key, ports in eps.previous_ports.items()
            if isinstance(port := ports.get("health"), HealthReport)
        }
        eps = replace(eps, attitude_truth_at_k=attitude, subsystem_health=health)
        if "EPS" in inputs:
            inputs["EPS"] = eps
        requests: dict[str, LoadRequest] = {}
        budgets: dict[str, set[str]] = {}
        for key, model in self._modules.items():
            module_requests = tuple(
                model.estimate_power(
                    context, replace(inputs[key], power_grants={}), faults[key]
                )
            )
            declared = set(self.config.module_configs[key].power_ports)
            if any(
                req.owner != key or req.load_id not in declared
                for req in module_requests
            ):
                raise ValueError(
                    f"{key}: model requested power for an unowned or undeclared load"
                )
            self._add_requests(requests, module_requests)
            budgets[key] = {req.load_id for req in module_requests}
        payload = self.config.scenario_config.payload_requests
        external = eps.load_requests
        if any(req.owner in self._modules for req in external):
            raise ValueError(
                "replay requests cannot replace a configured module's loads"
            )
        self._add_requests(requests, (*payload, *external))
        replay_grants = {
            key: grant
            for item in inputs.values()
            for key, grant in item.power_grants.items()
        }
        if self._supply is not None:
            if replay_grants:
                raise ValueError(
                    "a power resolver cannot be combined with replay grants"
                )
            eps_faults = faults.get("EPS")
            if eps_faults is None:
                eps_faults = self._faults.for_module(frame, "EPS")
            plan = self._supply.resolve_power(
                context,
                attitude,
                tuple(requests.values()),
                eps.commands,
                health,
                eps_faults,
            )
            if "EPS" in self._modules and (
                plan.generation_power_w is None or plan.internal_power_budget_w is None
            ):
                raise ValueError(
                    "EPS power plan must include generation and an internal power budget"
                )
        elif replay_grants and self.config.run_mode == "standalone":
            plan = PowerGrantSet(k, replay_grants, None, None, "replay")
        elif not requests and not replay_grants:
            plan = PowerGrantSet(k, {}, None, None, "no_loads")
        else:
            raise ValueError("use a power resolver or provide standalone replay grants")
        _validate_grants(plan, requests, k)
        draws: list[PowerDraw] = []
        for req in payload:
            grant = plan.grants[req.load_id]
            power = grant.power_limit_w
            draws.append(
                PowerDraw(
                    req.load_id,
                    k,
                    k + 1,
                    power,
                    power / grant.voltage_v if grant.enabled else 0,
                )
            )
        _validate_draws(
            eps.actual_power_draws,
            {req.load_id for req in external},
            plan,
            "EPS replay",
        )
        draws.extend(eps.actual_power_draws)
        results = {}
        for module_id, model in self._modules.items():
            item = inputs[module_id]
            if module_id == "EPS":
                item = replace(
                    eps,
                    load_requests=tuple(requests.values()),
                    actual_power_draws=tuple(draws),
                    power_plan=plan,
                )
            item = replace(
                item,
                power_grants={
                    key: plan.grants[key]
                    for key in plan.grants
                    if key in budgets[module_id]
                },
            )
            result = model.step(context, item, faults[module_id])
            if result.module_id != module_id or result.sample_t_s != k:
                raise ValueError(
                    f"{module_id}: result does not match the module and sample time"
                )
            units = self.config.module_configs[module_id].telemetry_units
            if units and result.telemetry.keys() != units.keys():
                raise ValueError(
                    f"{module_id}: telemetry fields do not match the declared units"
                )
            if any(ev.module_id != module_id or ev.t_s != k for ev in result.events):
                raise ValueError(
                    f"{module_id}: event does not match the module and sample time"
                )
            _validate_ports(module_id, result.next_ports, k + 1)
            _validate_draws(result.power_draws, budgets[module_id], plan, module_id)
            results[module_id] = result
            draws.extend(result.power_draws)
        ordered = tuple(results.values())
        fault_record = self._faults.preview_step(ordered)
        events = (
            *fault_record.events,
            *(event for result in ordered for event in result.events),
        )
        if len(events) != len({event.event_id for event in events}):
            raise ValueError("event IDs must be unique within the step")
        row = self._writer.prepare(context, ordered, fault_record, plan, draws)
        committed = {}
        for key, model in self._modules.items():
            result = results[key]
            snapshot = model.commit(result)
            self._validate_snapshot(key, snapshot, k + 1)
            if json_value(snapshot.next_ports) != json_value(
                result.next_ports
            ) or json_value(snapshot.state) != json_value(result.next_state):
                raise ValueError(
                    f"{key}: committed state or ports differ from the staged result"
                )
            committed[key] = snapshot
        self._faults.end_step(ordered)
        self._writer.write(row)
        self._committed = committed
        self._step_index += 1
        return SystemStepResult(
            context,
            MappingProxyType(results),
            plan,
            tuple(draws),
            fault_record,
            events,
            MappingProxyType(row.record),
        )

    @staticmethod
    def _add_requests(
        requests: dict[str, LoadRequest], new: Sequence[LoadRequest]
    ) -> None:
        for request in new:
            if request.load_id in requests:
                raise ValueError(f"duplicate load request: {request.load_id}")
            requests[request.load_id] = request

    def step(self) -> SystemStepResult:
        if self._failed or self._stepping:
            raise RuntimeError(
                "simulation cannot step until restored to a complete checkpoint"
            )
        if self._step_index >= self.config.duration_s:
            raise ValueError("simulation has reached its configured duration")
        self._stepping = True
        completed = False
        try:
            k = self._step_index
            timestamp = self.config.start_utc + timedelta(seconds=k)
            context = StepContext(
                self.config.run_id,
                k,
                k,
                timestamp,
                self._environment.sample(k, timestamp),
            )
            result = self._step(context)
            completed = True
            return result
        finally:
            self._stepping = False
            self._failed = not completed

    def run(self, duration_s: int) -> RunSummary:
        require_int(duration_s, "duration_s", minimum=1)
        if self._step_index + duration_s > self.config.duration_s:
            raise ValueError("requested run exceeds the configured duration")
        for _ in range(duration_s):
            self.step()
        self._writer.flush()
        return RunSummary(
            self.config.run_id,
            self._step_index,
            "duration_reached",
            self._writer.paths,
            self.snapshot(),
            MappingProxyType(json_value(self._writer.metadata)),
        )

    def snapshot(self) -> SystemSnapshot:
        if self._stepping or self._failed:
            raise RuntimeError("system checkpoints require a complete step boundary")
        return SystemSnapshot(
            self._config_signature,
            self._step_index,
            MappingProxyType(dict(self._committed)),
            self._writer.snapshot(),
        )

    def restore(self, snapshot: SystemSnapshot) -> None:
        require_int(snapshot.step_index, "checkpoint step_index", minimum=0)
        if (
            self._stepping
            or snapshot.config_signature != self._config_signature
            or snapshot.modules.keys() != self._modules.keys()
            or snapshot.step_index > self.config.duration_s
            or snapshot.output.next_step != snapshot.step_index
        ):
            raise ValueError("checkpoint is incompatible with this simulation")
        self._writer.validate_restore(snapshot.output)
        for key, saved in snapshot.modules.items():
            self._validate_snapshot(key, saved, snapshot.step_index)
        self._failed = True
        for key, model in self._modules.items():
            restored = model.reset(snapshot.modules[key])
            self._validate_snapshot(key, restored, snapshot.step_index)
            if json_value(restored) != json_value(snapshot.modules[key]):
                raise ValueError(f"{key}: module reset did not restore the checkpoint")
        self._writer.restore(snapshot.output)
        self._faults.restore(snapshot.step_index)
        self._committed = dict(snapshot.modules)
        self._step_index = snapshot.step_index
        self._failed = False

    def close(self) -> None:
        self._writer.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def build_simulation(
    config: SimulationConfig,
    *,
    modules: Mapping[str, Module],
    input_provider: InputProvider | None = None,
    supply: PowerSupply | None = None,
    fault_manager: FaultManager | None = None,
    environment_provider: EnvironmentProvider | None = None,
    initial_states: Mapping[str, ModuleState] | None = None,
) -> Simulation:
    return Simulation(
        config,
        modules,
        input_provider=input_provider,
        supply=supply,
        fault_manager=fault_manager,
        environment_provider=environment_provider,
        initial_states=initial_states,
    )


def run_all(
    config: SimulationConfig,
    *,
    modules: Mapping[str, Module],
    input_provider: InputProvider | None = None,
    supply: PowerSupply | None = None,
    fault_manager: FaultManager | None = None,
    environment_provider: EnvironmentProvider | None = None,
    initial_states: Mapping[str, ModuleState] | None = None,
) -> RunSummary:
    with build_simulation(
        config,
        modules=modules,
        input_provider=input_provider,
        supply=supply,
        fault_manager=fault_manager,
        environment_provider=environment_provider,
        initial_states=initial_states,
    ) as simulation:
        return simulation.run(config.duration_s)


def run_subsystem(
    module_id: str,
    config: SimulationConfig,
    input_provider: InputProvider,
    *,
    module: Module,
    supply: PowerSupply | None = None,
    fault_manager: FaultManager | None = None,
    environment_provider: EnvironmentProvider | None = None,
    initial_states: Mapping[str, ModuleState] | None = None,
) -> RunSummary:
    if config.module_configs.keys() != {module_id}:
        raise ValueError(
            "standalone configuration must describe only the selected module"
        )
    return run_all(
        replace(config, run_mode="standalone"),
        modules={module_id: module},
        input_provider=input_provider,
        supply=supply,
        fault_manager=fault_manager,
        environment_provider=environment_provider,
        initial_states=initial_states,
    )
