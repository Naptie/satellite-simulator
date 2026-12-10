"""Seeded continuous normal/fault comparison with exactly two streaming CSVs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from random import Random
from typing import Any

from ..environment import EnvironmentState
from ..faults import FaultSpec
from ..interfaces import (
    SCHEMA_VERSION,
    Command,
    HealthReport,
    ModuleConfig,
    ModuleInputs,
    ModuleSnapshot,
    ModuleState,
    Packet,
    ParameterSource,
    PortMessage,
    PowerGrant,
    Quality,
    StepContext,
    freeze,
    require_int,
    stable_seed,
)
from ..simulator import SimulationConfig, build_simulation
from ..telemetry import json_value
from .comm import (
    CASES,
    CIM_FIELDS,
    COMM,
    LABELS,
    MODEL_ID,
    default_profile,
    field_metadata,
)


def _object(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a JSON object")
    return dict(value)


def decode_command(data: dict[str, Any]) -> Command:
    values = dict(data)
    payload = dict(values.get("payload", {}))
    if values.get("kind") == "receive_uplink" and "command" in payload:
        payload["command"] = decode_command(
            _object(payload["command"], "uplink command")
        )
    values["payload"] = payload
    return Command(**values)


def decode_state(data: dict[str, Any]) -> ModuleState:
    """Convert a complete JSON state, including optional queued packets/commands."""
    state = dict(data)
    state["pending_commands"] = tuple(
        decode_command(item) for item in state.get("pending_commands", [])
    )
    state["queue"] = {
        key: {**entry, "packet": Packet(**entry["packet"])}
        for key, entry in state.get("queue", {}).items()
    }
    return freeze(state)


def _json(value: object) -> str:
    return json.dumps(
        json_value(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _count(value: object) -> int:
    if not isinstance(value, int):
        raise TypeError("byte accounting requires integers")
    require_int(value, "byte counter", minimum=0)
    return value


def default_pair_scenario() -> dict[str, Any]:
    parameters: dict[str, Any] = {
        "reference_profile": default_profile(),
        "max_input_age_s": 1,
        "max_queue_bytes": 1_000_000,
        "uhf_bytes_per_s": 100,
        "sband_bytes_per_s": 1000,
    }
    units = {
        "reference_profile": "1",
        "max_input_age_s": "s",
        "max_queue_bytes": "byte",
        "uhf_bytes_per_s": "byte/s",
        "sband_bytes_per_s": "byte/s",
    }
    for component in ("cim", "uhf", "sband"):
        for name, value, unit in (
            ("rail_id", "bench", "1"),
            ("min_voltage_v", 4.0, "V"),
            ("priority", 1, "1"),
            ("idle_power_w", 20.0, "W"),
            ("active_power_w", 20.0, "W"),
        ):
            parameters[f"{component}_{name}"] = value
            units[f"{component}_{name}"] = unit
    return {
        "description": "Uncalibrated notebook reproduction with synthetic contact, traffic and bench supply",
        "model_id": MODEL_ID,
        "start_utc": "2026-12-09T00:00:00+00:00",
        "seed": 7,
        "run_pair_id": "comm-pair",
        "parameters": parameters,
        "parameter_sources": {
            key: {
                "source": "comm.default_profile: copied notebook sources"
                if key == "reference_profile"
                else "comm_pair.default_pair_scenario: synthetic bench limits/traffic; not hardware values",
                "variable": key,
                "unit": units[key],
            }
            for key in parameters
        },
        "initial_conditions": {},
        "grant_defaults": {"enabled": True, "voltage_v": 12.54, "power_limit_w": 20.0},
        "timeline": {
            "seed": 42,
            "cycles": 1,
            "normal_duration_s": [3600, 9000],
            "fault_duration_s": [3000, 5400],
            "final_normal_duration_s": [3000, 3600],
            "selection": "shuffle_each_round",
            "require_full_coverage": True,
        },
        "input_rules": {
            "seed": 17,
            "station_id": "synthetic_station",
            "visible_s": 600,
            "hidden_s": 300,
            "packet_interval_s": 30,
            "packet_size_bytes": [64, 128],
            "uplink_interval_s": 30,
        },
    }


def generate_timeline(config: Mapping[str, Any]) -> dict[str, Any]:
    allowed = {
        "seed",
        "cycles",
        "normal_duration_s",
        "fault_duration_s",
        "final_normal_duration_s",
        "selection",
        "require_full_coverage",
        "duration_limit_s",
        "cases",
    }
    if config.keys() - allowed:
        raise ValueError("unknown timeline option")
    require_int(config["seed"], "timeline seed")
    require_int(config["cycles"], "cycles", minimum=1)
    if config.get("selection", "shuffle_each_round") != "shuffle_each_round":
        raise ValueError("only nonoverlapping shuffle_each_round is supported")
    if type(config.get("require_full_coverage", True)) is not bool:
        raise ValueError("require_full_coverage must be Boolean")
    selected = [tuple(item) for item in config.get("cases", CASES)]
    if (
        not selected
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(CASES)
    ):
        raise ValueError("cases must be distinct supported [fault_type, target] pairs")
    if config.get("require_full_coverage", True) and set(selected) != set(CASES):
        raise ValueError("full coverage requires all six fault cases")
    for key in ("normal_duration_s", "fault_duration_s", "final_normal_duration_s"):
        bounds = config[key]
        if len(bounds) != 2:
            raise ValueError(f"{key}: requires integer-second [min,max]")
        require_int(bounds[0], key, minimum=1)
        require_int(bounds[1], key, minimum=bounds[0])
    rng = Random(config["seed"])
    segments: list[dict[str, Any]] = []
    faults: list[dict[str, Any]] = []
    cursor = 0

    def segment(duration: int, kind: str = "", target: str = "") -> None:
        nonlocal cursor
        identifier = f"segment-{len(segments):04d}"
        segments.append(
            {
                "segment_id": identifier,
                "start_s": cursor,
                "end_s": cursor + duration,
                "planned_end_s": cursor + duration,
                "fault_type": kind,
                "target": target,
                "truncated": False,
            }
        )
        if kind:
            faults.append(
                {
                    "fault_id": identifier,
                    "target_module": "COMM",
                    "target_component": target,
                    "fault_type": kind,
                    "effect_domain": "PHYSICAL",
                    "hook": "component_state",
                    "start_s": cursor,
                    "duration_s": duration,
                }
            )
        cursor += duration

    for _ in range(config["cycles"]):
        cases = list(selected)
        rng.shuffle(cases)
        for kind, target in cases:
            segment(rng.randint(*config["normal_duration_s"]))
            segment(rng.randint(*config["fault_duration_s"]), kind, target)
    segment(rng.randint(*config["final_normal_duration_s"]))
    limit = config.get("duration_limit_s", cursor)
    require_int(limit, "duration_limit_s", minimum=1)
    truncated = limit < cursor
    if truncated:
        segments = [
            dict(item, end_s=min(item["end_s"], limit), truncated=item["end_s"] > limit)
            for item in segments
            if item["start_s"] < limit
        ]
        faults = [
            dict(item, duration_s=min(item["duration_s"], limit - item["start_s"]))
            for item in faults
            if item["start_s"] < limit
        ]
    complete = {
        (item["fault_type"], item["target"])
        for item in segments
        if item["fault_type"] and not item["truncated"]
    }
    if config.get("require_full_coverage", True) and (
        truncated or complete != set(CASES)
    ):
        raise ValueError(
            "duration limit would truncate required coverage or final recovery interval"
        )
    return {
        "duration_s": min(cursor, limit),
        "segments": segments,
        "faults": faults,
        "truncated": truncated,
        "complete_cases": sorted(complete),
    }


class PairInputs:
    """Indexed external replay shared by both runs; independent of fault state."""

    def __init__(self, scenario: Mapping[str, Any], duration: int):
        self.scenario = json.loads(_json(scenario))
        self.duration = duration
        if "steps" in self.scenario:
            steps = self.scenario["steps"]
            if len(steps) != duration or any(
                row["t_s"] != k for k, row in enumerate(steps)
            ):
                raise ValueError("explicit steps must cover the full timeline once")
        else:
            rules = self.scenario["input_rules"]
            for key in (
                "seed",
                "visible_s",
                "hidden_s",
                "packet_interval_s",
                "uplink_interval_s",
            ):
                require_int(rules[key], key, minimum=0)
            if rules["visible_s"] + rules["hidden_s"] == 0:
                raise ValueError("contact cycle must have positive duration")
            low, high = rules["packet_size_bytes"]
            require_int(low, "packet_size_bytes", minimum=1)
            require_int(high, "packet_size_bytes", minimum=low)
            if not isinstance(rules["station_id"], str) or not rules["station_id"]:
                raise ValueError("station_id must be a nonempty string")

    @property
    def supported_fields(self) -> frozenset[str]:
        return frozenset({"ground_station_id", "ground_station_visible"})

    @property
    def metadata(self) -> Mapping[str, object]:
        return {
            "model_id": "comm-pair-inputs.v1",
            "scenario": self.scenario,
            "duration_s": self.duration,
        }

    def row(self, k: int) -> dict[str, Any]:
        if "steps" in self.scenario:
            return self.scenario["steps"][k]
        rules = self.scenario["input_rules"]
        row: dict[str, Any] = {
            "t_s": k,
            "visible": k % (rules["visible_s"] + rules["hidden_s"])
            < rules["visible_s"],
            "station_id": rules["station_id"],
        }
        if rules["packet_interval_s"] and k % rules["packet_interval_s"] == 0:
            rng = Random(stable_seed(rules["seed"], "traffic", str(k)))
            row["packets"] = [
                json_value(
                    Packet(
                        f"{radio}-{k}",
                        "OBC",
                        "ground",
                        k,
                        rng.randint(*rules["packet_size_bytes"]),
                        {"radio": radio},
                    )
                )
                for radio in ("UHF", "SBAND")
            ]
        if rules["uplink_interval_s"] and k % rules["uplink_interval_s"] == 0:
            decoded = Command(f"ground-{k}", "ground", "OBC", "schedule", k, k + 1)
            row["commands"] = [
                json_value(
                    Command(
                        f"receive-{k}",
                        "ground",
                        "COMM",
                        "receive_uplink",
                        k,
                        k,
                        payload={"command": decoded},
                    )
                )
            ]
        return row

    def sample(self, t_s: int, timestamp_utc: datetime) -> EnvironmentState:
        row = self.row(t_s)
        return EnvironmentState(
            t_s,
            timestamp_utc,
            ground_station_visible=row["visible"],
            ground_station_id=row["station_id"],
        )

    def get_inputs(
        self, module_id: str, context: StepContext, prior_snapshot: ModuleSnapshot
    ) -> ModuleInputs:
        row = self.row(context.t_s)
        grants = {}
        for component in ("CIM", "UHF", "SBAND"):
            values = {
                **self.scenario["grant_defaults"],
                **row.get("grants", {}).get(component, {}),
            }
            load = f"COMM.{component}"
            grants[load] = PowerGrant(
                load,
                self.scenario["parameters"][f"{component.lower()}_rail_id"],
                reason="paired_replay",
                **values,
            )
        ports = {}
        if row.get("packets"):
            valid = row.get("packets_valid", True)
            ports = {
                "OBC": {
                    "downlink_packets": PortMessage(
                        "OBC",
                        row.get("packet_sample_t_s", max(0, context.t_s - 1)),
                        context.t_s,
                        valid,
                        Quality.VALID if valid else Quality.INVALID,
                        tuple(Packet(**item) for item in row["packets"]),
                    )
                }
            }
        return ModuleInputs(
            tuple(decode_command(item) for item in row.get("commands", [])),
            grants,
            ports,
        )


def pair_config(scenario: Mapping[str, Any], duration: int) -> SimulationConfig:
    cfg = ModuleConfig(
        "COMM",
        scenario["model_id"],
        parameters=scenario["parameters"],
        parameter_sources={
            key: ParameterSource(**item)
            for key, item in scenario["parameter_sources"].items()
        },
        initial_conditions=scenario.get("initial_conditions", {}),
        power_ports=COMM.POWER_PORTS,
        telemetry_units=COMM.TELEMETRY_UNITS,
    )
    if cfg.model_id != MODEL_ID:
        raise ValueError("paired full telemetry requires the reference COMM model")
    return SimulationConfig(
        datetime.fromisoformat(scenario["start_utc"]),
        duration,
        {"COMM": cfg},
        seed=scenario["seed"],
        run_mode="standalone",
        run_id=scenario["run_pair_id"],
    )


def run_pair(scenario: Mapping[str, Any], output_dir: Path) -> dict[str, Any]:
    """Stream both variants; output is explicit, exclusive, and never overwritten."""
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    frozen = json.loads(_json(scenario))
    plan = generate_timeline(frozen["timeline"])
    config = pair_config(frozen, plan["duration_s"])
    inputs = PairInputs(frozen, plan["duration_s"])
    faults = tuple(FaultSpec(**item) for item in plan["faults"])
    initial = (
        {"COMM": decode_state(frozen["initial_state"])}
        if "initial_state" in frozen
        else None
    )
    scenario_hash = hashlib.sha256(_json(frozen).encode()).hexdigest()
    segments = plan["segments"]
    starts = [item["start_s"] for item in segments]
    coverage = {
        f"{kind}:{target}": {
            "planned": 0,
            "applied": 0,
            "observable": 0,
            "detected": 0,
            "recovered": 0,
            "protection_triggered": 0,
        }
        for kind, target in CASES
    }
    by_id = {
        spec.fault_id: f"{spec.fault_type}:{spec.target_component}" for spec in faults
    }
    for spec in faults:
        coverage[by_id[spec.fault_id]]["planned"] += 1
    seen: dict[str, set[str]] = {
        name: set()
        for name in (
            "applied",
            "observable",
            "detected",
            "recovered",
            "protection_triggered",
        )
    }
    field_names: list[str] | None = None
    with ExitStack() as stack:
        simulations = {
            variant: stack.enter_context(
                build_simulation(
                    replace(config, fault_specs=faults if variant == "fault" else ()),
                    modules={"COMM": COMM()},
                    input_provider=inputs,
                    environment_provider=inputs,
                    initial_states=initial,
                )
            )
            for variant in ("normal", "fault")
        }
        initial_states = {
            key: json_value(sim.snapshot().modules["COMM"])
            for key, sim in simulations.items()
        }
        if initial_states["normal"] != initial_states["fault"]:
            raise RuntimeError("paired initial snapshots differ")
        output_dir.mkdir(parents=True, exist_ok=False)
        streams = {
            variant: stack.enter_context(
                (output_dir / f"comm_{variant}.csv").open(
                    "x", encoding="utf-8-sig", newline=""
                )
            )
            for variant in simulations
        }
        writers: dict[str, csv.DictWriter] = {}
        for k in range(plan["duration_s"]):
            segment = segments[bisect_right(starts, k) - 1]
            external = inputs.row(k)
            common = {
                "run_pair_id": config.run_id,
                "t_s": k,
                "interval_start_s": k,
                "interval_end_s": k + 1,
                "segment_id": segment["segment_id"],
                "segment_start_s": segment["start_s"],
                "segment_end_s": segment["end_s"],
                "segment_truncated": segment["truncated"],
                "planned_fault_type": segment["fault_type"],
                "planned_fault_target": segment["target"],
                "configuration_sha256": scenario_hash,
                "model_id": MODEL_ID,
                "interface_version": SCHEMA_VERSION,
                "input_index": k,
                "input_json": _json(external),
            }
            for variant, simulation in simulations.items():
                result = simulation.step()
                module = result.module_results["COMM"]
                telemetry, quality = module.telemetry, module.quality
                ports = module.next_ports
                health = ports["health"]
                assert isinstance(health, HealthReport)
                downlink, uplink = ports["downlink_receipts"], ports["uplink_commands"]
                assert isinstance(downlink, PortMessage) and isinstance(
                    uplink, PortMessage
                )
                row = {
                    **common,
                    "run_variant": variant,
                    "UTC": result.context.timestamp_utc.isoformat(),
                    "reproduction_json": _json(
                        {
                            "scenario": frozen,
                            "expanded_plan": plan,
                            "initial_snapshot": initial_states[variant],
                            "field_sources": field_metadata(),
                            "telemetry_units": COMM.TELEMETRY_UNITS,
                        }
                    )
                    if k == 0
                    else "",
                    "grants_json": _json(result.power.grants),
                    **{name: telemetry[name] for name in CIM_FIELDS},
                    **{f"quality.{name}": quality[name].value for name in CIM_FIELDS},
                    **{
                        f"sample_t_s.{name}": telemetry[f"sample_t_s.{name}"]
                        for name in CIM_FIELDS
                    },
                    **{
                        f"age_s.{name}": telemetry[f"age_s.{name}"]
                        for name in CIM_FIELDS
                    },
                    **{name: telemetry[name] for name in LABELS},
                    **{
                        f"COMM.{name}": value
                        for name, value in telemetry.items()
                        if name not in CIM_FIELDS
                        and name not in LABELS
                        and not name.startswith(("sample_t_s.", "age_s."))
                    },
                    **{
                        f"quality.COMM.{name}": quality[name].value
                        for name in telemetry
                        if name not in CIM_FIELDS
                        and name not in LABELS
                        and not name.startswith(("sample_t_s.", "age_s."))
                    },
                    "heartbeat_counter": health.heartbeat_counter,
                    "scheduled_ids": _json(result.faults.scheduled_active_fault_ids),
                    "applied_ids": _json(result.faults.applied_fault_ids),
                    "detected_ids": _json(result.faults.detected_fault_ids),
                    "receipts_json": _json(downlink),
                    "uplinks_json": _json(uplink),
                    "events_json": _json(result.events),
                    "effects_json": _json(result.faults.effects),
                }
                accepted = _count(telemetry["cumulative_accepted_bytes"])
                if accepted != _count(telemetry["cumulative_sent_bytes"]) + _count(
                    telemetry["queue_remaining_bytes"]
                ) + _count(telemetry["cumulative_dropped_bytes"]):
                    raise RuntimeError(f"byte conservation failed at {variant}:{k}")
                if field_names is None:
                    field_names = list(row)
                    writers = {
                        name: csv.DictWriter(stream, fieldnames=field_names)
                        for name, stream in streams.items()
                    }
                    for writer in writers.values():
                        writer.writeheader()
                writers[variant].writerow(row)
                if variant == "fault":
                    seen["applied"].update(result.faults.applied_fault_ids)
                    seen["detected"].update(result.faults.detected_fault_ids)
                    for event in result.events:
                        if event.kind == "fault_recovered":
                            identifier = event.details["fault_id"]
                            if isinstance(identifier, str) and identifier in by_id:
                                seen["recovered"].add(identifier)
                    for spec in faults:
                        if not spec.start_s <= k < spec.end_s:
                            continue
                        if (
                            telemetry["sband_protection_active"]
                            and spec.fault_type == "sband_overheat"
                        ):
                            seen["protection_triggered"].add(spec.fault_id)
                        has_traffic = bool(
                            external.get("packets")
                            or external.get("commands")
                            or telemetry["queue_remaining_bytes"]
                        )
                        if (
                            spec.fault_id in result.faults.applied_fault_ids
                            and external["visible"]
                            and all(
                                grant.enabled
                                and grant.voltage_v
                                >= frozen["parameters"][
                                    f"{load.split('.')[-1].lower()}_min_voltage_v"
                                ]
                                for load, grant in result.power.grants.items()
                            )
                            and (has_traffic or spec.fault_type == "cim_reset")
                        ):
                            seen["observable"].add(spec.fault_id)
        for metric, identifiers in seen.items():
            for identifier in identifiers:
                coverage[by_id[identifier]][metric] += 1
    return {
        "steps_per_variant": plan["duration_s"],
        "files": ["comm_normal.csv", "comm_fault.csv"],
        "coverage": coverage,
        "validation_complete": not plan["truncated"]
        and all(
            item["planned"] > 0
            and item["applied"]
            == item["observable"]
            == item["recovered"]
            == item["planned"]
            and (
                not case.startswith("sband_overheat")
                or item["protection_triggered"] == item["planned"]
            )
            for case, item in coverage.items()
        ),
        "truncated": plan["truncated"],
        "complete_cases": plan["complete_cases"],
        "missing_applied_cases": [
            key for key, value in coverage.items() if not value["applied"]
        ],
        "missing_observable_cases": [
            key for key, value in coverage.items() if not value["observable"]
        ],
        "thermal_cases_without_protection": [
            key
            for key, value in coverage.items()
            if key.startswith("sband_overheat") and not value["protection_triggered"]
        ],
        "not_fully_recovered_cases": [
            key
            for key, value in coverage.items()
            if value["recovered"] < value["planned"]
        ],
    }


def _write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(
            json_value(value), stream, indent=2, ensure_ascii=False, allow_nan=False
        )
        stream.write("\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        help="Complete JSON scenario; otherwise use the synthetic example",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New directory for comm_normal.csv and comm_fault.csv; required to run",
    )
    parser.add_argument(
        "--write-example",
        type=Path,
        help="Write editable example JSON and exit without running",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=JSON",
        help="Override an existing parameter; its provenance must still apply",
    )
    parser.add_argument(
        "--initial",
        action="append",
        default=[],
        metavar="KEY=JSON",
        help="Override an initial_conditions field",
    )
    args = parser.parse_args(argv)
    if args.write_example is not None:
        if args.config or args.output_dir or args.set or args.initial:
            parser.error("--write-example cannot be combined with run options")
        _write_json(
            args.write_example,
            default_pair_scenario(),
        )
        print(f"Example written: {args.write_example.resolve()}")
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required; no implicit output location is used")
    if args.output_dir.exists():
        parser.error("--output-dir must not already exist")
    scenario = (
        (default_pair_scenario())
        if args.config is None
        else _object(
            json.loads(args.config.read_text(encoding="utf-8-sig")), "scenario"
        )
    )
    for option, target in (
        (args.set, "parameters"),
        (args.initial, "initial_conditions"),
    ):
        for assignment in option:
            key, separator, raw = assignment.partition("=")
            if not separator or (
                target == "parameters" and key not in scenario[target]
            ):
                parser.error(f"invalid override: {assignment}")
            if (
                target == "initial_conditions"
                and scenario.get("initial_state") is not None
            ):
                parser.error(
                    "--initial cannot override a complete initial_state; edit it in JSON"
                )
            scenario.setdefault(target, {})[key] = json.loads(raw)
    report = run_pair(scenario, args.output_dir)
    print(
        json.dumps({"output_dir": str(args.output_dir.resolve()), **report}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
