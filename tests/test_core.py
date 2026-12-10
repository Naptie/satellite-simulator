import csv
import inspect
import io
import json
import unittest
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest.mock import patch

import numpy as np

from satellite_simulator.environment import (
    Environment,
    EnvironmentConfig,
    GroundStation,
)
from satellite_simulator.faults import (
    Composition,
    EffectDomain,
    FaultDefinition,
    FaultManager,
    FaultSpec,
    Hook,
)
from satellite_simulator.interfaces import (
    AttitudeTruth,
    Command,
    Frame,
    LoadRequest,
    ModuleConfig,
    ModuleInputs,
    ModuleSnapshot,
    NavigationSample,
    PortMessage,
    PowerDraw,
    PowerGrantSet,
    Quality,
    StepContext,
    StepResult,
    Vector,
)
from satellite_simulator.simulator import (
    IdealPowerSupply,
    ScenarioConfig,
    SimulationConfig,
    build_simulation,
    run_all,
    run_subsystem,
)
from satellite_simulator.telemetry import LegacyColumn, LegacyCsvAdapter, OutputConfig

START = datetime(2024, 4, 22, tzinfo=UTC)
TLE = (
    "1 56309U 23057B   24036.15426756  .00009021  00000-0  66819-3 0  9996",
    "2 56309   9.9951   5.8507 0007970 155.3110 204.7486 14.98867619 43335",
)


def attitude(k):
    return AttitudeTruth(k, np.array([0.0, 0, 0, 1]), np.array([float(k), 0, 0]), 1e-12)


def present(value: Vector | None) -> Vector:
    assert value is not None
    return value


def loss(start=1, duration=2, identifier="loss"):
    return FaultSpec(
        identifier,
        "OBC",
        "GNSS",
        "gnss_lock_loss",
        EffectDomain.MEASUREMENT,
        Hook.SENSOR_OUTPUT,
        start,
        duration,
    )


class Probe:
    """A test double that exercises the same lifecycle as a subsystem."""

    def __init__(self, trace=None, *, overdraw=False):
        self.trace = trace if trace is not None else []
        self.overdraw = overdraw
        self.power_plan: PowerGrantSet | None = None

    def initialize(self, config, rng, initial_state=None):
        self.config = config
        self.rng = rng
        key = config.module_id
        ports = {"attitude_truth": attitude(0)} if key == "ADCS" else {}
        self.initial = ModuleSnapshot(key, 0, {"counter": 0}, ports, rng.get_state())
        return self.reset()

    def reset(self, initial_state=None):
        self.state = self.initial if initial_state is None else initial_state
        self.rng.set_state(self.state.rng_state)
        self.pending = None
        return self.state

    def get_state(self):
        return self.state

    def estimate_power(self, context, inputs, faults):
        assert not inputs.power_grants
        self.trace.append((context.t_s, "estimate", self.config.module_id))
        return tuple(
            LoadRequest(load, self.config.module_id, "bench", 2.0, 4.0, 1)
            for load in self.config.power_ports
        )

    def step(self, context, inputs, faults):
        key, k = self.config.module_id, context.t_s
        assert self.pending is None
        self.trace.append((k, "step", key))
        values = {
            "noise": self.rng.measurement.random(),
            "counter": self.state.state["counter"],
        }
        self.next_rng = self.rng.get_state()
        self.rng.set_state(self.state.rng_state)
        ports, effects = {}, ()
        if key == "COMM":
            values["commands"] = [cmd.command_id for cmd in inputs.commands]
            command = Command(f"uplink-{k}", "ground", "OBC", "route", k, k + 1)
            ports["uplink_commands"] = PortMessage(
                key, k, k + 1, True, Quality.VALID, [command]
            )
        elif key == "OBC":
            change = FaultManager.apply(
                faults, Hook.SENSOR_OUTPUT, "GNSS", {"locked": True}
            )
            locked = change.effective_payload["locked"] is True
            values["locked"] = locked
            effects = change.effects
            ports["navigation"] = NavigationSample(
                key,
                k,
                k + 1,
                locked,
                Quality.VALID if locked else Quality.INVALID,
                context.timestamp_utc,
                None,
                None,
                np.array([1.0, 2, 3]) if locked else None,
                None,
                Frame.GCRF,
                locked,
                False,
                str(locked),
            )
            uplink = inputs.previous_ports.get("COMM", {}).get("uplink_commands")
            commands = (
                (
                    Command(
                        uplink.payload[0].command_id, key, "COMM", "dispatch", k, k + 1
                    ),
                )
                if uplink
                else ()
            )
            ports["commands_by_target"] = PortMessage(
                key, k, k + 1, True, Quality.VALID, {"COMM": commands}
            )
        elif key == "ADCS":
            nav = inputs.previous_ports.get("OBC", {}).get("navigation")
            values["nav_locked"] = bool(nav and nav.valid)
            values["sees_truth"] = any(
                "attitude_truth" in value for value in inputs.previous_ports.values()
            )
            ports["attitude_truth"] = attitude(k + 1)
        elif key == "EPS":
            values["attitude_second"] = inputs.attitude_truth_at_k.state_t_s
            values["settled_w"] = sum(
                draw.interval_mean_power_w for draw in inputs.actual_power_draws
            )
            assert inputs.power_plan is self.power_plan
        draws = []
        for grant in inputs.power_grants.values():
            if grant.enabled:
                power = (
                    grant.power_limit_w + 1
                    if self.overdraw
                    else grant.power_limit_w / 2
                )
                current = power / grant.voltage_v
            else:
                power, current = 0, 0
            draws.append(PowerDraw(grant.load_id, k, k + 1, power, current))
        self.pending = StepResult(
            key,
            k,
            k + 1,
            values,
            dict.fromkeys(values, Quality.VALID),
            {"counter": k + 1},
            ports,
            tuple(draws),
            fault_effects=effects,
        )
        return self.pending

    def commit(self, result):
        assert self.pending is result
        self.trace.append((result.sample_t_s, "commit", result.module_id))
        self.rng.set_state(self.next_rng)
        self.state = ModuleSnapshot(
            result.module_id,
            result.state_t_s,
            result.next_state,
            result.next_ports,
            self.rng.get_state(),
        )
        self.pending = None
        return self.state


class EpsProbe(Probe):
    def resolve_power(
        self, context, attitude_truth_at_k, requests, commands, subsystem_health, faults
    ):
        self.trace.append((context.t_s, "resolve", "EPS"))
        assert attitude_truth_at_k.omega_body_rad_s[0] == context.t_s
        stub = IdealPowerSupply({"bench": 5.0})
        self.power_plan = replace(
            stub.resolve_power(
                context,
                attitude_truth_at_k,
                requests,
                commands,
                subsystem_health,
                faults,
            ),
            generation_power_w=4,
            internal_power_budget_w=0,
        )
        return self.power_plan


def config(*modules, **kwargs):
    return SimulationConfig(
        START,
        5,
        {
            key: ModuleConfig(
                key,
                "probe",
                power_ports=(f"{key}.load",) if key in ("OBC", "COMM") else (),
            )
            for key in modules
        },
        **kwargs,
    )


class SchedulingTests(unittest.TestCase):
    def test_integration_uses_committed_ports_and_settles_eps_last(self):
        trace = []
        modules = {
            key: (EpsProbe(trace) if key == "EPS" else Probe(trace))
            for key in ("EPS", "ADCS", "OBC", "COMM")
        }
        scenario = ScenarioConfig(
            payload_requests=(LoadRequest("PAYLOAD.test", "PAYLOAD", "bench", 2, 4, 2),)
        )
        setup = config(*modules, fault_specs=(loss(),), scenario_config=scenario)
        real_sample = Environment.sample
        with (
            patch.object(
                Environment, "sample", autospec=True, side_effect=real_sample
            ) as sample,
            build_simulation(setup, modules=modules) as sim,
        ):
            rows = [sim.step().telemetry_record for _ in range(5)]
        self.assertEqual(sample.call_count, 5)
        order = ["COMM", "OBC", "ADCS", "EPS"]
        phases = (
            [("estimate", key) for key in order]
            + [("resolve", "EPS")]
            + [("step", key) for key in order]
            + [("commit", key) for key in order]
        )
        self.assertEqual([item[1:] for item in trace[:13]], phases)
        self.assertEqual([row["step_index"] for row in rows], list(range(5)))
        self.assertEqual(
            [row["timestamp_unix_s"] for row in rows],
            [START.timestamp() + k for k in range(5)],
        )
        self.assertEqual(
            [row["faults"]["applied_fault_ids"] for row in rows],
            [[], ["loss"], ["loss"], [], []],
        )
        self.assertEqual(
            [row["faults"]["detected_fault_ids"] for row in rows], [[]] * 5
        )
        self.assertEqual(
            [[ev["kind"] for ev in row["events"]] for row in rows],
            [[], ["fault_enter"], [], ["fault_exit"], []],
        )
        values = [row["telemetry"] for row in rows]
        self.assertEqual(
            [value["ADCS.nav_locked"] for value in values],
            [False, True, False, False, True],
        )
        self.assertEqual(
            [value["COMM.commands"] for value in values],
            [[], [], ["uplink-0"], ["uplink-1"], ["uplink-2"]],
        )
        self.assertEqual(
            [value["EPS.attitude_second"] for value in values], list(range(5))
        )
        self.assertTrue(
            all(
                not value["ADCS.sees_truth"] and value["EPS.settled_w"] == 4
                for value in values
            )
        )

    def test_failed_power_validation_does_not_commit_and_checkpoint_replays(self):
        obc = Probe(overdraw=True)
        setup = config("OBC", seed=17, fault_specs=(loss(),))
        with build_simulation(
            setup, modules={"OBC": obc}, supply=IdealPowerSupply({"bench": 5})
        ) as sim:
            checkpoint = sim.snapshot()
            with self.assertRaisesRegex(ValueError, "power draw"):
                sim.step()
            self.assertEqual(obc.get_state().state_t_s, 0)
            with self.assertRaises(RuntimeError):
                sim.snapshot()
            obc.overdraw = False
            sim.restore(checkpoint)
            sim.step()
            checkpoint = sim.snapshot()
            expected = [sim.step().telemetry_record for _ in range(3)]
            sim.restore(checkpoint)
            self.assertEqual([sim.step().telemetry_record for _ in range(3)], expected)

    def test_replay_can_reuse_actual_grants_and_no_power_is_not_an_error(self):
        setup = config("OBC")
        with build_simulation(
            setup, modules={"OBC": Probe()}, supply=IdealPowerSupply({"bench": 0})
        ) as sim:
            result = sim.step()
        self.assertEqual(result.power_draws[0].interval_mean_current_a, 0)

        class Replay:
            def get_inputs(self, module_id, context, prior_snapshot):
                return ModuleInputs(power_grants=result.power.grants)

        with build_simulation(
            replace(setup, run_mode="standalone"),
            modules={"OBC": Probe()},
            input_provider=Replay(),
        ) as sim:
            replayed = sim.step()
        self.assertEqual(replayed.power_draws, result.power_draws)
        self.assertEqual(
            replayed.telemetry_record["telemetry"], result.telemetry_record["telemetry"]
        )


class FaultTests(unittest.TestCase):
    def test_stable_composition_and_no_change_reporting(self):
        manager = FaultManager(17)
        manager.register(
            FaultDefinition(
                "bias",
                "OBC",
                frozenset({"GNSS"}),
                EffectDomain.MEASUREMENT,
                Hook.SENSOR_OUTPUT,
                frozenset({"x"}),
                lambda parameters: self.assertEqual(list(parameters), ["offset"]),
                lambda payload, parameters, rng: {
                    "x": cast(float, payload["x"]) + cast(float, parameters["offset"])
                },
                Composition.ADD,
            )
        )
        specs = [
            FaultSpec(
                identifier,
                "OBC",
                "GNSS",
                "bias",
                EffectDomain.MEASUREMENT,
                Hook.SENSOR_OUTPUT,
                0,
                1,
                {"offset": offset},
                priority=priority,
                composition=Composition.ADD,
            )
            for identifier, offset, priority in (
                ("last", 1, 2),
                ("neg", -1e20, 1),
                ("pos", 1e20, 0),
            )
        ]
        manager.configure(specs)
        env = Environment()
        env.initialize(EnvironmentConfig())
        frame = manager.begin_step(
            StepContext("test", 0, 0, START, env.sample(0, START))
        )
        ctx = manager.for_module(frame, "OBC")
        result = manager.apply(ctx, Hook.SENSOR_OUTPUT, "GNSS", {"x": 0})
        self.assertEqual(result.effective_payload["x"], 1)
        self.assertEqual(
            manager.apply(ctx, Hook.SENSOR_OUTPUT, "GNSS", {"x": 0}), result
        )
        missed = manager.end_step([])
        self.assertTrue(
            all(effect.reason == "hook_not_reached" for effect in missed.effects)
        )
        self.assertFalse(missed.labels["fault.bias"])

    def test_exclusive_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "incompatible overlapping"):
            build_simulation(
                config("OBC", fault_specs=(loss(), loss(2, 1, "overlap"))),
                modules={"OBC": Probe()},
            )


class EnvironmentTests(unittest.TestCase):
    def test_offline_physical_state_uses_rotating_velocity_and_finite_field(self):
        from ppigrf import igrf

        env = Environment()
        with patch(
            "socket.socket.connect",
            side_effect=AssertionError("environment must be offline"),
        ):
            env.initialize(
                EnvironmentConfig(
                    tle_lines=TLE,
                    earth_radius_m=6_378_145,
                    eclipse_margin_m=100_000,
                    ground_station=GroundStation("baseline", 1.3521, 103.8198, 10, 10),
                    igrf_coefficients_path=Path(
                        inspect.signature(igrf).parameters["coeff_fn"].default
                    ),
                    parameter_sources=dict.fromkeys(
                        (
                            "tle_lines",
                            "earth_radius_m",
                            "eclipse_margin_m",
                            "ground_station",
                        ),
                        "test fixture",
                    ),
                )
            )
            left, middle, right = [
                env.sample(k, START + timedelta(seconds=k)) for k in range(3)
            ]
            eclipsed = env.sample(3600, START + timedelta(hours=1))
        velocity = (present(right.position_itrf_m) - present(left.position_itrf_m)) / 2
        np.testing.assert_allclose(
            present(middle.velocity_itrf_m_s), velocity, atol=0.25, rtol=0
        )
        self.assertGreater(np.linalg.norm(present(middle.position_gcrf_m)), 6.7e6)
        self.assertAlmostEqual(
            float(np.linalg.norm(present(middle.sun_direction_gcrf_unit))),
            1.0,
            places=12,
        )
        self.assertTrue(
            1e-5 < np.linalg.norm(present(middle.magnetic_field_gcrf_t)) < 1e-4
        )
        self.assertIsNotNone(middle.range_m)
        self.assertGreater(cast(float, middle.range_m), 0)
        self.assertFalse(middle.ground_station_visible)
        self.assertFalse(middle.eclipse)
        self.assertTrue(eclipsed.eclipse)
        self.assertEqual(middle.quality["solar_irradiance_w_m2"], Quality.UNSUPPORTED)
        with self.assertRaises(ValueError):
            present(middle.position_gcrf_m).setflags(write=True)

    def test_missing_required_environment_data_fails_at_build(self):
        setup = config("OBC")
        setup = replace(
            setup,
            module_configs={
                "OBC": replace(
                    setup.module_configs["OBC"],
                    required_environment_fields=("position_gcrf_m",),
                )
            },
        )
        with self.assertRaisesRegex(ValueError, "environment does not provide"):
            build_simulation(setup, modules={"OBC": Probe()})


class OutputTests(unittest.TestCase):
    def test_output_is_streamed_with_master_index_and_separate_metadata(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "samples.jsonl"
            setup = config(
                "OBC",
                output_config=OutputConfig(path, buffer_rows=2),
                fault_specs=(loss(),),
            )
            summary = run_all(
                setup, modules={"OBC": Probe()}, supply=IdealPowerSupply({"bench": 5})
            )
            self.assertEqual(summary.final_snapshot.modules["OBC"].state_t_s, 5)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(rows), 5)
            self.assertNotIn("truth", rows[0])
            metadata = json.loads(summary.output_paths[1].read_text())
            self.assertEqual(
                metadata["telemetry_schema"], {"OBC": ["counter", "locked", "noise"]}
            )
            self.assertEqual(metadata["input_latency_steps"], 1)
            with self.assertRaises(FileExistsError):
                build_simulation(setup, modules={"OBC": Probe()})
            stream = io.StringIO()
            LegacyCsvAdapter(
                (
                    LegacyColumn(
                        "LOCK_N", "OBC.locked", "bool", "bool", active_low=True
                    ),
                    LegacyColumn(
                        "legacy_epoch_ms", "timestamp_unix_s", "s", "ms", scale=1000
                    ),
                )
            ).write(stream, rows)
            written = list(csv.DictReader(io.StringIO(stream.getvalue())))
            self.assertEqual(
                [row["LOCK_N"] for row in written], ["0", "1", "1", "0", "0"]
            )
            self.assertEqual(
                float(written[1]["legacy_epoch_ms"]), (START.timestamp() + 1) * 1000
            )
            self.assertEqual(written[2]["t_s"], "2")

    def test_file_backed_run_rejects_rewind_and_supports_debug_truth(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "debug.jsonl"
            setup = config(
                "ADCS",
                output_config=OutputConfig(path, debug_truth=True),
            )
            with build_simulation(setup, modules={"ADCS": Probe()}) as sim:
                checkpoint = sim.snapshot()
                sim.step()
                with self.assertRaisesRegex(ValueError, "cannot restore"):
                    sim.restore(checkpoint)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertIn("truth", rows[0])
            self.assertEqual(rows[0]["truth"]["attitude_at_k_plus_1"]["state_t_s"], 1)


class ContractValidationTests(unittest.TestCase):
    def test_telemetry_units_validation_and_standalone_runner(self):
        valid_units = {"counter": "1", "locked": "bool", "noise": "1"}
        setup = SimulationConfig(
            START,
            2,
            {
                "OBC": ModuleConfig(
                    "OBC",
                    "probe",
                    power_ports=("OBC.load",),
                    telemetry_units=valid_units,
                )
            },
            seed=42,
        )

        class StubInputs:
            def get_inputs(self, module_id, context, prior_snapshot):
                return ModuleInputs()

        summary = run_subsystem(
            "OBC",
            setup,
            StubInputs(),
            module=Probe(),
            supply=IdealPowerSupply({"bench": 5.0}),
        )
        self.assertEqual(summary.completed_steps, 2)
        modules_meta = cast(dict[str, dict[str, object]], summary.metadata["modules"])
        self.assertEqual(modules_meta["OBC"]["telemetry_units"], valid_units)

        bad_setup = SimulationConfig(
            START,
            1,
            {
                "OBC": ModuleConfig(
                    "OBC",
                    "probe",
                    power_ports=("OBC.load",),
                    telemetry_units={"counter": "1"},
                )
            },
        )
        obc = Probe()
        with (
            build_simulation(
                bad_setup,
                modules={"OBC": obc},
                supply=IdealPowerSupply({"bench": 5.0}),
            ) as sim,
            self.assertRaisesRegex(ValueError, "telemetry fields do not match"),
        ):
            sim.step()
        self.assertEqual(obc.get_state().state_t_s, 0)

    def test_seeded_repeatability_and_type_invariants(self):
        setup = config("COMM", "OBC", seed=99)
        first = run_all(
            setup,
            modules={"COMM": Probe(), "OBC": Probe()},
            supply=IdealPowerSupply({"bench": 5.0}),
        )
        second = run_all(
            setup,
            modules={"COMM": Probe(), "OBC": Probe()},
            supply=IdealPowerSupply({"bench": 5.0}),
        )
        self.assertEqual(
            first.final_snapshot.modules["OBC"].state,
            second.final_snapshot.modules["OBC"].state,
        )
        first_nav = first.final_snapshot.modules["OBC"].next_ports["navigation"]
        second_nav = second.final_snapshot.modules["OBC"].next_ports["navigation"]
        assert isinstance(first_nav, NavigationSample)
        assert isinstance(second_nav, NavigationSample)
        self.assertEqual(first_nav.sample_t_s, second_nav.sample_t_s)
        with self.assertRaisesRegex(ValueError, "norm one"):
            AttitudeTruth(0, np.array([1.0, 1.0, 0.0, 0.0]), np.zeros(3), 1e-12)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            NavigationSample(
                "OBC",
                0,
                1,
                True,
                Quality.VALID,
                START,
                None,
                None,
                None,
                None,
                Frame.GCRF,
                True,
                False,
                "locked",
            )
        with self.assertRaisesRegex(ValueError, "unsupported telemetry"):
            StepResult(
                "OBC",
                0,
                1,
                {"x": 1.0},
                {"x": Quality.UNSUPPORTED},
                {},
            )


if __name__ == "__main__":
    unittest.main()
