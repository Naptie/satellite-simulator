"""COMM acceptance with synthetic bench parameters, not flight configuration."""

import unittest
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from satellite_simulator.environment import EnvironmentState
from satellite_simulator.faults import (
    EffectDomain,
    FaultSpec,
    Hook,
    default_fault_manager,
)
from satellite_simulator.interfaces import (
    Command,
    HealthReport,
    ModuleInputs,
    Packet,
    PacketReceipt,
    ParameterSource,
    PortMessage,
    PowerGrant,
    Quality,
    RandomStreams,
    StepContext,
    StepResult,
)
from satellite_simulator.simulator import (
    IdealPowerSupply,
    SimulationConfig,
    build_simulation,
    run_subsystem,
)
from satellite_simulator.subsystems import COMM
from satellite_simulator.subsystems.comm_pair import default_pair_scenario, pair_config
from satellite_simulator.telemetry import json_value

START = datetime(2026, 12, 4, tzinfo=UTC)


def bench_config():
    scenario = default_pair_scenario()
    scenario["parameters"].update(
        max_queue_bytes=100, uhf_bytes_per_s=4, sband_bytes_per_s=6
    )
    return pair_config(scenario, 4).module_configs["COMM"]


def context(k, visible: bool | None = True):
    timestamp = START + timedelta(seconds=k)
    env = EnvironmentState(
        k,
        timestamp,
        ground_station_id="test_station" if visible is not None else None,
        ground_station_visible=visible,
    )
    return StepContext("bench", k, k, timestamp, env)


def grants(**overrides):
    values = {
        component: PowerGrant(f"COMM.{component}", "bench", True, 5.0, 20.0, "bench")
        for component in ("CIM", "UHF", "SBAND")
    }
    values.update(overrides)
    return {value.load_id: value for value in values.values()}


def packet(identifier="p", size=10, radio="SBAND"):
    return Packet(identifier, "OBC", "ground", 0, size, {"radio": radio})


def inputs(k=0, packets=(), commands=(), power=None, sample=None, valid=True):
    previous = {}
    if packets:
        sample = max(0, k - 1) if sample is None else sample
        previous = {
            "OBC": {
                "downlink_packets": PortMessage(
                    "OBC",
                    sample,
                    k,
                    valid,
                    Quality.VALID if valid else Quality.INVALID,
                    packets,
                )
            }
        }
    return ModuleInputs(commands, grants() if power is None else power, previous)


def message(result: StepResult, name: str) -> PortMessage:
    value = result.next_ports[name]
    assert isinstance(value, PortMessage)
    return value


def receipts_of(result: StepResult) -> tuple[PacketReceipt, ...]:
    value = message(result, "downlink_receipts").payload
    assert isinstance(value, tuple)
    result_items: list[PacketReceipt] = []
    for item in value:
        assert isinstance(item, PacketReceipt)
        result_items.append(item)
    return tuple(result_items)


def health(result: StepResult) -> HealthReport:
    value = result.next_ports["health"]
    assert isinstance(value, HealthReport)
    return value


def temperature(value: object) -> float:
    assert isinstance(value, (int, float))
    return float(value)


class CommTests(unittest.TestCase):
    def setUp(self):
        self.model = COMM()
        self.model.initialize(bench_config(), RandomStreams(7, "COMM"))
        self.manager = default_fault_manager(7)
        self.manager.configure(())

    def advance(self, k, supplied=None, visible: bool | None = True):
        ctx = context(k, visible)
        frame = self.manager.begin_step(ctx)
        faults = self.manager.for_module(frame, "COMM")
        result = self.model.step(ctx, supplied or inputs(k), faults)
        self.manager.end_step((result,))
        self.model.commit(result)
        return result

    def test_power_estimate_and_step_are_transactional(self):
        original = self.model.get_state()
        ctx = context(0)
        frame = self.manager.begin_step(ctx)
        faults = self.manager.for_module(frame, "COMM")
        for _ in range(2):
            requests = self.model.estimate_power(ctx, ModuleInputs(), faults)
            self.assertEqual(
                [item.requested_power_w for item in requests], [20, 20, 20]
            )
        result = self.model.step(ctx, inputs(), faults)
        self.assertIs(self.model.get_state(), original)
        self.assertEqual(self.model.get_state().rng_state, original.rng_state)
        with self.assertRaises(ValueError):
            self.model.commit(replace(result))
        self.model.commit(result)
        with self.assertRaises(ValueError):
            self.model.commit(result)
        self.assertEqual(self.model.get_state().state_t_s, 1)

    def test_partial_delivery_shares_bandwidth_and_deduplicates(self):
        first = self.advance(0, inputs(packets=(packet("a"), packet("b", 3))))
        receipts = receipts_of(first)
        self.assertEqual(
            [
                (item.packet_id, item.status, item.transmitted_bytes)
                for item in receipts
            ],
            [("a", "PARTIAL", 6)],
        )
        second = self.advance(1, inputs(1, packets=(packet("a"), packet("b", 3))))
        receipts = receipts_of(second)
        self.assertEqual(
            [
                (item.packet_id, item.status, item.transmitted_bytes)
                for item in receipts
            ],
            [("a", "DELIVERED", 10), ("b", "PARTIAL", 2)],
        )
        final = self.advance(2)
        self.assertEqual(final.telemetry["queue_remaining_bytes"], 0)

    def test_uhf_fault_changes_uplink_and_delivery_but_not_sband(self):
        self.manager = default_fault_manager(7)
        self.manager.configure(
            (
                FaultSpec(
                    "uhf",
                    "COMM",
                    "UHF",
                    "uhf_link_down",
                    EffectDomain.LINK,
                    Hook.LINK,
                    0,
                    1,
                ),
            )
        )
        decoded = Command("decoded", "ground", "OBC", "schedule", 0, 1)
        envelope = Command(
            "receive",
            "ground",
            "COMM",
            "receive_uplink",
            0,
            0,
            payload={"command": decoded},
        )
        first = self.advance(
            0,
            inputs(
                packets=(packet("u", 4, "UHF"), packet("s", 6)),
                commands=(envelope,),
            ),
        )
        self.assertFalse(first.telemetry["uhf_link_available"])
        self.assertTrue(first.telemetry["sband_link_available"])
        self.assertEqual(message(first, "uplink_commands").payload, ())
        self.assertEqual(
            [item.packet_id for item in receipts_of(first)],
            ["s"],
        )
        self.assertTrue(any(effect.applied for effect in first.fault_effects))
        second = self.advance(1)
        self.assertEqual(receipts_of(second)[0].packet_id, "u")

    def test_cim_fault_freezes_heartbeat_and_blocks_delivery(self):
        self.manager = default_fault_manager(7)
        self.manager.configure(
            (
                FaultSpec(
                    "cim",
                    "COMM",
                    "CIM",
                    "cim_no_response",
                    EffectDomain.PHYSICAL,
                    Hook.COMPONENT_STATE,
                    1,
                    1,
                ),
            )
        )
        self.advance(0, inputs(packets=(packet(),)))
        failed = self.advance(1)
        self.assertFalse(health(failed).responsive)
        self.assertEqual(health(failed).heartbeat_counter, 1)
        self.assertEqual(failed.telemetry["queue_remaining_bytes"], 4)
        self.assertEqual(failed.detected_fault_ids, ())
        recovered = self.advance(2)
        self.assertEqual(recovered.telemetry["queue_remaining_bytes"], 0)
        self.assertEqual(health(recovered).heartbeat_counter, 2)

    def test_no_contact_retains_queue_and_uses_standby_power(self):
        off = self.advance(0, inputs(packets=(packet(),)), visible=False)
        self.assertEqual(off.telemetry["queue_remaining_bytes"], 10)
        for draw in off.power_draws:
            self.assertGreater(draw.interval_mean_power_w, 0)
            self.assertLessEqual(draw.interval_mean_power_w, 20)
        self.assertLess(temperature(off.telemetry["uhf_interval_mean_power_w"]), 0.01)
        resumed = self.advance(1)
        self.assertEqual(resumed.telemetry["queue_remaining_bytes"], 4)

    def test_missing_geometry_and_temperatures_are_unsupported(self):
        result = self.advance(0, visible=None)
        for name in ("groundpass", "cim_temperature_deg_c", "uhf_temperature_deg_c"):
            self.assertIsNone(result.telemetry[name])
            self.assertEqual(result.quality[name], Quality.UNSUPPORTED)
        self.assertFalse(result.telemetry["uhf_link_available"])

    def test_undervoltage_or_insufficient_grant_draws_zero(self):
        result = self.advance(
            0,
            inputs(
                power=grants(
                    UHF=PowerGrant("COMM.UHF", "bench", True, 3, 2, "low_voltage"),
                    SBAND=PowerGrant("COMM.SBAND", "bench", True, 5, 0, "limited"),
                )
            ),
        )
        for radio in ("uhf", "sband"):
            self.assertFalse(result.telemetry[f"{radio}_powered"])
            self.assertEqual(result.telemetry[f"{radio}_interval_mean_power_w"], 0)
        for draw in result.power_draws:
            self.assertAlmostEqual(
                draw.interval_mean_current_a * 5, draw.interval_mean_power_w
            )

    def test_power_cycle_preserves_queue_and_counts_one_reset(self):
        self.advance(0, inputs(packets=(packet(),)))
        disabled = PowerGrant("COMM.CIM", "bench", False, 0, 0, "off")
        off = self.advance(1, inputs(1, power=grants(CIM=disabled)))
        self.assertEqual(off.telemetry["queue_remaining_bytes"], 4)
        restored = self.advance(2)
        receipt = receipts_of(restored)[0]
        self.assertEqual((receipt.status, receipt.transmitted_bytes), ("DELIVERED", 10))
        self.assertEqual(restored.telemetry["reset_count"], 1)
        self.assertEqual(restored.telemetry["session_uptime_s"], 0)
        self.assertEqual(self.advance(3).telemetry["reset_count"], 1)

    def test_future_expired_duplicate_and_radio_commands(self):
        disable = Command(
            "disable",
            "OBC",
            "COMM",
            "set_radio",
            0,
            1,
            payload={"radio": "SBAND", "enabled": False},
        )
        expired = Command("expired", "OBC", "COMM", "reset_cim", 0, 0, 0)
        first = self.advance(0, inputs(commands=(disable,)))
        self.assertTrue(first.telemetry["sband_enabled"])
        second = self.advance(1, inputs(1, commands=(disable, expired)))
        self.assertFalse(second.telemetry["sband_enabled"])
        self.assertEqual(second.telemetry["sband_interval_mean_power_w"], 0)
        self.assertEqual(
            [
                event.details["reason"]
                for event in second.events
                if event.kind == "command_rejected"
            ],
            ["duplicate", "expired"],
        )
        self.assertEqual(second.telemetry["reset_count"], 0)

    def test_uplink_is_published_for_the_next_second_once(self):
        decoded = Command("decoded", "ground", "ADCS", "point", 0, 2)
        envelope = Command(
            "receive",
            "ground",
            "COMM",
            "receive_uplink",
            0,
            0,
            payload={"command": decoded},
        )
        first = self.advance(0, inputs(commands=(envelope,)))
        port = message(first, "uplink_commands")
        self.assertEqual(
            (port.sample_t_s, port.available_t_s, port.payload), (0, 1, (decoded,))
        )
        duplicate = replace(
            envelope, command_id="another", issued_t_s=1, execute_at_s=1
        )
        second = self.advance(1, inputs(1, commands=(duplicate,)))
        self.assertEqual(message(second, "uplink_commands").payload, ())
        self.assertEqual(second.events[0].details["reason"], "duplicate_uplink")

    def test_queue_capacity_invalid_radio_stale_and_invalid_ports(self):
        result = self.advance(
            0, inputs(packets=(packet("big", 101), packet("bad", 1, "X")))
        )
        self.assertEqual(
            [item.reason for item in receipts_of(result)],
            ["queue_full", "invalid_packet"],
        )
        self.advance(1, inputs(1, packets=(packet("invalid"),), valid=False))
        stale = self.advance(2, inputs(2, packets=(packet("stale"),), sample=0))
        self.assertEqual(stale.telemetry["queue_remaining_bytes"], 0)
        self.assertEqual(stale.events[0].kind, "input_ignored")

    def test_reset_restores_initial_state_and_rejects_wrong_model(self):
        with self.assertRaises(RuntimeError):
            COMM().reset()
        initial = self.model.get_state()
        self.advance(0, inputs(packets=(packet(),)))
        self.assertEqual(json_value(self.model.reset()), json_value(initial))
        with self.assertRaises(ValueError):
            self.model.reset(replace(initial, module_id="OBC"))
        for identifier in ("unknown", "comm.logical-thermal.v1"):
            with self.assertRaises(ValueError):
                self.model.initialize(
                    replace(bench_config(), model_id=identifier),
                    RandomStreams(7, "COMM"),
                )

    def test_configuration_rejects_missing_parameters_retired_thermal_and_noise(self):
        cfg = bench_config()
        parameters, sources = dict(cfg.parameters), dict(cfg.parameter_sources)
        parameters.pop("uhf_bytes_per_s")
        sources.pop("uhf_bytes_per_s")
        with self.assertRaises(ValueError):
            self.model.initialize(
                replace(cfg, parameters=parameters, parameter_sources=sources),
                RandomStreams(7, "COMM"),
            )
        parameters, sources = dict(cfg.parameters), dict(cfg.parameter_sources)
        parameters["cim_thermal_tau_s"] = 60
        sources["cim_thermal_tau_s"] = ParameterSource("synthetic", "tau", "s")
        with self.assertRaises(ValueError):
            self.model.initialize(
                replace(cfg, parameters=parameters, parameter_sources=sources),
                RandomStreams(7, "COMM"),
            )
        with self.assertRaises(ValueError):
            self.model.initialize(
                replace(cfg, noise_config={"unknown": 1}), RandomStreams(7, "COMM")
            )

    def test_missing_grants_fail_before_staging(self):
        ctx = context(0)
        faults = self.manager.for_module(self.manager.begin_step(ctx), "COMM")
        original = self.model.get_state()
        with self.assertRaises(ValueError):
            self.model.step(ctx, ModuleInputs(), faults)
        self.assertIs(self.model.get_state(), original)

    def test_parameter_source_unit_mismatch_is_rejected(self):
        cfg = bench_config()
        sources = dict(cfg.parameter_sources)
        sources["uhf_active_power_w"] = ParameterSource("synthetic", "power", "mW")
        with self.assertRaisesRegex(ValueError, "expected source unit W"):
            COMM().initialize(
                replace(cfg, parameter_sources=sources), RandomStreams(7, "COMM")
            )

    def test_commanded_reset_preserves_queue_and_reference_cools_while_unpowered(self):
        self.advance(0, inputs(packets=(packet(),)))
        reset = Command("reset", "OBC", "COMM", "reset_cim", 1, 1)
        result = self.advance(1, inputs(1, commands=(reset,)))
        self.assertEqual(result.telemetry["reset_count"], 1)
        self.assertEqual(receipts_of(result)[0].status, "DELIVERED")
        self.assertEqual(result.telemetry["cumulative_dropped_bytes"], 0)
        disabled = PowerGrant("COMM.SBAND", "bench", False, 0, 0, "off")
        cooled = self.advance(2, inputs(2, power=grants(SBAND=disabled)))
        self.assertLessEqual(
            temperature(cooled.telemetry["reference_pab_temperature_ltu"]),
            temperature(result.telemetry["reference_pab_temperature_ltu"]),
        )


class ReplayInputs:
    """Synthetic OBC replay; not an OBC hardware model."""

    def get_inputs(self, module_id, context, prior_snapshot):
        return inputs(context.t_s, packets=(packet(),), power={})


class CommIntegrationTests(unittest.TestCase):
    def test_build_simulation_checkpoint_replay_and_standalone_match(self):
        cfg = SimulationConfig(START, 4, {"COMM": bench_config()}, seed=7)
        # Geometry comes from a deterministic bench fixture, not invented orbit data.
        with patch(
            "satellite_simulator.simulator.Environment.sample",
            side_effect=lambda k, timestamp: context(k).environment,
        ):
            with build_simulation(
                cfg,
                modules={"COMM": COMM()},
                supply=IdealPowerSupply({"bench": 5}),
                input_provider=ReplayInputs(),
            ) as simulation:
                first = simulation.step()
                saved = simulation.snapshot()
                expected = [json_value(simulation.step()) for _ in range(3)]
                simulation.restore(saved)
                actual = [json_value(simulation.step()) for _ in range(3)]
                self.assertEqual(expected, actual)
                final = simulation.snapshot().modules["COMM"]
                self.assertEqual(first.module_results["COMM"].sample_t_s, 0)
                self.assertEqual(final.state["queue"], {})
            standalone = run_subsystem(
                "COMM",
                cfg,
                ReplayInputs(),
                module=COMM(),
                supply=IdealPowerSupply({"bench": 5}),
            )
        self.assertEqual(standalone.completed_steps, 4)
        self.assertEqual(standalone.output_paths, ())
        self.assertEqual(
            json_value(standalone.final_snapshot.modules["COMM"]), json_value(final)
        )

    def test_declared_telemetry_units_are_validated_by_the_core(self):
        cfg = SimulationConfig(
            START, 1, {"COMM": replace(bench_config(), telemetry_units={"wrong": "1"})}
        )
        with (
            build_simulation(
                cfg, modules={"COMM": COMM()}, supply=IdealPowerSupply({"bench": 5})
            ) as simulation,
            self.assertRaisesRegex(ValueError, "telemetry fields"),
        ):
            simulation.step()


if __name__ == "__main__":
    unittest.main()
