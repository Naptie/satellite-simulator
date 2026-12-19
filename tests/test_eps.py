"""EPS reference equations, coupled power settlement and online fault episodes."""

import unittest
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from math import sqrt
from unittest.mock import patch

from satellite_simulator.environment import EnvironmentState
from satellite_simulator.faults import (
    EffectDomain,
    FaultManager,
    FaultSpec,
    Hook,
    default_fault_manager,
)
from satellite_simulator.interfaces import (
    AttitudeTruth,
    EpsInputs,
    HealthReport,
    LoadRequest,
    PortMessage,
    PowerDraw,
    Quality,
    RandomStreams,
    StepContext,
    vector,
)
from satellite_simulator.simulator import (
    ScenarioConfig,
    SimulationConfig,
    build_simulation,
    run_subsystem,
)
from satellite_simulator.subsystems import EPS, eps_config, register_eps_faults
from satellite_simulator.subsystems.eps import soc_voltage_interpolation
from satellite_simulator.telemetry import json_value

START = datetime(2024, 4, 22, tzinfo=UTC)
LOAD = LoadRequest("PAYLOAD.camera", "PAYLOAD", "bench", 20, 10, 1)


class Geometry:
    supported_fields = frozenset({"eclipse", "sun_direction_gcrf_unit"})

    def __init__(self, eclipse=()):
        self.eclipse = tuple(eclipse)
        self.metadata = {"source": "EPS test +X Sun", "eclipse": self.eclipse}

    def sample(self, t_s, timestamp_utc):
        return EnvironmentState(
            t_s,
            timestamp_utc,
            eclipse=t_s in self.eclipse,
            sun_direction_gcrf_unit=vector([1, 0, 0], "Sun"),
        )


def fault(kind, start, duration, **parameters):
    pv = kind == "pv_low_efficiency"
    return FaultSpec(
        kind,
        "EPS",
        "PV" if pv else "BMM",
        kind,
        EffectDomain.PHYSICAL,
        Hook.GENERATION if pv else Hook.COMPONENT_STATE,
        start,
        duration,
        parameters,
    )


def config(seconds, *faults, initial=None, load=LOAD):
    module = eps_config(
        {"bench": 12}, rail_source="test_eps synthetic rail", initial_conditions=initial
    )
    scenario = ScenarioConfig(payload_requests=(load,) if load else ())
    return SimulationConfig(
        START,
        seconds,
        {"EPS": module},
        seed=42,
        fault_specs=faults,
        scenario_config=scenario,
    )


def run(cfg, eclipse=()):
    with build_simulation(
        cfg, modules={"EPS": EPS()}, environment_provider=Geometry(eclipse)
    ) as sim:
        return [sim.step() for _ in range(cfg.duration_s)]


def reports(step):
    return json_value(step.module_results["EPS"].telemetry)


class EpsTests(unittest.TestCase):
    def test_notebook_channels_cell_curve_and_interval_energy(self):
        for soc, mv in ((0, 2500), (0.2, 3450), (0.85, 3900), (0.925, 4025), (1, 4150)):
            self.assertAlmostEqual(soc_voltage_interpolation(soc), mv)
        sun, dark, recovery = run(config(3), eclipse=(1,))
        first, second = reports(sun), reports(dark)
        self.assertEqual(first["Batt_soc"], [0.9] * 4)
        self.assertEqual(first["EPS_BMM_Cell_1_I(DoNotUse)"], 6120)
        self.assertEqual(first["EPS_BMM_Cell_1_V"], 3983)
        self.assertEqual(first["EPS_BMM_Pack_V"], 15933)
        self.assertEqual(first["EPS_BMM_Avg_Cell_Temp"], 10)
        self.assertEqual(first.keys(), EPS.TELEMETRY_UNITS.keys())
        self.assertEqual(len([key for key in first if key.startswith("EPS_")]), 84)
        self.assertEqual(
            sun.module_results["EPS"].quality["EPS_BMM_groundpass_mode"],
            Quality.UNSUPPORTED,
        )
        total = 0.0
        for i, parallel in enumerate((4, 4, 4, 4, 3), 1):
            delta = (
                first[f"EPS_AOM_SP_T{2 * i - 1}"] + first[f"EPS_AOM_SP_T{2 * i}"]
            ) / 2 - 25
            vmp = 4 * (2378 - 6.75 * delta)
            imp = parallel * (442.45 + 0.195 * delta)
            self.assertEqual(first[f"EPS_AOM_V-PV-CH{i}"], int(vmp * 1.7))
            self.assertEqual(first[f"EPS_AOM_I-PV-CH{i}"], int(imp))
            self.assertEqual(second[f"EPS_AOM_I-PV-CH{i}"], 0)
            self.assertEqual(second[f"EPS_AOM_V-PV-CH{i}"], 0)
            total += vmp * imp / 1e6
        self.assertAlmostEqual(
            first["interval_mean_generation_power_w"],
            total * 0.98 * first["point_accuracy"],
        )
        self.assertEqual(dark.power.generation_power_w, 0)
        self.assertLess(first["interval_mean_pack_current_a"], 0)
        self.assertGreater(second["interval_mean_pack_current_a"], 0)
        self.assertGreater(second["Batt_soc"][0], first["Batt_soc"][0])
        self.assertLess(reports(recovery)["Batt_soc"][0], second["Batt_soc"][0])
        for step in (sun, dark, recovery):
            t = reports(step)
            self.assertAlmostEqual(
                t["interval_mean_pv_power_w"] + t["interval_mean_battery_power_w"],
                20 + t["interval_mean_internal_power_w"] + t["interval_mean_losses_w"],
            )
            self.assertAlmostEqual(
                t["interval_mean_pack_current_a"] * t["pack_voltage_v"],
                t["interval_mean_pack_power_w"],
            )
            after = json_value(step.module_results["EPS"].next_state)
            battery_w = sum(
                (soc * 6800 - capacity) * 3600 * soc_voltage_interpolation(soc) / 1e6
                for soc, capacity in zip(t["Batt_soc"], after["Batt_I_now"])
            )
            self.assertAlmostEqual(
                battery_w, t["interval_mean_battery_power_w"], places=8
            )

    def test_fault_is_applied_once_before_settlement_and_is_unobservable_in_shadow(
        self,
    ):
        healthy = run(config(5), eclipse=(2,))
        degraded = run(
            config(5, fault("pv_low_efficiency", 1, 3, loweff=0.2)), eclipse=(2,)
        )
        for k, step in enumerate(degraded):
            active = k in (1, 3)
            self.assertEqual(
                step.faults.scheduled_active_fault_ids,
                ("pv_low_efficiency",) if 1 <= k < 4 else (),
            )
            self.assertEqual(step.faults.labels["fault.pv_low_efficiency"], active)
            t = reports(step)
            self.assertEqual(t["PV_LowEfficiency"], active)
            expected = reports(healthy[k])["interval_mean_generation_power_w"] * (
                0.2 if active else 1
            )
            self.assertAlmostEqual(t["interval_mean_generation_power_w"], expected)
            self.assertEqual(
                step.power.generation_power_w, t["interval_mean_generation_power_w"]
            )
            self.assertAlmostEqual(
                t["interval_mean_pack_power_w"]
                - reports(healthy[k])["interval_mean_pack_power_w"],
                reports(healthy[k])["interval_mean_generation_power_w"] - expected,
            )
        self.assertLess(
            reports(degraded[4])["Batt_soc"][0], reports(healthy[4])["Batt_soc"][0]
        )
        outage = run(config(1, fault("pv_low_efficiency", 0, 1, loweff=0)))[0]
        self.assertEqual(outage.power.generation_power_w, 0)
        self.assertEqual(reports(outage)["EPS_AOM_V-PV-CH1"], 0)

    def test_bmm_reset_is_one_pulse_and_can_overlap_pv(self):
        steps = run(
            config(5, fault("bmm_reset", 1, 3), fault("pv_low_efficiency", 1, 1))
        )
        rows = list(map(reports, steps))
        self.assertEqual([t["EPS_BMM_MCU-RESET-COUNT"] for t in rows], [0, 1, 1, 1, 1])
        self.assertEqual(
            [t["BMM_Reset"] for t in rows], [False, True, True, True, False]
        )
        self.assertEqual(
            steps[1].faults.applied_fault_ids, ("bmm_reset", "pv_low_efficiency")
        )
        self.assertEqual(steps[2].faults.applied_fault_ids, ())
        session = rows[1]["EPS_BMM_SESSION-UPTIME"]
        self.assertIn(session, range(6))
        self.assertEqual(rows[4]["EPS_BMM_SESSION-UPTIME"], session + 3)
        self.assertEqual(
            rows[4]["EPS_BMM_MCU-TOTAL-UPTIME"], rows[0]["EPS_BMM_MCU-TOTAL-UPTIME"] + 4
        )
        self.assertEqual(sum(e.kind == "bmm_reset" for s in steps for e in s.events), 1)

    def test_overheat_ramp_shutdown_reset_and_checkpoint(self):
        cfg = config(42, fault("bmm_overheat", 1, 40))
        with build_simulation(
            cfg, modules={"EPS": EPS()}, environment_provider=Geometry()
        ) as sim:
            steps = [sim.step() for _ in range(15)]
            saved = sim.snapshot()
            tail = [sim.step() for _ in range(27)]
            sim.restore(saved)
            self.assertEqual(
                [sim.step().telemetry_record for _ in tail],
                [s.telemetry_record for s in tail],
            )
        rows = list(map(reports, steps + tail))
        self.assertLess(rows[1]["EPS_BMM_MCU-TEMP"], rows[8]["EPS_BMM_MCU-TEMP"])
        self.assertTrue(rows[15]["BMM_OverHeat"])
        self.assertFalse(rows[15]["bmm_off"])
        self.assertTrue(rows[25]["bmm_off"])
        self.assertEqual(
            rows[25]["EPS_BMM_SESSION-UPTIME"], rows[39]["EPS_BMM_SESSION-UPTIME"]
        )
        self.assertEqual(rows[25]["Batt_soc"], rows[40]["Batt_soc"])
        for step in (steps + tail)[25:40]:
            t = reports(step)
            self.assertIn(t["EPS_BMM_V_PS_SYS"], range(10, 26))
            self.assertIn(t["EPS_BMM_I_PS_BATT"], range(5, 11))
            self.assertEqual(t["interval_mean_pack_current_a"], 0)
            self.assertFalse(step.power.grants[LOAD.load_id].enabled)
            self.assertEqual(t["interval_mean_load_power_w"], 0)
            health = step.module_results["EPS"].next_ports["health"]
            assert isinstance(health, HealthReport)
            self.assertFalse(health.responsive)
            self.assertEqual(
                step.faults.detected_fault_ids,
                ("bmm_overheat",) if t["EPS_BMM_MCU-TEMP"] > 80 else (),
            )
        self.assertFalse(rows[40]["BMM_OverHeat"])
        self.assertEqual(rows[40]["EPS_BMM_MCU-RESET-COUNT"], 1)
        self.assertEqual(rows[40]["EPS_BMM_SESSION-UPTIME"], 0)
        self.assertEqual(rows[41]["EPS_BMM_SESSION-UPTIME"], 1)
        self.assertEqual(rows[41]["interval_mean_load_power_w"], 20)

    def test_heater_hysteresis_and_repeated_balancing(self):
        for temperature, previous, expected in (
            (0, False, True),
            (6, True, True),
            (6, False, False),
            (12, True, False),
        ):
            step = run(
                config(1, initial={"Cell_Temp": temperature, "isHeat": previous})
            )[0]
            t = reports(step)
            self.assertIs(t["isHeat"], expected)
            self.assertIn(
                t["EPS_BMM_I_PS_12V_HEATER"],
                range(45, 56) if expected else range(18, 22),
            )
        initial = {"batt_soc": (0.9, 0.85, 0.9, 0.9)}
        for step in run(config(3, initial=initial)):
            t = reports(step)
            self.assertEqual(t["EPS_BMM_Cell_Bal"], 2)
            self.assertEqual(t["interval_mean_balance_current_a"], [0.1, 0, 0.1, 0.1])

    def test_full_empty_and_first_recharge(self):
        full = reports(run(config(1, initial={"batt_soc": 1}))[0])
        self.assertEqual(full["interval_mean_pack_power_w"], 0)
        self.assertGreater(full["interval_mean_curtailed_power_w"], 0)
        dark, sun, after = run(config(3, initial={"batt_soc": 0}), eclipse=(0,))
        self.assertFalse(dark.power.grants[LOAD.load_id].enabled)
        self.assertEqual(reports(dark)["interval_mean_internal_power_w"], 0)
        self.assertEqual(reports(sun)["Batt_soc"], [0] * 4)
        self.assertGreater(min(reports(after)["Batt_soc"]), 0)
        self.assertTrue(sun.power.grants[LOAD.load_id].enabled)
        low = run(config(1, load=replace(LOAD, min_operating_voltage_v=13)))[0]
        self.assertFalse(low.power.grants[LOAD.load_id].enabled)

    def test_temperature_rates_over_a_legacy_minute(self):
        steps = run(config(120), eclipse=range(60, 120))
        self.assertAlmostEqual(
            json_value(steps[59].module_results["EPS"].next_state)["AOM_SP_T_Now"], 4
        )
        self.assertAlmostEqual(
            json_value(steps[119].module_results["EPS"].next_state)["AOM_SP_T_Now"], -1
        )
        near_limit = run(config(1, initial={"batt_soc": 0.99999999}))[0]
        self.assertGreater(reports(near_limit)["interval_mean_curtailed_power_w"], 0)
        self.assertLessEqual(
            max(json_value(near_limit.module_results["EPS"].next_state)["Batt_soc"]), 1
        )

    def test_step_start_attitude_and_metered_replay(self):
        class Replay:
            def get_inputs(self, module_id, context, prior_snapshot):
                k = context.t_s
                q = [0, -sqrt(0.5), 0, sqrt(0.5)] if k == 0 else [0, 0, 0, 1]
                attitude = AttitudeTruth(
                    k, vector(q, "q", length=4), vector([0, 0, 0], "omega"), 1e-12
                )
                return EpsInputs(
                    attitude_truth_at_k=attitude,
                    load_requests=(LOAD,),
                    actual_power_draws=(PowerDraw(LOAD.load_id, k, k + 1, 3, 0.25),),
                )

        module = eps_config({"bench": 12}, rail_source="test", notebook_pointing=False)
        cfg = SimulationConfig(START, 2, {"EPS": module}, run_mode="standalone")
        with build_simulation(
            cfg,
            modules={"EPS": EPS()},
            input_provider=Replay(),
            environment_provider=Geometry(),
        ) as sim:
            first, second = sim.step(), sim.step()
            self.assertEqual(reports(first)["point_accuracy"], 1)
            self.assertEqual(reports(second)["point_accuracy"], 0)
            self.assertEqual(first.power.grants[LOAD.load_id].power_limit_w, 20)
            self.assertEqual(reports(first)["interval_mean_load_power_w"], 3)
            port = first.module_results["EPS"].next_ports["telemetry"]
            assert isinstance(port, PortMessage) and isinstance(port.payload, Mapping)
            self.assertEqual((port.sample_t_s, port.available_t_s), (0, 1))
            self.assertNotIn("PV_LowEfficiency", port.payload)
            end = sim.snapshot()
        summary = run_subsystem(
            "EPS", cfg, Replay(), module=EPS(), environment_provider=Geometry()
        )
        self.assertEqual(summary.completed_steps, 2)
        self.assertEqual(summary.output_paths, ())
        self.assertEqual(json_value(summary.final_snapshot), json_value(end))

    def test_planning_is_repeatable_and_commit_is_single_use(self):
        model, manager = EPS(), default_fault_manager(5)
        initial = model.initialize(eps_config(), RandomStreams(5, "EPS"))
        manager.configure((fault("pv_low_efficiency", 0, 1),))
        ctx = StepContext("test", 0, 0, START, Geometry().sample(0, START))
        faults = manager.for_module(manager.begin_step(ctx), "EPS")
        self.assertEqual(model.estimate_power(ctx, EpsInputs(), faults), ())
        first = model.resolve_power(ctx, None, (), (), {}, faults)
        plan = model.resolve_power(ctx, None, (), (), {}, faults)
        self.assertEqual(first, plan)
        with patch.object(
            FaultManager, "apply", side_effect=AssertionError("reapplied")
        ):
            result = model.step(ctx, EpsInputs(power_plan=plan), faults)
        self.assertIs(model.get_state(), initial)
        with self.assertRaises(ValueError):
            model.commit(replace(result))
        self.assertEqual(model.commit(result).state_t_s, 1)
        with self.assertRaises(ValueError):
            model.commit(result)
        self.assertEqual(model.reset(), initial)

    def test_registration_provenance_and_invalid_inputs(self):
        bare = register_eps_faults(FaultManager(0))
        register_eps_faults(bare)
        self.assertEqual(
            set(bare.definition_manifest()),
            {"pv_low_efficiency", "bmm_overheat", "bmm_reset"},
        )
        with self.assertRaisesRegex(ValueError, "overlapping"):
            bare.configure((fault("bmm_reset", 0, 2), fault("bmm_overheat", 1, 3)))
        for loweff in (-1, 1.1, True, float("nan")):
            with self.assertRaises(ValueError):
                default_fault_manager(0).configure(
                    (fault("pv_low_efficiency", 0, 1, loweff=loweff),)
                )
        with self.assertRaises(ValueError):
            eps_config({"bench": 12})
        with self.assertRaises(ValueError):
            build_simulation(config(1), modules={"EPS": EPS()})
        for soc in (1.1, -1, (0.8, 0.8, 0.8), True):
            with self.assertRaises(ValueError):
                run(config(1, initial={"batt_soc": soc}))
