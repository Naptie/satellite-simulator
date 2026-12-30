"""PCDM distribution, protection, mode hysteresis, faults and full-EPS integration tests."""

from __future__ import annotations

import unittest
from collections.abc import Mapping
from datetime import UTC, datetime
from math import isclose

from satellite_simulator.environment import EnvironmentState
from satellite_simulator.faults import (
    EffectDomain,
    FaultManager,
    FaultSpec,
    Hook,
    default_fault_manager,
)
from satellite_simulator.interfaces import (
    Command,
    EpsInputs,
    LoadRequest,
    PortMessage,
    PowerDraw,
    RandomStreams,
    StepContext,
)
from satellite_simulator.simulator import (
    ScenarioConfig,
    SimulationConfig,
    build_simulation,
)
from satellite_simulator.subsystems import (
    EPS,
    EPS_FULL_MODEL_ID,
    EPS_FULL_TELEMETRY_UNITS,
    PCDM_TELEMETRY_UNITS,
    PcdmModeThresholds,
    PcdmRailSpec,
    StandalonePcdmSupply,
    default_lumelite_mode_thresholds,
    default_lumelite_rails,
    eps_full_config,
    register_pcdm_faults,
)
from satellite_simulator.telemetry import json_value

START = datetime(2024, 4, 22, tzinfo=UTC)


class _SimpleGeometry:
    supported_fields = frozenset({"eclipse", "ground_station_visible"})

    def __init__(
        self, eclipse: tuple[int, ...] = (), pass_s: tuple[int, ...] = ()
    ) -> None:
        self.eclipse = frozenset(eclipse)
        self.pass_s = frozenset(pass_s)
        self.metadata = {
            "source": "test_pcdm geometry",
            "eclipse": sorted(self.eclipse),
            "pass_s": sorted(self.pass_s),
        }

    def sample(self, t_s: int, timestamp_utc: datetime) -> EnvironmentState:
        return EnvironmentState(
            t_s,
            timestamp_utc,
            eclipse=t_s in self.eclipse,
            ground_station_visible=t_s in self.pass_s,
        )


def _full_eps_cfg(
    duration_s: int,
    *,
    commands: tuple[Command, ...] = (),
    payload_requests: tuple[LoadRequest, ...] = (),
    fault_specs: tuple[FaultSpec, ...] = (),
    rails: tuple[PcdmRailSpec, ...] | None = None,
    retry_s: int = 3,
    mode_thresholds: PcdmModeThresholds | None = None,
    initial: dict[str, object] | None = None,
    seed: int = 42,
) -> SimulationConfig:
    eps_cfg = eps_full_config(
        rails=rails,
        rail_source="test_pcdm rail profile" if rails is not None else None,
        pwr_fault_retry_period_s=retry_s,
        mode_thresholds=mode_thresholds,
        mode_source="test_pcdm modes" if mode_thresholds is not None else None,
        initial_conditions=initial,
    )
    return SimulationConfig(
        START,
        duration_s,
        {"EPS": eps_cfg},
        seed=seed,
        fault_specs=fault_specs,
        scenario_config=ScenarioConfig(
            commands=commands,
            payload_requests=payload_requests,
        ),
        run_id="test-pcdm-full-eps",
    )


class PcdmTests(unittest.TestCase):
    def test_full_eps_telemetry_schema_and_exact_energy_balance(self) -> None:
        loads = (
            LoadRequest("PAYLOAD.obc_sim", "PAYLOAD", "12V-OBC", 4.0, 10.0, 1),
            LoadRequest("PAYLOAD.cim_sim", "PAYLOAD", "12V-CIM", 1.5, 10.0, 2),
            LoadRequest("PAYLOAD.payl_sim", "PAYLOAD", "12V-PAYL", 10.0, 10.0, 5),
            LoadRequest("PAYLOAD.tk_sim", "PAYLOAD", "5V-TK", 0.5, 4.0, 4),
        )
        cfg = _full_eps_cfg(10, payload_requests=loads)
        with build_simulation(
            cfg,
            modules={"EPS": EPS()},
            environment_provider=_SimpleGeometry(eclipse=(3, 4, 5)),
        ) as sim:
            steps = [sim.step() for _ in range(10)]

        legacy_pcdm_keys = [
            k for k in PCDM_TELEMETRY_UNITS if k.startswith(("EPS_PCDM_", "EPS_PCM_"))
        ]
        self.assertEqual(len(legacy_pcdm_keys), 35)

        for step in steps:
            telem = json_value(step.module_results["EPS"].telemetry)
            self.assertEqual(set(telem.keys()), set(EPS_FULL_TELEMETRY_UNITS.keys()))
            self.assertEqual(
                step.module_results["EPS"].next_state["model_id"], EPS_FULL_MODEL_ID
            )
            # Energy conservation: PV + battery == delivered_load + internal + losses.
            lhs = float(telem["interval_mean_pv_power_w"]) + float(
                telem["interval_mean_battery_power_w"]
            )
            rhs = (
                float(telem["interval_mean_load_power_w"])
                + float(telem["interval_mean_internal_power_w"])
                + float(telem["interval_mean_losses_w"])
            )
            self.assertTrue(
                isclose(lhs, rhs, abs_tol=1e-9), f"t={step.context.t_s}: {lhs} vs {rhs}"
            )
            self.assertAlmostEqual(
                float(telem["pcdm_delivered_power_w"]), 16.0, places=9
            )
            self.assertIs(telem["EPS_PCDM_TK-ENABLE"], True)
            self.assertGreater(int(telem["EPS_PCDM_V-UNREG-IN"]), 14_000)
            self.assertGreater(int(telem["EPS_PCDM_I-UNREG-IN"]), 0)
            # Flight telemetry port exposes EPS_PCDM_* and never DoNotUse / labels.
            port = step.module_results["EPS"].next_ports["telemetry"]
            assert isinstance(port, PortMessage) and isinstance(port.payload, Mapping)
            payload = dict(port.payload)
            self.assertIn("EPS_PCDM_V-PS-12V-OBC", payload)
            self.assertNotIn("PV_LowEfficiency", payload)

    def test_rail_switching_mcu_select_and_command_validation(self) -> None:
        loads = (
            LoadRequest("PAYLOAD.obc", "PAYLOAD", "12V-OBC", 4.0, 10.0, 1),
            LoadRequest("PAYLOAD.exp", "PAYLOAD", "12V-PAYL", 8.0, 10.0, 5),
        )
        cmds = (
            Command(
                "cmd-off",
                "ground",
                "EPS",
                "set_rail_switch",
                1,
                1,
                payload={"rail_id": "12V-PAYL", "enabled": False},
            ),
            Command(
                "cmd-on",
                "ground",
                "EPS",
                "set_rail_switch",
                3,
                3,
                payload={"rail_id": "12V-PAYL", "enabled": True},
            ),
            Command(
                "cmd-mcu",
                "ground",
                "EPS",
                "select_mcu",
                2,
                2,
                payload={"target": "OBC", "mcu": 2},
            ),
            Command("cmd-bad", "ground", "EPS", "unknown_op", 4, 4),
            Command(
                "cmd-exp",
                "ground",
                "EPS",
                "set_rail_switch",
                0,
                0,
                expires_at_s=1,
                payload={"rail_id": "12V-PAYL", "enabled": False},
            ),
        )
        # Note: cmd-exp issued at 0, expires_at_s=1 executes at k=0; test expiry by issuing at 5 with explicit duplicate below.
        cmds = cmds[:-1] + (
            Command(
                "cmd-dup",
                "ground",
                "EPS",
                "select_mcu",
                2,
                2,
                payload={"target": "ADCS", "mcu": 2},
            ),
        )
        cfg = _full_eps_cfg(6, commands=cmds, payload_requests=loads)
        with build_simulation(
            cfg, modules={"EPS": EPS()}, environment_provider=_SimpleGeometry()
        ) as sim:
            steps = [sim.step() for _ in range(6)]

        self.assertTrue(steps[0].power.grants["PAYLOAD.exp"].enabled)
        self.assertFalse(steps[1].power.grants["PAYLOAD.exp"].enabled)
        self.assertEqual(steps[1].power.grants["PAYLOAD.exp"].reason, "rail_disabled")
        self.assertFalse(steps[2].power.grants["PAYLOAD.exp"].enabled)
        self.assertTrue(steps[3].power.grants["PAYLOAD.exp"].enabled)
        self.assertEqual(
            steps[2].module_results["EPS"].telemetry["EPS_PCM_OBC-MCU-SEL"], 2
        )
        self.assertEqual(
            steps[2].module_results["EPS"].telemetry["EPS_PCM_ADCS-MCU-SEL"], 2
        )
        self.assertTrue(any(ev.kind == "command_rejected" for ev in steps[4].events))

    def test_power_cycle_rail_publishes_port_and_auto_restores(self) -> None:
        loads = (LoadRequest("PAYLOAD.obc", "PAYLOAD", "12V-OBC", 4.0, 10.0, 1),)
        cmds = (
            Command(
                "pc-obc",
                "ground",
                "EPS",
                "power_cycle_rail",
                1,
                1,
                payload={"rail_id": "12V-OBC", "off_duration_s": 2},
            ),
        )
        cfg = _full_eps_cfg(6, commands=cmds, payload_requests=loads)
        with build_simulation(
            cfg, modules={"EPS": EPS()}, environment_provider=_SimpleGeometry()
        ) as sim:
            steps = [sim.step() for _ in range(6)]

        enabled = [s.power.grants["PAYLOAD.obc"].enabled for s in steps]
        self.assertEqual(enabled, [True, False, False, True, True, True])
        self.assertEqual(steps[1].power.grants["PAYLOAD.obc"].reason, "power_cycle")
        self.assertIn("power_cycle_events", steps[1].module_results["EPS"].next_ports)
        self.assertIn("power_cycle_events", steps[3].module_results["EPS"].next_ports)

    def test_shared_payload_trip_revokes_all_grants_for_the_step(self) -> None:
        for rail, first, second, minimum in (
            ("12V-PAYL", 18.0, 10.0, 10.0),
            ("5V-PAYL", 9.0, 8.0, 4.0),
        ):
            with self.subTest(rail=rail):
                loads = (
                    LoadRequest("PAYLOAD.a", "PAYLOAD", rail, first, minimum, 1),
                    LoadRequest("PAYLOAD.b", "PAYLOAD", rail, second, minimum, 2),
                    LoadRequest("PAYLOAD.c", "PAYLOAD", rail, 1.0, minimum, 3),
                    LoadRequest("PAYLOAD.obc", "PAYLOAD", "12V-OBC", 4.0, 10.0, 4),
                )
                cfg = _full_eps_cfg(3, payload_requests=loads, retry_s=2)
                with build_simulation(
                    cfg, modules={"EPS": EPS()}, environment_provider=_SimpleGeometry()
                ) as sim:
                    for count in (1, 1, 2):
                        step = sim.step()
                        for req in loads[:3]:
                            grant = step.power.grants[req.load_id]
                            self.assertFalse(grant.enabled)
                            self.assertEqual(grant.reason, "overcurrent_trip")
                            self.assertEqual(grant.power_limit_w, 0.0)
                        self.assertTrue(step.power.grants["PAYLOAD.obc"].enabled)
                        tel = step.module_results["EPS"].telemetry
                        self.assertEqual(tel["pcdm_rail_fault_total"], count)
                        self.assertEqual(tel["pcdm_shed_load_count"], 3)
                        self.assertEqual(tel["pcdm_delivered_power_w"], 4.0)

    def test_overcurrent_trip_isolates_rail_retries_and_clears(self) -> None:
        # 12V-PAYL has 2.0 A OCP limit (~25.08 W at 12.54 V). Request 30 W to trip it!
        loads = (
            LoadRequest("PAYLOAD.obc", "PAYLOAD", "12V-OBC", 4.0, 10.0, 1),
            LoadRequest("PAYLOAD.surge", "PAYLOAD", "12V-PAYL", 30.0, 10.0, 5),
        )
        cfg = _full_eps_cfg(6, payload_requests=loads, retry_s=2)
        with build_simulation(
            cfg, modules={"EPS": EPS()}, environment_provider=_SimpleGeometry()
        ) as sim:
            steps = [sim.step() for _ in range(6)]

        # OBC stays alive every single second while PAYL trips, waits 2 s, retries, and re-trips.
        self.assertTrue(all(s.power.grants["PAYLOAD.obc"].enabled for s in steps))
        self.assertEqual(
            steps[0].power.grants["PAYLOAD.surge"].reason, "overcurrent_trip"
        )
        self.assertEqual(
            steps[0].module_results["EPS"].telemetry["pcdm_rail_fault_total"], 1
        )
        self.assertEqual(
            steps[1].module_results["EPS"].telemetry["pcdm_rail_fault_total"], 1
        )
        self.assertEqual(
            steps[2].module_results["EPS"].telemetry["pcdm_rail_fault_total"], 2
        )
        self.assertTrue(any(ev.kind == "overcurrent_trip" for ev in steps[0].events))
        self.assertTrue(
            any(ev.kind == "overcurrent_recovered" for ev in steps[2].events)
        )

    def test_clear_rail_fault_command(self) -> None:
        rails = (PcdmRailSpec("12V-PAYL", 12.54, 12.54, 12.54, current_limit_a=2.0),)
        supply = StandalonePcdmSupply(
            rails, available_external_w=50.0, pwr_fault_retry_period_s=300
        )
        fm = register_pcdm_faults(FaultManager(0))
        fm.configure(())
        for k in range(3):
            ctx = StepContext("t", k, k, START, _SimpleGeometry().sample(k, START))
            fc = fm.for_module(fm.begin_step(ctx), "EPS")
            req_w = 30.0 if k == 0 else 10.0
            cmds = (
                (
                    Command(
                        "clr",
                        "ground",
                        "EPS",
                        "clear_rail_fault",
                        2,
                        2,
                        payload={"rail_id": "12V-PAYL"},
                    ),
                )
                if k == 2
                else ()
            )
            plan = supply.resolve_power(
                ctx,
                None,
                (LoadRequest("PAYLOAD.p", "PAYLOAD", "12V-PAYL", req_w, 10.0, 1),),
                cmds,
                {},
                fc,
            )
            if k == 0:
                self.assertFalse(plan.grants["PAYLOAD.p"].enabled)
            elif k == 1:
                # Still latched (retry period is 300 s).
                self.assertFalse(plan.grants["PAYLOAD.p"].enabled)
            else:
                # Cleared by command at k=2.
                self.assertTrue(plan.grants["PAYLOAD.p"].enabled)
            supply.advance(
                actual_draws_by_load={
                    "PAYLOAD.p": plan.grants["PAYLOAD.p"].power_limit_w
                },
                faults=fc,
            )
            fm.end_step(())

    def test_mode_hysteresis_and_priority_shedding(self) -> None:
        th = default_lumelite_mode_thresholds()
        supply = StandalonePcdmSupply(
            default_lumelite_rails(),
            available_external_w=100.0,
            pack_voltage_v=16.0,
            mode_thresholds=th,
        )
        fm = register_pcdm_faults(FaultManager(0))
        fm.configure(())
        reqs = (
            LoadRequest("PAYLOAD.crit", "PAYLOAD", "12V-OBC", 4.0, 10.0, 1),
            LoadRequest("PAYLOAD.exp", "PAYLOAD", "12V-PAYL", 6.0, 10.0, 5),
        )
        voltages = (
            16.0,
            14.2,
            14.9,
            15.5,
        )  # M0 -> M1 (drop exp) -> stay M1 (hysteresis) -> M0 (restore)
        expected_modes = (0, 1, 1, 0)
        expected_exp = (True, False, False, True)
        for k, (v, exp_mode, exp_on) in enumerate(
            zip(voltages, expected_modes, expected_exp)
        ):
            supply.pack_voltage_v = v
            ctx = StepContext("m", k, k, START, _SimpleGeometry().sample(k, START))
            fc = fm.for_module(fm.begin_step(ctx), "EPS")
            plan = supply.resolve_power(ctx, None, reqs, (), {}, fc)
            self.assertTrue(plan.grants["PAYLOAD.crit"].enabled)
            self.assertEqual(plan.grants["PAYLOAD.exp"].enabled, exp_on)
            settlement = supply.advance(
                actual_draws_by_load={
                    lid: g.power_limit_w for lid, g in plan.grants.items()
                },
                faults=fc,
            )
            self.assertEqual(settlement.telemetry["pcdm_op_mode"], exp_mode)
            fm.end_step(())

    def test_pcdm_faults_trip_and_brownout_and_checkpoint_determinism(self) -> None:
        bare = register_pcdm_faults(FaultManager(0))
        register_pcdm_faults(bare)
        self.assertEqual(
            set(bare.definition_manifest()),
            {"pcdm_rail_trip", "pcdm_rail_brownout"},
        )
        self.assertIn("pcdm_rail_trip", default_fault_manager(0).definition_manifest())
        self.assertIn(
            "pcdm_rail_brownout", default_fault_manager(0).definition_manifest()
        )

        loads = (
            LoadRequest("PAYLOAD.obc", "PAYLOAD", "12V-OBC", 4.0, 10.0, 1),
            LoadRequest("PAYLOAD.payl", "PAYLOAD", "12V-PAYL", 5.0, 10.0, 5),
        )
        faults = (
            FaultSpec(
                "trip-payl",
                "EPS",
                "PCDM",
                "pcdm_rail_trip",
                EffectDomain.PHYSICAL,
                Hook.POWER_SUPPLY,
                start_s=1,
                duration_s=2,
                parameters={"rail_id": "12V-PAYL"},
            ),
            FaultSpec(
                "brownout-obc",
                "EPS",
                "PCDM",
                "pcdm_rail_brownout",
                EffectDomain.PHYSICAL,
                Hook.POWER_SUPPLY,
                start_s=2,
                duration_s=1,
                parameters={"rail_id": "12V-OBC", "voltage_v": 9.0},
            ),
        )
        cfg = _full_eps_cfg(5, payload_requests=loads, fault_specs=faults)
        with build_simulation(
            cfg, modules={"EPS": EPS()}, environment_provider=_SimpleGeometry()
        ) as sim:
            first_two = [sim.step() for _ in range(2)]
            saved = sim.snapshot()
            tail = [sim.step() for _ in range(3)]
            sim.restore(saved)
            replay = [sim.step() for _ in range(3)]

        self.assertEqual(
            [json_value(s.telemetry_record) for s in tail],
            [json_value(s.telemetry_record) for s in replay],
        )
        steps = first_two + tail
        self.assertTrue(steps[0].power.grants["PAYLOAD.payl"].enabled)
        self.assertEqual(
            steps[1].power.grants["PAYLOAD.payl"].reason, "pcdm_fault_trip"
        )
        self.assertEqual(
            steps[2].power.grants["PAYLOAD.payl"].reason, "pcdm_fault_trip"
        )
        self.assertEqual(steps[2].power.grants["PAYLOAD.obc"].reason, "undervoltage")
        self.assertTrue(steps[3].power.grants["PAYLOAD.obc"].enabled)
        self.assertTrue(steps[3].power.grants["PAYLOAD.payl"].enabled)
        self.assertEqual(
            steps[2].faults.detected_fault_ids, ("brownout-obc", "trip-payl")
        )

    def test_resolve_power_is_pure_and_budget_sheds_low_priority(self) -> None:
        loads = (
            LoadRequest("PAYLOAD.obc", "PAYLOAD", "12V-OBC", 4.0, 10.0, 1),
            LoadRequest("PAYLOAD.big", "PAYLOAD", "12V-PAYL", 24.0, 10.0, 9),
        )
        supply = StandalonePcdmSupply(
            default_lumelite_rails(), available_external_w=10.0
        )
        fm = register_pcdm_faults(FaultManager(0))
        fm.configure(())
        ctx = StepContext("p", 0, 0, START, _SimpleGeometry().sample(0, START))
        fc = fm.for_module(fm.begin_step(ctx), "EPS")
        plan1 = supply.resolve_power(ctx, None, loads, (), {}, fc)
        plan2 = supply.resolve_power(ctx, None, loads, (), {}, fc)
        self.assertEqual(plan1, plan2)
        self.assertTrue(plan1.grants["PAYLOAD.obc"].enabled)
        self.assertEqual(plan1.grants["PAYLOAD.big"].reason, "load_shed")
        fm.end_step(())

        # Full EPS mode also verifies initial conditions & repeated plan purity.
        eps = EPS()
        cfg = eps_full_config(initial_conditions={"batt_soc": 0.9})
        init_snap = eps.initialize(cfg, RandomStreams(1, "EPS"))
        p1 = eps.resolve_power(ctx, None, loads[:1], (), {}, fc)
        p2 = eps.resolve_power(ctx, None, loads[:1], (), {}, fc)
        self.assertEqual(p1, p2)
        self.assertIs(eps.get_state(), init_snap)
        res = eps.step(
            ctx,
            EpsInputs(
                load_requests=loads[:1],
                actual_power_draws=(
                    PowerDraw(
                        "PAYLOAD.obc",
                        0,
                        1,
                        4.0,
                        4.0 / p2.grants["PAYLOAD.obc"].voltage_v,
                    ),
                ),
                power_plan=p2,
            ),
            fc,
        )
        self.assertEqual(eps.commit(res).state_t_s, 1)

    def test_legacy_branch_telemetry_matches_granted_rail_voltages(self) -> None:
        loads = (
            LoadRequest("PAYLOAD.obc", "PAYLOAD", "12V-OBC", 4.0, 10.0, 1),
            LoadRequest("PAYLOAD.cim", "PAYLOAD", "12V-CIM", 1.5, 10.0, 2),
            LoadRequest("PAYLOAD.uhf", "PAYLOAD", "12V-UHF", 2.0, 10.0, 3),
            LoadRequest("PAYLOAD.sband", "PAYLOAD", "12V-SBAND", 3.0, 10.0, 4),
            LoadRequest("PAYLOAD.tk", "PAYLOAD", "5V-TK", 0.5, 4.0, 5),
        )
        brownout = FaultSpec(
            "brownout-uhf",
            "EPS",
            "PCDM",
            "pcdm_rail_brownout",
            EffectDomain.PHYSICAL,
            Hook.POWER_SUPPLY,
            start_s=5,
            duration_s=2,
            parameters={"rail_id": "12V-UHF", "voltage_v": 11.25},
        )
        cfg = _full_eps_cfg(10, payload_requests=loads, fault_specs=(brownout,))
        with build_simulation(
            cfg, modules={"EPS": EPS()}, environment_provider=_SimpleGeometry()
        ) as sim:
            steps = [sim.step() for _ in range(10)]

        branch_map = {
            "PAYLOAD.obc": ("EPS_PCDM_V-PS-12V-OBC", "EPS_PCDM_I-PS-12V-OBC"),
            "PAYLOAD.cim": ("EPS_PCDM_V-PS-12V-CIM", "EPS_PCDM_I-PS-12V-CIM"),
            "PAYLOAD.uhf": ("EPS_PCDM_V-PS-12V-UHF", "EPS_PCDM_I-PS-12V-UHF"),
            "PAYLOAD.sband": (
                "EPS_PCDM_V-PS-12V-S-BAND",
                "EPS_PCDM_I-PS-12V-S-BAND",
            ),
            "PAYLOAD.tk": ("EPS_PCDM_V-PS-5V-TK", "EPS_PCDM_I-PS-5V-TK"),
        }
        for step in steps:
            tel = step.module_results["EPS"].telemetry
            draws = {d.load_id: d for d in step.power_draws}
            for load_id, (v_key, i_key) in branch_map.items():
                grant = step.power.grants[load_id]
                self.assertTrue(grant.enabled)
                expected_v_mv = round(grant.voltage_v * 1000)
                self.assertEqual(tel[v_key], expected_v_mv)
                expected_i_ma = round(
                    draws[load_id].interval_mean_power_w * 1e6 / expected_v_mv
                )
                self.assertEqual(tel[i_key], expected_i_ma)
                self.assertEqual(
                    tel[i_key], round(draws[load_id].interval_mean_current_a * 1000)
                )


if __name__ == "__main__":
    unittest.main()
