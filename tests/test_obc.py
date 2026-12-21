"""Focused unit and integration tests for the 1 Hz OBC subsystem model."""

from __future__ import annotations

import csv
import io
import unittest
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import cast

import numpy as np

from satellite_simulator.environment import EnvironmentConfig
from satellite_simulator.faults import (
    EffectDomain,
    FaultManager,
    FaultSpec,
    Hook,
    default_fault_manager,
)
from satellite_simulator.interfaces import (
    Command,
    Frame,
    HealthReport,
    ModuleConfig,
    ModuleInputs,
    ModuleSnapshot,
    NavigationSample,
    Packet,
    PacketReceipt,
    ParameterSource,
    PortMessage,
    PowerGrant,
    PowerGrantSet,
    PublicPort,
    Quality,
    RandomStreams,
    StepContext,
)
from satellite_simulator.simulator import (
    IdealPowerSupply,
    ScenarioConfig,
    SimulationConfig,
    build_simulation,
    run_all,
    run_subsystem,
)
from satellite_simulator.subsystems.obc import (
    OBC_MODEL_ID,
    OBC_TELEMETRY_UNITS,
    ObcModel,
    register_obc_faults,
)
from satellite_simulator.telemetry import LegacyColumn, LegacyCsvAdapter, json_value

START = datetime(2024, 4, 22, tzinfo=UTC)
TLE = (
    "1 56309U 23057B   24036.15426756  .00009021  00000-0  66819-3 0  9996",
    "2 56309   9.9951   5.8507 0007970 155.3110 204.7486 14.98867619 43335",
)


def _obc_parameters(**overrides: object) -> dict[str, object]:
    """Synthetic test fixture parameters (values mirror legacy scale, not flight calibration)."""
    params: dict[str, object] = {
        "rail_id": "12V-OBC",
        "min_operating_voltage_v": 10.0,
        "power_priority": 1,
        "buck_efficiency_min": 0.88,
        "buck_efficiency_max": 0.95,
        "dsp_voltage_v": 3.3,
        "dsp_active_current_min_a": 0.245,
        "dsp_active_current_max_a": 0.400,
        "dsp_idle_current_min_a": 0.080,
        "dsp_idle_current_max_a": 0.215,
        "peripheral_current_a": 0.060,
        "sdc1_voltage_min_v": 3.380,
        "sdc1_voltage_max_v": 3.384,
        "sdc2_voltage_min_v": 0.040,
        "sdc2_voltage_max_v": 0.043,
        "frtc_voltage_min_v": 3.380,
        "frtc_voltage_max_v": 3.385,
        "spifl_voltage_min_v": 3.380,
        "spifl_voltage_max_v": 3.385,
        "gnss_voltage_min_v": 3.345,
        "gnss_voltage_max_v": 3.352,
        "gnss_current_min_a": 0.360,
        "gnss_current_max_a": 0.450,
        "gnss_antenna_voltage_min_v": 5.073,
        "gnss_antenna_voltage_max_v": 5.078,
        "gnss_antenna_current_a": 0.025,
        "gnss_fault_voltage_max_v": 0.050,
        "gnss_fault_current_max_a": 0.015,
        "gnss_frame": "ITRF",
        "gnss_utc_leap_seconds": 18,
        "gnss_position_noise_std_m": 0.0,
        "gnss_velocity_noise_std_m_s": 0.0,
        "gnss_loss_output_mode": "stale",
        "clock_drift_ppm": 25.0,
        "clock_jitter_s": 0.0,
        "time_sync_interval_s": 4,
        "mcu_switch_retry_s": 3,
        "watchdog_timeout_s": 3,
        "hk_packet_interval_s": 2,
        "hk_packet_size_bytes": 128,
    }
    params.update(overrides)
    return params


def _obc_config(
    *,
    param_overrides: Mapping[str, object] | None = None,
    initial_conditions: Mapping[str, object] | None = None,
    required_env: tuple[str, ...] = ("position_itrf_m", "velocity_itrf_m_s"),
    telemetry_units: Mapping[str, str] | None = None,
) -> ModuleConfig:
    params = _obc_parameters(**(param_overrides or {}))
    sources = {key: ParameterSource("test_fixture", key, "unit") for key in params}
    return ModuleConfig(
        module_id="OBC",
        model_id=OBC_MODEL_ID,
        parameters=params,
        parameter_sources=sources,
        initial_conditions=initial_conditions or {},
        power_ports=("OBC.12V",),
        required_environment_fields=required_env,
        telemetry_units=(
            dict(OBC_TELEMETRY_UNITS) if telemetry_units is None else telemetry_units
        ),
    )


def _orbit_env() -> EnvironmentConfig:
    return EnvironmentConfig(
        tle_lines=TLE,
        earth_radius_m=6_378_145.0,
        eclipse_margin_m=100_000.0,
        parameter_sources={
            "tle_lines": "test_fixture",
            "earth_radius_m": "test_fixture",
            "eclipse_margin_m": "test_fixture",
        },
    )


def _obc_fault_manager(seed: int = 7) -> FaultManager:
    return register_obc_faults(default_fault_manager(seed))


class ObcConfigValidationTests(unittest.TestCase):
    def test_missing_parameter_or_env_field_fails_at_initialize(self):
        params = _obc_parameters()
        params.pop("gnss_frame")
        cfg = ModuleConfig(
            "OBC",
            OBC_MODEL_ID,
            parameters=params,
            parameter_sources={
                key: ParameterSource("test", key, "u") for key in params
            },
            power_ports=("OBC.12V",),
            required_environment_fields=("position_itrf_m", "velocity_itrf_m_s"),
        )
        with self.assertRaisesRegex(ValueError, "missing parameters"):
            ObcModel().initialize(cfg, RandomStreams(1, "OBC"))

        bad_env_cfg = _obc_config(required_env=("position_gcrf_m",))
        with self.assertRaisesRegex(ValueError, "required_environment_fields"):
            ObcModel().initialize(bad_env_cfg, RandomStreams(1, "OBC"))

        bad_range_cfg = _obc_config(
            param_overrides={
                "dsp_active_current_min_a": 0.5,
                "dsp_active_current_max_a": 0.2,
            }
        )
        with self.assertRaisesRegex(ValueError, "dsp_active_current_min_a"):
            ObcModel().initialize(bad_range_cfg, RandomStreams(1, "OBC"))

        bad_units_cfg = _obc_config(telemetry_units={"only_one": "V"})
        with self.assertRaisesRegex(ValueError, "OBC_TELEMETRY_UNITS"):
            ObcModel().initialize(bad_units_cfg, RandomStreams(1, "OBC"))

    def test_entry_contract_unknown_params_and_state_validation(self):
        with self.assertRaisesRegex(ValueError, "model_id"):
            ObcModel().initialize(
                replace(_obc_config(), model_id="comm.reference-1hz.v2"),
                RandomStreams(1, "OBC"),
            )
        with self.assertRaisesRegex(ValueError, "schema_version"):
            ObcModel().initialize(
                replace(_obc_config(), schema_version="0.9"),
                RandomStreams(1, "OBC"),
            )
        with self.assertRaisesRegex(ValueError, "power_ports"):
            ObcModel().initialize(
                replace(_obc_config(), power_ports=("OBC.load",)),
                RandomStreams(1, "OBC"),
            )
        with self.assertRaisesRegex(ValueError, "noise_config"):
            ObcModel().initialize(
                replace(_obc_config(), noise_config={"sigma": 1.0}),
                RandomStreams(1, "OBC"),
            )

        extra_params = _obc_parameters(unknown_knob=42)
        extra_sources = {key: ParameterSource("test", key, "u") for key in extra_params}
        with self.assertRaisesRegex(ValueError, "unknown parameters"):
            ObcModel().initialize(
                ModuleConfig(
                    "OBC",
                    OBC_MODEL_ID,
                    parameters=extra_params,
                    parameter_sources=extra_sources,
                    power_ports=("OBC.12V",),
                    required_environment_fields=(
                        "position_itrf_m",
                        "velocity_itrf_m_s",
                    ),
                ),
                RandomStreams(1, "OBC"),
            )

        mismatch_units = dict(OBC_TELEMETRY_UNITS)
        mismatch_units["uptime_s"] = "ms"
        with self.assertRaisesRegex(ValueError, "OBC_TELEMETRY_UNITS"):
            ObcModel().initialize(
                _obc_config(telemetry_units=mismatch_units),
                RandomStreams(1, "OBC"),
            )

        with self.assertRaisesRegex(ValueError, "initial condition"):
            ObcModel().initialize(
                _obc_config(initial_conditions={"unknown_field": 1}),
                RandomStreams(1, "OBC"),
            )
        with self.assertRaisesRegex(ValueError, "active_mcu"):
            ObcModel().initialize(
                _obc_config(initial_conditions={"active_mcu": True}),
                RandomStreams(1, "OBC"),
            )

        obc = ObcModel()
        snap = obc.initialize(_obc_config(), RandomStreams(1, "OBC"))
        corrupt_state = dict(snap.state)
        corrupt_state.pop("active_mcu")
        with self.assertRaisesRegex(ValueError, "incompatible OBC snapshot"):
            obc.reset(
                ModuleSnapshot(
                    snap.module_id,
                    snap.state_t_s,
                    corrupt_state,
                    snap.next_ports,
                    snap.rng_state,
                    snap.schema_version,
                )
            )

    def test_step_context_and_grant_validation(self):
        from datetime import timedelta

        from satellite_simulator.environment import Environment

        obc = ObcModel()
        obc.initialize(_obc_config(), RandomStreams(5, "OBC"))
        env = Environment()
        env.initialize(_orbit_env())
        ctx0 = StepContext("ctx", 0, 0, START, env.sample(0, START))
        t1 = START + timedelta(seconds=1)
        ctx1 = StepContext("ctx", 1, 1, t1, env.sample(1, t1))

        fm0 = default_fault_manager(5)
        fm0.configure(())
        frame0 = fm0.begin_step(ctx0)
        fctx0 = fm0.for_module(frame0, "OBC")

        fm1 = default_fault_manager(5)
        fm1.configure(())
        fm1.begin_step(ctx0)
        fm1.end_step(())
        frame1 = fm1.begin_step(ctx1)
        fctx1 = fm1.for_module(frame1, "OBC")

        with self.assertRaisesRegex(ValueError, "committed second"):
            obc.estimate_power(ctx1, ModuleInputs(), fctx1)
        with self.assertRaisesRegex(ValueError, "committed second"):
            obc.step(
                ctx1,
                ModuleInputs(
                    power_grants={
                        "OBC.12V": PowerGrant(
                            "OBC.12V", "12V-OBC", True, 12.54, 10.0, "nominal"
                        )
                    }
                ),
                fctx1,
            )
        with self.assertRaisesRegex(ValueError, "wrong power load or rail"):
            obc.step(
                ctx0,
                ModuleInputs(
                    power_grants={
                        "OBC.12V": PowerGrant(
                            "OBC.12V", "WRONG-RAIL", True, 12.54, 10.0, "nominal"
                        )
                    }
                ),
                fctx0,
            )
        with self.assertRaisesRegex(ValueError, "exactly power grant"):
            obc.step(
                ctx0,
                ModuleInputs(
                    power_grants={
                        "OBC.12V": PowerGrant(
                            "OBC.12V", "12V-OBC", True, 12.54, 10.0, "nominal"
                        ),
                        "EXTRA": PowerGrant(
                            "EXTRA", "12V-OBC", True, 12.54, 1.0, "extra"
                        ),
                    }
                ),
                fctx0,
            )

    def test_default_fault_manager_and_register_obc_faults_idempotency(self):
        expected = {
            "gnss_lock_loss",
            "gnss_antenna_failure",
            "gnss_receiver_failure",
            "obc_dsp_failure",
            "obc_no_response",
            "obc_command_drop",
        }
        default_fm = default_fault_manager(7)
        self.assertTrue(expected <= default_fm.definition_manifest().keys())
        self.assertIs(register_obc_faults(default_fm), default_fm)

        bare_fm = FaultManager(7)
        register_obc_faults(bare_fm)
        self.assertEqual(set(bare_fm.definition_manifest().keys()), expected)
        self.assertIs(register_obc_faults(bare_fm), bare_fm)


class ObcNominalAndClockTests(unittest.TestCase):
    def test_healthy_commanded_switch_keeps_processing_and_navigation(self):
        commands = (
            Command("select", "ground", "OBC", "switch_mcu", 2, 2, payload={"mcu": 2}),
            Command("send", "ground", "OBC", "request_downlink", 9, 9),
            Command(
                "return", "ground", "OBC", "switch_mcu", 22, 22, payload={"mcu": 1}
            ),
        )
        cfg = SimulationConfig(
            START,
            25,
            {"OBC": _obc_config()},
            seed=11,
            environment_config=_orbit_env(),
            scenario_config=ScenarioConfig(commands=commands),
        )
        with build_simulation(
            cfg,
            modules={"OBC": ObcModel()},
            supply=IdealPowerSupply({"12V-OBC": 12.54}),
        ) as sim:
            for k in range(25):
                step = sim.step()
                res = step.module_results["OBC"]
                tel = res.telemetry
                self.assertEqual(tel["active_mcu"], 2 if 2 <= k < 22 else 1)
                self.assertTrue(tel["responsive"])
                self.assertTrue(tel["gnss_pos_valid"])
                self.assertEqual(tel["heartbeat_counter"], k + 1)
                self.assertEqual(tel["reset_count"], 0)
                if k in (2, 22):
                    self.assertIn("mcu_switched", [e.kind for e in step.events])
                if k == 9:
                    self.assertEqual(tel["commands_executed_count"], 2)
                    self.assertTrue(
                        cast(PortMessage, res.next_ports["downlink_packets"]).payload
                    )

    def test_nominal_1hz_navigation_clock_sync_power_and_legacy_csv(self):
        setup = SimulationConfig(
            START,
            6,
            {"OBC": _obc_config()},
            seed=11,
            environment_config=_orbit_env(),
        )
        obc = ObcModel()
        with build_simulation(
            setup,
            modules={"OBC": obc},
            supply=IdealPowerSupply({"12V-OBC": 12.54}),
        ) as sim:
            results = [sim.step() for _ in range(6)]

        # Check GPS week/TOW and ITRF position agreement with Environment.
        for k, step_res in enumerate(results):
            telem = step_res.telemetry_record["telemetry"]
            nav = step_res.module_results["OBC"].next_ports["navigation"]
            assert isinstance(nav, NavigationSample)
            self.assertTrue(nav.valid)
            self.assertEqual(nav.quality, Quality.VALID)
            self.assertEqual(nav.frame, Frame.ITRF)
            self.assertEqual(nav.sample_t_s, k)
            self.assertEqual(nav.available_t_s, k + 1)
            self.assertEqual(nav.gps_week, 2311)
            # 2024-04-22 is Monday (day 1 of GPS week, which starts Sunday) + 18 leap s.
            self.assertEqual(nav.gps_tow_ms, 86_418_000 + k * 1_000)
            assert nav.position_m is not None
            assert step_res.context.environment.position_itrf_m is not None
            np.testing.assert_allclose(
                nav.position_m, step_res.context.environment.position_itrf_m
            )
            # Physical 12V-OBC power envelope (~3.17..4.85 W for nominal ranges).
            power_w = cast(float, telem["OBC.interval_mean_power_w"])
            current_a = cast(float, telem["OBC.interval_mean_current_a"])
            self.assertGreater(power_w, 3.0)
            self.assertLess(power_w, 5.2)
            self.assertAlmostEqual(current_a, power_w / 12.54, places=9)

        # Clock drifts at +25 ppm/s (25e-6 s/step) and resyncs at session_uptime 4 (step k=3).
        offsets = [
            cast(float, res.telemetry_record["telemetry"]["OBC.clock_offset_s"])
            for res in results
        ]
        self.assertAlmostEqual(offsets[0], 0.0, places=12)
        self.assertAlmostEqual(offsets[1], 25e-6, places=12)
        self.assertAlmostEqual(offsets[2], 50e-6, places=12)
        self.assertAlmostEqual(offsets[3], 75e-6, places=12)
        self.assertAlmostEqual(offsets[4], 0.0, places=12)  # synced at end of step 3
        self.assertAlmostEqual(offsets[5], 25e-6, places=12)
        sync_events = [ev.kind for ev in results[3].events if ev.kind == "time_synced"]
        self.assertEqual(sync_events, ["time_synced"])

        # Explicit legacy CSV export adapter (mV, mA, km) without guessing.
        stream = io.StringIO()
        LegacyCsvAdapter(
            (
                LegacyColumn(
                    "OBC_VPS_3V3_GNSS", "OBC.gnss_voltage_v", "V", "mV", scale=1000
                ),
                LegacyColumn(
                    "OBC_IPS_3V3_GNSS", "OBC.gnss_current_a", "A", "mA", scale=1000
                ),
                LegacyColumn("GPS_GPSweek", "OBC.gnss_gps_week", "week", "week"),
            )
        ).write(stream, [res.telemetry_record for res in results])
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["GPS_GPSweek"], "2311")
        self.assertGreater(float(rows[0]["OBC_VPS_3V3_GNSS"]), 3340.0)
        self.assertGreater(float(rows[0]["OBC_IPS_3V3_GNSS"]), 350.0)

    def test_estimate_power_is_pure_and_does_not_advance_rng(self):
        obc = ObcModel()
        rng = RandomStreams(5, "OBC")
        snap = obc.initialize(_obc_config(), rng)
        before_rng = snap.rng_state
        env_cfg = _orbit_env()
        from satellite_simulator.environment import Environment

        env = Environment()
        env.initialize(env_cfg)
        ctx = StepContext("pure", 0, 0, START, env.sample(0, START))
        fm = _obc_fault_manager(5)
        fm.configure(())
        frame = fm.begin_step(ctx)
        fctx = fm.for_module(frame, "OBC")
        req1 = obc.estimate_power(ctx, ModuleInputs(), fctx)
        req2 = obc.estimate_power(ctx, ModuleInputs(), fctx)
        self.assertEqual(req1, req2)
        self.assertEqual(rng.get_state(), before_rng)
        self.assertEqual(obc.get_state(), snap)


class ObcFaultInjectionTests(unittest.TestCase):
    def test_gnss_lock_loss_stale_and_invalid_modes_preserve_master_clock(self):
        spec = FaultSpec(
            "gnss-loss",
            "OBC",
            "GNSS",
            "gnss_lock_loss",
            EffectDomain.MEASUREMENT,
            Hook.SENSOR_OUTPUT,
            start_s=2,
            duration_s=2,
        )
        # Stale mode: retains last valid PVT and original sample_t_s=1.
        setup_stale = SimulationConfig(
            START,
            5,
            {"OBC": _obc_config(param_overrides={"gnss_loss_output_mode": "stale"})},
            seed=13,
            environment_config=_orbit_env(),
            fault_specs=(spec,),
        )
        with build_simulation(
            setup_stale,
            modules={"OBC": ObcModel()},
            supply=IdealPowerSupply({"12V-OBC": 12.54}),
        ) as sim:
            steps = [sim.step() for _ in range(5)]

        nav1 = steps[1].module_results["OBC"].next_ports["navigation"]
        nav2 = steps[2].module_results["OBC"].next_ports["navigation"]
        nav3 = steps[3].module_results["OBC"].next_ports["navigation"]
        nav4 = steps[4].module_results["OBC"].next_ports["navigation"]
        assert isinstance(nav1, NavigationSample)
        assert isinstance(nav2, NavigationSample)
        assert isinstance(nav3, NavigationSample)
        assert isinstance(nav4, NavigationSample)

        self.assertEqual([s.context.t_s for s in steps], [0, 1, 2, 3, 4])
        self.assertEqual(
            [s.faults.applied_fault_ids for s in steps],
            [(), (), ("gnss-loss",), ("gnss-loss",), ()],
        )
        self.assertEqual(nav2.quality, Quality.STALE)
        self.assertFalse(nav2.valid)
        self.assertEqual(nav2.sample_t_s, 1)
        self.assertEqual(nav2.available_t_s, 3)
        assert nav1.position_m is not None and nav2.position_m is not None
        np.testing.assert_array_equal(nav2.position_m, nav1.position_m)
        self.assertEqual(nav3.sample_t_s, 1)
        self.assertTrue(nav4.valid)
        self.assertEqual(nav4.sample_t_s, 4)

        # Invalid mode: clears PVT to None with Quality.INVALID.
        setup_inv = SimulationConfig(
            START,
            4,
            {"OBC": _obc_config(param_overrides={"gnss_loss_output_mode": "invalid"})},
            seed=13,
            environment_config=_orbit_env(),
            fault_specs=(spec,),
        )
        with build_simulation(
            setup_inv,
            modules={"OBC": ObcModel()},
            supply=IdealPowerSupply({"12V-OBC": 12.54}),
        ) as sim:
            inv_steps = [sim.step() for _ in range(4)]
        inv_nav2 = inv_steps[2].module_results["OBC"].next_ports["navigation"]
        assert isinstance(inv_nav2, NavigationSample)
        self.assertEqual(inv_nav2.quality, Quality.INVALID)
        self.assertIsNone(inv_nav2.position_m)

    def test_gnss_antenna_and_receiver_failures_reduce_physical_power_and_break_lock(
        self,
    ):
        ant_fault = FaultSpec(
            "ant-fail",
            "OBC",
            "GNSS.ANT",
            "gnss_antenna_failure",
            EffectDomain.PHYSICAL,
            Hook.COMPONENT_STATE,
            start_s=1,
            duration_s=2,
        )
        rx_fault = FaultSpec(
            "rx-fail",
            "OBC",
            "GNSS",
            "gnss_receiver_failure",
            EffectDomain.PHYSICAL,
            Hook.COMPONENT_STATE,
            start_s=4,
            duration_s=2,
        )
        # Fixed nominal ranges (min == max) to verify exact physical power drop.
        fixed = {
            "buck_efficiency_min": 0.90,
            "buck_efficiency_max": 0.90,
            "dsp_active_current_min_a": 0.30,
            "dsp_active_current_max_a": 0.30,
            "dsp_idle_current_min_a": 0.15,
            "dsp_idle_current_max_a": 0.15,
            "sdc1_voltage_min_v": 3.38,
            "sdc1_voltage_max_v": 3.38,
            "sdc2_voltage_min_v": 0.04,
            "sdc2_voltage_max_v": 0.04,
            "frtc_voltage_min_v": 3.38,
            "frtc_voltage_max_v": 3.38,
            "spifl_voltage_min_v": 3.38,
            "spifl_voltage_max_v": 3.38,
            "gnss_voltage_min_v": 3.35,
            "gnss_voltage_max_v": 3.35,
            "gnss_current_min_a": 0.40,
            "gnss_current_max_a": 0.40,
            "gnss_antenna_voltage_min_v": 5.075,
            "gnss_antenna_voltage_max_v": 5.075,
        }
        setup = SimulationConfig(
            START,
            7,
            {"OBC": _obc_config(param_overrides=fixed)},
            seed=21,
            environment_config=_orbit_env(),
            fault_specs=(ant_fault, rx_fault),
        )
        with build_simulation(
            setup,
            modules={"OBC": ObcModel()},
            supply=IdealPowerSupply({"12V-OBC": 12.54}),
            fault_manager=_obc_fault_manager(21),
        ) as sim:
            steps = [sim.step() for _ in range(7)]

        p_nom = cast(
            float, steps[0].telemetry_record["telemetry"]["OBC.interval_mean_power_w"]
        )
        p_ant = cast(
            float, steps[1].telemetry_record["telemetry"]["OBC.interval_mean_power_w"]
        )
        p_rx = cast(
            float, steps[4].telemetry_record["telemetry"]["OBC.interval_mean_power_w"]
        )
        p_rec = cast(
            float, steps[6].telemetry_record["telemetry"]["OBC.interval_mean_power_w"]
        )

        # Antenna failure removes 5.075 * 0.025 / 0.90 W (~0.141 W).
        self.assertAlmostEqual(p_nom - p_ant, 5.075 * 0.025 / 0.90, places=6)
        self.assertLessEqual(
            cast(
                float,
                steps[1].telemetry_record["telemetry"]["OBC.gnss_antenna_voltage_v"],
            ),
            0.050,
        )
        self.assertEqual(
            steps[1].telemetry_record["telemetry"]["OBC.gnss_lock_state"],
            "ANTENNA_FAULT",
        )
        # Receiver failure removes both GNSS receiver + antenna power (~1.63 W drop).
        self.assertGreater(p_nom - p_rx, 1.5)
        self.assertLessEqual(
            cast(float, steps[4].telemetry_record["telemetry"]["OBC.gnss_voltage_v"]),
            0.050,
        )
        self.assertEqual(
            steps[4].telemetry_record["telemetry"]["OBC.gnss_lock_state"],
            "RECEIVER_FAULT",
        )
        self.assertAlmostEqual(p_rec, p_nom, places=6)
        self.assertTrue(steps[6].telemetry_record["telemetry"]["OBC.gnss_pos_valid"])

    def test_obc_dsp_failure_attempts_switch_falls_back_and_reduces_power(self):
        dsp_fault = FaultSpec(
            "dsp-fail",
            "OBC",
            "MCU",
            "obc_dsp_failure",
            EffectDomain.PHYSICAL,
            Hook.COMPONENT_STATE,
            start_s=1,
            duration_s=5,
        )
        fixed: dict[str, object] = {
            "buck_efficiency_min": 0.90,
            "buck_efficiency_max": 0.90,
            "dsp_active_current_min_a": 0.30,
            "dsp_active_current_max_a": 0.30,
            "dsp_idle_current_min_a": 0.15,
            "dsp_idle_current_max_a": 0.15,
            "sdc1_voltage_min_v": 3.38,
            "sdc1_voltage_max_v": 3.38,
            "sdc2_voltage_min_v": 0.04,
            "sdc2_voltage_max_v": 0.04,
            "frtc_voltage_min_v": 3.38,
            "frtc_voltage_max_v": 3.38,
            "spifl_voltage_min_v": 3.38,
            "spifl_voltage_max_v": 3.38,
            "gnss_voltage_min_v": 3.35,
            "gnss_voltage_max_v": 3.35,
            "gnss_current_min_a": 0.40,
            "gnss_current_max_a": 0.40,
            "gnss_antenna_voltage_min_v": 5.075,
            "gnss_antenna_voltage_max_v": 5.075,
            "mcu_switch_retry_s": 3,
        }
        setup = SimulationConfig(
            START,
            7,
            {"OBC": _obc_config(param_overrides=fixed)},
            seed=31,
            environment_config=_orbit_env(),
            fault_specs=(dsp_fault,),
        )
        with build_simulation(
            setup,
            modules={"OBC": ObcModel()},
            supply=IdealPowerSupply({"12V-OBC": 12.54}),
            fault_manager=_obc_fault_manager(31),
        ) as sim:
            steps = [sim.step() for _ in range(7)]

        mcus = [step.telemetry_record["telemetry"]["OBC.active_mcu"] for step in steps]
        # k=0: MCU 1; k=1..3: attempted switch to MCU 2; k=4: failed switch back to MCU 1.
        self.assertEqual(mcus, [1, 2, 2, 2, 1, 1, 1])
        self.assertIn("mcu_switch_failed", [ev.kind for ev in steps[4].events])

        # Standby DSP power (3.3 * 0.15 / 0.90 = 0.55 W) drops during fault window.
        p0 = cast(
            float, steps[0].telemetry_record["telemetry"]["OBC.interval_mean_power_w"]
        )
        p1 = cast(
            float, steps[1].telemetry_record["telemetry"]["OBC.interval_mean_power_w"]
        )
        self.assertAlmostEqual(p0 - p1, 3.3 * 0.15 / 0.90, places=6)
        self.assertEqual(
            steps[1].telemetry_record["telemetry"]["OBC.operating_state"], "DEGRADED"
        )
        self.assertEqual(
            steps[6].telemetry_record["telemetry"]["OBC.operating_state"], "NOMINAL"
        )

    def test_obc_no_response_freezes_telemetry_and_triggers_watchdog(self):
        no_resp = FaultSpec(
            "obc-hang",
            "OBC",
            "MCU",
            "obc_no_response",
            EffectDomain.PHYSICAL,
            Hook.COMPONENT_STATE,
            start_s=2,
            duration_s=4,
        )
        setup = SimulationConfig(
            START,
            7,
            {"OBC": _obc_config(param_overrides={"watchdog_timeout_s": 3})},
            seed=41,
            environment_config=_orbit_env(),
            fault_specs=(no_resp,),
        )
        with build_simulation(
            setup,
            modules={"OBC": ObcModel()},
            supply=IdealPowerSupply({"12V-OBC": 12.54}),
            fault_manager=_obc_fault_manager(41),
        ) as sim:
            steps = [sim.step() for _ in range(7)]

        # Master clock keeps advancing normally during hang.
        self.assertEqual([s.context.t_s for s in steps], list(range(7)))
        # Telemetry frozen at step 1 (last responsive), gnss_powered remains Boolean (BUG-06 fix).
        t1 = steps[1].telemetry_record["telemetry"]
        t2 = steps[2].telemetry_record["telemetry"]
        self.assertEqual(t2["OBC.operating_state"], "UNRESPONSIVE")
        self.assertFalse(t2["OBC.responsive"])
        self.assertEqual(t2["OBC.obc_utc_time_unix_s"], t1["OBC.obc_utc_time_unix_s"])
        self.assertIs(t2["OBC.gnss_powered"], True)
        self.assertEqual(
            steps[2].telemetry_record["quality"]["OBC.obc_utc_time_unix_s"],
            Quality.STALE,
        )
        # Heartbeat frozen during hang.
        health1 = steps[1].module_results["OBC"].next_ports["health"]
        health2 = steps[2].module_results["OBC"].next_ports["health"]
        health4 = steps[4].module_results["OBC"].next_ports["health"]
        assert isinstance(health1, HealthReport)
        assert isinstance(health2, HealthReport)
        assert isinstance(health4, HealthReport)
        self.assertEqual(health2.heartbeat_counter, health1.heartbeat_counter)
        self.assertFalse(health2.responsive)
        # Watchdog fires on 3rd consecutive unresponsive second (k=4).
        self.assertIn("watchdog_reset", [ev.kind for ev in steps[4].events])
        self.assertEqual(health4.reset_count, 1)
        # Recovers at k=6.
        t6 = steps[6].telemetry_record["telemetry"]
        self.assertTrue(t6["OBC.responsive"])
        self.assertEqual(t6["OBC.watchdog_reset_count"], 1)
        self.assertEqual(t6["OBC.reset_count"], 1)


class ObcCommandsPowerAndReplayTests(unittest.TestCase):
    def test_command_scheduling_dedup_expiry_routing_drop_and_hk_packets(self):
        cmd_drop = FaultSpec(
            "drop-cmds",
            "OBC",
            "SCHEDULER",
            "obc_command_drop",
            EffectDomain.PHYSICAL,
            Hook.COMMAND,
            start_s=3,
            duration_s=1,
        )
        scenario = ScenarioConfig(
            commands=(
                Command(
                    "c-gnss-off",
                    "ground",
                    "OBC",
                    "set_gnss_power",
                    0,
                    1,
                    payload={"enabled": False},
                ),
                Command(
                    "c-gnss-on",
                    "ground",
                    "OBC",
                    "set_gnss_power",
                    0,
                    4,
                    payload={"enabled": True},
                ),
                Command(
                    "c-blocked",
                    "ground",
                    "OBC",
                    "set_leop",
                    2,
                    3,
                    payload={"enabled": True},
                ),
                Command(
                    "c-fwd",
                    "ground",
                    "OBC",
                    "forward",
                    1,
                    2,
                    payload={
                        "forward_target": "ADCS",
                        "forward_kind": "set_mode",
                        "forward_payload": {"mode": "NADIR"},
                    },
                ),
            )
        )

        class PeerStubInputs:
            def get_inputs(self, module_id, context, prior_snapshot):
                k = context.t_s
                ports: dict[str, dict[str, PublicPort]] = {
                    "COMM": {
                        "health": HealthReport(
                            "COMM",
                            max(0, k - 1),
                            k,
                            True,
                            Quality.VALID,
                            "COMM",
                            True,
                            "NOMINAL",
                            k,
                            0,
                        ),
                    },
                    "ADCS": {
                        "health": HealthReport(
                            "ADCS",
                            max(0, k - 1),
                            k,
                            False,
                            Quality.INVALID,
                            "ADCS",
                            False,
                            "FAULT",
                            0,
                            1,
                        ),
                    },
                }
                if k == 2:
                    # Duplicate c-gnss-off and an already-expired command from COMM uplink.
                    ports["COMM"]["uplink_commands"] = PortMessage(
                        "COMM",
                        1,
                        2,
                        True,
                        Quality.VALID,
                        (
                            Command(
                                "c-gnss-off",
                                "ground",
                                "OBC",
                                "set_gnss_power",
                                1,
                                1,
                                payload={"enabled": True},
                            ),
                            Command(
                                "c-expired",
                                "ground",
                                "OBC",
                                "set_leop",
                                0,
                                1,
                                expires_at_s=1,
                                payload={"enabled": True},
                            ),
                        ),
                    )
                if k == 1:
                    ports["COMM"]["downlink_receipts"] = PortMessage(
                        "COMM",
                        0,
                        1,
                        True,
                        Quality.VALID,
                        (PacketReceipt("obc-hk-0-1", "DELIVERED", 128, 0, "ok"),),
                    )
                return ModuleInputs(previous_ports=ports)

        setup = SimulationConfig(
            START,
            6,
            {"OBC": _obc_config()},
            seed=51,
            environment_config=_orbit_env(),
            fault_specs=(cmd_drop,),
            scenario_config=scenario,
        )
        with build_simulation(
            setup,
            modules={"OBC": ObcModel()},
            input_provider=PeerStubInputs(),
            supply=IdealPowerSupply({"12V-OBC": 12.54}),
            fault_manager=_obc_fault_manager(51),
        ) as sim:
            steps = [sim.step() for _ in range(6)]

        # Step 0: HK packet generated, peer ADCS unresponsive counted.
        pkts0 = steps[0].module_results["OBC"].next_ports["downlink_packets"]
        assert isinstance(pkts0, PortMessage)
        self.assertEqual(len(cast(tuple[Packet, ...], pkts0.payload)), 1)
        self.assertEqual(
            steps[0].telemetry_record["telemetry"]["OBC.peer_unresponsive_count"], 1
        )
        # Step 1: receipt acknowledged, GNSS powered off.
        self.assertEqual(
            steps[1].telemetry_record["telemetry"]["OBC.downlink_packets_acked_count"],
            1,
        )
        self.assertFalse(steps[1].telemetry_record["telemetry"]["OBC.gnss_powered"])
        self.assertEqual(
            steps[1].telemetry_record["telemetry"]["OBC.gnss_lock_state"], "POWERED_OFF"
        )
        # Step 2: forwarded ADCS command emitted, duplicate & expired commands rejected.
        dispatched2 = steps[2].module_results["OBC"].next_ports["commands_by_target"]
        assert isinstance(dispatched2, PortMessage)
        adcs_cmds = cast(dict[str, tuple[Command, ...]], dispatched2.payload)["ADCS"]
        self.assertEqual(len(adcs_cmds), 1)
        self.assertEqual(adcs_cmds[0].kind, "set_mode")
        self.assertEqual(
            steps[2].telemetry_record["telemetry"]["OBC.commands_rejected_count"], 2
        )
        # Step 3: obc_command_drop blocks c-blocked.
        self.assertIn("command_blocked", [ev.kind for ev in steps[3].events])
        self.assertFalse(steps[3].telemetry_record["telemetry"]["OBC.enter_leop"])
        # Step 4: c-gnss-on restores GNSS power and valid fix.
        self.assertTrue(steps[4].telemetry_record["telemetry"]["OBC.gnss_powered"])
        self.assertTrue(steps[4].telemetry_record["telemetry"]["OBC.gnss_pos_valid"])

    def test_power_loss_recovery_throttling_and_checkpoint_replay(self):
        class VariableSupply:
            def __init__(self) -> None:
                self.mode = "nominal"

            def resolve_power(
                self,
                context,
                attitude_truth_at_k,
                requests,
                commands,
                subsystem_health,
                faults,
            ):
                grants = {}
                for req in requests:
                    if self.mode == "off":
                        grants[req.load_id] = PowerGrant(
                            req.load_id, req.rail_id, False, 0.0, 0.0, "rail_off"
                        )
                    elif self.mode == "throttled":
                        grants[req.load_id] = PowerGrant(
                            req.load_id, req.rail_id, True, 12.0, 1.5, "throttled"
                        )
                    else:
                        grants[req.load_id] = PowerGrant(
                            req.load_id,
                            req.rail_id,
                            True,
                            12.54,
                            req.requested_power_w,
                            "nominal",
                        )
                return PowerGrantSet(context.step_index, grants, None, None, self.mode)

        supply = VariableSupply()
        setup = SimulationConfig(
            START,
            6,
            {"OBC": _obc_config()},
            seed=61,
            environment_config=_orbit_env(),
        )
        with build_simulation(setup, modules={"OBC": ObcModel()}, supply=supply) as sim:
            s0 = sim.step()
            checkpoint = sim.snapshot()
            supply.mode = "off"
            s1 = sim.step()
            supply.mode = "throttled"
            s2 = sim.step()
            # Rewind to checkpoint after step 0 and replay identically.
            sim.restore(checkpoint)
            supply.mode = "off"
            r1 = sim.step()
            supply.mode = "throttled"
            r2 = sim.step()

        self.assertEqual(
            s0.telemetry_record["telemetry"]["OBC.operating_state"], "NOMINAL"
        )
        self.assertEqual(
            s1.telemetry_record["telemetry"]["OBC.operating_state"], "UNPOWERED"
        )
        self.assertEqual(s1.power_draws[0].interval_mean_power_w, 0.0)
        self.assertEqual(s1.power_draws[0].interval_mean_current_a, 0.0)
        self.assertIn("power_on_reset", [ev.kind for ev in s2.events])
        self.assertIn("power_limited", [ev.kind for ev in s2.events])
        self.assertEqual(s2.telemetry_record["telemetry"]["OBC.reset_count"], 1)
        self.assertLessEqual(s2.power_draws[0].interval_mean_power_w, 1.5)
        self.assertEqual(r1.telemetry_record, s1.telemetry_record)
        self.assertEqual(r2.telemetry_record, s2.telemetry_record)

    def test_undervoltage_or_zero_power_limit_transitions_to_unpowered(self):
        from satellite_simulator.environment import Environment

        # Direct ObcModel.step(): undervoltage grant (5.0 V < 10.0 V) enters UNPOWERED.
        obc_direct = ObcModel()
        obc_direct.initialize(_obc_config(), RandomStreams(62, "OBC"))
        env = Environment()
        env.initialize(_orbit_env())
        ctx0 = StepContext("uv", 0, 0, START, env.sample(0, START))
        fm = default_fault_manager(62)
        fm.configure(())
        frame0 = fm.begin_step(ctx0)
        res_uv = obc_direct.step(
            ctx0,
            ModuleInputs(
                power_grants={
                    "OBC.12V": PowerGrant(
                        "OBC.12V", "12V-OBC", True, 5.0, 10.0, "undervoltage_enabled"
                    )
                }
            ),
            fm.for_module(frame0, "OBC"),
        )
        self.assertEqual(res_uv.telemetry["operating_state"], "UNPOWERED")
        self.assertEqual(res_uv.power_draws[0].interval_mean_power_w, 0.0)
        self.assertEqual(res_uv.power_draws[0].interval_mean_current_a, 0.0)

        # Through build_simulation: zero power_limit_w enters UNPOWERED then resets on recovery.
        class ZeroLimitSupply:
            def __init__(self) -> None:
                self.limit_w: float | None = None

            def resolve_power(
                self,
                context,
                attitude_truth_at_k,
                requests,
                commands,
                subsystem_health,
                faults,
            ):
                grants = {}
                for req in requests:
                    limit = (
                        req.requested_power_w if self.limit_w is None else self.limit_w
                    )
                    grants[req.load_id] = PowerGrant(
                        req.load_id,
                        req.rail_id,
                        True,
                        12.54,
                        limit,
                        "test_zero_limit",
                    )
                return PowerGrantSet(context.step_index, grants, None, None, "test")

        supply = ZeroLimitSupply()
        setup = SimulationConfig(
            START,
            3,
            {"OBC": _obc_config()},
            seed=62,
            environment_config=_orbit_env(),
        )
        with build_simulation(setup, modules={"OBC": ObcModel()}, supply=supply) as sim:
            s0 = sim.step()
            supply.limit_w = 0.0
            s1 = sim.step()
            supply.limit_w = None
            s2 = sim.step()

        self.assertEqual(
            s0.telemetry_record["telemetry"]["OBC.operating_state"], "NOMINAL"
        )
        self.assertEqual(
            s1.telemetry_record["telemetry"]["OBC.operating_state"], "UNPOWERED"
        )
        self.assertEqual(s1.power_draws[0].interval_mean_power_w, 0.0)
        self.assertEqual(s1.power_draws[0].interval_mean_current_a, 0.0)
        self.assertIn("power_on_reset", [ev.kind for ev in s2.events])
        self.assertEqual(s2.telemetry_record["telemetry"]["OBC.reset_count"], 1)

    def test_standalone_runner_and_seeded_repeatability(self):
        setup = SimulationConfig(
            START,
            4,
            {"OBC": _obc_config()},
            seed=77,
            environment_config=_orbit_env(),
        )
        run1 = run_all(
            setup,
            modules={"OBC": ObcModel()},
            supply=IdealPowerSupply({"12V-OBC": 12.54}),
        )

        class EmptyInputs:
            def get_inputs(self, module_id, context, prior_snapshot):
                return ModuleInputs()

        run2 = run_subsystem(
            "OBC",
            setup,
            EmptyInputs(),
            module=ObcModel(),
            supply=IdealPowerSupply({"12V-OBC": 12.54}),
        )
        self.assertEqual(run1.completed_steps, 4)
        self.assertEqual(run2.completed_steps, 4)
        self.assertEqual(
            json_value(
                run1.final_snapshot.modules["OBC"].state["last_responsive_telemetry"]
            ),
            json_value(
                run2.final_snapshot.modules["OBC"].state["last_responsive_telemetry"]
            ),
        )


if __name__ == "__main__":
    unittest.main()
