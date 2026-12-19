"""Joint COMM + OBC + Full EPS (AOM/BMM + PCDM) 1 Hz CA1 integration tests."""

from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime
from math import isclose
from pathlib import Path
from typing import cast

from satellite_simulator.environment import EnvironmentState
from satellite_simulator.faults import EffectDomain, FaultSpec, Hook
from satellite_simulator.interfaces import (
    Command,
    HealthReport,
    LoadRequest,
    ModuleConfig,
    Packet,
    ParameterSource,
    PortMessage,
    Quality,
    vector,
)
from satellite_simulator.simulator import (
    ScenarioConfig,
    SimulationConfig,
    build_simulation,
)
from satellite_simulator.subsystems import (
    COMM,
    EPS,
    OBC_TELEMETRY_UNITS,
    ObcModel,
    eps_full_config,
)
from satellite_simulator.subsystems.comm_pair import default_pair_scenario, pair_config
from satellite_simulator.telemetry import OutputConfig, json_value

START = datetime(2024, 4, 22, tzinfo=UTC)


class _JointOrbitEnv:
    """Deterministic offline geometry provider covering orbit, eclipse and pass."""

    supported_fields = frozenset(
        {
            "position_itrf_m",
            "velocity_itrf_m_s",
            "eclipse",
            "ground_station_id",
            "ground_station_visible",
        }
    )

    def __init__(
        self,
        *,
        eclipse_range: range = range(0),
        pass_range: range = range(0),
    ) -> None:
        self.eclipse_range = eclipse_range
        self.pass_range = pass_range
        self.metadata = {
            "provider": Path(__file__).name,
            "eclipse_range": [eclipse_range.start, eclipse_range.stop],
            "pass_range": [pass_range.start, pass_range.stop],
        }

    def sample(self, t_s: int, timestamp_utc: datetime) -> EnvironmentState:
        return EnvironmentState(
            t_s,
            timestamp_utc,
            position_itrf_m=vector(
                [6_900_000.0 + t_s * 100.0, -500_000.0, 200_000.0],
                "joint_pos",
            ),
            velocity_itrf_m_s=vector([100.0, 7_450.0, -1_200.0], "joint_vel"),
            eclipse=t_s in self.eclipse_range,
            ground_station_id="nusri_suzhou",
            ground_station_visible=t_s in self.pass_range,
        )


def _comm_config(seed: int = 2026) -> ModuleConfig:
    scenario = default_pair_scenario()
    params = scenario["parameters"]
    params.update(
        cim_rail_id="12V-CIM",
        uhf_rail_id="12V-UHF",
        sband_rail_id="12V-SBAND",
        max_queue_bytes=10_000,
        uhf_bytes_per_s=200,
        sband_bytes_per_s=1_000,
    )
    return pair_config(scenario, seed).module_configs["COMM"]


def _obc_config() -> ModuleConfig:
    params: dict[str, object] = {
        "rail_id": "12V-OBC",
        "min_operating_voltage_v": 10.0,
        "power_priority": 1,
        "buck_efficiency_min": 0.90,
        "buck_efficiency_max": 0.90,
        "dsp_voltage_v": 3.3,
        "dsp_active_current_min_a": 0.32,
        "dsp_active_current_max_a": 0.32,
        "dsp_idle_current_min_a": 0.15,
        "dsp_idle_current_max_a": 0.15,
        "peripheral_current_a": 0.060,
        "sdc1_voltage_min_v": 3.382,
        "sdc1_voltage_max_v": 3.382,
        "sdc2_voltage_min_v": 0.041,
        "sdc2_voltage_max_v": 0.041,
        "frtc_voltage_min_v": 3.382,
        "frtc_voltage_max_v": 3.382,
        "spifl_voltage_min_v": 3.382,
        "spifl_voltage_max_v": 3.382,
        "gnss_voltage_min_v": 3.350,
        "gnss_voltage_max_v": 3.350,
        "gnss_current_min_a": 0.400,
        "gnss_current_max_a": 0.400,
        "gnss_antenna_voltage_min_v": 5.075,
        "gnss_antenna_voltage_max_v": 5.075,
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
        "time_sync_interval_s": 30,
        "mcu_switch_retry_s": 5,
        "watchdog_timeout_s": 4,
        "hk_packet_interval_s": 10,
        "hk_packet_size_bytes": 128,
    }
    return ModuleConfig(
        module_id="OBC",
        model_id=ObcModel.MODEL_ID,
        parameters=params,
        parameter_sources={
            key: ParameterSource("joint_test_fixture", key, "SI") for key in params
        },
        power_ports=ObcModel.POWER_PORTS,
        required_environment_fields=("position_itrf_m", "velocity_itrf_m_s"),
        telemetry_units=dict(OBC_TELEMETRY_UNITS),
    )


class JointCommObcEpsTests(unittest.TestCase):
    def test_sunlight_eclipse_ground_pass_and_energy_conservation(self) -> None:
        env = _JointOrbitEnv(eclipse_range=range(8, 16), pass_range=range(2, 12))
        payload = (LoadRequest("PAYLOAD.camera", "PAYLOAD", "12V-PAYL", 12.0, 10.0, 5),)
        cfg = SimulationConfig(
            START,
            20,
            {
                "COMM": _comm_config(),
                "OBC": _obc_config(),
                "EPS": eps_full_config(initial_conditions={"batt_soc": 0.85}),
            },
            seed=2026,
            scenario_config=ScenarioConfig(payload_requests=payload),
            run_id="joint-3sub-nominal",
        )
        with build_simulation(
            cfg,
            modules={"COMM": COMM(), "OBC": ObcModel(), "EPS": EPS()},
            environment_provider=env,
        ) as sim:
            steps = [sim.step() for _ in range(20)]

        # Energy ledger closes every second to < 1e-9 W.
        for s in steps:
            t = s.module_results["EPS"].telemetry
            lhs = float(cast(float, t["interval_mean_pv_power_w"])) + float(
                cast(float, t["interval_mean_battery_power_w"])
            )
            rhs = (
                float(cast(float, t["interval_mean_load_power_w"]))
                + float(cast(float, t["interval_mean_internal_power_w"]))
                + float(cast(float, t["interval_mean_losses_w"]))
            )
            self.assertTrue(isclose(lhs, rhs, abs_tol=1e-9))

        # Sunlight has PV > 0; eclipse has PV == 0 and discharging battery current > 0.
        self.assertGreater(
            float(
                cast(
                    float,
                    steps[0]
                    .module_results["EPS"]
                    .telemetry["interval_mean_generation_power_w"],
                )
            ),
            0.0,
        )
        self.assertEqual(
            float(
                cast(
                    float,
                    steps[10]
                    .module_results["EPS"]
                    .telemetry["interval_mean_generation_power_w"],
                )
            ),
            0.0,
        )
        self.assertGreater(
            float(
                cast(
                    float,
                    steps[10]
                    .module_results["EPS"]
                    .telemetry["interval_mean_pack_current_a"],
                )
            ),
            0.0,
        )
        # COMM ground pass raises SBAND rail current vs idle.
        idle_sband = int(
            cast(
                int,
                steps[0].module_results["EPS"].telemetry["EPS_PCDM_I-PS-12V-S-BAND"],
            )
        )
        pass_sband = int(
            cast(
                int,
                steps[5].module_results["EPS"].telemetry["EPS_PCDM_I-PS-12V-S-BAND"],
            )
        )
        self.assertGreater(pass_sband, idle_sband)
        # OBC HK packets emitted at k=0 and k=10 are downlinked by COMM and ACKed at k+2.
        pkts = steps[0].module_results["OBC"].next_ports["downlink_packets"]
        assert isinstance(pkts, PortMessage) and isinstance(pkts.payload, tuple)
        self.assertIsInstance(pkts.payload[0], Packet)
        self.assertGreaterEqual(
            int(
                cast(
                    int,
                    steps[4]
                    .module_results["OBC"]
                    .telemetry["downlink_packets_acked_count"],
                )
            ),
            1,
        )

    def test_bidirectional_obc_eps_control_and_por_recovery(self) -> None:
        env = _JointOrbitEnv(eclipse_range=range(0), pass_range=range(15))
        forward_payl_off = Command(
            "cmd-payl-off",
            "ground",
            "OBC",
            "forward",
            0,
            1,
            payload={
                "forward_target": "EPS",
                "forward_kind": "set_rail_switch",
                "forward_payload": {"rail_id": "12V-PAYL", "enabled": False},
            },
        )
        rx_cmd = Command(
            "cmd-rx-0",
            "ground",
            "COMM",
            "receive_uplink",
            0,
            0,
            payload={"command": forward_payl_off},
        )
        trip_obc = FaultSpec(
            "trip-obc-rail",
            "EPS",
            "PCDM",
            "pcdm_rail_trip",
            EffectDomain.PHYSICAL,
            Hook.POWER_SUPPLY,
            start_s=5,
            duration_s=2,
            parameters={"rail_id": "12V-OBC"},
        )
        cfg = SimulationConfig(
            START,
            10,
            {
                "COMM": _comm_config(),
                "OBC": _obc_config(),
                "EPS": eps_full_config(),
            },
            seed=77,
            fault_specs=(trip_obc,),
            scenario_config=ScenarioConfig(
                commands=(rx_cmd,),
                payload_requests=(
                    LoadRequest("PAYLOAD.exp", "PAYLOAD", "12V-PAYL", 8.0, 10.0, 5),
                ),
            ),
            run_id="joint-3sub-control-por",
        )
        with build_simulation(
            cfg,
            modules={"COMM": COMM(), "OBC": ObcModel(), "EPS": EPS()},
            environment_provider=env,
        ) as sim:
            steps = [sim.step() for _ in range(10)]

        # k=0: COMM receives uplink; k=1: OBC dispatches forward; k=2: EPS switches PAYL OFF.
        self.assertTrue(steps[1].power.grants["PAYLOAD.exp"].enabled)
        self.assertFalse(steps[2].power.grants["PAYLOAD.exp"].enabled)
        self.assertEqual(steps[2].power.grants["PAYLOAD.exp"].reason, "rail_disabled")

        # k=5..6: PCDM trips 12V-OBC -> OBC goes UNPOWERED (0 W, 0 A).
        for k in (5, 6):
            obc_t = steps[k].module_results["OBC"].telemetry
            self.assertEqual(obc_t["operating_state"], "UNPOWERED")
            self.assertEqual(obc_t["interval_mean_power_w"], 0.0)
            self.assertEqual(obc_t["interval_mean_current_a"], 0.0)
            self.assertEqual(
                steps[k].module_results["EPS"].telemetry["EPS_PCDM_I-PS-12V-OBC"], 0
            )
        # k=7: Rail restores -> OBC performs Power-On Reset (reset_count 0 -> 1).
        self.assertEqual(
            steps[7].module_results["OBC"].telemetry["operating_state"], "NOMINAL"
        )
        self.assertEqual(steps[7].module_results["OBC"].telemetry["reset_count"], 1)
        obc_health = steps[7].module_results["OBC"].next_ports["health"]
        assert isinstance(obc_health, HealthReport)
        self.assertEqual(obc_health.quality, Quality.VALID)

    def test_determinism_checkpoint_and_jsonl_export(self) -> None:
        env = _JointOrbitEnv(eclipse_range=range(3, 6), pass_range=range(6))
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "joint_run.jsonl"

            def execute(write_file: bool) -> list[dict[str, object]]:
                cfg = SimulationConfig(
                    START,
                    8,
                    {
                        "COMM": _comm_config(),
                        "OBC": _obc_config(),
                        "EPS": eps_full_config(),
                    },
                    seed=99,
                    output_config=OutputConfig(path=out_path if write_file else None),
                    run_id="joint-3sub-export",
                )
                with build_simulation(
                    cfg,
                    modules={"COMM": COMM(), "OBC": ObcModel(), "EPS": EPS()},
                    environment_provider=env,
                ) as sim:
                    return [json_value(sim.step().telemetry_record) for _ in range(8)]

            run1 = execute(write_file=True)
            run2 = execute(write_file=False)
            self.assertEqual(run1, run2)
            self.assertTrue(out_path.exists())
            self.assertTrue(out_path.with_suffix(".metadata.json").exists())
            self.assertEqual(len(out_path.read_text(encoding="utf-8").splitlines()), 8)

            # In-memory checkpoint rewind matches verbatim.
            cfg_cp = SimulationConfig(
                START,
                8,
                {
                    "COMM": _comm_config(),
                    "OBC": _obc_config(),
                    "EPS": eps_full_config(),
                },
                seed=99,
                run_id="joint-3sub-export",
            )
            with build_simulation(
                cfg_cp,
                modules={"COMM": COMM(), "OBC": ObcModel(), "EPS": EPS()},
                environment_provider=env,
            ) as sim:
                head = [sim.step() for _ in range(3)]
                snap = sim.snapshot()
                tail = [json_value(sim.step().telemetry_record) for _ in range(5)]
                sim.restore(snap)
                replay = [json_value(sim.step().telemetry_record) for _ in range(5)]
            self.assertEqual(tail, replay)
            self.assertEqual(len(head), 3)


if __name__ == "__main__":
    unittest.main()
