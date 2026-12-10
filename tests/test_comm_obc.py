"""Joint COMM + OBC 1 Hz integration tests."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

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
    ModuleConfig,
    Packet,
    ParameterSource,
    PortMessage,
    Quality,
    vector,
)
from satellite_simulator.simulator import (
    IdealPowerSupply,
    ScenarioConfig,
    SimulationConfig,
    build_simulation,
)
from satellite_simulator.subsystems import (
    COMM,
    OBC_TELEMETRY_UNITS,
    ObcModel,
    register_obc_faults,
)
from satellite_simulator.subsystems.comm_pair import default_pair_scenario, pair_config
from satellite_simulator.telemetry import json_value

START = datetime(2024, 4, 22, tzinfo=UTC)


class _JointEnvironmentProvider:
    """Deterministic offline geometry provider for COMM + OBC integration tests."""

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "provider": Path(__file__).name,
            "station_id": "test_station",
            "ground_station_visible": True,
        }

    @property
    def supported_fields(self) -> frozenset[str]:
        return frozenset(
            {
                "position_itrf_m",
                "velocity_itrf_m_s",
                "ground_station_id",
                "ground_station_visible",
            }
        )

    def sample(self, t_s: int, timestamp_utc: datetime) -> EnvironmentState:
        return EnvironmentState(
            t_s,
            timestamp_utc,
            position_itrf_m=vector(
                [6_900_000.0 + t_s * 100.0, -500_000.0, 200_000.0],
                "joint_test_pos",
            ),
            velocity_itrf_m_s=vector([100.0, 7_450.0, -1_200.0], "joint_test_vel"),
            ground_station_id="test_station",
            ground_station_visible=True,
        )


def _comm_config(seed: int = 7) -> ModuleConfig:
    scenario = default_pair_scenario()
    scenario["parameters"].update(
        max_queue_bytes=10_000, uhf_bytes_per_s=200, sband_bytes_per_s=1_000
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


class CommObcIntegrationTests(unittest.TestCase):
    def test_obc_hk_downlink_delivers_through_comm_and_returns_receipt(self) -> None:
        cfg = SimulationConfig(
            START,
            4,
            {"COMM": _comm_config(), "OBC": _obc_config()},
            seed=2026,
            run_id="joint-comm-obc-hk",
        )
        fm = register_obc_faults(default_fault_manager(2026))
        with build_simulation(
            cfg,
            modules={"COMM": COMM(), "OBC": ObcModel()},
            supply=IdealPowerSupply({"bench": 12.54, "12V-OBC": 12.54}),
            fault_manager=fm,
            environment_provider=_JointEnvironmentProvider(),
        ) as sim:
            steps = [sim.step() for _ in range(4)]

        obc_pkts = steps[0].module_results["OBC"].next_ports["downlink_packets"]
        assert isinstance(obc_pkts, PortMessage)
        pkts = obc_pkts.payload
        assert isinstance(pkts, tuple) and len(pkts) == 1
        assert isinstance(pkts[0], Packet)
        self.assertEqual(pkts[0].destination, "ground")
        self.assertEqual(pkts[0].size_bytes, 128)

        # k=1: COMM receives OBC's packet from k=0 and transmits it over S-band.
        self.assertEqual(
            steps[1].telemetry_record["telemetry"]["COMM.cumulative_sent_bytes"], 128
        )
        self.assertEqual(
            steps[1].telemetry_record["telemetry"]["COMM.queue_remaining_bytes"], 0
        )

        # k=2: OBC processes COMM's DELIVERED receipt from k=1.
        self.assertEqual(
            steps[2].telemetry_record["telemetry"]["OBC.downlink_packets_acked_count"],
            1,
        )
        comm_health = steps[2].module_results["COMM"].next_ports["health"]
        obc_health = steps[2].module_results["OBC"].next_ports["health"]
        assert isinstance(comm_health, HealthReport)
        assert isinstance(obc_health, HealthReport)
        self.assertEqual(comm_health.quality, Quality.VALID)
        self.assertEqual(obc_health.quality, Quality.VALID)

    def test_ground_uplink_routes_comm_to_obc_and_dispatches_back_to_comm(
        self,
    ) -> None:
        forwarded_cmd = Command(
            "cmd-uplink-obc",
            "ground",
            "OBC",
            "forward",
            0,
            1,
            payload={
                "forward_target": "COMM",
                "forward_kind": "set_radio",
                "forward_payload": {"radio": "UHF", "enabled": False},
            },
        )
        receive_cmd = Command(
            "cmd-rx-0",
            "ground",
            "COMM",
            "receive_uplink",
            0,
            0,
            payload={"command": forwarded_cmd},
        )

        def run_once() -> list[dict[str, object]]:
            cfg = SimulationConfig(
                START,
                4,
                {"COMM": _comm_config(), "OBC": _obc_config()},
                seed=77,
                scenario_config=ScenarioConfig(commands=(receive_cmd,)),
                run_id="joint-comm-obc-uplink",
            )
            fm = register_obc_faults(default_fault_manager(77))
            with build_simulation(
                cfg,
                modules={"COMM": COMM(), "OBC": ObcModel()},
                supply=IdealPowerSupply({"bench": 12.54, "12V-OBC": 12.54}),
                fault_manager=fm,
                environment_provider=_JointEnvironmentProvider(),
            ) as sim:
                return [json_value(sim.step().telemetry_record) for _ in range(4)]

        run1 = run_once()
        run2 = run_once()
        self.assertEqual(run1, run2)

        # k=0: COMM enables UHF; k=1: OBC executes forward; k=2: COMM executes set_radio.
        telem0 = cast(dict[str, object], run1[0]["telemetry"])
        telem1 = cast(dict[str, object], run1[1]["telemetry"])
        telem2 = cast(dict[str, object], run1[2]["telemetry"])
        self.assertTrue(telem0["COMM.uhf_enabled"])
        self.assertEqual(telem1["OBC.commands_dispatched_count"], 1)
        self.assertFalse(telem2["COMM.uhf_enabled"])
        self.assertFalse(telem2["COMM.uhf_link_available"])

    def test_default_fault_manager_supports_obc_and_comm_without_manual_registration(
        self,
    ) -> None:
        dsp_fault = FaultSpec(
            "joint-dsp-fail",
            "OBC",
            "MCU",
            "obc_dsp_failure",
            EffectDomain.PHYSICAL,
            Hook.COMPONENT_STATE,
            start_s=1,
            duration_s=2,
        )
        cfg = SimulationConfig(
            START,
            3,
            {"COMM": _comm_config(), "OBC": _obc_config()},
            seed=99,
            fault_specs=(dsp_fault,),
            run_id="joint-default-fm",
        )
        with build_simulation(
            cfg,
            modules={"COMM": COMM(), "OBC": ObcModel()},
            supply=IdealPowerSupply({"bench": 12.54, "12V-OBC": 12.54}),
            environment_provider=_JointEnvironmentProvider(),
        ) as sim:
            steps = [sim.step() for _ in range(3)]

        self.assertEqual(
            steps[0].telemetry_record["telemetry"]["OBC.operating_state"], "NOMINAL"
        )
        self.assertEqual(steps[1].telemetry_record["telemetry"]["OBC.active_mcu"], 2)
        self.assertEqual(
            steps[1].telemetry_record["telemetry"]["OBC.operating_state"], "DEGRADED"
        )


if __name__ == "__main__":
    unittest.main()
