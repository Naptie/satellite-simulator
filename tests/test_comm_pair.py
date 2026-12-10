"""Paired CLI, public replay and initial-state integration checks."""

import contextlib
import csv
import io
import json
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from satellite_simulator.environment import EnvironmentConfig
from satellite_simulator.simulator import build_simulation, run_subsystem
from satellite_simulator.subsystems import COMM
from satellite_simulator.subsystems.comm_pair import (
    PairInputs,
    decode_state,
    default_pair_scenario,
    generate_timeline,
    main,
    pair_config,
    run_pair,
)
from satellite_simulator.telemetry import json_value


def scenario():
    data = default_pair_scenario()
    data["timeline"].update(
        normal_duration_s=[1, 1],
        fault_duration_s=[2, 2],
        final_normal_duration_s=[2, 2],
    )
    data["input_rules"].update(
        visible_s=100, hidden_s=0, packet_interval_s=1, uplink_interval_s=1
    )
    return data


class PairIntegrationTests(unittest.TestCase):
    def test_cli_example_overrides_and_exactly_two_csvs(self):
        with (
            TemporaryDirectory() as temporary,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(temporary)
            config_path = root / "scenario.json"
            self.assertEqual(main(["--write-example", str(config_path)]), 0)
            data = json.loads(config_path.read_text(encoding="utf-8"))
            self.assertEqual(data["model_id"], COMM.MODEL_ID)
            data["timeline"] = scenario()["timeline"]
            config_path.write_text(json.dumps(data), encoding="utf-8")
            output = root / "run"
            self.assertEqual(
                main(
                    [
                        "--config",
                        str(config_path),
                        "--set",
                        "sband_bytes_per_s=3",
                        "--initial",
                        "sband_enabled=false",
                        "--output-dir",
                        str(output),
                    ]
                ),
                0,
            )
            self.assertEqual(
                {p.name for p in output.iterdir()},
                {"comm_normal.csv", "comm_fault.csv"},
            )
            with (output / "comm_normal.csv").open(
                encoding="utf-8-sig", newline=""
            ) as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 20)
            metadata = json.loads(rows[0]["reproduction_json"])
            self.assertEqual(metadata["scenario"]["parameters"]["sband_bytes_per_s"], 3)
            self.assertTrue(all(row["COMM.sband_enabled"] == "False" for row in rows))
            with (
                self.assertRaises(SystemExit),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                main(["--config", str(config_path), "--output-dir", str(output)])

    def test_module_entrypoint_and_removed_mode_rejection(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "input.json"
            config_path.write_text(json.dumps(scenario()), encoding="utf-8")
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "satellite_simulator.subsystems.comm_pair",
                    "--config",
                    str(config_path),
                    "--output-dir",
                    str(root / "pair"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(process.stdout)
            self.assertEqual(report["files"], ["comm_normal.csv", "comm_fault.csv"])
            self.assertEqual(report["steps_per_variant"], 20)
            removed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "satellite_simulator.subsystems.comm_pair",
                    "--mode",
                    "debug",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(removed.returncode, 0)
            self.assertIn("unrecognized arguments", removed.stderr)

    def test_full_initial_state_and_nested_command_decode(self):
        with TemporaryDirectory() as temporary:
            data = scenario()
            root = Path(temporary)
            run_pair(data, root / "original")
            with (root / "original/comm_normal.csv").open(
                encoding="utf-8-sig", newline=""
            ) as stream:
                state = json.loads(next(csv.DictReader(stream))["reproduction_json"])[
                    "initial_snapshot"
                ]["state"]
            state["reset_count"] = 8
            data["initial_state"] = state
            run_pair(data, root / "restored")
            with (root / "restored/comm_normal.csv").open(
                encoding="utf-8-sig", newline=""
            ) as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["CIM_RESET-COUNT"], "8")
            self.assertTrue(json.loads(row["uplinks_json"])["payload"])

    def test_injected_environment_checkpoint_identity_and_wrapper(self):
        data = scenario()
        duration = generate_timeline(data["timeline"])["duration_s"]
        config = pair_config(data, duration)
        provider = PairInputs(data, duration)
        with build_simulation(
            config,
            modules={"COMM": COMM()},
            input_provider=provider,
            environment_provider=provider,
        ) as sim:
            sim.step()
            saved = sim.snapshot()
            expected = json_value(sim.step())
            sim.restore(saved)
            self.assertEqual(json_value(sim.step()), expected)
            state = sim.snapshot().modules["COMM"].state
        summary = run_subsystem(
            "COMM", config, provider, module=COMM(), environment_provider=provider
        )
        self.assertEqual(summary.completed_steps, duration)
        changed = scenario()
        changed["input_rules"]["visible_s"] = 2
        with (
            build_simulation(
                config,
                modules={"COMM": COMM()},
                input_provider=provider,
                environment_provider=PairInputs(changed, duration),
            ) as sim,
            self.assertRaisesRegex(ValueError, "incompatible"),
        ):
            sim.restore(saved)
        with build_simulation(
            config,
            modules={"COMM": COMM()},
            input_provider=provider,
            environment_provider=provider,
            initial_states={"COMM": decode_state(json_value(state))},
        ) as sim:
            self.assertEqual(sim.snapshot().modules["COMM"].state, state)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                sim.restore(saved)

    def test_conflicting_environment_and_unknown_initial_owner_are_rejected(self):
        data = scenario()
        config = pair_config(data, 20)
        with self.assertRaisesRegex(ValueError, "either"):
            build_simulation(
                replace(
                    config,
                    environment_config=EnvironmentConfig(
                        solar_irradiance_w_m2=1,
                        parameter_sources={"solar_irradiance_w_m2": "synthetic"},
                    ),
                ),
                modules={"COMM": COMM()},
                environment_provider=PairInputs(data, 20),
            )
        with self.assertRaisesRegex(ValueError, "configured modules"):
            build_simulation(
                config, modules={"COMM": COMM()}, initial_states={"OBC": {}}
            )


if __name__ == "__main__":
    unittest.main()
