# Satellite System Simulator

A 1 Hz integration core for the **COMM, OBC, EPS and ADCS** models of the
STAR Centre satellite digital twin. The core, `COMM` (`subsystems/comm.py`), and
`OBC` (`subsystems/obc.py`) subsystem models are available as a Python API (with
a standalone paired-comparison CLI in `subsystems/comm_pair.py`). EPS and ADCS
flight models and a unified full-system CLI runner are not yet included.

## Getting started

Install [uv](https://docs.astral.sh/uv/); it provisions Python 3.11 or 3.12
and the locked dependencies:

```powershell
uv sync
uv run python -m unittest discover -s tests -v
uv run pyright
```

`pyright` reads its configuration from the `[tool.pyright]` section of
`pyproject.toml`; the current tree passes with zero errors.

## Layout

```text
src/satellite_simulator/              Integration core (importable package)
src/satellite_simulator/subsystems/   Flight subsystem models (`comm.py`, `comm_pair.py`, `obc.py`; EPS and ADCS pending)
configs/                              Scenario and model configuration files
docs/                                 Interface standard (`interface-standard.md`, `comm.md`)
tests/                                Core, subsystem and COMM-OBC integration tests
reference/                            Read-only legacy baseline
```

The integration tests supply four subsystem test doubles and exercise the
one-second clock, command routing, GNSS fault timing, power settlement and
telemetry export. These doubles do not represent satellite hardware.

## Core API

Modules live in `satellite_simulator` (for example,
`from satellite_simulator.simulator import build_simulation`).

| Module           | Purpose                                                                                                           |
| ---------------- | ----------------------------------------------------------------------------------------------------------------- |
| `interfaces.py`  | Lifecycle protocols, immutable public data, seeded random streams and validation.                                 |
| `environment.py` | Local TLE propagation, frame transforms, Sun and eclipse geometry, optional station geometry and IGRF.            |
| `faults.py`      | Registered hooks, half-open schedules, deterministic composition, and separate scheduled/applied/detected labels. |
| `telemetry.py`   | Merged records, opt-in JSONL with a metadata sidecar, and explicit legacy CSV conversion rules.                   |
| `simulator.py`      | Master clock, delayed routing, staged commits, power validation, `EnvironmentProvider` and checkpoints.          |
| `subsystems/comm.py` | 1 Hz COMM model (`COMM`): CIM, UHF/S-band delivery/power/thermal behavior and 25 legacy CIM channels.           |
| `subsystems/comm_pair.py` | Paired normal/fault COMM standalone runner and CLI (`run_pair`).                                           |
| `subsystems/obc.py` | 1 Hz OBC model (`ObcModel`): redundant MCU, local clock/sync, command scheduling, HK packaging, GNSS and faults.  |

Supply model instances and matching `ModuleConfig` entries to
`build_simulation(config, modules=...)`. With no EPS, pass
`supply=IdealPowerSupply(rail_voltages_v)` for an explicitly configured bench
supply. `Simulation.step()` returns the latest record and advances one second;
use `run_all` for the whole configured duration or `run_subsystem` with an
`InputProvider` for standalone runs. Use `Simulation` as a context manager
when writing output.

`EnvironmentConfig()` is an unsupported-data stub. For an orbit, configure a
local TLE, Earth radius, optional eclipse margin, and their provenance. The
physical model uses SGP4 and Astropy's offline frame transforms with a local
IERS Bulletin B table (bundled by default). It uses point-source eclipses and
supports one station with a geodetic elevation mask. Magnetic field requires
an explicit local IGRF coefficient file; irradiance is an optional configured
uneclipsed value. The core records model versions and data checksums. No
environment model fetches data while running.

The built-in fault registry (`default_fault_manager`) defines all six OBC/GNSS
faults (`gnss_lock_loss`, `gnss_antenna_failure`, `gnss_receiver_failure`,
`obc_dsp_failure`, `obc_no_response`, and `obc_command_drop`) alongside all six
COMM faults (`cim_no_response`, `cim_reset`, `uhf_link_down`,
`uhf_device_failure`, `sband_device_failure`, and `sband_overheat`).
`register_obc_faults` in `satellite_simulator.subsystems.obc` remains available
as an idempotent helper for populating a bare `FaultManager(seed)` instance. A
subsystem must
call the matching hook and submit its effects; registration alone does not
change model behavior. Automatic recovery is supported; latch and reset-required
policies are rejected until implemented.

Export is disabled unless `OutputConfig.path` specifies a `.jsonl` file in an
existing directory. The `.metadata.json` sidecar does not count as a sample.
Existing output is protected unless `overwrite=True`. In-memory runs can
rewind to compatible checkpoints; file-backed runs reject a restore that
would rewind or append to an existing export.

See the [interface standard](docs/interface-standard.md) for the model contract and the
[reference manifest](reference/README.md) for the immutable legacy sources.
