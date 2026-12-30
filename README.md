# Satellite System Simulator

A 1 Hz integration core for the **COMM, OBC, EPS and ADCS** models of the
STAR Centre satellite digital twin. The Python API includes COMM, OBC, and the
full EPS model (AOM/BMM generation and storage plus PCDM distribution, switching,
overcurrent protection and voltage-mode hysteresis). COMM also has a
paired-comparison CLI. The ADCS flight model and a unified full-system CLI remain
pending.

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
src/satellite_simulator/subsystems/   COMM, OBC, EPS (generation/storage + PCDM) and COMM paired runner
configs/                              Scenario and model configuration files
docs/                                 Interface standard (`interface-standard.md`, `comm.md`)
tests/                                Core, subsystem and joint integration tests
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
| `subsystems/eps.py` | `EPS`, `eps_config` (generation/storage) and `eps_full_config` (AOM/BMM + PCDM): five PV/MPPT channels, four cells, balancing, heating and exact 1 s power settlement. |
| `subsystems/pcdm.py` | `PcdmController`, `StandalonePcdmSupply`, `default_lumelite_rails`, `default_lumelite_mode_thresholds`: rail switching, power-cycling, OCP trip/retry, priority load shedding, M0–M3 voltage hysteresis and 35 legacy PCDM/PCM channels. |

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
`uhf_device_failure`, `sband_device_failure`, and `sband_overheat`) and the three
EPS faults (`pv_low_efficiency`, `bmm_reset` and `bmm_overheat`) and the two
PCDM distribution faults (`pcdm_rail_trip` and `pcdm_rail_brownout`).
`register_obc_faults`, `register_eps_faults`, and `register_pcdm_faults` in
`satellite_simulator.subsystems` populate a bare `FaultManager(seed)` idempotently. A subsystem must
call the matching hook and submit its effects; registration alone does not
change model behavior. Automatic recovery is supported; latch and reset-required
policies are rejected until implemented.

Export is disabled unless `OutputConfig.path` specifies a `.jsonl` file in an
existing directory. The `.metadata.json` sidecar does not count as a sample.
Existing output is protected unless `overwrite=True`. In-memory runs can
rewind to compatible checkpoints; file-backed runs reject a restore that
would rewind or append to an existing export.

## EPS generation and storage

This runnable example uses a synthetic 20 W payload, one eclipse second and
the notebook's Sun-pointing approximation. The model settles actual draws
against the same fault-adjusted generation used for the power plan.

```python
from datetime import UTC, datetime

from satellite_simulator.environment import EnvironmentState
from satellite_simulator.faults import EffectDomain, FaultSpec, Hook
from satellite_simulator.interfaces import LoadRequest
from satellite_simulator.simulator import (
    ScenarioConfig,
    SimulationConfig,
    build_simulation,
)
from satellite_simulator.subsystems import EPS, eps_config


class Geometry:
    metadata = {"source": "example", "eclipse_s": [2]}
    supported_fields = frozenset({"eclipse"})

    def sample(self, t_s, timestamp_utc):
        return EnvironmentState(t_s, timestamp_utc, eclipse=t_s == 2)


config = SimulationConfig(
    datetime(2024, 4, 22, tzinfo=UTC),
    5,
    {"EPS": eps_config({"bench": 12}, rail_source="synthetic example")},
    scenario_config=ScenarioConfig(
        payload_requests=(LoadRequest("PAYLOAD.camera", "PAYLOAD", "bench", 20, 10, 1),)
    ),
    fault_specs=(
        FaultSpec(
            "pv",
            "EPS",
            "PV",
            "pv_low_efficiency",
            EffectDomain.PHYSICAL,
            Hook.GENERATION,
            1,
            3,
            {"loweff": 0.2},
        ),
    ),
)
with build_simulation(
    config, modules={"EPS": EPS()}, environment_provider=Geometry()
) as sim:
    for _ in range(config.duration_s):
        step = sim.step()
        row = step.module_results["EPS"].telemetry
        print(
            step.context.t_s,
            step.power.generation_power_w,
            row["interval_mean_pack_current_a"],
            row["Batt_soc"],
        )
```

If the combined current requests on one protected rail trip its switch, all
grants on that rail are disabled in the same step. Other rails stay eligible.
Active PCDM branch telemetry reports the same step rail voltage granted during
power planning, keeping branch readings consistent with metered draws.

For integrated runs, add the cooperating models and use `eps_full_config(...)`
to enable the full PCDM distribution controller (rail switching, overcurrent
protection, timed retry, priority load shedding, M0–M3 voltage hysteresis, and
the 35 legacy `EPS_PCDM_*`/`EPS_PCM_*` telemetry channels) alongside AOM/BMM
generation and storage. `eps_config(...)` remains available for bench
generation-storage runs. The model accepts a real or replayed step-start
attitude. Set `notebook_pointing=False` to require it. See the
[EPS contract](docs/interface-standard.md#eps-generation-and-storage) and
[PCDM distribution contract](docs/interface-standard.md#eps-pcdm-distribution)
for initial conditions, units, fault timing, commands, sources and scope.

See the [interface standard](docs/interface-standard.md) for the model contract and the
[reference manifest](reference/README.md) for the immutable legacy sources.
