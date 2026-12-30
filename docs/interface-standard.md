# Interface standard

Version **1.1**. This document defines the target interface for the integration
core, with explicit model injection, port routing, and the EPS settlement input.
See the [README](../README.md) for what is available today; a requirement in
this document does not establish hardware fidelity.

## Ownership and time

The simulator owns the run ID, UTC clock and step index. Environment owns orbit,
Sun, eclipse, magnetic field and station geometry. OBC owns device time and
GNSS measurements; COMM owns radio state and message delivery outcomes; ADCS
owns attitude truth, estimates and actuation; EPS owns generation, storage and
distribution. FaultManager schedules faults without mutating device state.
TelemetryWriter merges and exports; subsystems never write files. Payloads are
scenario inputs, not a fifth subsystem.

The main step is exactly one second. Step `k` samples state `x_k` at
`start_utc + k seconds` and advances `[k, k+1)` to `x_(k+1)`. A duration of `N`
seconds yields `N` records, not an extra row for the final state. Averages over
that second use `interval_mean_*` fields. Control, magnetic torquer decisions,
fault checks and protection checks run every second; physical delays and pulse
widths remain configuration values in seconds. Internal integration substeps
must total one second and must not repeat output or energy accounting. Device
clocks, GNSS time and ground receipt time never drive the master clock.

Use SI units except where a field specifies otherwise (Ah, degrees Celsius or
rpm). Power at a load is nonnegative; signed battery current/power is positive
for discharge. SoC is a fraction in `[0, 1]`. Use `float64` vectors of shape
`(3,)`, named TEME/GCRF/ITRF positions and velocities, and `xyzw` unit
quaternions whose rotation is `R(q) = (w² - vᵀv)I + 2vvᵀ - 2w[v]×` from GCRF to
body. Tolerance for normalization must be declared by the model. The Boolean
`True` means enabled; active-low legacy fields are inverted at export.

Messages identify their source, sample second, availability second, validity
and quality (`VALID`, `DEGRADED`, `STALE`, `INVALID`, `UNSUPPORTED`). Consumers
check age and validity. Unsupported fields are `None`, not fabricated zeros.
Stale measurements retain their original sample time. Bad configuration,
unregistered faults, invalid shapes or power violations are errors. Device
failure or loss of power is simulated state, not a program exception.

## Shared lifecycle and power

| API                                           | Contract                                                                                                                 |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `initialize(config, rng, initial_state=None)` | Validate the model configuration and publish a t=0 snapshot without running the loop.                                    |
| `get_state()`                                 | Return the committed snapshot only, including public ports, schema version and random state.                             |
| `estimate_power(context, inputs, faults)`     | Pure budget calculation; no state advance, random draws or fault-entry side effects.                                     |
| `step(context, inputs, faults)`               | Compute one `StepResult` and stage the next state and random state.                                                      |
| `commit(result)`                              | Commit the exact staged result once, after system validation. No model evaluation or randomness at commit.               |
| `reset(initial_state=None)`                   | Restore the initial state and random streams or a supplied snapshot. Hardware resets go through the model, not this API. |

`ModuleConfig` includes a model ID, schema version, parameters and their
provenance (source, variable and unit), initial conditions, noise configuration
and declared power ports. Set `telemetry_units` to declare the unit of each
field for schema validation and export metadata. Each model gets separate initial, measurement and
disturbance random streams derived from the run seed and stable module ID.
Faults use independent streams. `ModuleInputs` carries commands, current power
grants and routed previous ports. `StepResult` carries the observation and its
quality, the next state and ports, actual draws, events and fault effects.
Commands have unique IDs, issue/execute/optional expiry times and a target;
duplicate execution is forbidden and rejected commands produce events. Health
reports carry responsiveness, operating state, heartbeat and cumulative reset
count. Missing responsiveness is not a successful heartbeat.

`LoadRequest`, `PowerGrant` and `PowerDraw` are measured at the PCDM output.
A request identifies its unique load, owner, rail, minimum voltage, priority
and power budget. A grant identifies the same load and rail, enabled state,
voltage, limit and reason. Each request is accounted for by one actual interval
draw (zero if unused); the draw cannot exceed its budget or grant and its
current must agree with the granted voltage. Missing grants are errors.
Load-side DC/DC losses belong to that load; upstream losses and EPS internal
loads are each counted once by EPS. Use `PAYLOAD.*` for scenario loads.

EPS `resolve_power(context, attitude_truth_at_k, requests, commands,
subsystem_health, faults)` produces a `PowerGrantSet` for the current second
without committing state or advancing a random stream. EPS settlement receives
that same plan, load requests and actual draws in `EpsInputs`; it does not
recompute fault-adjusted generation or apply a multiplier twice. Peaks that
trip protection inside a second need explicit internal modeling. Protection
computed from one-second averages acts at the next step boundary.

## Subsystem responsibilities

| Model    | Responsibilities                                                                                                                                                                                                                                                                                                                                                                                                                               |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **COMM** | CIM, UHF and S-band electrical states, power, temperature, frame/packet outcome and health. Logical messages can retain size, remaining bytes and receipt status when a configured model needs them. Use simplified link outcomes; do not model RF data transport or ACK handshakes. Link and radio faults affect delivery, not only exported telemetry.                                                                                       |
| **OBC**  | MCU selection, local clock, watchdog/reset counts, task/command scheduling, health, telemetry packaging, GNSS and antenna power. Navigation carries UTC/GPS time, GPS week and TOW in milliseconds, position and velocity validity, lock and explicit frame. An invalid receiver may publish invalid or stale navigation, but must not pass through truth.                                                                                     |
| **EPS**  | Array geometry and PV/MPPT, battery cells, balancing and thermal state; PCDM rails, switching, timing and protection. Run the ledger `PV + battery discharge = delivered load + EPS internal + losses + battery charge`; keep degradation, efficiency and power accounting physically consistent. Distinguish initial cell state from interval quantities.                                                                                     |
| **ADCS** | Sample sensors, estimate, compute control, apply actuators, propagate. Measurements (gyro, magnetometer, Sun) each carry their own validity; sensor faults feed estimation. Distinguish wheel torque from speed setpoint and command from actual wheel/magnetic response. Propagate actual response and disturbances through sunlight, eclipse and loss of power. Publish attitude truth only to EPS; estimates, not truth, feed flight logic. |

Hardware values and thresholds require a recorded source. Do not resolve
conflicting thresholds, units, frames, or field names by guessing. An ADCS
model must declare its scope through `model_id`; do not describe a reduced
controller as full dynamics or a complete estimation loop. The 60-second
thermal coefficients, charge conversion, random-walk scales, and fault sample
counts are dimensioned for a 60-second step; derive their one-second forms
dimensionally rather than dividing by 60.

## EPS generation and storage

The `EPS` class implements `eps.generation-storage.reference-1hz.v1`. Use
`eps_config(rail_voltages_v, rail_source=..., initial_conditions=...)` and
inject the instance under `"EPS"`. The [README example](../README.md#eps-generation-and-storage)
uses the same scheduler as integrated runs. The model requires `eclipse`.
Step-start attitude truth takes precedence and requires `sun_direction_gcrf_unit`.
The passive rotation above gives body Sun Z. The notebook FSSNZ gate accepts
the negative Z direction within 60 degrees and uses its absolute projection.
Without attitude, `notebook_pointing=True` uses the nominal equal X/Y pointing
errors (0 to 0.99 degrees in 0.01-degree increments per legacy minute).
Set it to `False` to require attitude. Eclipse always yields zero generation.

The model uses the following zero-based cells in `reference/system_simulator/`.
The numerical ranges represent an uncalibrated simulation profile.

| Source | Model behavior |
| --- | --- |
| `FullSatDataGeneration.ipynb` cells 6, 8, 9 | Five channels use four 4s4p groups and one 4s3p group. Temperature pairs 1–2 through 9–10 adjust Vmp, Imp, Voc and Isc. Sensors 11 and 12 remain reports. MPPT efficiency is 0.98. The 1.7 voltage multiplier belongs only to reported PV and unregulated voltage. |
| Cells 1, 2, 8, 9 and `FaultGenerator.ipynb` cell 1 | Four series cells of 6800 mAh each. SoC knots 0, 0.20, 0.85, 1 map to 2500, 3450, 3900, 4150 mV. A spread of 50 mV starts balancing and below 20 mV ends it. Re-evaluate the lowest cell each second and draw 50–100 mA on eligible higher cells. |
| Cell 9 and `DataLabel.csv` rows 123–176, 195–223 and 226 | All 84 AOM/BMM names and the base generator's selected ranges. The two MCU reports use PARAM_3/4. `FullSatDataGenerationNoReset.ipynb` cell 8 references blank PARAM_2 entries for both. The normal ranges are 25–30 and 26–31 LTU for BMM and AOM respectively. |

`initial_conditions` accepts `batt_soc` (one fraction or four, default 0.90),
`Cell_Temp` (10 °C), `AOM_SP_T_Now` (0 °C) and `isHeat` (false). A complete
initial snapshot state carries the indexed measurement and disturbance seeds.
The thermal model retains the notebook's shared cell temperature and four
noisy reports. Heating switches on at 0 °C and off at 12 °C. Per elapsed
minute, the heater adds 0.4 °C, low-current cooling removes 0.35 °C, and
the array gains 4 °C or loses 5 °C within [−15, 55] °C. Current above 100 mA
contributes 0.0025 °C per excess mAh. PCB random walk increments scale by
`1/sqrt(60)`. Parasitic currents are sampled per legacy minute and integrated
each second. The original mV × mA products convert to watts by dividing by
1,000,000. As in COMM, buck percentages 88–95 are divided by 100 before use.

The rail map is an explicit ideal test boundary for PCDM output. Each request
must name a configured rail. Minimum voltages apply per request. The model
withholds the entire external budget during BMM shutdown or when enabled
requests exceed available PV plus the weakest cell's discharge budget after
board loads. PCDM scheduling, switching, priority selection and protection
belong to the distribution model. EPS emits `command_rejected` for unsupported
commands and publishes `health`, `telemetry` and `supply_status` at `k+1`.

The plan's `generation_power_w` is available post-MPPT power after the PV hook.
The step uses metered draws plus AOM and BMM loads exactly once. From cell 9,
`Pout = Total_Power / eff_discharge` (85–91 percent), and `eff_charge` enters
the full-pack PV reporting calculation. Cell headroom limits charging and any
surplus is curtailed. `interval_mean_pv_power_w` measures harvested power before
MPPT. `interval_mean_pack_power_w` equals pack voltage times terminal current.
`interval_mean_battery_power_w` adds balancing and cell parasitics to terminal
power and is checked against the actual capacity change at starting voltage.
The ledger includes these cell losses, MPPT loss and the delivery loss in
`interval_mean_losses_w`. Board power already includes its buck conversion.
`Batt_soc`, voltage and cell capacities describe the step start. In the legacy
`EPS_BMM_Cell_*_I(DoNotUse)` fields, I means remaining mAh. These fields and
the fault labels stay out of the flight telemetry port. MCU and PCB values use
legacy temperature units (LTU). Missing station visibility is unsupported.

### EPS fault hooks

`default_fault_manager` includes the three physical definitions below.
`register_eps_faults` from `satellite_simulator.subsystems` also populates a
bare manager. Pass `target_module="EPS"`, the component and hook below, and
integer seconds to `FaultSpec`. Cases 10 and 22 use the numbering from both
fault notebooks. Both versions of case 10 own the same BMM action field and
cannot overlap. Either can run with case 22. All use AUTO recovery.

| Fault type | Component and hook | Source and effect |
| --- | --- | --- |
| `pv_low_efficiency` | `PV`, `generation` | Both fault notebooks, cells 1 and 22 (`NoSolarPower`). Multiply generation once by `loweff` in [0, 1], default 0.2 from the NoReset function. Set 0 to reproduce the cell 30 callers' floored draw. Projection ≤0.5 gives zero. `PV_LowEfficiency` reports a changed generation payload, so eclipse is unapplied. Capacity continues from the degraded state. |
| `bmm_reset` | `BMM`, `component_state` | `FaultGenerator.ipynb` cell 10. Increment the MCU count once on entry and restart session uptime at a seeded 0–5 s. `BMM_Reset` spans the episode. Only the entry pulse changes the hook. |
| `bmm_overheat` | `BMM`, `component_state` | `FaultGeneratorNoReset.ipynb` cell 10. Ramp to 80–85 LTU over 25–30% of the duration, hold for 15–20%, then freeze session uptime and report the shutdown voltage/current ranges. While off, isolate the pack, suspend the heater and deny external grants. The last active sample increments the reset count and restarts the session at zero. A one-second pulse combines heating and restart. |

Neither BMM fault takes parameters. The overheat ramp lasts at least one
second. `BMM_OverHeat` follows the above-80 warning and the hold/off phases.
Only a measured MCU temperature strictly above 80 LTU records thermal detection.
The low shutdown ADC reports have degraded quality and are separate from the
actual rail grants and pack current. The NoReset generator mentions BMM
overcurrent in a comment only. It supplies no such fault handler or schedule.

## EPS PCDM distribution

Use `eps_full_config(...)` (`model_id="eps.full.reference-1hz.v1"`) to pair the
AOM/BMM generation-storage model with `PcdmController`
(`src/satellite_simulator/subsystems/pcdm.py`). `eps_config(...)`
(`eps.generation-storage.reference-1hz.v1`) remains available for isolated
generation-storage tests with an ideal rail boundary.

`default_lumelite_rails()` provides the reference regulated rails (`12V-OBC`,
`12V-CIM`, `12V-UHF`, `12V-SBAND`, `12V-ADCS`, `12V-THR`, `5V-TK`, plus
optional `12V-PAYL` with a 2.0 A OCP limit and `5V-PAYL` with a 3.0 A OCP
limit). Rail voltages trace to `DataLabel.csv` rows 108–122 and payload OCP
limits trace to `EPS_parameters_202410091538.csv`. `default_lumelite_mode_thresholds()`
models the flight M1/M2/M3 pack-voltage hysteresis thresholds (14.4/15.4 V,
14.0/14.8 V, 13.6/14.2 V). Default `pwr_fault_retry_period_s` is 300 s
(`EPS_PCDM_PWR-FLT-RETRY-PERIOD = 300000 ms`).

During `resolve_power`, PCDM computes its own 3.3 V / 3.3 V MCU load
(`DataLabel.csv` rows 191–194, 88–95% buck efficiency) once, adds it to EPS
internal consumption, applies active `Hook.POWER_SUPPLY` faults on `"PCDM"`,
previews due commands (`set_rail_switch`, `power_cycle_rail`,
`clear_rail_fault`, `select_mcu`, `set_pcdm_mode`), and grants requests in
deterministic `(priority, load_id)` order. Requests exceeding the available
energy budget are shed (`load_shed`); requests exceeding a rail's configured
`current_limit_a` trip only that rail (`overcurrent_trip`), increment its fault
counter, and start the retry countdown.

A trip revokes all earlier grants on that rail in the current allocation pass.
The controller returns their reserved power to the budget for subsequent
requests on other rails. Each affected load counts once as shed. The fault
counter increments once per tripping rail, irrespective of the number of loads.

During `step`, PCDM exports all 33 legacy `EPS_PCDM_*` and 2 `EPS_PCM_*`
channels alongside structured SI telemetry (`pcdm_internal_power_w`,
`pcdm_delivered_power_w`, `pcdm_unreg_voltage_v`, `pcdm_unreg_current_a`,
`pcdm_op_mode`, `pcdm_active_rail_count`, `pcdm_shed_load_count`,
`pcdm_ocp_trip_count`, `pcdm_rail_enabled_count`, `pcdm_rail_fault_total`).
`EPS_PCDM_TK-ENABLE` follows the canonical boolean convention (`True` means
enabled). Active branch telemetry (`EPS_PCDM_V-PS-*`, `EPS_PCDM_I-PS-*`) reports
the same step rail voltage granted during `resolve_power`, keeping PCDM branch
readings consistent with metered load draws. On a commanded rail power cycle,
EPS publishes `power_cycle_events` at `k+1`.

`register_pcdm_faults` registers the two physical distribution faults on
module `"EPS"`, component `"PCDM"`, `Hook.POWER_SUPPLY` (and is called by
`default_fault_manager`):

| Fault type | Parameters | Effect |
| --- | --- | --- |
| `pcdm_rail_trip` | `rail_id` (str) | Forces the named rail off (`reason="pcdm_fault_trip"`) for the episode. |
| `pcdm_rail_brownout` | `rail_id` (str), `voltage_v` (float >= 0) | Overrides the named rail's output voltage, triggering `undervoltage` shedding when below a load's minimum operating voltage. |

`StandalonePcdmSupply` wraps `PcdmController` as a `PowerSupply` for isolated
PCDM testing without running AOM/BMM. Low-level UART/ACK handshakes are
deliberately not modeled; subsystem health and rail resets flow through public
`HealthReport`, commands, and `power_cycle_events` ports.

## Environment and scheduler

`Environment.sample(t_s, timestamp_utc)` returns one immutable sample with
TEME/GCRF/ITRF position and velocity in metres and metres per second, the
satellite-to-Sun unit vector in GCRF, magnetic field in GCRF in tesla, eclipse,
station ID/visibility/range/elevation and configured solar irradiance. Use a
single orbit state and time-dependent velocity transformations. Environment
data are local and versioned; normal runs never fetch them. A model must
declare the environment fields it requires. A geometry-only or test
configuration must mark absent fields unsupported.

1. Initialize models, environment, faults and initial ports at second zero.
2. Freeze committed snapshots; sample the environment once and begin the fault frame.
3. Build inputs from routed committed ports and scenario events. Budget in module
   order and add any explicit payload requests.
4. Resolve power from current inputs and the **step-start** ADCS truth. A stand-in
   supply is explicit when EPS is absent.
5. Execute COMM, OBC, ADCS (whichever are configured), against the same snapshot
   and this second's grants; meter payload draw.
6. Execute EPS last, with the other loads' actual draws.
7. Validate times, output and power for all results before committing and
   publishing next ports.
8. Record fault truth and merged output, then advance the master index.

Business ports are routed explicitly (see `PORT_ROUTES`). Messages produced
at `k` become available at `k+1`, regardless of their original sample time. A COMM
command decoded at `k` is visible to OBC at `k+1`; an OBC dispatch then reaches
its target at `k+2`. Commands by target are filtered at the boundary. The
current environment and power grants are the only same-step shared inputs
apart from the dedicated EPS settlement. ADCS truth is an EPS-only input.
Standalone mode uses the same class and scheduler with an `InputProvider`
supplying scenario or replay inputs and a supply when applicable. It does
not copy subsystem algorithms. Checkpoints must validate model and schema
compatibility and must not duplicate output.

## Faults and telemetry

Faults are registered with an owner, supported components, hook, domain,
parameter validation, composition and supported recovery. A `FaultSpec`
activates on `[start_s, start_s + duration_s)` on the master clock. Hooks are
`component_state`, `command`, `sensor_output`, `actuator_input`, `generation`,
`power_supply`, `link` and `telemetry`. Apply effects only in the owning model
or exporter; telemetry faults cannot change truth or master indices. Physical
faults change the modeled behavior. Compose compatible effects in ascending
`(priority, fault_id)` order; reject incompatible overlaps before running.
`AUTO` removes the external change without rewinding accumulated physical
state. `RESET_REQUIRED` and `LATCHED` need explicit model support.

The starter registry (`default_fault_manager`) defines all six OBC/GNSS
definitions (`gnss_lock_loss` on `OBC.GNSS`, `gnss_antenna_failure` on
`OBC.GNSS.ANT`, `gnss_receiver_failure` on `OBC.GNSS`, `obc_dsp_failure` and
`obc_no_response` on `OBC.MCU`, and `obc_command_drop` on `OBC.SCHEDULER`)
alongside all six COMM definitions (`cim_no_response` on `COMM.CIM`,
`cim_reset` on `COMM.CIM`, `uhf_link_down` on `COMM.UHF`,
`uhf_device_failure` on `COMM.UHF`, `sband_device_failure` on `COMM.SBAND`, and
`sband_overheat` on `COMM.SBAND_PAB`/`COMM.SBAND_BB`) and the three [EPS fault hooks](#eps-fault-hooks) plus the two
[PCDM distribution faults](#eps-pcdm-distribution). The idempotent helpers
`register_obc_faults`, `register_eps_faults`, and `register_pcdm_faults` can
populate a bare `FaultManager(seed)`. The owner calls
`FaultManager.apply`, uses the returned payload in its model and includes the
returned effects in `StepResult`. Custom handlers return a patch for declared
fields only. Bump their definition version when changing behavior; checkpoints
include the registry's versioned metadata.

Every row contains the master indices and interval, module-prefixed telemetry
and quality, public message timing/validity, and separate fault truth and events.
`fault.<type>` indicates that a scheduled injection changed its declared
payload. Scheduled, applied and detected IDs are distinct; a missed hook or
unaffected payload is not labeled as applied. Detection comes from model
logic, not from the scheduler. Debug truth does not enter flight telemetry.

Output is off by default. An explicit path enables streaming output with
schema, time/coordinate conventions, seed, model/data provenance and fault
plan metadata. A legacy CSV may only use an explicit adapter declaring each
source, field name, unit conversion, frame transform or active-low mapping.
Never infer seconds versus milliseconds or a coordinate frame from a value
or a legacy heading; legacy device time must not overwrite the master index.

Acceptance includes import safety; exact step counts; seeded repeatability,
standalone replay and checkpoint consistency; shape, unit and reference-frame
checks; fault boundaries and ordering; fault effects on lock, actuation,
generation and supply; conservation and grant limits; and no cross-module
private state access.

## Baseline provenance

The immutable [`reference`](../reference/README.md) contains the original
60-second system simulator notebooks and `satsim` port, the ADCS sources and
the parameter table `DataLabel.csv`. The repository records no source for that
table, so it must not be used as flight configuration until one is recorded.
The manifest records checksums and line counts. Use the reference for
migration, not as a runtime dependency of the new core.
