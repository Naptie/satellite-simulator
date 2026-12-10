# COMM model and reference comparison

`from satellite_simulator.subsystems import COMM` exposes the single model
`comm.reference-1hz.v2` through `COMM.MODEL_ID`. It supplies all 25 CIM fields,
the five notebook faults including both S-band thermal targets, and
reference-based electrical/thermal behavior at 1 Hz.

The subsystem source has two COMM files: `comm.py` contains the complete model,
including its local `ReferenceProfile` calculation helper; `comm_pair.py`
provides scenario configuration, input decoding, paired execution and the CLI.

COMM implements initialize/get_state/estimate_power/step/commit/reset, uses only
public core types and routed ports, and writes no files itself. `step` stages
state; only the exact staged result can be committed once. A lifecycle reset
restores snapshots/RNG and does not simulate a hardware reset. Runtime code does
not import, read or modify `reference/`. OBC/EPS/ADCS flight models remain outside
this COMM implementation. COMM does not simulate RF waveforms or ACKs.

## Default two-CSV workflow

Choose a new output directory explicitly:

```powershell
uv run python -m satellite_simulator.subsystems.comm_pair --output-dir PATH
```

Only `comm_normal.csv` and `comm_fault.csv` are created, using UTF-8 BOM, stable
headers, and one row per second. Existing directories/results are rejected.
Each run is initialized once; segment boundaries never reset model state.
Rows are written incrementally. Interrupted runs can leave partial files;
rerunning requires a new directory and never overwrites those files.

Export an editable configuration, then run it:

```powershell
uv run python -m satellite_simulator.subsystems.comm_pair --write-example FILE.json
uv run python -m satellite_simulator.subsystems.comm_pair --config FILE.json --output-dir PATH
uv run python -m satellite_simulator.subsystems.comm_pair --config FILE.json --set sband_bytes_per_s=500 --initial uhf_enabled=true --output-dir PATH
```

The public `run_pair(scenario, output_dir)` API returns coverage statistics.
`validation_complete` requires every planned episode to be applied, observable,
recovered, and, for each thermal branch, to trigger protection; truncated plans
cannot pass. Scheduled counts alone do not establish successful injection.
The CLI prints the report without creating additional files. A successful
exploratory export can have `validation_complete=false`; inspect that field.

The same frozen scenario, initial snapshot, contact, grants, command/packet inputs
and model seed are used for both variants. Only the fault plan differs. The
normal CSV retains the comparison segment plan but actual scheduled/applied IDs
are empty. Indexed random sampling prevents skipped fault branches from shifting
subsequent nominal electrical samples. Seeds are separated for timeline, external
traffic, initial counters, measurements and fault electrical values.

## Configuration and time axis

The example JSON includes parameters/provenance, initial conditions, supply
settings, timeline and external input rules. Every top-level model parameter has
an exact-unit `ParameterSource`. The nested `reference_profile` contains sourced
channel ranges and named settings; all are editable and validated. Changes remain
uncalibrated until supported independently. Supply limits, link byte rates,
contact and traffic in the example are explicitly synthetic bench settings.

`timeline` supports:

| Key | Meaning |
| --- | --- |
| `seed` | Independent integer seed for order and durations |
| `cycles` | Positive count of full six-case rounds |
| `cases` | Optional distinct `[fault_type, target]` pairs from the six supported cases; a subset requires `require_full_coverage=false` and cannot pass full validation |
| `normal_duration_s` | Inclusive integer-second `[minimum, maximum]` range |
| `fault_duration_s` | Inclusive integer-second range |
| `final_normal_duration_s` | Inclusive integer-second final no-injection range |
| `selection` | `shuffle_each_round` only; each round covers all six cases |
| `require_full_coverage` | Reject truncation of any episode or final recovery interval when true |
| `duration_limit_s` | Optional cap; with full coverage disabled, report truncated segments and incomplete cases explicitly |

The initial example uses 60-150 minute no-injection segments, 50-90 minute fault
segments and a 50-60 minute tail, converted to seconds from
`reference/adcs/DataGeneration_Test.py:120-141`. One round covers six cases.
These uniform duration distributions are synthetic scenarios, not estimated
satellite failure rates. Use smaller ranges for development, but heating from
23 to above 55 LTU at 1.875/60 LTU/s requires more than 1024 powered seconds.

`input_rules` independently specifies seed, station ID, visible/hidden cycle
lengths, packet interval/size range and uplink interval. Zero traffic intervals
turn off that stream. Contact may remain continuously visible (`hidden_s=0`).
Alternatively provide `steps`, one row per timeline second, using the replay
fields `visible`, `station_id`, `packets`, `commands`, `grants`,
`packets_valid`, `packet_sample_t_s`. Steps and grants are identical in both runs.

Radio permissions can be overridden through `initial_conditions`. To set all
counters, queued packets or thermal states, provide a complete `initial_state`:
copy `initial_snapshot.state` from the first CSV row's `reproduction_json`, then
edit it. Packet/Command objects are decoded from JSON. This sets time zero;
mid-run replay uses a complete system checkpoint. A reference state contains
independent FreeRTOS time, thermal residuals, held observations, sampling seeds
and byte counters. For a preloaded queue, set accepted/sent/dropped byte totals
consistently with remaining bytes. No artificial boot delay is introduced.

## Source decisions and 1 Hz adaptation

The reproduction sources are:

- `FullSatDataGeneration.ipynb`, cells 8 and 9: initial clock offsets, channel
  ranges selected from DataLabel, pass controls, temperature and load equations.
- `DataLabel.csv`, rows 83-107: the 25 CIM field names and numeric ranges.
- `FaultGenerator.ipynb`, cells 6, 7, 8, 9 and 25: device failure, heating,
  reset and no-response behavior. This notebook takes precedence over the
  packaged `reference/satsim` transcription.

The reference's MSP voltage/current comments explicitly use mV/mA and its power
arithmetic uses those scales. Export preserves these model units and power
converts products to W using 1e-6. This is an electrical simulation convention,
not an independently calibrated ADC conversion. Legacy temperature remains
`LTU` (legacy temperature unit); 50/55 are retained without claiming calibrated
hardware degrees Celsius. Metadata records measurement sites, mappings, units
and provenance. `CIM_CPU_Temp` is the CPU site, not average CIM temperature.

Electrical channels are sampled by channel and one-second index from the copied
ranges. The legacy first-row clock offsets are retained (random initial offset
plus the old 60-second increment), then advance by one second per powered
interval. FreeRTOS and session times have independent initial offsets. SI uptime
also remains available as the model's internal powered duration.

CIM power keeps the original MSP, FPGA, CM1/CM2 and miscellaneous-current terms;
it does not sum every voltage channel into another load. In particular the
notebook's additional miscellaneous FPGA term is preserved, not silently
reinterpreted as an independently verified circuit. UHF keeps the AX100 buck
factor. S-band keeps both legacy line-loss factors and integer truncations.
Configured idle/active power values are conservative request ceilings in v2;
actual draw comes from channel equations. These ceilings must cover the intended
scenario, including high held-mode loads. A grant insufficient for the modeled
mode produces zero actual draw. Every draw satisfies P=VI at the real granted
PCDM voltage and stays within its request/grant. EPS-owned voltage is never
rewritten by COMM faults.

Thermal increments are integrated at 1 Hz. Heating is 1.875 LTU per old 60-second
sample, hence 0.03125 LTU/s. The original rounded uniform cooling decrement is
sampled independently per old interval and spread over its 60 seconds. Outside
injection, temperatures approach the pass target (23 plus rounded U[0,1], capped
at 27) or floor 20, with bounded one-second changes. Initial heating toward the
pass target is limited by the reference's one-unit pass increment per old
interval. Residual heat continues cooling after injection; it is never replaced
instantaneously by an unrelated precomputed healthy row. This continuity and the
new time-addressed RNG mean v2 is a documented 1 Hz adaptation, not byte-for-byte
reproduction of the old 60-second global random stream. This profile is the
only thermal law; separate exponential thermal-node parameters are rejected.

## Fault behavior

All episodes use half-open `[start_s, end_s)` intervals and AUTO external removal.
V2 accepts one injection at a time; no implicit mixed-fault precedence is used.

| Registered fault | Component/hook | Reference behavior and online effect |
| --- | --- | --- |
| `cim_no_response` | `CIM`, `component_state` | Freeze all 25 reports at the first injected sample; preserve its sample time and mark STALE. Internal time/thermal state continue, heartbeat stops, both links stop. Held pass mode determines the reference loads; when contact disagrees, cell 25's high/low EPS-current rule is retained as demand at the granted voltage. |
| `cim_reset` | `CIM`, `component_state` | One entry pulse increments reset count and sets session time to a seeded integer 0-5 s, then continues. Total time and FreeRTOS continue. Queue, radio permissions and deduplication history survive; no boot hold is invented. |
| `uhf_device_failure` | `UHF`, `component_state` | Freeze AX100 current/voltage at the first injected sample with STALE quality; block UHF uplink/downlink. S-band remains independently usable. |
| `sband_device_failure` | `SBAND`, `component_state` | Freeze SXCVR readings with STALE quality; block S-band delivery while UHF remains usable. |
| `sband_overheat` | `SBAND_PAB` or `SBAND_BB`, `component_state` | Accumulate heat in the chosen node. Warning label uses >=50; protection uses >55. Both targets are separate coverage cases. |

Device failure low EPS observations are seeded once per episode from the original
0-80 mV and 0-15 mA ranges. They are exposed separately from the frozen load-side
ADC and the actual granted rail. Their product supplies an explicitly modeled
small equivalent failed-load power; actual input current is that power divided
by granted voltage. Protection substitutes the same low values into SXCVR as the
notebook does. This separation avoids treating two inconsistent legacy
measurement locations as one physical voltage/current pair.

The original `offcount` sequence shuts down S-band for three old samples (180 s)
starting at the first >55 crossing, once per episode. It then permits operation
again even while still hot: `isreset` is never set in the notebook, so no cooling
branch or 50/55 hysteresis is invented. If the injection ends sooner, its imposed
shutdown ends with it, matching the original modified index range; thermal
residuals remain. The old low-active controls report pass permissions, not actual
protection power; protection does not flip those controls.

`uhf_link_down` remains a separate link-only fault. It does not emulate a failed
radio's electrical behavior. Reference-compatible `reset_cim` and observed
power-restoration resets use the same queue-preserving semantics as the reset
fault.

Labels follow legacy scenario meaning; thermal warning can remain true during
post-injection cooling. Scheduled/applied/detected IDs are separate. Detection is
currently explicit for a thermal threshold observation; other scheduled IDs are
not automatically claimed as detected. `fault_recovered` events require injection
removal and usable supply/permission, plus below-warning temperature for heat.
These events describe this model's recovery criterion, not a hardware watchdog.
Only episodes with a reported applied effect can emit a recovery event. Minimum
rail voltages and power limits apply to fault activation/recovery as well as
delivery; a scheduled fault on an already unavailable device is not evidence
of a successful injection. Radio commands are processed before the current
interval's radio/thermal fault evaluation.

## Columns, ports and accounting

The two CSVs have identical headers and master times. Each contains:

- Pair/variant IDs, UTC, integer second, interval boundaries and comparison plan.
- Full expanded per-second external inputs and grants as JSON cells.
- All 25 original CIM names in DataLabel order, with quality, sample time and age
  for each. Frozen reports never acquire a fresh sample timestamp.
- Existing COMM telemetry, actual PCDM voltage/current/power, radio/health state,
  queue remaining bytes, thermal state/protection, and cumulative accepted,
  sent, rejected and dropped bytes.
- Five legacy labels, scheduled/applied/detected IDs, full receipt and decoded
  uplink port objects, fault effects and events as JSON cells.
- First-row-only reproduction JSON containing the complete effective scenario,
  actual initial snapshot, expanded plan, parameter sources and field units/sites.
  The config hash is an index, not a substitute for this content.

`COMM.TELEMETRY_UNITS` declares the entire v2 telemetry schema. The core
validates each step against it. Reference thermal state is an interval-end value;
legacy thermal report is its integer truncation. The rest of the existing timing
contract is preserved: queue is after interval processing, power is the interval
mean, counters are boundary observations, and produced ports arrive at k+1.
An unresponsive telemetry port retains the held sample time and invalid/stale
quality. The modern simulator observations still expose actual current state.
UHF temperature remains None/UNSUPPORTED.

For every row, the paired exporter checks:
`accepted_bytes = sent_bytes + queue_remaining_bytes + dropped_bytes`.
Rejected bytes are separate. Partial receipt `transmitted_bytes` is cumulative
for its packet; accounting increments only the newly transmitted bytes.
FIFO progress survives loss of contact and failures. Packet and command IDs are
processed once per run; retained histories grow with traffic and checkpoint size.

Commands remain `set_radio`, `reset_cim`, `receive_uplink` with a nested public
Command. Future commands queue until execution, expiry is inclusive, and rejected
or duplicate commands produce events. Uplink goes to OBC at k+1; OBC owns dispatch.
Packets select UHF/SBAND through `payload.radio` (default SBAND); destination is
`ground` or a specific station ID. Unknown station destinations remain queued.

## Configuration migration and validation

`COMM.MODEL_ID` is `comm.reference-1hz.v2` and `COMM.TELEMETRY_UNITS` declares
its complete schema. The retired `comm.logical-thermal.v1` model and short
multi-file runner are removed. Existing reference-model scenario JSON remains
usable with the new `comm_pair` entry; there is no `--mode` option. The previous
`REFERENCE_MODEL_ID` and `REFERENCE_TELEMETRY_UNITS` aliases are replaced by the
single-model constants above. Reference profile utilities now live in `comm.py`.

Configure per-component rails, minimum voltages, priorities and idle/active power
request ceilings, byte budgets, input age and the sourced `reference_profile`.
Actual power is computed from channels; the request ceilings are not an alternate
constant-power model. Unknown parameters, source-unit mismatches, separate noise
configuration and obsolete exponential thermal parameters are rejected.

For reference snapshot and CSV continuity, the uncalibrated Celsius fields remain
None/UNSUPPORTED placeholders. They cannot activate an alternate thermal model;
PAB/BB temperatures are carried in the reference state and reported in LTU.

Tests cover the six deterministic reference cases, thresholds and timed shutdown,
freeze quality/age, counter continuity, no-power nonapplication, queue/power
conservation, pair alignment, seeded repetition, full-state/checkpoint replay,
truncation reporting and unchanged reference field ordering. This establishes
interface and declared reproduction behavior, not calibrated flight fidelity.
