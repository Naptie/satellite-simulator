# Agent guidelines

## Scope

This repository is a deliverable: a 1 Hz integration core for the COMM, OBC,
EPS and ADCS models. `docs/interface-standard.md` is the model contract and
`README.md` describes what is available today. `src/satellite_simulator/subsystems/comm.py`,
`src/satellite_simulator/subsystems/obc.py`,
`src/satellite_simulator/subsystems/eps.py`, and
`src/satellite_simulator/subsystems/pcdm.py` implement the COMM, OBC, and full
EPS (generation, storage, and PCDM distribution) models; the ADCS flight model
does not exist yet.

## Checks

Run all of these before finishing a change; each must pass cleanly.

```powershell
uv sync
uv run ruff check
uv run ruff format --check
uv run pyright
uv run python -m unittest discover -s tests -v
```

Ruff and Pyright read their settings from `pyproject.toml`; Pylance uses the
same Pyright settings. Fix reported problems instead of adding `noqa` or
`type: ignore`. Use `cast` or a typed helper only at untyped library
boundaries (Astropy, pandas), with a one-line reason.

## Rules

- Write all code, comments and documentation in English.
- Keep internal notes, plans, meeting records and task assignments out of
  the repository.
- Never modify `reference/`. It is the legacy baseline; its checksums are
  recorded in `reference/_manifest.json` and must keep matching.
- Do not guess hardware parameters, thresholds, units, frames or legacy field
  mappings. Every parameter needs recorded provenance.
- Inject models through `build_simulation`. Models interact only through the
  public types in `interfaces.py` and routed ports; never read another
  module's private state.
- Keep the scheduler deterministic: one-second steps, ports available at
  `k+1`, validation before commit, separate seeded random streams.
- Output stays off unless `OutputConfig.path` is set. The environment must
  not fetch data at runtime.
- Add focused tests for new behavior in `tests/`. Test doubles must not be
  presented as flight models.
- When behavior or an interface changes, update the README and the interface
  standard in the same change.

## Known gaps

- No ADCS flight model, unified full-system CLI, persistent checkpoint
  resume, or `RESET_REQUIRED`/`LATCHED` fault recovery.

## Commits

Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):
`<type>(<optional scope>): <imperative summary>`. Types: `feat`, `fix`,
`docs`, `test`, `refactor`, `perf`, `build`, `ci`, `chore`, `style`.
Scopes: `interfaces`, `environment`, `faults`, `telemetry`, `simulator`,
`comm`, `obc`, `eps`, `adcs`, `docs`. Mark breaking interface changes with
`!` and a `BREAKING CHANGE:` footer. Keep the summary under 72 characters.
