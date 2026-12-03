# reference/ — Read-only baseline (do not modify)

This directory holds the **original pre-refactor code** as an immutable reference. During the refactor, always **copy** files from here into the new packages — never edit them in place.

- `system_simulator/` — satellite-system-simulator notebooks: `FullSatDataGeneration.ipynb` (60 s master step; generates base telemetry), `FaultGenerator.ipynb` (offline 60 s fault injection), the two NoReset variants, and `DataLabel.csv` (parameter table).
- `adcs/` — ADCS Simulator source files: `DataGeneration_Test.py` (1235 lines), `controller.py` (463 lines), `attitude.py` (300 lines), `OrbitUtilities.py` (254 lines), `Config.py` (68 lines), plus `DataGeneration_Train.py`, `Param.py`, and `requirements.txt`.
- `satsim/` — package version of the system-simulator notebooks: `gen.py`, `faults.py`, `config.py`, `config.yaml`, `__main__.py`, and `__init__.py`; default `dt=60`.

## Version check

`_manifest.json` records the first 16 hex characters of each file's SHA-256 and its line count, using paths relative to the repository root. Hashes are computed on the checked-out LF files. Line endings are normalized to LF by `.gitattributes`.

When adding or changing baseline files, update `_manifest.json` and record the source and verification method in the commit message.
