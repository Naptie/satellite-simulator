"""Configuration loading for the satsim package."""
import os
import datetime

import yaml


DEFAULTS = {
    "run": {
        "duration_days": 15,
        "start_epoch": "2024-04-22T00:00:00",   # naive local time (notebook semantics)
        "dt": 60,                                # seconds per telemetry sample
        "seed": None,                            # None = unseeded (notebook behaviour)
    },
    "tle": {
        "line0": "0 LUMELITE-4",
        "line1": "1 56309U 23057B   24036.15426756  .00009021  00000-0  66819-3 0  9996",
        "line2": "2 56309   9.9951   5.8507 0007970 155.3110 204.7486 14.98867619 43335",
    },
    "ground_station": {
        "latitude_deg": 1.3521,
        "longitude_deg": 103.8198,
        "altitude_m": 10,
    },
    "adcs": {
        "sun_fov_deg": 60.0,
        "min_elevation_deg": 10,
        "occultation_threshold_km": 100,
        "pointing_error_deg": 1,
    },
    "mcs": {
        "downlink_rate_sps": 5,   # mcsrate in notebook cell 10
    },
    "output": {
        "dir": "output",
        "prefix": "Satellite_SimData",
    },
    "datalabel": "DataLabel.csv",
    "faults": {
        "load_filename": None,       # generated CSV to inject into (required for inject)
        "output_prefix": "Error_",
        "num_of_seq": 50,
        "initial_index_range": [150, 200],
        "interval_index_range": [30, 50],
        # per-group duration ranges [min, max] for the 6 error groups (cell 28)
        "tr_ranges": {
            "g0_independent": [50, 90],
            "g1_cim": [60, 80],
            "g2_eps": [40, 60],
            "g3_imu": [40, 60],
            "g4_rw_mt": [50, 60],
            "g5_detumble_dsp": [60, 90],
        },
        # Notebook bug fixes; see BUGS.md. True = fixed tool behaviour,
        # False = byte-for-byte notebook semantics (may write wrong columns).
        "fixes": {
            "rw_axis_mismatch": True,       # BUG-01a/02a RWTrip/RWSaturation/RWNotResponsive
            "torquerfail_rwx": True,        # BUG-01b TorquerFail writes RWX for all axes
            "torquerfail_fabs": True,       # BUG-01c TorquerFail np.fabs inconsistency
            "magcal_offsets": True,         # BUG-03 MagCalibration offsetx reuse
            "mcufail_loc_idx": True,        # BUG-04 OBCMCUFail/ADCSMCUFail loc[i] + count
            "cell_balance_guard": True,     # BUG-05 charge_simulator (i!=Batt_num)
            "obcnoresponse_gnss_pwr": True, # BUG-06 OBC_GNSS_PWR copies antenna voltage
            "clip_fault_ranges": True,      # LIMITATION-01 skip injections past end of CSV
        },
    },
}


def deep_update(base, override):
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path=None):
    """Load YAML config, overlaying DEFAULTS. Relative paths resolved against
    the config file's directory (or cwd when path is None)."""
    base = _deepcopy_dict(DEFAULTS)
    if path:
        with open(path, encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        base = deep_update(base, user)
        base["_cfg_dir"] = os.path.dirname(os.path.abspath(path))
    else:
        base["_cfg_dir"] = os.getcwd()
    return base


def _deepcopy_dict(d):
    out = {}
    for k, v in d.items():
        out[k] = _deepcopy_dict(v) if isinstance(v, dict) else v
    return out


def start_datetime(cfg):
    return datetime.datetime.fromisoformat(cfg["run"]["start_epoch"])
