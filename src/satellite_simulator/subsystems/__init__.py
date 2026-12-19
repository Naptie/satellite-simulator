"""Flight subsystem models for the 1 Hz satellite simulator."""

from .comm import COMM
from .eps import (
    EPS,
    EPS_FULL_MODEL_ID,
    EPS_FULL_TELEMETRY_UNITS,
    eps_config,
    eps_full_config,
    register_eps_faults,
    register_pcdm_faults,
)
from .obc import (
    OBC_MODEL_ID,
    OBC_REQUIRED_PARAMETERS,
    OBC_TELEMETRY_UNITS,
    ObcModel,
    register_obc_faults,
)
from .pcdm import (
    PCDM_MODEL_ID,
    PCDM_TELEMETRY_UNITS,
    PcdmModeThresholds,
    PcdmRailSpec,
    StandalonePcdmSupply,
    default_lumelite_mode_thresholds,
    default_lumelite_rails,
)

__all__ = [
    "COMM",
    "EPS",
    "EPS_FULL_MODEL_ID",
    "EPS_FULL_TELEMETRY_UNITS",
    "OBC_MODEL_ID",
    "OBC_REQUIRED_PARAMETERS",
    "OBC_TELEMETRY_UNITS",
    "PCDM_MODEL_ID",
    "PCDM_TELEMETRY_UNITS",
    "ObcModel",
    "PcdmModeThresholds",
    "PcdmRailSpec",
    "StandalonePcdmSupply",
    "default_lumelite_mode_thresholds",
    "default_lumelite_rails",
    "eps_config",
    "eps_full_config",
    "register_eps_faults",
    "register_obc_faults",
    "register_pcdm_faults",
]
