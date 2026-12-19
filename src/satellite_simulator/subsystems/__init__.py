"""Flight subsystem models for the 1 Hz satellite simulator."""

from .comm import COMM
from .eps import EPS, eps_config, register_eps_faults
from .obc import (
    OBC_MODEL_ID,
    OBC_REQUIRED_PARAMETERS,
    OBC_TELEMETRY_UNITS,
    ObcModel,
    register_obc_faults,
)

__all__ = [
    "COMM",
    "EPS",
    "OBC_MODEL_ID",
    "OBC_REQUIRED_PARAMETERS",
    "OBC_TELEMETRY_UNITS",
    "ObcModel",
    "eps_config",
    "register_eps_faults",
    "register_obc_faults",
]
