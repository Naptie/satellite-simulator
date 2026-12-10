"""Flight subsystem models for the 1 Hz satellite simulator."""

from .comm import COMM
from .obc import (
    OBC_MODEL_ID,
    OBC_REQUIRED_PARAMETERS,
    OBC_TELEMETRY_UNITS,
    ObcModel,
    register_obc_faults,
)

__all__ = [
    "COMM",
    "OBC_MODEL_ID",
    "OBC_REQUIRED_PARAMETERS",
    "OBC_TELEMETRY_UNITS",
    "ObcModel",
    "register_obc_faults",
]
