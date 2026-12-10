"""COMM reference-based electrical, thermal and logical delivery model at 1 Hz.

All model calculations are local to this module. The notebook ranges are
explicitly uncalibrated; no runtime reads from reference/ are performed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from random import Random
from types import MappingProxyType
from typing import Any

from ..faults import FaultContext, FaultEffect, FaultManager, Hook
from ..interfaces import (
    MODULE_ORDER,
    SCHEMA_VERSION,
    Command,
    Event,
    HealthReport,
    LoadRequest,
    ModuleConfig,
    ModuleInputs,
    ModuleSnapshot,
    ModuleState,
    Packet,
    PacketReceipt,
    PortMessage,
    PowerDraw,
    PublicPort,
    Quality,
    RandomStreams,
    StepContext,
    StepResult,
    require_int,
    require_number,
    stable_seed,
)

MODEL_ID = "comm.reference-1hz.v2"
SOURCE = "reference/system_simulator/FullSatDataGeneration.ipynb cells[8,9]"
FAULT_SOURCE = "reference/system_simulator/FaultGenerator.ipynb cells[6,7,8,9,25]"

# Exact DataLabel row order. Range groups are PARAM_1/2, PARAM_3/4, PARAM_5/6.
CHANNEL_RANGES = {
    "CIM_ADC_I-PS-3V3-FPGA": ((0, 19),),
    "CIM_ADC_V-PS-3V3-CM1": ((3294, 3297),),
    "CIM_ADC_V-PS-3V3-CM2": ((3265, 3288),),
    "CIM_ADC_V-PS-12V-CM1": ((12420, 12480),),
    "CIM_ADC_V-PS-12V-CM2": ((12450, 12515),),
    "CIM_ADC_I-PS-12V-CM1": ((5, 8),),
    "CIM_ADC_I-PS-12V-CM2": ((3, 9),),
    "CIM_ADC_V-PS-3V3-FPGA": ((3296, 3300),),
    "CIM_ADC_V-PS-3V3-SDC": ((3296, 3301),),
    "CIM_ADC_V-PS-3V3-FRTC": ((3297, 3303),),
    "CIM_ADC_V-PS-3V3-SPIFL": ((3297, 3301),),
    "CIM_CPU_Temp": ((27, 33),),
    "CIM_ADC_I-PS-3V3-AX100": ((8, 11), (88, 92)),
    "CIM_ADC_V-PS-3V3-AX100": ((162, 176), (3299, 3303)),
    "CIM_ADC_I-PS-12V-SXCVR": ((5, 8), (42, 44), (68, 80)),
    "CIM_ADC_V-PS-12V-SXCVR": ((82, 90), (12495, 12512)),
}
CIM_FIELDS = (
    "CIM_groundpass_mode",
    "CIM_RESET-COUNT",
    "CIM_total_uptime",
    "CIM_session_uptime",
    "CIM_Freertos_uptime",
    *tuple(CHANNEL_RANGES)[:12],
    "CIM_UHF_PwrEN_N",
    *tuple(CHANNEL_RANGES)[12:],
    "CIM_SBAND_PABTemp",
    "CIM_SBAND_BBTemp",
    "CIM_SBAND_Pwr_En_N",
)
LABELS = (
    "CIM_NoResponseToEPS",
    "CIM_Reset",
    "CIM_UHFfail",
    "CIM_SBANDfail",
    "CIM_SBANDOverHeat",
)
CASES = (
    ("cim_no_response", "CIM"),
    ("cim_reset", "CIM"),
    ("uhf_device_failure", "UHF"),
    ("sband_device_failure", "SBAND"),
    ("sband_overheat", "SBAND_PAB"),
    ("sband_overheat", "SBAND_BB"),
)
ADC_RADIO = {
    "UHF": ("CIM_ADC_I-PS-3V3-AX100", "CIM_ADC_V-PS-3V3-AX100"),
    "SBAND": ("CIM_ADC_I-PS-12V-SXCVR", "CIM_ADC_V-PS-12V-SXCVR"),
}


def field_unit(name: str) -> str:
    if "ADC_I-" in name:
        return "mA"
    if "ADC_V-" in name:
        return "mV"
    if "uptime" in name:
        return "s"
    if "Temp" in name:
        return "LTU"
    return "1"


def field_metadata() -> dict[str, dict[str, str]]:
    """Measurement location and conversions are explicit, not inferred at export."""
    result = {}
    for name in CIM_FIELDS:
        location = "CIM software counter/control report"
        if "ADC_" in name:
            location = "CIM load-side reported channel " + name.split("PS-", 1)[1]
        elif name == "CIM_CPU_Temp":
            location = "CIM CPU temperature report, not mean CIM temperature"
        elif "PABTemp" in name:
            location = "S-band PAB temperature report"
        elif "BBTemp" in name:
            location = "S-band baseband temperature report"
        result[name] = {
            "source": f"reference/system_simulator/DataLabel.csv:{name}; {SOURCE}; {FAULT_SOURCE}",
            "unit": field_unit(name),
            "location": location,
            "source_field": name,
            "conversion": "identity in legacy export; mV/mA use 1e-3 to SI for power; temperature remains uncalibrated LTU",
            "validity": "per-field quality/sample_t_s/age_s; freeze captures first injected row",
        }
    return result


def telemetry_units(base: Mapping[str, str]) -> dict[str, str]:
    return {
        **base,
        **{name: field_unit(name) for name in CIM_FIELDS},
        **{
            f"{prefix}.{name}": "s"
            for name in CIM_FIELDS
            for prefix in ("sample_t_s", "age_s")
        },
        **dict.fromkeys(LABELS, "1"),
        "reference_pab_temperature_ltu": "LTU",
        "reference_bb_temperature_ltu": "LTU",
        "sband_protection_active": "1",
        **{
            f"cumulative_{name}_bytes": "byte"
            for name in ("accepted", "sent", "rejected", "dropped")
        },
        **{
            f"reference_{radio}_{name}": unit
            for radio in ("uhf", "sband")
            for name, unit in (
                ("failure_voltage_mv", "mV"),
                ("failure_current_ma", "mA"),
                ("held_current_ma", "mA"),
            )
        },
        **{
            f"reference_{component}_demand_w": "W"
            for component in ("cim", "uhf", "sband")
        },
    }


def default_profile() -> dict[str, Any]:
    """Copied legacy simulation settings, explicitly not flight configuration."""
    return {
        "source": SOURCE,
        "fault_source": FAULT_SOURCE,
        "calibrated": False,
        "channels": {
            key: {
                "ranges": ranges,
                "unit": field_unit(key),
                "source": f"reference/system_simulator/DataLabel.csv:{key}; {SOURCE}",
            }
            for key, ranges in CHANNEL_RANGES.items()
        },
        "settings": {
            "legacy_step_s": 60,
            "msp_voltage_mv": 3000,
            "msp_current_ma": 1,
            "other_current_ma": 60,
            "buck_percent": (88, 95),
            "line_loss_percent": (1, 5),
            "failure_voltage_mv": (0, 80),
            "failure_current_ma": (0, 15),
            "reset_session_s": (0, 5),
            "temperature_floor_ltu": 20,
            "temperature_pass_base_ltu": 23,
            "temperature_pass_max_ltu": 27,
            "cooling_delta_max_ltu": 1.5,
            "heating_delta_ltu": 1.875,
            "warning_ltu": 50,
            "trip_ltu": 55,
            "protection_samples": 3,
        },
    }


def validate_profile(profile_value: object) -> dict[str, Any]:
    if not isinstance(profile_value, Mapping):
        raise TypeError("reference_profile must be a mapping")
    profile = dict(profile_value)
    template = default_profile()
    if profile.keys() != template.keys() or profile.get("calibrated") is not False:
        raise ValueError(
            "reference_profile must explicitly declare uncalibrated provenance"
        )
    if not profile["source"] or not profile["fault_source"]:
        raise ValueError("reference profile needs source citations")
    channels = profile["channels"]
    if not isinstance(channels, Mapping) or channels.keys() != CHANNEL_RANGES.keys():
        raise ValueError("reference profile requires all electrical channels")
    for key, entry in channels.items():
        if entry["unit"] != field_unit(key) or not entry["source"]:
            raise ValueError(f"{key}: missing provenance or wrong legacy unit")
        if len(entry["ranges"]) != len(CHANNEL_RANGES[key]):
            raise ValueError(f"{key}: incorrect mode ranges")
        for low, high in entry["ranges"]:
            require_int(low, key, minimum=0)
            require_int(high, key, minimum=low)
    settings = profile["settings"]
    if (
        not isinstance(settings, Mapping)
        or settings.keys() != template["settings"].keys()
    ):
        raise ValueError("reference settings do not match the documented profile")
    for key, value in settings.items():
        if isinstance(value, (tuple, list)):
            if len(value) != 2:
                raise ValueError(f"{key}: requires two bounds")
            require_int(value[0], key, minimum=0)
            require_int(value[1], key, minimum=value[0])
        else:
            if not isinstance(value, (int, float)):
                raise TypeError(f"{key} must be numeric")
            require_number(value, key, minimum=0)
    require_int(settings["legacy_step_s"], "legacy_step_s", minimum=1)
    require_int(settings["protection_samples"], "protection_samples", minimum=1)
    if not 0 < settings["buck_percent"][0] <= settings["buck_percent"][1] <= 100:
        raise ValueError("buck efficiency must be in (0,100]")
    if settings["line_loss_percent"][1] >= 100:
        raise ValueError("line loss must be below 100 percent")
    if (
        not settings["temperature_floor_ltu"]
        <= settings["temperature_pass_base_ltu"]
        <= settings["temperature_pass_max_ltu"]
        < settings["warning_ltu"]
        <= settings["trip_ltu"]
    ):
        raise ValueError("inconsistent reference temperatures")
    return profile


@dataclass
class ReferenceFrame:
    state: dict[str, Any]
    raw: dict[str, Any]
    demand: dict[str, float]
    operational: dict[str, bool]
    effects: list[FaultEffect] = field(default_factory=list)
    events: list[tuple[str, dict[str, object]]] = field(default_factory=list)
    detected: list[str] = field(default_factory=list)
    labels: dict[str, bool] = field(
        default_factory=lambda: dict.fromkeys(LABELS, False)
    )


class ReferenceProfile:
    """Pure preparation and state-dict updates owned exclusively by COMM."""

    def __init__(self, value: object):
        self.profile = validate_profile(value)
        self.settings = self.profile["settings"]

    def initialize(self, rng: RandomStreams) -> dict[str, Any]:
        dt = self.settings["legacy_step_s"]
        return {
            "sample_seed": rng.measurement.getrandbits(128),
            "fault_seed": rng.disturbance.getrandbits(128),
            "total_offset_s": rng.initial.randint(-dt, dt) + dt,
            "session_offset_s": rng.initial.randint(0, dt // 2) + dt,
            "freertos_uptime_s": rng.initial.randint(0, dt // 2) + dt,
            "pab_temperature_ltu": self.settings["temperature_pass_base_ltu"],
            "bb_temperature_ltu": self.settings["temperature_pass_base_ltu"],
            "held_values": {},
            "held_times": {},
            "freeze_owners": {},
            "heat_id": "",
            "trip_at_s": None,
            "protection": False,
            "recovery_pending": {},
            "accepted_bytes": 0,
            "sent_bytes": 0,
            "rejected_bytes": 0,
            "dropped_bytes": 0,
        }

    def validate_state(self, state: object) -> None:
        if not isinstance(state, Mapping):
            raise TypeError("reference state must be a mapping")
        expected = self.initialize(RandomStreams(0, "COMM"))
        if state.keys() != expected.keys():
            raise ValueError("incomplete reference state")
        for key in (
            "sample_seed",
            "fault_seed",
            "total_offset_s",
            "session_offset_s",
            "freertos_uptime_s",
            "accepted_bytes",
            "sent_bytes",
            "rejected_bytes",
            "dropped_bytes",
        ):
            require_int(state[key], key, minimum=0)
        for key in ("pab_temperature_ltu", "bb_temperature_ltu"):
            require_number(state[key], key)
        for key in ("held_values", "held_times", "freeze_owners", "recovery_pending"):
            if not isinstance(state[key], Mapping):
                raise TypeError(f"invalid {key}")
        if state["trip_at_s"] is not None:
            require_int(state["trip_at_s"], "trip_at_s", minimum=0)
        if type(state["protection"]) is not bool:
            raise ValueError("protection must be Boolean")

    def _rng(self, state: Mapping[str, Any], k: int, channel: str) -> Random:
        return Random(stable_seed(state["sample_seed"], str(k), channel))

    def channels(
        self, state: Mapping[str, Any], k: int, visible: bool
    ) -> dict[str, float]:
        values = {}
        for name, entry in self.profile["channels"].items():
            index = 0
            if "AX100" in name:
                index = int(visible)
            elif name.endswith("I-PS-12V-SXCVR"):
                index = 2 if visible else 1
            elif name.endswith("V-PS-12V-SXCVR"):
                index = 1
            values[name] = self._rng(state, k, name).randint(*entry["ranges"][index])
        return values

    def power(
        self, state: Mapping[str, Any], k: int, raw: Mapping[str, float]
    ) -> dict[str, float]:
        s = self.settings

        def buck(name):
            return self._rng(state, k, name).randint(*s["buck_percent"]) / 100

        cim_logic = raw["CIM_ADC_V-PS-3V3-FPGA"] * raw["CIM_ADC_I-PS-3V3-FPGA"]
        cm = sum(
            raw[f"CIM_ADC_V-PS-12V-CM{i}"] * raw[f"CIM_ADC_I-PS-12V-CM{i}"]
            for i in (1, 2)
        )
        other = (
            sum(
                raw[f"CIM_ADC_V-PS-3V3-{name}"]
                for name in ("FPGA", "SDC", "FRTC", "SPIFL")
            )
            * s["other_current_ma"]
        )
        factor = (
            1 - self._rng(state, k, "sband_line").randint(*s["line_loss_percent"]) / 100
        )
        return {
            "CIM": (
                s["msp_voltage_mv"] * s["msp_current_ma"] / buck("cim_3v")
                + (cim_logic + cm + other) / buck("cim_3v3")
            )
            / 1e6,
            "UHF": raw["CIM_ADC_V-PS-3V3-AX100"]
            * raw["CIM_ADC_I-PS-3V3-AX100"]
            / buck("uhf_buck")
            / 1e6,
            # Keep both legacy line-loss factors and integer truncation explicitly.
            "SBAND": int(raw["CIM_ADC_V-PS-12V-SXCVR"] / factor)
            * int(raw["CIM_ADC_I-PS-12V-SXCVR"] / factor)
            / 1e6,
        }

    def prepare(
        self,
        current: Mapping[str, Any],
        k: int,
        visible: bool,
        faults: FaultContext,
        inputs: ModuleInputs,
        is_powered: Callable[[str, float], bool],
    ) -> ReferenceFrame:
        if len(faults.active_specs) > 1:
            raise ValueError("reference COMM v2 requires nonoverlapping injections")
        ref = dict(current["reference"])
        for name in ("held_values", "held_times", "freeze_owners", "recovery_pending"):
            ref[name] = dict(ref[name])
        no_response = next(
            (
                spec
                for spec in faults.active_specs
                if spec.fault_type == "cim_no_response"
            ),
            None,
        )
        held_mode = visible
        if (
            no_response
            and ref["freeze_owners"].get("CIM_groundpass_mode") == no_response.fault_id
        ):
            held_mode = ref["held_values"]["CIM_groundpass_mode"] is True
        raw: dict[str, Any] = self.channels(ref, k, held_mode)
        frame = ReferenceFrame(
            ref, raw, self.power(ref, k, raw), {"UHF": True, "SBAND": True}
        )
        if no_response and visible != held_mode:
            # FaultGenerator cell 25 changes the EPS observation when the current
            # contact disagrees with the held mode. Reproduce that load demand
            # at the real granted voltage, without changing EPS-owned voltage.
            factor = (
                1
                - self._rng(ref, k, "held_line").randint(
                    *self.settings["line_loss_percent"]
                )
                / 100
            )
            ranges = {
                "SBAND": (800, 1000) if held_mode else (0, 200),
                "UHF": (270, 330) if held_mode else (0, 100),
            }
            for radio, bounds in ranges.items():
                reading = self._rng(ref, k, f"held_{radio}").randint(*bounds)
                if radio == "SBAND":
                    reading = int(reading / factor)
                raw[f"reference_{radio.lower()}_held_current_ma"] = reading
                frame.demand[radio] = (
                    inputs.power_grants[f"COMM.{radio}"].voltage_v * reading / 1000
                )
        for radio, label in (("UHF", "CIM_UHFfail"), ("SBAND", "CIM_SBANDfail")):
            result = FaultManager.apply(
                faults,
                Hook.COMPONENT_STATE,
                radio,
                {
                    "operational": bool(
                        is_powered(radio, frame.demand[radio])
                        and current[f"{radio.lower()}_enabled"]
                    )
                },
            )
            frame.operational[radio] = result.effective_payload["operational"] is True
            frame.effects.extend(result.effects)
            frame.labels[label] = any(
                spec.target_component == radio and "device_failure" in spec.fault_type
                for spec in faults.active_specs
            )
        frame.labels["CIM_Reset"] = any(
            spec.fault_type == "cim_reset" for spec in faults.active_specs
        )
        heat_specs = [
            spec for spec in faults.active_specs if spec.fault_type == "sband_overheat"
        ]
        if len(heat_specs) > 1:
            raise ValueError("reference COMM supports one thermal injection at a time")
        s = self.settings
        previous_protection = ref["protection"]
        ref["protection"] = False
        active_heat = heat_specs[0] if heat_specs else None
        if active_heat is None or active_heat.fault_id != ref["heat_id"]:
            ref["trip_at_s"] = None
            ref["heat_id"] = active_heat.fault_id if active_heat else ""
        for node, component in (("pab", "SBAND_PAB"), ("bb", "SBAND_BB")):
            key = f"{node}_temperature_ltu"
            grant = inputs.power_grants["COMM.SBAND"]
            can_heat = (
                is_powered("SBAND", frame.demand["SBAND"]) and current["sband_enabled"]
            )
            heating = FaultManager.apply(
                faults,
                Hook.COMPONENT_STATE,
                component,
                {"heating": False, "powered": bool(can_heat)},
            )
            frame.effects.extend(heating.effects)
            temperature = ref[key]
            if heating.effective_payload["heating"] is True:
                temperature += s["heating_delta_ltu"] / s["legacy_step_s"]
            else:
                # Continuous 1 Hz adaptation: retain residual heat on AUTO exit.
                cooling = (
                    round(
                        self._rng(ref, k // s["legacy_step_s"], f"cool_{node}").uniform(
                            0, s["cooling_delta_max_ltu"]
                        )
                    )
                    / s["legacy_step_s"]
                )
                target = (
                    min(
                        s["temperature_pass_max_ltu"],
                        s["temperature_pass_base_ltu"]
                        + round(
                            self._rng(
                                ref, k // s["legacy_step_s"], f"pass_{node}"
                            ).uniform(0, 1)
                        ),
                    )
                    if visible and grant.enabled
                    else s["temperature_floor_ltu"]
                )
                if temperature > target:
                    temperature = max(target, temperature - cooling)
                elif temperature < target:
                    temperature = min(target, temperature + 1 / s["legacy_step_s"])
            ref[key] = temperature
            if active_heat is not None and active_heat.target_component == component:
                if temperature > s["trip_ltu"] and ref["trip_at_s"] is None:
                    ref["trip_at_s"] = k
                if ref["trip_at_s"] is not None:
                    ref["protection"] = (
                        k
                        < ref["trip_at_s"]
                        + s["protection_samples"] * s["legacy_step_s"]
                    )
            if temperature >= s["warning_ltu"]:
                frame.labels["CIM_SBANDOverHeat"] = True
                if (
                    active_heat is not None
                    and active_heat.target_component == component
                ):
                    frame.detected.append(active_heat.fault_id)
        if previous_protection != ref["protection"]:
            frame.events.append(
                (
                    "protection_enter" if ref["protection"] else "protection_exit",
                    {"reason": "reference_offcount_window"},
                )
            )
        for radio in ("UHF", "SBAND"):
            failed = frame.labels[
                "CIM_UHFfail" if radio == "UHF" else "CIM_SBANDfail"
            ] or (radio == "SBAND" and ref["protection"])
            if failed:
                spec = next(
                    spec
                    for spec in faults.active_specs
                    if (
                        spec.target_component == radio
                        and "device_failure" in spec.fault_type
                    )
                    or (radio == "SBAND" and spec.fault_type == "sband_overheat")
                )
                # Hold the original low EPS readout per fault. Meter a load-side
                # equivalent P=V_legacy*I_legacy; never overwrite EPS rail truth.
                fault_rng = Random(
                    stable_seed(
                        ref["fault_seed"],
                        "fault-electrical",
                        spec.fault_id,
                        spec.seed_key,
                    )
                )
                voltage = fault_rng.randint(*s["failure_voltage_mv"])
                current_ma = fault_rng.randint(*s["failure_current_ma"])
                frame.demand[radio] = voltage * current_ma / 1e6
                raw[f"reference_{radio.lower()}_failure_voltage_mv"] = voltage
                raw[f"reference_{radio.lower()}_failure_current_ma"] = current_ma
                if radio == "SBAND" and ref["protection"]:
                    raw[ADC_RADIO[radio][0]], raw[ADC_RADIO[radio][1]] = (
                        current_ma,
                        voltage,
                    )
        active_ids = {spec.fault_id for spec in faults.active_specs}
        for identifier, kind in tuple(ref["recovery_pending"].items()):
            component = (
                "UHF"
                if kind == "uhf_device_failure"
                else "SBAND"
                if kind in ("sband_device_failure", "sband_overheat")
                else "CIM"
            )
            recovered_power = is_powered(component, frame.demand[component])
            if component != "CIM":
                recovered_power = (
                    recovered_power and current[f"{component.lower()}_enabled"]
                )
            if (
                identifier not in active_ids
                and (
                    kind != "sband_overheat"
                    or (not frame.labels["CIM_SBANDOverHeat"] and not ref["protection"])
                )
                and recovered_power
            ):
                frame.events.append(("fault_recovered", {"fault_id": identifier}))
                del ref["recovery_pending"][identifier]
        return frame

    def reset_session(self, state: dict[str, object], k: int, reason: str) -> None:
        state["session_offset_s"] = self._rng(
            {"sample_seed": state["fault_seed"]}, k, f"reset:{reason}"
        ).randint(*self.settings["reset_session_s"])

    def observe(
        self,
        frame: ReferenceFrame,
        current: Mapping[str, Any],
        k: int,
        visible: bool | None,
        responsive: bool,
        powered: Mapping[str, bool],
        faults: FaultContext,
    ) -> tuple[dict[str, object], dict[str, Quality]]:
        ref, raw = frame.state, frame.raw
        raw.update(
            {
                "CIM_groundpass_mode": visible,
                "CIM_RESET-COUNT": current["reset_count"],
                "CIM_total_uptime": current["total_uptime_s"] + ref["total_offset_s"],
                "CIM_session_uptime": current["session_uptime_s"]
                + ref["session_offset_s"],
                "CIM_Freertos_uptime": ref["freertos_uptime_s"],
                "CIM_UHF_PwrEN_N": int(
                    not (visible is True and current["uhf_enabled"])
                ),
                "CIM_SBAND_Pwr_En_N": int(
                    not (visible is True and current["sband_enabled"])
                ),
                "CIM_SBAND_PABTemp": int(ref["pab_temperature_ltu"]),
                "CIM_SBAND_BBTemp": int(ref["bb_temperature_ltu"]),
            }
        )
        frame.labels["CIM_NoResponseToEPS"] = any(
            spec.fault_type == "cim_no_response" for spec in faults.active_specs
        )
        freeze: dict[str, str] = {}
        for spec in faults.active_specs:
            if spec.fault_type == "cim_no_response":
                freeze.update(dict.fromkeys(CIM_FIELDS, spec.fault_id))
            elif spec.fault_type in ("uhf_device_failure", "sband_device_failure"):
                freeze.update(
                    dict.fromkeys(ADC_RADIO[spec.target_component], spec.fault_id)
                )
        values: dict[str, object] = {}
        quality: dict[str, Quality] = {}
        for name in CIM_FIELDS:
            owner = freeze.get(name)
            # Reference freezes the first injected row, not the preceding row.
            if owner is None or ref["freeze_owners"].get(name) != owner:
                ref["held_values"][name], ref["held_times"][name] = raw[name], k
            value, sample = ref["held_values"][name], ref["held_times"][name]
            q = Quality.VALID
            if value is None:
                q = Quality.UNSUPPORTED
            elif owner:
                q = Quality.STALE
            elif not responsive:
                q = Quality.INVALID
            if any(
                name in fields and not powered[radio]
                for radio, fields in ADC_RADIO.items()
            ):
                q = Quality.INVALID
            if not powered["CIM"]:
                q = Quality.INVALID if value is not None else Quality.UNSUPPORTED
            values[name] = value
            quality[name] = q
            values[f"sample_t_s.{name}"] = sample
            values[f"age_s.{name}"] = k - sample
            quality[f"sample_t_s.{name}"] = quality[f"age_s.{name}"] = Quality.VALID
        ref["freeze_owners"] = freeze
        if powered["CIM"]:
            ref["freertos_uptime_s"] += 1
        values.update(frame.labels)
        values.update(
            {
                "reference_pab_temperature_ltu": ref["pab_temperature_ltu"],
                "reference_bb_temperature_ltu": ref["bb_temperature_ltu"],
                "sband_protection_active": ref["protection"],
                **{
                    f"cumulative_{key}": ref[key]
                    for key in (
                        "accepted_bytes",
                        "sent_bytes",
                        "rejected_bytes",
                        "dropped_bytes",
                    )
                },
            }
        )
        for radio in ("UHF", "SBAND"):
            for suffix in (
                "failure_voltage_mv",
                "failure_current_ma",
                "held_current_ma",
            ):
                name = f"reference_{radio.lower()}_{suffix}"
                values[name] = raw.get(name)
        for component in ("CIM", "UHF", "SBAND"):
            values[f"reference_{component.lower()}_demand_w"] = frame.demand[component]
        for key, value in values.items():
            quality.setdefault(
                key, Quality.UNSUPPORTED if value is None else Quality.VALID
            )
        return values, quality


COMPONENTS = ("CIM", "UHF", "SBAND")
THERMAL_NODES = ("cim", "sband_pa", "sband_bb")


def _parameter_unit(key: str) -> str:
    for suffix, unit in (
        ("temperature_deg_c", "degC"),
        ("power_w", "W"),
        ("voltage_v", "V"),
        ("bytes_per_s", "byte/s"),
        ("bytes", "byte"),
        ("_s", "s"),
    ):
        if key.endswith(suffix):
            return unit
    return "1"


def _mapping(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError(f"{name} must have string keys")
        result[key] = item
    return result


def _integer(value: object, name: str, minimum: int | None = 0) -> int:
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    require_int(value, name, minimum=minimum)
    return value


def _number(value: object, name: str, minimum: float | None = None) -> float:
    if not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    require_number(value, name, minimum=minimum)
    return float(value)


def _boolean(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be Boolean")
    return value


def _strings(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, tuple) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise ValueError(f"{name} must contain nonempty strings")
    return tuple(str(item) for item in value)


class COMM:
    """CIM health, pass-controlled radios and logical ground delivery."""

    MODEL_ID = MODEL_ID
    POWER_PORTS = tuple(f"COMM.{component}" for component in COMPONENTS)
    _BASE_TELEMETRY_UNITS: Mapping[str, str] = MappingProxyType(
        {
            "groundpass": "1",
            "cim_responsive": "1",
            "total_uptime_s": "s",
            "session_uptime_s": "s",
            "reset_count": "1",
            "queue_remaining_bytes": "byte",
            "uhf_temperature_deg_c": "degC",
            **{f"{node}_temperature_deg_c": "degC" for node in THERMAL_NODES},
            **{
                f"{component.lower()}_{field}": unit
                for component in COMPONENTS
                for field, unit in (
                    ("powered", "1"),
                    ("supply_voltage_v", "V"),
                    ("interval_mean_power_w", "W"),
                    ("interval_mean_current_a", "A"),
                )
            },
            **{
                f"{radio}_{field}": "1"
                for radio in ("uhf", "sband")
                for field in ("enabled", "link_available")
            },
        }
    )

    TELEMETRY_UNITS = MappingProxyType(telemetry_units(_BASE_TELEMETRY_UNITS))

    def __init__(self) -> None:
        self._snapshot: ModuleSnapshot | None = None
        self._pending: StepResult | None = None

    def initialize(
        self,
        config: ModuleConfig,
        rng: RandomStreams,
        initial_state: ModuleState | None = None,
    ) -> ModuleSnapshot:
        if (
            config.module_id != "COMM"
            or config.model_id != self.MODEL_ID
            or config.schema_version != SCHEMA_VERSION
        ):
            raise ValueError("COMM requires its declared module, model and schema")
        if set(config.power_ports) != set(self.POWER_PORTS):
            raise ValueError("COMM requires CIM, UHF and SBAND power ports")
        if config.noise_config:
            raise ValueError(
                "COMM does not accept a separate measurement noise configuration"
            )
        self._reference = ReferenceProfile(config.parameters.get("reference_profile"))
        parameters = dict(config.parameters)
        parameters.pop("reference_profile")
        self._parameters = self._validate_parameters(parameters)
        for key, source in config.parameter_sources.items():
            if source.unit != _parameter_unit(key):
                raise ValueError(f"{key}: expected source unit {_parameter_unit(key)}")
        self._config, self._rng = config, rng
        state: dict[str, object] = {
            "model_id": config.model_id,
            "uhf_enabled": True,
            "sband_enabled": True,
            "total_uptime_s": 0,
            "session_uptime_s": 0,
            "heartbeat_counter": 0,
            "reset_count": 0,
            "last_cim_powered": None,
            "handled_command_ids": (),
            "uplink_command_ids": (),
            "seen_packet_ids": (),
            "pending_commands": (),
            "queue": {},
        }
        for node in THERMAL_NODES:
            state[f"{node}_temperature_deg_c"] = None
        state["reference"] = self._reference.initialize(rng)
        allowed = {"uhf_enabled", "sband_enabled"} | {
            f"{node}_temperature_deg_c" for node in THERMAL_NODES
        }
        allowed |= {"reference"}
        if not config.initial_conditions.keys() <= allowed:
            raise ValueError("unsupported COMM initial condition")
        state.update(config.initial_conditions)
        self._state_keys = frozenset(state)
        if initial_state is not None:
            state = dict(initial_state)
        self._validate_state(state)
        self._initial = ModuleSnapshot(
            "COMM",
            0,
            state,
            self._ports(0, 0, False, "INITIAL", state),
            rng.get_state(),
        )
        return self.reset()

    @staticmethod
    def _validate_parameters(parameters: Mapping[str, object]) -> dict[str, object]:
        required = {
            "max_input_age_s",
            "max_queue_bytes",
            "uhf_bytes_per_s",
            "sband_bytes_per_s",
        }
        required.update(
            f"{component.lower()}_{suffix}"
            for component in COMPONENTS
            for suffix in (
                "rail_id",
                "min_voltage_v",
                "priority",
                "idle_power_w",
                "active_power_w",
            )
        )
        if parameters.keys() != required:
            raise ValueError("COMM parameters do not match docs/comm.md")
        result = dict(parameters)
        for key, value in parameters.items():
            if key.endswith("rail_id"):
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{key} must be a nonempty string")
            elif key.endswith("priority"):
                result[key] = _integer(value, key, None)
            elif key in ("max_input_age_s", "max_queue_bytes") or key.endswith(
                "bytes_per_s"
            ):
                result[key] = _integer(value, key, 1)
            else:
                result[key] = _number(value, key, 0)
        return result

    def _validate_state(self, state: Mapping[str, object]) -> None:
        if (
            state.keys() != self._state_keys
            or state["model_id"] != self._config.model_id
        ):
            raise ValueError("incompatible COMM state schema or model")
        for key in ("uhf_enabled", "sband_enabled"):
            _boolean(state[key], key)
        for key in (
            "total_uptime_s",
            "session_uptime_s",
            "heartbeat_counter",
            "reset_count",
        ):
            _integer(state[key], key)
        if state["last_cim_powered"] is not None:
            _boolean(state["last_cim_powered"], "last_cim_powered")
        for key in ("handled_command_ids", "uplink_command_ids", "seen_packet_ids"):
            ids = _strings(state[key], key)
            if len(ids) != len(set(ids)):
                raise ValueError(f"{key} must be unique")
        pending = state["pending_commands"]
        if not isinstance(pending, tuple) or any(
            not isinstance(cmd, Command) or cmd.target != "COMM" for cmd in pending
        ):
            raise ValueError("invalid COMM pending commands")
        queued_bytes = 0
        for key, value in _mapping(state["queue"], "queue").items():
            entry = _mapping(value, "queue entry")
            packet = entry.get("packet")
            if not isinstance(packet, Packet) or packet.packet_id != key:
                raise ValueError("queue entry must identify its packet")
            remaining = _integer(entry["remaining_bytes"], "remaining_bytes", 1)
            if remaining > packet.size_bytes or entry["radio"] not in ("UHF", "SBAND"):
                raise ValueError("invalid queue progress or radio")
            queued_bytes += remaining
        if queued_bytes > self._int_parameter("max_queue_bytes"):
            raise ValueError("COMM queue exceeds capacity")
        for node in THERMAL_NODES:
            value = state[f"{node}_temperature_deg_c"]
            if value is not None:
                raise ValueError(f"{node}: calibrated temperature is unsupported")
        self._reference.validate_state(state["reference"])
        reference = _mapping(state["reference"], "reference")
        if _integer(reference["accepted_bytes"], "accepted_bytes") != (
            _integer(reference["sent_bytes"], "sent_bytes")
            + _integer(reference["dropped_bytes"], "dropped_bytes")
            + queued_bytes
        ):
            raise ValueError("reference initial state violates byte conservation")

    def _int_parameter(self, key: str) -> int:
        return _integer(self._parameters[key], key)

    def _float_parameter(self, key: str) -> float:
        return _number(self._parameters[key], key)

    def get_state(self) -> ModuleSnapshot:
        if self._snapshot is None:
            raise RuntimeError("initialize COMM before use")
        return self._snapshot

    def reset(
        self, initial_state: ModuleSnapshot | ModuleState | None = None
    ) -> ModuleSnapshot:
        if self._snapshot is None and not hasattr(self, "_initial"):
            raise RuntimeError("initialize COMM before use")
        if initial_state is None:
            saved = self._initial
        elif isinstance(initial_state, ModuleSnapshot):
            saved = initial_state
        else:
            self._validate_state(initial_state)
            saved = ModuleSnapshot(
                "COMM",
                0,
                initial_state,
                self._ports(0, 0, False, "INITIAL", initial_state),
                self._initial.rng_state,
            )
        if (
            saved.module_id != "COMM"
            or saved.schema_version != self._config.schema_version
        ):
            raise ValueError("incompatible COMM snapshot")
        self._validate_state(saved.state)
        self._rng.set_state(saved.rng_state)
        self._snapshot, self._pending = saved, None
        return saved

    def _check_context(self, context: StepContext, faults: FaultContext) -> None:
        if self.get_state().state_t_s != context.t_s or (
            faults.module_id,
            faults.t_s,
        ) != ("COMM", context.t_s):
            raise ValueError("COMM context must match its committed second")

    def estimate_power(
        self, context: StepContext, inputs: ModuleInputs, faults: FaultContext
    ) -> Sequence[LoadRequest]:
        self._check_context(context, faults)
        return tuple(
            LoadRequest(
                f"COMM.{component}",
                "COMM",
                str(self._parameters[f"{component.lower()}_rail_id"]),
                max(
                    self._float_parameter(f"{component.lower()}_idle_power_w"),
                    self._float_parameter(f"{component.lower()}_active_power_w"),
                ),
                self._float_parameter(f"{component.lower()}_min_voltage_v"),
                _integer(
                    self._parameters[f"{component.lower()}_priority"], "priority", None
                ),
            )
            for component in COMPONENTS
        )

    def _powered(self, component: str, demand: float, inputs: ModuleInputs) -> bool:
        grant = inputs.power_grants.get(f"COMM.{component}")
        if grant is None:
            raise ValueError(f"COMM.{component}: missing power grant")
        prefix = component.lower()
        if (
            grant.load_id != f"COMM.{component}"
            or grant.rail_id != self._parameters[f"{prefix}_rail_id"]
        ):
            raise ValueError(f"COMM.{component}: wrong power load or rail")
        return (
            grant.enabled
            and grant.voltage_v >= self._float_parameter(f"{prefix}_min_voltage_v")
            and grant.power_limit_w >= demand
        )

    def _fresh(self, port: PublicPort | None, k: int) -> bool:
        return (
            isinstance(port, PortMessage)
            and port.valid
            and port.available_t_s <= k
            and 0 <= k - port.sample_t_s <= self._int_parameter("max_input_age_s")
        )

    @staticmethod
    def _ports(
        sample: int,
        available: int,
        responsive: bool,
        mode: str,
        state: ModuleState,
        telemetry: Mapping[str, object] | None = None,
        uplink: tuple[Command, ...] = (),
        receipts: tuple[PacketReceipt, ...] = (),
    ) -> dict[str, PublicPort]:
        quality = Quality.VALID if responsive else Quality.INVALID
        ports: dict[str, PublicPort] = {
            "health": HealthReport(
                "COMM",
                sample,
                available,
                responsive,
                quality,
                "COMM",
                responsive,
                mode,
                _integer(state["heartbeat_counter"], "heartbeat_counter"),
                _integer(state["reset_count"], "reset_count"),
            ),
            "uplink_commands": PortMessage(
                "COMM", sample, available, responsive, quality, uplink
            ),
            # Receipts are simulator outcomes, including failure while unpowered.
            "downlink_receipts": PortMessage(
                "COMM", sample, available, True, Quality.VALID, receipts
            ),
        }
        if telemetry is not None:
            ports["telemetry"] = PortMessage(
                "COMM", sample, available, responsive, quality, telemetry
            )
        return ports

    def step(
        self, context: StepContext, inputs: ModuleInputs, faults: FaultContext
    ) -> StepResult:
        self._check_context(context, faults)
        if self._pending is not None:
            raise RuntimeError("commit or reset the staged COMM result before stepping")
        if set(inputs.power_grants) != set(self.POWER_PORTS):
            raise ValueError("COMM requires exactly its three power grants")
        k = context.t_s
        state = dict(self.get_state().state)
        events: list[Event] = []
        receipts: list[PacketReceipt] = []

        def event(kind: str, **details: object) -> None:
            events.append(
                Event(
                    f"COMM:{k}:{len(events)}", k, "COMM", "CIM", kind, "INFO", details
                )
            )

        visible = context.environment.ground_station_visible
        groundpass = visible is True
        reference_state = _mapping(state["reference"], "reference")
        state["reference"] = reference_state
        # CIM demand has no pass-mode branch. Evaluate it purely so commands
        # can update permissions before radio and thermal fault evaluation.
        raw = self._reference.channels(reference_state, k, groundpass)
        cim_w = self._reference.power(reference_state, k, raw)["CIM"]
        cim_powered = self._powered("CIM", cim_w, inputs)
        change = FaultManager.apply(
            faults,
            Hook.COMPONENT_STATE,
            "CIM",
            {
                "responsive": cim_powered,
                "entry": cim_powered
                and any(
                    spec.fault_type == "cim_reset"
                    and spec.fault_id in faults.entered_fault_ids
                    for spec in faults.active_specs
                ),
                "reset_requested": False,
            },
        )
        responsive = _boolean(change.effective_payload["responsive"], "responsive")
        effects = list(change.effects)
        queue = _mapping(state["queue"], "queue")

        def hardware_reset(reason: str) -> None:
            state["reset_count"] = _integer(state["reset_count"], "reset_count") + 1
            state["session_uptime_s"] = 0
            # FaultGenerator.CIMReset changes only count and session uptime.
            reset_state = _mapping(state["reference"], "reference")
            self._reference.reset_session(reset_state, k, reason)
            state["reference"] = reset_state
            event("hardware_reset", reason=reason)

        if cim_powered and state["last_cim_powered"] is False:
            hardware_reset("power_restored")
        if change.effective_payload["reset_requested"] is True:
            hardware_reset("fault_entry")
        handled = list(_strings(state["handled_command_ids"], "handled_command_ids"))
        pending = state["pending_commands"]
        assert isinstance(pending, tuple)
        commands: list[Command] = list(pending)
        pending_ids = {cmd.command_id for cmd in commands}
        for cmd in inputs.commands:
            if cmd.command_id in handled or cmd.command_id in pending_ids:
                event("command_rejected", command_id=cmd.command_id, reason="duplicate")
            else:
                commands.append(cmd)
                pending_ids.add(cmd.command_id)
        deferred: list[Command] = []
        receive: list[Command] = []
        for cmd in commands:
            reason = None
            if cmd.target != "COMM" or cmd.issued_t_s > k:
                reason = "misrouted_or_future_issue"
            elif cmd.expires_at_s is not None and k > cmd.expires_at_s:
                reason = "expired"
            elif cmd.execute_at_s > k:
                deferred.append(cmd)
                continue
            elif not responsive:
                reason = "cim_unavailable"
            elif cmd.kind == "set_radio":
                radio, enabled = cmd.payload.get("radio"), cmd.payload.get("enabled")
                if radio not in ("UHF", "SBAND") or type(enabled) is not bool:
                    reason = "invalid_radio_command"
                else:
                    state[f"{str(radio).lower()}_enabled"] = enabled
            elif cmd.kind == "reset_cim":
                hardware_reset("commanded_reset")
            elif cmd.kind == "receive_uplink":
                receive.append(cmd)
            else:
                reason = "unsupported_command"
            handled.append(cmd.command_id)
            if reason:
                event("command_rejected", command_id=cmd.command_id, reason=reason)
            elif cmd.kind != "receive_uplink":
                event("command_executed", command_id=cmd.command_id)

        reference = self._reference.prepare(
            state,
            k,
            groundpass,
            faults,
            inputs,
            lambda component, demand: self._powered(component, demand, inputs),
        )
        effects.extend(reference.effects)
        for kind, details in reference.events:
            event(kind, **details)
        powered = {"CIM": cim_powered}
        power = {"CIM": cim_w if cim_powered else 0.0}
        links: dict[str, bool] = {}
        for radio in ("UHF", "SBAND"):
            prefix = radio.lower()
            enabled = _boolean(state[f"{prefix}_enabled"], "radio enabled")
            nominal = reference.demand[radio]
            demand = nominal if enabled else 0
            rail_ready = self._powered(radio, demand, inputs)
            powered[radio] = enabled and rail_ready
            power[radio] = demand if powered[radio] else 0.0
            operational = reference.operational[radio] and not (
                radio == "SBAND" and reference.state["protection"]
            )
            link = FaultManager.apply(
                faults,
                Hook.LINK,
                radio,
                {
                    "available": responsive
                    and groundpass
                    and powered[radio]
                    and operational
                },
            )
            links[radio] = _boolean(link.effective_payload["available"], "available")
            effects.extend(link.effects)
        uplink: list[Command] = []
        uplink_ids = list(_strings(state["uplink_command_ids"], "uplink_command_ids"))
        for cmd in receive:
            decoded = cmd.payload.get("command")
            reason = None
            if not links["UHF"]:
                reason = "uhf_link_unavailable"
            elif not isinstance(decoded, Command) or decoded.target not in MODULE_ORDER:
                reason = "invalid_uplink"
            elif decoded.command_id in uplink_ids:
                reason = "duplicate_uplink"
            elif decoded.issued_t_s > k or (
                decoded.expires_at_s is not None and decoded.expires_at_s < k + 1
            ):
                reason = "invalid_uplink_time"
            else:
                uplink.append(decoded)
                uplink_ids.append(decoded.command_id)
            event(
                "command_rejected" if reason else "command_executed",
                command_id=cmd.command_id,
                **({"reason": reason} if reason else {}),
            )

        seen = list(_strings(state["seen_packet_ids"], "seen_packet_ids"))
        port = inputs.previous_ports.get("OBC", {}).get("downlink_packets")
        if self._fresh(port, k):
            assert isinstance(port, PortMessage)
            if not isinstance(port.payload, tuple):
                raise ValueError("OBC.downlink_packets requires a tuple of Packet")
            for packet in port.payload:
                if not isinstance(packet, Packet):
                    raise TypeError("OBC.downlink_packets requires Packet values")
                if packet.packet_id in seen:
                    continue
                seen.append(packet.packet_id)
                radio = packet.payload.get("radio", "SBAND")
                queued = sum(
                    _integer(_mapping(item, "entry")["remaining_bytes"], "remaining")
                    for item in queue.values()
                )
                reason = None
                if not responsive:
                    reason = "cim_unavailable"
                elif packet.created_t_s > k or radio not in ("UHF", "SBAND"):
                    reason = "invalid_packet"
                elif queued + packet.size_bytes > self._int_parameter(
                    "max_queue_bytes"
                ):
                    reason = "queue_full"
                if reason:
                    reference.state["rejected_bytes"] += packet.size_bytes
                    receipts.append(
                        PacketReceipt(packet.packet_id, "REJECTED", 0, k, reason)
                    )
                else:
                    reference.state["accepted_bytes"] += packet.size_bytes
                    queue[packet.packet_id] = {
                        "packet": packet,
                        "remaining_bytes": packet.size_bytes,
                        "radio": radio,
                    }
        elif port is not None:
            event(
                "input_ignored", port="OBC.downlink_packets", reason="invalid_or_stale"
            )
        capacity = {
            radio: self._int_parameter(f"{radio.lower()}_bytes_per_s")
            if links[radio]
            else 0
            for radio in ("UHF", "SBAND")
        }
        for key, value in tuple(queue.items()):
            entry = _mapping(value, "queue entry")
            packet, radio = entry["packet"], str(entry["radio"])
            assert isinstance(packet, Packet)
            if packet.destination not in (
                "ground",
                context.environment.ground_station_id,
            ):
                continue
            remaining = _integer(entry["remaining_bytes"], "remaining_bytes")
            sent = min(remaining, capacity[radio])
            if not sent:
                continue
            capacity[radio] -= sent
            reference.state["sent_bytes"] += sent
            remaining -= sent
            receipts.append(
                PacketReceipt(
                    key,
                    "DELIVERED" if remaining == 0 else "PARTIAL",
                    packet.size_bytes - remaining,
                    k,
                    "logical_link",
                )
            )
            if remaining:
                queue[key] = {**entry, "remaining_bytes": remaining}
            else:
                del queue[key]
        telemetry: dict[str, object] = {
            "groundpass": visible,
            "cim_responsive": responsive,
            "total_uptime_s": state["total_uptime_s"],
            "session_uptime_s": state["session_uptime_s"],
            "reset_count": state["reset_count"],
            "queue_remaining_bytes": sum(
                _integer(_mapping(item, "entry")["remaining_bytes"], "remaining")
                for item in queue.values()
            ),
            "uhf_temperature_deg_c": None,
        }
        draws: list[PowerDraw] = []
        for component in COMPONENTS:
            prefix = component.lower()
            grant = inputs.power_grants[f"COMM.{component}"]
            current = power[component] / grant.voltage_v if power[component] else 0.0
            telemetry.update(
                {
                    f"{prefix}_powered": powered[component],
                    f"{prefix}_supply_voltage_v": grant.voltage_v
                    if grant.enabled
                    else 0.0,
                    f"{prefix}_interval_mean_power_w": power[component],
                    f"{prefix}_interval_mean_current_a": current,
                }
            )
            if component != "CIM":
                telemetry[f"{prefix}_enabled"] = state[f"{prefix}_enabled"]
                telemetry[f"{prefix}_link_available"] = links[component]
            draws.append(
                PowerDraw(f"COMM.{component}", k, k + 1, power[component], current)
            )
        for node in THERMAL_NODES:
            field = f"{node}_temperature_deg_c"
            telemetry[field] = state[field]
        applied_ids = {effect.fault_id for effect in effects if effect.applied}
        for spec in faults.active_specs:
            if spec.fault_id in applied_ids:
                reference.state["recovery_pending"][spec.fault_id] = spec.fault_type
        observed, reference_quality = self._reference.observe(
            reference, state, k, visible, responsive, powered, faults
        )
        telemetry.update(observed)
        state["reference"] = reference.state
        if cim_powered:
            for key in ("total_uptime_s", "session_uptime_s"):
                state[key] = _integer(state[key], key) + 1
        if responsive:
            state["heartbeat_counter"] = (
                _integer(state["heartbeat_counter"], "heartbeat") + 1
            )
        state.update(
            last_cim_powered=cim_powered,
            handled_command_ids=tuple(handled),
            uplink_command_ids=tuple(uplink_ids),
            seen_packet_ids=tuple(seen),
            pending_commands=tuple(deferred),
            queue=queue,
        )
        operating_state = (
            "OFF" if not cim_powered else "NO_RESPONSE" if not responsive else "RUNNING"
        )
        quality = {
            key: Quality.UNSUPPORTED if value is None else Quality.VALID
            for key, value in telemetry.items()
        }
        quality.update(reference_quality)
        ports = self._ports(
            k,
            k + 1,
            responsive,
            operating_state,
            state,
            telemetry,
            tuple(uplink),
            tuple(receipts),
        )
        if reference.labels["CIM_NoResponseToEPS"]:
            times = reference.state["held_times"]
            sample = min(times.values()) if times else k
            ports["telemetry"] = PortMessage(
                "COMM", sample, k + 1, False, Quality.STALE, telemetry
            )
        self._pending = StepResult(
            "COMM",
            k,
            k + 1,
            telemetry,
            quality,
            state,
            ports,
            tuple(draws),
            tuple(events),
            tuple(effects),
            tuple(reference.detected),
        )
        return self._pending

    def commit(self, result: StepResult) -> ModuleSnapshot:
        if result is not self._pending:
            raise ValueError("COMM commit requires the exact staged result, once")
        self._snapshot = ModuleSnapshot(
            "COMM",
            result.state_t_s,
            result.next_state,
            result.next_ports,
            self.get_state().rng_state,
            self._config.schema_version,
        )
        self._pending = None
        return self._snapshot
