"""Offline orbit, illumination, geomagnetic field and station geometry."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime
from hashlib import file_digest
from importlib.metadata import version
from math import asin, cos, pi, sin
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from .interfaces import (
    Quality,
    Vector,
    require_int,
    require_number,
    require_utc,
    unit_vector,
    vector,
)

_ORBIT_VECTORS = (
    "position_teme_m",
    "velocity_teme_m_s",
    "position_gcrf_m",
    "velocity_gcrf_m_s",
    "position_itrf_m",
    "velocity_itrf_m_s",
    "magnetic_field_gcrf_t",
)
_STATION_FIELDS = (
    "ground_station_id",
    "ground_station_visible",
    "range_m",
    "elevation_rad",
)
_ORBIT_FIELDS = (*_ORBIT_VECTORS[:-1], "sun_direction_gcrf_unit", "eclipse")


@dataclass(frozen=True, slots=True)
class EnvironmentState:
    t_s: int
    timestamp_utc: datetime
    position_teme_m: Vector | None = None
    velocity_teme_m_s: Vector | None = None
    position_gcrf_m: Vector | None = None
    velocity_gcrf_m_s: Vector | None = None
    position_itrf_m: Vector | None = None
    velocity_itrf_m_s: Vector | None = None
    sun_direction_gcrf_unit: Vector | None = None
    magnetic_field_gcrf_t: Vector | None = None
    eclipse: bool | None = None
    ground_station_id: str | None = None
    ground_station_visible: bool | None = None
    range_m: float | None = None
    elevation_rad: float | None = None
    solar_irradiance_w_m2: float | None = None

    def __post_init__(self):
        require_int(self.t_s, "environment t_s", minimum=0)
        require_utc(self.timestamp_utc)
        for name in _ORBIT_VECTORS:
            if (value := getattr(self, name)) is not None:
                object.__setattr__(self, name, vector(value, name))
        if self.sun_direction_gcrf_unit is not None:
            name = "sun_direction_gcrf_unit"
            object.__setattr__(
                self,
                name,
                unit_vector(
                    self.sun_direction_gcrf_unit, name, length=3, tolerance=1e-12
                ),
            )
        for name in ("eclipse", "ground_station_visible"):
            if (value := getattr(self, name)) is not None and type(value) is not bool:
                raise ValueError(f"{name} must be Boolean or unsupported")
        for name in ("range_m", "solar_irradiance_w_m2"):
            if (value := getattr(self, name)) is not None:
                require_number(value, name, minimum=0)
        if self.elevation_rad is not None:
            require_number(self.elevation_rad, "elevation_rad")
            if abs(self.elevation_rad) > pi / 2:
                raise ValueError("elevation_rad is outside [-pi/2, pi/2]")

    @property
    def quality(self) -> Mapping[str, Quality]:
        return MappingProxyType(
            {
                item.name: Quality.UNSUPPORTED
                if getattr(self, item.name) is None
                else Quality.VALID
                for item in fields(self)
                if item.name not in ("t_s", "timestamp_utc")
            }
        )


@dataclass(frozen=True, slots=True)
class GroundStation:
    station_id: str
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    min_elevation_deg: float

    def __post_init__(self):
        for name in (
            "latitude_deg",
            "longitude_deg",
            "altitude_m",
            "min_elevation_deg",
        ):
            require_number(getattr(self, name), name)
        if (
            not self.station_id
            or abs(self.latitude_deg) > 90
            or abs(self.longitude_deg) > 180
            or not -90 <= self.min_elevation_deg <= 90
        ):
            raise ValueError("invalid station ID, coordinates or elevation mask")


@dataclass(frozen=True, slots=True)
class EnvironmentConfig:
    tle_lines: tuple[str, str] | None = None
    earth_radius_m: float | None = None
    eclipse_margin_m: float = 0.0
    ground_station: GroundStation | None = None
    iers_b_path: Path | None = None
    igrf_coefficients_path: Path | None = None
    solar_irradiance_w_m2: float | None = None
    parameter_sources: Mapping[str, str] | None = None

    def __post_init__(self):
        require_number(self.eclipse_margin_m, "eclipse_margin_m", minimum=0)
        if self.solar_irradiance_w_m2 is not None:
            require_number(
                self.solar_irradiance_w_m2, "solar_irradiance_w_m2", minimum=0
            )
        sources = dict(self.parameter_sources or {})
        object.__setattr__(self, "parameter_sources", MappingProxyType(sources))
        for name in ("iers_b_path", "igrf_coefficients_path"):
            if (path := getattr(self, name)) is not None:
                object.__setattr__(self, name, Path(path).resolve())
        if self.tle_lines is None:
            if any(
                value is not None
                for value in (
                    self.earth_radius_m,
                    self.ground_station,
                    self.iers_b_path,
                    self.igrf_coefficients_path,
                )
            ):
                raise ValueError("physical environment data require a local TLE")
        else:
            lines = tuple(self.tle_lines)
            if (
                len(lines) != 2
                or not lines[0].startswith("1 ")
                or not lines[1].startswith("2 ")
                or any(len(line) != 69 or not line.isascii() for line in lines)
                or lines[0][2:7] != lines[1][2:7]
            ):
                raise ValueError(
                    "tle_lines must be two matching 69-character TLE lines"
                )
            object.__setattr__(self, "tle_lines", lines)
            if self.earth_radius_m is None:
                raise ValueError("earth_radius_m must be positive")
            require_number(self.earth_radius_m, "earth_radius_m", minimum=0)
            if not self.earth_radius_m:
                raise ValueError("earth_radius_m must be positive")
        required_sources = {
            name
            for name in (
                "tle_lines",
                "earth_radius_m",
                "ground_station",
                "solar_irradiance_w_m2",
            )
            if getattr(self, name) is not None
        }
        if self.eclipse_margin_m:
            required_sources.add("eclipse_margin_m")
        if any(not sources.get(name) for name in required_sources):
            raise ValueError(
                "environment configuration is missing parameter provenance"
            )


def _file_metadata(path: Path) -> dict[str, str]:
    with path.open("rb") as file:
        return {"name": path.name, "sha256": file_digest(file, "sha256").hexdigest()}


def _enu_axes(
    latitude_rad: float, longitude_rad: float
) -> tuple[Vector, Vector, Vector]:
    slat, clat = sin(latitude_rad), cos(latitude_rad)
    slon, clon = sin(longitude_rad), cos(longitude_rad)
    return (
        np.array([-slon, clon, 0.0]),
        np.array([-slat * clon, -slat * slon, clat]),
        np.array([clat * clon, clat * slon, slat]),
    )


# Astropy resolves representations dynamically, so static checkers cannot see these attributes.
def _xyz(coordinate: Any, unit: Any) -> Vector:
    return np.asarray(coordinate.cartesian.xyz.to_value(unit), dtype=np.float64)


def _d_xyz(coordinate: Any, unit: Any) -> Vector:
    return np.asarray(coordinate.velocity.d_xyz.to_value(unit), dtype=np.float64)


class Environment:
    """SGP4 plus same-epoch frame transforms, or explicitly unsupported stub fields."""

    def initialize(self, config: EnvironmentConfig) -> None:
        metadata: dict[str, object] = {
            "model_id": "unsupported-stub"
            if config.tle_lines is None
            else "sgp4-astropy-igrf",
            "numpy": version("numpy"),
        }
        self._station = None
        self._igrf_range = None
        if config.tle_lines is not None:
            from astropy.coordinates import EarthLocation
            from astropy.utils import iers
            from sgp4.api import Satrec
            from sgp4.io import verify_checksum

            verify_checksum(*config.tle_lines)
            self._sat = Satrec.twoline2rv(*config.tle_lines)
            iers_path = config.iers_b_path or Path(iers.IERS_B_FILE)
            self._iers = iers.IERS_B.open(str(iers_path))
            metadata.update(
                astropy=version("astropy"),
                sgp4=version("sgp4"),
                pyerfa=version("pyerfa"),
                iers_b=_file_metadata(iers_path),
            )
            if (station := config.ground_station) is not None:
                loc = EarthLocation.from_geodetic(
                    station.longitude_deg, station.latitude_deg, station.altitude_m
                )
                self._station = np.array([axis.value for axis in loc.geocentric])
                self._station_up = _enu_axes(loc.lat.rad, loc.lon.rad)[2]
            if (coefficients := config.igrf_coefficients_path) is not None:
                from ppigrf.ppigrf import read_shc

                g, _ = read_shc(str(coefficients))
                epochs: Any = g.index
                self._igrf_range = (
                    epochs[0].to_pydatetime(),
                    epochs[-1].to_pydatetime(),
                )
                metadata.update(
                    ppigrf=version("ppigrf"), igrf=_file_metadata(coefficients)
                )
        self.config = config
        self.metadata = MappingProxyType(metadata)

    @property
    def supported_fields(self) -> frozenset[str]:
        names = set()
        if self.config.tle_lines is not None:
            names.update(_ORBIT_FIELDS)
        if self._station is not None:
            names.update(_STATION_FIELDS)
        if self._igrf_range is not None:
            names.add("magnetic_field_gcrf_t")
        if self.config.solar_irradiance_w_m2 is not None:
            names.add("solar_irradiance_w_m2")
        return frozenset(names)

    def sample(self, t_s: int, timestamp_utc: datetime) -> EnvironmentState:
        require_int(t_s, "environment t_s", minimum=0)
        require_utc(timestamp_utc)
        values: dict[str, Any] = {
            "solar_irradiance_w_m2": self.config.solar_irradiance_w_m2
        }
        if self.config.tle_lines is not None:
            values.update(self._sample_orbit(timestamp_utc))
        return EnvironmentState(t_s, timestamp_utc, **values)

    def _sample_orbit(self, timestamp_utc: datetime) -> dict[str, Any]:
        from astropy import units as u
        from astropy.coordinates import (
            GCRS,
            ITRS,
            TEME,
            CartesianDifferential,
            CartesianRepresentation,
            EarthLocation,
            get_sun,
        )
        from astropy.time import Time
        from astropy.utils import iers
        from sgp4.api import SGP4_ERRORS

        with (
            iers.conf.set_temp("auto_download", False),
            iers.conf.set_temp("iers_degraded_accuracy", "error"),
            iers.earth_orientation_table.set(self._iers),
        ):
            when = Time(timestamp_utc, scale="utc")
            error, position, velocity = self._sat.sgp4(when.jd1, when.jd2)
            if error:
                raise ValueError(
                    f"SGP4 at {timestamp_utc.isoformat()}: {SGP4_ERRORS[error]}"
                )
            teme = TEME(
                CartesianRepresentation(
                    position * u.km,
                    differentials=CartesianDifferential(velocity * u.km / u.s),
                ),
                obstime=when,
            )
            itrs = teme.transform_to(ITRS(obstime=when))
            gcrs = itrs.transform_to(GCRS(obstime=when))
            p_gcrf = _xyz(gcrs, u.m)
            p_itrf = _xyz(itrs, u.m)
            to_sun = _xyz(get_sun(when), u.m) - p_gcrf
            sun_distance = float(np.linalg.norm(to_sun))
            sun_unit = to_sun / sun_distance
            closest = float(-p_gcrf @ sun_unit)
            ray_height = float(np.linalg.norm(p_gcrf + closest * sun_unit))
            # Validated in EnvironmentConfig whenever a TLE is configured.
            earth_radius_m = cast(float, self.config.earth_radius_m)
            eclipse = bool(
                0 < closest < sun_distance
                and ray_height < earth_radius_m + self.config.eclipse_margin_m
            )
            values: dict[str, Any] = {
                "position_teme_m": _xyz(teme, u.m),
                "velocity_teme_m_s": _d_xyz(teme, u.m / u.s),
                "position_gcrf_m": p_gcrf,
                "velocity_gcrf_m_s": _d_xyz(gcrs, u.m / u.s),
                "position_itrf_m": p_itrf,
                "velocity_itrf_m_s": _d_xyz(itrs, u.m / u.s),
                "sun_direction_gcrf_unit": sun_unit,
                "eclipse": eclipse,
            }
            station = self.config.ground_station
            if station is not None and self._station is not None:
                line = p_itrf - self._station
                distance = float(np.linalg.norm(line))
                if distance == 0:
                    raise ValueError("station and satellite positions coincide")
                elevation = asin(
                    float(np.clip(line @ self._station_up / distance, -1.0, 1.0))
                )
                values.update(
                    ground_station_id=station.station_id,
                    range_m=distance,
                    elevation_rad=elevation,
                    ground_station_visible=bool(
                        elevation >= np.deg2rad(station.min_elevation_deg)
                    ),
                )
            if self._igrf_range is not None:
                from ppigrf import igrf

                date = timestamp_utc.replace(tzinfo=None)
                if not self._igrf_range[0] <= date <= self._igrf_range[1]:
                    raise ValueError(
                        f"IGRF coefficients do not cover {timestamp_utc.isoformat()}"
                    )
                loc: Any = EarthLocation.from_geocentric(*p_itrf, unit=u.m)
                components = igrf(
                    loc.lon.deg,
                    loc.lat.deg,
                    loc.height.to_value(u.km),
                    date,
                    coeff_fn=str(self.config.igrf_coefficients_path),
                )
                enu = (
                    np.array([float(component.item()) for component in components])
                    * 1e-9
                )
                b_itrf = enu @ np.array(_enu_axes(loc.lat.rad, loc.lon.rad))
                field = ITRS(
                    CartesianRepresentation(b_itrf * u.T), obstime=when
                ).transform_to(GCRS(obstime=when))
                values["magnetic_field_gcrf_t"] = _xyz(field, u.T)
        return values
