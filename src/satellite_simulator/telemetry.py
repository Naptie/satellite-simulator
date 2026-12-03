"""Merged telemetry and explicit, opt-in export adapters."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO, cast, overload

import numpy as np

from .faults import FaultStepRecord
from .interfaces import (
    SCHEMA_VERSION,
    AttitudeTruth,
    Message,
    PowerDraw,
    PowerGrantSet,
    StepContext,
    StepResult,
    require_int,
    require_number,
)


def _metadata_path(path: Path) -> Path:
    return path.with_suffix(".metadata.json")


@overload
def json_value(value: Mapping[str, object]) -> dict[str, Any]: ...
@overload
def json_value(value: object) -> Any: ...
def json_value(value: object) -> Any:
    if isinstance(value, Mapping):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items: list[Any] = [json_value(item) for item in value]
        return sorted(items)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return value.name
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if not isinstance(value, type) and is_dataclass(value):
        return {
            field.name: json_value(getattr(value, field.name))
            for field in fields(value)
        }
    return value


def _json(value: object) -> str:
    return json.dumps(json_value(value), sort_keys=True, allow_nan=False)


@dataclass(frozen=True, slots=True)
class OutputConfig:
    path: Path | None = None
    overwrite: bool = False
    buffer_rows: int = 128
    debug_truth: bool = False

    def __post_init__(self):
        require_int(self.buffer_rows, "buffer_rows", minimum=1)
        if self.path is not None:
            path = Path(self.path).absolute()
            if path.suffix.lower() != ".jsonl":
                raise ValueError("telemetry output must be a .jsonl file")
            object.__setattr__(self, "path", path)
        if type(self.overwrite) is not bool or type(self.debug_truth) is not bool:
            raise ValueError("output switches must be Boolean")


Schema = tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True, slots=True)
class OutputSnapshot:
    next_step: int = 0
    schema: Schema | None = None


@dataclass(frozen=True, slots=True)
class PreparedRow:
    step_index: int
    schema: Schema
    record: dict[str, Any]
    line: str | None


class TelemetryWriter:
    def __init__(self, config: OutputConfig, metadata: Mapping[str, object]):
        self.config = config
        self.metadata = json_value(metadata)
        self._cursor = OutputSnapshot()
        self._file: TextIO | None = None
        self._buffer: list[str] = []
        self._closed = False
        self._failed = False
        if config.path is not None:
            self._check_path(config.path)

    @property
    def metadata_path(self) -> Path | None:
        return (
            _metadata_path(self.config.path) if self.config.path is not None else None
        )

    @property
    def paths(self) -> tuple[Path, ...]:
        if self._cursor.next_step and self.config.path is not None:
            return self.config.path, _metadata_path(self.config.path)
        return ()

    def _check_path(self, path: Path) -> None:
        if not path.parent.is_dir():
            raise FileNotFoundError(f"output directory does not exist: {path.parent}")
        for candidate in (path, _metadata_path(path)):
            if (
                candidate.is_symlink()
                or candidate.exists()
                and (not self.config.overwrite or not candidate.is_file())
            ):
                raise FileExistsError(
                    f"refusing to write existing output path: {candidate}"
                )

    def prepare(
        self,
        context: StepContext,
        results: Sequence[StepResult],
        fault_record: FaultStepRecord,
        power: PowerGrantSet,
        draws: Sequence[PowerDraw],
    ) -> PreparedRow:
        if self._closed or self._failed or context.step_index != self._cursor.next_step:
            raise RuntimeError("telemetry requires the next unopened master step")
        schema = tuple(
            (result.module_id, tuple(sorted(result.telemetry))) for result in results
        )
        if self._cursor.schema is not None and schema != self._cursor.schema:
            raise ValueError("module telemetry schema changed within the run")
        values, quality, messages = {}, {}, {}
        t_s = context.t_s
        for result in results:
            module = result.module_id
            for key, value in result.telemetry.items():
                values[f"{module}.{key}"] = value
                quality[f"{module}.{key}"] = result.quality[key]
            for key, port in result.next_ports.items():
                if isinstance(port, Message):
                    messages[f"{module}.{key}"] = {
                        "source": port.source,
                        "sample_t_s": port.sample_t_s,
                        "available_t_s": port.available_t_s,
                        "valid": port.valid,
                        "quality": port.quality,
                    }
        record = {
            "run_id": context.run_id,
            "step_index": context.step_index,
            "t_s": t_s,
            "timestamp_utc": context.timestamp_utc,
            "timestamp_unix_s": context.timestamp_utc.timestamp(),
            "interval_start_s": t_s,
            "interval_end_s": t_s + 1,
            "telemetry": values,
            "quality": quality,
            "messages": messages,
            "power": {"plan": power, "draws": draws},
            "faults": {
                "scheduled_active_fault_ids": fault_record.scheduled_active_fault_ids,
                "applied_fault_ids": fault_record.applied_fault_ids,
                "detected_fault_ids": fault_record.detected_fault_ids,
                "labels": fault_record.labels,
                "effects": fault_record.effects,
            },
            "events": [
                *fault_record.events,
                *(event for result in results for event in result.events),
            ],
        }
        if self.config.debug_truth:
            record["truth"] = {
                "environment_at_k": context.environment,
                "attitude_at_k_plus_1": next(
                    (
                        port
                        for result in results
                        for port in result.next_ports.values()
                        if isinstance(port, AttitudeTruth)
                    ),
                    None,
                ),
            }
        record = json_value(record)
        line = _json(record) + "\n" if self.config.path is not None else None
        return PreparedRow(context.step_index, schema, record, line)

    def write(self, row: PreparedRow) -> None:
        if self._closed or row.step_index != self._cursor.next_step:
            raise RuntimeError("telemetry row is out of order or the writer is closed")
        if row.line is not None:
            path = self.config.path
            if path is None:
                raise RuntimeError("telemetry row has a line but output is disabled")
            if self._file is None:
                self._check_path(path)
                mode = "w" if self.config.overwrite else "x"
                with _metadata_path(path).open(mode, encoding="utf-8") as file:
                    file.write(
                        _json(
                            {
                                **self.metadata,
                                "interface_version": SCHEMA_VERSION,
                                "format": "jsonl",
                                "telemetry_schema": dict(row.schema),
                            }
                        )
                        + "\n"
                    )
                self._file = path.open(mode, encoding="utf-8", newline="\n")
            self._buffer.append(row.line)
            if len(self._buffer) >= self.config.buffer_rows:
                self.flush()
        self._cursor = OutputSnapshot(row.step_index + 1, row.schema)

    def flush(self) -> None:
        if self._file is not None and not self._failed:
            lines, self._buffer = self._buffer, []
            try:
                self._file.writelines(lines)
                self._file.flush()
            except OSError:
                self._failed = True
                raise

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.flush()
        finally:
            self._closed = True
            if self._file is not None:
                self._file.close()

    def snapshot(self) -> OutputSnapshot:
        return self._cursor

    def validate_restore(self, snapshot: OutputSnapshot) -> None:
        if (
            self._closed
            or self._failed
            or (self.config.path is not None and snapshot != self._cursor)
        ):
            raise ValueError(
                "cannot restore an output cursor that differs from the open export"
            )

    def restore(self, snapshot: OutputSnapshot) -> None:
        self.validate_restore(snapshot)
        self._cursor = snapshot


_LEGACY_INDEX = ("run_id", "step_index", "t_s", "timestamp_utc", "timestamp_unix_s")


@dataclass(frozen=True, slots=True)
class LegacyColumn:
    name: str
    source_field: str
    source_unit: str
    target_unit: str
    scale: float = 1.0
    offset: float = 0.0
    active_low: bool = False
    source_frame: str | None = None
    target_frame: str | None = None
    transform: Callable[[object, Mapping[str, object]], object] | None = None

    def __post_init__(self):
        if not all((self.name, self.source_field, self.source_unit, self.target_unit)):
            raise ValueError("legacy mapping requires field names and units")
        require_number(self.scale, "legacy scale")
        require_number(self.offset, "legacy offset")
        arithmetic = self.scale != 1 or self.offset != 0
        if (
            (self.source_frame is None) != (self.target_frame is None)
            or (self.source_frame != self.target_frame and self.transform is None)
            or (
                self.source_unit != self.target_unit
                and not arithmetic
                and self.transform is None
            )
            or (self.active_low and (arithmetic or self.transform is not None))
        ):
            raise ValueError(
                f"{self.name}: ambiguous legacy unit, frame or switch conversion"
            )

    def value(self, record: Mapping[str, object]):
        if self.source_field in _LEGACY_INDEX:
            value = record[self.source_field]
        else:
            fields = cast(Mapping[str, object], record["telemetry"])
            if self.source_field not in fields:
                raise ValueError(
                    f"{self.name}: missing source field {self.source_field}"
                )
            value = fields[self.source_field]
        if value is None:
            return None
        if self.active_low:
            if type(value) is not bool:
                raise ValueError(
                    f"{self.name}: active-low mapping requires a Boolean source"
                )
            return int(not value)
        if self.transform is not None:
            value = self.transform(value, record)
        if self.scale != 1 or self.offset != 0:
            number = cast(float, value)
            require_number(number, self.source_field)
            value = number * self.scale + self.offset
        return value


class LegacyCsvAdapter:
    def __init__(self, columns: Sequence[LegacyColumn]):
        self.columns = tuple(columns)
        self.fieldnames = _LEGACY_INDEX + tuple(column.name for column in self.columns)
        if len(set(self.fieldnames)) != len(self.fieldnames):
            raise ValueError(
                "legacy mapping must not reuse a master index or another column"
            )

    def write(self, stream: TextIO, records: Iterable[Mapping[str, object]]) -> None:
        writer = csv.writer(stream)
        writer.writerow(self.fieldnames)
        for record in records:
            writer.writerow(
                [
                    *(record[key] for key in _LEGACY_INDEX),
                    *(column.value(record) for column in self.columns),
                ]
            )
