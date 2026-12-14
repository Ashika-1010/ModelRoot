"""Results I/O and JSONL serialization (M12).

Provides streaming serialization and deserialization for benchmark specifications,
ground-truth records, scenario results, and paired benchmark records.
"""

from __future__ import annotations

import json
import os
import re
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from modelroot_bench.scenario import BenchmarkRecord

T = TypeVar("T", bound=BaseModel)


def write_jsonl(records: Iterable[Any], path: str | Path) -> None:
    """Write records to a JSONL file.

    Each record can be a Pydantic model, a dataclass, or a dict.

    Args:
        records: Iterable of objects to serialize.
        path: Destination path.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            if isinstance(rec, BaseModel):
                line = rec.model_dump_json()
            elif isinstance(rec, dict):
                line = json.dumps(rec)
            elif hasattr(rec, "__dict__"):
                line = json.dumps(rec.__dict__)
            else:
                line = json.dumps(rec)
            f.write(line + "\n")


def read_jsonl(path: str | Path, model_cls: type[T] | None = None) -> list[Any]:
    """Read records from a JSONL file.

    Args:
        path: Source file path.
        model_cls: Optional Pydantic model class to validate and instantiate.
            If None and model_cls is omitted, lines are returned as dicts.

    Returns:
        List of parsed models or dictionaries.
    """
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {in_path}")

    records: list[Any] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line_str = line.strip()
            if not line_str:
                continue
            try:
                data = json.loads(line_str)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {in_path}: {exc}") from exc

            if model_cls is not None:
                records.append(model_cls.model_validate(data))
            else:
                records.append(data)
    return records


def read_benchmark_records(path: str | Path) -> list[BenchmarkRecord]:
    """Convenience helper to read a JSONL file as a list of :class:`BenchmarkRecord`."""
    return read_jsonl(path, model_cls=BenchmarkRecord)


def _serialize_record_line(rec: Any) -> str:
    """Serialize a single benchmark record to a compact JSON string."""
    if isinstance(rec, BaseModel):
        return rec.model_dump_json()
    if isinstance(rec, dict):
        return json.dumps(rec)
    if hasattr(rec, "__dict__"):
        return json.dumps(rec.__dict__)
    return json.dumps(rec)


def append_jsonl_record(record: Any, path: str | Path) -> None:
    """Append one record to a JSONL file and flush immediately for crash safety.

    Args:
        record: Record object (Pydantic model, dict, or serializable object).
        path: Destination JSONL path.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    line = _serialize_record_line(record) + "\n"
    with out_path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def rewrite_jsonl_atomic(records: Iterable[Any], path: str | Path) -> None:
    """Atomically write records to a JSONL file via temporary file and ``os.replace``.

    Args:
        records: Records to write.
        path: Destination JSONL path.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(_serialize_record_line(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _is_truncated_trailing_json(raw_text: str, line_str: str, exc: json.JSONDecodeError) -> bool:
    """Return True only when *line_str* is a truncated JSON object prefix at EOF."""
    if raw_text.endswith(("\n", "\r")):
        return False
    if not line_str.startswith("{"):
        return False
    if exc.pos >= len(line_str):
        return True
    if exc.msg.startswith("Unterminated string"):
        return True
    tail = line_str[exc.pos :]
    if any(lit.startswith(tail) and len(tail) < len(lit) for lit in ("true", "false", "null")):
        return True
    if tail == "-" and exc.msg == "Expecting value":
        return True
    if tail in {"e", "e+", "e-", "E", "E+", "E-"} and re.search(r"\d$", line_str[: exc.pos]):
        return True
    return tail == "." and bool(re.search(r"(?:^|[^\d.])\d+$", line_str[: exc.pos]))


def load_resumable_records(path: str | Path) -> tuple[list[BenchmarkRecord], int]:
    """Load deduplicated completed records from an existing JSONL file for resume.

    Safely handles:
    - Non-existent or empty files (returns ``([], 0)``).
    - A genuinely truncated final JSON object prefix at EOF left by an abrupt kill
      (discards only an incomplete unterminated trailing prefix with a warning; interior
      JSON errors, complete malformed JSON lines, and complete JSON lines failing record
      validation raise ``ValueError``).
    - Repeated scenario IDs (keeps the latest completed record per scenario ID).
    - Prior ``status == 'error'`` records (not counted as completed so they can
      be retried on resume without leaving duplicate IDs).

    Args:
        path: Path to an existing or non-existent JSONL output file.

    Returns:
        Tuple of ``(completed_records, discarded_count)`` where ``completed_records``
        contains unique completed :class:`BenchmarkRecord` instances in first-seen
        order (updated with latest completed value on duplicates).
    """
    in_path = Path(path)
    if not in_path.exists():
        return [], 0

    raw_text = in_path.read_text(encoding="utf-8")
    raw_lines = raw_text.splitlines()
    non_empty_indices = [idx for idx, line in enumerate(raw_lines) if line.strip()]
    if not non_empty_indices:
        return [], 0

    last_non_empty_idx = non_empty_indices[-1]
    completed_by_id: dict[str, BenchmarkRecord] = {}
    discarded = 0

    for idx in non_empty_indices:
        line_str = raw_lines[idx].strip()
        is_last = idx == last_non_empty_idx
        try:
            data = json.loads(line_str)
        except json.JSONDecodeError as exc:
            if is_last and _is_truncated_trailing_json(raw_text, line_str, exc):
                warnings.warn(
                    f"Discarding incomplete trailing line {idx + 1} in {in_path}: {exc}",
                    stacklevel=2,
                )
                discarded += 1
                continue
            raise ValueError(f"Invalid record on line {idx + 1} of {in_path}: {exc}") from exc

        try:
            rec = BenchmarkRecord.model_validate(data)
        except ValidationError as exc:
            raise ValueError(f"Invalid record on line {idx + 1} of {in_path}: {exc}") from exc

        if rec.result is not None and rec.result.status == "completed":
            if rec.spec.id in completed_by_id:
                discarded += 1
            completed_by_id[rec.spec.id] = rec
        else:
            discarded += 1

    return list(completed_by_id.values()), discarded
