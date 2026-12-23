"""Metadata endpoints: model specs, methodology rules, and benchmark results (M28)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends

from app.deps import AppState, get_app_state
from app.schemas import (
    BenchmarkResultsResponse,
    MethodologyResponse,
    ModelSpecCatalogItem,
)
from modelroot.evidence.rules import RULE_SET_VERSION, RuleSet, get_rule_registry
from modelroot.hypotheses.registry import default_hypotheses
from modelroot.models.registry import list_model_specs

router = APIRouter(prefix="/api/v1", tags=["meta"])

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_DEFAULT_BENCHMARK_CANDIDATES: tuple[Path, ...] = (
    _REPO_ROOT / "benchmark" / "frozen" / "RESULTS.json",
    _REPO_ROOT / "benchmark" / "results" / "RESULTS.json",
)


def _json_safe_schema(value: Any) -> Any:
    """Convert Python type objects in adapter ``PARAM_SCHEMA`` dicts to JSON strings."""
    if isinstance(value, type):
        return value.__name__
    if isinstance(value, dict):
        return {k: _json_safe_schema(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe_schema(v) for v in value]
    return value


@router.get("/model-specs", response_model=list[ModelSpecCatalogItem])
def get_model_specs() -> list[ModelSpecCatalogItem]:
    """Return supported model algorithms, defaults, and parameter schemas."""
    return [
        ModelSpecCatalogItem(
            algorithm=item["algorithm"],
            defaults=item["defaults"],
            param_schema=_json_safe_schema(item["param_schema"]),
        )
        for item in list_model_specs()
    ]


@router.get("/methodology", response_model=MethodologyResponse)
def get_methodology() -> MethodologyResponse:
    """Return the versioned ModelRoot decision-rule registry as JSON."""
    # Ensure all built-in hypothesis modules are imported so rules are registered.
    default_hypotheses()
    rule_set = RuleSet(version=RULE_SET_VERSION)
    for rule in get_rule_registry():
        rule_set.add(rule)
    parsed: dict[str, Any] = json.loads(rule_set.to_json())
    return MethodologyResponse(
        rule_set_version=str(parsed["version"]),
        rules=parsed["rules"],
    )


def _is_threshold_artifact(path: Path, payload: dict[str, Any]) -> bool:
    """Guard against accidentally serving a frozen thresholds file as results."""
    name_lower = path.name.lower()
    if "threshold" in name_lower:
        return True
    return "frozen_hash" in payload and "thresholds" in payload and "headline" not in payload


@router.get("/benchmark/results", response_model=BenchmarkResultsResponse)
def get_benchmark_results(
    state: AppState = Depends(get_app_state),
) -> BenchmarkResultsResponse:
    """Serve frozen benchmark results JSON if configured/present, else empty state."""
    candidates: list[Path] = []
    if state.benchmark_results_path is not None:
        candidates.append(state.benchmark_results_path)
    candidates.extend(_DEFAULT_BENCHMARK_CANDIDATES)

    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            raw = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict):
            continue
        if _is_threshold_artifact(candidate, raw):
            continue
        return BenchmarkResultsResponse(
            available=True,
            source=candidate.name,
            results=raw,
        )

    return BenchmarkResultsResponse(available=False, source=None, results=None)
