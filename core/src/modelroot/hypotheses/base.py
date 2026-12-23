"""Hypothesis base class and supporting types (M9)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from modelroot.config.thresholds import Thresholds
from modelroot.evidence.rules import make_evidence_id
from modelroot.schemas.common import EvidenceKind, HypothesisType
from modelroot.schemas.evidence import Evidence
from modelroot.schemas.hypothesis import HypothesisResult, TriggerResult


def _safe_evidence_float(value: float) -> float:
    f = float(value)
    return f if math.isfinite(f) else 0.0


@dataclass
class HypothesisContext:
    """Context passed to each hypothesis during an analysis run.

    Attributes:
        split: The data split.
        baseline_run: The fitted baseline run.
        config: The analysis configuration.
        col_types: Column type mapping for model instantiation.
        seeds: Seed manager for reproducible randomness.
        thresholds: Numerical thresholds for decisions.
        budget_check: Optional zero-arg callable checking wall-clock budget.
        evidence: Collected :class:`Evidence` items emitted during hypothesis evaluation.
    """

    split: Any  # SplitData
    baseline_run: Any  # BaselineRun
    config: Any  # AnalysisConfig
    col_types: dict[str, str]
    seeds: Any  # SeedManager
    thresholds: Thresholds | None = None
    budget_check: Callable[[], None] | None = None
    evidence: list[Evidence] = field(default_factory=list)

    def seed_for(self, *parts: str) -> int:
        """Derive a deterministic integer seed for the given component/step."""
        name = ":".join(parts) if parts else "default"
        if hasattr(self.seeds, "spawn"):
            return int(self.seeds.spawn(name))
        return int(self.config.seed if self.config else 0)

    def add_evidence(self, item: Evidence) -> Evidence:
        """Append *item* if its ID has not yet been recorded, preserving first-seen order."""
        for existing in self.evidence:
            if existing.id == item.id:
                return existing
        self.evidence.append(item)
        return item

    def record_evidence(
        self,
        name: str,
        value: float,
        method: str,
        *,
        kind: EvidenceKind = EvidenceKind.diagnostic,
        ci_low: float | None = None,
        ci_high: float | None = None,
        n: int | None = None,
        hint: str | None = None,
        experiment_id: str | None = None,
    ) -> str:
        """Hash an evidence ID via ``make_evidence_id`` and record the matching ``Evidence``."""
        eid = make_evidence_id(name, value, method, experiment_id)
        val_f = _safe_evidence_float(value)

        safe_ci_low: float | None = None
        safe_ci_high: float | None = None
        if ci_low is not None and ci_high is not None:
            cl = float(ci_low)
            ch = float(ci_high)
            if math.isfinite(cl) and math.isfinite(ch) and cl <= ch:
                safe_ci_low = cl
                safe_ci_high = ch

        ev = Evidence(
            id=eid,
            kind=kind,
            name=name,
            value=val_f,
            ci_low=safe_ci_low,
            ci_high=safe_ci_high,
            n=n,
            method=method,
            hint=hint if hint is not None else f"{name}={val_f:.4f}",
            experiment_id=experiment_id,
        )
        self.add_evidence(ev)
        return eid


def record_ctx_evidence(
    ctx: Any,
    name: str,
    value: float,
    method: str,
    *,
    kind: EvidenceKind = EvidenceKind.diagnostic,
    ci_low: float | None = None,
    ci_high: float | None = None,
    n: int | None = None,
    hint: str | None = None,
    experiment_id: str | None = None,
) -> str:
    """Record evidence on *ctx* when supported, always returning the exact ``make_evidence_id``."""
    if hasattr(ctx, "record_evidence"):
        return str(
            ctx.record_evidence(
                name=name,
                value=value,
                method=method,
                kind=kind,
                ci_low=ci_low,
                ci_high=ci_high,
                n=n,
                hint=hint,
                experiment_id=experiment_id,
            )
        )
    return make_evidence_id(name, value, method, experiment_id)


@dataclass(frozen=True)
class Applicability:
    """Whether a hypothesis is applicable to this analysis.

    Attributes:
        applicable: ``True`` if the hypothesis should run.
        reason: Why it is not applicable (if ``applicable`` is ``False``).
    """

    applicable: bool
    reason: str = ""


class Hypothesis(ABC):
    """Abstract base class for all ModelRoot hypotheses.

    Every concrete hypothesis must implement ``applicable``, ``trigger``,
    ``plan`` and ``evaluate``.  The ``detector_flag`` method is used in
    detector-only ablation mode.
    """

    type: HypothesisType

    @abstractmethod
    def applicable(self, ctx: HypothesisContext) -> Applicability:
        """Return whether this hypothesis should run for the given context.

        Args:
            ctx: Current analysis context.

        Returns:
            :class:`Applicability` with flag and optional reason.
        """

    @abstractmethod
    def trigger(self, ctx: HypothesisContext) -> TriggerResult:
        """Run the cheap trigger check and return diagnostic evidence.

        Args:
            ctx: Current analysis context.

        Returns:
            :class:`TriggerResult` indicating whether the trigger fired.
        """

    @abstractmethod
    def plan(
        self,
        ctx: HypothesisContext,
        trigger: TriggerResult,
    ) -> list[Any]:  # list[ExperimentSpec]
        """Return the list of experiments to run given the trigger result.

        Args:
            ctx: Current analysis context.
            trigger: Result from the trigger check.

        Returns:
            List of :class:`ExperimentSpec` objects.
        """

    @abstractmethod
    def evaluate(
        self,
        ctx: HypothesisContext,
        trigger: TriggerResult,
        results: list[Any],  # list[ExperimentResult]
    ) -> list[HypothesisResult]:
        """Produce verdict(s) from trigger and experiment results.

        Args:
            ctx: Current analysis context.
            trigger: Result from the trigger check.
            results: List of experiment results (may be empty).

        Returns:
            List of :class:`HypothesisResult` objects (one per sub-claim).
        """

    def detector_flag(self, trigger: TriggerResult) -> bool:
        """Return whether this hypothesis should be flagged in detector-only mode.

        Defaults to ``trigger.fired``; hypotheses may override for finer control.

        Args:
            trigger: Result from the trigger check.

        Returns:
            ``True`` if the hypothesis would be flagged.
        """
        return trigger.fired
