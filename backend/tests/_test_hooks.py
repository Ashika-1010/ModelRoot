"""Subprocess test hooks gated behind ``MODELROOT_ALLOW_TEST_HOOKS=1`` (M27 tests only)."""

from __future__ import annotations

import time
from typing import Any

from modelroot.hypotheses.base import Applicability, Hypothesis, HypothesisContext
from modelroot.schemas.common import HypothesisType
from modelroot.schemas.config import AnalysisConfig
from modelroot.schemas.hypothesis import HypothesisResult, TriggerResult
from modelroot.schemas.result import AnalysisResult


class SleepingHypothesis(Hypothesis):
    """Fake hypothesis that sleeps 30s so hard job timeouts can be tested deterministically."""

    type = HypothesisType.imbalance

    def applicable(self, ctx: HypothesisContext) -> Applicability:
        return Applicability(applicable=True)

    def trigger(self, ctx: HypothesisContext) -> TriggerResult:
        time.sleep(30.0)
        return TriggerResult(fired=False, rule_id="SLEEP-1", values={"sleep_s": 30.0})

    def plan(self, ctx: HypothesisContext, trigger: TriggerResult) -> list[Any]:
        return []

    def evaluate(
        self,
        ctx: HypothesisContext,
        trigger: TriggerResult,
        results: list[Any],
    ) -> list[HypothesisResult]:
        return []


def raise_memory_error(_config: AnalysisConfig) -> AnalysisResult:
    """Simulate an OOM failure inside ``run_job``."""
    raise MemoryError("Simulated OOM in test hook")


def noop_ok(_config: AnalysisConfig) -> list[type[Hypothesis]]:
    """Return empty hypothesis list for security-gate denial verification."""
    return []
