"""Unit and property tests for M26 template explanations, cards, and numeric faithfulness."""

from __future__ import annotations

import pathlib
import re
from typing import Any

import numpy as np
import pandas as pd
import pytest

from modelroot.engine.pipeline import diagnose
from modelroot.evidence.rules import check_wording
from modelroot.explain import (
    TemplateExplainer,
    check_numeric_faithfulness,
    load_all_knowledge_cards,
    load_knowledge_card,
)
from modelroot.hypotheses.base import HypothesisContext
from modelroot.hypotheses.imbalance import ImbalanceHypothesis
from modelroot.hypotheses.leakage import (
    LeakageDuplicateHypothesis,
    LeakageIdentifierHypothesis,
    LeakageTargetProxyHypothesis,
)
from modelroot.hypotheses.overfitting import OverfittingHypothesis
from modelroot.schemas.common import (
    Algorithm,
    EvidenceKind,
    HypothesisType,
    RulesProfile,
    Severity,
    SplitMode,
    Status,
)
from modelroot.schemas.config import AnalysisConfig, ModelSpec, SplitConfig
from modelroot.schemas.evidence import Evidence
from modelroot.schemas.hypothesis import Decision, EffectResult, HypothesisResult, TriggerResult

H3C_VERBATIM_CAVEAT = (
    "ModelRoot cannot distinguish proxy leakage from a legitimately strong feature "
    "without knowing whether the feature is available at prediction time; "
    "this finding requires domain review."
)

_HYPOTHESIS_CASES: list[tuple[str, HypothesisType, str | None, str, dict[str, Any]]] = [
    (
        "h1-overfitting",
        HypothesisType.overfitting,
        None,
        "OF-D1",
        {"train_score": 0.9412, "holdout_score": 0.7812, "gap": 0.1600, "gap_rel": 0.1700},
    ),
    (
        "h2-imbalance-distortion",
        HypothesisType.imbalance,
        "distortion",
        "IM-D1",
        {
            "minority_share": 0.0812,
            "majority_share": 0.9188,
            "acc_bacc_gap": 0.2145,
            "minority_recall": 0.1250,
            "roc_auc": 0.7610,
        },
    ),
    (
        "h2-imbalance-harm",
        HypothesisType.imbalance,
        "harm",
        "IM-D2",
        {
            "minority_share": 0.0812,
            "majority_share": 0.9188,
            "acc_bacc_gap": 0.2145,
            "minority_recall": 0.1250,
            "roc_auc": 0.7610,
        },
    ),
    (
        "leakage_duplicate",
        HypothesisType.leakage,
        "duplicate",
        "LK-A-D1",
        {"dup_fraction": 0.1250, "dup_count": 25, "n_holdout": 200},
    ),
    (
        "leakage_identifier",
        HypothesisType.leakage,
        "identifier",
        "LK-B-T1",
        {"flagged_features": "customer_id", "n_flagged": 1, "s1_count": 1, "s2_count": 0},
    ),
    (
        "leakage_target_proxy",
        HypothesisType.leakage,
        "target_proxy",
        "LK-C-D1",
        {"suspects": "future_outcome", "n_suspects": 1, "top_sf_auc": 0.9715},
    ),
    (
        "h4-subgroup",
        HypothesisType.subgroup,
        "representation_related",
        "SG-D1",
        {
            "fired": True,
            "n_candidates": 3,
            "max_gap_train": 0.1850,
            "top_feature": "region",
            "top_slice": "west",
        },
    ),
    (
        "h5-shift",
        HypothesisType.shift,
        None,
        "SH-D1",
        {
            "fired": True,
            "domain_auc": 0.7850,
            "domain_p_value": 0.0099,
            "top_feature": "monthly_charges",
            "top_psi": 0.3420,
            "n_reference": 800,
            "n_current": 600,
        },
    ),
]


def _make_hypothesis_result(
    hid: str,
    htype: HypothesisType,
    subtype: str | None,
    rule_id: str,
    trigger_vals: dict[str, Any],
    status: Status,
) -> tuple[HypothesisResult, list[Evidence]]:
    effect: EffectResult | None = None
    if status in (
        Status.supported,
        Status.weakly_supported,
        Status.inconclusive,
        Status.rejected,
    ) and not (htype == HypothesisType.imbalance and subtype == "distortion"):
        effect = EffectResult(
            metric="macro_f1",
            baseline=0.6210,
            intervention=0.7145,
            delta=0.0935,
            ci_low=0.0410,
            ci_high=0.1460,
            n=200,
        )

    sev = (
        Severity.high if status in (Status.supported, Status.weakly_supported) and effect else None
    )
    ev = [
        Evidence(
            id="ev_deadbeef",
            kind=EvidenceKind.diagnostic,
            name="diag_sample",
            value=0.1600,
            n=200,
            method="test_method",
            hint="synthetic test evidence",
        )
    ]
    res = HypothesisResult(
        id=hid,
        type=htype,
        subtype=subtype,
        status=status,
        evidence_strength=0.85 if status == Status.supported else 0.25,
        severity=sev,
        priority_rank=1,
        trigger=TriggerResult(
            fired=status not in (Status.not_triggered, Status.not_applicable),
            rule_id=rule_id,
            values=trigger_vals,
        ),
        diagnostic_evidence_ids=["ev_deadbeef"],
        experiment_ids=["exp-1"] if effect is not None else [],
        effect=effect,
        decision=Decision(
            rule_id=rule_id,
            rule_text=f"Rule {rule_id}",
            rules_profile=RulesProfile.full,
            criteria_met={"delta_min": status == Status.supported},
        ),
        caveats=[H3C_VERBATIM_CAVEAT] if subtype == "target_proxy" else [],
    )
    return res, ev


@pytest.mark.parametrize("case", _HYPOTHESIS_CASES, ids=[c[0] for c in _HYPOTHESIS_CASES])
@pytest.mark.parametrize("status", list(Status), ids=[s.value for s in Status])
def test_all_templates_and_statuses_pass_wording_and_numeric_checks(
    case: tuple[str, HypothesisType, str | None, str, dict[str, Any]],
    status: Status,
) -> None:
    """Every template x status passes check_wording and check_numeric_faithfulness (U)."""
    hid, htype, subtype, rule_id, trigger_vals = case
    hr, ev = _make_hypothesis_result(hid, htype, subtype, rule_id, trigger_vals, status)

    explainer = TemplateExplainer()
    out = explainer.explain(hr, ev)

    assert out.source == "template"
    assert out.text.strip()
    assert check_wording(out.text, status) == []
    assert check_numeric_faithfulness(out.text, hr, ev) == []

    if subtype == "target_proxy" and status in (
        Status.supported,
        Status.weakly_supported,
        Status.inconclusive,
        Status.rejected,
    ):
        assert H3C_VERBATIM_CAVEAT in out.text

    # Empty trigger values + missing effect must never raise Jinja UndefinedError
    empty_hr = HypothesisResult(
        id=hid,
        type=htype,
        subtype=subtype,
        status=status,
        evidence_strength=0.0,
        trigger=TriggerResult(fired=False, rule_id=rule_id, values={}),
        decision=Decision(
            rule_id=rule_id,
            rule_text=f"Rule {rule_id}",
            rules_profile=RulesProfile.full,
        ),
    )
    empty_out = explainer.explain(empty_hr, [])
    assert empty_out.text.strip()
    assert check_wording(empty_out.text, status) == []
    assert check_numeric_faithfulness(empty_out.text, empty_hr, []) == []


def test_numeric_faithfulness_helper_detects_ungrounded_numbers() -> None:
    """check_numeric_faithfulness catches fabricated decimals/percentages/integers >= 11 (U)."""
    hid, htype, subtype, rule_id, trigger_vals = _HYPOTHESIS_CASES[0]
    hr, ev = _make_hypothesis_result(hid, htype, subtype, rule_id, trigger_vals, Status.supported)

    # Rounded / percentage-converted values and IDs pass
    good = "Rule OF-D1 (h1-overfitting, ev_deadbeef) gap 0.1600 or 16.0% at n=200."
    assert check_numeric_faithfulness(good, hr, ev) == []

    # Fabricated decimal fails
    bad_dec = "Holdout score improved by 0.5555 under OF-D1."
    assert len(check_numeric_faithfulness(bad_dec, hr, ev)) == 1

    # Fabricated percentage fails
    bad_pct = "Accuracy jumped by 73.4% under OF-D1."
    assert len(check_numeric_faithfulness(bad_pct, hr, ev)) == 1

    # Fabricated integer >= 11 fails
    bad_int = "Across 45 held-out slices at n=200, OF-D1 applied."
    assert len(check_numeric_faithfulness(bad_int, hr, ev)) == 1


def test_knowledge_cards_exist_cited_and_wording_safe() -> None:
    """All 6 knowledge cards have 3-6 cited sentences and zero banned wording phrases (U)."""
    cards = load_all_knowledge_cards()
    expected = {"overfitting", "imbalance", "leakage", "subgroup", "shift", "stats_notes"}
    assert set(cards.keys()) == expected

    citations_expected = {
        "overfitting": ("Kaufman", "Nadeau"),
        "imbalance": ("scikit-learn",),
        "leakage": ("Kaufman", "scikit-learn"),
        "subgroup": ("Benjamini",),
        "shift": ("Lopez-Paz",),
        "stats_notes": ("Nadeau", "Benjamini"),
    }

    for name, body in cards.items():
        assert body == load_knowledge_card(name)
        prose_lines = [ln for ln in body.splitlines() if ln.strip() and not ln.startswith("#")]
        prose = " ".join(prose_lines)
        # Count sentence breaks conservatively (strip 'et al.' so it is not counted as sentence end)
        cleaned = prose.replace("et al.", "et al")
        sentences = [s.strip() for s in re.split(r"\.\s+", cleaned) if s.strip()]
        assert 3 <= len(sentences) <= 6, f"{name}: expected 3-6 sentences, got {len(sentences)}"
        for cite in citations_expected[name]:
            assert cite in prose, f"{name}: missing expected citation {cite!r}"
        assert check_wording(prose, Status.weakly_supported) == []

    with pytest.raises(ValueError, match="Unknown knowledge card"):
        load_knowledge_card("nonexistent_card")


@pytest.mark.integration
def test_diagnose_attaches_template_explanations_without_changing_hash(
    tmp_path: pathlib.Path,
) -> None:
    """diagnose() attaches template explanations and preserves reproducibility_hash (I)."""
    from fixtures.synthetic import make_overfit

    csv_path = make_overfit(tmp_path, n_train=140, n_test=260, n_noise=8, seed=7)
    base_cfg = AnalysisConfig(
        data_path=csv_path,
        target="label",
        positive_class="pos",
        split=SplitConfig(mode=SplitMode.split_column, split_column="split"),
        model_spec=ModelSpec(algorithm=Algorithm.decision_tree, params={"max_depth": 12}),
        seed=0,
        explain=True,
    )
    res_explained = diagnose(base_cfg, hypotheses=[OverfittingHypothesis])
    res_unexplained = diagnose(
        base_cfg.model_copy(update={"explain": False}),
        hypotheses=[OverfittingHypothesis],
    )

    assert res_explained.reproducibility_hash == res_unexplained.reproducibility_hash
    assert [h.status for h in res_explained.hypotheses] == [
        h.status for h in res_unexplained.hypotheses
    ]
    assert [h.priority_rank for h in res_explained.hypotheses] == [
        h.priority_rank for h in res_unexplained.hypotheses
    ]
    assert len(res_explained.hypotheses) == 1
    assert res_explained.hypotheses[0].explanation is not None
    assert res_explained.hypotheses[0].explanation.source == "template"
    assert res_unexplained.hypotheses[0].explanation is None
    assert (
        check_wording(
            res_explained.hypotheses[0].explanation.text,
            res_explained.hypotheses[0].status,
        )
        == []
    )
    assert (
        check_numeric_faithfulness(
            res_explained.hypotheses[0].explanation.text,
            res_explained.hypotheses[0],
            res_explained.evidence,
        )
        == []
    )
    _ = (np, pd)


def test_explain_all_contains_template_rendering_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A template rendering failure for one hypothesis sets explanation=None and warns (U)."""
    hr1, ev1 = _make_hypothesis_result(*_HYPOTHESIS_CASES[0], Status.supported)
    hr2, ev2 = _make_hypothesis_result(*_HYPOTHESIS_CASES[3], Status.supported)

    explainer = TemplateExplainer()
    real_get_template = explainer._env.get_template

    class _BoomTemplate:
        def render(self, **_kwargs: Any) -> str:
            raise RuntimeError("simulated jinja render failure")

    def _patched_get_template(name: str) -> Any:
        if name == "overfitting.j2":
            return _BoomTemplate()
        return real_get_template(name)

    monkeypatch.setattr(explainer._env, "get_template", _patched_get_template)
    warnings: list[str] = []
    out = explainer.explain_all([hr1, hr2], evidence=ev1 + ev2, warnings=warnings)

    assert len(out) == 2
    assert out[0].explanation is None
    assert out[0].status == hr1.status
    assert out[1].explanation is not None
    assert out[1].explanation.source == "template"
    assert len(warnings) == 1
    assert "h1-overfitting" in warnings[0]
    assert "simulated jinja render failure" in warnings[0]


def test_explain_and_explain_all_reject_wording_violation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wording violation raises ValueError in explain() and is contained in explain_all() (U)."""
    hr1, ev1 = _make_hypothesis_result(*_HYPOTHESIS_CASES[0], Status.supported)
    hr2, ev2 = _make_hypothesis_result(*_HYPOTHESIS_CASES[3], Status.not_triggered)

    explainer = TemplateExplainer()
    real_get_template = explainer._env.get_template

    class _BannedWordingTemplate:
        def render(self, **_kwargs: Any) -> str:
            return "Available evidence proves overfitting under OF-D1 with gap 0.1600."

    def _patched_get_template(name: str) -> Any:
        if name == "overfitting.j2":
            return _BannedWordingTemplate()
        return real_get_template(name)

    monkeypatch.setattr(explainer._env, "get_template", _patched_get_template)

    with pytest.raises(ValueError, match="violated wording policy"):
        explainer.explain(hr1, ev1)

    warnings: list[str] = []
    out = explainer.explain_all([hr1, hr2], evidence=ev1 + ev2, warnings=warnings)
    assert out[0].explanation is None
    assert out[1].explanation is not None
    assert len(warnings) == 1
    assert "violated wording policy" in warnings[0]


def test_runtime_numeric_faithfulness_rejection_and_strict_evidence_scoping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ungrounded numbers fail explain() at runtime and unrelated evidence does not leak (U)."""
    hr_unlinked, _ = _make_hypothesis_result(*_HYPOTHESIS_CASES[0], Status.supported)
    hr_unlinked = hr_unlinked.model_copy(update={"diagnostic_evidence_ids": []})
    hr_other, _ = _make_hypothesis_result(*_HYPOTHESIS_CASES[3], Status.not_triggered)
    unrelated_ev = [
        Evidence(
            id="ev_unrelated_99",
            kind=EvidenceKind.diagnostic,
            name="unrelated_metric",
            value=0.7777,
            n=999,
            method="other_method",
            hint="unrelated",
        )
    ]

    # Even with empty diagnostic_evidence_ids on hr_unlinked, unrelated evidence must NOT pass
    assert check_numeric_faithfulness("Metric 0.7777 at n=999.", hr_unlinked, unrelated_ev) != []

    explainer = TemplateExplainer()
    real_get_template = explainer._env.get_template

    class _HallucinatedNumberTemplate:
        def render(self, **_kwargs: Any) -> str:
            return "Available evidence suggests gap 0.7777 across n=999 samples."

    def _patched_get_template(name: str) -> Any:
        if name == "overfitting.j2":
            return _HallucinatedNumberTemplate()
        return real_get_template(name)

    monkeypatch.setattr(explainer._env, "get_template", _patched_get_template)

    with pytest.raises(ValueError, match="failed numeric faithfulness"):
        explainer.explain(hr_unlinked, unrelated_ev)

    warnings: list[str] = []
    out = explainer.explain_all([hr_unlinked, hr_other], evidence=unrelated_ev, warnings=warnings)
    assert out[0].explanation is None
    assert out[1].explanation is not None
    assert len(warnings) == 1
    assert "failed numeric faithfulness" in warnings[0]


@pytest.mark.integration
def test_diagnose_contains_explanation_failure_and_preserves_invariants(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One explanation failure warns cleanly while other results/hashes remain intact (I)."""
    from fixtures.synthetic import make_overfit

    csv_path = make_overfit(tmp_path, n_train=140, n_test=260, n_noise=8, seed=11)
    cfg = AnalysisConfig(
        data_path=csv_path,
        target="label",
        positive_class="pos",
        split=SplitConfig(mode=SplitMode.split_column, split_column="split"),
        model_spec=ModelSpec(algorithm=Algorithm.decision_tree, params={"max_depth": 12}),
        seed=0,
        explain=False,
    )
    baseline_res = diagnose(cfg, hypotheses=[OverfittingHypothesis, ImbalanceHypothesis])

    orig_explain = TemplateExplainer.explain

    def _fail_on_overfitting(
        self: TemplateExplainer,
        hypothesis_result: HypothesisResult,
        evidence: Any = None,
    ) -> Any:
        if hypothesis_result.type == HypothesisType.overfitting:
            raise ValueError("simulated runtime numeric failure")
        return orig_explain(self, hypothesis_result, evidence=evidence)

    monkeypatch.setattr(TemplateExplainer, "explain", _fail_on_overfitting)

    explained_res = diagnose(
        cfg.model_copy(update={"explain": True}),
        hypotheses=[OverfittingHypothesis, ImbalanceHypothesis],
    )

    assert explained_res.status == baseline_res.status
    assert explained_res.reproducibility_hash == baseline_res.reproducibility_hash
    assert [(h.id, h.status, h.severity, h.priority_rank) for h in explained_res.hypotheses] == [
        (h.id, h.status, h.severity, h.priority_rank) for h in baseline_res.hypotheses
    ]
    assert len(explained_res.hypotheses) >= 2
    of_res = next(h for h in explained_res.hypotheses if h.type == HypothesisType.overfitting)
    other_hyps = [h for h in explained_res.hypotheses if h.type != HypothesisType.overfitting]
    assert of_res.explanation is None
    assert all(h.explanation is not None and h.explanation.source == "template" for h in other_hyps)
    assert any("Template explanation failed" in w for w in explained_res.warnings)


def test_hypothesis_context_deduplicates_recorded_evidence() -> None:
    """HypothesisContext.record_evidence deduplicates IDs preserving first-seen order (U)."""
    ctx = HypothesisContext(split=None, baseline_run=None, config=None, col_types={}, seeds=None)
    id1 = ctx.record_evidence("metric_a", 0.1234, "method_x", n=100)
    id2 = ctx.record_evidence("metric_b", 0.5678, "method_y", n=100)
    id1_dup = ctx.record_evidence("metric_a", 0.1234, "method_x", n=100)

    assert id1 == id1_dup
    assert [ev.id for ev in ctx.evidence] == [id1, id2]
    assert ctx.evidence[0].name == "metric_a"
    assert ctx.evidence[1].name == "metric_b"


@pytest.mark.integration
def test_diagnose_populates_resolved_evidence_for_h1_h2_h3_without_duplication(
    tmp_path: pathlib.Path,
) -> None:
    """diagnose() populates AnalysisResult.evidence matching H1-H3 diagnostic_evidence_ids (I)."""
    rng = np.random.default_rng(123)
    n = 360
    y_num = (rng.uniform(0, 1, size=n) < 0.14).astype(int)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    noise = {f"noise_{i}": rng.normal(0.0, 1.0, size=n) for i in range(6)}

    df = pd.DataFrame(
        {
            "row_id": np.arange(n) + (y_num * 500),
            "proxy_col": y_num + rng.normal(0.0, 0.05, size=n),
            "x1": x1,
            "x2": x2,
            **noise,
            "target": y_num,
        }
    )
    # Inject exact duplicates from train into holdout to trigger H3a
    split_vals = ["train"] * 180 + ["test"] * 180
    df["split"] = split_vals
    for idx in range(25):
        for col in ("row_id", "proxy_col", "x1", "x2", *(f"noise_{i}" for i in range(6)), "target"):
            df.loc[180 + idx, col] = df.loc[idx, col]

    csv_path = tmp_path / "compound_evidence.csv"
    df.to_csv(csv_path, index=False)

    cfg = AnalysisConfig(
        data_path=csv_path,
        target="target",
        positive_class="1",
        split=SplitConfig(mode=SplitMode.split_column, split_column="split"),
        model_spec=ModelSpec(algorithm=Algorithm.decision_tree, params={"max_depth": 12}),
        seed=0,
        explain=True,
    )
    hyps = [
        OverfittingHypothesis,
        ImbalanceHypothesis,
        LeakageDuplicateHypothesis,
        LeakageIdentifierHypothesis,
        LeakageTargetProxyHypothesis,
    ]
    res = diagnose(cfg, hypotheses=hyps)

    assert res.status == "completed"
    ev_ids = [ev.id for ev in res.evidence]
    # Evidence list must be deduplicated
    assert len(ev_ids) == len(set(ev_ids))
    ev_map = {ev.id: ev for ev in res.evidence}

    # Every diagnostic_evidence_id emitted by H1, H2, H3a, H3b, H3c resolves to Evidence
    total_cited = 0
    for h in res.hypotheses:
        for eid in h.diagnostic_evidence_ids:
            total_cited += 1
            assert eid in ev_map, f"Unresolved diagnostic evidence id {eid!r} for {h.id!r}"
        if h.explanation is not None:
            assert check_numeric_faithfulness(h.explanation.text, h, res.evidence) == []
    assert total_cited >= 8
    assert len(res.evidence) >= 8
