# Changelog

All notable changes to ModelRoot will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions correspond to milestones; semantic versioning begins at v1.0 (M36).

---

## [Unreleased — M1 audit fixes] — 2026-10-10

### Changed

- `AnalysisResult.experiments` field type corrected from `list[ExperimentSpec]` to
  `list[ExperimentResult]`.  The master plan §3.3 specifies that the pipeline runner
  returns `ExperimentResult` objects; `AnalysisResult` is the complete output artifact
  and must carry the full experiment outcomes, not just the input specifications.
- `AblationConfig` removed from the public export registry (`export_json_schemas`)
  and from `modelroot.schemas.__all__`.  It remains accessible as
  `modelroot.schemas.config.AblationConfig` and is reachable via `$defs` in the
  exported `AnalysisConfig` JSON Schema.  It was never a standalone top-level
  contract in the master plan; it was an inline sub-object of `AnalysisConfig`.
- `docs/schemas/examples/analysis_result.json` updated so `experiments[]` contains
  an `ExperimentResult` object consistent with the corrected field type.
- JSON Schema snapshots regenerated: `AnalysisResult.json` updated to reflect
  `ExperimentResult` elements; `AblationConfig.json` snapshot removed.




### Added

- Repository skeleton: `README.md`, `LICENSE` (placeholder), `CHANGELOG.md`,
  `.gitignore`, `Makefile`.
- `core/` Python package (`modelroot`) with `src` layout, installable via
  `pip install -e "core[dev]"`.
- `core/src/modelroot/__init__.py` exposing `__version__ = "0.0.1"`.
- `core/pyproject.toml` with Python ≥3.11 requirement and development
  dependencies: `pytest`, `pytest-cov`, `hypothesis`, `ruff`, `mypy`.
- Pytest configured with `--strict-markers` and six custom markers:
  `slow`, `integration`, `bench`, `security`, `docker`, `e2e`.
- `core/tests/test_smoke.py`: import/version test and strict-marker
  enforcement test (subprocess-based behavioural check).
- `Makefile` targets: `check`, `lint`, `type`, `test`, `test-slow`.
- `.pre-commit-config.yaml` with `pre-commit-hooks`, `ruff`, and `mypy`
  hooks pinned to the same versions as the project dev dependencies.
- `.github/workflows/ci.yml`: CI pipeline running `make check` on every push
  and pull request using Python 3.11 with pip caching.
- `docs/MASTER_PLAN.md`: full ModelRoot implementation master plan (M0–M36).

### Changed

- Nothing (initial milestone).

### Removed

- Nothing (initial milestone).

## [Unreleased — M2] — 2026-10-10

### Added

- `core/src/modelroot/data/` package: `errors.py`, `loader.py`, `validate.py`,
  `profile.py`, `fingerprint.py`.
- `Limits` dataclass (50 MB file, 50K rows, 50 cols, min 10 rows).
- `load_csv(path, limits)` with file-size, null-byte, encoding (UTF-8/UTF-8-BOM),
  duplicate-header, row-count, and column-count guards.
- `validate_for_analysis(df, config)` returning `ValidatedDataset` with target
  extraction (y in {0,1}), class-size validation, column type inference (numeric
  if >=95% parse + >10 unique, else categorical), datetime exclusion, constant
  column dropping, high-missingness warnings, and id_column exclusion (F5).
- `profile(df, column_types, target_col)` returning `DatasetProfile`.
- `ContractViolation(code, message)` with 13 error codes.
- `dataset_fingerprint(df)` returning stable SHA-256 hex.
- Runtime deps: `pandas>=2.0,<3.0`, `numpy>=1.26,<3.0`.
- Tests: 45 tests covering all error codes, type inference, security, profiling,
  fingerprints, and property-based column-order invariance.

## [Unreleased — M3] — 2026-10-10

### Added

- `core/src/modelroot/utils/seeds.py`: `SeedManager(root).spawn(name)` using
  SHA-256 name hash + SeedSequence (no Python `hash()`).
- `core/src/modelroot/data/split.py`: `make_split()` supporting `single_file`
  (stratified), `split_column`, and `test_file` modes; optional `current`
  dataset alignment with `CURRENT_SCHEMA_MISMATCH` error code; original row
  index retention; split fingerprint.
- `core/src/modelroot/data/preprocessing.py`: `build_preprocessor(column_types, scale)`
  returning unfitted `ColumnTransformer` with median imputation + optional
  `StandardScaler` for numeric, most-frequent imputation + `OneHotEncoder`
  (handle_unknown="ignore", min_frequency=0.01, max_categories=50) for
  categorical. Includes `_StringToFloat` transformer for raw-string DataFrames.
- `SplitData` dataclass with `X_train`, `y_train`, `X_holdout`, `y_holdout`,
  `X_current?`, `y_current?`, `orig_index_*`, `split_fingerprint`, `warnings`.
- Runtime dep: `scikit-learn>=1.4,<2.0`.
- Tests: 27 tests covering seed determinism, all split modes, stratification,
  disjoint indices, fingerprint stability, unseen-category handling,
  train-only preprocessing, missing-value imputation, and property-based
  split-size invariants.

## [Unreleased — M4] — 2026-10-10

### Added

- `core/src/modelroot/models/` package: `adapter.py` (abstract `ModelAdapter`
  protocol), `registry.py` (`get_model`, `list_model_specs`, `InvalidModelSpec`),
  `sklearn_adapters.py` (4 concrete adapters).
- Four adapters: `LogisticRegressionAdapter` (with StandardScaler),
  `DecisionTreeAdapter`, `RandomForestAdapter`, `HistGradientBoostingAdapter`
  (no scaling for trees).
- Each adapter wraps preprocessor + estimator in sklearn `Pipeline`; validates
  params against allow-list (types, ranges, values); rejects injection strings;
  `random_state` always set from seed.
- `clone_with(**overrides)` returns new unfitted adapter (original unchanged).
- `capacity_grid()` per §5-H1: LR C in {1,.1,.01,.001}; DT max_depth x
  min_samples_leaf; RF min_samples_leaf x max_depth x max_features; HGB
  max_depth x l2 x learning_rate.
- `supports_sample_weight()`, `complexity()` per adapter.
- Tests: 46 tests covering fit/predict/proba, proba shape & sum=1, same-seed
  determinism, clone immutability, capacity grids, param validation, security
  rejection, sample weights, and full M2->M3->M4 pipeline for all 4 algorithms.

### Changed

- `mypy` dev dependency updated from `==1.15.0` to `==1.18.2` to resolve
  numpy 2.x bundled stub incompatibility (PEP 695 `type` statement syntax
  requires Python 3.12+ for parsing, incompatible with mypy 1.15 +
  `python_version="3.11"`).
- `pyproject.toml` `[tool.mypy]` `python_version` set to `"3.12"` (tooling
  only; runtime remains `>=3.11`). Our source code uses no 3.12-only syntax.
- `pytest.ini` `filterwarnings` added to suppress pandas datetime UserWarning.

## [Unreleased — M5] — 2026-10-10

### Added

- `core/src/modelroot/assessment/` package: `__init__.py`, `metrics.py`, `baseline.py`.
- Eight classification metrics: `accuracy`, `balanced_accuracy`, `macro_f1`, `f1`,
  `precision`, `recall`, `roc_auc`, `pr_auc` (positive class = 1).
- `METRIC_NAMES`, `LABEL_METRICS`, `PROBA_METRICS`, `UndefinedMetric`, `metric_fn`,
  `needs_proba`, `compute_metrics`.
- Frozen `PredictionSet` and `BaselineRun` dataclasses.
- `fit_baseline(adapter, split)` — clones adapter, fits on train, predicts on all
  splits, computes per-split metrics, skips undefined metrics with notes.
- `dummy_baseline(split)` — majority-class predictor with constant prevalence score.
- 47 tests: sklearn parity, hand-computed examples, single-class validation,
  determinism, all four algorithms, dummy baseline, end-to-end M2-M5 integration.

## [Unreleased — M6] — 2026-10-10

### Added

- `core/src/modelroot/config/` package: `Thresholds` pydantic model
  (`headroom=0.03`, `gap=0.10`, `current_drop=0.03`, `extra="forbid"`, frozen).
- `core/src/modelroot/assessment/reference_panel.py`: `PanelEntry`, `PanelResult`,
  `fit_reference_panel` — evaluates LR, RF, HGB at M4 defaults, deterministic seeds,
  stable tie-breaking by algorithm order.
- `core/src/modelroot/assessment/verdict.py`: `get_metric_value`, `assess`,
  `assess_only` — four underperformance rules (headroom, expected score, gap,
  current drop), fixed reason ordering, neutral headline.
- `core/src/modelroot/engine/pipeline.py`: re-exports `assess_only`.
- `core/src/modelroot/cli/main.py` and `__main__.py`: `modelroot assess` CLI with
  `--target`, `--positive-class`, `--algorithm`, `--params`, `--test`, `--current`,
  `--metric`, `--seed`, `--out`; exit codes 0/1/2.
- Console script `modelroot` registered in `core/pyproject.toml`.
- 21 tests: thresholds, rule boundaries, panel selection, deterministic output,
  CLI help/success/error, expected-score rule, dummy metrics.

## [Unreleased — M7] — 2026-10-10

### Added

- `core/src/modelroot/stats/` package: `__init__.py`, `bootstrap.py`, `effects.py`.
- `BootstrapResult`, `CIResult`, `BootstrapError` types.
- `paired_bootstrap` — shared-index resampling, vectorised fast path for label
  metrics, generic path for AUC, percentile CI, `delta = metric_b - metric_a`,
  invalid-resample policy (>20% raises `BootstrapError`).
- `bootstrap_ci` — single-sample bootstrap CI.
- `two_sample_bootstrap_diff` — independent resampling per dataset.
- `EffectClass` enum and `classify_effect` — four effect classes with exact
  boundary semantics (no epsilon).
- 29 tests: identity, antisymmetry, determinism, delta sign, validation,
  fast-path parity, invalid-resample policy, effect boundaries, coverage
  simulation (300 trials), CI width vs n, 10k-row performance, end-to-end
  M2-M5-M7 integration.

## [Unreleased — M12] — 2026-11-12

### Added

- `benchmark/` package (`modelroot_bench`): benchmark architecture, ground truth, and scoring engine.
- `modelroot_bench.scenario`: `ScenarioSpec`, `GroundTruth`, `InjectedFailure`, `InjectionSpec`, `ScenarioResult`, `BenchmarkRecord`.
- `modelroot_bench.io`: streaming JSONL serialization and deserialization (`write_jsonl`, `read_jsonl`, `read_benchmark_records`).
- `modelroot_bench.scoring`: multidimensional benchmark evaluation (§6.4) including lenient ($S$) and strict ($S^*$) detection sets, Fix F4 type-level aggregation and independent H3 subtype evaluation, `no_effect` recall exclusion, per-hypothesis and macro Precision/Recall/F1, raw and adjusted False Positive Rate across scenario classes, single-failure Top-1 accuracy and Mean Reciprocal Rank (MRR), multi-failure Jaccard, status calibration reliability table, severity-response curves, timing, and deterministic bootstrap percentile confidence intervals.
- `modelroot_bench.runner`: benchmark scenario runner skeleton.
- 19 tests in `benchmark/tests/` validating scoring arithmetic, edge cases (no positives recall is None), adjusted-FP logic, H3 subtype separation, and bootstrap determinism.

## [Unreleased — M13] — 2026-11-12

### Added

- `modelroot_bench.datasets`: dataset registry (`DatasetSpec`) and offline built-in datasets (`synthetic_easy`, `synthetic_medium`, `synthetic_hard`, `sklearn_breast_cancer`).
- `modelroot_bench.inject`: failure injector framework (`Injector`, `InjectedScenario`), clean control baseline injector (`CleanControlInjector`), and H1 overfitting injector (`OverfittingInjector`) supporting severities S1/S2/S3, 30 Gaussian noise features, and high-capacity model parameters.
- `modelroot_bench.oracle`: oracle impact calculation measuring performance degradation against clean control on held-out data with `no_effect` gate (<0.02).
- `modelroot_bench.grid`: deterministic scenario expansion (`build_grid`, `load_grid_config`) and mini benchmark grid configuration (`benchmark/configs/mini.json`).
- `modelroot_bench.runner`: end-to-end pipeline execution connecting scenarios and matching clean controls directly to `modelroot.engine.pipeline.diagnose()`.
- `modelroot_bench.cli`: `modelroot-bench` CLI supporting `run` and `score` subcommands.
- 14 integration and benchmark tests executing the mini grid end-to-end in < 1 minute, generating the first measured benchmark report for H1.

## [Unreleased — M14] — 2026-11-19

### Added

- `core/src/modelroot/hypotheses/imbalance.py`: `ImbalanceHypothesis` (H2 Class Imbalance and Metric Distortion) supporting `distortion` (diagnostic rule `IM-D1`) and `harm` (intervention rule `IM-D2`) sub-claims, with trigger `IM-T1`, sample size gating, and uncalibrated threshold detection nuances.
- `core/src/modelroot/experiments/interventions.py`: Four class imbalance interventions:
  - `class_weight`: balanced class weighting adapter adjustment.
  - `threshold_tune`: decision threshold calibration on predicted probabilities over training predictions.
  - `oversample_train`: random oversampling of minority class inside training partition only, guarded by holdout-leakage assertions.
  - `imbalance_best`: 3-fold stratified inner-CV candidate selection across class weighting, threshold tuning, and oversampling without touching holdout data.
- `core/src/modelroot/config/thresholds.py`: Thresholds for H2: `minority_share=0.20`, `acc_bacc_gap=0.05`, `majority_margin=0.02`, `minority_oof_min=30`.
- `core/src/modelroot/evidence/rules.py`: Registered `RULE_IM_D1` and `RULE_IM_D2`.
- `core/src/modelroot/hypotheses/registry.py`: Registered `ImbalanceHypothesis` at index 1 in `default_hypotheses()`.
- `core/src/modelroot/cli/main.py`: Updated CLI summary table formatting to display sub-claim namespaces (`{hypothesis}:{subtype}`) for granular diagnosis inspection.
- `benchmark/modelroot_bench/datasets/synthetic.py`: Registered `synth_large` (n=3000, 15 features, class_sep=1.0) for imbalance benchmarking.
- `benchmark/modelroot_bench/inject/imbalance.py`: `ImbalanceInjector` supporting severities S1 (1:5), S2 (1:20), and S3 (1:100).
- `benchmark/modelroot_bench/inject/hard_negative_separable.py`: `HardNegativeSeparableInjector` (1:10 ratio with class_sep=3.0) negative control.
- `benchmark/modelroot_bench/oracle.py`: Direction-aware `impact_from_results` calculation supporting higher-is-better and lower-is-better metrics.
- `benchmark/modelroot_bench/runner.py`: Namespaced sub-claim translations (`{hypothesis}:{subtype}`) so results cleanly roll up into parent types.
- `benchmark/configs/mini.json`: Extended mini grid to 15 scenarios, adding single-failure S1 and S2 imbalance scenarios and separable hard-negative control.
- 16 new unit, integration, and benchmark tests covering H2 trigger, applicability, inner-CV leakage guards, distortion/harm evaluation, injectors, and end-to-end mini grid scoring.

## [Unreleased — M15] — 2026-11-24

### Added

- `core/src/modelroot/stats/subset_bootstrap.py`: `paired_subset_bootstrap` evaluating metric inflation on full vs deduplicated holdout data with block bootstrap, ddof=1 SE, and percentile CI.
- `core/src/modelroot/hypotheses/leakage.py`:
  - `row_hashes(X)`: exact uint64 row hashing preserving NaN consistency and numeric normalization.
  - `permutation_importance_share(ctx)`: holdout permutation importance shares for feature attribution.
  - `LeakageDuplicateHypothesis`: H3a Duplicate/Overlap Leakage (`leakage_duplicate`, subtype `duplicate`, rules `LK-A-T1`, `LK-A-D1`).
  - `LeakageIdentifierHypothesis`: H3b Identifier/Row-Order Leakage (`leakage_identifier`, subtype `identifier`, rules `LK-B-T1`, `LK-B-D1`).
- `core/src/modelroot/experiments/interventions.py`: Registered `drop_features` intervention fitting reduced column sets with `get_model()` and evaluating holdout and optional current sets.
- `core/src/modelroot/config/thresholds.py`: Thresholds for M15: `dup_frac=0.01`, `id_unique_ratio=0.95`, `id_rowcorr=0.95`, `id_imp_supported=0.25`, `id_imp_rejected=0.05`.
- `core/src/modelroot/evidence/rules.py`: Registered `RULE_LK_A_D1` ("LK-A-D1") and `RULE_LK_B_D1` ("LK-B-D1").
- `benchmark/modelroot_bench/datasets/synthetic.py`: Registered `synth_noisy` (n=3000, 12 features, flip_y=0.10) for leakage benchmarking.
- `benchmark/modelroot_bench/inject/leak_duplicate.py`: `LeakDuplicateInjector` (S1/S2/S3).
- `benchmark/modelroot_bench/inject/leak_identifier.py`: `LeakIdentifierInjector` (S1/S2/S3).
- `benchmark/modelroot_bench/inject/hard_negative_highcard.py`: `HardNegativeHighcardInjector` (high-cardinality non-leaking token control).
- 12 new unit and benchmark tests covering subset bootstrap, row hashing, duplicate leakage, identifier leakage, and M15 failure injectors.

## [Unreleased — M16] — 2026-11-24

### Added

- `core/src/modelroot/hypotheses/leakage.py`:
  - `LeakageTargetProxyHypothesis`: H3c Target-Proxy Leakage (`leakage_target_proxy`, subtype `target_proxy`, rules `LK-C-T1`, `LK-C-D1`).
  - `single_feature_score`: depth-4 decision tree 3-fold CV ROC-AUC evaluation.
  - `flip_effect`: inverting bootstrap effect direction for ablation dependence.
  - `status_for_proxy`: priority-based decision precedence under both profiles (user-flagged, transfer, and capping generic support at weakly_supported).
  - Mandatory verbatim caveat requiring domain review for proxy findings.
- `core/src/modelroot/config/thresholds.py`: Thresholds for M16: `sf_auc=0.90`, `proxy_imp_share=0.50`, `transfer_auc_drop=0.15`, `flagged_imp_supported=0.10`, `flagged_imp_min=0.05`.
- `core/src/modelroot/evidence/rules.py`: Registered `RULE_LK_C_D1` ("LK-C-D1").
- `core/src/modelroot/hypotheses/registry.py`: Canonical hypothesis order updated to: Overfitting (H1), Imbalance (H2), Duplicate leakage (H3a), Identifier leakage (H3b), Target-proxy leakage (H3c).
- `benchmark/modelroot_bench/inject/base.py`: Extended `InjectedScenario` with `current_df`, `direction="inflation"`, and `metadata`.
- `benchmark/modelroot_bench/oracle.py`: Enhanced `oracle_impact` and `impact_from_results` with `direction="inflation"` support.
- `benchmark/modelroot_bench/runner.py`: Scenario execution forwarding `current_df`, `direction`, and `metadata` to pipeline.
- `benchmark/modelroot_bench/inject/leak_proxy.py`: `LeakProxyInjector` supporting severities S1/S2/S3, transfer variant (S3t), and flagged variant (S3f).
- `benchmark/modelroot_bench/inject/hard_negative_strong.py`: `HardNegativeStrongInjector` negative control for strong predictive features.
- `benchmark/configs/mini.json`: Extended mini grid to 24 scenarios covering M15 duplicate and identifier leakage, M16 target-proxy leakage, and negative controls.
- 45 new unit and benchmark tests covering single feature scoring, flip effect, status capping property invariants, proxy injection, and mini grid execution.

## [Unreleased — M22] — 2026-12-06

### Added

- `benchmark/configs/datasets.json` & `benchmark/scripts/download_data.py`: Official UCI dataset registry (`default_credit` #350 and `magic_gamma` #159 as `dev`; `adult_income` #2 and `covertype_1v2` #31 as `heldout`), immutable `assignment_sha256` verification (`verify_assignment_policy`, `compute_assignment_sha256`), and SHA-256-verified dataset acquisition/caching (`manifest.json`).
- `benchmark/modelroot_bench/datasets/real.py`: Offline-testable preprocessing loaders, categorical metadata propagation (`SEX`, `EDUCATION`, `MARRIAGE`; `wilderness_area`, `soil_type`), and strict target/schema validation for all four real datasets.
- `benchmark/modelroot_bench/inject/`:
  - Distractor injectors: `label_noise.py` (`LabelNoiseInjector`), `missing.py` (`MissingInjector`), and `outliers.py` (`OutliersInjector`).
  - Multi-failure composition engine: `compose.py` (`ComposedInjector`) with compatibility/ordering guards, deterministic spawned component seeds, ground-truth/metadata/subtype merging, and `current_df` preservation checks.
- `benchmark/modelroot_bench/runner.py` & `grid.py`: Multi-injection dispatch routing through `ComposedInjector` and categorical metadata forwarding to both `oracle_impact()` and `diagnose()`.
- `benchmark/modelroot_bench/scoring.py`: Added `DistractorOverfittingConfusion` (`distractor_overfitting_confusion`) reporting raw, strict, adjusted, and per-distractor overfitting confusion rates on distractor scenarios.
- `benchmark/configs/dev_real_m22.json` & `benchmark/results/dev_real_m22_score.json`: 27-scenario real-data development benchmark suite covering `default_credit` and `magic_gamma` across clean controls, H1–H5 single failures, hard negatives, distractors, and multi-failure compositions, executed and documented in `benchmark/README.md`.
- Unit, integration, and CI schema-stub tests in `test_datasets_real.py`, `test_download_data.py`, `test_injectors_distractors.py`, `test_compose.py`, `test_runner_compose.py`, `test_scoring.py`, and `test_grid.py`.

### Fixed (Post-Audit M22 Quality Corrections)

- **Subgroup adaptive exact margin resolution (`core/src/modelroot/hypotheses/slices.py`, `subgroup.py`):** Replaced fixed `n_grid_eval=5000` discretization with `exact_margin_test_adaptive(...)` branch-and-bound using First-Order Stochastic Dominance (FOSD) majorants and midpoint Lipschitz bounds, eliminating false `resolution_limited` inconclusive results on large holdouts while preserving finite-sample validity and `slice_fdr_q=0.10`.
- **Overfitting holdout sample allocation (`benchmark/modelroot_bench/inject/overfitting.py`):** Replaced the `n_holdout <= 300` cap with `min(2000, max(200, total_rows // 4))` so large datasets obtain adequate paired bootstrap precision (`ci_width_max=0.10`).
- **Localized subgroup categorical selection (`benchmark/modelroot_bench/inject/subgroup.py`):** Restricted categorical slice lookup to levels between `5%` and `min(40%, target_frac + 15%)` share closest to `target_frac` (with fallback to synthetic `user_segment`), preventing broad majority categories (`SEX == "2"` at ~60%) from masking subgroup signals.
- **Distractor §6.3 severity alignment (`benchmark/modelroot_bench/inject/{label_noise,missing,outliers}.py`):** Aligned defaults with MASTER_PLAN §6.3 (`label_noise`: `5/15/30%`, `missing`: `10/30/50%`, `outliers`: `1/3/5%`).
- **Duplicate leakage scenario & key normalization (`benchmark/configs/dev_real_m22.json`, `leak_proxy.py`, `scoring.py`):** Updated `magic_gamma` `leak_duplicate` to `S3` with unbounded `decision_tree` (`{}`) so `oracle_impact >= 0.02`; normalized `LeakProxyInjector.expected_subtypes` to `"leakage:target_proxy"`; normalized multi-failure Jaccard sets via `_normalize_failure_set` to prevent parent/subtype double-counting.

## [Unreleased — M23] — 2026-12-07

### Added

- `benchmark/configs/full.json`: Full M23 benchmark grid spanning **864 scenarios** (`4` real datasets: `default_credit`, `magic_gamma`, `adult_income`, `covertype_1v2` × `3` model families: `decision_tree`, `random_forest`, `logistic_regression` × `24` variants covering clean controls, H1–H5 single failures across severities/transfer, hard negatives, distractors, and multi-failure compositions × `3` seeds `42, 43, 44`; `432` `dev` + `432` `heldout`).
- `benchmark/modelroot_bench/manifest.py`: Reproducibility manifest contract (`BenchmarkManifest`) capturing `schema_version`, core/benchmark/package/Python/rule-set versions, `grid_sha256`, `thresholds_sha256`, `assignment_sha256`, order-independent `results_sha256`, optional `git_commit`, and deterministic `manifest_hash`.
- `benchmark/modelroot_bench/runner.py` & `io.py`: Added `execute_grid()` using `concurrent.futures.ProcessPoolExecutor` with configurable `--workers`, hard per-scenario wall-clock timeout & tainted-pool recovery recording timed-out scenarios as `status="error"`, Phase-1 clean-control pre-caching, atomic crash-safe streaming JSONL persistence (`append_jsonl_record`, `rewrite_jsonl_atomic`), and resumable loading (`load_resumable_records`) skipping completed IDs and recovering truncated trailing lines / duplicate IDs.
- `benchmark/modelroot_bench/scenario.py`: Added additive backwards-compatible `status: Literal["completed", "error"] = "completed"` and `error: str | None = None` fields on `ScenarioResult`.
- `benchmark/modelroot_bench/cli.py`: Extended `run` command with `--workers`, `--timeout`, `--no-resume`, `--manifest`, and `--role` alongside live progress logging and automatic manifest output (`<out>.manifest.json`).
- Tests in `benchmark/tests/test_runner_parallel.py`, `test_grid.py`, `test_io.py`, and `test_contracts.py` verifying full-grid validity, manifest hash stability, per-scenario timeout error recording, kill-and-resume parity, partial/duplicate JSONL recovery, CLI parallel resume, and mini-grid serial vs parallel (`workers=4`) parity.

## [Unreleased — M24] — 2026-12-14

### Added

- M24: Held-out protocol: dev-only coordinate-wise threshold tuning, freeze with code fingerprint, guarded once-per-seed-set held-out run, RESULTS report with cluster bootstrap intervals, and FP/FN lister.

## [Unreleased — M26] — 2026-12-21

### Added

- `core/src/modelroot/explain/`: deterministic Jinja2 `TemplateExplainer`, hypothesis/status templates (`explain/templates/*.j2`), 6 cited Markdown knowledge cards (`explain/knowledge/*.md`), and evidence numeric-faithfulness validator (`check_numeric_faithfulness`).
- `core/src/modelroot/report/`: autoescaped offline HTML (`html.py` + `templates/report.html.j2`), Markdown (`md.py`), and JSON (`json.py`) report renderers following `Assessment → Hypotheses → Experiments → Evidence → Verdict` ordering.
- `core/src/modelroot/engine/pipeline.py`: attaches template explanations during `diagnose()` when `config.explain` is enabled, preserving verdicts, ranking, and `reproducibility_hash`.
- `core/src/modelroot/cli/main.py`: added `modelroot report RESULT.json --format html|md|json --out F`.
- Runtime dependency `jinja2>=3.1,<4.0` added to `core/pyproject.toml`.

## [Unreleased — M27] — 2026-12-22

### Added

- `backend/pyproject.toml` & `backend/alembic/*`: New `modelroot-backend` package (`sqlalchemy>=2.0`, `alembic>=1.13`) with SQLite WAL + `foreign_keys=ON` + `busy_timeout=5000` engine setup and initial Alembic migration (`0001_initial_schema`) creating `datasets`, `analyses`, `hypotheses`, `experiments`, `experiment_results`, `evidence`, and `reports`.
- `backend/app/db/models.py` & `backend/app/services/result_mapper.py`: Keeps `analyses.result_json` as the single authoritative `AnalysisResult` representation while atomically syncing derived typed child-table indexes (`hypotheses`, `experiments`, `experiment_results`, `evidence`) in the same database transaction and caching on-demand M26 reports in `reports`.
- `backend/app/services/storage.py` & `backend/app/services/job_service.py`: Hardened dataset file storage using server-generated UUID filenames, path-traversal guards, atomic temp-file writes, and SHA-256 checksums, plus SQLite compare-and-set `claim_next()` job claiming and startup stale-job recovery (`WORKER_RESTARTED`).
- `core/src/modelroot/engine/run_job.py` & `backend/app/worker.py`: Isolated subprocess runner (`python -m modelroot.engine.run_job`) with progress/error sidecars, POSIX `RLIMIT_AS`/`RLIMIT_CPU` enforcement (explicit `memory_limit_not_enforced_on_this_platform` recording on Windows), `MODELROOT_ALLOW_TEST_HOOKS=1`-gated `--test-hook`, and parent hard wall-clock timeouts (`MODELROOT_JOB_TIMEOUT_S`) with cross-platform process-tree termination.
- `backend/tests/`: Integration and security tests covering migrations, WAL/FK pragmas, `AnalysisResult` round-trip and child rollback, on-demand report rendering, path-traversal rejection, multi-threaded claim atomicity, subprocess E2E execution, hook gating, hard timeout termination, memory limit handling, and stale-job recovery.

## [Unreleased — M28] — 2026-12-23

### Added

- `backend/pyproject.toml`: Added `fastapi>=0.115,<1.0`, `uvicorn>=0.30,<1.0`, and `python-multipart>=0.0.12,<1.0` runtime dependencies plus `httpx>=0.27,<1.0` dev dependency.
- `backend/app/security/{upload_checks,rate_limit}.py`: Streaming CSV upload validation (`.csv` extension, media type, `\x80` pickle / `PK` zip sniffing, NUL byte and incremental UTF-8/UTF-8-BOM checks, byte cap enforced while streaming) and thread-safe in-memory per-IP token-bucket rate limiting.
- `backend/app/{main,schemas,deps}.py` & `backend/app/api/{health,meta,datasets,analyses}.py`: Thin FastAPI wrapper reusing M27 services and core contracts with `/health` at root, all resource/meta endpoints under `/api/v1`, uniform `{error:{code,message,details?}}` responses, server-side `dataset_id` path resolution, max-2 active job cap (`queued + running`), active-delete `409` guards, raw HTML/MD/JSON reports, template explanation reuse/generation (`llm` → `422 LLM_NOT_ENABLED`), `MODELROOT_BENCHMARK_RESULTS_PATH` fallback (never serving thresholds), and opt-in CORS (`MODELROOT_CORS_ORIGINS`).
- `backend/scripts/export_openapi.py` & `docs/openapi.json`: Deterministic OpenAPI JSON snapshot exporter and committed snapshot.
- `backend/tests/{test_security_primitives,test_api,test_api_security,test_api_e2e_golden}.py`: Unit, integration, security, concurrency, route-table, OpenAPI snapshot, and Golden Demo HTTP end-to-end tests.
