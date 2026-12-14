# ModelRoot Benchmark (`modelroot-bench`)

Failure-injection benchmark architecture, real-world datasets, distractors, multi-failure compositions, and scoring engine for the ModelRoot diagnosis pipeline.

---

## 1. M22 Real-World Datasets & Dev / Held-Out Split

Dataset specifications and assignment policy live in [`benchmark/configs/datasets.json`](configs/datasets.json). Role separation is locked by an immutable canonical digest (`assignment_sha256`: `396e7594aef2a5acc3979d0766cc507b3d58c972c7c2d16a25dfdd0a0ee09c87`) verified in [`real.py`](modelroot_bench/datasets/real.py).

| Dataset | UCI ID | Role | License | Rows | Cols | Positive Rate | Categorical Columns | Source |
|---|---:|---|---|---:|---:|---:|---|---|
| Default of Credit Card Clients (`default_credit`) | #350 | `dev` | CC BY 4.0 | 30,000 | 24 | 22.12% (0.2212) | `SEX`, `EDUCATION`, `MARRIAGE` | [UCI #350](https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip) |
| MAGIC Gamma Telescope (`magic_gamma`) | #159 | `dev` | CC BY 4.0 | 18,905 | 11 | 34.77% (0.3477) | *(all numeric)* | [UCI #159](https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip) |
| Adult Income (`adult_income`) | #2 | `heldout` | CC BY 4.0 | 32,561 | 14 | 24.08% (0.2408) | 8 Census categoricals | [UCI #2](https://archive.ics.uci.edu/static/public/2/adult.zip) |
| Covertype Classes 1 vs 2 (`covertype_1v2`) | #31 | `heldout` | CC BY 4.0 | 30,000 | 13 | 42.78% (0.4278) | `wilderness_area`, `soil_type` | [UCI #31](https://archive.ics.uci.edu/static/public/31/covertype.zip) |

> **Held-out isolation:** `adult_income` (#2) and `covertype_1v2` (#31) are strictly held-out until M24 frozen-threshold evaluation. No development configs, tuning, or M22 benchmark runs evaluate on held-out datasets (CI tests exercise them strictly through offline schema stubs).

---

## 2. Distractors & Multi-Failure Composition (M22)

- **Distractor injectors** (`ground_truth.injected = []`, `distractors = [<type>]`):
  - `label_noise`: uniform symmetric target flips (`S1=5%`, `S2=15%`, `S3=30%`; capped below `0.5`, matching §6.3).
  - `missing`: MCAR missing values (`S1=10%`, `S2=30%`, `S3=50%`; preserves >= 2 observed training values per column, matching §6.3).
  - `outliers`: heavy-tailed numeric perturbations (`S1=1% @ 5 std`, `S2=3% @ 8 std`, `S3=5% @ 12 std`; categoricals/booleans untouched, matching §6.3).
- **Multi-failure & distractor-failure compositions (`ComposedInjector`):**
  - Enforces compatibility and ordering constraints (e.g., `imbalance` before `overfitting`, `leakage:identifier` before `subgroup`, `shift` or `leak_proxy:S3t` last as `current_df` owner, no duplicate destruction after `leakage:duplicate`).
  - Spawns per-component deterministic seeds via `SeedManager(seed).spawn(f"compose:{idx}:{label}")` and propagates `clean_df`, `current_df`, merged `metadata`, and merged `expected_subtypes`.
- **Scoring (`scoring.py`):**
  - Computes lenient/strict per-hypothesis Precision, Recall, F1, Adjusted FP (discounting natural flags present in the matching dataset/model `clean_control`), `fpr_by_class`, and **`distractor_overfitting_confusion`** (raw & adjusted rates of false `overfitting` attributions on distractor scenarios).

---

## 3. Reproducibility Commands (Windows PowerShell)

```powershell
# 1. Download and preprocess datasets locally (data/ is gitignored)
.\.venv\Scripts\python.exe benchmark/scripts/download_data.py --dataset all

# 2. Verify SHA-256 digests of cached raw archives and processed CSVs
.\.venv\Scripts\python.exe benchmark/scripts/download_data.py --verify-only

# 3. Execute M22 development real-data suite (default_credit + magic_gamma only)
.\.venv\Scripts\python.exe -m modelroot_bench run --grid dev_real_m22 --out benchmark/results/dev_real_m22.jsonl

# 4. Score results and inspect report
.\.venv\Scripts\python.exe -m modelroot_bench score --in benchmark/results/dev_real_m22.jsonl --out benchmark/results/dev_real_m22_score.json --seed 42

# 5. Execute M23 parallel resumable full grid (dev datasets only prior to M24 freeze)
.\.venv\Scripts\python.exe -m modelroot_bench run --grid full --role dev --workers 4 --timeout 600 --out benchmark/results/full_dev.jsonl
# Re-running the same command automatically resumes from completed scenario IDs in full_dev.jsonl
```

### Expected Runtime Notes (M23 Full Grid)

- `full.json` defines **864 scenarios** (`432 dev` + `432 heldout`, `24` variants × `3` algorithms × `3` seeds per dataset).
- Pre-cached `clean_control` scenarios execute first so dependent scenarios reuse baseline clean statuses across workers; streaming JSONL flushes each scenario immediately and writes `<out>.manifest.json`.
- Observed pre-correction mean on `default_credit` + `magic_gamma` (`decision_tree`) was `36.87s/scenario` serial; with `random_forest` and `logistic_regression` included, expect roughly `7–14` CPU-hours across all `864` scenarios (or ~`1.5–3.5` wall-clock hours with `--workers 4` on `dev` alone, ~`3.5–7` wall-clock hours for all `864` scenarios depending on CPU cores).

---

## 4. Executed M22 Development Benchmark Results (`dev_real_m22` — Pre-Correction Baseline)

> [!NOTE]
> The saved outputs in [`benchmark/results/dev_real_m22.jsonl`](results/dev_real_m22.jsonl) and [`benchmark/results/dev_real_m22_score.json`](results/dev_real_m22_score.json) reflect the **pre-correction baseline** run before the M22 quality fixes (adaptive exact margin test in `SubgroupHypothesis`, `OverfittingInjector` holdout scaling up to 2,000 rows, localized categorical slice selection in `SubgroupInjector`, §6.3 distractor severities, `magic_gamma` `leak_duplicate` S3 unbounded DT scenario, normalized multi-failure Jaccard, and `leakage:target_proxy` key normalization). Re-run section 3 commands above to regenerate post-correction artifacts.

Executed across all **27 scenarios** in the initial [`benchmark/configs/dev_real_m22.json`](configs/dev_real_m22.json) on `default_credit` (#350) and `magic_gamma` (#159) using bounded `decision_tree` (`max_depth=6`, `seed=42`); structured report saved at [`benchmark/results/dev_real_m22_score.json`](results/dev_real_m22_score.json) (total diagnosis runtime: `995.41s`, mean `36.87s/scenario`).

### Aggregate Metrics (`n = 27`)

| Metric | Lenient | Strict |
|---|---:|---:|
| Macro Precision | 0.5818 | 0.6667 |
| Macro Recall | 0.6667 | 0.4907 |
| Macro F1 | 0.6644 | 0.6190 |
| Adjusted Precision / F1 | 0.7214 / 0.7732 | 0.6667 / 0.6190 |
| Clean Control FPR (raw / adjusted) | 0.5000 / 0.0000 | — |
| Distractor FPR (raw / adjusted, n=6) | 0.3333 / 0.0000 | — |
| **Distractor -> Overfitting Confusion (n=6)** | **0.0000 (0/6)** | **0.0000 (0/6)** |
| Hard Negative FPR (raw / adjusted, n=2) | 1.0000 / 0.5000 | — |
| Single-Failure Top-1 / MRR (n=12) | 0.5833 / 0.5833 | — |
| Multi-Failure Strict Jaccard (n=5) | — | 0.1667 |

### Oracle vs. Actual Detection Outcomes & Observed Limitations

- **Adjusted FP suppression on `default_credit`:** On `default_credit` clean control (`oracle_impact = 0.0067`, `no_effect = True`), strong native payment feature `PAY_0` triggers `leakage:target_proxy = weakly_supported`. Adjusted FPR eliminates this natural baseline flag across `clean_control` (`0.0000`) and `distractor` (`0.0000`) scenarios.
- **Distractor resistance:** `label_noise` (`0.0582` / `0.1771` oracle impact) and `missing` (`0.0387` / `0.0474` impact) measurably degraded model accuracy (`no_effect = False`), while `outliers` (`0.0046` / `0.0179`) remained below the `0.02` effect gate. Across all 6 distractor scenarios, ModelRoot produced **`0.0000` overfitting false positives** and **`0.0000` adjusted FPR**.
- **Failures reliably detected on real dev data:**
  - `imbalance` (`3/3`, `imbalance:distortion = supported`, oracle impacts `0.2368`, `0.1653`, `0.1174`).
  - `leakage:identifier` (`2/2`, `supported`, including `default_credit_leak_identifier_S2_subgroup_S2` alongside `subgroup:intrinsic_or_unresolved = supported`).
  - `leakage:target_proxy` (`2/2` lenient: `magic_gamma S3 = weakly_supported`; `default_credit S3t` transfer proxy = `supported` alongside `shift = supported`).
  - `shift` (`4/4` lenient Recall `1.0`: `default_credit = supported`, `magic_gamma = weakly_supported`, `subgroup+shift = weakly_supported`, `missing+shift = weakly_supported`).
- **Known limitations documented from the pre-correction baseline (addressed by post-audit M22 fixes; pending full 27-scenario re-execution):**
  1. `overfitting` `S2` (`4/4` scenarios: single + composed, oracle impacts `0.1109`–`0.1525`) previously returned `inconclusive` due to the artificial `n_holdout <= 300` cap (`OverfittingInjector` now allocates `min(2000, max(200, total_rows // 4))`).
  2. `magic_gamma_leak_duplicate_S2` previously had `oracle_impact = 0.0136` (`no_effect = True`) and diagnosed `rejected` (`dev_real_m22.json` updated to `S3` with unbounded tree params `{}`).
  3. Standalone `subgroup` `S2` previously returned `inconclusive` due to fixed `n_grid_eval = 5000` Lipschitz slack on large holdouts and majority-category selection (`SEX == "2"`); `SubgroupHypothesis` now uses `exact_margin_test_adaptive` and `SubgroupInjector` avoids broad majority levels (`> 0.40` share).
  4. `magic_gamma_hard_negative_strong` triggered `leakage:target_proxy = weakly_supported` (`adjusted_fp = 1`), matching M16's documented domain-review limitation that statistically predictive legitimate features require domain knowledge to separate from proxy leakage.
