# ModelRoot

### An Automated ML Failure Diagnosis and Experimentation Engine

ModelRoot is a machine learning diagnostic system designed to investigate why a binary classification model underperforms.

Instead of simply reporting evaluation metrics, ModelRoot analyzes model behavior, investigates potential failure causes, runs controlled experiments, and ranks possible diagnoses using statistical evidence.

The goal is to make ML model debugging more systematic, reproducible, and evidence-driven.

---

## The Problem

Building a machine learning model is only one part of the process. A model can achieve reasonable overall performance while still suffering from problems such as:

- Overfitting to training data.
- Imbalanced target classes.
- Data leakage.
- Poor performance on specific subgroups.
- Distribution shifts between training and evaluation data.

These problems are not always obvious from accuracy, precision, recall, or other evaluation metrics alone.

ModelRoot aims to automate the investigation of these failures rather than relying entirely on manual trial and error.

---

## How ModelRoot Works

ModelRoot follows a structured diagnostic workflow:

```mermaid
flowchart TD
    A["Input Dataset"] --> B["Data Profiling"]
    B --> C["Baseline Model"]
    C --> D["Underperformance Analysis"]
    D --> E["Generate Failure Hypotheses"]
    E --> F["Controlled Experiments"]
    F --> G["Statistical Evaluation"]
    G --> H["Ranked Diagnoses"]
    H --> I["Diagnostic Report"]
```

Each suspected failure is investigated through targeted experiments. The resulting evidence is used to determine which explanations are supported by the observed model behavior.

---

## Failure Hypotheses

ModelRoot currently investigates five major categories of ML failure.

| Hypothesis | Description |
|---|---|
| H1 — Overfitting | Detects whether a model performs substantially better on training data than on unseen data. |
| H2 — Class Imbalance | Investigates whether an underrepresented target class contributes to poor model performance. |
| H3 — Data Leakage | Looks for features or relationships that may expose target information to the model. |
| H4 — Subgroup Failure | Investigates whether model performance differs significantly across data subgroups. |
| H5 — Distribution Shift | Investigates changes in data distributions that may affect model generalization. |

The system uses controlled interventions and statistical testing to evaluate these hypotheses.

---

## Key Features

- **Automated Failure Diagnosis:** Systematically investigates potential causes of model underperformance.
- **Controlled Experiments:** Uses targeted interventions to test individual failure hypotheses.
- **Statistical Evidence:** Evaluates experimental results using statistical procedures rather than relying only on metric differences.
- **Ranked Diagnoses:** Ranks suspected failure causes according to the evidence collected.
- **Multi-Failure Evaluation:** Supports evaluation of scenarios containing multiple simultaneous failure conditions.
- **Reproducible Benchmarking:** Uses deterministic scenario configurations and seeds to support repeatable experiments.
- **Real-World Dataset Evaluation:** Includes a benchmark framework for evaluating diagnostic behavior on real datasets.

---

## Real-Data Benchmark — M22

ModelRoot includes a real-data benchmark designed to evaluate its diagnostic capabilities under different failure conditions.

### Development datasets

| Dataset | Source |
|---|---|
| Default Credit | UCI Machine Learning Repository |
| MAGIC Gamma Telescope | UCI Machine Learning Repository |

### Benchmark composition

The M22 development benchmark contains 27 scenarios:

| Scenario category | Number of scenarios |
|---|---:|
| Single failure | 12 |
| Distractor | 6 |
| Multiple failures | 5 |
| Clean control | 2 |
| Hard negative | 2 |
| **Total** | **27** |

The benchmark evaluates diagnostic precision, recall, attribution quality, false-positive behavior, and multi-failure identification.

### M22 Benchmark Results

<details>
<summary><strong>View benchmark results</strong></summary>

| Metric | Lenient | Strict |
|---|---:|---:|
| Macro Precision | 0.7317 | 0.8056 |
| Macro Recall | 0.8250 | 0.6750 |
| Macro F1 | 0.7481 | 0.7204 |

Additional results:

| Metric | Result |
|---|---:|
| Adjusted Precision | 0.8111 |
| Top-1 Attribution Accuracy | 91.67% |
| Attribution Mean Reciprocal Rank | 0.9167 |
| Multi-Failure Jaccard | 0.4000 |
| Clean-Control Adjusted FPR | 0.0000 |
| Distractor Adjusted FPR | 0.3333 |
| Distractor-to-Overfitting False Positives | 0/6 |

**Important:** These results represent the 27-scenario M22 development benchmark. They are not a guarantee of performance on arbitrary datasets. The benchmark is still relatively small, and some failure categories require further improvement.

</details>

---

## Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| ML and Data Processing | Machine Learning and statistical analysis libraries |
| Testing | Pytest |
| Code Quality | Ruff |
| Static Type Checking | MyPy |
| Benchmarking | Custom ModelRoot benchmark framework |
| Version Control | Git and GitHub |

---

## Project Structure

```text
ModelRoot/
│
├── core/
│   ├── src/
│   │   └── modelroot/
│   │       ├── hypotheses/
│   │       └── ...
│   └── tests/
│
├── benchmark/
│   ├── modelroot_bench/
│   │   ├── datasets/
│   │   ├── inject/
│   │   └── ...
│   │
│   ├── configs/
│   │   └── dev_real_m22.json
│   │
│   ├── tests/
│   └── results/
│
├── CHANGELOG.md
├── MASTER_PLAN.md
└── README.md
```

- `core/` contains the main diagnostic engine and its tests.
- `benchmark/` contains benchmark datasets, failure injectors, scenario configurations, evaluation, and scoring.
- `benchmark/configs/` contains reproducible benchmark configurations.
- `benchmark/results/` stores locally generated benchmark outputs.

Raw and processed datasets are kept outside version control.

---

## Running the Benchmark

After setting up the project dependencies, run the M22 development benchmark from the repository root:

```bash
python -m modelroot_bench run \
    --grid dev_real_m22 \
    --out benchmark/results/dev_real_m22.jsonl
```

Generate the benchmark score report:

```bash
python -m modelroot_bench score \
    --in benchmark/results/dev_real_m22.jsonl \
    --out benchmark/results/dev_real_m22_score.json \
    --seed 42
```

The benchmark configuration is available at:

`benchmark/configs/dev_real_m22.json`

---

## Testing and Code Quality

ModelRoot uses automated tests and static analysis to maintain code quality.

The project includes:

- Unit and integration tests.
- Benchmark-specific tests.
- Ruff linting and formatting checks.
- Strict MyPy type checking.
- Git diff whitespace validation.

The non-slow core and benchmark test suites have passed following the M22 implementation.

---

## Current Scope and Limitations

ModelRoot is an actively developed project.

The M22 milestone established the real-data benchmark infrastructure and evaluated the diagnostic engine across 27 development scenarios.

Current evaluation also highlights areas for improvement, particularly in overfitting detection, subgroup diagnosis, and multi-failure identification.

Further development will focus on improving diagnostic reliability, expanding evaluation coverage, and strengthening statistical validation.

---

## Project Status

**M22 — Real-Data Benchmark and Quality Validation: Completed**

The M22 implementation and benchmark results have been committed to the main branch.

Further development is ongoing.

---

## Author

**Ashika Shetty**

B.Tech — Information Technology

GitHub: [Ashika-1010](https://github.com/Ashika-1010)

---

*ModelRoot — Making machine learning failure diagnosis more systematic and evidence-driven.*
