"""Offline fixture tests for M22 real dataset config and preprocessing loaders."""

from __future__ import annotations

import gzip
import importlib.util
import io
import zipfile

import pandas as pd
import pytest

import modelroot_bench.datasets.real as real_mod
from modelroot_bench.datasets.registry import get_dataset, list_datasets


def _make_covertype_raw_row(
    *,
    cover_type: int,
    wilderness_idx: int = 1,
    soil_idx: int = 1,
    elevation: int = 2500,
) -> list[int]:
    continuous = [elevation, 50, 10, 100, 10, 500, 210, 220, 140, 1200]
    wild = [1 if i == wilderness_idx else 0 for i in range(1, 5)]
    soil = [1 if i == soil_idx else 0 for i in range(1, 41)]
    return [*continuous, *wild, *soil, cover_type]


def test_datasets_json_and_lazy_registration() -> None:
    configs = real_mod.load_real_dataset_configs()
    assert set(configs.keys()) == {
        "default_credit",
        "magic_gamma",
        "adult_income",
        "covertype_1v2",
    }
    assert configs["default_credit"]["role"] == "dev"
    assert configs["magic_gamma"]["role"] == "dev"
    assert configs["adult_income"]["role"] == "heldout"
    assert configs["covertype_1v2"]["role"] == "heldout"

    for name, cfg in configs.items():
        assert cfg["license"] == "CC BY 4.0"
        assert str(cfg["source_url"]).startswith("https://archive.ics.uci.edu/static/public/")
        assert cfg["sha256"] is None, f"Must not invent hashes before verification: {name}"

    names = list_datasets()
    for name, cfg in configs.items():
        assert name in names
        spec = get_dataset(name)
        assert spec.role == cfg["role"]
        assert spec.target == cfg["target"]
        assert spec.positive == "1"
        assert spec.categorical_columns == tuple(cfg.get("categorical_columns") or ())

    assert get_dataset("default_credit").categorical_columns == ("SEX", "EDUCATION", "MARRIAGE")
    assert get_dataset("magic_gamma").categorical_columns == ()
    assert get_dataset("covertype_1v2").categorical_columns == ("wilderness_area", "soil_type")
    assert get_dataset("synthetic_easy").categorical_columns == ()


def test_preprocess_default_credit_and_missing_xlrd(monkeypatch: pytest.MonkeyPatch) -> None:
    cols = [
        "ID",
        "LIMIT_BAL",
        "SEX",
        "EDUCATION",
        "MARRIAGE",
        "AGE",
        *[f"PAY_{i}" for i in (0, 2, 3, 4, 5, 6)],
        *[f"BILL_AMT{i}" for i in range(1, 7)],
        *[f"PAY_AMT{i}" for i in range(1, 7)],
        "default payment next month",
    ]
    rows = [
        [
            1,
            20000,
            2.0,
            2,
            1,
            24,
            2,
            2,
            -1,
            -1,
            -2,
            -2,
            3913,
            3102,
            689,
            0,
            0,
            0,
            0,
            689,
            0,
            0,
            0,
            0,
            1,
        ],
        [
            2,
            120000,
            1.0,
            1,
            2,
            26,
            -1,
            2,
            0,
            0,
            0,
            2,
            2682,
            1725,
            2682,
            3272,
            3455,
            3261,
            0,
            1000,
            1000,
            1000,
            0,
            2000,
            0,
        ],
    ]
    raw_df = pd.DataFrame(rows, columns=cols)
    df = real_mod.preprocess_default_credit(raw_df)

    assert "ID" not in df.columns
    assert "default_payment_next_month" in df.columns
    assert df.shape == (2, 24)
    assert set(df["default_payment_next_month"].tolist()) == {0, 1}
    assert pd.api.types.is_integer_dtype(df["default_payment_next_month"])
    for cat_col in ("SEX", "EDUCATION", "MARRIAGE"):
        assert df[cat_col].dtype == object
    assert df["SEX"].tolist() == ["2", "1"]

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="xlrd>=2.0.1"):
        real_mod.load_default_credit_from_excel(io.BytesIO(b"not_xls"))


def test_preprocess_magic_gamma_dedup_binarize_and_shuffle() -> None:
    lines = [
        "10.0,5.0,2.5,0.2,0.1,1.0,2.0,3.0,4.0,50.0,g",
        "10.0,5.0,2.5,0.2,0.1,1.0,2.0,3.0,4.0,50.0,g",  # exact duplicate
        "11.0,6.0,2.6,0.3,0.1,1.1,2.1,3.1,4.1,51.0,g",
        "20.0,8.0,3.1,0.5,0.2,2.0,3.0,4.0,5.0,70.0,h",
        "22.0,9.0,3.3,0.6,0.3,2.2,3.2,4.2,5.2,72.0,h",
    ]
    csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    df1 = real_mod.preprocess_magic_gamma(io.BytesIO(csv_bytes), shuffle_seed=159)
    df2 = real_mod.preprocess_magic_gamma(io.BytesIO(csv_bytes), shuffle_seed=159)

    pd.testing.assert_frame_equal(df1, df2)
    assert df1.shape == (4, 11)
    assert df1.duplicated().sum() == 0
    assert set(df1["class"].tolist()) == {0, 1}
    assert int((df1["class"] == 1).sum()) == 2
    assert int((df1["class"] == 0).sum()) == 2

    bad_csv = b"10.0,5.0,2.5,0.2,0.1,1.0,2.0,3.0,4.0,50.0,x\n"
    with pytest.raises(ValueError, match="class labels"):
        real_mod.preprocess_magic_gamma(io.BytesIO(bad_csv))


def test_preprocess_adult_income_whitespace_missing_and_fnlwgt() -> None:
    raw_text = (
        b"39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, "
        b"Not-in-family, White, Male, 2174, 0, 40, United-States, <=50K\n"
        b"50, ?, 83311, Bachelors, 13, Married-civ-spouse, Exec-managerial, "
        b"Husband, White, Male, 0, 0, 13, ?, >50K\n"
    )
    df = real_mod.preprocess_adult_income(io.BytesIO(raw_text))

    assert "fnlwgt" not in df.columns
    assert df.shape == (2, 14)
    assert df["income"].tolist() == [0, 1]
    assert df.loc[0, "workclass"] == "State-gov"
    assert pd.isna(df.loc[1, "workclass"])
    assert pd.isna(df.loc[1, "native_country"])

    bad_text = (
        b"39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, "
        b"Not-in-family, White, Male, 2174, 0, 40, United-States, UNKNOWN\n"
    )
    with pytest.raises(ValueError, match="target labels"):
        real_mod.preprocess_adult_income(io.BytesIO(bad_text))


def test_preprocess_covertype_1v2_decode_stratify_and_validate() -> None:
    rows = []
    # Add 12 rows of class 1, 18 rows of class 2, plus class 3/7 distractors to filter out
    for i in range(12):
        rows.append(
            _make_covertype_raw_row(
                cover_type=1, wilderness_idx=(i % 4) + 1, soil_idx=(i % 40) + 1, elevation=2500 + i
            )
        )
    for i in range(18):
        rows.append(
            _make_covertype_raw_row(
                cover_type=2, wilderness_idx=(i % 4) + 1, soil_idx=(i % 40) + 1, elevation=2700 + i
            )
        )
    for i in range(5):
        rows.append(
            _make_covertype_raw_row(cover_type=3, wilderness_idx=1, soil_idx=5, elevation=3000 + i)
        )

    raw_df = pd.DataFrame(rows)
    df_sub = real_mod.preprocess_covertype_1v2(raw_df, subsample_n=10, shuffle_seed=31)
    assert df_sub.shape == (10, 13)
    assert set(df_sub["Cover_Type"].tolist()) == {0, 1}
    # 12/(12+18) = 0.40 => 4 positive out of 10
    assert int((df_sub["Cover_Type"] == 1).sum()) == 4
    assert df_sub["wilderness_area"].str.startswith("area_").all()
    assert df_sub["soil_type"].str.startswith("soil_").all()

    # Deterministic repeat
    df_sub2 = real_mod.preprocess_covertype_1v2(raw_df, subsample_n=10, shuffle_seed=31)
    pd.testing.assert_frame_equal(df_sub, df_sub2)

    # Reject non-exclusive one-hot encoding
    bad_df = pd.DataFrame([_make_covertype_raw_row(cover_type=1)])
    bad_df.iloc[0, 11] = 1  # now two wilderness bits = 1
    with pytest.raises(ValueError, match="mutually exclusive"):
        real_mod.preprocess_covertype_1v2(bad_df)


def test_load_real_dataset_cache_precedence_and_missing_error(
    tmp_path: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path  # type: ignore[assignment]
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        real_mod.load_real_dataset("adult_income", data_dir=data_dir)  # type: ignore[arg-type]

    # Build raw zip cache for covertype_1v2 (.covtype.data.gz inside covertype_1v2.zip)
    raw_dir = data_dir / "raw"  # type: ignore[operator]
    raw_dir.mkdir(parents=True)
    cov_rows = [
        _make_covertype_raw_row(cover_type=1, wilderness_idx=2, soil_idx=7, elevation=2400),
        _make_covertype_raw_row(cover_type=2, wilderness_idx=4, soil_idx=12, elevation=2600),
    ]
    csv_payload = pd.DataFrame(cov_rows).to_csv(header=False, index=False).encode("utf-8")
    gz_payload = gzip.compress(csv_payload)
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("covtype.data.gz", gz_payload)
    (raw_dir / "covertype_1v2.zip").write_bytes(zip_buf.getvalue())

    df_from_zip = real_mod.load_real_dataset("covertype_1v2", data_dir=data_dir)  # type: ignore[arg-type]
    assert df_from_zip.shape == (2, 13)
    assert set(df_from_zip["wilderness_area"].tolist()) == {"area_2", "area_4"}

    # Processed CSV cache preserves string categoricals even for integer codes in default_credit
    proc_dir = data_dir / "processed"  # type: ignore[operator]
    proc_dir.mkdir(parents=True)
    dc_df = pd.DataFrame(
        {
            "LIMIT_BAL": [20000.0, 50000.0],
            "SEX": ["2", "1"],
            "EDUCATION": ["2", "1"],
            "MARRIAGE": ["1", "2"],
            "AGE": [24.0, 35.0],
            **{f"PAY_{i}": [0.0, 0.0] for i in (0, 2, 3, 4, 5, 6)},
            **{f"BILL_AMT{i}": [100.0, 200.0] for i in range(1, 7)},
            **{f"PAY_AMT{i}": [50.0, 60.0] for i in range(1, 7)},
            "default_payment_next_month": [1, 0],
        }
    )
    dc_df.to_csv(proc_dir / "default_credit.csv", index=False)
    monkeypatch.setenv("MODELROOT_DATA_DIR", str(data_dir))
    loaded_dc = get_dataset("default_credit").load()
    assert loaded_dc["SEX"].dtype == object
    assert loaded_dc["SEX"].tolist() == ["2", "1"]
    assert pd.api.types.is_integer_dtype(loaded_dc["default_payment_next_month"])


def test_assignment_policy_sha256_and_immutability(tmp_path: pytest.TempPathFactory) -> None:
    import json

    cfg_path = real_mod.get_datasets_config_path()
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    expected_sha = real_mod.compute_assignment_sha256(raw["assignment_policy"])
    assert raw.get("assignment_sha256") == expected_sha
    assert raw["assignment_policy"] == {
        "dev": ["default_credit", "magic_gamma"],
        "heldout": ["adult_income", "covertype_1v2"],
    }
    assert real_mod.verify_assignment_policy(raw, config_path=cfg_path) == expected_sha

    # Tampering assignment_policy without matching hash fails
    bad_policy = json.loads(json.dumps(raw))
    bad_policy["assignment_policy"]["dev"] = ["default_credit"]
    bad_policy["assignment_policy"]["heldout"] = ["adult_income", "covertype_1v2", "magic_gamma"]
    tampered_file = tmp_path / "tampered_policy.json"  # type: ignore[operator]
    tampered_file.write_text(json.dumps(bad_policy), encoding="utf-8")
    with pytest.raises(ValueError, match="assignment_sha256 mismatch"):
        real_mod.load_real_dataset_configs(tampered_file)

    # Mismatched dataset role fails even if assignment_sha256 is absent
    bad_role = json.loads(json.dumps(raw))
    bad_role.pop("assignment_sha256", None)
    bad_role["datasets"]["adult_income"]["role"] = "dev"
    role_file = tmp_path / "bad_role.json"  # type: ignore[operator]
    role_file.write_text(json.dumps(bad_role), encoding="utf-8")
    with pytest.raises(ValueError, match="violates immutable assignment_policy"):
        real_mod.load_real_dataset_configs(role_file)


def test_all_m22_injectors_apply_to_all_four_real_dataset_schema_stubs() -> None:
    """Acceptance check: every benchmark injector applies to all 4 real-dataset schema stubs."""
    import numpy as np

    from modelroot_bench.datasets.registry import DatasetSpec
    from modelroot_bench.inject import get_injector

    rng = np.random.default_rng(2026)
    n = 600

    # 1. Default Credit schema stub (categorical numeric codes + continuous features)
    dc_df = pd.DataFrame(
        {
            "LIMIT_BAL": rng.uniform(10000, 200000, size=n),
            "SEX": pd.Series(rng.choice(["1", "2"], size=n), dtype=object),
            "EDUCATION": pd.Series(rng.choice(["1", "2", "3"], size=n), dtype=object),
            "MARRIAGE": pd.Series(rng.choice(["1", "2"], size=n), dtype=object),
            "AGE": rng.integers(21, 70, size=n),
            "PAY_0": rng.integers(-1, 3, size=n),
            "BILL_AMT1": rng.normal(25000, 10000, size=n),
            "PAY_AMT1": rng.uniform(0, 10000, size=n),
            "default_payment_next_month": rng.integers(0, 2, size=n),
        }
    )
    # 2. MAGIC Gamma schema stub (pure continuous)
    mg_df = pd.DataFrame(
        {
            "fLength": rng.uniform(10, 150, size=n),
            "fWidth": rng.uniform(5, 80, size=n),
            "fSize": rng.uniform(2, 5, size=n),
            "fAlpha": rng.uniform(0, 90, size=n),
            "fDist": rng.uniform(20, 300, size=n),
            "class": rng.integers(0, 2, size=n),
        }
    )
    # 3. Adult Income schema stub (categoricals with missing values + numeric)
    ad_df = pd.DataFrame(
        {
            "age": rng.integers(18, 80, size=n),
            "workclass": pd.Series(
                rng.choice(["Private", "Self-emp", None], size=n, p=[0.6, 0.25, 0.15]),
                dtype=object,
            ),
            "education_num": rng.integers(5, 16, size=n),
            "occupation": pd.Series(
                rng.choice(["Tech", "Sales", "Exec", None], size=n, p=[0.3, 0.3, 0.3, 0.1]),
                dtype=object,
            ),
            "hours_per_week": rng.integers(20, 60, size=n),
            "income": rng.integers(0, 2, size=n),
        }
    )
    # 4. Covertype 1v2 schema stub (continuous + decoded categoricals)
    cov_df = pd.DataFrame(
        {
            "Elevation": rng.integers(2000, 3500, size=n),
            "Aspect": rng.integers(0, 360, size=n),
            "Slope": rng.integers(0, 45, size=n),
            "wilderness_area": pd.Series(
                rng.choice(["area_1", "area_2", "area_3", "area_4"], size=n), dtype=object
            ),
            "soil_type": pd.Series(
                rng.choice(["soil_1", "soil_2", "soil_10", "soil_29"], size=n), dtype=object
            ),
            "Cover_Type": rng.integers(0, 2, size=n),
        }
    )

    stubs = [
        (
            dc_df,
            DatasetSpec(
                name="stub_dc",
                load=lambda: dc_df.copy(),
                target="default_payment_next_month",
                positive="1",
                role="dev",
                categorical_columns=("SEX", "EDUCATION", "MARRIAGE"),
            ),
        ),
        (
            mg_df,
            DatasetSpec(
                name="stub_mg",
                load=lambda: mg_df.copy(),
                target="class",
                positive="1",
                role="dev",
            ),
        ),
        (
            ad_df,
            DatasetSpec(
                name="stub_ad",
                load=lambda: ad_df.copy(),
                target="income",
                positive="1",
                role="heldout",
                categorical_columns=("workclass", "occupation"),
            ),
        ),
        (
            cov_df,
            DatasetSpec(
                name="stub_cov",
                load=lambda: cov_df.copy(),
                target="Cover_Type",
                positive="1",
                role="heldout",
                categorical_columns=("wilderness_area", "soil_type"),
            ),
        ),
    ]

    single_injectors = [
        ("clean_control", ""),
        ("overfitting", "S1"),
        ("imbalance", "S1"),
        ("leak_duplicate", "S1"),
        ("leak_identifier", "S1"),
        ("leak_proxy", "S2"),
        ("subgroup", "S2"),
        ("shift", "S2"),
        ("hard_negative_highcard", ""),
        ("hard_negative_separable", ""),
        ("hard_negative_strong", ""),
        ("label_noise", "S1"),
        ("missing", "S1"),
        ("outliers", "S1"),
    ]

    for stub_df, spec in stubs:
        for label, sev in single_injectors:
            scen = get_injector(label).apply(df=stub_df, dataset_spec=spec, severity=sev, seed=7)
            assert set(pd.to_numeric(scen.df[spec.target]).unique()).issubset({0, 1})
            assert scen.df[spec.target].nunique() == 2

        comp_scen = get_injector("compose").apply(
            df=stub_df,
            dataset_spec=spec,
            severity="",
            seed=7,
            params={
                "injections": [
                    {"label": "label_noise", "severity": "S1"},
                    {"label": "shift", "severity": "S2"},
                ]
            },
        )
        assert [f.label for f in comp_scen.ground_truth.injected] == ["shift"]
        assert comp_scen.ground_truth.distractors == ["label_noise"]
        assert comp_scen.current_df is not None
