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
