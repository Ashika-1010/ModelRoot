"""Real-world tabular binary classification dataset loaders (M22).

Provides deterministic, offline-testable preprocessing and cached loading for:
- Development: ``default_credit`` (UCI #350), ``magic_gamma`` (UCI #159)
- Held-out: ``adult_income`` (UCI #2), ``covertype_1v2`` (UCI #31)

Dataset acquisition is handled separately by ``benchmark/scripts/download_data.py``;
registering these datasets does not trigger network requests or disk reads until
``DatasetSpec.load()`` is invoked.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import zipfile
from functools import partial
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd

from modelroot_bench.datasets.registry import DatasetSpec, register_dataset

DEFAULT_CREDIT_COLUMNS_CATEGORICAL = ("SEX", "EDUCATION", "MARRIAGE")

MAGIC_COLUMNS: list[str] = [
    "fLength",
    "fWidth",
    "fSize",
    "fConc",
    "fConc1",
    "fAsym",
    "fM3Long",
    "fM3Trans",
    "fAlpha",
    "fDist",
    "class",
]

ADULT_COLUMNS: list[str] = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

ADULT_CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
)

ADULT_NUMERIC_COLUMNS: tuple[str, ...] = (
    "age",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
)

COVERTYPE_CONTINUOUS_COLUMNS: list[str] = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]


def _repo_benchmark_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def get_datasets_config_path() -> Path:
    """Return the path to ``benchmark/configs/datasets.json``."""
    return _repo_benchmark_dir() / "configs" / "datasets.json"


def compute_assignment_sha256(assignment_policy: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest for the dev/held-out dataset assignment."""
    canonical = json.dumps(assignment_policy, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_assignment_policy(raw_config: dict[str, Any], *, config_path: Path | None = None) -> str:
    """Validate immutable dev/held-out dataset role assignment and optional SHA-256 lock."""
    loc = f" in {config_path}" if config_path is not None else ""
    policy = raw_config.get("assignment_policy")
    if not isinstance(policy, dict):
        raise ValueError(f"Invalid datasets config{loc}: missing 'assignment_policy' object.")

    dev_raw = policy.get("dev")
    held_raw = policy.get("heldout")
    if not isinstance(dev_raw, list) or not isinstance(held_raw, list):
        raise ValueError(
            f"Invalid assignment_policy{loc}: 'dev' and 'heldout' must be lists of dataset names."
        )

    computed_sha = compute_assignment_sha256(policy)
    recorded_sha = raw_config.get("assignment_sha256")
    if recorded_sha is not None and (
        not isinstance(recorded_sha, str) or recorded_sha.lower() != computed_sha
    ):
        raise ValueError(
            f"Immutable assignment_sha256 mismatch{loc}: "
            f"expected {computed_sha}, found {recorded_sha!r}."
        )

    dev_set = {str(x) for x in dev_raw}
    held_set = {str(x) for x in held_raw}
    overlap = sorted(dev_set & held_set)
    if overlap:
        raise ValueError(f"Invalid assignment_policy{loc}: overlapping roles for {overlap}.")

    datasets = raw_config.get("datasets")
    if not isinstance(datasets, dict):
        raise ValueError(f"Invalid datasets config{loc}: missing 'datasets' object.")

    for name, cfg in datasets.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"Invalid dataset entry {name!r}{loc}.")
        role = cfg.get("role")
        expected_role = "dev" if name in dev_set else ("heldout" if name in held_set else None)
        if expected_role is None or role != expected_role:
            raise ValueError(
                f"Dataset {name!r} role={role!r} violates immutable assignment_policy{loc}."
            )

    return computed_sha


def load_real_dataset_configs(config_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load the immutable real-dataset specification config dictionary."""
    path = config_path or get_datasets_config_path()
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    verify_assignment_policy(raw, config_path=path)
    datasets = raw.get("datasets")
    if not isinstance(datasets, dict):
        raise ValueError(f"Invalid datasets config in {path}: missing 'datasets' object.")
    return {str(k): dict(v) for k, v in datasets.items()}


def get_default_data_dir() -> Path:
    """Resolve the local data cache directory (``MODELROOT_DATA_DIR`` or ``benchmark/data``)."""
    env_dir = os.environ.get("MODELROOT_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return _repo_benchmark_dir() / "data"


def _normalize_categorical_series(series: pd.Series) -> pd.Series:
    vals: list[Any] = []
    for item in series.tolist():
        if pd.isna(item):
            vals.append(np.nan)
            continue
        if isinstance(item, float | np.floating) and float(item).is_integer():
            vals.append(str(int(item)))
            continue
        text = str(item).strip()
        if text == "" or text == "?":
            vals.append(np.nan)
        else:
            vals.append(text)
    return pd.Series(vals, index=series.index, dtype=object)


def _find_zip_member(zf: zipfile.ZipFile, member_name: str) -> str:
    names = zf.namelist()
    if member_name in names:
        return member_name
    target_lower = member_name.lower()
    for name in names:
        if Path(name).name.lower() == target_lower:
            return name
    raise FileNotFoundError(
        f"Expected archive member {member_name!r} not found in zip archive: {names}"
    )


def preprocess_default_credit(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean and normalize the Default of Credit Card Clients DataFrame."""
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    if "default payment next month" in df.columns:
        df = df.rename(columns={"default payment next month": "default_payment_next_month"})

    target_col = "default_payment_next_month"
    if target_col not in df.columns:
        raise ValueError(
            f"default_credit missing target column {target_col!r}; found {list(df.columns)}."
        )

    y_num = pd.to_numeric(df[target_col], errors="raise")
    if not y_num.isin([0, 1]).all():
        raise ValueError("default_credit target must contain only binary 0/1 values.")
    df[target_col] = y_num.astype(int)

    for cat_col in DEFAULT_CREDIT_COLUMNS_CATEGORICAL:
        if cat_col not in df.columns:
            raise ValueError(f"default_credit missing categorical column {cat_col!r}.")
        df[cat_col] = _normalize_categorical_series(df[cat_col])

    for col in df.columns:
        if col == target_col or col in DEFAULT_CREDIT_COLUMNS_CATEGORICAL:
            continue
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)

    if len(df.columns) != 24:
        raise ValueError(
            f"default_credit expected 24 columns after preprocessing, got {len(df.columns)}."
        )

    return df.reset_index(drop=True)


def load_default_credit_from_excel(source: Path | IO[bytes]) -> pd.DataFrame:
    """Load raw Default Credit ``.xls`` workbook (header row 1) and preprocess."""
    if importlib.util.find_spec("xlrd") is None:
        raise ImportError(
            "xlrd>=2.0.1 is required to read the Default Credit .xls file; "
            "install it with 'pip install xlrd>=2.0.1'."
        )
    raw_df = pd.read_excel(source, header=1, engine="xlrd")
    return preprocess_default_credit(raw_df)


def preprocess_magic_gamma(
    source: Path | IO[bytes] | pd.DataFrame,
    *,
    shuffle_seed: int = 159,
) -> pd.DataFrame:
    """Parse, deduplicate, binarize, and deterministically shuffle MAGIC Gamma data."""
    if isinstance(source, pd.DataFrame):
        df = source.copy()
        if list(df.columns) != MAGIC_COLUMNS:
            if len(df.columns) != len(MAGIC_COLUMNS):
                raise ValueError(
                    f"magic_gamma expected {len(MAGIC_COLUMNS)} columns, got {len(df.columns)}."
                )
            df.columns = MAGIC_COLUMNS
    else:
        df = pd.read_csv(source, header=None, names=MAGIC_COLUMNS, skip_blank_lines=True)

    if len(df.columns) != len(MAGIC_COLUMNS):
        raise ValueError(
            f"magic_gamma expected {len(MAGIC_COLUMNS)} columns, got {len(df.columns)}."
        )

    for col in MAGIC_COLUMNS[:-1]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)

    raw_labels = df["class"].astype(str).str.strip()
    valid_mask = raw_labels.isin(["g", "h"])
    if not bool(valid_mask.all()):
        bad = sorted(raw_labels.loc[~valid_mask].unique().tolist())[:5]
        raise ValueError(f"magic_gamma expected class labels in {{'g', 'h'}}; found {bad!r}.")

    df["class"] = (raw_labels == "h").astype(int)
    df = df.drop_duplicates(keep="first")
    df = df.sample(frac=1.0, random_state=shuffle_seed).reset_index(drop=True)
    return df


def preprocess_adult_income(source: Path | IO[bytes] | pd.DataFrame) -> pd.DataFrame:
    """Parse ``adult.data`` (never ``adult.test``), strip whitespace, drop ``fnlwgt``."""
    if isinstance(source, pd.DataFrame):
        df = source.copy()
        if len(df.columns) == len(ADULT_COLUMNS):
            df.columns = ADULT_COLUMNS
    else:
        df = pd.read_csv(
            source,
            header=None,
            names=ADULT_COLUMNS,
            sep=",",
            skipinitialspace=True,
            na_values=["?"],
            skip_blank_lines=True,
        )

    if "fnlwgt" in df.columns:
        df = df.drop(columns=["fnlwgt"])

    expected_cols = [c for c in ADULT_COLUMNS if c != "fnlwgt"]
    if list(df.columns) != expected_cols:
        raise ValueError(f"adult_income expected columns {expected_cols}, got {list(df.columns)}.")

    for col in ADULT_NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)

    for col in ADULT_CATEGORICAL_COLUMNS:
        df[col] = _normalize_categorical_series(df[col])

    income_str = df["income"].astype(str).str.strip().str.rstrip(".")
    valid_mask = income_str.isin(["<=50K", ">50K"])
    if not bool(valid_mask.all()):
        bad = sorted(income_str.loc[~valid_mask].unique().tolist())[:5]
        raise ValueError(
            f"adult_income expected target labels in {{'<=50K', '>50K'}}; found {bad!r}."
        )
    df["income"] = (income_str == ">50K").astype(int)
    return df.reset_index(drop=True)


def preprocess_covertype_1v2(
    source: Path | IO[bytes] | pd.DataFrame,
    *,
    subsample_n: int | None = 30000,
    shuffle_seed: int = 31,
    gzip_compressed: bool = False,
) -> pd.DataFrame:
    """Filter Covertype to classes {1, 2}, decode 4+40 one-hot blocks, and stratified-sample."""
    if isinstance(source, pd.DataFrame):
        raw_df = source.copy()
    else:
        compression = "gzip" if gzip_compressed else "infer"
        raw_df = pd.read_csv(source, header=None, compression=compression)

    if raw_df.shape[1] != 55:
        raise ValueError(f"covertype_1v2 expected 55 raw columns, got {raw_df.shape[1]}.")

    # Filter Cover_Type in {1, 2} before decoding one-hot features
    target_series = pd.to_numeric(raw_df.iloc[:, 54], errors="raise")
    filtered = raw_df.loc[target_series.isin([1, 2])].copy().reset_index(drop=True)
    if len(filtered) == 0:
        raise ValueError("covertype_1v2 found zero rows for Cover_Type in {1, 2}.")

    wild_block = filtered.iloc[:, 10:14].apply(pd.to_numeric, errors="raise").to_numpy()
    soil_block = filtered.iloc[:, 14:54].apply(pd.to_numeric, errors="raise").to_numpy()

    if not np.all(np.isin(wild_block, [0, 1])) or not np.all(wild_block.sum(axis=1) == 1):
        raise ValueError("covertype_1v2 wilderness one-hot columns are not mutually exclusive.")
    if not np.all(np.isin(soil_block, [0, 1])) or not np.all(soil_block.sum(axis=1) == 1):
        raise ValueError("covertype_1v2 soil_type one-hot columns are not mutually exclusive.")

    wild_idx = np.argmax(wild_block, axis=1) + 1
    soil_idx = np.argmax(soil_block, axis=1) + 1

    out_data: dict[str, Any] = {}
    for pos, col_name in enumerate(COVERTYPE_CONTINUOUS_COLUMNS):
        out_data[col_name] = pd.to_numeric(filtered.iloc[:, pos], errors="raise").astype(float)

    out_data["wilderness_area"] = pd.Series(
        [f"area_{i}" for i in wild_idx],
        dtype=object,
    )
    out_data["soil_type"] = pd.Series(
        [f"soil_{i:02d}" for i in soil_idx],
        dtype=object,
    )
    y_filtered = pd.to_numeric(filtered.iloc[:, 54], errors="raise").to_numpy()
    out_data["Cover_Type"] = (y_filtered == 1).astype(int)

    df = pd.DataFrame(out_data)

    if subsample_n is not None and len(df) > subsample_n:
        rng = np.random.default_rng(shuffle_seed)
        y_vals = df["Cover_Type"].to_numpy()
        idx_pos = np.where(y_vals == 1)[0]
        idx_neg = np.where(y_vals == 0)[0]
        n_pos = max(1, min(len(idx_pos), round(subsample_n * (len(idx_pos) / len(df)))))
        n_neg = min(len(idx_neg), subsample_n - n_pos)
        chosen_pos = rng.choice(idx_pos, size=n_pos, replace=False)
        chosen_neg = rng.choice(idx_neg, size=n_neg, replace=False)
        chosen = np.concatenate([chosen_pos, chosen_neg])
        rng.shuffle(chosen)
        df = df.iloc[chosen].reset_index(drop=True)
    else:
        df = df.sample(frac=1.0, random_state=shuffle_seed).reset_index(drop=True)

    return df


def enforce_processed_schema(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Enforce exact column dtypes when reading a processed CSV cache from disk."""
    configs = load_real_dataset_configs()
    if name not in configs:
        raise KeyError(f"Unknown real dataset {name!r}.")
    cfg = configs[name]
    target = str(cfg["target"])
    cat_cols = tuple(cfg.get("categorical_columns") or ())

    out = df.copy()
    if target not in out.columns:
        raise ValueError(f"Processed dataset {name!r} missing target column {target!r}.")
    y_num = pd.to_numeric(out[target], errors="raise")
    if not y_num.isin([0, 1]).all():
        raise ValueError(f"Processed dataset {name!r} target must be binary 0/1.")
    out[target] = y_num.astype(int)

    for col in cat_cols:
        if col not in out.columns:
            raise ValueError(f"Processed dataset {name!r} missing categorical column {col!r}.")
        out[col] = _normalize_categorical_series(out[col])

    for col in out.columns:
        if col == target or col in cat_cols:
            continue
        out[col] = pd.to_numeric(out[col], errors="raise").astype(float)

    expected_cols = cfg.get("expected_cols")
    if expected_cols is not None and len(out.columns) != int(expected_cols):
        raise ValueError(
            f"Processed dataset {name!r} expected {expected_cols} columns, got {len(out.columns)}."
        )
    return out.reset_index(drop=True)


def _preprocess_zip_member_stream(
    name: str,
    cfg: dict[str, Any],
    resolved_member: str,
    stream: IO[bytes],
) -> pd.DataFrame:
    if name == "default_credit":
        # xlrd requires seekable binary stream
        return load_default_credit_from_excel(io.BytesIO(stream.read()))
    if name == "magic_gamma":
        return preprocess_magic_gamma(stream, shuffle_seed=int(cfg.get("shuffle_seed") or 159))
    if name == "adult_income":
        return preprocess_adult_income(stream)
    if name == "covertype_1v2":
        return preprocess_covertype_1v2(
            stream,
            subsample_n=cfg.get("subsample_n", 30000),
            shuffle_seed=int(cfg.get("shuffle_seed") or 31),
            gzip_compressed=resolved_member.lower().endswith(".gz"),
        )
    raise ValueError(f"Unsupported real dataset {name!r}.")


def preprocess_from_zip_bytes(name: str, archive_bytes: bytes) -> pd.DataFrame:
    """Extract and preprocess a named real dataset from its official zip archive bytes."""
    configs = load_real_dataset_configs()
    if name not in configs:
        raise KeyError(f"Unknown real dataset {name!r}.")
    cfg = configs[name]
    member = str(cfg["archive_member"])

    with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as zf:
        resolved_member = _find_zip_member(zf, member)
        with zf.open(resolved_member, "r") as member_stream:
            return _preprocess_zip_member_stream(name, cfg, resolved_member, member_stream)


def preprocess_from_zip_file(name: str, zip_path: Path) -> pd.DataFrame:
    """Stream-extract and preprocess a named real dataset from a local zip archive file."""
    configs = load_real_dataset_configs()
    if name not in configs:
        raise KeyError(f"Unknown real dataset {name!r}.")
    cfg = configs[name]
    member = str(cfg["archive_member"])

    with zipfile.ZipFile(zip_path, "r") as zf:
        resolved_member = _find_zip_member(zf, member)
        with zf.open(resolved_member, "r") as member_stream:
            return _preprocess_zip_member_stream(name, cfg, resolved_member, member_stream)


def load_real_dataset(name: str, data_dir: Path | None = None) -> pd.DataFrame:
    """Load a preprocessed real dataset from ``<data_dir>/processed/<name>.csv`` or raw zip."""
    resolved_dir = data_dir if data_dir is not None else get_default_data_dir()
    processed_path = resolved_dir / "processed" / f"{name}.csv"
    if processed_path.is_file():
        df = pd.read_csv(processed_path, keep_default_na=True)
        return enforce_processed_schema(name, df)

    raw_zip_path = resolved_dir / "raw" / f"{name}.zip"
    if raw_zip_path.is_file():
        return preprocess_from_zip_file(name, raw_zip_path)

    raise FileNotFoundError(
        f"Real dataset {name!r} is not cached in {resolved_dir}. "
        f"Acquire it first via: python benchmark/scripts/download_data.py --dataset {name}"
    )


def register_real_datasets() -> None:
    """Register the four M22 real datasets lazily from ``benchmark/configs/datasets.json``."""
    configs = load_real_dataset_configs()
    for name, cfg in configs.items():
        role = cfg["role"]
        if role not in ("dev", "heldout"):
            raise ValueError(f"Invalid role {role!r} for dataset {name!r}.")
        register_dataset(
            DatasetSpec(
                name=name,
                load=partial(load_real_dataset, name),
                target=str(cfg["target"]),
                positive=str(cfg.get("positive", "1")),
                role=role,
                description=str(cfg.get("description", "")),
                categorical_columns=tuple(str(c) for c in (cfg.get("categorical_columns") or ())),
            )
        )
