from __future__ import annotations

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "diabetes_status"
DATASET_SOURCE = "https://www.kaggle.com/datasets/datascikhan/diabetes"
DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/datascikhan/diabetes"
CSV_NAME = "diabetes_large_dataset.csv"
EXPECTED_SHA256 = "7d5244a465ee15c120b06fb79c7ed800f7bf0343272dae3d6b58979e5bc9693c"
DEFAULT_DATA = Path("data/raw") / CSV_NAME
IDENTIFIER_COLUMNS = {"patient_id", "record_id"}
REPORTED_FEATURE_SET = "reported"
FEATURE_SETS = (REPORTED_FEATURE_SET, "clinical", "all")

# These may encode diagnosis, treatment, complications, or a score derived from
# diabetes status. Keep the list explicit so the team can review it.
LEAKAGE_COLUMNS = {
    "diabetes_type", "diabetes_risk_score", "previous_diabetes_diagnosis",
    "diabetes_medication", "metformin_use", "insulin_use",
    "sulfonylurea_use", "sglt2_inhibitor_use", "glp1_medication_use",
    "dpp4_inhibitor_use", "diabetes_education_received",
    "glucose_monitoring_frequency", "home_glucose_monitoring",
    "continuous_glucose_monitor", "self_management_score",
    "diabetic_retinopathy", "diabetic_neuropathy", "diabetic_nephropathy",
    "diabetic_foot_problem", "hypoglycemia_history",
    "hyperglycemia_history", "diabetic_ketoacidosis_history",
    "cardiovascular_complication", "diabetes_complication_count",
    "medication_adherence_percent",
    "overall_health_score", "physical_health_score", "quality_of_life_score",
    "chronic_condition_count",
}

# Additional exclusions in commit 30fcc73, which produced the paper's run.
REPORTED_EXCLUSIONS = {
    "metabolic_syndrome", "cardiovascular_risk_score", "metabolic_risk_score",
    "obesity_risk_score", "hypertension_risk_score", "kidney_risk_score",
}

# Clinical measurements to mask in the robustness experiments. Names absent
# from a dataset version are ignored.
MASKABLE_COLUMNS = {
    "height_cm", "weight_kg", "bmi", "waist_circumference_cm",
    "hip_circumference_cm", "body_fat_percentage", "lean_body_mass_kg",
    "fasting_glucose_mg_dl", "random_glucose_mg_dl",
    "post_meal_glucose_mg_dl", "two_hour_glucose_mg_dl",
    "glucose_variability", "hba1c_percent",
    "fasting_insulin_uIU_ml",
    "c_peptide_ng_ml", "systolic_bp",
    "diastolic_bp",
    "heart_rate", "resting_heart_rate", "total_cholesterol_mg_dl",
    "ldl_mg_dl", "hdl_mg_dl", "triglycerides_mg_dl",
    "creatinine_mg_dl", "bun_mg_dl", "egfr_ml_min_1_73m2",
    "urine_albumin_mg_g", "urine_albumin_creatinine_ratio",
    "alt_u_l", "ast_u_l", "alp_u_l", "bilirubin_mg_dl",
    "albumin_g_dl", "total_protein_g_dl", "ggt_u_l",
    "hemoglobin_g_dl", "rbc_count", "wbc_count",
    "platelet_count", "mcv_fl", "mch_pg", "mchc_g_dl",
    "neutrophil_percent", "lymphocyte_percent", "sodium_mmol_l",
    "potassium_mmol_l", "chloride_mmol_l", "calcium_mg_dl",
    "magnesium_mg_dl", "vitamin_d_ng_ml", "vitamin_b12_pg_ml",
    "folate_ng_ml", "uric_acid_mg_dl", "iron_ug_dl", "ferritin_ng_ml",
}

DERIVED_COLUMNS = {
    "bmi_category", "age_group", "obesity_diagnosis", "hypertension",
    "hypertension_status", "kidney_disease_status", "proteinuria_status",
    "hyperlipidemia", "metabolic_syndrome", "cholesterol_hdl_ratio",
    "non_hdl_cholesterol", "waist_to_hip_ratio", "body_surface_area",
    "resting_metabolic_rate", "cardiovascular_risk_score",
    "metabolic_risk_score", "obesity_risk_score",
    "hypertension_risk_score", "kidney_risk_score",

    # Features derived from other clinical measurements
    "pulse_pressure",
    "mean_arterial_pressure",
    "vldl_mg_dl",
    "insulin_resistance_index",
    "estimated_average_glucose_mg_dl",
    "hematocrit_percent",
}
CLINICAL_CONTEXT = {"age", "sex"}


@dataclass
class Split:
    """Encoded inputs, natural missingness, and labels for one partition."""

    x: np.ndarray
    missing: np.ndarray
    y: np.ndarray


@dataclass
class PreparedData:
    splits: dict[str, Split]
    indices: dict[str, np.ndarray]
    preprocessor: ColumnTransformer
    eligible: np.ndarray
    audit: dict


def fingerprint(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def download_dataset(destination: Path = DEFAULT_DATA) -> Path:
    """Download the public Kaggle archive and verify the CSV before installing it."""
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DATASET_SOURCE}")
        with TemporaryDirectory(dir=destination.parent) as temporary:
            archive_path = Path(temporary) / "dataset.zip"
            csv_path = Path(temporary) / CSV_NAME
            with urlopen(DOWNLOAD_URL, timeout=120) as remote, archive_path.open("wb") as archive:
                copyfileobj(remote, archive)
            with ZipFile(archive_path) as archive, archive.open(CSV_NAME) as source:
                with csv_path.open("wb") as output:
                    copyfileobj(source, output)
            if fingerprint(csv_path) != EXPECTED_SHA256:
                raise ValueError("Kaggle returned a different dataset revision. Expected the documented SHA-256.")
            csv_path.replace(destination)
    if fingerprint(destination) != EXPECTED_SHA256:
        raise ValueError(f"Unexpected checksum for {destination}. Move it aside and rerun the Kaggle download.")
    return destination


def partition(
    x: pd.DataFrame, ids: pd.DataFrame, y: np.ndarray, seed: int
) -> tuple[dict[str, np.ndarray], bool, int]:
    """Keep repeated IDs and exact predictor duplicates together."""
    rows = np.arange(len(y))
    row_hash = pd.util.hash_pandas_object(x, index=False)
    duplicate_rows = int(row_hash.duplicated(keep=False).sum())
    groups = rows.copy()

    def root(row: int) -> int:
        while groups[row] != row:
            groups[row] = groups[groups[row]]
            row = groups[row]
        return row

    for key in [row_hash, *(ids[column] for column in ids)]:
        seen = {}
        for row, value in key.items():
            if pd.isna(value):
                continue
            first = seen.setdefault(value, row)
            if row != first:
                groups[root(row)] = root(first)
    groups = np.array([root(row) for row in rows])
    grouped = len(np.unique(groups)) < len(rows)
    if grouped:
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(rows, y, groups))
        indices = {"train": np.sort(np.concatenate([fold[1] for fold in folds[:3]])),
                   "validation": np.sort(folds[3][1]), "test": np.sort(folds[4][1])}
    else:
        train, holdout = train_test_split(rows, test_size=0.4, stratify=y, random_state=seed)
        validation, test = train_test_split(
            holdout, test_size=0.5, stratify=y[holdout], random_state=seed
        )
        indices = {"train": np.sort(train), "validation": np.sort(validation), "test": np.sort(test)}
    combined = np.concatenate(list(indices.values()))
    if not np.array_equal(np.sort(combined), rows):
        raise ValueError("Split rows overlap or do not cover all labeled rows.")
    group_sets = [set(groups[part]) for part in indices.values()]
    if sum(map(len, group_sets)) != len(set.union(*group_sets)):
        raise ValueError("Patient or duplicate-record groups crossed partitions.")
    if any(len(np.unique(y[part])) != 2 for part in indices.values()):
        raise ValueError("Every split must contain both classes.")
    return indices, grouped, duplicate_rows


def encode(frame: pd.DataFrame, preprocessor: ColumnTransformer) -> Split:
    """Apply fitted transformations and map original missingness to encoded columns."""
    columns = preprocessor.feature_names_in_.tolist()
    x = frame[columns].replace([np.inf, -np.inf], np.nan)
    transformers = {name: fields for name, _, fields in preprocessor.transformers_}
    numeric = transformers["numeric"]
    categorical = transformers["categorical"]
    original_columns = list(numeric)
    if categorical:
        encoder = preprocessor.named_transformers_["categorical"].named_steps["onehot"]
        for column, categories in zip(categorical, encoder.categories_):
            original_columns.extend([column] * len(categories))
    encoded = preprocessor.transform(x).astype(np.float32)
    missing = x[original_columns].isna().to_numpy()
    if encoded.shape != missing.shape or not np.isfinite(encoded).all():
        raise ValueError("Encoded values must be finite and aligned with the missingness mask.")
    labels = pd.to_numeric(frame[TARGET], errors="raise").to_numpy(dtype=np.float32)
    return Split(encoded, missing, labels)


def prepare_data(
    csv_path: Path, seed: int = 42, max_rows: int | None = None,
    feature_set: str = REPORTED_FEATURE_SET,
) -> PreparedData:
    """Read the Kaggle CSV, partition records, and fit preprocessing on training rows."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Feature set must be one of {', '.join(FEATURE_SETS)}.")
    raw = pd.read_csv(csv_path, low_memory=False)
    if TARGET not in raw.columns:
        raise ValueError(f"Required target column {TARGET!r} is absent.")
    labels = pd.to_numeric(raw[TARGET], errors="coerce")
    valid = labels.isin([0, 1])
    frame = raw.loc[valid]
    if max_rows is not None and max_rows < len(frame):
        if max_rows < 10:
            raise ValueError("Smoke sample must contain at least ten rows.")
        sample, _ = train_test_split(
            frame.index.to_numpy(), train_size=max_rows, stratify=labels[valid],
            random_state=seed,
        )
        frame = frame.loc[np.sort(sample)]
    y = labels.loc[frame.index].to_numpy(dtype=np.float32)
    policy_exclusions = REPORTED_EXCLUSIONS if feature_set == REPORTED_FEATURE_SET else DERIVED_COLUMNS
    excluded = sorted((IDENTIFIER_COLUMNS | LEAKAGE_COLUMNS | policy_exclusions | {TARGET}) & set(raw.columns))
    candidates = [column for column in frame if column not in excluded]
    retained = [
        column for column in candidates
        if feature_set != "clinical" or column in MASKABLE_COLUMNS | CLINICAL_CONTEXT
    ]
    x = frame[retained].replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    ids = frame[sorted(IDENTIFIER_COLUMNS & set(frame.columns))].reset_index(drop=True)
    indices, grouped, duplicate_rows = partition(x, ids, y, seed)
    train = x.iloc[indices["train"]]
    varying = train.nunique(dropna=True)
    constant = varying.index[varying <= 1].tolist()
    copies = []
    for column in varying.index[varying == 2]:
        observed = train[column].notna().to_numpy()
        values = train[column].to_numpy()[observed]
        targets = y[indices["train"]][observed]
        if len(np.unique(targets)) == 2 and (
            np.array_equal(values == values[0], targets == targets[0])
        ):
            copies.append(column)
    train = train.drop(columns=constant + copies)
    if train.empty:
        raise ValueError("No usable predictor columns remain after exclusions.")
    numeric = train.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [column for column in train if column not in numeric]
    eligible_fields = [column for column in numeric if column in MASKABLE_COLUMNS]
    eligible = np.array([column in MASKABLE_COLUMNS for column in numeric] +
                        [False] * sum(train[column].nunique() for column in categorical))
    if not eligible_fields:
        raise ValueError("No configured numeric clinical measurements were found to mask.")

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ]).fit(train)
    source_indices = {name: frame.index.to_numpy()[part] for name, part in indices.items()}
    splits = {name: encode(raw.iloc[part], preprocessor) for name, part in source_indices.items()}
    feature_names = preprocessor.get_feature_names_out().tolist()
    if len(eligible) != len(feature_names):
        raise ValueError("Clinical eligibility does not align with encoded features.")

    audit = {
        "source": DATASET_SOURCE,
        "sha256": fingerprint(csv_path),
        "bytes": csv_path.stat().st_size,
        "raw_rows": len(raw),
        "raw_columns": len(raw.columns),
        "labeled_rows": int(valid.sum()),
        "positive_rows": int((labels == 1).sum()),
        "invalid_label_rows": int((~valid).sum()),
        "grouped_split": grouped,
        "duplicate_predictor_rows_in_sample": duplicate_rows,
        "feature_set": feature_set,
        "excluded_columns": excluded,
        "columns_outside_feature_set": [column for column in candidates if column not in retained],
        "constant_or_empty_training_columns": constant,
        "binary_label_copies_in_training": copies,
        "predictor_columns": train.columns.tolist(),
        "encoded_features": feature_names,
        "maskable_fields": eligible_fields,
        "eligible_encoded_indices": np.flatnonzero(eligible).tolist(),
        "natural_missing_by_field": {key: int(value) for key, value in
                                     x[train.columns].isna().sum().items()},
        "splits": {
            name: {"rows": len(split.y), "positives": int(split.y.sum()),
                   "positive_fraction": float(split.y.mean()), "encoded_width": split.x.shape[1]}
            for name, split in splits.items()
        },
    }
    return PreparedData(splits, source_indices, preprocessor, eligible, audit)
