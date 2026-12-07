"""Reproducible data audit for the Group 6 diabetes dataset.
 
Prints each finding and writes CSV tables to outputs/audit_*.csv.

Code in this file was generated with the help of ChatGPT, and then edited by the group to ensure correctness.

"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from diabetes_g6.data import (
    CLINICAL_CONTEXT, DERIVED_COLUMNS, IDENTIFIER_COLUMNS, LEAKAGE_COLUMNS, MASKABLE_COLUMNS, TARGET,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "data" / "raw" / "diabetes_large_dataset.csv"
OUT = ROOT / "outputs"

# Composite scores identified as potential sources of target leakage.
COMPOSITE_SCORES = [
    "chronic_condition_count", "overall_health_score",
    "physical_health_score", "quality_of_life_score",
]

# Mathematical relationships used to check whether features can be
# calculated from other measurements. Each relationship has a tolerance
# to account for rounding and small measurement differences.
FORMULAS = {
    "bmi = weight / height^2": (lambda d: (d.bmi, d.weight_kg / (d.height_cm / 100) ** 2), 0.05),
    "pulse_pressure = SBP - DBP": (lambda d: (d.pulse_pressure, d.systolic_bp - d.diastolic_bp), 0.5),
    "MAP = (SBP + 2*DBP) / 3": (lambda d: (d.mean_arterial_pressure, (d.systolic_bp + 2 * d.diastolic_bp) / 3), 1.0),
    "VLDL = triglycerides / 5": (lambda d: (d.vldl_mg_dl, d.triglycerides_mg_dl / 5), 1.0),
    "HOMA-IR = glucose * insulin / 405": (lambda d: (d.insulin_resistance_index, d.fasting_glucose_mg_dl * d.fasting_insulin_uIU_ml / 405), 0.1),
    "eAG = 28.7 * HbA1c - 46.7": (lambda d: (d.estimated_average_glucose_mg_dl, 28.7 * d.hba1c_percent - 46.7), 1.0),
    "hematocrit = 3 * hemoglobin": (lambda d: (d.hematocrit_percent, 3 * d.hemoglobin_g_dl), 0.01),
}


def section(title: str) -> None:
    print(f"\n== {title} ==")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the diabetes dataset.")
    parser.add_argument("--data", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)

    raw = pd.read_csv(args.data)

    # Keep only records with valid binary target labels.
    # Unlabeled records cannot be used in the classification audit.
    target = pd.to_numeric(raw[TARGET], errors="coerce")
    labeled = target.isin([0, 1])
    df = raw.loc[labeled].reset_index(drop=True)
    y = target.loc[labeled].astype(int).reset_index(drop=True)

    # 1. Check dataset dimensions, target distribution, duplicates,
    # identifier uniqueness, and potentially invalid clinical values.
    section("rows and target")
    print(f"rows x columns: {raw.shape[0]:,} x {raw.shape[1]}")
    print(f"labeled rows: {len(df):,}   unlabeled (dropped): {(~labeled).sum():,}")
    print(f"positive rate among labeled: {y.mean():.2%}")
    print(f"duplicate rows: {raw.duplicated().sum()}")
    for c in sorted(IDENTIFIER_COLUMNS & set(raw.columns)):
        print(f"{c}: {raw[c].nunique():,} unique / {len(raw):,} rows")
    if "pulse_pressure" in df.columns:
        print(f"rows with impossible pulse_pressure <= 0: {(df['pulse_pressure'] <= 0).sum()}")

    # 2. Calculate the proportion of missing values in each column
    # using labeled records and save the results for further analysis.
    section("missing values (share of labeled rows)")
    miss = df.isna().mean()
    miss = miss[miss > 0].sort_values(ascending=False)
    print(miss.round(4).to_string())
    miss.rename("missing_share").to_csv(OUT / "audit_missingness.csv")

    # 3. Compare recorded feature values against their calculated
    # equivalents to identify mathematically redundant measurements.
    section("formula checks (are columns computed from each other?)")
    rows = []
    for name, (fn, tol) in FORMULAS.items():
        try:
            actual, expected = fn(df)
        except (KeyError, AttributeError):
            continue

        # Only compare records where both values are available.
        ok = actual.notna() & expected.notna()
        diff = (actual[ok] - expected[ok]).abs()
        rows.append({"relationship": name, "rows_compared": int(ok.sum()),
                     "share_off_tolerance": float((diff > tol).mean()),
                     "mean_abs_diff": float(diff.mean())})

    formulas = pd.DataFrame(rows)
    print(formulas.round(4).to_string(index=False))
    formulas.to_csv(OUT / "audit_formulas.csv", index=False)

    # Examine the strongest absolute Pearson correlations between
    # maskable clinical measurements to identify related features.
    section("most correlated maskable pairs")
    mk = sorted(c for c in MASKABLE_COLUMNS if c in df.columns and pd.api.types.is_numeric_dtype(df[c]))
    if len(mk) > 1:
        corr = df[mk].corr().abs()
        pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
        print(pairs.sort_values(ascending=False).head(12).round(3).to_string())

    # 4. Prepare feature groups for ablation.
    # Exclude identifiers, explicit leakage columns, and the target.
    # Then create a cleaned set without composite scores or derived features.
    original_leak = set(LEAKAGE_COLUMNS) - set(COMPOSITE_SCORES)
    base = [c for c in df.columns if c not in IDENTIFIER_COLUMNS | original_leak | {TARGET}]
    removed = set(COMPOSITE_SCORES) | DERIVED_COLUMNS
    clean = [c for c in base if c not in removed]
    clinical = [c for c in clean if c in MASKABLE_COLUMNS]
    context = [c for c in df.columns if c in CLINICAL_CONTEXT]

    def auc(cols: list[str]) -> float:
        # Train a preliminary gradient boosting classifier using the
        # selected features and evaluate its ability to distinguish classes.
        X = df[cols].copy()

        # Convert categorical columns to pandas category dtype for the model.
        for c in X.select_dtypes(exclude=[np.number]).columns:
            X[c] = X[c].astype("category")

        # Use the same stratified split for each feature set to make
        # the ablation comparisons more consistent.
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        model = HistGradientBoostingClassifier(
            categorical_features="from_dtype", random_state=42
        )
        model.fit(Xtr, ytr)

        # Calculate ROC-AUC from predicted probabilities on held-out records.
        return roc_auc_score(yte, model.predict_proba(Xte)[:, 1])

    # Compare model performance using different feature combinations
    # to determine how suspected leakage and clinical features affect AUC.
    section("leakage ablation (gradient boosting, test AUC)")
    sets = {
        "all columns incl. composite scores": base,
        "leakage removed (clean set)": clean,
        "clean minus the clinical measurements": [c for c in clean if c not in MASKABLE_COLUMNS],
        "clinical measurements only": clinical,
        "clinical + age/sex (reduced feature set)": clinical + context,
        "age + sex only": context,
    }
    ablation = pd.DataFrame(
        [{"feature_set": k, "n_features": len(v), "test_auc": auc(v)} for k, v in sets.items() if v]
    )
    print(ablation.round(4).to_string(index=False))
    ablation.to_csv(OUT / "audit_ablation.csv", index=False)

    # 5. Add each composite score individually back to the cleaned set.
    # This identifies which scores contribute most to the suspiciously
    # high AUC observed when composite scores are included.
    section("effect of adding ONE composite score back to the clean set")
    single = pd.DataFrame(
        [{"added_column": s, "test_auc": auc(clean + [s])} for s in COMPOSITE_SCORES if s in df.columns]
    )
    print(single.round(4).to_string(index=False))
    single.to_csv(OUT / "audit_single_suspect.csv", index=False)

    # Results come from a single split, so very small AUC differences
    # should not be interpreted as meaningful.
    print("\nSingle runs on one split: differences under ~0.005 are noise.")


if __name__ == "__main__":
    main()
