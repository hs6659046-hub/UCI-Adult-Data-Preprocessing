import json
"""
Task 2: UCI Adult Census Income - Data Collection & Preprocessing
Dataset source: UCI Machine Learning Repository, Adult (ID 2)
Run: python preprocessing.py
The script downloads the official dataset through ucimlrepo, then creates
raw/clean CSVs, a quality report, and PNG evidence charts.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

def main():
    print("Downloading UCI Adult dataset...")
    adult = fetch_ucirepo(id=2)
    X = adult.data.features.copy()
    y = adult.data.targets.copy()

    # Combine features and target; preserve source values before cleaning.
    df = pd.concat([X, y], axis=1)
    df.columns = [str(c).strip().lower().replace("-", "_").replace(".", "") for c in df.columns]
    df.to_csv(DATA_DIR / "raw_dataset.csv", index=False)

    # Normalize whitespace and UCI's '?' missing-value marker.
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace({"?": pd.NA, "": pd.NA})

    # Standardize target labels (UCI test split can contain a trailing period).
    target_col = "income" if "income" in df.columns else df.columns[-1]
    df[target_col] = df[target_col].astype("string").str.strip().str.rstrip(".")

    # Convert expected numeric columns explicitly.
    numeric_cols = [
        "age", "fnlwgt", "education_num", "capital_gain",
        "capital_loss", "hours_per_week"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    initial_rows = len(df)
    missing_before = df.isna().sum()
    duplicates_before = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    duplicates_removed = initial_rows - len(df)

    # Impute numeric values with medians and categorical values with modes.
    for col in df.columns:
        if col == target_col:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            mode = df[col].mode(dropna=True)
            fill_value = mode.iloc[0] if not mode.empty else "Unknown"
            df[col] = df[col].fillna(fill_value)

    # Feature engineering: interpretable derived variables.
    if "age" in df.columns:
        df["age_group"] = pd.cut(
            df["age"], bins=[0, 25, 35, 45, 55, 65, np.inf],
            labels=["18-25", "26-35", "36-45", "46-55", "56-65", "65+"],
            include_lowest=True
        ).astype("string")
    if "hours_per_week" in df.columns:
        df["work_hours_category"] = pd.cut(
            df["hours_per_week"], bins=[-np.inf, 20, 40, 60, np.inf],
            labels=["Part-time-low", "Standard", "Overtime", "Very-high"]
        ).astype("string")
    if {"capital_gain", "capital_loss"}.issubset(df.columns):
        df["net_capital"] = df["capital_gain"] - df["capital_loss"]
        df["has_capital_activity"] = (
            (df["capital_gain"] > 0) | (df["capital_loss"] > 0)
        ).astype("int8")

    # Outlier analysis using IQR bounds. Keep records; cap only extreme values
    # in selected continuous columns to reduce distortion from extreme values.
    outlier_summary = {}
    cap_cols = [c for c in ["age", "fnlwgt", "hours_per_week"] if c in df.columns]
    for col in cap_cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((df[col] < lower) | (df[col] > upper)).sum())
        outlier_summary[col] = {"lower_bound": float(lower), "upper_bound": float(upper),
                                "outlier_count": count}
        df[col] = df[col].clip(lower=lower, upper=upper)

    # Final validation and outputs.
    df.to_csv(DATA_DIR / "clean_dataset.csv", index=False)
    report_lines = [
        "UCI ADULT DATASET - PREPROCESSING REPORT",
        "=" * 48,
        f"Rows in downloaded dataset: {initial_rows}",
        f"Rows after duplicate removal: {len(df)}",
        f"Duplicate rows detected and removed: {duplicates_removed}",
        f"Columns in raw dataset: {len(X.columns) + len(y.columns)}",
        f"Columns in cleaned dataset: {len(df.columns)}",
        "",
        "Missing values before imputation:",
        missing_before.to_string(),
        "",
        "Missing values after cleaning:",
        df.isna().sum().to_string(),
        "",
        "Outlier analysis (IQR method; selected columns capped, not deleted):",
        json.dumps(outlier_summary, indent=2),
        "",
        "Final data types:",
        df.dtypes.astype(str).to_string(),
        "",
        "Target distribution:",
        df[target_col].value_counts(dropna=False).to_string(),
    ]
    (OUT_DIR / "preprocessing_report.txt").write_text("\n".join(report_lines), encoding="utf-8")

    # Evidence charts.
    plt.figure(figsize=(8, 5))
    missing_before[missing_before > 0].sort_values(ascending=False).plot(kind="bar")
    plt.title("Missing Values Before Cleaning")
    plt.ylabel("Missing count")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "missing_values_before.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    df[target_col].value_counts().plot(kind="bar")
    plt.title("Income Class Distribution After Cleaning")
    plt.ylabel("Record count")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "target_distribution.png", dpi=150)
    plt.close()

    print("\nPREPROCESSING COMPLETE")
    print(f"Raw dataset: {DATA_DIR / 'raw_dataset.csv'}")
    print(f"Clean dataset: {DATA_DIR / 'clean_dataset.csv'}")
    print(f"Report: {OUT_DIR / 'preprocessing_report.txt'}")
    print(f"Final shape: {df.shape}")
    print(f"Remaining missing values: {int(df.isna().sum().sum())}")
    print(f"Duplicate rows removed: {duplicates_removed}")

if __name__ == "__main__":
    main()
