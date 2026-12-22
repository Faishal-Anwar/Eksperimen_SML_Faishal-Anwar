"""
Automated Data Preprocessing Pipeline for Diabetes Risk Prediction
Author: Faishal Anwar Hasyim (Dicoding: anwarfaishal86)

Konversi otomatis dari tahapan eksperimen manual di Eksperimen_Faishal-Anwar.ipynb:
1. Memuat dataset mentah (diabetes_prediction_dataset.csv)
2. Penanganan missing values & nilai anomali (gender == 'Other')
3. Penghapusan data duplikat
4. Konsolidasi kategori smoking_history
5. Binning (pengelompokan klinis) untuk usia (age_group) dan BMI (bmi_category)
6. Encoding fitur kategorikal (binary mapping & one-hot encoding deterministik)
7. Stratified train-test split (80:20) sebelum transformasi statistik (mencegah data leakage)
8. Penanganan outlier pada fitur BMI menggunakan IQR capping (fit pada train)
9. Standardisasi fitur numerik kontinu menggunakan StandardScaler (fit pada train)
10. Menyimpan dataset hasil preprocessing siap latih dan metadata preprocessing
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CONTINUOUS_COLS = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
SMOKING_CATEGORIES = ["current", "former", "never", "no_info"]
TARGET_COL = "diabetes"


def load_raw_data(input_path: Path) -> pd.DataFrame:
    """Memuat dataset mentah dari file CSV."""
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset mentah tidak ditemukan di: {input_path}")
    df = pd.read_csv(input_path)
    return df


def handle_missing_and_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Menangani missing values, menghapus duplikat, dan memfilter kategori gender anomali."""
    stats: Dict[str, int] = {}
    stats["initial_rows"] = int(len(df))

    df = df.copy()

    # 1. Tangani missing values (defensif untuk data baru di produksi)
    missing_before = int(df.isnull().sum().sum())
    stats["missing_values_before"] = missing_before
    if missing_before > 0:
        for col in df.columns:
            if df[col].isnull().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].fillna(df[col].median())
                else:
                    df[col] = df[col].fillna(df[col].mode().iloc[0])

    # 2. Hapus baris duplikat eksak
    duplicates_count = int(df.duplicated().sum())
    stats["duplicates_removed"] = duplicates_count
    df = df.drop_duplicates().reset_index(drop=True)

    # 3. Hapus kategori gender 'Other' yang sangat jarang (<0.02%) agar encoding biner bersih
    other_gender_count = int((df["gender"] == "Other").sum())
    stats["other_gender_removed"] = other_gender_count
    df = df[df["gender"].isin(["Female", "Male"])].reset_index(drop=True)

    stats["rows_after_cleaning"] = int(len(df))
    return df, stats


def apply_binning_and_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """Menerapkan pengelompokan klinis (binning) dan encoding fitur kategorikal."""
    df = df.copy()

    # 1. Konsolidasi kategori smoking_history menjadi 4 kelompok klinis yang konsisten
    smoking_map = {
        "never": "never",
        "current": "current",
        "former": "former",
        "not current": "former",
        "ever": "former",
        "No Info": "no_info",
    }
    df["smoking_grouped"] = df["smoking_history"].map(smoking_map).fillna("no_info")

    # 2. Binning BMI berdasarkan ambang batas klinis WHO
    # 0: Underweight (<18.5), 1: Normal (18.5-24.9), 2: Overweight (25-29.9), 3: Obese (>=30)
    df["bmi_category"] = pd.cut(
        df["bmi"],
        bins=[-np.inf, 18.5, 25.0, 30.0, np.inf],
        labels=[0, 1, 2, 3],
        right=False,
    ).astype(int)

    # 3. Binning Usia berdasarkan kelompok demografi klinis
    # 0: Anak/Remaja (<18), 1: Dewasa Muda (18-39), 2: Dewasa Madya (40-59), 3: Lansia (>=60)
    df["age_group"] = pd.cut(
        df["age"],
        bins=[-np.inf, 18.0, 40.0, 60.0, np.inf],
        labels=[0, 1, 2, 3],
        right=False,
    ).astype(int)

    # 4. Binary encoding untuk gender (Female=0, Male=1)
    df["gender_encoded"] = df["gender"].map({"Female": 0, "Male": 1}).astype(int)

    # 5. One-Hot Encoding deterministik untuk smoking_grouped
    for cat in SMOKING_CATEGORIES:
        df[f"smoking_{cat}"] = (df["smoking_grouped"] == cat).astype(int)

    # Hapus kolom mentah yang sudah di-encode
    df = df.drop(columns=["gender", "smoking_history", "smoking_grouped"])

    return df


def split_cap_and_scale(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler, Dict[str, object]]:
    """
    Melakukan stratified split, penanganan outlier BMI (IQR capping),
    dan standardisasi fitur numerik dengan fit HANYA pada data latih.
    """
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    X_train = X_train.copy()
    X_test = X_test.copy()

    # Penanganan outlier pada fitur BMI menggunakan metode IQR (fit hanya pada X_train)
    q1 = float(X_train["bmi"].quantile(0.25))
    q3 = float(X_train["bmi"].quantile(0.75))
    iqr = q3 - q1
    lower_bound = max(10.0, q1 - 1.5 * iqr)
    upper_bound = q3 + 1.5 * iqr

    bmi_outliers_train = int(
        ((X_train["bmi"] < lower_bound) | (X_train["bmi"] > upper_bound)).sum()
    )
    bmi_outliers_test = int(
        ((X_test["bmi"] < lower_bound) | (X_test["bmi"] > upper_bound)).sum()
    )

    X_train["bmi"] = X_train["bmi"].clip(lower=lower_bound, upper=upper_bound)
    X_test["bmi"] = X_test["bmi"].clip(lower=lower_bound, upper=upper_bound)

    # Standardisasi fitur numerik kontinu (fit hanya pada X_train)
    scaler = StandardScaler()
    X_train[CONTINUOUS_COLS] = scaler.fit_transform(X_train[CONTINUOUS_COLS])
    X_test[CONTINUOUS_COLS] = scaler.transform(X_test[CONTINUOUS_COLS])

    # Urutkan kolom fitur secara konsisten
    feature_order = [
        "gender_encoded",
        "age",
        "hypertension",
        "heart_disease",
        "bmi",
        "HbA1c_level",
        "blood_glucose_level",
        "bmi_category",
        "age_group",
        "smoking_current",
        "smoking_former",
        "smoking_never",
        "smoking_no_info",
    ]
    X_train = X_train[feature_order]
    X_test = X_test[feature_order]

    train_df = X_train.copy()
    train_df[TARGET_COL] = y_train.values

    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test.values

    transform_meta: Dict[str, object] = {
        "feature_columns": feature_order,
        "target_column": TARGET_COL,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_positive_rate": round(float(y_train.mean()), 6),
        "test_positive_rate": round(float(y_test.mean()), 6),
        "bmi_iqr_bounds": {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_bound": round(lower_bound, 4),
            "upper_bound": round(upper_bound, 4),
            "outliers_capped_train": bmi_outliers_train,
            "outliers_capped_test": bmi_outliers_test,
        },
        "scaler_mean": {
            col: round(float(val), 6)
            for col, val in zip(CONTINUOUS_COLS, scaler.mean_)
        },
        "scaler_scale": {
            col: round(float(val), 6)
            for col, val in zip(CONTINUOUS_COLS, scaler.scale_)
        },
    }

    return train_df, test_df, scaler, transform_meta


def preprocess_dataset(
    input_path: Path,
    output_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Menjalankan keseluruhan pipeline preprocessing otomatis dan menyimpan hasilnya."""
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data(input_path)
    cleaned_df, clean_stats = handle_missing_and_duplicates(raw_df)
    encoded_df = apply_binning_and_encoding(cleaned_df)
    train_df, test_df, scaler, transform_meta = split_cap_and_scale(
        encoded_df, test_size=test_size, random_state=random_state
    )

    train_path = output_dir / "train_diabetes_preprocessed.csv"
    test_path = output_dir / "test_diabetes_preprocessed.csv"
    scaler_path = output_dir / "standard_scaler.joblib"
    metadata_path = output_dir / "preprocessing_metadata.json"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    joblib.dump(scaler, scaler_path)

    full_metadata = {
        "cleaning_stats": clean_stats,
        "transformation_metadata": transform_meta,
    }
    metadata_path.write_text(json.dumps(full_metadata, indent=2), encoding="utf-8")

    print("=== Automated Preprocessing Selesai ===")
    print(f"Input dataset      : {input_path}")
    print(f"Initial rows       : {clean_stats['initial_rows']}")
    print(f"Duplicates removed : {clean_stats['duplicates_removed']}")
    print(f"Rows after clean   : {clean_stats['rows_after_cleaning']}")
    print(f"Train shape        : {train_df.shape} -> {train_path}")
    print(f"Test shape         : {test_df.shape} -> {test_path}")
    print(f"Missing in train   : {int(train_df.isnull().sum().sum())}")
    print(f"Missing in test    : {int(test_df.isnull().sum().sum())}")

    return train_df, test_df


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    default_input = base_dir.parent / "diabetes_raw" / "diabetes_prediction_dataset.csv"
    default_output = base_dir / "diabetes_preprocessing"

    parser = argparse.ArgumentParser(
        description="Automated preprocessing pipeline untuk Diabetes Prediction Dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=default_input,
        help="Path ke file CSV dataset mentah.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help="Direktori tujuan penyimpanan dataset hasil preprocessing.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proporsi data uji (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed untuk reprodusibilitas (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess_dataset(
        input_path=args.input,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )
