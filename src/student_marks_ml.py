"""Core data cleaning, preprocessing, and Linear Regression pipeline for Student Marks Prediction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MAJOR_MAP: dict[str, str] = {
    "data science": "Data Science",
    "data sci": "Data Science",
    "ds": "Data Science",
    "computer science": "Computer Science",
    "comp sci": "Computer Science",
    "cs": "Computer Science",
    "economics": "Economics",
    "econ": "Economics",
    "biology": "Biology",
    "bio": "Biology",
    "statistics": "Statistics",
    "stat": "Statistics",
    "stats": "Statistics",
    "mathematics": "Mathematics",
    "math": "Mathematics",
}

PASS_TRUE = {"yes", "y", "1", "true"}
PASS_FALSE = {"no", "n", "0", "false"}


@dataclass
class CleaningAudit:
    """Summary of raw-to-clean transformations on student-success.csv."""

    raw_rows: int
    raw_cols: int
    duplicate_rows_removed: int
    major_variants_before: int
    major_variants_after: int
    passed_variants_before: int
    passed_variants_after: int
    invalid_age_fixed: int
    invalid_study_hours_fixed: int
    invalid_attendance_fixed: int
    missing_before: dict[str, int]
    missing_after: dict[str, int]
    clean_rows: int
    clean_cols: int


def clean_student_success(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningAudit]:
    """Clean raw student-success.csv data while preserving a reproducible audit trail."""
    df = raw_df.copy()
    raw_rows, raw_cols = df.shape
    missing_before = {col: int(cnt) for col, cnt in df.isnull().sum().items() if cnt > 0}
    major_before = int(df["major"].nunique(dropna=True))
    passed_before = int(df["passed"].nunique(dropna=True))

    # 1. Remove exact duplicates (and any duplicate student_id rows)
    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    if df["student_id"].duplicated().any():
        df = df.drop_duplicates(subset=["student_id"], keep="first").reset_index(drop=True)
    dup_removed = before_dedup - len(df)

    # 2. Standardize categorical strings
    df["major"] = (
        df["major"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda val: MAJOR_MAP.get(val, val.title()))
    )
    df["class_year"] = df["class_year"].astype(str).str.strip().str.title()
    df["part_time_job"] = df["part_time_job"].astype(str).str.strip().str.title()

    def _norm_passed(val: Any) -> str:
        s = str(val).strip().lower()
        if s in PASS_TRUE:
            return "Yes"
        if s in PASS_FALSE:
            return "No"
        return "Unknown"

    df["passed"] = df["passed"].map(_norm_passed)

    # 3. Replace domain-invalid numeric entries with NaN for principled imputation
    invalid_age_mask = (df["age"] < 15) | (df["age"] > 80)
    invalid_study_mask = (df["study_hours_week"] < 0) | (df["study_hours_week"] > 80)
    invalid_att_mask = (df["attendance_pct"] < 0) | (df["attendance_pct"] > 100)

    invalid_age_fixed = int(invalid_age_mask.sum())
    invalid_study_fixed = int(invalid_study_mask.sum())
    invalid_att_fixed = int(invalid_att_mask.sum())

    df.loc[invalid_age_mask, "age"] = np.nan
    df.loc[invalid_study_mask, "study_hours_week"] = np.nan
    df.loc[invalid_att_mask, "attendance_pct"] = np.nan

    # 4. Median imputation for cleaned dataset export / EDA
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    df["age"] = df["age"].round().astype(int)
    missing_after = {col: int(cnt) for col, cnt in df.isnull().sum().items() if cnt > 0}

    audit = CleaningAudit(
        raw_rows=raw_rows,
        raw_cols=raw_cols,
        duplicate_rows_removed=dup_removed,
        major_variants_before=major_before,
        major_variants_after=int(df["major"].nunique()),
        passed_variants_before=passed_before,
        passed_variants_after=int(df["passed"].nunique()),
        invalid_age_fixed=invalid_age_fixed,
        invalid_study_hours_fixed=invalid_study_fixed,
        invalid_attendance_fixed=invalid_att_fixed,
        missing_before=missing_before,
        missing_after=missing_after,
        clean_rows=int(df.shape[0]),
        clean_cols=int(df.shape[1]),
    )
    return df, audit


def _fit_linear_regression_pipeline(
    df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    target_col: str,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train and evaluate a scikit-learn Linear Regression pipeline for any feature/target spec."""
    feature_cols = numeric_features + categorical_features
    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )

    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    cv_r2 = cross_val_score(pipeline, X, y, cv=5, scoring="r2")
    cv_rmse = -cross_val_score(
        pipeline, X, y, cv=5, scoring="neg_root_mean_squared_error"
    )

    ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(categorical_features))
    feature_names = numeric_features + cat_names
    coefs = pipeline.named_steps["regressor"].coef_

    coef_df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefs,
            "abs_coefficient": np.abs(coefs),
        }
    ).sort_values("abs_coefficient", ascending=False)

    return {
        "pipeline": pipeline,
        "feature_cols": feature_cols,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "target_col": target_col,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "metrics": {
            "train_r2": float(r2_score(y_train, y_train_pred)),
            "test_r2": float(r2_score(y_test, y_test_pred)),
            "mae": float(mean_absolute_error(y_test, y_test_pred)),
            "mse": float(mean_squared_error(y_test, y_test_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_test_pred))),
            "cv_r2_mean": float(cv_r2.mean()),
            "cv_r2_std": float(cv_r2.std()),
            "cv_rmse_mean": float(cv_rmse.mean()),
            "intercept": float(pipeline.named_steps["regressor"].intercept_),
        },
        "coefficients": coef_df.reset_index(drop=True),
    }


def train_student_success_model(
    clean_df: pd.DataFrame,
    *,
    include_midterm: bool = True,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train and evaluate a scikit-learn Linear Regression pipeline on final_score."""
    numeric_features = [
        "age",
        "study_hours_week",
        "sleep_hours",
        "attendance_pct",
        "commute_minutes",
        "prior_gpa",
    ]
    if include_midterm:
        numeric_features.append("midterm_score")

    categorical_features = ["major", "class_year", "part_time_job"]
    return _fit_linear_regression_pipeline(
        clean_df,
        numeric_features,
        categorical_features,
        "final_score",
        test_size=test_size,
        random_state=random_state,
    )


def load_kaggle_student_performance(csv_path: Path) -> pd.DataFrame | None:
    """Load Kaggle Student_Performance.csv if available."""
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path)


def train_kaggle_model(
    df: pd.DataFrame, *, test_size: float = 0.2, random_state: int = 42
) -> dict[str, Any]:
    """Train and evaluate Linear Regression on Kaggle Student_Performance.csv."""
    numeric_features = [
        "Hours Studied",
        "Previous Scores",
        "Sleep Hours",
        "Sample Question Papers Practiced",
    ]
    categorical_features = ["Extracurricular Activities"]
    return _fit_linear_regression_pipeline(
        df,
        numeric_features,
        categorical_features,
        "Performance Index",
        test_size=test_size,
        random_state=random_state,
    )
