"""Shared cached loaders and Linear Regression training helpers for the Streamlit app."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.student_marks_ml import (
    CleaningAudit,
    clean_student_success,
    load_kaggle_student_performance,
    train_kaggle_model,
    train_student_success_model,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


@st.cache_data(ttl="15m")
def get_student_success_data() -> tuple[pd.DataFrame, pd.DataFrame, CleaningAudit]:
    """Load raw student-success.csv and return raw, cleaned DataFrames and audit."""
    raw_df = pd.read_csv(DATA_DIR / "student-success.csv")
    clean_df, audit = clean_student_success(raw_df)
    return raw_df, clean_df, audit


@st.cache_resource
def get_trained_models(include_midterm: bool) -> dict[str, Any]:
    """Fit and cache the Linear Regression pipeline on cleaned data."""
    _, clean_df, _ = get_student_success_data()
    return train_student_success_model(clean_df, include_midterm=include_midterm)


@st.cache_data(ttl="15m")
def get_kaggle_data() -> pd.DataFrame | None:
    """Load optional Kaggle Student_Performance.csv if present on disk."""
    return load_kaggle_student_performance(DATA_DIR / "Student_Performance.csv")


@st.cache_resource
def get_kaggle_model() -> dict[str, Any] | None:
    """Fit and cache Linear Regression on Kaggle Student_Performance.csv if present."""
    df = get_kaggle_data()
    if df is None:
        return None
    return train_kaggle_model(df)
