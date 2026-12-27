"""Automated tests for data cleaning, Linear Regression pipeline, and Streamlit Live Demo."""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.student_marks_ml import clean_student_success, train_student_success_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_cleaning_and_model_pipeline() -> None:
    raw_df = pd.read_csv(PROJECT_ROOT / "data" / "student-success.csv")
    clean_df, audit = clean_student_success(raw_df)

    assert audit.raw_rows == 1215
    assert audit.duplicate_rows_removed == 15
    assert audit.clean_rows == 1200
    assert audit.major_variants_after == 6
    assert audit.passed_variants_after == 2
    assert sum(audit.missing_after.values()) == 0
    assert clean_df["study_hours_week"].min() >= 0
    assert clean_df["attendance_pct"].max() <= 100
    assert clean_df["age"].max() <= 80

    res_full = train_student_success_model(clean_df, include_midterm=True)
    res_early = train_student_success_model(clean_df, include_midterm=False)

    assert res_full["metrics"]["test_r2"] > res_early["metrics"]["test_r2"]
    assert res_full["metrics"]["rmse"] > 0


def test_streamlit_multipage_app() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py"), default_timeout=20).run()
    assert not at.exception
    assert len(at.metric) >= 4

    at.switch_page("app_pages/2_eda_and_cleaning.py").run()
    assert not at.exception
    assert len(at.echarts_chart) >= 4

    at.switch_page("app_pages/3_model_evaluation.py").run()
    assert not at.exception
    assert len(at.echarts_chart) >= 3
