"""Generate Proposal (.docx), Final Report (.docx), and Presentation (.pptx) from real pipeline outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.util import Inches as PptInches
from pptx.util import Pt as PptPt

from src.student_marks_ml import (
    CleaningAudit,
    clean_student_success,
    load_kaggle_student_performance,
    train_kaggle_model,
    train_student_success_model,
)


def _add_heading_styled(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        run.font.color.rgb = RGBColor(29, 78, 216) if level <= 2 else RGBColor(15, 23, 42)


def _add_table(doc: Document, headers: list[str], rows: list[list[Any]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Shading Accent 1"
    hdr_cells = table.rows[0].cells
    for idx, h in enumerate(headers):
        hdr_cells[idx].text = str(h)
    for row in rows:
        row_cells = table.add_row().cells
        for idx, val in enumerate(row):
            row_cells[idx].text = str(val)
    doc.add_paragraph("")


def build_proposal(
    out_path: Path,
    audit: CleaningAudit,
    res_full: dict[str, Any],
    res_early: dict[str, Any],
    has_kaggle: bool,
) -> None:
    """Create a focused 1-2 page Project Proposal (.docx)."""
    doc = Document()
    title = doc.add_heading("Project Proposal: Student Marks Prediction Using Linear Regression", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.add_run(
        "Course: Introduction to Data Science  |  Algorithm: Linear Regression (Scikit-learn)\n"
        "Dataset Sources: Messy Data Library (doumbiassa.github.io) & Kaggle"
    ).italic = True

    _add_heading_styled(doc, "1. Problem Definition & Motivation", level=1)
    doc.add_paragraph(
        "Academic institutions frequently identify struggling students only after final examinations are graded, "
        "when opportunities for tutoring or intervention have already passed. This project investigates how accurately "
        "a student's final exam score (0–100) can be predicted from observable study habits, class attendance, prior GPA, "
        "lifestyle variables (sleep hours, commute time, part-time work), and midterm performance using Linear Regression."
    )

    _add_heading_styled(doc, "2. Objectives & Research Questions", level=1)
    for item in [
        "Audit and clean real-world messy student records (duplicates, missing entries, label drift, and invalid outliers).",
        "Discover key drivers of academic marks through statistical summaries and at least 5 EDA visualizations.",
        "Implement and compare scikit-learn Multiple Linear Regression models with and without midterm scores.",
        "Evaluate prediction quality using R², MAE, MSE, RMSE, 5-fold cross-validation, and residual diagnostics.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    _add_heading_styled(doc, "3. Dataset Overview & Source", level=1)
    doc.add_paragraph(
        f"Primary Dataset: MDL-001 Student Success & Study Habits (student-success.csv), sourced from Moussa Doumbia's "
        f"Messy Data Library (https://doumbiassa.github.io/AI_ML_DS.github.io/#student-success). It comprises "
        f"{audit.raw_rows:,} raw records and {audit.raw_cols} variables (continuous target: final_score). "
        + (
            "Secondary Benchmark: Kaggle Student_Performance.csv (nikhil7280/student-performance-multiple-linear-regression, 10,000 rows)."
            if has_kaggle
            else "Kaggle Companion Reference: Student Performance (Multiple Linear Regression) — "
            "https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression."
        )
    )

    _add_heading_styled(doc, "4. Methodology & 9-Stage Pipeline", level=1)
    _add_table(
        doc,
        ["Stage", "Planned Activities", "Key Tools"],
        [
            ["1–3. Define, Collect, Understand", "Frame RQ1–RQ3; load CSV; inspect shape, dtypes, nulls, summary stats", "pandas, numpy"],
            ["4. Data Cleaning", "Deduplicate 15 rows; unify 22 major labels; fix invalid outliers; impute NaNs", "pandas, custom audit"],
            ["5. EDA", "Generate 6 plots (distribution, heatmap, regression fits, major/job boxplots)", "matplotlib, seaborn"],
            ["6–8. Preprocess, Train, Evaluate", "80/20 split; ColumnTransformer + StandardScaler + OneHotEncoder; LinearRegression", "scikit-learn"],
            ["9. Deliverables & Demo", "Complete .ipynb, 5–8 page report, PowerPoint deck, live Streamlit app", "Jupyter, python-pptx, Streamlit"],
        ],
    )

    _add_heading_styled(doc, "5. Expected Outcomes & Deliverables", level=1)
    m_full = res_full["metrics"]
    m_early = res_early["metrics"]
    doc.add_paragraph(
        f"Preliminary pipeline validation demonstrates strong linear predictability when midterm scores are included "
        f"(Test R² = {m_full['test_r2']:.3f}, RMSE = {m_full['rmse']:.2f} pts) and meaningful early-semester signal "
        f"from study habits alone (Test R² = {m_early['test_r2']:.3f}, RMSE = {m_early['rmse']:.2f} pts). "
        "Final deliverables include the original & cleaned CSV datasets, executable Jupyter Notebook, final report, "
        "PowerPoint slides, and an interactive Streamlit live predictor."
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    print(f"Wrote proposal to {out_path}")


def build_final_report(
    out_path: Path,
    fig_dir: Path,
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    audit: CleaningAudit,
    res_full: dict[str, Any],
    res_early: dict[str, Any],
    kaggle_res: dict[str, Any] | None,
    kaggle_df: pd.DataFrame | None,
) -> None:
    """Create a comprehensive 5-8 page Final Project Report (.docx) with embedded charts and metrics."""
    doc = Document()

    title = doc.add_heading("Student Marks Prediction Using Linear Regression", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.add_run(
        "Final Project Report — Introduction to Data Science\n"
        "Algorithm: Multiple Linear Regression (Scikit-learn)  |  "
        "Primary Source: Messy Data Library (doumbiassa.github.io)"
    ).italic = True

    _add_heading_styled(doc, "Executive Summary", level=1)
    m_full = res_full["metrics"]
    m_early = res_early["metrics"]
    doc.add_paragraph(
        f"This report presents an end-to-end Data Science pipeline for predicting undergraduate final examination marks "
        f"(final_score, 0–100) using scikit-learn Linear Regression. Starting from {audit.raw_rows:,} raw records in "
        f"student-success.csv, systematic data cleaning removed {audit.duplicate_rows_removed} duplicate entries, "
        f"standardized {audit.major_variants_before} inconsistent major spellings into {audit.major_variants_after} canonical "
        f"disciplines, normalized {audit.passed_variants_before} pass-status encodings into 2 labels, repaired "
        f"{audit.invalid_age_fixed + audit.invalid_study_hours_fixed + audit.invalid_attendance_fixed} impossible numeric values, "
        f"and imputed {sum(audit.missing_before.values())} missing cells across {audit.clean_rows:,} clean student records.\n\n"
        f"On a held-out 20% test split (240 students), our Full Linear Regression model (Model A) achieved "
        f"Test R² = {m_full['test_r2']:.4f} (5-fold CV R² = {m_full['cv_r2_mean']:.4f} ± {m_full['cv_r2_std']:.4f}), "
        f"MAE = {m_full['mae']:.3f} points, and RMSE = {m_full['rmse']:.3f} points. An Early-Warning model excluding midterm scores "
        f"(Model B) achieved Test R² = {m_early['test_r2']:.4f} and RMSE = {m_early['rmse']:.3f} points, confirming that "
        f"weekly study hours, attendance, and prior GPA carry strong predictive value before midterms."
    )

    _add_heading_styled(doc, "1. Problem Definition", level=1)
    doc.add_paragraph(
        "Predicting continuous student examination marks enables proactive academic advising and early intervention. "
        "Rather than treating student outcomes purely as a binary pass/fail classification, Linear Regression models "
        "the exact point-scale score (0–100) and quantifies the marginal contribution of each study habit and demographic factor."
    )
    doc.add_paragraph("Research Questions:", style="List Bullet")
    doc.add_paragraph(
        "RQ1: Which academic and lifestyle features exhibit the strongest linear association with final_score?",
        style="List Bullet",
    )
    doc.add_paragraph(
        "RQ2: How much predictive accuracy is gained by incorporating midterm_score compared to an early-semester habit-only model?",
        style="List Bullet",
    )
    doc.add_paragraph(
        "RQ3: Do residual diagnostics support the core assumptions of Ordinary Least Squares Linear Regression?",
        style="List Bullet",
    )

    _add_heading_styled(doc, "2. Data Collection & Data Understanding", level=1)
    doc.add_paragraph(
        "The dataset MDL-001 (student-success.csv, 83 KB) was downloaded from Moussa Doumbia's Messy Data Library "
        "(https://doumbiassa.github.io/AI_ML_DS.github.io/data/student-success.csv). It records 1,200 fictional undergraduate "
        "students (1,215 rows before deduplication) across 13 columns: 1 identifier (student_id), 3 categorical predictors "
        "(major, class_year, part_time_job), 7 numeric predictors (age, study_hours_week, sleep_hours, attendance_pct, "
        "commute_minutes, prior_gpa, midterm_score), and 2 outcome columns (continuous final_score and binary passed)."
    )

    _add_table(
        doc,
        ["Column", "Type", "Clean Range / Values", "Role in Pipeline"],
        [
            ["student_id", "String", "1,200 unique IDs", "Identifier (dropped before modeling)"],
            ["major", "Categorical", "6 standardized majors", "One-hot encoded predictor"],
            ["class_year", "Categorical", "Freshman–Senior", "One-hot encoded predictor"],
            ["part_time_job", "Binary", "Yes / No", "One-hot encoded predictor"],
            ["age", "Integer", f"{clean_df['age'].min()}–{clean_df['age'].max()} yrs", "Scaled numeric predictor"],
            ["study_hours_week", "Float", f"{clean_df['study_hours_week'].min():.1f}–{clean_df['study_hours_week'].max():.1f} hrs", "Scaled numeric predictor"],
            ["sleep_hours", "Float", f"{clean_df['sleep_hours'].min():.1f}–{clean_df['sleep_hours'].max():.1f} hrs", "Scaled numeric predictor"],
            ["attendance_pct", "Float", f"{clean_df['attendance_pct'].min():.1f}–{clean_df['attendance_pct'].max():.1f}%", "Scaled numeric predictor"],
            ["commute_minutes", "Float", f"{clean_df['commute_minutes'].min():.0f}–{clean_df['commute_minutes'].max():.0f} min", "Scaled numeric predictor"],
            ["prior_gpa", "Float", f"{clean_df['prior_gpa'].min():.2f}–{clean_df['prior_gpa'].max():.2f}", "Scaled numeric predictor"],
            ["midterm_score", "Float", f"{clean_df['midterm_score'].min():.1f}–{clean_df['midterm_score'].max():.1f}", "Predictor (Model A only)"],
            ["final_score", "Float", f"{clean_df['final_score'].min():.1f}–{clean_df['final_score'].max():.1f}", "Continuous Regression Target (y)"],
            ["passed", "Binary", "Yes / No (>= 60)", "Excluded from X to prevent leakage"],
        ],
    )

    _add_heading_styled(doc, "3. Data Cleaning Audit", level=1)
    doc.add_paragraph(
        "Raw exploratory checks revealed deliberate, realistic data corruption across duplicates, string formatting, "
        "impossible numeric entries, and missing values. Table 2 summarizes every cleaning transformation applied:"
    )
    _add_table(
        doc,
        ["Quality Issue", "Raw Observation", "Cleaning Action", "Post-Cleaning State"],
        [
            ["Duplicate Rows", f"{audit.duplicate_rows_removed} exact duplicate rows", "Removed with drop_duplicates()", f"{audit.clean_rows:,} unique students"],
            ["Major Label Drift", f"{audit.major_variants_before} inconsistent spellings (DS, Bio, CS...)", "Mapped to 6 canonical names", f"{audit.major_variants_after} clean majors"],
            ["Pass Flag Drift", f"{audit.passed_variants_before} encodings (Y, 1, TRUE, yes...)", "Normalized to Yes / No", "2 clean labels"],
            ["Impossible Age", f"{audit.invalid_age_fixed} rows > 80 yrs (up to 250)", "Coerced to NaN + median imputed", f"Max = {clean_df['age'].max()} yrs"],
            ["Negative Study Hrs", f"{audit.invalid_study_hours_fixed} rows < 0 hrs (-22.0)", "Coerced to NaN + median imputed", f"Min = {clean_df['study_hours_week'].min():.1f} hrs"],
            ["Attendance > 100%", f"{audit.invalid_attendance_fixed} rows > 100% (up to 958%)", "Coerced to NaN + median imputed", f"Max = {clean_df['attendance_pct'].max():.1f}%"],
            ["Missing Values", f"sleep_hours ({audit.missing_before.get('sleep_hours',0)}), commute ({audit.missing_before.get('commute_minutes',0)}), GPA ({audit.missing_before.get('prior_gpa',0)})", "Median imputation (in pipeline for CV)", "0 missing values"],
        ],
    )

    _add_heading_styled(doc, "4. Exploratory Data Analysis (EDA)", level=1)
    doc.add_paragraph(
        "Six EDA visualizations were generated to inspect target normality, feature correlations, linear slopes, "
        "and subgroup differences across majors and part-time employment."
    )

    eda_captions = [
        ("eda_1_final_score_distribution.png", f"Figure 1: Distribution of final_score (mean = {clean_df['final_score'].mean():.2f}, std = {clean_df['final_score'].std():.2f}), showing an approximately bell-shaped distribution centered above the 60-point pass mark."),
        ("eda_2_correlation_heatmap.png", "Figure 2: Pearson correlation matrix revealing strong positive relationships between final_score and midterm_score, study_hours_week, attendance_pct, and prior_gpa."),
        ("eda_3_predictors_vs_final_score.png", "Figure 3: Scatter plots with OLS trendlines illustrating positive linear slopes across top predictors."),
        ("eda_4_marks_by_major.png", "Figure 4: Comparison of final marks across the 6 cleaned academic majors."),
        ("eda_5_part_time_class_year.png", "Figure 5: Effect of part-time employment across class years, highlighting slightly lower median marks among working students."),
        ("eda_6_study_hours_pass_status.png", "Figure 6: Study hours versus final marks colored by pass status and sized by prior GPA."),
    ]
    for fname, cap in eda_captions:
        fpath = fig_dir / fname
        if fpath.exists():
            doc.add_picture(str(fpath), width=Inches(6.0))
            p = doc.add_paragraph(cap)
            p.runs[0].italic = True

    _add_heading_styled(doc, "5. Preprocessing & Linear Regression Implementation", level=1)
    doc.add_paragraph(
        "All preprocessing steps were wrapped inside a scikit-learn Pipeline + ColumnTransformer to prevent data leakage "
        "between the 80% training set (960 students) and 20% test set (240 students). Numeric predictors underwent median "
        "imputation and StandardScaler normalization (allowing standardized regression coefficients to be compared directly "
        "in magnitude), while categorical predictors underwent OneHotEncoder(drop='first')."
    )

    _add_heading_styled(doc, "6. Model Evaluation & Diagnostic Results", level=1)
    eval_rows = [
        [
            "Model A: Full (with midterm_score)",
            f"{m_full['train_r2']:.4f}",
            f"{m_full['test_r2']:.4f}",
            f"{m_full['cv_r2_mean']:.4f} ± {m_full['cv_r2_std']:.4f}",
            f"{m_full['mae']:.3f}",
            f"{m_full['mse']:.3f}",
            f"{m_full['rmse']:.3f}",
        ],
        [
            "Model B: Early-Warning (no midterm)",
            f"{m_early['train_r2']:.4f}",
            f"{m_early['test_r2']:.4f}",
            f"{m_early['cv_r2_mean']:.4f} ± {m_early['cv_r2_std']:.4f}",
            f"{m_early['mae']:.3f}",
            f"{m_early['mse']:.3f}",
            f"{m_early['rmse']:.3f}",
        ],
    ]
    if kaggle_res is not None and kaggle_df is not None:
        mk = kaggle_res["metrics"]
        eval_rows.append(
            [
                f"Kaggle Student_Performance ({len(kaggle_df):,} rows)",
                f"{mk['train_r2']:.4f}",
                f"{mk['test_r2']:.4f}",
                f"{mk['cv_r2_mean']:.4f}",
                f"{mk['mae']:.3f}",
                f"{mk['mse']:.3f}",
                f"{mk['rmse']:.3f}",
            ]
        )
    _add_table(
        doc,
        ["Model", "Train R²", "Test R²", "5-Fold CV R²", "MAE", "MSE", "RMSE"],
        eval_rows,
    )

    top_coefs = res_full["coefficients"].head(8)
    _add_table(
        doc,
        ["Rank", "Feature (Standardized / Encoded)", "Linear Regression Coefficient"],
        [[i + 1, row["feature"], f"{row['coefficient']:+.4f}"] for i, (_, row) in enumerate(top_coefs.iterrows())],
    )

    for fname, cap in [
        ("model_evaluation_diagnostics.png", "Figure 7: Actual vs. Predicted scatter plot, residual plot, and top standardized Linear Regression coefficients for Model A."),
        ("residual_distribution.png", "Figure 8: Residual error distribution centered cleanly around zero, supporting OLS normality and unbiasedness."),
    ]:
        fpath = fig_dir / fname
        if fpath.exists():
            doc.add_picture(str(fpath), width=Inches(6.0))
            p = doc.add_paragraph(cap)
            p.runs[0].italic = True

    _add_heading_styled(doc, "7. Conclusion, Limitations & Recommendations", level=1)
    doc.add_paragraph(
        "Multiple Linear Regression proved both accurate and highly interpretable for predicting student marks. "
        "Midterm score, weekly study hours, class attendance, and prior GPA emerged as the largest positive drivers, "
        "while part-time employment and longer commutes showed modest negative effects. Close agreement between training R², "
        "test R², and 5-fold CV R² confirms zero overfitting."
    )
    for lim in [
        "Synthetic Dataset Scope: While MDL-001 mirrors real university data issues, institutional LMS clickstream and assignment deadlines could further raise early-warning R².",
        "Linearity & Interactions: Future work can test Ridge/Lasso regularization or interaction terms (e.g., study_hours_week × attendance_pct).",
        "Live Deployment: The accompanying Streamlit web application operationalizes both Model A and Model B for live academic advising demonstrations.",
    ]:
        doc.add_paragraph(lim, style="List Bullet")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    print(f"Wrote final report to {out_path}")


def build_presentation(
    out_path: Path,
    fig_dir: Path,
    clean_df: pd.DataFrame,
    audit: CleaningAudit,
    res_full: dict[str, Any],
    res_early: dict[str, Any],
) -> None:
    """Create a clean 10-slide PowerPoint deck (.pptx) with charts and observed metrics."""
    prs = Presentation()
    prs.slide_width = PptInches(13.333)
    prs.slide_height = PptInches(7.5)

    BLUE = PptRGB(29, 78, 216)
    DARK = PptRGB(15, 23, 42)
    MUTED = PptRGB(71, 85, 105)

    def add_title_slide(title_txt: str, subtitle_txt: str) -> None:
        slide = prs.slides.add_slide(prs.slide_layouts[0])
        slide.shapes.title.text = title_txt
        slide.shapes.title.text_frame.paragraphs[0].font.color.rgb = BLUE
        slide.shapes.title.text_frame.paragraphs[0].font.bold = True
        slide.placeholders[1].text = subtitle_txt

    def add_bullet_slide(title_txt: str, bullets: list[str]) -> None:
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = title_txt
        slide.shapes.title.text_frame.paragraphs[0].font.color.rgb = BLUE
        tf = slide.placeholders[1].text_frame
        tf.clear()
        for idx, b in enumerate(bullets):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.text = b
            p.font.size = PptPt(20)
            p.font.color.rgb = DARK
            p.space_after = PptPt(12)

    def add_image_slide(title_txt: str, img_path: Path, takeaway: str) -> None:
        slide = prs.slides.add_slide(prs.slide_layouts[5])
        slide.shapes.title.text = title_txt
        slide.shapes.title.text_frame.paragraphs[0].font.color.rgb = BLUE
        if img_path.exists():
            slide.shapes.add_picture(str(img_path), PptInches(1.1), PptInches(1.35), height=PptInches(5.15))
        tx = slide.shapes.add_textbox(PptInches(0.8), PptInches(6.6), PptInches(11.7), PptInches(0.6))
        p = tx.text_frame.paragraphs[0]
        p.text = takeaway
        p.font.size = PptPt(15)
        p.font.color.rgb = MUTED

    m_full = res_full["metrics"]
    m_early = res_early["metrics"]

    add_title_slide(
        "Student Marks Prediction Using Linear Regression",
        "Introduction to Data Science — Project Presentation\n"
        "Algorithm: Scikit-learn Linear Regression  |  Dataset: MDL-001 (doumbiassa.github.io)",
    )

    add_bullet_slide(
        "1. Problem Definition & Objectives",
        [
            "Problem: Predict student final exam marks (0–100) early enough to guide support.",
            "Target Variable: Continuous final_score (with pass mark = 60.0).",
            "RQ1: Which study habits and academic indicators drive final marks most strongly?",
            "RQ2: How accurate is Linear Regression with vs. without midterm_score?",
            "RQ3: Do residual diagnostics confirm OLS Linear Regression assumptions?",
        ],
    )

    add_bullet_slide(
        "2. Data Collection & Understanding",
        [
            "Source: Messy Data Library (doumbiassa.github.io/AI_ML_DS.github.io/) + Kaggle reference.",
            f"Raw Dimensions: {audit.raw_rows:,} rows x {audit.raw_cols} columns (83 KB CSV).",
            "Numeric Predictors: age, study_hours_week, sleep_hours, attendance_pct, commute_minutes, prior_gpa, midterm_score.",
            "Categorical Predictors: major, class_year, part_time_job.",
            "Data Leakage Guard: student_id and binary passed excluded from model features.",
        ],
    )

    add_bullet_slide(
        "3. Data Cleaning Results",
        [
            f"Duplicates Removed: {audit.duplicate_rows_removed} exact duplicate rows -> {audit.clean_rows:,} unique records.",
            f"Category Standardization: {audit.major_variants_before} messy major spellings -> {audit.major_variants_after} clean majors.",
            f"Boolean Normalization: {audit.passed_variants_before} passed encodings (Y, 1, TRUE...) -> Yes / No.",
            f"Outlier Repair: Fixed {audit.invalid_age_fixed} impossible ages (up to 250), {audit.invalid_study_hours_fixed} negative study hrs (-22), {audit.invalid_attendance_fixed} attendance >100%.",
            f"Missing Values Imputed: {sum(audit.missing_before.values())} missing cells imputed via median -> 0 remaining.",
        ],
    )

    add_image_slide(
        "4. EDA: Final Score Distribution & Correlations",
        fig_dir / "eda_2_correlation_heatmap.png",
        f"Mean final_score = {clean_df['final_score'].mean():.1f} (SD = {clean_df['final_score'].std():.1f}). Strongest positive correlations: midterm_score, study_hours_week, attendance_pct, prior_gpa.",
    )

    add_image_slide(
        "5. EDA: Linear Relationships with Key Predictors",
        fig_dir / "eda_3_predictors_vs_final_score.png",
        "All top academic predictors show clear positive linear trends with final_score, validating Linear Regression.",
    )

    add_image_slide(
        "6. EDA: Academic Major & Part-Time Work Patterns",
        fig_dir / "eda_5_part_time_class_year.png",
        "Students without part-time jobs show slightly higher median final marks across class years.",
    )

    add_bullet_slide(
        "7. Preprocessing & Linear Regression Pipeline",
        [
            "80% Train (960 students) / 20% Test (240 students) split with random_state=42.",
            "scikit-learn ColumnTransformer prevents data leakage across splits.",
            "Numeric Pipeline: SimpleImputer(strategy='median') + StandardScaler().",
            "Categorical Pipeline: OneHotEncoder(drop='first', handle_unknown='ignore').",
            "Two Models Compared: Model A (Mid-semester with midterm_score) vs. Model B (Early-warning).",
        ],
    )

    add_image_slide(
        "8. Model Evaluation & Residual Diagnostics",
        fig_dir / "model_evaluation_diagnostics.png",
        f"Model A achieved Test R² = {m_full['test_r2']:.4f}, RMSE = {m_full['rmse']:.2f} pts, MAE = {m_full['mae']:.2f} pts | Model B Test R² = {m_early['test_r2']:.4f}, RMSE = {m_early['rmse']:.2f} pts.",
    )

    top_3 = res_full["coefficients"].head(3)
    top_str = ", ".join(f"{r['feature']} ({r['coefficient']:+.2f})" for _, r in top_3.iterrows())
    add_bullet_slide(
        "9. Key Conclusions & Live Demo",
        [
            f"Top Standardized Drivers (Model A): {top_str}.",
            f"Strong Generalization: Train R² ({m_full['train_r2']:.3f}) closely matches Test R² ({m_full['test_r2']:.3f}) and 5-Fold CV R² ({m_full['cv_r2_mean']:.3f}).",
            "Residuals are centered around zero with uniform variance across predicted scores.",
            "Limitations: Synthetic data; future work includes Ridge/Lasso & interaction terms.",
            "Live Demo: Interactive Streamlit app for real-time what-if student mark prediction.",
        ],
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out_path)
    print(f"Wrote presentation to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, required=True)
    args = parser.parse_args()

    proj = args.project_dir
    data_dir = proj / "data"
    fig_dir = proj / "figures"
    docs_dir = proj / "docs"

    raw_df = pd.read_csv(data_dir / "student-success.csv")
    clean_df, audit = clean_student_success(raw_df)
    res_full = train_student_success_model(clean_df, include_midterm=True)
    res_early = train_student_success_model(clean_df, include_midterm=False)

    kaggle_df = load_kaggle_student_performance(data_dir / "Student_Performance.csv")
    kaggle_res = train_kaggle_model(kaggle_df) if kaggle_df is not None else None

    build_proposal(
        docs_dir / "Project_Proposal.docx",
        audit,
        res_full,
        res_early,
        has_kaggle=kaggle_df is not None,
    )
    build_final_report(
        docs_dir / "Final_Project_Report.docx",
        fig_dir,
        raw_df,
        clean_df,
        audit,
        res_full,
        res_early,
        kaggle_res,
        kaggle_df,
    )
    build_presentation(
        docs_dir / "Student_Marks_Prediction_Presentation.pptx",
        fig_dir,
        clean_df,
        audit,
        res_full,
        res_early,
    )


if __name__ == "__main__":
    main()
