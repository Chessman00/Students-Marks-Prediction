"""Page 1: Interactive Student Marks Predictor using Linear Regression."""

import numpy as np
import pandas as pd
import streamlit as st

from src.app_data import get_student_success_data, get_trained_models

st.title("Student marks prediction", icon=":material/school:", anchor=False)
st.caption(
    "Predict final exam marks using scikit-learn Linear Regression trained on cleaned student study-habit records."
)

raw_df, clean_df, audit = get_student_success_data()

mode = st.segmented_control(
    "Prediction timing",
    ["Mid-semester (includes midterm score)", "Early-warning (before midterm)"],
    default="Mid-semester (includes midterm score)",
    required=True,
    key="prediction_mode",
)
include_midterm = mode.startswith("Mid-semester")
model_bundle = get_trained_models(include_midterm=include_midterm)
metrics = model_bundle["metrics"]

# KPI summary row
kpi_cols = st.columns(4)
kpi_cols[0].metric(
    "Test R² score",
    f"{metrics['test_r2']:.3f}",
    f"CV: {metrics['cv_r2_mean']:.3f}",
    border=True,
    height="stretch",
)
kpi_cols[1].metric(
    "Test RMSE",
    f"{metrics['rmse']:.2f} pts",
    "Holdout 20%",
    delta_color="off",
    border=True,
    height="stretch",
)
kpi_cols[2].metric(
    "Test MAE",
    f"{metrics['mae']:.2f} pts",
    f"{len(clean_df):,} clean rows",
    delta_color="off",
    border=True,
    height="stretch",
)
kpi_cols[3].metric(
    "Pass threshold",
    "60.0 pts",
    f"{(clean_df['passed'] == 'Yes').mean() * 100:.1f}% pass rate",
    delta_color="off",
    border=True,
    height="stretch",
)

left_col, right_col = st.columns([1.1, 1.0], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader("Student profile inputs", icon=":material/tune:")
        with st.form("student_prediction_form", border=False):
            c1, c2 = st.columns(2)
            with c1:
                major = st.selectbox(
                    "Academic major",
                    sorted(clean_df["major"].unique().tolist()),
                    key="input_major",
                )
                class_year = st.selectbox(
                    "Class year",
                    ["Freshman", "Sophomore", "Junior", "Senior"],
                    key="input_class_year",
                )
                part_time_job = st.segmented_control(
                    "Part-time job",
                    ["No", "Yes"],
                    default="No",
                    required=True,
                    key="input_part_time",
                )
                age = st.number_input(
                    "Age (years)",
                    min_value=17,
                    max_value=60,
                    value=21,
                    step=1,
                    key="input_age",
                )
            with c2:
                study_hours = st.slider(
                    "Weekly study hours",
                    min_value=0.0,
                    max_value=45.0,
                    value=14.0,
                    step=0.5,
                    key="input_study_hours",
                )
                attendance_pct = st.slider(
                    "Class attendance (%)",
                    min_value=20.0,
                    max_value=100.0,
                    value=88.0,
                    step=1.0,
                    key="input_attendance",
                )
                prior_gpa = st.slider(
                    "Prior GPA (0.0–4.0)",
                    min_value=0.0,
                    max_value=4.0,
                    value=3.1,
                    step=0.05,
                    key="input_prior_gpa",
                )
                sleep_hours = st.slider(
                    "Sleep hours per night",
                    min_value=3.0,
                    max_value=10.0,
                    value=7.0,
                    step=0.2,
                    key="input_sleep",
                )

            commute_minutes = st.slider(
                "One-way commute (minutes)",
                min_value=0,
                max_value=130,
                value=15,
                step=5,
                key="input_commute",
            )
            midterm_score = 65.0
            if include_midterm:
                midterm_score = st.slider(
                    "Midterm exam score (0–100)",
                    min_value=0.0,
                    max_value=100.0,
                    value=68.0,
                    step=0.5,
                    key="input_midterm",
                )

            st.form_submit_button(
                "Predict final marks",
                type="primary",
                icon=":material/calculate:",
                width="stretch",
            )

input_row: dict[str, object] = {
    "age": int(age),
    "study_hours_week": float(study_hours),
    "sleep_hours": float(sleep_hours),
    "attendance_pct": float(attendance_pct),
    "commute_minutes": float(commute_minutes),
    "prior_gpa": float(prior_gpa),
    "major": major,
    "class_year": class_year,
    "part_time_job": part_time_job,
}
if include_midterm:
    input_row["midterm_score"] = float(midterm_score)

input_df = pd.DataFrame([input_row])
raw_pred = float(model_bundle["pipeline"].predict(input_df)[0])
pred_score = float(np.clip(raw_pred, 0.0, 100.0))
status_label = "Projected pass" if pred_score >= 60.0 else "At risk (below 60)"
margin = pred_score - 60.0

with right_col:
    with st.container(border=True):
        st.subheader("Prediction result", icon=":material/workspace_premium:")
        res_cols = st.columns(2)
        res_cols[0].metric(
            "Predicted final score",
            f"{pred_score:.1f} / 100",
            f"{margin:+.1f} vs. pass mark",
            border=True,
            height="stretch",
        )
        res_cols[1].metric(
            "Estimated 95% interval",
            f"{max(0.0, pred_score - 1.96 * metrics['rmse']):.1f} – {min(100.0, pred_score + 1.96 * metrics['rmse']):.1f}",
            status_label,
            delta_color="normal" if pred_score >= 60.0 else "inverse",
            border=True,
            height="stretch",
        )

        if pred_score >= 60.0:
            st.success(
                f"Projected score of {pred_score:.1f} exceeds the 60.0 pass threshold.",
                title="On track to pass",
                icon=":material/check_circle:",
            )
        else:
            st.warning(
                f"Projected score of {pred_score:.1f} is {abs(margin):.1f} points below the 60.0 pass threshold.",
                title="Early academic support recommended",
                icon=":material/warning:",
            )

        # Study-hours sensitivity simulation curve for this student profile
        hours_grid = np.linspace(0.0, 40.0, 21)
        sim_rows = pd.DataFrame([input_row] * len(hours_grid))
        sim_rows["study_hours_week"] = hours_grid
        sim_preds = np.clip(model_bundle["pipeline"].predict(sim_rows), 0.0, 100.0)
        sim_df = pd.DataFrame(
            {
                "Weekly study hours": np.round(hours_grid, 1),
                "Predicted score": np.round(sim_preds, 2),
            }
        )

        st.markdown("**What-if curve: weekly study hours vs. predicted final score**")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": sim_df},
                "xAxis": {"type": "value", "name": "Study hrs/wk"},
                "yAxis": {"type": "value", "name": "Predicted score", "min": 20, "max": 100},
                "series": [
                    {
                        "type": "line",
                        "name": "Predicted final score",
                        "smooth": True,
                        "showSymbol": False,
                        "markLine": {
                            "silent": True,
                            "data": [{"yAxis": 60, "name": "Pass threshold"}],
                        },
                    }
                ],
            },
            height=290,
            alt="What-if curve showing predicted final score increasing linearly with weekly study hours",
        )
