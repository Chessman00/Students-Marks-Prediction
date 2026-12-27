"""Page 2: Exploratory Data Analysis and Data Cleaning Audit."""

import numpy as np
import pandas as pd
import streamlit as st

from src.app_data import get_student_success_data

st.title("EDA and data cleaning", icon=":material/analytics:", anchor=False)
st.caption(
    "Audit of raw messy records from doumbiassa.github.io (student-success.csv) and interactive exploration."
)

raw_df, clean_df, audit = get_student_success_data()

# Cleaning audit metrics
cols = st.columns(4)
cols[0].metric(
    "Raw records",
    f"{audit.raw_rows:,}",
    f"-{audit.duplicate_rows_removed} duplicates removed",
    delta_color="off",
    border=True,
    height="stretch",
)
cols[1].metric(
    "Major spellings",
    f"{audit.major_variants_after} clean",
    f"from {audit.major_variants_before} messy variants",
    delta_color="off",
    border=True,
    height="stretch",
)
cols[2].metric(
    "Outliers repaired",
    f"{audit.invalid_age_fixed + audit.invalid_study_hours_fixed + audit.invalid_attendance_fixed}",
    "age, study hrs, attendance",
    delta_color="off",
    border=True,
    height="stretch",
)
cols[3].metric(
    "Missing cells imputed",
    f"{sum(audit.missing_before.values())}",
    "0 remaining after pipeline",
    delta_color="off",
    border=True,
    height="stretch",
)

# Interactive filter
majors = sorted(clean_df["major"].unique().tolist())
selected_majors = st.pills(
    "Filter by academic major",
    majors,
    selection_mode="multi",
    key="eda_major_filter",
)
filtered_df = (
    clean_df[clean_df["major"].isin(selected_majors)]
    if selected_majors
    else clean_df
)

if filtered_df.empty:
    st.warning("No records match the current major filter.", icon=":material/filter_alt_off:")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.markdown("**Distribution of final marks**")
        counts, bin_edges = np.histogram(filtered_df["final_score"], bins=16, range=(20, 100))
        hist_df = pd.DataFrame(
            {
                "Score bin": [f"{int(bin_edges[i])}-{int(bin_edges[i+1])}" for i in range(len(counts))],
                "Students": counts,
            }
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": hist_df},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 35}},
                "yAxis": {"type": "value", "name": "Students"},
                "series": [{"type": "bar", "name": "Students"}],
            },
            height=300,
            alt="Histogram of final exam scores centered around 65 points",
        )

with c2:
    with st.container(border=True):
        st.markdown("**Average final score by academic major**")
        major_avg = (
            filtered_df.groupby("major", as_index=False)["final_score"]
            .mean()
            .sort_values("final_score", ascending=False)
        )
        major_avg["final_score"] = major_avg["final_score"].round(2)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": major_avg},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 15}},
                "yAxis": {"type": "value", "min": 50, "max": 80, "name": "Mean score"},
                "series": [{"type": "bar", "name": "Mean final score"}],
            },
            height=300,
            alt="Bar chart comparing average final score across academic majors",
        )

c3, c4 = st.columns(2)
with c3:
    with st.container(border=True):
        st.markdown("**Study hours vs. final score**")
        scatter_df = filtered_df[["study_hours_week", "final_score"]].copy()
        st.echarts_chart(
            {
                "tooltip": {"trigger": "item"},
                "dataset": {"source": scatter_df},
                "xAxis": {"type": "value", "name": "Study hours / week"},
                "yAxis": {"type": "value", "name": "Final score", "min": 20, "max": 100},
                "series": [
                    {
                        "type": "scatter",
                        "symbolSize": 7,
                        "encode": {"x": "study_hours_week", "y": "final_score"},
                    }
                ],
            },
            height=300,
            alt="Scatter plot showing positive linear relationship between weekly study hours and final score",
        )

with c4:
    with st.container(border=True):
        st.markdown("**Correlation with final score**")
        num_cols = [
            "midterm_score",
            "study_hours_week",
            "attendance_pct",
            "prior_gpa",
            "sleep_hours",
            "commute_minutes",
            "age",
        ]
        corr_df = pd.DataFrame(
            {
                "Feature": num_cols,
                "Correlation": [
                    round(float(filtered_df[col].corr(filtered_df["final_score"])), 3)
                    for col in num_cols
                ],
            }
        ).sort_values("Correlation", ascending=True)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": corr_df},
                "xAxis": {"type": "value", "min": -0.4, "max": 1.0},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "Correlation", "y": "Feature"},
                    }
                ],
            },
            height=300,
            alt="Horizontal bar chart ranking Pearson correlations of numeric predictors with final score",
        )

with st.container(border=True):
    st.markdown("**Cleaned dataset preview**")
    st.dataframe(
        filtered_df.head(50),
        hide_index=True,
        height=300,
        alt="Preview of the first 50 cleaned student records",
    )
