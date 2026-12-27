"""Streamlit Live Demo entrypoint for Student Marks Prediction."""

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_icon=":material/school:",
    layout="wide",
)

page = st.navigation(
    [
        st.Page(
            "app_pages/1_live_predictor.py",
            title="Live predictor",
            icon=":material/psychology:",
            default=True,
        ),
        st.Page(
            "app_pages/2_eda_and_cleaning.py",
            title="EDA & data cleaning",
            icon=":material/analytics:",
        ),
        st.Page(
            "app_pages/3_model_evaluation.py",
            title="Model evaluation",
            icon=":material/query_stats:",
        ),
    ]
)

page.run()
