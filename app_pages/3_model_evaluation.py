"""Page 3: Linear Regression Model Evaluation & Diagnostics."""

import pandas as pd
import streamlit as st

from src.app_data import get_kaggle_data, get_kaggle_model, get_trained_models

st.title("Model evaluation", icon=":material/query_stats:", anchor=False)
st.caption(
    "Compare mid-semester and early-warning scikit-learn Linear Regression models, inspect standardized coefficients, and check residuals."
)

res_full = get_trained_models(include_midterm=True)
res_early = get_trained_models(include_midterm=False)

rows = [
    {
        "Model": "Model A: Full Linear Regression (with midterm)",
        "Train R²": round(res_full["metrics"]["train_r2"], 4),
        "Test R²": round(res_full["metrics"]["test_r2"], 4),
        "5-Fold CV R²": round(res_full["metrics"]["cv_r2_mean"], 4),
        "MAE": round(res_full["metrics"]["mae"], 3),
        "MSE": round(res_full["metrics"]["mse"], 3),
        "RMSE": round(res_full["metrics"]["rmse"], 3),
    },
    {
        "Model": "Model B: Early-Warning Linear Regression (no midterm)",
        "Train R²": round(res_early["metrics"]["train_r2"], 4),
        "Test R²": round(res_early["metrics"]["test_r2"], 4),
        "5-Fold CV R²": round(res_early["metrics"]["cv_r2_mean"], 4),
        "MAE": round(res_early["metrics"]["mae"], 3),
        "MSE": round(res_early["metrics"]["mse"], 3),
        "RMSE": round(res_early["metrics"]["rmse"], 3),
    },
]

kaggle_model = get_kaggle_model()
kaggle_df = get_kaggle_data()
if kaggle_model is not None and kaggle_df is not None:
    rows.append(
        {
            "Model": f"Kaggle Benchmark (Student_Performance.csv, {len(kaggle_df):,} rows)",
            "Train R²": round(kaggle_model["metrics"]["train_r2"], 4),
            "Test R²": round(kaggle_model["metrics"]["test_r2"], 4),
            "5-Fold CV R²": round(kaggle_model["metrics"]["cv_r2_mean"], 4),
            "MAE": round(kaggle_model["metrics"]["mae"], 3),
            "MSE": round(kaggle_model["metrics"]["mse"], 3),
            "RMSE": round(kaggle_model["metrics"]["rmse"], 3),
        }
    )

with st.container(border=True):
    st.markdown("**Performance comparison across regression models**")
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        alt="Comparison table of R-squared, MAE, MSE, and RMSE across Linear Regression models",
    )

selected_view = st.segmented_control(
    "Model to inspect",
    ["Model A (with midterm)", "Model B (early-warning)"],
    default="Model A (with midterm)",
    required=True,
    key="eval_model_view",
)
active = res_full if selected_view.startswith("Model A") else res_early

col_left, col_right = st.columns(2)

with col_left:
    with st.container(border=True):
        st.markdown("**Actual vs. predicted final scores (test split)**")
        diag_df = pd.DataFrame(
            {
                "Actual": active["y_test"].round(2).values,
                "Predicted": active["y_test_pred"].round(2),
            }
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "item"},
                "dataset": {"source": diag_df},
                "xAxis": {"type": "value", "name": "Actual score", "min": 25, "max": 100},
                "yAxis": {"type": "value", "name": "Predicted score", "min": 25, "max": 100},
                "series": [
                    {
                        "type": "scatter",
                        "symbolSize": 8,
                        "encode": {"x": "Actual", "y": "Predicted"},
                    }
                ],
            },
            height=320,
            alt="Actual versus predicted final score scatter plot on the 20 percent held-out test split",
        )

with col_right:
    with st.container(border=True):
        st.markdown("**Top standardized Linear Regression coefficients**")
        coef_df = active["coefficients"].head(10).iloc[::-1].copy()
        coef_df["coefficient"] = coef_df["coefficient"].round(3)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": coef_df[["feature", "coefficient"]]},
                "xAxis": {"type": "value", "name": "Standardized effect"},
                "yAxis": {"type": "category", "axisLabel": {"width": 140, "overflow": "truncate"}},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "coefficient", "y": "feature"},
                    }
                ],
            },
            height=320,
            alt="Horizontal bar chart of top standardized Linear Regression feature weights",
        )

with st.container(border=True):
    st.markdown("**Residuals vs. predicted values**")
    res_df = pd.DataFrame(
        {
            "Predicted": active["y_test_pred"].round(2),
            "Residual": (active["y_test"].values - active["y_test_pred"]).round(2),
        }
    )
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item"},
            "dataset": {"source": res_df},
            "xAxis": {"type": "value", "name": "Predicted score"},
            "yAxis": {"type": "value", "name": "Residual (Actual - Predicted)"},
            "series": [
                {
                    "type": "scatter",
                    "symbolSize": 8,
                    "encode": {"x": "Predicted", "y": "Residual"},
                    "markLine": {"silent": True, "data": [{"yAxis": 0}]},
                }
            ],
        },
        height=280,
        alt="Residual scatter plot centered around zero across predicted score levels",
    )
