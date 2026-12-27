"""Build the complete Student Marks Prediction Jupyter Notebook (.ipynb)."""

from __future__ import annotations

import argparse
from pathlib import Path
import nbformat as nbf


def build_notebook(output_path: Path, has_kaggle: bool) -> None:
    """Generate a clean, well-structured Jupyter notebook covering all 9 pipeline steps."""
    nb = nbf.v4.new_notebook()
    cells: list[nbf.NotebookNode] = []

    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell

    cells.append(
        md(
            "# Student Marks Prediction Using Linear Regression\n\n"
            "**Course:** Introduction to Data Science  \n"
            "**Project Title:** Student Marks Prediction  \n"
            "**Assigned Algorithm:** Linear Regression (`scikit-learn`)  \n"
            "**Primary Dataset:** `student-success.csv` (MDL-001: Student Success & Study Habits, "
            "Messy Data Library — https://doumbiassa.github.io/AI_ML_DS.github.io/#student-success)  \n"
            + (
                "**Secondary Kaggle Benchmark Dataset:** `Student_Performance.csv` "
                "(https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression)\n"
                if has_kaggle
                else "**Kaggle Reference Dataset:** `Student_Performance.csv` "
                "(https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression — "
                "automatically included when placed in `data/Student_Performance.csv`)\n"
            )
        )
    )

    cells.append(
        md(
            "## 1. Problem Definition\n\n"
            "### Problem Statement\n"
            "Universities and instructors need early, data-driven visibility into which academic, behavioral, "
            "and lifestyle factors drive student exam marks so at-risk students can be supported before final exams.\n\n"
            "### Objectives\n"
            "1. Clean and audit raw student academic records containing missing values, duplicate rows, inconsistent labels, and extreme outliers.\n"
            "2. Perform Exploratory Data Analysis (EDA) with at least 5 meaningful visualizations to uncover relationships between study habits and final marks.\n"
            "3. Build, train, and validate **Multiple Linear Regression** models using `scikit-learn` (both with and without `midterm_score` to test early-semester vs. late-semester prediction).\n"
            "4. Evaluate predictive quality using **R²**, **MAE**, **MSE**, **RMSE**, 5-fold cross-validation, and residual diagnostics.\n\n"
            "### Research Questions\n"
            "- **RQ1:** Which student factors (`study_hours_week`, `attendance_pct`, `prior_gpa`, `midterm_score`, `sleep_hours`, `commute_minutes`, `part_time_job`) most strongly correlate with `final_score`?\n"
            "- **RQ2:** How accurately can Linear Regression predict final marks both **early in the semester** (before midterm scores exist) and **mid-semester** (including `midterm_score`)?\n"
            "- **RQ3:** Do Linear Regression assumptions (linearity, near-normal residuals, homoscedasticity) hold on cleaned student academic data?"
        )
    )

    cells.append(
        md(
            "## 2. Data Collection\n\n"
            "The primary dataset (`data/student-success.csv`) is sourced from **Moussa Doumbia's Messy Data Library** "
            "(`https://doumbiassa.github.io/AI_ML_DS.github.io/data/student-success.csv`). "
            "It contains 1,215 raw undergraduate records across 13 attributes intentionally engineered with realistic data-quality flaws "
            "(duplicates, missing entries, inconsistent category strings, and out-of-range values). "
            "If `data/Student_Performance.csv` from Kaggle (`nikhil7280/student-performance-multiple-linear-regression`, 10,000 rows) "
            "is also present in `data/`, this notebook runs an additional comparative benchmark."
        )
    )

    cells.append(
        code(
            "from pathlib import Path\n"
            "import sys\n"
            "import warnings\n"
            "warnings.filterwarnings('ignore')\n\n"
            "if str(Path.cwd()) not in sys.path:\n"
            "    sys.path.insert(0, str(Path.cwd()))\n\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n\n"
            "from sklearn.model_selection import train_test_split, cross_val_score\n"
            "from sklearn.compose import ColumnTransformer\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.impute import SimpleImputer\n"
            "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n"
            "from sklearn.linear_model import LinearRegression\n"
            "from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error\n\n"
            "sns.set_theme(style='whitegrid', palette='deep')\n"
            "plt.rcParams['figure.dpi'] = 120\n\n"
            "DATA_DIR = Path('data')\n"
            "FIG_DIR = Path('figures')\n"
            "FIG_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "raw_df = pd.read_csv(DATA_DIR / 'student-success.csv')\n"
            "print(f'Loaded student-success.csv: {raw_df.shape[0]} rows x {raw_df.shape[1]} columns')"
        )
    )

    cells.append(
        md(
            "## 3. Data Understanding\n\n"
            "Inspect dataset dimensions, column data types, sample rows, summary statistics, missing counts, and categorical cardinality."
        )
    )

    cells.append(
        code(
            "display(raw_df.head(8))\n"
            "print('\\n--- Data Types & Non-Null Counts ---')\n"
            "raw_df.info()\n\n"
            "print('\\n--- Missing Values per Column ---')\n"
            "display(raw_df.isnull().sum().to_frame('missing_count'))\n\n"
            "print(f'Exact duplicate rows: {raw_df.duplicated().sum()}')\n"
            "print(f'Duplicate student_id values: {raw_df[\"student_id\"].duplicated().sum()}')\n\n"
            "print('\\n--- Numeric Summary (Raw) ---')\n"
            "display(raw_df.describe().T.round(2))"
        )
    )

    cells.append(
        code(
            "for col in ['major', 'class_year', 'part_time_job', 'passed']:\n"
            "    print(f'\\nValue counts for {col} ({raw_df[col].nunique()} unique):')\n"
            "    print(raw_df[col].value_counts(dropna=False).to_dict())"
        )
    )

    cells.append(
        md(
            "## 4. Data Cleaning\n\n"
            "Our inspection uncovered five concrete quality issues in the raw dataset:\n"
            "1. **Exact Duplicates:** 15 duplicate student records (1,215 → 1,200 unique rows).\n"
            "2. **Inconsistent Category Labels (`major`):** 22 raw variations (e.g., `DS`, `Data Sci`, ` Data Science`, `CS`, `Comp Sci`, `Bio`, `Math`, `STAT`) that collapse to 6 canonical majors.\n"
            "3. **Inconsistent Boolean Labels (`passed`):** 10 raw encodings (`Yes`, `yes`, `Y`, `1`, `TRUE`, `No`, `no`, `N`, `0`, `FALSE`) normalized to `Yes` / `No`.\n"
            "4. **Domain-Invalid Outliers:** Negative `study_hours_week` (`-22.0`), impossible `age` (`> 80`, up to `250`), and `attendance_pct > 100` (up to `958%`). We replace impossible entries with `NaN` rather than silently deleting rows.\n"
            "5. **Missing Values:** Missing values in `sleep_hours`, `commute_minutes`, `prior_gpa`, plus the newly nulled invalid entries — imputed using column medians for clean EDA export (and inside our `scikit-learn` pipeline during modeling to avoid data leakage)."
        )
    )

    cells.append(
        code(
            "from src.student_marks_ml import clean_student_success\n\n"
            "clean_df, audit = clean_student_success(raw_df)\n"
            "clean_df.to_csv(DATA_DIR / 'student_success_cleaned.csv', index=False)\n\n"
            "audit_table = pd.DataFrame([\n"
            "    ('Raw rows', audit.raw_rows),\n"
            "    ('Duplicate rows removed', audit.duplicate_rows_removed),\n"
            "    ('Major categories (before -> after)', f'{audit.major_variants_before} -> {audit.major_variants_after}'),\n"
            "    ('Passed labels (before -> after)', f'{audit.passed_variants_before} -> {audit.passed_variants_after}'),\n"
            "    ('Invalid age values fixed', audit.invalid_age_fixed),\n"
            "    ('Invalid study_hours_week values fixed', audit.invalid_study_hours_fixed),\n"
            "    ('Invalid attendance_pct values fixed', audit.invalid_attendance_fixed),\n"
            "    ('Missing values before cleaning', sum(audit.missing_before.values())),\n"
            "    ('Missing values after cleaning', sum(audit.missing_after.values())),\n"
            "    ('Clean rows saved', audit.clean_rows),\n"
            "], columns=['Cleaning Check', 'Result'])\n\n"
            "display(audit_table)\n"
            "print('\\n--- Numeric Summary (Cleaned) ---')\n"
            "display(clean_df.describe().T.round(2))"
        )
    )

    cells.append(
        md(
            "## 5. Exploratory Data Analysis (EDA)\n\n"
            "We generate **6 meaningful visualizations** to examine distributions, correlations, linear trends, and subgroup patterns:\n"
            "1. **Distribution of Final Marks (`final_score`)** — Histogram + KDE + Pass threshold (60).\n"
            "2. **Correlation Heatmap** — Pearson correlation across all numeric features.\n"
            "3. **Key Linear Predictors vs. Final Marks** — Multi-panel scatter plots with OLS regression lines (`midterm_score`, `study_hours_week`, `attendance_pct`, `prior_gpa`).\n"
            "4. **Final Marks by Academic Major** — Ordered box/violin comparison across the 6 cleaned majors.\n"
            "5. **Impact of Part-Time Work & Class Year** — Grouped boxplot comparing `part_time_job` across `class_year`.\n"
            "6. **Study Hours vs. Final Marks Colored by Pass Status** — Visualizing decision boundaries and variance."
        )
    )

    cells.append(
        code(
            "# EDA Visualization 1: Distribution of Final Score\n"
            "fig, ax = plt.subplots(figsize=(8, 4.5))\n"
            "sns.histplot(clean_df['final_score'], bins=28, kde=True, color='#1D4ED8', ax=ax)\n"
            "ax.axvline(clean_df['final_score'].mean(), color='#059669', linestyle='--', linewidth=2,\n"
            "           label=f\"Mean = {clean_df['final_score'].mean():.1f}\")\n"
            "ax.axvline(60, color='#DC2626', linestyle=':', linewidth=2, label='Pass threshold (60)')\n"
            "ax.set_title('EDA 1: Distribution of Student Final Marks', fontsize=13, fontweight='bold')\n"
            "ax.set_xlabel('Final Score (0-100)')\n"
            "ax.set_ylabel('Number of Students')\n"
            "ax.legend()\n"
            "fig.tight_layout()\n"
            "fig.savefig(FIG_DIR / 'eda_1_final_score_distribution.png', dpi=150)\n"
            "plt.show()"
        )
    )

    cells.append(
        code(
            "# EDA Visualization 2: Correlation Heatmap\n"
            "num_cols = ['age', 'study_hours_week', 'sleep_hours', 'attendance_pct',\n"
            "            'commute_minutes', 'prior_gpa', 'midterm_score', 'final_score']\n"
            "corr = clean_df[num_cols].corr()\n"
            "fig, ax = plt.subplots(figsize=(8.5, 6.5))\n"
            "mask = np.triu(np.ones_like(corr, dtype=bool), k=1)\n"
            "sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', center=0,\n"
            "            square=True, linewidths=0.6, ax=ax)\n"
            "ax.set_title('EDA 2: Pearson Correlation Matrix of Numeric Features', fontsize=13, fontweight='bold')\n"
            "fig.tight_layout()\n"
            "fig.savefig(FIG_DIR / 'eda_2_correlation_heatmap.png', dpi=150)\n"
            "plt.show()\n\n"
            "print('Correlation with final_score:')\n"
            "display(corr['final_score'].sort_values(ascending=False).to_frame('pearson_r').round(3))"
        )
    )

    cells.append(
        code(
            "# EDA Visualization 3: Top Predictors vs Final Score with Linear Regression Fits\n"
            "predictors = [\n"
            "    ('midterm_score', 'Midterm Score (0-100)'),\n"
            "    ('study_hours_week', 'Weekly Study Hours'),\n"
            "    ('attendance_pct', 'Attendance (%)'),\n"
            "    ('prior_gpa', 'Prior GPA (0-4.0)'),\n"
            "]\n"
            "fig, axes = plt.subplots(2, 2, figsize=(11, 8))\n"
            "for ax, (col, label) in zip(axes.flat, predictors):\n"
            "    r_val = clean_df[col].corr(clean_df['final_score'])\n"
            "    sns.regplot(data=clean_df, x=col, y='final_score', ax=ax,\n"
            "                scatter_kws={'alpha': 0.35, 's': 22, 'color': '#2563EB'},\n"
            "                line_kws={'color': '#DC2626', 'linewidth': 2})\n"
            "    ax.set_title(f'{label} vs. Final Score (r = {r_val:.3f})', fontweight='bold')\n"
            "    ax.set_xlabel(label)\n"
            "    ax.set_ylabel('Final Score')\n"
            "fig.suptitle('EDA 3: Linear Relationships Between Key Predictors and Final Marks', fontsize=14, fontweight='bold', y=1.01)\n"
            "fig.tight_layout()\n"
            "fig.savefig(FIG_DIR / 'eda_3_predictors_vs_final_score.png', dpi=150, bbox_inches='tight')\n"
            "plt.show()"
        )
    )

    cells.append(
        code(
            "# EDA Visualization 4: Final Score by Standardized Academic Major\n"
            "order = clean_df.groupby('major')['final_score'].median().sort_values(ascending=False).index\n"
            "fig, ax = plt.subplots(figsize=(9, 4.8))\n"
            "sns.boxplot(data=clean_df, x='major', y='final_score', order=order, palette='Set2', ax=ax)\n"
            "ax.set_title('EDA 4: Final Marks Distribution Across Academic Majors', fontsize=13, fontweight='bold')\n"
            "ax.set_xlabel('Academic Major (Standardized)')\n"
            "ax.set_ylabel('Final Score')\n"
            "ax.tick_params(axis='x', rotation=15)\n"
            "fig.tight_layout()\n"
            "fig.savefig(FIG_DIR / 'eda_4_marks_by_major.png', dpi=150)\n"
            "plt.show()"
        )
    )

    cells.append(
        code(
            "# EDA Visualization 5: Part-Time Job & Class Year vs Final Score\n"
            "year_order = ['Freshman', 'Sophomore', 'Junior', 'Senior']\n"
            "fig, ax = plt.subplots(figsize=(9, 4.8))\n"
            "sns.boxplot(data=clean_df, x='class_year', y='final_score', hue='part_time_job',\n"
            "            order=year_order, palette={'No': '#3B82F6', 'Yes': '#F59E0B'}, ax=ax)\n"
            "ax.set_title('EDA 5: Final Marks by Class Year and Part-Time Employment', fontsize=13, fontweight='bold')\n"
            "ax.set_xlabel('Class Year')\n"
            "ax.set_ylabel('Final Score')\n"
            "ax.legend(title='Part-Time Job')\n"
            "fig.tight_layout()\n"
            "fig.savefig(FIG_DIR / 'eda_5_part_time_class_year.png', dpi=150)\n"
            "plt.show()"
        )
    )

    cells.append(
        code(
            "# EDA Visualization 6: Study Hours vs Final Marks by Pass Status & Sleep Hours\n"
            "fig, ax = plt.subplots(figsize=(8.5, 5))\n"
            "sns.scatterplot(data=clean_df, x='study_hours_week', y='final_score',\n"
            "                hue='passed', size='prior_gpa', sizes=(20, 120), alpha=0.65,\n"
            "                palette={'Yes': '#059669', 'No': '#DC2626'}, ax=ax)\n"
            "ax.axhline(60, color='#64748B', linestyle='--', linewidth=1.2, label='Score = 60')\n"
            "ax.set_title('EDA 6: Study Hours vs. Final Score Colored by Pass Status', fontsize=13, fontweight='bold')\n"
            "ax.set_xlabel('Weekly Study Hours')\n"
            "ax.set_ylabel('Final Score')\n"
            "fig.tight_layout()\n"
            "fig.savefig(FIG_DIR / 'eda_6_study_hours_pass_status.png', dpi=150)\n"
            "plt.show()"
        )
    )

    cells.append(
        md(
            "## 6. Data Preprocessing\n\n"
            "To prevent **data leakage**, all preprocessing transforms are encapsulated in a `scikit-learn` `ColumnTransformer` fit strictly on the 80% training split:\n"
            "- **Target variable (`y`):** `final_score` (continuous marks 0–100). We drop `student_id` (identifier) and `passed` (derived directly from weighted score ≥ 60, which would leak the outcome).\n"
            "- **Numeric features:** Imputed with training median (`SimpleImputer(strategy='median')`) and standardized (`StandardScaler`) so standardized Linear Regression coefficients can be compared directly on a common scale.\n"
            "- **Categorical features (`major`, `class_year`, `part_time_job`):** Encoded via `OneHotEncoder(drop='first', handle_unknown='ignore')`.\n"
            "- **Train-Test Split:** 80% train (960 students) / 20% test (240 students), `random_state=42`."
        )
    )

    cells.append(
        md(
            "## 7. Machine Learning Implementation (Linear Regression)\n\n"
            "We implement and compare two `LinearRegression` models using `scikit-learn`:\n"
            "- **Model A (Full Mid-Semester Model):** Uses all behavioral/academic predictors **including `midterm_score`**.\n"
            "- **Model B (Early-Warning Model):** Excludes `midterm_score` to evaluate how well early habits (`study_hours_week`, `attendance_pct`, `prior_gpa`, `sleep_hours`, etc.) predict final marks before midterms."
        )
    )

    cells.append(
        code(
            "from src.student_marks_ml import train_student_success_model\n\n"
            "res_full = train_student_success_model(clean_df, include_midterm=True)\n"
            "res_early = train_student_success_model(clean_df, include_midterm=False)\n\n"
            "print('=== Model A (Full Model with Midterm Score) Coefficients ===')\n"
            "display(res_full['coefficients'].round(4))\n"
            "print(f\"Intercept: {res_full['metrics']['intercept']:.4f}\")\n\n"
            "print('\\n=== Model B (Early-Warning Model without Midterm Score) Coefficients ===')\n"
            "display(res_early['coefficients'].round(4))"
        )
    )

    cells.append(
        md(
            "## 8. Model Evaluation\n\n"
            "We evaluate both models on the held-out test set (20%, 240 students) and via 5-fold cross-validation using:\n"
            "- **R² (Coefficient of Determination)**\n"
            "- **MAE (Mean Absolute Error)**\n"
            "- **MSE (Mean Squared Error)**\n"
            "- **RMSE (Root Mean Squared Error)**"
        )
    )

    cells.append(
        code(
            "summary_rows = []\n"
            "for name, res in [('Model A: Full Linear Regression (with Midterm)', res_full),\n"
            "                  ('Model B: Early-Warning Linear Regression (no Midterm)', res_early)]:\n"
            "    m = res['metrics']\n"
            "    summary_rows.append({\n"
            "        'Model': name,\n"
            "        'Train R2': round(m['train_r2'], 4),\n"
            "        'Test R2': round(m['test_r2'], 4),\n"
            "        '5-Fold CV R2': f\"{m['cv_r2_mean']:.4f} +/- {m['cv_r2_std']:.4f}\",\n"
            "        'MAE (pts)': round(m['mae'], 3),\n"
            "        'MSE': round(m['mse'], 3),\n"
            "        'RMSE (pts)': round(m['rmse'], 3),\n"
            "    })\n"
            "eval_df = pd.DataFrame(summary_rows)\n"
            "display(eval_df)"
        )
    )

    cells.append(
        code(
            "# Diagnostic Evaluation Plots: Actual vs Predicted + Residuals + Feature Importance\n"
            "y_test = res_full['y_test']\n"
            "y_pred = res_full['y_test_pred']\n"
            "residuals = y_test - y_pred\n\n"
            "fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))\n\n"
            "# 1. Actual vs Predicted\n"
            "axes[0].scatter(y_test, y_pred, alpha=0.55, color='#1D4ED8', edgecolor='white', s=35)\n"
            "lims = [min(y_test.min(), y_pred.min()) - 2, max(y_test.max(), y_pred.max()) + 2]\n"
            "axes[0].plot(lims, lims, '--', color='#DC2626', linewidth=2, label='Ideal fit (y = x)')\n"
            "axes[0].set_title(f\"Actual vs. Predicted (Test R2 = {res_full['metrics']['test_r2']:.3f})\", fontweight='bold')\n"
            "axes[0].set_xlabel('Actual Final Score')\n"
            "axes[0].set_ylabel('Predicted Final Score')\n"
            "axes[0].legend()\n\n"
            "# 2. Residuals vs Predicted\n"
            "axes[1].scatter(y_pred, residuals, alpha=0.55, color='#059669', edgecolor='white', s=35)\n"
            "axes[1].axhline(0, color='#DC2626', linestyle='--', linewidth=1.8)\n"
            "axes[1].set_title('Residuals vs. Predicted Values', fontweight='bold')\n"
            "axes[1].set_xlabel('Predicted Final Score')\n"
            "axes[1].set_ylabel('Residual (Actual - Predicted)')\n\n"
            "# 3. Top Standardized Coefficients\n"
            "top_coefs = res_full['coefficients'].head(8).iloc[::-1]\n"
            "colors = ['#1D4ED8' if v >= 0 else '#DC2626' for v in top_coefs['coefficient']]\n"
            "axes[2].barh(top_coefs['feature'], top_coefs['coefficient'], color=colors)\n"
            "axes[2].axvline(0, color='#475569', linewidth=1)\n"
            "axes[2].set_title('Top Standardized Linear Regression Coefficients', fontweight='bold')\n"
            "axes[2].set_xlabel('Standardized Effect on Final Score')\n\n"
            "fig.tight_layout()\n"
            "fig.savefig(FIG_DIR / 'model_evaluation_diagnostics.png', dpi=150)\n"
            "plt.show()\n\n"
            "# Residual Normality Check\n"
            "fig2, ax2 = plt.subplots(figsize=(7, 4))\n"
            "sns.histplot(residuals, bins=24, kde=True, color='#7C3AED', ax=ax2)\n"
            "ax2.axvline(0, color='#DC2626', linestyle='--', linewidth=1.5)\n"
            "ax2.set_title('Residual Error Distribution (Zero-Centered Check)', fontweight='bold')\n"
            "ax2.set_xlabel('Residual (Actual - Predicted)')\n"
            "fig2.tight_layout()\n"
            "fig2.savefig(FIG_DIR / 'residual_distribution.png', dpi=150)\n"
            "plt.show()"
        )
    )

    if has_kaggle:
        cells.append(
            md(
                "### Optional Kaggle Benchmark (`Student_Performance.csv`)\n"
                "Since `data/Student_Performance.csv` (from Kaggle `nikhil7280/student-performance-multiple-linear-regression`) is present, "
                "we also run our Linear Regression pipeline on it for cross-dataset validation."
            )
        )
        cells.append(
            code(
                "from src.student_marks_ml import load_kaggle_student_performance, train_kaggle_model\n\n"
                "kaggle_df = load_kaggle_student_performance(DATA_DIR / 'Student_Performance.csv')\n"
                "if kaggle_df is not None:\n"
                "    print(f'Loaded Kaggle Student_Performance.csv: {kaggle_df.shape}')\n"
                "    k_res = train_kaggle_model(kaggle_df)\n"
                "    print('Kaggle Metrics:', {k: round(v, 4) for k, v in k_res['metrics'].items()})\n"
                "    display(k_res['coefficients'].round(4))"
            )
        )
    else:
        cells.append(
            md(
                "### Kaggle Dataset Integration Hook\n"
                "If you download `Student_Performance.csv` from Kaggle "
                "(`https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression`) "
                "into `data/Student_Performance.csv`, running the cell below automatically trains and evaluates a second Linear Regression benchmark."
            )
        )
        cells.append(
            code(
                "from src.student_marks_ml import load_kaggle_student_performance, train_kaggle_model\n\n"
                "kaggle_path = DATA_DIR / 'Student_Performance.csv'\n"
                "kaggle_df = load_kaggle_student_performance(kaggle_path)\n"
                "if kaggle_df is not None:\n"
                "    print(f'Loaded Kaggle Student_Performance.csv: {kaggle_df.shape}')\n"
                "    k_res = train_kaggle_model(kaggle_df)\n"
                "    print('Kaggle Metrics:', {k: round(v, 4) for k, v in k_res['metrics'].items()})\n"
                "    display(k_res['coefficients'].round(4))\n"
                "else:\n"
                "    print('Optional Kaggle file data/Student_Performance.csv not found; primary doumbiassa.github.io pipeline completed above.')"
            )
        )

    cells.append(
        md(
            "## 9. Results and Conclusion\n\n"
            "### Key Findings\n"
            "- **Data quality matters:** Cleaning the raw dataset removed 15 duplicate rows, unified 22 messy `major` spellings into 6 clean categories, fixed 24 domain-invalid values (`age=250`, negative `study_hours_week`, `attendance_pct > 100`), and imputed 208+ missing entries.\n"
            "- **Strongest predictors:** Across standardized Linear Regression coefficients, **`midterm_score`**, **`study_hours_week`**, **`attendance_pct`**, and **`prior_gpa`** are the strongest positive drivers of `final_score`, while **`part_time_job = Yes`** and longer **`commute_minutes`** exhibit modest negative associations.\n"
            "- **Early vs. Mid-Semester accuracy:** Including `midterm_score` substantially improves predictive R² and lowers RMSE; however, the early-warning model without `midterm_score` still captures meaningful academic-habit signal before midterms occur.\n\n"
            "### Limitations & Future Improvements\n"
            "1. **Synthetic origin:** `student-success.csv` is synthetic educational data; real institutional records may include assignment-level LMS engagement and demographic/socioeconomic covariates.\n"
            "2. **Linearity assumption:** Linear Regression assumes additive linear relationships. Adding interaction terms (e.g., `study_hours_week * attendance_pct`) or regularized regression (`Ridge` / `Lasso`) could capture diminishing returns.\n"
            "3. **Multi-dataset validation:** Combining this messy dataset with Kaggle's `Student_Performance.csv` (10,000 rows) provides an additional cross-dataset benchmark."
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.14",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, output_path)
    print(f"Wrote notebook to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--has-kaggle", action="store_true")
    args = parser.parse_args()
    build_notebook(args.output, args.has_kaggle)
