# Student Marks Prediction Using Linear Regression

**Course:** Introduction to Data Science  
**Algorithm:** Multiple Linear Regression (`scikit-learn`)  
**Primary Dataset:** `student-success.csv` (MDL-001: Student Success & Study Habits — [Messy Data Library](https://doumbiassa.github.io/AI_ML_DS.github.io/#student-success))  
**Kaggle Reference:** [Student Performance (Multiple Linear Regression)](https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression)

## Project Structure

```text
Introduction to Data Science/
├── .streamlit/
│   └── config.toml                          # Dual light/dark Streamlit theme
├── app_pages/
│   ├── 1_live_predictor.py                  # Interactive prediction & what-if curve
│   ├── 2_eda_and_cleaning.py                # Cleaning audit & interactive EDA charts
│   └── 3_model_evaluation.py                # Metrics, actual vs. predicted, residuals
├── data/
│   ├── student-success.csv                  # Original raw dataset (doumbiassa.github.io)
│   └── student_success_cleaned.csv          # Cleaned dataset exported by notebook
├── docs/
│   ├── Project_Proposal.docx                # 1-2 page project proposal
│   ├── Final_Project_Report.docx            # 5-8 page final report with charts & metrics
│   └── Student_Marks_Prediction_Presentation.pptx
├── figures/                                 # Saved EDA & model diagnostic PNGs
├── src/
│   ├── __init__.py
│   ├── app_data.py                          # Cached Streamlit data/model loaders
│   └── student_marks_ml.py                  # Cleaning audit + scikit-learn LinearRegression
├── tests/
│   └── test_project.py                      # Pipeline & Streamlit AppTest suite
├── Student_Marks_Prediction.ipynb           # Complete executed 9-step Data Science notebook
├── streamlit_app.py                         # Live demonstration entrypoint
└── requirements.txt
```

## Quick Start

1. **Run the Live Demonstration App:**
   ```powershell
   .\.venv\Scripts\streamlit.exe run streamlit_app.py
   ```
2. **Open or Re-execute the Jupyter Notebook:**
   Open `Student_Marks_Prediction.ipynb` in Jupyter / VS Code and select `.venv` as the Python kernel.
3. **Run Automated Tests:**
   ```powershell
   .\.venv\Scripts\pytest.exe tests\test_project.py
   ```
