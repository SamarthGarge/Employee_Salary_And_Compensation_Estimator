# Employee Salary & Compensation Estimator

An end-to-end machine learning and Streamlit application that predicts annual employee compensation from demographics, education, experience, and a structured 3-level job title hierarchy (**Sector → Role Group → Sub-Category**).

---

## Project Structure

```text
Employee_Salary/
├── app/
│   └── app.py                          # Multi-page Streamlit web application
├── datasets/
│   ├── Salary_Data.csv                 # Raw salary dataset (6,698 rows × 6 columns)
│   └── cleaned_salary_data.csv         # Cleaned dataset with Sector, Role Group, Sub-Category (6,694 rows × 9 columns)
├── models/
│   └── salary_model.pkl                # Bundled best model (Random Forest) + encoding maps + metrics
├── notebooks/
│   ├── 01_data_understanding.ipynb     # Schema, data types, missing checks, per-column summaries, target plot
│   ├── 02_eda.ipynb                    # Exploratory visualizations across sector, seniority, education, experience
│   ├── 03_data_preprocessing.ipynb     # Label normalization, outlier removal, 3-level job title grouping
│   ├── 04_feature_engineering.ipynb    # Cascading UI lookups, dictionary encoding, 80/20 train-test split
│   ├── 05_model_training.ipynb         # Train 4 regressors, compare scores, export models/salary_model.pkl
│   ├── 06_model_evaluation.ipynb       # Verify test metrics, leaderboard charts, feature importance, actual vs predicted
│   └── Salary_Prediction.ipynb         # Combined reference notebook
├── .gitignore                          # Git ignore rules (__pycache__, venv, checkpoints, etc.)
├── requirements.txt                    # Python library dependencies
└── README.md                           # Project documentation and setup guide
```

---

## Dataset & Job Title Grouping

- **Original Dataset (`datasets/Salary_Data.csv`):** `6,698` rows and `6` columns (`Age`, `Gender`, `Education Level`, `Job Title`, `Years of Experience`, `Salary`).
- **Preprocessed Dataset (`datasets/cleaned_salary_data.csv`):** `6,694` rows and `9` columns after:
  - Standardizing `Education Level` variants (`Bachelor's Degree` → `Bachelor's`, `Master's Degree` → `Master's`, `phD` → `PhD`) and fixing minor `Job Title` typos (`Juniour`, `Front end`, `Back end`, `Rep`, `Social Media Man`).
  - Removing `4` invalid low-salary outlier rows (`Salary < $1,000`).
  - Grouping `191` raw job titles into a clean 3-level hierarchy:
    - **8 Sectors:** `IT & Software`, `Data & Research`, `Marketing & Media`, `Product & Design`, `Sales & Business`, `Human Resources`, `Operations & Support`, `Finance & Accounting`
    - **45 Role Groups:** Normalized role families within each sector (e.g., `Software Engineer`, `Back End Developer`, `Data Scientist`, `Financial Analyst`)
    - **5 Sub-Categories (Seniority):** `Junior`, `Mid-Level`, `Senior`, `Manager / Lead`, `Director / Executive`

---

## Notebook Pipeline

Run the notebooks inside `notebooks/` sequentially:

1. **`01_data_understanding.ipynb`** — inspects dataset dimensions, column types, numerical/categorical/target columns, per-column statistics, and target distribution.
2. **`02_eda.ipynb`** — visualizes salary distribution, average salary and headcount by sector, salary by seniority sub-category, top-10 role groups, education/gender boxplots, experience vs. salary scatter plot, and correlation heatmap.
3. **`03_data_preprocessing.ipynb`** — verifies zero nulls and `'?'` placeholders, cleans labels/outliers, assigns `Sector`, `Role Group`, and `Sub-Category`, and exports `datasets/cleaned_salary_data.csv`.
4. **`04_feature_engineering.ipynb`** — builds cascading dropdown mappings (`sector_roles`, `role_subs`), dictionary-encodes categorical features, and verifies the 80/20 split (`5,355` train / `1,339` test rows).
5. **`05_model_training.ipynb`** — trains `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, and `GradientBoostingRegressor`, selects the top model, and exports `models/salary_model.pkl`.
6. **`06_model_evaluation.ipynb`** — loads `models/salary_model.pkl`, evaluates test performance, and plots `R²`, `MAE & RMSE`, feature importance, and actual-vs-predicted salary.

---

## Model Performance (80/20 Test Split)

| Model | R² Score | MAE ($) | RMSE ($) |
| :--- | :---: | :---: | :---: |
| **Random Forest (Selected)** | **0.9733** | **$3,359.33** | **$8,535.10** |
| Decision Tree | 0.9521 | $3,585.65 | $11,440.33 |
| Gradient Boosting | 0.9106 | $11,089.91 | $15,627.34 |
| Linear Regression | 0.7205 | $21,153.03 | $27,630.62 |

**Model Features (`7`):** `Age`, `Gender`, `Education Level`, `Sector`, `Role Group`, `Sub-Category`, `Years of Experience`.

---

## Streamlit Dashboard (`app/app.py`)

The web app provides 3 sidebar-navigated pages:
1. **Compensation estimator** — live reactive prediction with sliders (`Age`, `Years of experience`), cascading dropdowns (`Sector` → `Role group` → `Sub-category (level)`), `Gender`, `Education level`, and `Location tier` cost-of-living multipliers (`Adjusted compensation`, `Base salary`, `Monthly equivalent`).
2. **Data analysis** — KPI summary cards, expandable 50-row dataset preview, and 6 Seaborn charts (salary distribution, avg salary by sector, avg salary by sub-category, salary vs experience, avg salary by education, avg salary by gender).
3. **Model performance** — color-highlighted model comparison table and Random Forest feature importance chart.

---

## Setup & Running the Project

### 1. Create and activate a virtual environment (optional)
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
Dependencies listed in `requirements.txt`: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`, `streamlit`.

### 3. Run the Streamlit app
```bash
streamlit run app/app.py
```

*(Optional)* To retrain the model from scratch, run notebooks `01` through `06` in `notebooks/` in order.
