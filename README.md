# Revenue Prediction using Linear Regression

A machine learning project that predicts company **Revenue** from operational spending, headcount, and regional data using a `scikit-learn` `Pipeline` with `LinearRegression`.

---

## Certification

- **Great Learning Project Certificate:** [Verify Certificate](https://www.mygreatlearning.com/project-certificate/PC-5524F2532452B035) (`PC-5524F2532452B035`)

---

## Overview

The pipeline loads company financial and operational records from `788438_data.csv`, preprocesses numerical and categorical features without data leakage, trains an Ordinary Least Squares (OLS) Linear Regression model, evaluates it on a held-out test split, and runs a sample revenue prediction.

---

## Dataset (`788438_data.csv`)

- **Rows:** 200
- **Columns:** 6 (5 features + 1 target)
- **Missing Values:** 0

| Column | Type | Description |
| :--- | :--- | :--- |
| `Marketing_Spend` | Numerical (`float`) | Marketing expenditure (range: `6,076.81` – `197,442.95`) |
| `R&D_Spend` | Numerical (`float`) | Research & Development expenditure (range: `10,708.62` – `148,670.72`) |
| `Administration_Costs` | Numerical (`float`) | Administrative costs |
| `Number_of_Employees` | Numerical (`int`) | Total headcount (range: `50` – `495`) |
| `Region` | Categorical (`str`) | Geographic region (`North America`: 70, `Asia`: 70, `Europe`: 60) |
| `Revenue` *(Target)* | Numerical (`float`) | Company revenue (mean: `106,590.31`, std: `31,494.87`, range: `26,380.92` – `165,455.85`) |

---

## Model & Pipeline Architecture

Implemented in [`main.py`](main.py):

1. **Train/Test Split:** 80% training (160 samples) / 20% testing (40 samples) with `random_state=42`.
2. **Preprocessing (`ColumnTransformer`):**
   - Numerical features → `StandardScaler()`
   - Categorical feature (`Region`) → `OneHotEncoder(handle_unknown="ignore")`
3. **Estimator:** `LinearRegression()` inside a `sklearn.pipeline.Pipeline`.

---

## Model Scores & Evaluation

### Test Set Performance (`main.py` output, 20% split)

| Metric | Score |
| :--- | :--- |
| **MAE** (Mean Absolute Error) | `6,648.40` |
| **MSE** (Mean Squared Error) | `69,940,743.3136` |
| **RMSE** (Root Mean Squared Error) | `8,363.0583` |
| **$R^2$ Score** | `0.93` |

### Additional Benchmarks (Training & Cross-Validation)

| Evaluation | $R^2$ | MAE | RMSE |
| :--- | :--- | :--- | :--- |
| **Training Set** (160 rows) | `0.9029` | `7,712.82` | `9,720.02` |
| **5-Fold Cross-Validation** | `0.8974 ± 0.0231` | — | — |

> **Sample Prediction** (`Marketing_Spend=5000`, `Number_of_Employees=50`, `R&D_Spend=20000`, `Administration_Costs=10000`, `Region="North America"`): **`17,540.10`**

---

## Strengths & Limitations

### The Good (Strengths)
- **Leakage-Free Pipeline:** Wrapping `ColumnTransformer` and `LinearRegression` inside a `Pipeline` ensures scaling and encoding parameters are learned strictly on training data.
- **Strong Baseline Fit:** Achieves `0.93` test $R^2$ and `0.8974` 5-fold CV $R^2$ with an RMSE (~`8,363`) that is small relative to the target standard deviation (`31,495`).
- **Safe Categorical Handling:** `OneHotEncoder(handle_unknown="ignore")` prevents crashes if an unseen `Region` appears at inference time.
- **Fast & Interpretable:** Instant training/inference and straightforward feature coefficients.
- **Reproducible Environment:** Pinned with Python `3.10`, `pyproject.toml`, `uv.lock`, and `requirements.txt`.

### The Bad (Limitations & Areas for Improvement)
- **Small Dataset Size (200 rows):** With only 40 samples in the test set, test $R^2$ (`0.93`) is higher than both training $R^2$ (`0.9029`) and 5-fold CV $R^2$ (`0.8974`), showing noticeable variance across splits.
- **Strictly Linear Assumptions:** Cannot capture non-linearities (e.g., diminishing returns on `Marketing_Spend` or `R&D_Spend`) or feature interactions without polynomial/engineered features or tree-based models.
- **No Regularization or Diagnostics:** Uses unregularized OLS without Ridge/Lasso comparison, multicollinearity checks, or residual analysis in `main.py`.
- **Hardcoded Inference & Leftover TODOs:** `main.py` uses a hardcoded `user_input` dictionary, a hardcoded CSV path (`"788438_data.csv"`), and still contains `# TODO:` template comments instead of an interactive CLI, API, or persisted model artifact.
- **No Automated Tests:** There is no unit/integration test suite for preprocessing or prediction behavior.

---

## Project Structure

```text
Revenue_Prediction_using_Linear_Regression/
├── 788438_data.csv      # Dataset (200 rows, 6 columns)
├── main.py              # End-to-end training, evaluation, and sample prediction script
├── test.ipynb           # Exploratory notebook
├── pyproject.toml       # Project metadata and dependencies
├── requirements.txt     # Pip-compatible dependency list
├── uv.lock              # Locked dependency versions for uv
├── .python-version      # Python 3.10
└── README.md            # Project documentation
```

---

## Getting Started

### Prerequisites
- Python `>= 3.10`
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`

### Installation & Usage

Using `uv`:
```bash
uv sync
uv run python main.py
```

Using `pip`:
```bash
pip install -r requirements.txt
python main.py
```

### Expected Output
```text
Testing MAE: 6648.40
Testing MSE: 69940743.3136
Testing RMSE: 8363.0583
Testing R^2: 0.93
Predicted Revenue: 17540.10
```
