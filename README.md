# CS6472 – Research Methods and Specifications
## Assessment 4: Group Project — Code Submission

**Group:** 7  
**Title:** Dealing With Noise and Uncertainty in Energy Data  
**Members:** Mark Hughes (22339132) · Shanmukh Bangari (25140337) · Manthan Dharmendrabhai Limbachiya (25022776) · Paula Camila Moreno Vega (24054011)  
**Module Leader:** Dr Gauri Vaidya  
**Submission Date:** 17 April 2026

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Repository Structure](#repository-structure)
3. [Requirements](#requirements)
4. [Data Files](#data-files)
5. [How to Run](#how-to-run)
6. [Notebook Structure](#notebook-structure)
7. [Reproducing Key Results](#reproducing-key-results)
8. [Expected Outputs](#expected-outputs)
9. [Notes on API Usage](#notes-on-api-usage)
10. [References](#references)

---

## Project Overview

This project investigates how machine learning models behave under noisy data conditions, using a student-collected household energy usage dataset (390 rows). Four noise-handling strategies were implemented and evaluated using 5-fold cross-validated RMSE:

| Strategy | Approach |
|---|---|
| Experiment A | IQR Outlier Removal (1.5× fence) |
| Experiment B | Winsorisation (clip to IQR fence) |
| Experiment C | Huber Regression (robust loss, ε=1.35) |
| Experiment D | Noise Injection Stress Test (0–50% σ) |

**Best result:** Stacking Ensemble (RF + GB + ET → Ridge meta-learner) on IQR-cleaned data — **CV RMSE = 2.5098 kWh** (49.5% reduction from baseline of 4.97 kWh).

---

## Repository Structure

```
submission/
│
├── README.md                          ← This file
│
├── PS7_final_v5.ipynb                 ← Main notebook (all experiments)
│
├── data/
│   ├── synthetic_release.csv          ← Student-collected training set (390 rows)
│   ├── test_data.csv                  ← Student test set (with Household_ID)
│   └── household_energy_consumption.csv  ← Kaggle reference dataset (90,000 rows)
│
└── outputs/
    └── submission_PS7.csv             ← Final Kaggle prediction file
```

> **Note:** The Kaggle reference dataset (`household_energy_consumption.csv`) must be downloaded separately from:  
> https://www.kaggle.com/datasets/samxsam/household-energy-consumption/data  
> and placed in the `data/` folder before running the notebook.

---

## Requirements

### Python Version

Python **3.9 or higher** is recommended.

### Dependencies

Install all required packages using pip:

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn xgboost requests jupyter
```

### Full Requirements List

```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
scipy>=1.9.0
scikit-learn>=1.2.0
xgboost>=1.7.0
requests>=2.28.0
jupyter>=1.0.0
```

> **Internet connection required** for the first run — the notebook queries the Open-Meteo Historical Weather API to retrieve daily mean temperatures for each county. Results are used inline and do not require an API key. Subsequent runs will use the same API calls; caching is not implemented (see [Notes on API Usage](#notes-on-api-usage)).

---

## Data Files

| File | Description | Rows | Key Columns |
|---|---|---|---|
| `synthetic_release.csv` | Student-collected training set | 390 | `Household_ID`, `Date`, `County`, `Energy_Consumption_kWh`, `Household_Size`, `Has_AC`, `Peak_Hours_Usage_kWh` |
| `test_data.csv` | Student test set (no target) | ~100 | Same columns as training; includes `Avg_Temperature_C` (37 missing) |
| `household_energy_consumption.csv` | Kaggle reference (clean) | 90,000 | `Household_ID`, `Date`, `Energy_Consumption_kWh`, `Household_Size`, `Avg_Temperature_C`, `Has_AC`, `Peak_Hours_Usage_kWh` |

**Update the data paths at the top of Section 2 in the notebook if your files are in a different location:**

```python
TRAIN_PATH  = 'synthetic_release.csv'
TEST_PATH   = 'test_data.csv'
KAGGLE_PATH = 'household_energy_consumption.csv'
```

---

## How to Run

### Option 1: Jupyter Notebook (Recommended)

```bash
# 1. Clone or unzip the submission folder
cd submission/

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scipy scikit-learn xgboost requests jupyter

# 3. Launch Jupyter
jupyter notebook

# 4. Open PS7_final_v5.ipynb and run all cells in order:
#    Kernel → Restart & Run All
```

### Option 2: Run as a Script (via nbconvert)

```bash
pip install nbconvert
jupyter nbconvert --to script PS7_final_v5.ipynb
python PS7_final_v5.py
```

> ⚠️ Running as a script will display all matplotlib figures inline only if a display backend is available. For headless environments, add `matplotlib.use('Agg')` before the import block and figures will be saved to disk instead.

---

## Notebook Structure

The notebook is organised into 12 sections, designed to be run **top to bottom in order**. Each section depends on variables set in prior sections.

| Section | Title | Description |
|---|---|---|
| 1 | Imports and Configuration | Library imports, colour palette, global random seed (`RANDOM_STATE = 42`) |
| 2 | Loading the Data | Read all three CSV files; print shape and column summaries |
| 2a | Kaggle Reference Dataset | Noise comparison, correlation analysis, `kaggle_energy_prior` Ridge model |
| 3 | EDA and Noise Characterisation | Outlier detection (IQR + z-score), categorical noise in County, missing value analysis |
| 4 | Preprocessing and Feature Engineering | County normalisation, Open-Meteo API temperature lookup, `county_mean`/`county_std` features |
| 5 | Baseline Models | Linear Regression and Random Forest on raw noisy data (5-fold CV RMSE) |
| 6 | Noise Handling Experiments | Experiments A (IQR removal), B (Winsorisation), C (Huber), D (Stress test) |
| 7 | Full Experiment Comparison | Summary bar chart of all experiment results |
| 8 | Final Model | Stacking Ensemble trained on IQR-cleaned data; predictions generated for test set |
| 9 | Feature Importance | Bar chart of Random Forest feature importances |
| 10 | Residual Analysis | Residual plots for the final model |
| 11 | Kaggle Submission | Export `submission_PS7.csv` in the required format |
| 12 | Discussion and Findings | Written analysis of research question and experiment outcomes |

---

## Reproducing Key Results

The following table shows the key results reported in the research report. Running the notebook top-to-bottom with `RANDOM_STATE = 42` should reproduce these values (minor floating-point differences of ±0.001 may occur across platforms).

| Experiment | Model | CV RMSE (kWh) | Std Dev |
|---|---|---|---|
| Baseline 1 | Linear Regression (raw data) | 4.9697 | ±0.8290 |
| Baseline 2 | Random Forest (raw data) | 4.9726 | ±0.7781 |
| Experiment A | RF + IQR Outlier Removal | ~3.8 | — |
| Experiment B | RF + Winsorisation | ~3.9 | — |
| Experiment C | Huber Regression | 5.0784 | ±1.0091 |
| Extended | Stacking Ensemble (best) | **2.5098** | — |

To reproduce only the final Kaggle submission without re-running all experiments:

1. Run sections **1, 2, 2a, 3, 4** (data loading and preprocessing)
2. Skip to section **8** (Final Model)
3. Run section **11** (Kaggle Submission)

---

## Expected Outputs

After a full run of the notebook, the following outputs are generated:

- **Console output:** Shape summaries, missing value counts, RMSE results for each experiment
- **Figures:** ~10 matplotlib figures (target distributions, boxplots, experiment comparison bar charts, stress test line chart, feature importance, residual plots)
- **`submission_PS7.csv`:** Final Kaggle prediction file in the format:

```
Household_ID,Energy_Consumption_kWh
H001,4.72
H002,3.18
...
```

---

## Notes on API Usage

The notebook queries the **Open-Meteo Historical Weather API** (https://open-meteo.com/) to retrieve daily mean temperatures for each Irish county over the recording period (February–April 2026).

- **No API key is required** — the API is free and open-access
- **Rate limiting:** A `time.sleep(0.3)` delay is included between county requests to avoid hitting rate limits
- **Failure handling:** If a county request fails, a warning is printed and a tiered fallback is applied: month × county median → month median → global median
- **Estimated runtime for API calls:** ~5–10 seconds for all 9 counties

If the API is unreachable (e.g., offline environment), the fallback imputation will be used automatically and results may differ slightly from those reported.

---

## References

- Open-Meteo (2026). *Free Open-Source Weather API*. Available at: https://open-meteo.com/ [Accessed 16 Apr. 2026]
- Kaggle Dataset: Household Energy Consumption. Available at: https://www.kaggle.com/datasets/samxsam/household-energy-consumption/data
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
- Chen & Guestrin (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*.
