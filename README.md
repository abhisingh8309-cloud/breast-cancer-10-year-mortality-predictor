# 🩺 Breast Cancer — 10-Year Mortality Predictor

Predicting 10-year mortality risk in breast cancer patients using clinical, treatment,
and molecular data from the METABRIC cohort — combining survival analysis with
machine learning, deployed as an interactive web app.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-F7931E)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

**Live app:** [https://breast-cancer-10-year-mortality-predictor-ezbu4pmxhiq3x7y6pcdd.streamlit.app] &nbsp;·&nbsp;
**Repository:** https://github.com/abhisingh8309-cloud/breast-cancer-10-year-mortality-predictor

---

## Table of Contents
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Key Findings & Limitations](#key-findings--limitations)
- [Project Structure](#project-structure)
- [Running Locally](#running-locally)
- [Tech Stack](#tech-stack)
- [Future Work](#future-work)
- [Data Source](#data-source)

---

## Problem Statement

Breast cancer outcomes depend on a complex mix of clinical, treatment, and molecular
factors. Given a patient's diagnostic and treatment record, can we predict whether
they are likely to survive beyond 10 years? A reliable, data-driven risk signal helps
clinicians prioritize follow-up and tailor treatment for higher-risk patients.

## Dataset

- **Source:** METABRIC (Molecular Taxonomy of Breast Cancer International Consortium)
  clinical cohort, via cBioPortal
- **Size:** 2,509 patients, 34 original clinical/genetic variables (41 features after
  encoding)
- **Target variable:** `target_10year_mortality` — engineered from vital status and
  survival duration:
  ```
  1  if vital_status == "Died of Disease" AND survival_months <= 120
  0  otherwise (survived, died of unrelated causes, or survived past 10 years)
  ```
  Class balance: 1,994 survived (79.5%) / 515 died within 10 years (20.5%)

## Methodology

**1. Data Cleaning**
- Distinguished "true numerical" columns from "fake numerical" ones stored as
  numbers but functionally categorical (e.g. `tumor_stage`, `neoplasm_histologic_grade`)
- Missing values filled by column type: mean (symmetric distributions), median
  (skewed distributions), or mode (categorical)
- Outliers capped using the IQR method on `tumor_size`, `lymph_nodes_examined_positive`,
  and `mutation_count`; skew corrected via log transform for EDA

**2. Exploratory Data Analysis**
- Univariate and bivariate analysis of clinical features against the mortality outcome
- Correlation and multicollinearity check via Variance Inflation Factor (VIF) — all
  34 core features retained (0 exceeded VIF > 10)

**3. Survival Analysis**
- Kaplan–Meier curves (overall, and split by ER status, HER2 status, tumor stage,
  chemotherapy)
- Cox Proportional Hazards model (concordance: 0.80) to estimate each feature's
  independent effect on mortality risk

**4. Machine Learning**
- Categorical/genetic features one-hot encoded; numerical features scaled
- Logistic Regression, SVM, Decision Tree, and Random Forest trained on a 70/30
  stratified split and compared on accuracy and ROC-AUC

## Results

| Model | Accuracy | ROC-AUC |
|---|---|---|
| **Logistic Regression** | **80.88%** | **0.818** |
| Random Forest | 80.21% | 0.813 |
| SVM | 79.42% | 0.797 |
| Decision Tree | 74.77% | 0.593 |

**Logistic Regression** was selected as the final model — best ROC-AUC and accuracy,
plus a simpler, more interpretable structure than Random Forest.

### Cox PH — significant risk factors (p < 0.05)

| Feature | Hazard Ratio | Effect |
|---|---|---|
| Lymph nodes examined positive | 1.29 | Increases risk |
| Tumor size | 1.02 / mm | Increases risk |
| PAM50 subtype: LumB | 1.64 | Increases risk |
| Hormone therapy | 0.71 | Protective |
| Radio therapy | 0.68 | Protective |
| PR status (positive) | 0.64 | Protective |

## Key Findings & Limitations

- Tumor size, lymph node involvement, and the Nottingham Prognostic Index showed the
  clearest separation between patients who survived and those who didn't
- Hormone therapy, radiotherapy, and PR-positive status were independently protective
  in the Cox PH model
- **Class imbalance limits recall on the higher-risk class** — even the best model
  (Logistic Regression) correctly identifies only ~26% of patients who actually died
  within 10 years. SVM in particular collapsed to predicting the majority class for
  every test patient. This is a meaningful limitation for a clinical risk tool and an
  open area for improvement (see Future Work)
- This is a cross-sectional analysis on a single cohort, not externally validated

## Project Structure

```
├── main.py                      # Streamlit app entry point (UI)
├── helper.py                    # Model loading and prediction logic
├── feature_info.py              # Groups input fields into categories with tooltips
├── log_reg_pipeline.pkl         # Trained pipeline (StandardScaler + Logistic Regression)
├── requirements.txt             # Python dependencies
├── Breast_cancer_analysis.ipynb # Full analysis: cleaning, EDA, survival analysis, modeling
├── Breast Cancer METABRIC1.csv  # Source dataset
└── Breast_Cancer_final_projectPPT.pptx  # Presentation deck
```

## Running Locally

```bash
git clone https://github.com/abhisingh8309-cloud/breast-cancer-10-year-mortality-predictor.git
cd breast-cancer-10-year-mortality-predictor
pip install -r requirements.txt
streamlit run main.py
```
Then open the URL printed in the terminal (typically `http://localhost:8501`).

## Tech Stack

- **Analysis:** pandas, NumPy, scikit-learn, lifelines (survival analysis), statsmodels (VIF)
- **Visualization:** matplotlib, seaborn
- **App:** Streamlit
- **Model persistence:** joblib

## Future Work

- Address class imbalance directly — class weighting, resampling (e.g. SMOTE), or a
  recall-tuned decision threshold
- Explore gradient-boosted models (e.g. XGBoost) with proper categorical dtype handling
- Validate the pipeline on an independent cohort before considering any clinical use

## Data Source
METABRIC clinical cohort, provided by the Boston Institute of Analytics (BIA) as part of this capstone project.
