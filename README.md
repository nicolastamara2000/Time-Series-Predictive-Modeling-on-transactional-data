# Time Series & Predictive Modeling

End-to-end predictive modeling pipeline on transactional data, focused on generalization and out-of-sample performance.

## Overview

Full data science workflow applied to a real transactional dataset: from exploratory analysis through feature engineering, model development, and blind test evaluation.

## What I did

- **Exploratory Data Analysis** — temporal patterns, seasonality detection, trend decomposition, stationarity tests
- **Feature Engineering** — lag features, rolling statistics, calendar features, encoding of temporal structure
- **Model Comparison:**
  - Prophet (additive time series decomposition)
  - XGBoost (gradient boosting with engineered features)
- **Evaluation** — cross-validation with proper temporal splits (no data leakage), blind test set evaluation
- **Model Selection** — compared models on MAE, RMSE, and MAPE across different forecast horizons

## Key focus

Avoided common pitfalls in time series modeling:
- Strict temporal train/test splits to prevent leakage
- Evaluation on a held-out blind test set not seen during training
- Comparison of statistical vs ML approaches

## Stack

```
Python · pandas · Prophet · XGBoost · scikit-learn · matplotlib
```

## How to run

```bash
pip install pandas prophet xgboost scikit-learn matplotlib
jupyter notebook "Challenge_NicolasTamara.ipynb"
```

---

*Nicolás Matías Támara Glück · github.com/nicolastamara2000*
