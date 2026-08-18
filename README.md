# Adult Income Classification with XGBoost & SHAP

This project predicts whether an individual's annual income exceeds $50K using the UCI Adult Income dataset.

The goal is to build a reproducible binary classification workflow that compares a Logistic Regression baseline against a tuned XGBoost model, evaluates performance using ROC-AUC and F1 score, and explains predictions using feature importance and SHAP values.

## Project Highlights

- Built preprocessing pipelines for numeric and categorical features
- Added custom feature engineering for capital gains/losses, work-hour buckets, and education-hours interaction
- Handled missing values and categorical encoding using Scikit-learn pipelines
- Compared Logistic Regression with XGBoost
- Tuned XGBoost using RandomizedSearchCV with 3-fold cross-validation
- Addressed class imbalance using `scale_pos_weight`
- Used early stopping during final XGBoost training
- Evaluated models on an untouched test dataset
- Generated global XGBoost feature importance
- Generated SHAP explanations for individual predictions

## Dataset

The project uses the UCI Adult Income dataset.

Target:
- `<=50K` → 0
- `>50K` → 1

Dataset sizes:

- Training rows: 26,048
- Validation rows: 6,513
- Test rows: 16,281

Training class distribution:

- `<=50K`: 75.9%
- `>50K`: 24.1%

## Feature Engineering

The following derived features were created:

- `capital_gain_bucket`
- `capital_loss_bucket`
- `hours_per_week_bucket`
- `education_hours_interaction`

The interaction feature combines education level with weekly work intensity.

## Preprocessing

Numeric features:
- Median imputation
- Standard scaling

Categorical features:
- Most-frequent imputation
- One-hot encoding
- Unknown categories ignored during inference

## Models

### Logistic Regression

Used as the baseline model.

| Metric | Score |
|---|---:|
| ROC-AUC | 0.9078 |
| F1 Score | 0.6607 |

### XGBoost

XGBoost was tuned using `RandomizedSearchCV`.

Search configuration:

- 10 parameter combinations
- 3-fold cross-validation
- ROC-AUC scoring
- Class imbalance handled with `scale_pos_weight`

Best parameters:

```python
{
    "subsample": 0.9,
    "n_estimators": 300,
    "min_child_weight": 5,
    "max_depth": 4,
    "learning_rate": 0.05
}

```

Best cross-validation ROC-AUC:

```text
0.9252
```

The final model used early stopping and selected 293 trees.

## Model Results

| Metric | Logistic Regression | XGBoost | Improvement |
|---|---:|---:|---:|
| ROC-AUC | 0.9078 | 0.9249 | +0.0170 |
| F1 Score | 0.6607 | 0.7024 | +0.0417 |

XGBoost outperformed Logistic Regression on both ROC-AUC and F1 score.

## Feature Importance

The most influential XGBoost features included:

1. Marital status: Married-civ-spouse
2. Education-hours interaction
3. Capital gain
4. Education number
5. Occupation: Exec-managerial
6. Occupation: Other-service
7. Relationship: Own-child
8. Age
9. Capital loss
10. Occupation: Farming-fishing

Full feature importance results are saved to:

```text
output/xgboost_feature_importance.csv
```

## SHAP Explainability

SHAP was used to explain individual XGBoost predictions.

For the first test prediction:

```text
Predicted probability of income >50K: 0.0049
```

Top factors influencing this prediction included:

- Marital status
- Age
- Education-hours interaction
- Relationship
- Occupation
- Education level
- Capital gain

The detailed SHAP output is saved to:

```text
output/shap_one_prediction.csv
```

## Project Structure

```text
problem-04-xgboost-income/
├── data/
│   ├── adult.data
│   └── adult.test
├── docs/
│   └── problem_explanation.md
├── notebooks/
├── output/
│   ├── shap_one_prediction.csv
│   └── xgboost_feature_importance.csv
├── src/
│   └── train_xgboost.py
├── .gitignore
├── README.md
└── requirements.txt
```

## How to Run

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the training pipeline:

```bash
python src/train_xgboost.py
```

The script will:

1. Load the Adult Income dataset
2. Apply feature engineering
3. Preprocess numeric and categorical features
4. Train a Logistic Regression baseline
5. Tune XGBoost
6. Evaluate both models
7. Save feature importance results
8. Generate a SHAP explanation for an individual prediction

## Tech Stack

- Python
- Pandas
- Scikit-learn
- XGBoost
- SHAP

## Results Summary

The tuned XGBoost model achieved:

- ROC-AUC: **0.9249**
- F1 Score: **0.7024**

Compared with Logistic Regression, XGBoost improved:

- ROC-AUC by **0.0170**
- F1 score by **0.0417**

This project demonstrates an end-to-end supervised machine learning workflow covering preprocessing, feature engineering, class-imbalance handling, hyperparameter tuning, model comparison, evaluation, feature importance, and explainability.