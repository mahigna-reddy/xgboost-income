import pandas as pd
import shap

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


RANDOM_STATE = 42

COLUMN_NAMES = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income"
]


def load_data():
    train_df = pd.read_csv(
        "data/adult.data",
        header=None,
        names=COLUMN_NAMES,
        skipinitialspace=True,
        na_values="?"
    )

    test_df = pd.read_csv(
        "data/adult.test",
        header=None,
        names=COLUMN_NAMES,
        skipinitialspace=True,
        na_values="?",
        skiprows=1
    )

    train_df["income"] = train_df["income"].str.replace(".", "", regex=False)
    test_df["income"] = test_df["income"].str.replace(".", "", regex=False)

    return train_df, test_df

def engineer_features(df):
    """
    Creates additional features for income prediction.
    """

    df = df.copy()

    df["capital_gain_bucket"] = pd.cut(
        df["capital_gain"],
        bins=[-1, 0, 5000, 20000, float("inf")],
        labels=["none", "low", "medium", "high"]
    )

    df["capital_loss_bucket"] = pd.cut(
        df["capital_loss"],
        bins=[-1, 0, 1000, 2000, float("inf")],
        labels=["none", "low", "medium", "high"]
    )

    df["hours_per_week_bucket"] = pd.cut(
        df["hours_per_week"],
        bins=[0, 20, 40, 60, 100],
        labels=["part_time", "full_time", "overtime", "extreme"]
    )

    df["education_hours_interaction"] = (
        df["education_num"] * df["hours_per_week"]
    )

    return df

def prepare_features_and_target(df):
    X = df.drop(columns=["income"])
    y = df["income"].map({
        "<=50K": 0,
        ">50K": 1
    })

    return X, y

def tune_xgboost(X_train_processed, y_train, scale_pos_weight):
    """
    Tunes XGBoost hyperparameters using randomized search.
    """

    xgb_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE
    )

    search_space = {
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "n_estimators": [200, 300, 500, 700],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5, 7]
    }

    search = RandomizedSearchCV(
        estimator=xgb_model,
        param_distributions=search_space,
        n_iter=10,
        scoring="roc_auc",
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train_processed, y_train)

    print("\nXGBoost Hyperparameter Search")
    print("-----------------------------")
    print("Search method: RandomizedSearchCV")
    print("Scoring metric: ROC AUC")
    print("CV folds: 3")
    print(f"Best CV AUC: {search.best_score_:.4f}")
    print(f"Best parameters: {search.best_params_}")

    return search.best_params_

def report_feature_importance(preprocessor, xgb_model):
    """
    Reports top XGBoost feature importances.
    """

    feature_names = preprocessor.get_feature_names_out()
    importances = xgb_model.feature_importances_

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    })

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False
    )

    print("\nTop 15 XGBoost Feature Importances")
    print("----------------------------------")
    print(importance_df.head(15).to_string(index=False))

    importance_df.to_csv(
        "output/xgboost_feature_importance.csv",
        index=False
    )

    print("\nFeature importance saved to: output/xgboost_feature_importance.csv")

def compare_models(logistic_auc, logistic_f1, xgb_auc, xgb_f1):
    """
    Compares Logistic Regression and XGBoost performance.
    """

    auc_improvement = xgb_auc - logistic_auc
    f1_improvement = xgb_f1 - logistic_f1

    comparison_df = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "XGBoost"
        ],
        "AUC": [
            round(logistic_auc, 4),
            round(xgb_auc, 4)
        ],
        "F1 Score": [
            round(logistic_f1, 4),
            round(xgb_f1, 4)
        ]
    })

    print("\nModel Comparison")
    print("----------------")
    print(comparison_df.to_string(index=False))

    print("\nPerformance Lift")
    print("----------------")
    print(f"AUC Improvement: +{auc_improvement:.4f}")
    print(f"F1 Improvement : +{f1_improvement:.4f}")

    print("\nConclusion")
    print("----------")

    if auc_improvement > 0 and f1_improvement > 0:
        print(
            "XGBoost outperformed Logistic Regression on both AUC and F1. "
            "The additional model complexity is justified because it captures "
            "non-linear relationships and feature interactions that Logistic "
            "Regression cannot model."
        )
    else:
        print(
            "The additional complexity of XGBoost did not provide a meaningful improvement."
        )

def explain_one_prediction_with_shap(preprocessor, xgb_model, X_test):
    """
    Uses SHAP values to explain one individual XGBoost prediction.
    """

    X_test_processed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test_processed)

    prediction_index = 0

    prediction_probability = xgb_model.predict_proba(
        X_test_processed[prediction_index]
    )[0][1]

    shap_df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_values[prediction_index]
    })

    shap_df["absolute_shap_value"] = shap_df["shap_value"].abs()

    shap_df = shap_df.sort_values(
        by="absolute_shap_value",
        ascending=False
    )

    print("\nSHAP Explanation for One Prediction")
    print("-----------------------------------")
    print(f"Prediction index: {prediction_index}")
    print(f"Predicted probability of income >50K: {prediction_probability:.4f}")

    print("\nTop 10 features influencing this prediction:")
    print(shap_df.head(10).to_string(index=False))

    shap_df.to_csv(
        "output/shap_one_prediction.csv",
        index=False
    )

    print("\nSHAP explanation saved to: output/shap_one_prediction.csv")

def main():
    train_df, test_df = load_data()

    train_df = engineer_features(train_df)
    test_df = engineer_features(test_df)

    X_full_train, y_full_train = prepare_features_and_target(train_df)
    X_test, y_test = prepare_features_and_target(test_df)

    X_train, X_validation, y_train, y_validation = train_test_split(
        X_full_train,
        y_full_train,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_full_train
    )

    numeric_features = [
        "age",
        "fnlwgt",
        "education_num",
        "capital_gain",
        "capital_loss",
        "hours_per_week",
        "education_hours_interaction"
    ]

    categorical_features = [
        "workclass",
        "education",
        "marital_status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native_country",
        "capital_gain_bucket",
        "capital_loss_bucket",
        "hours_per_week_bucket"
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    logistic_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    ])

    logistic_model.fit(X_train, y_train)

    test_probabilities = logistic_model.predict_proba(X_test)[:, 1]
    test_predictions = logistic_model.predict(X_test)

    auc = roc_auc_score(y_test, test_probabilities)
    f1 = f1_score(y_test, test_predictions)

    print("Adult Income Logistic Regression Baseline")
    print("----------------------------------------")
    print(f"Random state: {RANDOM_STATE}")
    print("Split strategy: adult.data split into train/validation; adult.test used as untouched test set")
    print("\nEngineered features:")
    print("- capital_gain_bucket: separates no/low/medium/high investment gains")
    print("- capital_loss_bucket: separates no/low/medium/high investment losses")
    print("- hours_per_week_bucket: groups work hours into part-time/full-time/overtime/extreme")
    print("- education_hours_interaction: combines education level with work intensity")

    print("\nDataset sizes:")
    print(f"Training rows: {X_train.shape[0]}")
    print(f"Validation rows: {X_validation.shape[0]}")
    print(f"Test rows: {X_test.shape[0]}")

    print("\nClass distribution in training target:")
    print(y_train.value_counts(normalize=True).round(3))

    print("\nLogistic Regression Test Performance")
    print("------------------------------------")
    print(f"AUC: {auc:.4f}")
    print(f"F1 Score: {f1:.4f}")

    xgb_preprocessor = preprocessor

    X_train_processed = xgb_preprocessor.fit_transform(X_train)
    X_validation_processed = xgb_preprocessor.transform(X_validation)
    X_test_processed = xgb_preprocessor.transform(X_test)

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()
    scale_pos_weight = negative_count / positive_count

    best_params = tune_xgboost(
        X_train_processed,
        y_train,
        scale_pos_weight
    )

    xgb_model = XGBClassifier(
        **best_params,
        objective="binary:logistic",
        eval_metric="auc",
        scale_pos_weight=scale_pos_weight,
        early_stopping_rounds=25,
        random_state=RANDOM_STATE
    )

    xgb_model.fit(
        X_train_processed,
        y_train,
        eval_set=[(X_validation_processed, y_validation)],
        verbose=False
    )

    xgb_test_probabilities = xgb_model.predict_proba(X_test_processed)[:, 1]
    xgb_test_predictions = xgb_model.predict(X_test_processed)

    xgb_auc = roc_auc_score(y_test, xgb_test_probabilities)
    xgb_f1 = f1_score(y_test, xgb_test_predictions)

    print("\nXGBoost Test Performance")
    print("------------------------")
    print(f"Best number of trees: {xgb_model.best_iteration + 1}")
    print(f"AUC: {xgb_auc:.4f}")
    print(f"F1 Score: {xgb_f1:.4f}")

    report_feature_importance(xgb_preprocessor, xgb_model)
    compare_models(
        auc,
        f1,
        xgb_auc,
        xgb_f1
    )

    explain_one_prediction_with_shap(
        xgb_preprocessor,
        xgb_model,
        X_test
    )

if __name__ == "__main__":
    main()