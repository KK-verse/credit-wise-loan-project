"""Recreate the fitted models from the original loan.ipynb workflow.

The notebook did not save fitted estimators. This module therefore reproduces
its preprocessing, split, scaling, and estimator settings so the app has real,
deterministic models and holdout scores instead of placeholder results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


RAW_COLUMNS = [
    "Applicant_ID",
    "Applicant_Income",
    "Coapplicant_Income",
    "Employment_Status",
    "Age",
    "Marital_Status",
    "Dependents",
    "Credit_Score",
    "Existing_Loans",
    "DTI_Ratio",
    "Savings",
    "Collateral_Value",
    "Loan_Amount",
    "Loan_Term",
    "Loan_Purpose",
    "Property_Area",
    "Education_Level",
    "Gender",
    "Employer_Category",
    "Loan_Approved",
]

INPUT_COLUMNS = [column for column in RAW_COLUMNS if column not in {"Applicant_ID", "Loan_Approved"}]
OHE_COLUMNS = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Loan_Approved",
    "Employer_Category",
]
MODEL_ORDER = ["KNN", "Logistic Regression", "Naive Bayes"]


def _positive_probability(model: Any, matrix: np.ndarray) -> np.ndarray:
    """Return the probability for the notebook's positive class (encoded 1)."""
    class_index = int(np.flatnonzero(model.classes_ == 1)[0])
    return model.predict_proba(matrix)[:, class_index]


def build_model_bundle(dataset_path: str | Path) -> dict[str, Any]:
    """Fit the three estimators with the notebook's deterministic workflow."""
    raw = pd.read_csv(dataset_path)
    missing_columns = sorted(set(RAW_COLUMNS) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")
    raw = raw[RAW_COLUMNS].copy()

    # Match the notebook: fit mean/mode imputers to all columns before splitting.
    numeric_columns = raw.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = raw.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric_imputer = SimpleImputer(strategy="mean")
    categorical_imputer = SimpleImputer(strategy="most_frequent")

    numeric_values = pd.DataFrame(
        numeric_imputer.fit_transform(raw[numeric_columns]),
        columns=numeric_columns,
        index=raw.index,
    )
    categorical_values = pd.DataFrame(
        categorical_imputer.fit_transform(raw[categorical_columns]),
        columns=categorical_columns,
        index=raw.index,
    )
    prepared = pd.concat([numeric_values, categorical_values], axis=1)[RAW_COLUMNS]
    # The notebook drops Applicant_ID after imputing it and before encoding.
    prepared = prepared.drop(columns=["Applicant_ID"])

    # Match LabelEncoder use for the target and education field in the notebook.
    label_encoders: dict[str, LabelEncoder] = {}
    for column in ("Education_Level", "Loan_Approved"):
        encoder = LabelEncoder()
        prepared[column] = encoder.fit_transform(prepared[column].astype(str))
        label_encoders[column] = encoder

    # The notebook encoded the target as a one-hot column, then used that
    # resulting Loan_Approved_1 column as y and removed it from X.
    encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    encoded = encoder.fit_transform(prepared[OHE_COLUMNS])
    encoded_frame = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(OHE_COLUMNS),
        index=prepared.index,
    )
    model_frame = pd.concat([prepared.drop(columns=OHE_COLUMNS), encoded_frame], axis=1)
    target_column = "Loan_Approved_1"
    if target_column not in model_frame.columns:
        raise ValueError("The encoded target column Loan_Approved_1 was not produced.")
    x = model_frame.drop(columns=target_column)
    y = model_frame[target_column].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    models = {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(),
        "Naive Bayes": GaussianNB(),
    }
    evaluation: dict[str, dict[str, Any]] = {}
    for name, model in models.items():
        model.fit(x_train_scaled, y_train)
        predicted = model.predict(x_test_scaled)
        probabilities = _positive_probability(model, x_test_scaled)
        fpr, tpr, thresholds = roc_curve(y_test, probabilities, pos_label=1)
        evaluation[name] = {
            "accuracy": float(accuracy_score(y_test, predicted)),
            "precision": float(precision_score(y_test, predicted, zero_division=0)),
            "recall": float(recall_score(y_test, predicted, zero_division=0)),
            "f1": float(f1_score(y_test, predicted, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1]),
            "fpr": fpr,
            "tpr": tpr,
            "thresholds": thresholds,
            "auc": float(roc_auc_score(y_test, probabilities)),
        }

    # Observed input distributions populate safe defaults and the About page.
    input_defaults: dict[str, Any] = {}
    for column in INPUT_COLUMNS:
        if column in numeric_columns:
            values = pd.to_numeric(raw[column], errors="coerce")
            median = values.median()
            if pd.isna(median):
                median = float(numeric_imputer.statistics_[numeric_columns.index(column)])
            input_defaults[column] = float(median)
        else:
            modes = raw[column].dropna().mode()
            input_defaults[column] = str(modes.iloc[0]) if not modes.empty else str(prepared[column].iloc[0])

    categories = {
        column: sorted(str(value) for value in raw[column].dropna().unique())
        for column in INPUT_COLUMNS
        if column in categorical_columns and column != "Loan_Approved"
    }

    return {
        "models": models,
        "evaluation": evaluation,
        "scaler": scaler,
        "feature_columns": list(x.columns),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "numeric_imputer": numeric_imputer,
        "categorical_imputer": categorical_imputer,
        "label_encoders": label_encoders,
        "one_hot_encoder": encoder,
        "categories": categories,
        "defaults": input_defaults,
        "raw_dataset": raw,
        "training_target_counts": y.value_counts().sort_index().to_dict(),
        "holdout_size": len(y_test),
    }


def predict_applicant(bundle: dict[str, Any], values: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Preprocess one applicant exactly as the notebook did, then predict."""
    row = {column: values.get(column, np.nan) for column in INPUT_COLUMNS}
    row["Applicant_ID"] = np.nan  # dropped before model fitting; imputed to match source flow
    row["Loan_Approved"] = np.nan  # imputed to the training mode before label/OHE transforms
    applicant = pd.DataFrame([row], columns=RAW_COLUMNS)

    numeric = pd.DataFrame(
        bundle["numeric_imputer"].transform(applicant[bundle["numeric_columns"]]),
        columns=bundle["numeric_columns"],
        index=applicant.index,
    )
    categorical = pd.DataFrame(
        bundle["categorical_imputer"].transform(applicant[bundle["categorical_columns"]]),
        columns=bundle["categorical_columns"],
        index=applicant.index,
    )
    prepared = pd.concat([numeric, categorical], axis=1)[RAW_COLUMNS]
    prepared = prepared.drop(columns=["Applicant_ID"])

    for column, label_encoder in bundle["label_encoders"].items():
        value = str(prepared.at[0, column])
        if value not in label_encoder.classes_:
            # Unknown education labels safely use the training mode; OHE fields
            # retain handle_unknown="ignore" from the notebook.
            value = str(bundle["defaults"][column])
        prepared[column] = label_encoder.transform([value])[0]

    encoded = bundle["one_hot_encoder"].transform(prepared[OHE_COLUMNS])
    encoded_frame = pd.DataFrame(
        encoded,
        columns=bundle["one_hot_encoder"].get_feature_names_out(OHE_COLUMNS),
        index=prepared.index,
    )
    model_frame = pd.concat([prepared.drop(columns=OHE_COLUMNS), encoded_frame], axis=1)
    model_frame = model_frame.drop(columns=["Loan_Approved_1"], errors="ignore")
    model_frame = model_frame.reindex(columns=bundle["feature_columns"], fill_value=0)
    scaled = bundle["scaler"].transform(model_frame)

    model = bundle["models"][model_name]
    prediction = int(model.predict(scaled)[0])
    approval_probability = float(_positive_probability(model, scaled)[0])
    return {
        "approved": prediction == 1,
        "approval_probability": approval_probability,
        "model_name": model_name,
    }


