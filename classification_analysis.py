"""Final project baseline: supervised ML classification comparison.

This script trains and compares 3 classification models on a real-world dataset
from scikit-learn (Breast Cancer Wisconsin Diagnostic dataset), then saves
evaluation artifacts to the outputs/ folder for report writing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_dataset() -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Load dataset and return features, target, target names, and feature names."""
    dataset = load_breast_cancer(as_frame=True)
    x = dataset.data.copy()
    y = dataset.target.copy()
    target_names = list(dataset.target_names)
    feature_names = list(dataset.feature_names)
    return x, y, target_names, feature_names


def build_models() -> dict[str, Pipeline]:
    """Build model pipelines with shared preprocessing for fair comparison."""
    numeric_preprocess = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocess = ColumnTransformer(
        transformers=[("num", numeric_preprocess, slice(0, None))],
        remainder="drop",
    )

    models: dict[str, Pipeline] = {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocess", preprocess),
                (
                    "model",
                    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocess", preprocess),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=8,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "svm_rbf": Pipeline(
            steps=[
                ("preprocess", preprocess),
                (
                    "model",
                    SVC(C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE),
                ),
            ]
        ),
    }
    return models


def evaluate_models(
    models: dict[str, Pipeline],
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Train/evaluate each model and return comparison table + detailed reports."""
    rows: list[dict[str, float | str]] = []
    details: dict[str, dict[str, object]] = {}

    for name, pipeline in models.items():
        pipeline.fit(x_train, y_train)

        y_pred = pipeline.predict(x_test)
        y_proba = pipeline.predict_proba(x_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }
        rows.append({"model": name, **metrics})

        details[name] = {
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classification_report": classification_report(
                y_test,
                y_pred,
                output_dict=True,
            ),
        }

    comparison_df = pd.DataFrame(rows).sort_values(by="f1", ascending=False)
    return comparison_df, details


def export_feature_importance(
    model_pipeline: Pipeline,
    feature_names: list[str],
    out_dir: Path,
) -> None:
    """Save model explainability artifacts for report inclusion."""
    model = model_pipeline.named_steps["model"]

    if isinstance(model, LogisticRegression):
        importance = np.abs(model.coef_[0])
        importance_df = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": importance,
            }
        ).sort_values(by="importance", ascending=False)
        importance_df.to_csv(out_dir / "feature_importance_logistic.csv", index=False)

    if isinstance(model, RandomForestClassifier):
        importance_df = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": model.feature_importances_,
            }
        ).sort_values(by="importance", ascending=False)
        importance_df.to_csv(out_dir / "feature_importance_random_forest.csv", index=False)


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    x, y, target_names, feature_names = load_dataset()

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    models = build_models()
    comparison_df, details = evaluate_models(models, x_train, x_test, y_train, y_test)

    best_model_name = comparison_df.iloc[0]["model"]
    best_model = models[str(best_model_name)]

    summary = {
        "dataset": "Breast Cancer Wisconsin Diagnostic",
        "sample_count": int(len(x)),
        "feature_count": int(x.shape[1]),
        "target_names": target_names,
        "class_distribution": {str(k): int(v) for k, v in y.value_counts().to_dict().items()},
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
        "best_model": str(best_model_name),
    }

    comparison_df.to_csv(out_dir / "model_comparison.csv", index=False)
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "model_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")

    best_model.fit(x_train, y_train)
    export_feature_importance(best_model, feature_names, out_dir)

    print("Saved outputs:")
    print("- outputs/model_comparison.csv")
    print("- outputs/dataset_summary.json")
    print("- outputs/model_details.json")
    print("- outputs/feature_importance_*.csv (if available for the best model type)")


if __name__ == "__main__":
    main()
