"""Scikit-learn training, evaluation, and inference utilities for house price prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "price"
NUMERIC_COLS = ["area", "bedrooms", "bathrooms", "stories"]
BINARY_COLS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
]
FEATURE_COLS = NUMERIC_COLS + BINARY_COLS
REQUIRED_COLS = [TARGET_COL] + FEATURE_COLS

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "housing.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def load_and_validate_data(data_path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load CSV data, normalize text columns, and verify required columns."""
    df = pd.read_csv(data_path)
    df.columns = [c.strip().lower() for c in df.columns]

    missing = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    df = df[REQUIRED_COLS].copy()
    for col in [TARGET_COL] + NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in BINARY_COLS:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace({"1": "yes", "0": "no", "true": "yes", "false": "no"})
        )

    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    return df


def build_preprocessor() -> ColumnTransformer:
    """Create scikit-learn ColumnTransformer for numeric and binary features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=[["no", "yes"]] * len(BINARY_COLS),
                    drop="if_binary",
                    handle_unknown="ignore",
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_COLS),
            ("cat", categorical_transformer, BINARY_COLS),
        ]
    )


def get_candidate_models(random_state: int = 42) -> dict[str, Any]:
    """Return candidate scikit-learn regressors to benchmark."""
    return {
        "Ridge Regression": Ridge(alpha=10.0),
        "Linear Regression": LinearRegression(),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.9,
            random_state=random_state,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=2,
            random_state=random_state,
        ),
    }


def _extract_feature_importance(pipeline: Pipeline) -> list[dict[str, Any]]:
    """Extract normalized feature importance or absolute standardized coefficient."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    raw_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "").replace("_yes", "")
        for name in raw_names
    ]

    if hasattr(regressor, "feature_importances_"):
        values = np.asarray(regressor.feature_importances_, dtype=float)
        signed_values = values
    elif hasattr(regressor, "coef_"):
        signed_values = np.asarray(regressor.coef_, dtype=float)
        values = np.abs(signed_values)
    else:
        return []

    total = float(values.sum()) or 1.0
    rows = [
        {
            "feature": name,
            "importance": float(val / total),
            "raw_effect": float(raw_val),
        }
        for name, val, raw_val in zip(clean_names, values, signed_values)
    ]
    rows.sort(key=lambda item: item["importance"], reverse=True)
    return rows


def train_and_evaluate(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train all candidate scikit-learn pipelines, evaluate them, and return a bundle."""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)

    pipelines: dict[str, Pipeline] = {}
    metrics: dict[str, dict[str, float]] = {}
    feature_importances: dict[str, list[dict[str, Any]]] = {}
    test_predictions: dict[str, list[float]] = {}

    for model_name, estimator in get_candidate_models(random_state=random_state).items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )

        cv_r2_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="r2")
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        pipelines[model_name] = pipeline
        test_predictions[model_name] = [float(v) for v in y_pred]
        metrics[model_name] = {
            "r2": float(r2_score(y_test, y_pred)),
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "rmse": float(root_mean_squared_error(y_test, y_pred)),
            "mape": float(mean_absolute_percentage_error(y_test, y_pred)),
            "cv_r2_mean": float(np.mean(cv_r2_scores)),
            "cv_r2_std": float(np.std(cv_r2_scores)),
        }
        feature_importances[model_name] = _extract_feature_importance(pipeline)

    best_model_name = max(metrics, key=lambda name: metrics[name]["cv_r2_mean"])

    return {
        "pipelines": pipelines,
        "metrics": metrics,
        "best_model_name": best_model_name,
        "feature_importances": feature_importances,
        "test_actual": [float(v) for v in y_test],
        "test_predictions": test_predictions,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_cols": FEATURE_COLS,
    }


def save_bundle(bundle: dict[str, Any], bundle_path: Path = BUNDLE_PATH) -> None:
    """Persist trained model bundle and human-readable metrics JSON."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, bundle_path)

    summary = {
        "best_model_name": bundle["best_model_name"],
        "dataset_rows": bundle["dataset_rows"],
        "train_rows": bundle["train_rows"],
        "test_rows": bundle["test_rows"],
        "metrics": bundle["metrics"],
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def train_from_csv(
    data_path: Path | str = DEFAULT_DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    save: bool = True,
) -> dict[str, Any]:
    """Load CSV, train models, optionally persist artifacts, and return bundle."""
    df = load_and_validate_data(data_path)
    bundle = train_and_evaluate(df, test_size=test_size, random_state=random_state)
    if save:
        save_bundle(bundle)
    return bundle


def load_or_train_bundle(data_path: Path | str = DEFAULT_DATA_PATH) -> dict[str, Any]:
    """Load saved bundle if available, otherwise train from dataset."""
    if BUNDLE_PATH.exists():
        return joblib.load(BUNDLE_PATH)
    return train_from_csv(data_path=data_path, save=True)
