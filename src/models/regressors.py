"""Regression model builders with leakage-safe preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    Ridge,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
)


def build_preprocessor(
    features: pd.DataFrame,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    numeric_columns = features.select_dtypes(
        include=[np.number]
    ).columns.tolist()
    categorical_columns = [
        column
        for column in features.columns
        if column not in numeric_columns
    ]

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])


def linear_regression_pipeline(
    features: pd.DataFrame,
) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor(features)),
        ("model", LinearRegression()),
    ])


def ridge_pipeline(
    features: pd.DataFrame,
    alpha: float = 1.0,
) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor(features)),
        ("model", Ridge(alpha=float(alpha))),
    ])


def lasso_pipeline(
    features: pd.DataFrame,
    alpha: float = 0.05,
) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor(features)),
        (
            "model",
            Lasso(
                alpha=float(alpha),
                max_iter=20000,
                random_state=42,
            ),
        ),
    ])


def elastic_net_pipeline(
    features: pd.DataFrame,
    alpha: float = 0.05,
    l1_ratio: float = 0.5,
) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor(features)),
        (
            "model",
            ElasticNet(
                alpha=float(alpha),
                l1_ratio=float(l1_ratio),
                max_iter=20000,
                random_state=42,
            ),
        ),
    ])


def huber_pipeline(
    features: pd.DataFrame,
    epsilon: float = 1.35,
    alpha: float = 0.0001,
) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor(features)),
        (
            "model",
            HuberRegressor(
                epsilon=float(epsilon),
                alpha=float(alpha),
                max_iter=1000,
            ),
        ),
    ])


def polynomial_ridge_pipeline(
    degree: int,
    alpha: float = 1.0,
) -> Pipeline:
    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "polynomial",
            PolynomialFeatures(
                degree=int(degree),
                include_bias=False,
            ),
        ),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=float(alpha))),
    ])
