"""Regression evaluation metrics and residual diagnostics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)


def regression_metrics(
    true_target: np.ndarray,
    prediction: np.ndarray,
) -> dict:
    true = np.asarray(true_target, dtype=float)
    predicted = np.asarray(prediction, dtype=float)
    residual = true - predicted

    return {
        "rmse": float(
            np.sqrt(
                mean_squared_error(true, predicted)
            )
        ),
        "mae": float(
            mean_absolute_error(true, predicted)
        ),
        "median_absolute_error": float(
            median_absolute_error(true, predicted)
        ),
        "r2": float(
            r2_score(true, predicted)
        ),
        "mean_residual": float(
            np.mean(residual)
        ),
        "residual_std": float(
            np.std(residual)
        ),
        "maximum_absolute_error": float(
            np.max(np.abs(residual))
        ),
    }


def adjusted_r2(
    r2: float,
    sample_count: int,
    feature_count: int,
) -> float:
    if sample_count <= feature_count + 1:
        return float("nan")

    return float(
        1.0
        - (1.0 - r2)
        * (sample_count - 1)
        / (sample_count - feature_count - 1)
    )


def mean_absolute_percentage_error_safe(
    true_target: np.ndarray,
    prediction: np.ndarray,
    epsilon: float = 1e-6,
) -> float:
    true = np.asarray(true_target, dtype=float)
    predicted = np.asarray(prediction, dtype=float)
    denominator = np.maximum(
        np.abs(true),
        float(epsilon),
    )
    return float(
        100.0
        * np.mean(
            np.abs(true - predicted) / denominator
        )
    )
