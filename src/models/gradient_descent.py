"""Linear regression solved by batch gradient descent."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GradientDescentHistory:
    weights: np.ndarray
    losses: np.ndarray


def fit_linear_gradient_descent(
    feature: np.ndarray,
    target: np.ndarray,
    learning_rate: float = 0.08,
    iteration_count: int = 180,
) -> GradientDescentHistory:
    x = np.asarray(feature, dtype=float).reshape(-1)
    y = np.asarray(target, dtype=float).reshape(-1)

    x_mean = float(np.mean(x))
    x_std = float(np.std(x))
    y_mean = float(np.mean(y))
    y_std = float(np.std(y))

    x_scaled = (x - x_mean) / x_std
    y_scaled = (y - y_mean) / y_std

    design = np.column_stack([
        np.ones_like(x_scaled),
        x_scaled,
    ])
    weights = np.zeros(2)
    weight_history = []
    loss_history = []

    for _ in range(int(iteration_count)):
        prediction = design @ weights
        error = prediction - y_scaled
        loss = float(np.mean(error**2))
        gradient = (
            2.0 / len(y_scaled)
        ) * design.T @ error

        weight_history.append(weights.copy())
        loss_history.append(loss)
        weights -= float(learning_rate) * gradient

    weight_history.append(weights.copy())
    final_error = design @ weights - y_scaled
    loss_history.append(float(np.mean(final_error**2)))

    return GradientDescentHistory(
        weights=np.asarray(weight_history),
        losses=np.asarray(loss_history),
    )


def scaled_prediction(
    feature: np.ndarray,
    weights: np.ndarray,
    reference_feature: np.ndarray,
    reference_target: np.ndarray,
) -> np.ndarray:
    x = np.asarray(feature, dtype=float)
    reference_x = np.asarray(reference_feature, dtype=float)
    reference_y = np.asarray(reference_target, dtype=float)

    x_scaled = (
        x - np.mean(reference_x)
    ) / np.std(reference_x)
    y_scaled = weights[0] + weights[1] * x_scaled
    return (
        y_scaled * np.std(reference_y)
        + np.mean(reference_y)
    )
