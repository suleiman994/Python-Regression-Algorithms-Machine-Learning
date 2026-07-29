"""Tests for regression algorithms."""

import numpy as np
from sklearn.model_selection import train_test_split

from src.analysis.regression_metrics import (
    adjusted_r2,
    mean_absolute_percentage_error_safe,
    regression_metrics,
)
from src.data.robot_energy_dataset import (
    one_dimensional_power_dataset,
    robot_energy_dataset,
)
from src.models.gradient_descent import (
    fit_linear_gradient_descent,
)
from src.models.regressors import (
    elastic_net_pipeline,
    huber_pipeline,
    lasso_pipeline,
    linear_regression_pipeline,
    polynomial_ridge_pipeline,
    ridge_pipeline,
)


def test_dataset_contains_missing_values() -> None:
    dataset = robot_energy_dataset(
        sample_count=500
    )
    assert dataset.features.isna().sum().sum() > 0
    assert len(dataset.features) == len(
        dataset.target
    )


def test_linear_pipeline_handles_mixed_features() -> None:
    dataset = robot_energy_dataset(
        sample_count=600
    )
    x_train, x_test, y_train, y_test = (
        train_test_split(
            dataset.features,
            dataset.target,
            test_size=0.25,
            random_state=42,
        )
    )

    model = linear_regression_pipeline(
        x_train
    )
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)
    metrics = regression_metrics(
        y_test,
        prediction,
    )

    assert np.all(np.isfinite(prediction))
    assert metrics["r2"] > 0.60


def test_regularized_models_fit() -> None:
    dataset = robot_energy_dataset(
        sample_count=450
    )
    x_train, x_test, y_train, y_test = (
        train_test_split(
            dataset.features,
            dataset.target,
            test_size=0.25,
            random_state=21,
        )
    )

    models = [
        ridge_pipeline(x_train, alpha=1.0),
        lasso_pipeline(x_train, alpha=0.08),
        elastic_net_pipeline(
            x_train,
            alpha=0.05,
            l1_ratio=0.5,
        ),
        huber_pipeline(x_train),
    ]

    for model in models:
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        assert np.all(np.isfinite(prediction))


def test_polynomial_degree_two_fits_quadratic_data() -> None:
    dataset = one_dimensional_power_dataset(
        sample_count=140
    )
    model = polynomial_ridge_pipeline(
        degree=2,
        alpha=0.001,
    )
    model.fit(
        dataset.features,
        dataset.target,
    )
    prediction = model.predict(
        dataset.features
    )
    metrics = regression_metrics(
        dataset.target,
        prediction,
    )

    assert metrics["r2"] > 0.95


def test_gradient_descent_loss_decreases() -> None:
    dataset = one_dimensional_power_dataset(
        sample_count=120
    )
    history = fit_linear_gradient_descent(
        dataset.features[
            "speed_mps"
        ].to_numpy(),
        dataset.target.to_numpy(),
        learning_rate=0.08,
        iteration_count=100,
    )

    assert history.losses[-1] < history.losses[0]
    assert np.all(
        np.isfinite(history.weights)
    )


def test_metric_helpers() -> None:
    true = np.array([10.0, 20.0, 30.0])
    prediction = np.array(
        [11.0, 19.0, 31.0]
    )
    metrics = regression_metrics(
        true,
        prediction,
    )

    assert metrics["rmse"] > 0.0
    assert metrics["mae"] > 0.0
    assert np.isfinite(
        mean_absolute_percentage_error_safe(
            true,
            prediction,
        )
    )
    assert np.isfinite(
        adjusted_r2(
            metrics["r2"],
            sample_count=30,
            feature_count=3,
        )
    )
