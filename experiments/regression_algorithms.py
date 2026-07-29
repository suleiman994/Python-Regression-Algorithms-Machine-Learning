"""Machine Learning Series Phase 2: regression algorithms."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.model_selection import (
    KFold,
    cross_validate,
    train_test_split,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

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
    scaled_prediction,
)
from src.models.regressors import (
    elastic_net_pipeline,
    huber_pipeline,
    lasso_pipeline,
    linear_regression_pipeline,
    polynomial_ridge_pipeline,
    ridge_pipeline,
)

FIG = ROOT / "results" / "figures"
ANI = ROOT / "results" / "animations"
MET = ROOT / "results" / "metrics"


def save_regression_concept_figure(
    one_dimensional,
) -> None:
    x = one_dimensional.features["speed_mps"].to_numpy()
    y = one_dimensional.target.to_numpy()
    true_signal = one_dimensional.true_signal

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    axes[0].scatter(x, y, s=18, alpha=0.65, label="Measured data")
    axes[0].plot(x, true_signal, linewidth=2.2, label="Underlying relation")
    axes[0].set_xlabel("Robot speed [m/s]")
    axes[0].set_ylabel("Power [W]")
    axes[0].set_title("Regression Predicts a Continuous Target")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    residual = y - true_signal
    axes[1].scatter(true_signal, residual, s=18, alpha=0.65)
    axes[1].axhline(0.0, linestyle="--", linewidth=1.6)
    axes[1].set_xlabel("True signal [W]")
    axes[1].set_ylabel("Measurement residual [W]")
    axes[1].set_title("Observed Target = Signal + Noise")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Regression Problem Formulation")
    fig.tight_layout()
    fig.savefig(FIG / "01_regression_problem.png", dpi=190)
    plt.close(fig)


def polynomial_complexity_study(
    one_dimensional,
) -> tuple[pd.DataFrame, dict]:
    x = one_dimensional.features[["speed_mps"]]
    y = one_dimensional.target

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.30,
        random_state=42,
    )

    degrees = [1, 2, 3, 5, 8, 12]
    rows = []
    fitted_models = {}

    for degree in degrees:
        model = polynomial_ridge_pipeline(
            degree=degree,
            alpha=0.001,
        )
        model.fit(x_train, y_train)

        train_prediction = model.predict(x_train)
        test_prediction = model.predict(x_test)

        train_metrics = regression_metrics(
            y_train,
            train_prediction,
        )
        test_metrics = regression_metrics(
            y_test,
            test_prediction,
        )

        rows.append({
            "degree": degree,
            "train_rmse": train_metrics["rmse"],
            "test_rmse": test_metrics["rmse"],
            "train_r2": train_metrics["r2"],
            "test_r2": test_metrics["r2"],
        })
        fitted_models[degree] = model

    table = pd.DataFrame(rows)
    best_degree = int(
        table.sort_values("test_rmse").iloc[0]["degree"]
    )

    grid = pd.DataFrame({
        "speed_mps": np.linspace(
            float(x["speed_mps"].min()),
            float(x["speed_mps"].max()),
            500,
        )
    })

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    axes[0].scatter(
        x_train["speed_mps"],
        y_train,
        s=14,
        alpha=0.45,
        label="Training samples",
    )
    axes[0].scatter(
        x_test["speed_mps"],
        y_test,
        s=18,
        alpha=0.55,
        label="Test samples",
    )
    for degree in [1, 2, 5, 12]:
        axes[0].plot(
            grid["speed_mps"],
            fitted_models[degree].predict(grid),
            linewidth=1.8,
            label=f"degree {degree}",
        )
    axes[0].set_xlabel("Speed [m/s]")
    axes[0].set_ylabel("Power [W]")
    axes[0].set_title("Polynomial Model Complexity")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(
        table["degree"],
        table["train_rmse"],
        marker="o",
        linewidth=2.0,
        label="Training RMSE",
    )
    axes[1].plot(
        table["degree"],
        table["test_rmse"],
        marker="s",
        linewidth=2.0,
        label="Test RMSE",
    )
    axes[1].set_xlabel("Polynomial degree")
    axes[1].set_ylabel("RMSE [W]")
    axes[1].set_title("Bias–Variance Tradeoff")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("Underfitting, Appropriate Fit, and Overfitting")
    fig.tight_layout()
    fig.savefig(FIG / "02_polynomial_complexity.png", dpi=190)
    plt.close(fig)

    return table, {
        "best_degree": best_degree,
        "best_test_rmse": float(
            table.loc[
                table["degree"] == best_degree,
                "test_rmse",
            ].iloc[0]
        ),
    }


def compare_regression_algorithms(
    dataset,
) -> tuple[pd.DataFrame, dict, object, object]:
    x_train_validation, x_test, y_train_validation, y_test = (
        train_test_split(
            dataset.features,
            dataset.target,
            test_size=0.20,
            random_state=42,
        )
    )
    x_train, x_validation, y_train, y_validation = (
        train_test_split(
            x_train_validation,
            y_train_validation,
            test_size=0.25,
            random_state=42,
        )
    )

    candidates = {
        "Linear Regression": linear_regression_pipeline(x_train),
        "Ridge": ridge_pipeline(x_train, alpha=1.0),
        "Lasso": lasso_pipeline(x_train, alpha=0.08),
        "Elastic Net": elastic_net_pipeline(
            x_train,
            alpha=0.05,
            l1_ratio=0.45,
        ),
        "Huber Robust Regression": huber_pipeline(
            x_train,
            epsilon=1.35,
            alpha=0.0001,
        ),
    }

    rows = []
    validation_models = {}

    for name, model in candidates.items():
        model.fit(x_train, y_train)
        train_prediction = model.predict(x_train)
        validation_prediction = model.predict(x_validation)

        train_metrics = regression_metrics(
            y_train,
            train_prediction,
        )
        validation_metrics = regression_metrics(
            y_validation,
            validation_prediction,
        )

        rows.append({
            "model": name,
            "train_rmse": train_metrics["rmse"],
            "validation_rmse": validation_metrics["rmse"],
            "validation_mae": validation_metrics["mae"],
            "validation_median_absolute_error": (
                validation_metrics["median_absolute_error"]
            ),
            "validation_r2": validation_metrics["r2"],
            "generalization_gap_rmse": (
                validation_metrics["rmse"]
                - train_metrics["rmse"]
            ),
        })
        validation_models[name] = model

    table = pd.DataFrame(rows).sort_values(
        ["validation_rmse", "validation_mae"]
    ).reset_index(drop=True)
    selected_name = str(table.iloc[0]["model"])

    combined_x = pd.concat(
        [x_train, x_validation],
        ignore_index=True,
    )
    combined_y = pd.concat(
        [y_train, y_validation],
        ignore_index=True,
    )

    selected_pipeline = candidates[selected_name]
    selected_pipeline.fit(combined_x, combined_y)
    test_prediction = selected_pipeline.predict(x_test)
    test_metrics = regression_metrics(
        y_test,
        test_prediction,
    )
    test_metrics["mape_percent"] = (
        mean_absolute_percentage_error_safe(
            y_test,
            test_prediction,
        )
    )

    transformed_feature_count = (
        selected_pipeline.named_steps[
            "preprocessor"
        ].transform(combined_x.iloc[:5]).shape[1]
    )
    test_metrics["adjusted_r2"] = adjusted_r2(
        test_metrics["r2"],
        len(y_test),
        transformed_feature_count,
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    axes[0].bar(
        table["model"],
        table["validation_rmse"],
    )
    axes[0].set_ylabel("Validation RMSE [Wh]")
    axes[0].set_title("Algorithm Comparison")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(
        table["model"],
        table["validation_r2"],
    )
    axes[1].set_ylabel("Validation R²")
    axes[1].set_title("Explained Variance")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Linear and Regularized Regression Algorithms")
    fig.tight_layout()
    fig.savefig(FIG / "03_algorithm_comparison.png", dpi=190)
    plt.close(fig)

    prediction_table = pd.DataFrame({
        "true_energy_wh": y_test.to_numpy(),
        "predicted_energy_wh": test_prediction,
        "residual_wh": y_test.to_numpy() - test_prediction,
    })

    return (
        table,
        {
            "selected_model": selected_name,
            **test_metrics,
        },
        selected_pipeline,
        prediction_table,
    )


def regularization_path_study(
    dataset,
) -> pd.DataFrame:
    numeric_features = dataset.features.select_dtypes(
        include=[np.number]
    ).copy()
    numeric_features = numeric_features.fillna(
        numeric_features.median()
    )
    target = dataset.target

    x_train, x_validation, y_train, y_validation = (
        train_test_split(
            numeric_features,
            target,
            test_size=0.25,
            random_state=52,
        )
    )

    alpha_values = np.logspace(-4, 2, 18)
    rows = []

    for alpha in alpha_values:
        ridge = ridge_pipeline(
            x_train,
            alpha=alpha,
        )
        lasso = lasso_pipeline(
            x_train,
            alpha=alpha,
        )

        for name, model in [
            ("Ridge", ridge),
            ("Lasso", lasso),
        ]:
            model.fit(x_train, y_train)
            prediction = model.predict(x_validation)
            metrics = regression_metrics(
                y_validation,
                prediction,
            )
            coefficients = model.named_steps[
                "model"
            ].coef_

            rows.append({
                "model": name,
                "alpha": alpha,
                "validation_rmse": metrics["rmse"],
                "validation_r2": metrics["r2"],
                "coefficient_l1_norm": float(
                    np.sum(np.abs(coefficients))
                ),
                "coefficient_l2_norm": float(
                    np.linalg.norm(coefficients)
                ),
                "zero_coefficient_count": int(
                    np.sum(
                        np.abs(coefficients) < 1e-7
                    )
                ),
            })

    table = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    for name, group in table.groupby("model"):
        group = group.sort_values("alpha")
        axes[0].plot(
            group["alpha"],
            group["validation_rmse"],
            marker="o",
            linewidth=1.8,
            label=name,
        )
        axes[1].plot(
            group["alpha"],
            group["coefficient_l1_norm"],
            marker="o",
            linewidth=1.8,
            label=name,
        )

    axes[0].set_xscale("log")
    axes[0].set_xlabel("Regularization strength alpha")
    axes[0].set_ylabel("Validation RMSE [Wh]")
    axes[0].set_title("Prediction Error")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_xscale("log")
    axes[1].set_xlabel("Regularization strength alpha")
    axes[1].set_ylabel("Coefficient L1 norm")
    axes[1].set_title("Coefficient Shrinkage")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("Ridge and Lasso Regularization Paths")
    fig.tight_layout()
    fig.savefig(FIG / "04_regularization_paths.png", dpi=190)
    plt.close(fig)

    return table


def cross_validation_study(
    dataset,
) -> pd.DataFrame:
    model = ridge_pipeline(
        dataset.features,
        alpha=1.0,
    )
    splitter = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )
    scores = cross_validate(
        model,
        dataset.features,
        dataset.target,
        cv=splitter,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        return_train_score=True,
    )

    table = pd.DataFrame({
        "fold": np.arange(1, 6),
        "train_rmse": -scores["train_rmse"],
        "validation_rmse": -scores["test_rmse"],
        "train_mae": -scores["train_mae"],
        "validation_mae": -scores["test_mae"],
        "train_r2": scores["train_r2"],
        "validation_r2": scores["test_r2"],
    })

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    axes[0].plot(
        table["fold"],
        table["train_rmse"],
        marker="o",
        linewidth=2.0,
        label="Training RMSE",
    )
    axes[0].plot(
        table["fold"],
        table["validation_rmse"],
        marker="s",
        linewidth=2.0,
        label="Validation RMSE",
    )
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("RMSE [Wh]")
    axes[0].set_title("Cross-Validation Error")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        table["fold"],
        table["validation_r2"],
        marker="o",
        linewidth=2.0,
    )
    axes[1].set_xlabel("Fold")
    axes[1].set_ylabel("Validation R²")
    axes[1].set_title("Performance Variability")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Five-Fold Regression Cross-Validation")
    fig.tight_layout()
    fig.savefig(FIG / "05_cross_validation.png", dpi=190)
    plt.close(fig)

    return table


def residual_diagnostics(
    prediction_table,
) -> dict:
    true = prediction_table["true_energy_wh"].to_numpy()
    predicted = prediction_table[
        "predicted_energy_wh"
    ].to_numpy()
    residual = prediction_table["residual_wh"].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))

    minimum = min(float(np.min(true)), float(np.min(predicted)))
    maximum = max(float(np.max(true)), float(np.max(predicted)))

    axes[0, 0].scatter(
        true,
        predicted,
        s=18,
        alpha=0.60,
    )
    axes[0, 0].plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        linewidth=1.7,
    )
    axes[0, 0].set_xlabel("True energy [Wh]")
    axes[0, 0].set_ylabel("Predicted energy [Wh]")
    axes[0, 0].set_title("Predicted versus True")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].scatter(
        predicted,
        residual,
        s=18,
        alpha=0.60,
    )
    axes[0, 1].axhline(
        0.0,
        linestyle="--",
        linewidth=1.7,
    )
    axes[0, 1].set_xlabel("Predicted energy [Wh]")
    axes[0, 1].set_ylabel("Residual [Wh]")
    axes[0, 1].set_title("Residual versus Prediction")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].hist(
        residual,
        bins=35,
        alpha=0.75,
    )
    axes[1, 0].axvline(
        0.0,
        linestyle="--",
        linewidth=1.7,
    )
    axes[1, 0].set_xlabel("Residual [Wh]")
    axes[1, 0].set_ylabel("Count")
    axes[1, 0].set_title("Residual Distribution")
    axes[1, 0].grid(True, alpha=0.3)

    sorted_residual = np.sort(residual)
    theoretical = np.linspace(
        -2.8,
        2.8,
        len(sorted_residual),
    )
    standardized = (
        sorted_residual - np.mean(sorted_residual)
    ) / np.std(sorted_residual)
    axes[1, 1].scatter(
        theoretical,
        standardized,
        s=15,
        alpha=0.65,
    )
    axes[1, 1].plot(
        [-2.8, 2.8],
        [-2.8, 2.8],
        linestyle="--",
        linewidth=1.7,
    )
    axes[1, 1].set_xlabel("Approximate normal quantile")
    axes[1, 1].set_ylabel("Standardized residual")
    axes[1, 1].set_title("Approximate Q–Q Diagnostic")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("Regression Residual Diagnostics")
    fig.tight_layout()
    fig.savefig(FIG / "06_residual_diagnostics.png", dpi=190)
    plt.close(fig)

    absolute_residual = np.abs(residual)
    correlation = np.corrcoef(
        predicted,
        absolute_residual,
    )[0, 1]

    return {
        "predicted_absolute_residual_correlation": float(
            correlation
        ),
        "residual_skew_indicator": float(
            np.mean(
                (
                    (residual - np.mean(residual))
                    / np.std(residual)
                ) ** 3
            )
        ),
    }


def feature_importance_study(
    model,
    dataset,
) -> pd.DataFrame:
    evaluation_features = dataset.features.sample(
        n=min(500, len(dataset.features)),
        random_state=42,
    )
    evaluation_target = dataset.target.loc[
        evaluation_features.index
    ]

    result = permutation_importance(
        model,
        evaluation_features,
        evaluation_target,
        scoring="neg_root_mean_squared_error",
        n_repeats=8,
        random_state=42,
        n_jobs=1,
    )

    table = pd.DataFrame({
        "feature": evaluation_features.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values(
        "importance_mean",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(10.0, 6.3))
    ax.barh(
        table["feature"],
        table["importance_mean"],
        xerr=table["importance_std"],
    )
    ax.set_xlabel("Increase in negative-RMSE score when permuted")
    ax.set_title("Permutation Feature Importance")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "07_feature_importance.png", dpi=190)
    plt.close(fig)

    return table.sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)


def outlier_robustness_study(
    dataset,
) -> pd.DataFrame:
    clean_mask = (
        np.abs(
            dataset.target
            - dataset.true_signal
        )
        < 45.0
    )
    x_train, x_test, y_train, y_test = train_test_split(
        dataset.features,
        dataset.target,
        test_size=0.25,
        random_state=63,
    )
    test_clean_mask = clean_mask[
        x_test.index
    ]

    models = {
        "Ordinary Linear Regression": (
            linear_regression_pipeline(x_train)
        ),
        "Huber Robust Regression": (
            huber_pipeline(x_train)
        ),
    }

    rows = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        all_prediction = model.predict(x_test)
        clean_prediction = all_prediction[
            test_clean_mask
        ]

        all_metrics = regression_metrics(
            y_test,
            all_prediction,
        )
        clean_metrics = regression_metrics(
            y_test.to_numpy()[test_clean_mask],
            clean_prediction,
        )

        rows.append({
            "model": name,
            "all_test_rmse": all_metrics["rmse"],
            "all_test_mae": all_metrics["mae"],
            "clean_subset_rmse": clean_metrics["rmse"],
            "clean_subset_mae": clean_metrics["mae"],
        })

    table = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    x = np.arange(len(table))
    width = 0.36
    ax.bar(
        x - width / 2,
        table["all_test_rmse"],
        width,
        label="All test samples",
    )
    ax.bar(
        x + width / 2,
        table["clean_subset_rmse"],
        width,
        label="Clean subset",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        table["model"],
        rotation=12,
    )
    ax.set_ylabel("RMSE [Wh]")
    ax.set_title("Outliers and Robust Regression")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "08_outlier_robustness.png", dpi=190)
    plt.close(fig)

    return table


def gradient_descent_animation(
    one_dimensional,
) -> pd.DataFrame:
    from PIL import Image, ImageDraw

    x = one_dimensional.features[
        "speed_mps"
    ].to_numpy()
    y = one_dimensional.target.to_numpy()

    history = fit_linear_gradient_descent(
        x,
        y,
        learning_rate=0.08,
        iteration_count=140,
    )

    selected_indices = np.unique(
        np.linspace(
            0,
            len(history.losses) - 1,
            24,
            dtype=int,
        )
    )
    x_grid = np.linspace(
        float(np.min(x)),
        float(np.max(x)),
        220,
    )

    width, height = 900, 560
    left, right, top, bottom = 80, 35, 55, 65
    x_min, x_max = float(np.min(x)), float(np.max(x))
    y_min, y_max = float(np.min(y)) - 10.0, float(np.max(y)) + 10.0

    def px(value):
        return left + (value - x_min) / (x_max - x_min) * (width - left - right)

    def py(value):
        return height - bottom - (value - y_min) / (y_max - y_min) * (height - top - bottom)

    frames = []
    for history_index in selected_indices:
        weights = history.weights[history_index]
        prediction = scaled_prediction(
            x_grid,
            weights,
            x,
            y,
        )

        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        draw.line((left, top, left, height-bottom), fill="black", width=2)
        draw.line((left, height-bottom, width-right, height-bottom), fill="black", width=2)

        for xi, yi in zip(x, y):
            cx, cy = px(float(xi)), py(float(yi))
            draw.ellipse((cx-2, cy-2, cx+2, cy+2), fill=(90, 90, 90))

        line_points = [
            (px(float(xi)), py(float(yi)))
            for xi, yi in zip(x_grid, prediction)
        ]
        draw.line(line_points, fill=(20, 90, 180), width=4)
        draw.text((left, 15), "Linear Regression Learned by Gradient Descent", fill="black")
        draw.text(
            (width-300, 18),
            f"iteration = {history_index}   scaled MSE = {history.losses[history_index]:.5f}",
            fill="black",
        )
        draw.text((width//2-45, height-35), "Speed [m/s]", fill="black")
        draw.text((8, top), "Power [W]", fill="black")
        frames.append(image)

    output = ANI / "gradient_descent_regression.gif"
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=120,
        loop=0,
        optimize=False,
    )

    return pd.DataFrame({
        "iteration": np.arange(
            len(history.losses)
        ),
        "scaled_mse": history.losses,
        "intercept_scaled": history.weights[:, 0],
        "slope_scaled": history.weights[:, 1],
    })

def save_gradient_descent_loss(
    history_table,
) -> None:
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    ax.plot(
        history_table["iteration"],
        history_table["scaled_mse"],
        linewidth=2.1,
    )
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Scaled mean-squared error")
    ax.set_title("Gradient-Descent Convergence")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "09_gradient_descent_loss.png", dpi=190)
    plt.close(fig)


def save_results(
    dataset,
    polynomial_table,
    polynomial_summary,
    algorithm_table,
    test_summary,
    prediction_table,
    regularization_table,
    cross_validation_table,
    diagnostics,
    importance_table,
    robustness_table,
    gradient_history,
) -> None:
    polynomial_table.to_csv(
        MET / "polynomial_complexity_study.csv",
        index=False,
    )
    algorithm_table.to_csv(
        MET / "regression_algorithm_comparison.csv",
        index=False,
    )
    pd.DataFrame([test_summary]).to_csv(
        MET / "selected_model_test_metrics.csv",
        index=False,
    )
    prediction_table.to_csv(
        MET / "selected_model_predictions.csv",
        index=False,
    )
    regularization_table.to_csv(
        MET / "regularization_path_study.csv",
        index=False,
    )
    cross_validation_table.to_csv(
        MET / "cross_validation_metrics.csv",
        index=False,
    )
    importance_table.to_csv(
        MET / "permutation_feature_importance.csv",
        index=False,
    )
    robustness_table.to_csv(
        MET / "outlier_robustness_study.csv",
        index=False,
    )
    gradient_history.to_csv(
        MET / "gradient_descent_history.csv",
        index=False,
    )

    summary = {
        "series": (
            "Machine Learning and Artificial "
            "Intelligence Methods"
        ),
        "phase": 2,
        "topic": "Regression algorithms",
        "dataset": {
            "name": dataset.name,
            "sample_count": int(
                len(dataset.features)
            ),
            "input_feature_count": int(
                dataset.features.shape[1]
            ),
            "target": dataset.target.name,
            "missing_value_count": int(
                dataset.features.isna().sum().sum()
            ),
        },
        "selected_model_test_metrics": test_summary,
        "polynomial_complexity_summary": (
            polynomial_summary
        ),
        "cross_validation_mean": {
            column: float(
                cross_validation_table[column].mean()
            )
            for column in cross_validation_table.columns
            if column != "fold"
        },
        "residual_diagnostics": diagnostics,
        "algorithm_comparison": (
            algorithm_table.to_dict(
                orient="records"
            )
        ),
        "outlier_robustness": (
            robustness_table.to_dict(
                orient="records"
            )
        ),
        "important_notes": [
            (
                "Linear regression models a continuous target "
                "as a weighted sum of features."
            ),
            (
                "Polynomial features can represent nonlinear "
                "relationships while remaining linear in the "
                "learned coefficients."
            ),
            (
                "Ridge uses L2 regularization to shrink "
                "coefficients without usually making them zero."
            ),
            (
                "Lasso uses L1 regularization and can set some "
                "coefficients exactly to zero."
            ),
            (
                "Elastic Net combines L1 and L2 regularization."
            ),
            (
                "Huber regression reduces the influence of large "
                "residuals and is useful when outliers exist."
            ),
            (
                "RMSE penalizes large errors more strongly than "
                "MAE, while R2 measures improvement relative to "
                "predicting the target mean."
            ),
            (
                "Residual plots are required because one summary "
                "metric cannot reveal nonlinearity, "
                "heteroscedasticity, bias, or outliers."
            ),
            (
                "The final test set must remain separate from "
                "model and hyperparameter selection."
            ),
        ],
    }

    (MET / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    if test_summary["r2"] < 0.78:
        raise RuntimeError(
            "Selected regression model R2 is too low"
        )
    if test_summary["rmse"] > 45.0:
        raise RuntimeError(
            "Selected regression model RMSE is too high"
        )
    if polynomial_summary["best_degree"] not in {
        2,
        3,
        5,
    }:
        raise RuntimeError(
            "Polynomial complexity demonstration failed"
        )


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    ANI.mkdir(parents=True, exist_ok=True)
    MET.mkdir(parents=True, exist_ok=True)

    dataset = robot_energy_dataset()
    one_dimensional = (
        one_dimensional_power_dataset()
    )

    save_regression_concept_figure(
        one_dimensional
    )
    (
        polynomial_table,
        polynomial_summary,
    ) = polynomial_complexity_study(
        one_dimensional
    )
    (
        algorithm_table,
        test_summary,
        selected_model,
        prediction_table,
    ) = compare_regression_algorithms(
        dataset
    )
    regularization_table = (
        regularization_path_study(dataset)
    )
    cross_validation_table = (
        cross_validation_study(dataset)
    )
    diagnostics = residual_diagnostics(
        prediction_table
    )
    importance_table = feature_importance_study(
        selected_model,
        dataset,
    )
    robustness_table = outlier_robustness_study(
        dataset
    )
    gradient_history = gradient_descent_animation(
        one_dimensional
    )
    save_gradient_descent_loss(
        gradient_history
    )

    save_results(
        dataset,
        polynomial_table,
        polynomial_summary,
        algorithm_table,
        test_summary,
        prediction_table,
        regularization_table,
        cross_validation_table,
        diagnostics,
        importance_table,
        robustness_table,
        gradient_history,
    )

    print(
        "Regression algorithms project completed successfully."
    )


if __name__ == "__main__":
    main()
