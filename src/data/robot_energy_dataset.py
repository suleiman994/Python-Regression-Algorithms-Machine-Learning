"""Synthetic robot-energy regression datasets."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RegressionDataset:
    features: pd.DataFrame
    target: pd.Series
    name: str
    true_signal: np.ndarray | None = None


def robot_energy_dataset(
    sample_count: int = 1800,
    random_state: int = 42,
) -> RegressionDataset:
    rng = np.random.default_rng(random_state)

    payload_kg = rng.uniform(0.0, 8.0, sample_count)
    speed_mps = rng.uniform(0.1, 1.8, sample_count)
    acceleration_mps2 = rng.normal(0.0, 0.8, sample_count)
    slope_deg = rng.uniform(-8.0, 12.0, sample_count)
    battery_temperature_c = rng.normal(31.0, 6.0, sample_count)
    wheel_slip_ratio = np.clip(
        rng.beta(2.0, 10.0, sample_count),
        0.0,
        0.55,
    )
    distance_m = rng.uniform(4.0, 45.0, sample_count)
    surface = rng.choice(
        ["smooth", "rough", "carpet"],
        size=sample_count,
        p=[0.45, 0.35, 0.20],
    )
    drive_mode = rng.choice(
        ["eco", "normal", "sport"],
        size=sample_count,
        p=[0.30, 0.50, 0.20],
    )

    surface_factor = {
        "smooth": 0.0,
        "rough": 18.0,
        "carpet": 32.0,
    }
    mode_factor = {
        "eco": -12.0,
        "normal": 0.0,
        "sport": 21.0,
    }

    nonlinear_signal = (
        38.0
        + 7.5 * payload_kg
        + 19.0 * speed_mps
        + 10.5 * acceleration_mps2
        + 0.90 * slope_deg
        + 0.55 * battery_temperature_c
        + 100.0 * wheel_slip_ratio
        + 1.15 * distance_m
        + 9.5 * speed_mps**2
        + 2.2 * payload_kg * speed_mps
        + np.array([surface_factor[value] for value in surface])
        + np.array([mode_factor[value] for value in drive_mode])
    )

    heteroscedastic_noise = rng.normal(
        0.0,
        6.0 + 4.0 * speed_mps + 5.0 * wheel_slip_ratio,
        sample_count,
    )
    target = nonlinear_signal + heteroscedastic_noise

    frame = pd.DataFrame({
        "payload_kg": payload_kg,
        "speed_mps": speed_mps,
        "acceleration_mps2": acceleration_mps2,
        "slope_deg": slope_deg,
        "battery_temperature_c": battery_temperature_c,
        "wheel_slip_ratio": wheel_slip_ratio,
        "distance_m": distance_m,
        "surface": surface,
        "drive_mode": drive_mode,
    })

    for column in [
        "payload_kg",
        "speed_mps",
        "battery_temperature_c",
        "wheel_slip_ratio",
    ]:
        missing = rng.random(sample_count) < 0.035
        frame.loc[missing, column] = np.nan

    outlier_indices = rng.choice(
        sample_count,
        size=max(12, sample_count // 70),
        replace=False,
    )
    target[outlier_indices] += rng.normal(
        0.0,
        110.0,
        len(outlier_indices),
    )

    return RegressionDataset(
        features=frame,
        target=pd.Series(target, name="energy_consumption_wh"),
        name="Mobile Robot Energy Consumption",
        true_signal=nonlinear_signal,
    )


def one_dimensional_power_dataset(
    sample_count: int = 160,
    random_state: int = 7,
) -> RegressionDataset:
    rng = np.random.default_rng(random_state)
    speed = np.linspace(0.0, 2.2, sample_count)
    true_power = 35.0 + 22.0 * speed + 14.0 * speed**2
    measured_power = true_power + rng.normal(0.0, 5.5, sample_count)

    return RegressionDataset(
        features=pd.DataFrame({"speed_mps": speed}),
        target=pd.Series(measured_power, name="power_w"),
        name="Speed-to-Power Regression",
        true_signal=true_power,
    )
