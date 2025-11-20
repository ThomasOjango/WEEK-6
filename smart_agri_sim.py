"""
Smart Agriculture IoT Simulation
--------------------------------
Simulates multi-sensor data for a smart farm, trains a crop-yield model,
and prints an ASCII data-flow diagram showing how AI processes sensor data.

Requirements:
    pip install pandas scikit-learn numpy
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class Sensor:
    name: str
    unit: str
    description: str


SENSORS: List[Sensor] = [
    Sensor("soil_moisture_top", "%", "Volumetric water at 10 cm depth"),
    Sensor("soil_moisture_deep", "%", "Volumetric water at 40 cm depth"),
    Sensor("soil_temperature", "°C", "Soil temperature at root zone"),
    Sensor("air_temperature", "°C", "Ambient canopy temperature"),
    Sensor("humidity", "%", "Relative humidity near canopy"),
    Sensor("par_light", "µmol/m²s", "Photosynthetically active radiation"),
    Sensor("co2", "ppm", "CO₂ concentration in greenhouse tunnel"),
    Sensor("leaf_wetness", "index", "Leaf surface wetness proxy"),
    Sensor("wind_speed", "m/s", "Surface wind for evapotranspiration"),
    Sensor("rainfall", "mm", "Daily rainfall accumulation"),
    Sensor("soil_ph", "pH", "Nutrient availability proxy"),
]


def simulate_sensor_readings(days: int = 90, samples_per_day: int = 4) -> pd.DataFrame:
    """Generate synthetic sensor readings plus a pseudo crop-yield target."""
    rng = np.random.default_rng(seed=42)
    timestamps = pd.date_range("2025-03-01", periods=days * samples_per_day, freq=f"{24 // samples_per_day}H")

    def seasonal_wave(amplitude: float, noise: float) -> np.ndarray:
        base = np.sin(np.linspace(0, 3 * np.pi, len(timestamps))) * amplitude
        return base + rng.normal(0, noise, len(timestamps))

    data = pd.DataFrame(index=timestamps)
    data["soil_moisture_top"] = 35 + seasonal_wave(5, 2)
    data["soil_moisture_deep"] = 40 + seasonal_wave(3, 1.5)
    data["soil_temperature"] = 18 + seasonal_wave(7, 1.0)
    data["air_temperature"] = 20 + seasonal_wave(8, 1.5)
    data["humidity"] = 60 + seasonal_wave(10, 3)
    data["par_light"] = 600 + seasonal_wave(150, 25)
    data["co2"] = 420 + seasonal_wave(40, 10)
    data["leaf_wetness"] = 5 + seasonal_wave(1, 0.5)
    data["wind_speed"] = 2 + seasonal_wave(1, 0.3)
    data["rainfall"] = rng.choice([0, 0, 0, 5, 10, 20], size=len(timestamps))
    data["soil_ph"] = 6.5 + seasonal_wave(0.2, 0.05)

    # Aggregate to daily values expected by agronomists
    daily = data.resample("1D").mean()
    daily["rainfall"] = data["rainfall"].resample("1D").sum()

    # Synthetic yield (kg/ha) influenced by soil moisture, PAR, and temperature balance
    target = (
        0.4 * daily["soil_moisture_top"]
        + 0.3 * daily["soil_moisture_deep"]
        + 0.2 * (daily["par_light"] / 100)
        + 0.1 * (25 - np.abs(daily["air_temperature"] - 25))
        - 0.05 * daily["wind_speed"]
        + rng.normal(0, 5, len(daily))
    )
    daily["yield_kg_per_ha"] = target.clip(lower=50)
    daily.reset_index(inplace=True)
    daily.rename(columns={"index": "date"}, inplace=True)
    return daily


def train_yield_model(df: pd.DataFrame) -> Tuple[Pipeline, Dict[str, float]]:
    """Train a gradient boosting model and return metrics."""
    feature_cols = [s.name for s in SENSORS]
    target_col = "yield_kg_per_ha"

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)

    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    preprocessor = ColumnTransformer(transformers=[("num", numeric_transformer, feature_cols)])

    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("gbr", GradientBoostingRegressor(random_state=7, n_estimators=150, learning_rate=0.05, max_depth=3)),
        ]
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds)),
    }
    return model, metrics


def render_data_flow_diagram() -> str:
    """Return an ASCII sketch of the AI/IoT data flow."""
    return r"""
    +---------------------+        LoRaWAN        +-----------------------+
    | Field Sensors       |---------------------->| Edge Gateway (Jetson) |
    | (moisture, temp,    |                       | - cleansing/feature    |
    |  NDVI, CO2, etc.)   |<----------------------+ |   engineering        |
    +---------------------+   Actuator commands   | - yield model infer   |
                                                  +----------+------------+
                                                             |
                                                             | Secure sync
                                                             v
                                                  +-----------------------+
                                                  |   Cloud Platform      |
                                                  | - storage/dashboard   |
                                                  | - model retraining    |
                                                  +----------+------------+
                                                             |
                                                Updated model weights
                                                             |
                                                  +----------v------------+
                                                  |  Edge Deployment      |
                                                  |  (over-the-air OTA)   |
                                                  +-----------------------+
    """


def pretty_print_sensors() -> None:
    print("Smart Agriculture Sensor Suite:")
    for sensor in SENSORS:
        print(f" - {sensor.name} ({sensor.unit}): {sensor.description}")
    print()


def main() -> None:
    pretty_print_sensors()
    data = simulate_sensor_readings()
    print(f"Generated dataset shape: {data.shape}")
    model, metrics = train_yield_model(data)
    print("Model trained: GradientBoostingRegressor (scikit-learn)")
    print(f"Evaluation metrics -> MAE: {metrics['mae']:.2f}, R²: {metrics['r2']:.3f}")
    print(render_data_flow_diagram())


if __name__ == "__main__":
    main()

