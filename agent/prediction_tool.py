
import os

import requests

from observability.telemetry import track_operation
from observability.drift.drift_monitor import record_features

PART1_API_URL = os.getenv(
    "PART1_API_URL",
    "http://127.0.0.1:8001/predict",
)

FEATURES = [
    "mean_radius",
    "mean_texture",
    "mean_perimeter",
    "mean_area",
    "mean_smoothness",
    "mean_compactness",
    "mean_concavity",
    "mean_concave_points",
    "mean_symmetry",
    "mean_fractal_dimension",
]


def predict_breast_cancer(features: dict) -> dict:
    """Call the Part 1 FastAPI prediction service."""

    if not isinstance(features, dict):
        raise ValueError("Features must be a dictionary.")

    missing = [name for name in FEATURES if name not in features]
    extra = [name for name in features if name not in FEATURES]

    if missing:
        raise ValueError(f"Missing features: {', '.join(missing)}")

    if extra:
        raise ValueError(f"Unexpected features: {', '.join(extra)}")

    payload = {}

    for name in FEATURES:
        value = features[name]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a numeric value.")

        payload[name] = float(value)

    with track_operation("part1_api.predict") as span:
        span.set_attribute("api.service", "part1_fastapi")
        span.set_attribute("api.operation", "predict")

        try:
            response = requests.post(
                PART1_API_URL,
                json=payload,
                timeout=15,
            )
            span.set_attribute("http.status_code", response.status_code)
            response.raise_for_status()
            result = response.json()

            record_features(payload)
            return result

        except requests.RequestException as exc:
            raise RuntimeError(
                "Could not reach Part 1 prediction API."
            ) from exc
