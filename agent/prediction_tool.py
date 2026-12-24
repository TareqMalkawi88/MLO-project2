import requests

PART1_API_URL = "http://127.0.0.1:8000/predict"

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

    try:
        response = requests.post(
            PART1_API_URL,
            json=payload,
            timeout=15,
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not reach Part 1 prediction API: {exc}"
        ) from exc
