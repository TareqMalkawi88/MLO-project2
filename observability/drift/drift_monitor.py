
import csv
import math
from bisect import bisect_right
from collections import deque
from pathlib import Path

from prometheus_client import Gauge, REGISTRY, generate_latest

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

REFERENCE_PATH = Path(__file__).resolve().parent / "reference.csv"
WINDOW_SIZE = 200
MIN_SAMPLES = 100
PSI_THRESHOLD = 0.2
EPSILON = 1e-6

FEATURE_PSI = Gauge(
    "model_feature_psi",
    "Population Stability Index for each input feature",
    ["feature"],
)

FEATURE_DRIFT = Gauge(
    "model_feature_drift_detected",
    "Whether feature drift exceeds the PSI threshold",
    ["feature"],
)

DRIFT_SAMPLES = Gauge(
    "model_drift_samples",
    "Number of recent prediction samples used for drift monitoring",
)

samples = deque(maxlen=WINDOW_SIZE)
reference = {}


def load_reference():
    data = {feature: [] for feature in FEATURES}

    with open(REFERENCE_PATH, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for row in reader:
            for feature in FEATURES:
                data[feature].append(float(row[feature]))

    return data


reference = load_reference()


def calculate_psi(reference_values, current_values):
    sorted_reference = sorted(reference_values)
    sample_size = len(sorted_reference)

    # Decile boundaries from the training reference data.
    boundaries = [
        sorted_reference[min(int(sample_size * i / 10), sample_size - 1)]
        for i in range(1, 10)
    ]

    reference_counts = [0] * 10
    current_counts = [0] * 10

    for value in reference_values:
        index = min(bisect_right(boundaries, value), 9)
        reference_counts[index] += 1

    for value in current_values:
        index = min(bisect_right(boundaries, value), 9)
        current_counts[index] += 1

    psi = 0.0

    for expected_count, actual_count in zip(
        reference_counts, current_counts
    ):
        expected = max(expected_count / len(reference_values), EPSILON)
        actual = max(actual_count / len(current_values), EPSILON)

        psi += (actual - expected) * math.log(actual / expected)

    return psi



def record_features(features):
    samples.append({
        feature: float(features[feature])
        for feature in FEATURES
    })

    DRIFT_SAMPLES.set(len(samples))

    if len(samples) < MIN_SAMPLES:
        return

    for feature in FEATURES:
        current_values = [
            sample[feature] for sample in samples
        ]

        psi = calculate_psi(
            reference[feature],
            current_values,
        )

        FEATURE_PSI.labels(feature=feature).set(psi)

        FEATURE_DRIFT.labels(feature=feature).set(
            1 if psi >= PSI_THRESHOLD else 0
        )



def get_drift_status():
    if len(samples) < MIN_SAMPLES:
        return {
            "status": "insufficient_data",
            "samples": len(samples),
            "required_samples": MIN_SAMPLES,
        }

    return {
        "status": "drift_detected" if any(
            calculate_psi(
                reference[feature],
                [sample[feature] for sample in samples],
            ) >= PSI_THRESHOLD
            for feature in FEATURES
        ) else "stable",
        "samples": len(samples),
    }
