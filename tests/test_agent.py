import pytest

from agent.agent import FEATURES, validate_features


@pytest.fixture
def valid_features():
    return {
        "mean_radius": 17.99,
        "mean_texture": 10.38,
        "mean_perimeter": 122.8,
        "mean_area": 1001.0,
        "mean_smoothness": 0.1184,
        "mean_compactness": 0.2776,
        "mean_concavity": 0.3001,
        "mean_concave_points": 0.1471,
        "mean_symmetry": 0.2419,
        "mean_fractal_dimension": 0.07871,
    }


def test_valid_features(valid_features):
    result = validate_features(valid_features)

    assert len(result) == 10
    assert result["mean_radius"] == 17.99


def test_missing_feature(valid_features):
    del valid_features["mean_fractal_dimension"]

    with pytest.raises(ValueError, match="Missing features"):
        validate_features(valid_features)


def test_unexpected_feature(valid_features):
    valid_features["age"] = 45

    with pytest.raises(ValueError, match="Unexpected features"):
        validate_features(valid_features)


def test_non_numeric_feature(valid_features):
    valid_features["mean_radius"] = "seventeen"

    with pytest.raises(ValueError, match="must be a numeric value"):
        validate_features(valid_features)


def test_nan_value(valid_features):
    valid_features["mean_radius"] = float("nan")

    with pytest.raises(ValueError, match="must be a finite number"):
        validate_features(valid_features)


def test_infinity_value(valid_features):
    valid_features["mean_radius"] = float("inf")

    with pytest.raises(ValueError, match="must be a finite number"):
        validate_features(valid_features)


def test_boolean_value(valid_features):
    valid_features["mean_radius"] = True

    with pytest.raises(ValueError, match="must be a numeric value"):
        validate_features(valid_features)


def test_exactly_ten_features(valid_features):
    assert set(valid_features.keys()) == set(FEATURES)
