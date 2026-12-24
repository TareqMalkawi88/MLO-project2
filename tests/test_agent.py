import pytest
import requests

from unittest.mock import Mock

from agent.agent import (
    FEATURES,
    validate_features,
    verify_tool_arguments,
)

from agent.prediction_tool import predict_breast_cancer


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


# -------------------------
# Feature Validation Tests
# -------------------------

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


# -------------------------
# Tool Argument Tests
# -------------------------

def test_valid_tool_arguments(valid_features):
    validated = validate_features(valid_features)

    tool_arguments = {
        feature: {"type": "number"}
        for feature in FEATURES
    }

    result = verify_tool_arguments(
        tool_arguments,
        validated
    )

    assert result == validated


def test_tool_arguments_missing_feature(valid_features):
    validated = validate_features(valid_features)

    tool_arguments = {
        feature: {"type": "number"}
        for feature in FEATURES
        if feature != "mean_radius"
    }

    with pytest.raises(ValueError, match="missing or unexpected"):
        verify_tool_arguments(tool_arguments, validated)


def test_tool_arguments_extra_feature(valid_features):
    validated = validate_features(valid_features)

    tool_arguments = {
        feature: {"type": "number"}
        for feature in FEATURES
    }

    tool_arguments["age"] = {"type": "number"}

    with pytest.raises(ValueError, match="missing or unexpected"):
        verify_tool_arguments(tool_arguments, validated)


def test_tool_arguments_not_dictionary(valid_features):
    validated = validate_features(valid_features)

    with pytest.raises(ValueError, match="must be a dictionary"):
        verify_tool_arguments([], validated)


def test_original_user_values_are_preserved(valid_features):
    validated = validate_features(valid_features)

    tool_arguments = {
        feature: "incorrect"
        for feature in FEATURES
    }

    result = verify_tool_arguments(
        tool_arguments,
        validated
    )

    assert result == validated
    assert result["mean_radius"] == 17.99
    assert result["mean_area"] == 1001.0


# -------------------------
# Part 1 API Tool Tests
# -------------------------

def test_prediction_tool_success(valid_features, monkeypatch):
    expected_result = {
        "prediction": 0,
        "class_name": "malignant",
        "probabilities": {
            "malignant": 0.9996,
            "benign": 0.0004,
        },
    }

    mock_response = Mock()
    mock_response.json.return_value = expected_result
    mock_response.raise_for_status.return_value = None

    def mock_post(*args, **kwargs):
        return mock_response

    monkeypatch.setattr(
        "agent.prediction_tool.requests.post",
        mock_post
    )

    result = predict_breast_cancer(valid_features)

    assert result == expected_result


def test_prediction_tool_connection_error(valid_features, monkeypatch):
    def mock_post(*args, **kwargs):
        raise requests.ConnectionError("Connection refused")

    monkeypatch.setattr(
        "agent.prediction_tool.requests.post",
        mock_post
    )

    with pytest.raises(
        RuntimeError,
        match="Could not reach Part 1 prediction API"
    ):
        predict_breast_cancer(valid_features)


def test_prediction_tool_timeout(valid_features, monkeypatch):
    def mock_post(*args, **kwargs):
        raise requests.Timeout("Request timed out")

    monkeypatch.setattr(
        "agent.prediction_tool.requests.post",
        mock_post
    )

    with pytest.raises(
        RuntimeError,
        match="Could not reach Part 1 prediction API"
    ):
        predict_breast_cancer(valid_features)
