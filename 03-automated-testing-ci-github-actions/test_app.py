# =============================================================================
# test_app.py
# PURPOSE: Automated unit & regression test suite for the ML Serving API.
#
# 70% STARTER TESTS (Already completed):
#   ✅ test_root_endpoint
#   ✅ test_health_endpoint
#   ✅ test_predict_valid_sample
#   ✅ test_predict_deterministic_output
#   ✅ test_predict_too_few_features
#   ✅ test_predict_too_many_features
#   ✅ test_predict_non_numeric_features
#   ✅ test_predict_empty_payload
#
# 30% STUDENT TASK:
#   📝 Write tests for the new /predict/batch endpoint!
# =============================================================================

import pytest
from fastapi.testclient import TestClient

from app import app


@pytest.fixture(scope="module")
def client():
    """
    Pytest fixture providing an in-memory TestClient.
    Runs startup lifespan (loads model into RAM) without starting external servers.
    """
    with TestClient(app) as test_client:
        yield test_client


# =============================================================================
# SECTION 1 – STARTER BASELINE TESTS (Provided - 100% Done)
# =============================================================================

def test_root_endpoint(client):
    """Verify GET / returns HTTP 200 and expected metadata."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert data["version"] == "1.0.0"


def test_health_endpoint(client):
    """Verify GET /health returns HTTP 200 and confirms the ML model is loaded."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["thread_pool_size"] > 0


def test_predict_valid_sample(client):
    """Verify POST /predict with 5 numeric floats returns a valid prediction."""
    payload = {"features": [1.2, -0.5, 3.1, 0.0, 2.7]}
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert "predicted_class" in data
    assert "probability" in data
    assert data["predicted_class"] in [0, 1]
    assert 0.0 <= data["probability"] <= 1.0


def test_predict_deterministic_output(client):
    """Verify that identical inputs yield identical predictions."""
    payload = {"features": [0.5, 1.0, -1.5, 2.0, 0.0]}
    response_1 = client.post("/predict", json=payload)
    response_2 = client.post("/predict", json=payload)

    assert response_1.status_code == 200
    assert response_2.status_code == 200
    assert response_1.json() == response_2.json()


def test_predict_too_few_features(client):
    """Verify that 3 features instead of 5 triggers schema validation error (HTTP 422)."""
    payload = {"features": [1.0, 2.0, 3.0]}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_too_many_features(client):
    """Verify that 6 features triggers HTTP 422."""
    payload = {"features": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_non_numeric_features(client):
    """Verify string features trigger HTTP 422."""
    payload = {"features": ["one", "two", "three", "four", "five"]}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_empty_payload(client):
    """Verify empty JSON object triggers HTTP 422."""
    response = client.post("/predict", json={})
    assert response.status_code == 422


# =============================================================================
# SECTION 2 – 📝 STUDENT TASK 2: TESTS FOR BATCH INFERENCE ENDPOINT
# =============================================================================

def test_predict_batch_success(client):
    """
    TODO [STUDENT TASK 2.1]:
    Goal: Test that sending 3 valid samples to POST /predict/batch succeeds.
    Verify:
      1. response.status_code is 200
      2. data["total_samples"] equals 3
      3. len(data["predictions"]) equals 3
      4. Each item in predictions has 'predicted_class' in [0, 1] and 0 <= probability <= 1.0
    """
    payload = {
        "instances": [
            [1.2, -0.5, 3.1, 0.0, 2.7],
            [0.0, 1.5, -2.1, 0.4, 1.0],
            [-1.1, 0.2, 0.8, -0.5, 2.0]
        ]
    }
    response = client.post("/predict/batch", json=payload)

    # Assertions to verify correct batch response
    assert response.status_code == 200
    data = response.json()
    assert data["total_samples"] == 3
    assert len(data["predictions"]) == 3
    for pred in data["predictions"]:
        assert pred["predicted_class"] in [0, 1]
        assert 0.0 <= pred["probability"] <= 1.0


def test_predict_batch_invalid_dimension_in_sample(client):
    """
    TODO [STUDENT TASK 2.2]:
    Goal: Test that if any sample in the batch has fewer or more than 5 features,
    the endpoint cleanly returns HTTP 400 Bad Request with an informative error.
    """
    payload = {
        "instances": [
            [1.2, -0.5, 3.1, 0.0, 2.7],
            [0.5, 1.0, 2.0]  # Invalid: only 3 features!
        ]
    }
    response = client.post("/predict/batch", json=payload)

    assert response.status_code == 400
    data = response.json()
    assert "detail" in data
    assert "expected 5" in data["detail"].lower()


def test_predict_batch_empty_instances_fails(client):
    """
    TODO [STUDENT TASK 2.3]:
    Goal: Test that sending an empty batch {"instances": []} triggers HTTP 422
    due to min_length=1 in the Pydantic schema.
    """
    payload = {"instances": []}
    response = client.post("/predict/batch", json=payload)

    # Pydantic rejects min_length violations with HTTP 422 Unprocessable Entity
    assert response.status_code == 422
