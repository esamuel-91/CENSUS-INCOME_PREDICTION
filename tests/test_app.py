import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_homepage(client):
    response = client.get("/")
    assert response.status_code == 200


def test_prediction_form(client):
    response = client.get("/predict")
    assert response.status_code == 200


def test_prediction_endpoint(client):
    test_data = {
        "age": "39",
        "capital-gain": "2174",
        "capital-loss": "0",
        "workclass": "Private",
        "education": "Bachelors",
        "marital-status": "Married-civ-spouse",
        "occupation": "Prof-specialty",
        "hours-per-week": "40",
        "sex": "Male",
        "relationship": "Husband",
        "race": "White",
    }
    response = client.post("/predict", data=test_data)
    assert response.status_code == 200
    assert b"50K" in response.data


def test_invalid_input_handling(client):
    bad_data = {"age": "not-a-number"}
    response = client.post("/predict", data=bad_data)
    assert response.status_code >= 400
