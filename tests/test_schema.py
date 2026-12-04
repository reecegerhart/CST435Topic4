"""Request-schema tests for the prediction and training endpoints."""
from __future__ import annotations


def test_predict_rejects_missing_run_id(client, good_window):
    assert client.post("/predict", json={"window": good_window}).status_code == 422


def test_predict_rejects_wrong_run_id_type(client, good_window):
    assert client.post("/predict", json={"run_id": "abc", "window": good_window}).status_code == 422


def test_predict_rejects_run_id_zero(client, good_window):
    assert client.post("/predict", json={"run_id": 0, "window": good_window}).status_code == 422


def test_train_rejects_unknown_model_type(client):
    assert client.post("/train", json={"model_type": "transformer"}).status_code == 422


def test_train_rejects_out_of_range_hyperparameters(client):
    assert client.post("/train", json={"model_type": "lstm", "epochs": 0}).status_code == 422
    assert client.post("/train", json={"model_type": "lstm", "lr": -1}).status_code == 422
