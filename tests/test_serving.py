"""FastAPI serving tests: validate works model-free; generate 503s politely."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from sqlpilot.serving.app import create_app


@pytest.fixture()
def client():
    return TestClient(create_app())


def test_health_without_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is False


def test_validate_readonly_and_schema(client):
    response = client.post(
        "/validate",
        json={
            "sql": "SELECT nickname FROM users",
            "schema": {"users": ["user_id", "name", "country"]},
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["parses"] and body["readonly"]
    assert body["schema_ok"] is False
    assert body["hallucinated_columns"] == ["nickname"]


def test_validate_blocks_destructive(client):
    response = client.post("/validate", json={"sql": "DROP TABLE users"})
    body = response.json()
    assert body["parses"] and not body["readonly"]


def test_generate_without_model_is_503(client):
    response = client.post(
        "/generate", json={"question": "How many users?", "ddl": "CREATE TABLE users (id INT);"}
    )
    assert response.status_code == 503
