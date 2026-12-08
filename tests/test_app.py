from fastapi.testclient import TestClient

from semantic_cache_gateway.main import app


def test_app_starts_and_answers():
    assert TestClient(app).get("/").status_code == 200
