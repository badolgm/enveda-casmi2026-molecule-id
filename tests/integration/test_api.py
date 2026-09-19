from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from platform_app.api.main import create_app


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app())


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"]


def test_list_spectra(client: TestClient) -> None:
    response = client.get("/api/v1/spectra")
    assert response.status_code == 200
    assert "casmi2026_mock_001" in response.json()


def test_get_spectrum_by_id(client: TestClient) -> None:
    response = client.get("/api/v1/spectra/casmi2026_mock_001")
    assert response.status_code == 200
    body = response.json()
    assert body["precursor_mz"] == pytest.approx(303.0499)
    assert len(body["peaks"]) == 6


def test_get_unknown_spectrum_returns_404(client: TestClient) -> None:
    response = client.get("/api/v1/spectra/does-not-exist")
    assert response.status_code == 404


def test_predict_with_inline_peaks(client: TestClient) -> None:
    payload = {
        "precursor_mz": 195.0877,
        "adduct": "[M+H]+",
        "peaks": [{"mz": 110.0713, "intensity": 210.0}, {"mz": 195.0877, "intensity": 999.0}],
        "top_k": 5,
    }
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "class1-retrieval"
    assert len(body["candidates"]) == 5
    assert body["candidates"][0]["name"] == "Caffeine"


def test_predict_rejects_unknown_strategy(client: TestClient) -> None:
    payload = {
        "precursor_mz": 195.0877,
        "strategy": "nope",
        "peaks": [{"mz": 110.0713, "intensity": 210.0}],
    }
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 422
