"""Tests for the /health endpoint and security headers."""

from fastapi.testclient import TestClient

from app.main import create_app


def test_health_endpoint_returns_ok() -> None:
    """Verify /health returns 200 and expected status payload."""
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["storage_backend"] in {"memory", "gcp"}
    assert "gemini_model" in payload


def test_security_headers_present() -> None:
    """Verify HTTP security headers are attached to responses."""
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "Content-Security-Policy" in response.headers

