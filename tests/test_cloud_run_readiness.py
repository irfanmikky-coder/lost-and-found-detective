"""Tests for Cloud Run readiness fixes: Firestore FieldFilter, safe seeding, and HSTS."""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from google.api_core.exceptions import GoogleAPICallError

from app.config import Settings
from app.db import FirestoreRepository, InMemoryRepository, StorageBackendError
from app.main import create_app
from app.models import GeoLocation, ItemReport, ItemStatus, ReportType
from app.services.seed import seed_demo_data


class _FakeFirestoreSnap:
    def __init__(self, data: dict) -> None:
        self._data = data

    def to_dict(self) -> dict:
        return self._data


class _FakeFirestoreQuery:
    def __init__(self, docs: list[dict], raise_error: Exception | None = None) -> None:
        self._docs = docs
        self._raise_error = raise_error
        self.recorded_filters: list[object] = []

    def where(self, *, filter: object) -> "_FakeFirestoreQuery":
        self.recorded_filters.append(filter)
        return self

    def limit(self, _count: int) -> "_FakeFirestoreQuery":
        return self

    async def stream(self):
        if self._raise_error is not None:
            raise self._raise_error
        for doc in self._docs:
            yield _FakeFirestoreSnap(doc)


class _FakeFirestoreClient:
    def __init__(self, query: _FakeFirestoreQuery) -> None:
        self._query = query

    def collection(self, _name: str) -> _FakeFirestoreQuery:
        return self._query


class _FailingGeminiService:
    """Simulates a Gemini outage during startup."""

    is_live = True

    async def analyze_item(self, *args, **kwargs):
        raise AssertionError("Startup must not call live Gemini API.")

    async def score_similarity(self, *args, **kwargs):
        raise AssertionError("Startup must not call live Gemini API.")

    async def generate_verification_questions(self, *args, **kwargs):
        raise AssertionError("Startup must not call live Gemini API.")

    async def grade_verification(self, *args, **kwargs):
        raise AssertionError("Startup must not call live Gemini API.")


def test_firestore_opposite_reports_single_field_filter_and_python_window() -> None:
    """Verify Firestore uses single FieldFilter and filters window/status in Python."""
    now = datetime.now(timezone.utc)
    recent_found = ItemReport(
        id="rep_recent",
        report_type=ReportType.FOUND,
        title="Recent Found Keys",
        description="Silver keys found near library",
        location=GeoLocation(latitude=37.77, longitude=-122.41, label="Library"),
        occurred_at=now - timedelta(days=2),
        reporter_name="Bob",
        reporter_contact="bob@example.com",
        status=ItemStatus.REPORTED,
    )
    old_found = recent_found.model_copy(
        update={"id": "rep_old", "occurred_at": now - timedelta(days=45)}
    )
    recovered_found = recent_found.model_copy(
        update={"id": "rep_recovered", "status": ItemStatus.RECOVERED}
    )

    fake_query = _FakeFirestoreQuery(
        [
            recent_found.model_dump(mode="json"),
            old_found.model_dump(mode="json"),
            recovered_found.model_dump(mode="json"),
        ]
    )
    repo = FirestoreRepository(
        project_id="demo-proj", client=_FakeFirestoreClient(fake_query)
    )

    results = asyncio.run(
        repo.list_active_opposite_reports(
            report_type=ReportType.LOST,
            reference_time=now,
            window_days=30,
        )
    )

    assert len(fake_query.recorded_filters) == 1
    applied_filter = fake_query.recorded_filters[0]
    assert applied_filter.field_path == "report_type"
    assert applied_filter.op_string == "=="
    assert applied_filter.value == "found"
    assert [r.id for r in results] == ["rep_recent"]


def test_firestore_query_error_raises_storage_backend_error() -> None:
    """Verify GoogleAPICallError translates to safe StorageBackendError."""
    failing_query = _FakeFirestoreQuery(
        [], raise_error=GoogleAPICallError("firestore unavailable")
    )
    repo = FirestoreRepository(
        project_id="demo-proj", client=_FakeFirestoreClient(failing_query)
    )

    with pytest.raises(StorageBackendError):
        asyncio.run(
            repo.list_active_opposite_reports(
                report_type=ReportType.LOST,
                reference_time=datetime.now(timezone.utc),
                window_days=30,
            )
        )


def test_production_default_disables_demo_seeding_unless_explicit() -> None:
    """Verify Cloud Run default (no .env) disables SEED_DEMO_DATA unless explicitly set."""
    prod_default = Settings(_env_file=None, environment="production", gemini_api_key="")
    assert prod_default.seed_demo_data is False

    prod_explicit = Settings(
        _env_file=None, environment="production", seed_demo_data=True, gemini_api_key=""
    )
    assert prod_explicit.seed_demo_data is True


def test_startup_with_seed_false_and_seed_true_during_gemini_outage() -> None:
    """Verify startup succeeds both with SEED_DEMO_DATA=false and during Gemini outage."""
    # 1. SEED_DEMO_DATA=false
    app_no_seed = create_app(
        settings=Settings(
            storage_backend="memory", seed_demo_data=False, gemini_api_key=""
        )
    )
    with TestClient(app_no_seed) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/reports").json() == []

    # 2. SEED_DEMO_DATA=true while Gemini is unavailable/failing
    repo = InMemoryRepository()
    app_seeded = create_app(
        settings=Settings(
            storage_backend="memory", seed_demo_data=True, gemini_api_key="live-key"
        ),
        gemini_service=_FailingGeminiService(),
        repo=repo,
    )
    with TestClient(app_seeded) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        reports = client.get("/api/reports").json()
        assert len(reports) == 4

        # Verify static frontend routes & HTTPS HSTS header
        https_res = client.get("/", headers={"X-Forwarded-Proto": "https"})
        assert https_res.status_code == 200
        assert "Strict-Transport-Security" in https_res.headers
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200

    # 3. Re-running seed_demo_data on non-empty repo avoids duplicate records
    asyncio.run(seed_demo_data(repo))
    assert len(asyncio.run(repo.list_reports())) == 4
