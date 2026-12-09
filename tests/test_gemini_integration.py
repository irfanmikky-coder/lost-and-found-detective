"""Separate live Google Gemini API integration tests.

These tests make real Gemini API calls ONLY when targeted explicitly (or when
RUN_LIVE_GEMINI=1) AND GEMINI_API_KEY is configured. Ordinary offline unit test
runs (`pytest -q`) skip the live network calls cleanly.
"""

import asyncio
import os
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.agents.intake_agent import IntakeAgent
from app.agents.matcher_agent import MatcherAgent
from app.agents.notifier_agent import NotifierAgent
from app.agents.orchestrator import AgentOrchestrator
from app.agents.verifier_agent import VerifierAgent
from app.config import Settings
from app.db import InMemoryMediaStorage, InMemoryRepository
from app.models import GeoLocation, IntakeAttributes, ReportCreate, ReportType
from app.services.gemini_client import (
    GeminiAuthError,
    GeminiClient,
    GeminiConnectivityError,
    GeminiModelNotFoundError,
    GeminiQuotaError,
    GeminiResponseError,
    GeminiServiceError,
)


def _load_fresh_settings() -> Settings:
    return Settings()


@pytest.fixture
def live_gemini_model(request: pytest.FixtureRequest) -> str:
    """Gate live API calls on explicit invocation and configured GEMINI_API_KEY."""
    explicitly_targeted = (
        any("test_gemini_integration" in str(arg) for arg in request.config.args)
        or os.getenv("RUN_LIVE_GEMINI", "").strip() == "1"
    )
    if not explicitly_targeted:
        pytest.skip(
            "Skipping live Gemini API call during offline unit test run; "
            "run tests/test_gemini_integration.py directly to execute."
        )

    settings = _load_fresh_settings()
    if not settings.gemini_api_key.strip():
        pytest.skip("GEMINI_API_KEY is not configured; skipping live Gemini test.")
    return settings.gemini_model


def _assert_safe_error(exc: Exception, secret: str) -> None:
    """Verify no secret material appears in exception text."""
    if secret:
        assert secret not in str(exc), "Secret value leaked into error message."


def test_live_gemini_client_responds_with_configured_model(
    live_gemini_model: str,
) -> None:
    """Make a minimal real Gemini API request and verify structured response."""
    settings = _load_fresh_settings()
    client = GeminiClient(
        api_key=settings.gemini_api_key,
        model_name=live_gemini_model,
    )
    assert client.is_live is True

    try:
        attrs = asyncio.run(
            client.analyze_item(
                title="Blue Hydro Flask Bottle",
                description=(
                    "Insulated 32oz navy blue Hydro Flask water bottle with a small "
                    "dent near the bottom rim and a compass sticker under the cap."
                ),
            )
        )
    except GeminiAuthError as exc:
        _assert_safe_error(exc, settings.gemini_api_key)
        pytest.fail(f"Authentication error (GeminiAuthError): {exc}")
    except GeminiQuotaError as exc:
        _assert_safe_error(exc, settings.gemini_api_key)
        pytest.fail(f"Quota/rate-limit error (GeminiQuotaError): {exc}")
    except GeminiModelNotFoundError as exc:
        _assert_safe_error(exc, settings.gemini_api_key)
        pytest.fail(f"Model not found error (GeminiModelNotFoundError): {exc}")
    except GeminiConnectivityError as exc:
        _assert_safe_error(exc, settings.gemini_api_key)
        pytest.fail(f"Network/connectivity error (GeminiConnectivityError): {exc}")
    except GeminiResponseError as exc:
        _assert_safe_error(exc, settings.gemini_api_key)
        pytest.fail(f"Invalid/empty Gemini response (GeminiResponseError): {exc}")
    except GeminiServiceError as exc:
        _assert_safe_error(exc, settings.gemini_api_key)
        pytest.fail(f"Unexpected Gemini service error: {exc}")

    assert isinstance(attrs, IntakeAttributes)
    assert attrs.category.strip() != ""
    assert attrs.colour.strip() != ""
    assert attrs.summary.strip() != ""
    assert 0.0 <= attrs.confidence <= 1.0


def test_live_intake_agent_and_orchestrator_report_live_mode(
    live_gemini_model: str,
) -> None:
    """Confirm IntakeAgent invokes live Gemini and traces live_gemini mode."""
    settings = _load_fresh_settings()
    repo = InMemoryRepository()
    media = InMemoryMediaStorage()
    client = GeminiClient(
        api_key=settings.gemini_api_key,
        model_name=live_gemini_model,
    )
    intake = IntakeAgent(repo=repo, gemini=client)
    orchestrator = AgentOrchestrator(
        repo=repo,
        media=media,
        intake_agent=intake,
        matcher_agent=MatcherAgent(repo=repo, gemini=client),
        verifier_agent=VerifierAgent(gemini=client),
        notifier_agent=NotifierAgent(repo=repo, enable_email=False),
    )

    payload = ReportCreate(
        report_type=ReportType.FOUND,
        title="Found Silver Keychain",
        description=(
            "Found a silver keyring with two brass house keys and a green "
            "gym tag with locker number 19 scratched on the back."
        ),
        location=GeoLocation(
            latitude=37.8720, longitude=-122.2586, label="Main Library"
        ),
        occurred_at=datetime.now(timezone.utc),
        reporter_name="Taylor",
        reporter_contact="taylor@example.com",
    )

    try:
        outcome = asyncio.run(orchestrator.submit_report(payload))
        # Second identical analyze call should hit cache without calling Gemini again
        cached_attrs, cache_hit = asyncio.run(
            intake.analyze(title=payload.title, description=payload.description)
        )
    except GeminiServiceError as exc:
        _assert_safe_error(exc, settings.gemini_api_key)
        pytest.fail(f"Live IntakeAgent/Orchestrator call failed ({type(exc).__name__}): {exc}")

    assert outcome.ai_mode == "live_gemini"
    assert outcome.report.intake is not None
    assert cache_hit is True
    assert cached_attrs == outcome.report.intake

    traces = asyncio.run(repo.list_traces(outcome.report.id))
    intake_traces = [t for t in traces if t.agent_name == "IntakeAgent"]
    assert len(intake_traces) == 1
    assert intake_traces[0].details.get("ai_mode") == "live_gemini"
    assert "[OFFLINE FALLBACK]" not in intake_traces[0].decision


def test_offline_fallback_is_explicitly_labeled_not_live() -> None:
    """Verify offline heuristic fallback is never misreported as live Gemini AI."""
    repo = InMemoryRepository()
    media = InMemoryMediaStorage()
    offline_client = GeminiClient(api_key="", model_name="gemini-2.5-flash")
    assert offline_client.is_live is False

    intake = IntakeAgent(repo=repo, gemini=offline_client)
    assert intake.is_live is False

    orchestrator = AgentOrchestrator(
        repo=repo,
        media=media,
        intake_agent=intake,
        matcher_agent=MatcherAgent(repo=repo, gemini=offline_client),
        verifier_agent=VerifierAgent(gemini=offline_client),
        notifier_agent=NotifierAgent(repo=repo, enable_email=False),
    )

    payload = ReportCreate(
        report_type=ReportType.LOST,
        title="Lost Black Wallet",
        description="Black leather wallet lost near transit station with card inside.",
        location=GeoLocation(
            latitude=37.8701, longitude=-122.2680, label="Transit Hub"
        ),
        occurred_at=datetime.now(timezone.utc),
        reporter_name="Sam",
        reporter_contact="sam@example.com",
    )

    outcome = asyncio.run(orchestrator.submit_report(payload))
    assert outcome.ai_mode == "offline_fallback"

    traces = asyncio.run(repo.list_traces(outcome.report.id))
    intake_traces = [t for t in traces if t.agent_name == "IntakeAgent"]
    assert len(intake_traces) == 1
    assert intake_traces[0].details.get("ai_mode") == "offline_fallback"
    assert intake_traces[0].decision.startswith("[OFFLINE FALLBACK]")


def test_gemini_error_categories_are_handled_safely_without_leaking_key() -> None:
    """Verify auth, quota, model-not-found, connectivity, and invalid JSON errors."""
    from google.genai import errors as genai_errors

    dummy_secret = "AI" + "za" + "DummySecretValue" + "ShouldNeverAppear" + "12345"

    def _client_with_side_effect(side_effect: object) -> GeminiClient:
        c = GeminiClient(api_key=dummy_secret, model_name="gemini-2.5-flash")
        mock_gen = AsyncMock(side_effect=side_effect)
        c._client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=mock_gen))
        )
        return c

    cases: list[tuple[object, type[GeminiServiceError]]] = [
        (genai_errors.APIError(401, {"error": {"message": dummy_secret}}), GeminiAuthError),
        (genai_errors.APIError(429, {"error": {"message": "rate limit"}}), GeminiQuotaError),
        (genai_errors.APIError(404, {"error": {"message": "not found"}}), GeminiModelNotFoundError),
        (TimeoutError(f"timed out with {dummy_secret}"), GeminiConnectivityError),
        (SimpleNamespace(text="not-valid-json"), GeminiResponseError),
    ]

    for effect, expected_cls in cases:
        if isinstance(effect, SimpleNamespace):
            c = GeminiClient(api_key=dummy_secret, model_name="gemini-2.5-flash")
            c._client = SimpleNamespace(
                aio=SimpleNamespace(
                    models=SimpleNamespace(
                        generate_content=AsyncMock(return_value=effect)
                    )
                )
            )
        else:
            c = _client_with_side_effect(effect)

        with pytest.raises(expected_cls) as exc_info:
            asyncio.run(c.analyze_item("Test Item", "Test item description"))
        assert dummy_secret not in str(exc_info.value)
