"""End-to-end orchestrator workflow tests (Intake -> Match -> Verify -> Handover -> Recover)."""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.agents.intake_agent import IntakeAgent
from app.agents.matcher_agent import MatcherAgent
from app.agents.notifier_agent import NotifierAgent
from app.agents.orchestrator import AgentOrchestrator, WorkflowStateError
from app.agents.verifier_agent import VerifierAgent
from app.db import InMemoryMediaStorage, InMemoryRepository
from app.models import (
    GeoLocation,
    HandoverRequest,
    ItemStatus,
    ReportCreate,
    ReportType,
    VerificationAnswerItem,
    VerificationSubmission,
)
from tests.test_agents import FakeGeminiService


def _build_orchestrator() -> tuple[AgentOrchestrator, InMemoryRepository]:
    repo = InMemoryRepository()
    media = InMemoryMediaStorage()
    gemini = FakeGeminiService(similarity=0.92)
    orch = AgentOrchestrator(
        repo=repo,
        media=media,
        intake_agent=IntakeAgent(repo=repo, gemini=gemini),
        matcher_agent=MatcherAgent(
            repo=repo, gemini=gemini, match_threshold=0.55, match_window_days=30
        ),
        verifier_agent=VerifierAgent(gemini=gemini),
        notifier_agent=NotifierAgent(repo=repo, enable_email=False),
    )
    return orch, repo


def test_full_autonomous_recovery_lifecycle() -> None:
    """Verify full agentic workflow from report submission to recovery."""
    orch, repo = _build_orchestrator()
    now = datetime.now(timezone.utc)

    found_payload = ReportCreate(
        report_type=ReportType.FOUND,
        title="Found Brown Bellroy Wallet",
        description="Found brown leather wallet near Civic Center with transit card 4421.",
        location=GeoLocation(latitude=37.779, longitude=-122.419, label="Civic Center"),
        occurred_at=now - timedelta(hours=2),
        reporter_name="Bob",
        reporter_contact="bob@example.com",
    )
    lost_payload = ReportCreate(
        report_type=ReportType.LOST,
        title="Lost Brown Bellroy Wallet",
        description="Lost my brown Bellroy wallet near Civic Center.",
        location=GeoLocation(latitude=37.7792, longitude=-122.4191, label="Civic Center"),
        occurred_at=now - timedelta(hours=1),
        reporter_name="Alice",
        reporter_contact="alice@example.com",
    )

    async def exercise() -> None:
        found_out = await orch.submit_report(found_payload)
        assert found_out.report.status == ItemStatus.REPORTED
        assert len(found_out.matches) == 0

        lost_out = await orch.submit_report(lost_payload)
        assert lost_out.report.status == ItemStatus.VERIFICATION_PENDING
        assert len(lost_out.matches) == 1
        assert len(lost_out.challenges) == 1

        match = lost_out.matches[0]
        challenge = lost_out.challenges[0]

        # Handover before verification must fail
        with pytest.raises(WorkflowStateError):
            await orch.arrange_handover(
                match.id, HandoverRequest(meeting_place="Police Desk")
            )

        # Submit passing verification answers
        submission = VerificationSubmission(
            answers=[
                VerificationAnswerItem(
                    question_id=challenge.questions[0].id,
                    answer="Transit card ending 4421",
                ),
                VerificationAnswerItem(
                    question_id=challenge.questions[1].id,
                    answer="Blue library sticker",
                ),
            ]
        )
        ver_result = await orch.submit_verification(challenge.id, submission)
        assert ver_result.verdict == "verified"

        await orch.arrange_handover(
            match.id,
            HandoverRequest(
                meeting_place="Civic Center Information Desk",
                notes="Today at 5 PM",
            ),
        )
        await orch.mark_recovered(match.id)

        final_lost = await repo.get_report(lost_out.report.id)
        final_found = await repo.get_report(found_out.report.id)
        assert final_lost is not None and final_lost.status == ItemStatus.RECOVERED
        assert final_found is not None and final_found.status == ItemStatus.RECOVERED

        traces = await repo.list_traces(lost_out.report.id)
        agent_names = [t.agent_name for t in traces]
        assert "Orchestrator" in agent_names
        assert "IntakeAgent" in agent_names
        assert "MatcherAgent" in agent_names
        assert "VerifierAgent" in agent_names
        assert "NotifierAgent" in agent_names

        notifications = await repo.list_notifications(lost_out.report.id)
        assert len(notifications) >= 4

    asyncio.run(exercise())

