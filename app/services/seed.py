"""Text-only deterministic demo records for instant offline reviewer exploration."""

from datetime import datetime, timedelta, timezone

from app.agents.intake_agent import IntakeAgent
from app.agents.matcher_agent import MatcherAgent
from app.agents.notifier_agent import NotifierAgent
from app.agents.orchestrator import AgentOrchestrator
from app.agents.verifier_agent import VerifierAgent
from app.db import InMemoryMediaStorage, RecordRepository
from app.models import GeoLocation, ReportCreate, ReportType
from app.services.gemini_client import GeminiClient


async def seed_demo_data(
    repo: RecordRepository, orchestrator: AgentOrchestrator | None = None
) -> None:
    """Populate deterministic sample reports if the repository is currently empty.

    Always uses offline heuristic reasoning so FastAPI startup never blocks on
    or fails due to external Gemini API availability.
    """
    existing = await repo.list_reports()
    if existing:
        return

    offline_gemini = GeminiClient(api_key="", model_name="offline-seed")
    if orchestrator is not None and not orchestrator._intake.is_live:
        seed_orchestrator = orchestrator
    else:
        match_threshold = (
            orchestrator._matcher.match_threshold if orchestrator else 0.55
        )
        match_window_days = (
            orchestrator._matcher.match_window_days if orchestrator else 30
        )
        seed_orchestrator = AgentOrchestrator(
            repo=repo,
            media=orchestrator._media if orchestrator else InMemoryMediaStorage(),
            intake_agent=IntakeAgent(repo=repo, gemini=offline_gemini),
            matcher_agent=MatcherAgent(
                repo=repo,
                gemini=offline_gemini,
                match_threshold=match_threshold,
                match_window_days=match_window_days,
            ),
            verifier_agent=VerifierAgent(gemini=offline_gemini),
            notifier_agent=NotifierAgent(repo=repo, enable_email=False),
        )

    now = datetime.now(timezone.utc)

    demo_reports = [
        ReportCreate(
            report_type=ReportType.FOUND,
            title="Found Navy Herschel Backpack",
            description=(
                "Found a navy blue Herschel backpack on a bench outside Main Library. "
                "Has a small scuff on the bottom corner. Inside the front pocket there "
                "is a silver stainless water bottle and a green library sticker."
            ),
            location=GeoLocation(
                latitude=37.8719,
                longitude=-122.2585,
                label="Main Library Steps",
            ),
            occurred_at=now - timedelta(hours=5),
            reporter_name="Maya Chen",
            reporter_contact="maya.chen@example.com",
        ),
        ReportCreate(
            report_type=ReportType.LOST,
            title="Lost Navy Herschel Backpack",
            description=(
                "Left my navy Herschel backpack near the Main Library steps around noon. "
                "Contains a silver water bottle and has a green sticker inside the front pocket."
            ),
            location=GeoLocation(
                latitude=37.8721,
                longitude=-122.2588,
                label="Main Library Plaza",
            ),
            occurred_at=now - timedelta(hours=6),
            reporter_name="Liam Patel",
            reporter_contact="liam.patel@example.com",
        ),
        ReportCreate(
            report_type=ReportType.FOUND,
            title="Found Apple AirPods Pro Case",
            description=(
                "Found white Apple AirPods Pro charging case at Central Transit Hub "
                "platform 2. Case has tiny initials 'S.K.' engraved near the hinge."
            ),
            location=GeoLocation(
                latitude=37.8701,
                longitude=-122.2680,
                label="Central Transit Hub Platform 2",
            ),
            occurred_at=now - timedelta(hours=3),
            reporter_name="Jordan Rivera",
            reporter_contact="jordan.r@example.com",
        ),
        ReportCreate(
            report_type=ReportType.LOST,
            title="Lost Brown Leather Fossil Wallet",
            description=(
                "Dropped my brown Fossil bifold wallet near West Gate Coffee. "
                "Has a metro transit card ending 4421 inside."
            ),
            location=GeoLocation(
                latitude=37.8685,
                longitude=-122.2652,
                label="West Gate Coffee",
            ),
            occurred_at=now - timedelta(hours=10),
            reporter_name="Noah Kim",
            reporter_contact="noah.kim@example.com",
        ),
    ]

    for payload in demo_reports:
        await seed_orchestrator.submit_report(payload)
