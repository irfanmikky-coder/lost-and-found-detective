"""Text-only seeded demo records for instant offline reviewer exploration."""

from datetime import datetime, timedelta, timezone

from app.agents.orchestrator import AgentOrchestrator
from app.db import RecordRepository
from app.models import GeoLocation, ReportCreate, ReportType


async def seed_demo_data(repo: RecordRepository, orchestrator: AgentOrchestrator) -> None:
    """Populate sample lost & found reports if the repository is currently empty."""
    existing = await repo.list_reports()
    if existing:
        return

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
        await orchestrator.submit_report(payload)

