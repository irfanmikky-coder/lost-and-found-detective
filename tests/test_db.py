"""Unit tests for the storage layer (InMemory fallback and factory)."""

import asyncio
from datetime import datetime, timedelta, timezone

from app.config import Settings
from app.db import InMemoryMediaStorage, InMemoryRepository, create_storage
from app.models import (
    AgentTraceEntry,
    GeoLocation,
    IntakeAttributes,
    ItemReport,
    ItemStatus,
    Notification,
    ReportType,
)


def test_create_storage_defaults_to_memory() -> None:
    """Verify memory storage backend initializes cleanly without GCP credentials."""
    settings = Settings(storage_backend="memory")
    repo, media = create_storage(settings)
    assert isinstance(repo, InMemoryRepository)
    assert isinstance(media, InMemoryMediaStorage)


def test_in_memory_repository_queries_and_cache() -> None:
    """Verify opposite-type window filtering, notifications, traces, and intake cache."""
    repo = InMemoryRepository()
    media = InMemoryMediaStorage()
    now = datetime.now(timezone.utc)

    lost_recent = ItemReport(
        id="rep_lost_1",
        report_type=ReportType.LOST,
        title="Lost Keys",
        description="Silver key ring with blue tag",
        location=GeoLocation(latitude=37.77, longitude=-122.41, label="Plaza"),
        occurred_at=now - timedelta(hours=2),
        reporter_name="Alice",
        reporter_contact="alice@example.com",
    )
    found_recent = ItemReport(
        id="rep_found_1",
        report_type=ReportType.FOUND,
        title="Found Keys",
        description="Keys with blue plastic fob",
        location=GeoLocation(latitude=37.771, longitude=-122.411, label="Plaza"),
        occurred_at=now,
        reporter_name="Bob",
        reporter_contact="bob@example.com",
    )
    found_old = ItemReport(
        id="rep_found_old",
        report_type=ReportType.FOUND,
        title="Old Keys",
        description="Found two months ago",
        location=GeoLocation(latitude=37.77, longitude=-122.41, label="Plaza"),
        occurred_at=now - timedelta(days=60),
        reporter_name="Carl",
        reporter_contact="carl@example.com",
    )
    found_recovered = ItemReport(
        id="rep_found_done",
        report_type=ReportType.FOUND,
        title="Recovered Keys",
        description="Already returned",
        location=GeoLocation(latitude=37.77, longitude=-122.41, label="Plaza"),
        occurred_at=now,
        reporter_name="Dana",
        reporter_contact="dana@example.com",
        status=ItemStatus.RECOVERED,
    )

    async def exercise() -> None:
        for rep in (lost_recent, found_recent, found_old, found_recovered):
            await repo.save_report(rep)

        candidates = await repo.list_active_opposite_reports(
            ReportType.LOST, now, window_days=30
        )
        assert [c.id for c in candidates] == ["rep_found_1"]

        attrs = IntakeAttributes(
            category="Keys",
            colour="Silver",
            brand="Unknown",
            distinguishing_marks=["Blue tag"],
            condition="Good",
            summary="Silver keys with blue tag",
            private_details=["3 keys on brass ring"],
            confidence=0.9,
        )
        await repo.set_cached_intake("hash123", attrs)
        cached = await repo.get_cached_intake("hash123")
        assert cached is not None
        assert cached.category == "Keys"

        ntf = Notification(
            report_id="rep_lost_1",
            recipient_name="Alice",
            title="Match found",
            message="Potential match detected",
            item_status=ItemStatus.MATCHED,
        )
        await repo.add_notification(ntf)
        marked = await repo.mark_notification_read(ntf.id)
        assert marked is not None and marked.read is True

        await repo.add_trace(
            AgentTraceEntry(
                report_id="rep_lost_1",
                agent_name="IntakeAgent",
                step="extract_attributes",
                decision="Extracted Keys",
            )
        )
        traces = await repo.list_traces("rep_lost_1")
        assert len(traces) == 1

        url = await media.save_image("img_1", b"abc", "image/jpeg")
        assert url == "/api/images/img_1"
        blob = await media.get_image("img_1")
        assert blob == (b"abc", "image/jpeg")

    asyncio.run(exercise())

