"""Unit tests for Pydantic models, status transitions, and public projections."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.models import (
    GeoLocation,
    IntakeAttributes,
    ItemReport,
    ItemStatus,
    ReportCreate,
    ReportType,
    validate_status_transition,
)


def test_valid_status_transitions() -> None:
    """Verify permitted lifecycle state machine transitions."""
    assert validate_status_transition(ItemStatus.REPORTED, ItemStatus.MATCHED)
    assert validate_status_transition(
        ItemStatus.MATCHED, ItemStatus.VERIFICATION_PENDING
    )
    assert validate_status_transition(
        ItemStatus.VERIFICATION_PENDING, ItemStatus.VERIFIED
    )
    assert validate_status_transition(
        ItemStatus.VERIFIED, ItemStatus.HANDOVER_ARRANGED
    )
    assert validate_status_transition(
        ItemStatus.HANDOVER_ARRANGED, ItemStatus.RECOVERED
    )


def test_invalid_status_transitions() -> None:
    """Verify forbidden lifecycle transitions are rejected."""
    assert not validate_status_transition(ItemStatus.REPORTED, ItemStatus.VERIFIED)
    assert not validate_status_transition(ItemStatus.REPORTED, ItemStatus.RECOVERED)
    assert not validate_status_transition(ItemStatus.RECOVERED, ItemStatus.REPORTED)
    assert not validate_status_transition(ItemStatus.MATCHED, ItemStatus.RECOVERED)


def test_report_create_rejects_invalid_coordinates_and_extra_fields() -> None:
    """Verify GeoLocation bounds and extra='forbid' enforcement."""
    with pytest.raises(ValidationError):
        ReportCreate(
            report_type=ReportType.LOST,
            title="Lost Backpack",
            description="Navy backpack lost near library entrance.",
            location=GeoLocation(latitude=120.0, longitude=0.0, label="Library"),
            occurred_at=datetime.now(timezone.utc),
            reporter_name="Alice",
            reporter_contact="alice@example.com",
        )

    with pytest.raises(ValidationError):
        ReportCreate(
            report_type=ReportType.LOST,
            title="Lost Backpack",
            description="Navy backpack lost near library entrance.",
            location=GeoLocation(latitude=37.77, longitude=-122.41, label="Library"),
            occurred_at=datetime.now(timezone.utc),
            reporter_name="Alice",
            reporter_contact="alice@example.com",
            unexpected_field="malicious",  # type: ignore[call-arg]
        )


def test_public_report_hides_private_details_and_masks_contact() -> None:
    """Verify private_details and full email are hidden from public projection."""
    report = ItemReport(
        report_type=ReportType.FOUND,
        title="Found Leather Wallet",
        description="Brown leather bifold wallet found on bench.",
        location=GeoLocation(latitude=37.77, longitude=-122.41, label="Park Bench"),
        occurred_at=datetime.now(timezone.utc),
        reporter_name="Bob",
        reporter_contact="bob.finder@example.com",
        intake=IntakeAttributes(
            category="Wallet",
            colour="Brown",
            brand="Fossil",
            distinguishing_marks=["Scuff on corner"],
            condition="Good",
            summary="Brown leather wallet",
            private_details=["Contains blue transit card ending 4421", "Sticker inside"],
            confidence=0.92,
        ),
    )

    public_view = report.to_public(reveal_private_details=False)
    assert public_view.private_details is None
    assert public_view.reporter_contact_masked == "bo***@example.com"
    assert public_view.intake is not None
    assert public_view.intake.brand == "Fossil"

