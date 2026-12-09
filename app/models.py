"""Pydantic v2 domain models, validation, and status state machine."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


def utc_now() -> datetime:
    """Return timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    """Generate a compact URL-safe unique identifier with a domain prefix."""
    return f"{prefix}_{uuid4().hex[:12]}"


class ReportType(str, Enum):
    """Whether an item was lost or found."""

    LOST = "lost"
    FOUND = "found"


class ItemStatus(str, Enum):
    """Lifecycle states for a lost or found item report."""

    REPORTED = "Reported"
    MATCHED = "Matched"
    VERIFICATION_PENDING = "Verification Pending"
    VERIFIED = "Verified"
    HANDOVER_ARRANGED = "Handover Arranged"
    RECOVERED = "Recovered"


ALLOWED_STATUS_TRANSITIONS: dict[ItemStatus, set[ItemStatus]] = {
    ItemStatus.REPORTED: {ItemStatus.MATCHED},
    ItemStatus.MATCHED: {ItemStatus.VERIFICATION_PENDING, ItemStatus.MATCHED},
    ItemStatus.VERIFICATION_PENDING: {
        ItemStatus.VERIFIED,
        ItemStatus.MATCHED,
    },
    ItemStatus.VERIFIED: {ItemStatus.HANDOVER_ARRANGED, ItemStatus.RECOVERED},
    ItemStatus.HANDOVER_ARRANGED: {ItemStatus.RECOVERED},
    ItemStatus.RECOVERED: set(),
}


def validate_status_transition(current: ItemStatus, target: ItemStatus) -> bool:
    """Return True if transitioning from current to target status is permitted."""
    if current == target:
        return True
    return target in ALLOWED_STATUS_TRANSITIONS.get(current, set())


class GeoLocation(BaseModel):
    """Geographic coordinates and human-readable location label."""

    model_config = ConfigDict(extra="forbid")

    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    label: str = Field(..., min_length=2, max_length=200)


class IntakeAttributes(BaseModel):
    """Structured item attributes extracted by the Intake Agent."""

    model_config = ConfigDict(extra="forbid")

    category: str = Field(..., min_length=1, max_length=80)
    colour: str = Field(..., min_length=1, max_length=80)
    brand: str = Field(default="Unknown", min_length=1, max_length=80)
    distinguishing_marks: list[str] = Field(default_factory=list, max_length=10)
    condition: str = Field(default="Used", min_length=1, max_length=80)
    summary: str = Field(..., min_length=1, max_length=400)
    private_details: list[str] = Field(default_factory=list, max_length=8)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class PublicIntakeAttributes(BaseModel):
    """Publicly visible item attributes (omits private verification details)."""

    model_config = ConfigDict(extra="forbid")

    category: str
    colour: str
    brand: str
    distinguishing_marks: list[str]
    condition: str
    summary: str
    confidence: float

    @classmethod
    def from_intake(cls, attrs: IntakeAttributes) -> "PublicIntakeAttributes":
        """Create a sanitized public projection without private_details."""
        return cls(
            category=attrs.category,
            colour=attrs.colour,
            brand=attrs.brand,
            distinguishing_marks=attrs.distinguishing_marks,
            condition=attrs.condition,
            summary=attrs.summary,
            confidence=attrs.confidence,
        )


class ReportCreate(BaseModel):
    """Validated payload for creating a lost or found item report."""

    model_config = ConfigDict(extra="forbid")

    report_type: ReportType
    title: str = Field(..., min_length=3, max_length=120)
    description: str = Field(..., min_length=10, max_length=2000)
    location: GeoLocation
    occurred_at: datetime
    reporter_name: str = Field(..., min_length=2, max_length=80)
    reporter_contact: str = Field(..., min_length=3, max_length=120)

    @field_validator("occurred_at")
    @classmethod
    def ensure_timezone(cls, value: datetime) -> datetime:
        """Normalize naive datetimes to UTC."""
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class ItemReport(BaseModel):
    """Full stored lost/found report record."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("rep"))
    report_type: ReportType
    title: str
    description: str
    location: GeoLocation
    occurred_at: datetime
    reporter_name: str
    reporter_contact: str
    image_id: str | None = None
    image_url: str | None = None
    image_hash: str | None = None
    status: ItemStatus = ItemStatus.REPORTED
    intake: IntakeAttributes | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    def to_public(self, reveal_private_details: bool = False) -> "PublicItemReport":
        """Project report for API responses, protecting private verification clues."""
        masked_contact = _mask_contact(self.reporter_contact)
        public_intake = (
            PublicIntakeAttributes.from_intake(self.intake)
            if self.intake is not None
            else None
        )
        return PublicItemReport(
            id=self.id,
            report_type=self.report_type,
            title=self.title,
            description=self.description,
            location=self.location,
            occurred_at=self.occurred_at,
            reporter_name=self.reporter_name,
            reporter_contact_masked=masked_contact,
            image_url=self.image_url,
            status=self.status,
            intake=public_intake,
            private_details=self.intake.private_details
            if (reveal_private_details and self.intake is not None)
            else None,
            created_at=self.created_at,
            updated_at=self.updated_at,
        )


def _mask_contact(contact: str) -> str:
    """Mask email or phone contact strings to avoid leaking raw PII publicly."""
    cleaned = contact.strip()
    if "@" in cleaned:
        local, _, domain = cleaned.partition("@")
        prefix = local[:2] if len(local) > 2 else local[:1]
        return f"{prefix}***@{domain}"
    if len(cleaned) <= 4:
        return "****"
    return f"{cleaned[:2]}***{cleaned[-2:]}"


class PublicItemReport(BaseModel):
    """API-safe representation of an ItemReport."""

    model_config = ConfigDict(extra="forbid")

    id: str
    report_type: ReportType
    title: str
    description: str
    location: GeoLocation
    occurred_at: datetime
    reporter_name: str
    reporter_contact_masked: str
    image_url: str | None = None
    status: ItemStatus
    intake: PublicIntakeAttributes | None = None
    private_details: list[str] | None = None
    created_at: datetime
    updated_at: datetime


class ScoreBreakdown(BaseModel):
    """Weighted match scoring breakdown between a lost and found item."""

    model_config = ConfigDict(extra="forbid")

    attribute_similarity: float = Field(..., ge=0.0, le=1.0)
    time_proximity: float = Field(..., ge=0.0, le=1.0)
    location_proximity: float = Field(..., ge=0.0, le=1.0)
    weighted_total: float = Field(..., ge=0.0, le=1.0)
    distance_km: float = Field(..., ge=0.0)
    hours_apart: float = Field(..., ge=0.0)
    rationale: str = Field(..., min_length=1, max_length=500)


class MatchCandidate(BaseModel):
    """Candidate match linking a lost report and a found report."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("mat"))
    lost_report_id: str
    found_report_id: str
    score_breakdown: ScoreBreakdown
    status: Literal["matched", "verification_pending", "verified", "rejected"] = (
        "matched"
    )
    created_at: datetime = Field(default_factory=utc_now)


class VerificationQuestion(BaseModel):
    """Single ownership verification question presented to a claimant."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("q"))
    prompt: str = Field(..., min_length=5, max_length=300)


class VerificationChallenge(BaseModel):
    """Generated ownership verification challenge for a match."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("ver"))
    match_id: str
    lost_report_id: str
    found_report_id: str
    questions: list[VerificationQuestion] = Field(..., min_length=2, max_length=3)
    status: Literal["pending", "verified", "rejected", "needs_review"] = "pending"
    confidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    verdict_reasoning: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    evaluated_at: datetime | None = None


class VerificationAnswerItem(BaseModel):
    """Claimant answer paired with question ID."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=1, max_length=64)
    answer: str = Field(..., min_length=1, max_length=500)


class VerificationSubmission(BaseModel):
    """Claimant submission for a verification challenge."""

    model_config = ConfigDict(extra="forbid")

    answers: list[VerificationAnswerItem] = Field(..., min_length=1, max_length=3)


class VerificationResult(BaseModel):
    """Outcome of grading claimant answers."""

    model_config = ConfigDict(extra="forbid")

    challenge_id: str
    match_id: str
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    verdict: Literal["verified", "rejected", "needs_review"]
    reasoning: str = Field(..., min_length=1, max_length=500)
    evaluated_at: datetime = Field(default_factory=utc_now)


class HandoverRequest(BaseModel):
    """Details for arranging safe item handover."""

    model_config = ConfigDict(extra="forbid")

    meeting_place: str = Field(..., min_length=3, max_length=200)
    notes: str = Field(default="", max_length=500)


class Notification(BaseModel):
    """In-app (and optional email) notification for reporters."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("ntf"))
    report_id: str
    match_id: str | None = None
    recipient_name: str
    title: str
    message: str
    item_status: ItemStatus
    channel: Literal["in_app", "in_app+email"] = "in_app"
    read: bool = False
    created_at: datetime = Field(default_factory=utc_now)


class AgentTraceEntry(BaseModel):
    """Timestamped audit record of an agent step and decision."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("trc"))
    report_id: str
    agent_name: str
    step: str
    decision: str
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=utc_now)


class SimilarityJudgment(BaseModel):
    """Validated Gemini attribute/description similarity response."""

    model_config = ConfigDict(extra="forbid")

    similarity_score: float = Field(..., ge=0.0, le=1.0)
    rationale: str = Field(..., min_length=1, max_length=500)


class GeneratedQuestionsPayload(BaseModel):
    """Validated Gemini output for verification question generation."""

    model_config = ConfigDict(extra="forbid")

    questions: list[str] = Field(..., min_length=2, max_length=3)


class GradingJudgment(BaseModel):
    """Validated Gemini output for verification answer grading."""

    model_config = ConfigDict(extra="forbid")

    confidence_score: float = Field(..., ge=0.0, le=1.0)
    verdict: Literal["verified", "rejected", "needs_review"]
    reasoning: str = Field(..., min_length=1, max_length=500)

