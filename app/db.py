"""Storage abstractions with Google Firestore/GCS and in-memory fallback."""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Protocol

from app.config import Settings
from app.models import (
    AgentTraceEntry,
    IntakeAttributes,
    ItemReport,
    ItemStatus,
    MatchCandidate,
    Notification,
    ReportType,
    VerificationChallenge,
)
from app.services.geo import hours_between

logger = logging.getLogger(__name__)


class StorageBackendError(RuntimeError):
    """Raised when a cloud storage or database operation fails."""


class RecordRepository(Protocol):
    """Async persistence interface for reports, matches, verifications, traces, and cache."""

    async def save_report(self, report: ItemReport) -> ItemReport: ...
    async def get_report(self, report_id: str) -> ItemReport | None: ...
    async def list_reports(
        self,
        report_type: ReportType | None = None,
        status: ItemStatus | None = None,
    ) -> list[ItemReport]: ...
    async def list_active_opposite_reports(
        self,
        report_type: ReportType,
        reference_time: datetime,
        window_days: int,
    ) -> list[ItemReport]: ...
    async def update_report(self, report: ItemReport) -> ItemReport: ...

    async def save_match(self, match: MatchCandidate) -> MatchCandidate: ...
    async def get_match(self, match_id: str) -> MatchCandidate | None: ...
    async def list_matches_for_report(self, report_id: str) -> list[MatchCandidate]: ...
    async def list_all_matches(self) -> list[MatchCandidate]: ...

    async def save_challenge(
        self, challenge: VerificationChallenge
    ) -> VerificationChallenge: ...
    async def get_challenge(
        self, challenge_id: str
    ) -> VerificationChallenge | None: ...
    async def get_challenge_by_match(
        self, match_id: str
    ) -> VerificationChallenge | None: ...
    async def list_challenges(self) -> list[VerificationChallenge]: ...

    async def add_notification(self, notification: Notification) -> Notification: ...
    async def list_notifications(
        self, report_id: str | None = None
    ) -> list[Notification]: ...
    async def mark_notification_read(
        self, notification_id: str
    ) -> Notification | None: ...

    async def add_trace(self, entry: AgentTraceEntry) -> AgentTraceEntry: ...
    async def list_traces(
        self, report_id: str | None = None
    ) -> list[AgentTraceEntry]: ...

    async def get_cached_intake(self, cache_key: str) -> IntakeAttributes | None: ...
    async def set_cached_intake(
        self, cache_key: str, attrs: IntakeAttributes
    ) -> None: ...


class MediaStorage(Protocol):
    """Async binary object storage interface for uploaded item photos."""

    async def save_image(
        self, image_id: str, data: bytes, content_type: str
    ) -> str: ...
    async def get_image(self, image_id: str) -> tuple[bytes, str] | None: ...


class InMemoryRepository:
    """Thread/async-safe in-memory repository fallback for local runs and tests."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._reports: dict[str, ItemReport] = {}
        self._matches: dict[str, MatchCandidate] = {}
        self._challenges: dict[str, VerificationChallenge] = {}
        self._notifications: dict[str, Notification] = {}
        self._traces: list[AgentTraceEntry] = []
        self._intake_cache: dict[str, IntakeAttributes] = {}

    async def save_report(self, report: ItemReport) -> ItemReport:
        async with self._lock:
            self._reports[report.id] = report.model_copy(deep=True)
        return report

    async def get_report(self, report_id: str) -> ItemReport | None:
        async with self._lock:
            rep = self._reports.get(report_id)
            return rep.model_copy(deep=True) if rep else None

    async def list_reports(
        self,
        report_type: ReportType | None = None,
        status: ItemStatus | None = None,
    ) -> list[ItemReport]:
        async with self._lock:
            items = list(self._reports.values())
        if report_type is not None:
            items = [r for r in items if r.report_type == report_type]
        if status is not None:
            items = [r for r in items if r.status == status]
        items.sort(key=lambda r: r.created_at, reverse=True)
        return [r.model_copy(deep=True) for r in items]

    async def list_active_opposite_reports(
        self,
        report_type: ReportType,
        reference_time: datetime,
        window_days: int,
    ) -> list[ItemReport]:
        opposite = (
            ReportType.FOUND if report_type == ReportType.LOST else ReportType.LOST
        )
        max_hours = window_days * 24.0
        async with self._lock:
            candidates = [
                r.model_copy(deep=True)
                for r in self._reports.values()
                if r.report_type == opposite
                and r.status != ItemStatus.RECOVERED
                and hours_between(r.occurred_at, reference_time) <= max_hours
            ]
        return candidates

    async def update_report(self, report: ItemReport) -> ItemReport:
        return await self.save_report(report)

    async def save_match(self, match: MatchCandidate) -> MatchCandidate:
        async with self._lock:
            self._matches[match.id] = match.model_copy(deep=True)
        return match

    async def get_match(self, match_id: str) -> MatchCandidate | None:
        async with self._lock:
            match = self._matches.get(match_id)
            return match.model_copy(deep=True) if match else None

    async def list_matches_for_report(self, report_id: str) -> list[MatchCandidate]:
        async with self._lock:
            matches = [
                m.model_copy(deep=True)
                for m in self._matches.values()
                if m.lost_report_id == report_id or m.found_report_id == report_id
            ]
        matches.sort(key=lambda m: m.score_breakdown.weighted_total, reverse=True)
        return matches

    async def list_all_matches(self) -> list[MatchCandidate]:
        async with self._lock:
            matches = [m.model_copy(deep=True) for m in self._matches.values()]
        matches.sort(key=lambda m: m.created_at, reverse=True)
        return matches

    async def save_challenge(
        self, challenge: VerificationChallenge
    ) -> VerificationChallenge:
        async with self._lock:
            self._challenges[challenge.id] = challenge.model_copy(deep=True)
        return challenge

    async def get_challenge(
        self, challenge_id: str
    ) -> VerificationChallenge | None:
        async with self._lock:
            ch = self._challenges.get(challenge_id)
            return ch.model_copy(deep=True) if ch else None

    async def get_challenge_by_match(
        self, match_id: str
    ) -> VerificationChallenge | None:
        async with self._lock:
            for ch in self._challenges.values():
                if ch.match_id == match_id:
                    return ch.model_copy(deep=True)
        return None

    async def list_challenges(self) -> list[VerificationChallenge]:
        async with self._lock:
            items = [c.model_copy(deep=True) for c in self._challenges.values()]
        items.sort(key=lambda c: c.created_at, reverse=True)
        return items

    async def add_notification(self, notification: Notification) -> Notification:
        async with self._lock:
            self._notifications[notification.id] = notification.model_copy(deep=True)
        return notification

    async def list_notifications(
        self, report_id: str | None = None
    ) -> list[Notification]:
        async with self._lock:
            items = list(self._notifications.values())
        if report_id is not None:
            items = [n for n in items if n.report_id == report_id]
        items.sort(key=lambda n: n.created_at, reverse=True)
        return [n.model_copy(deep=True) for n in items]

    async def mark_notification_read(
        self, notification_id: str
    ) -> Notification | None:
        async with self._lock:
            ntf = self._notifications.get(notification_id)
            if ntf is None:
                return None
            updated = ntf.model_copy(update={"read": True})
            self._notifications[notification_id] = updated
            return updated.model_copy(deep=True)

    async def add_trace(self, entry: AgentTraceEntry) -> AgentTraceEntry:
        async with self._lock:
            self._traces.append(entry.model_copy(deep=True))
        return entry

    async def list_traces(
        self, report_id: str | None = None
    ) -> list[AgentTraceEntry]:
        async with self._lock:
            items = list(self._traces)
        if report_id is not None:
            items = [t for t in items if t.report_id == report_id]
        items.sort(key=lambda t: t.timestamp)
        return [t.model_copy(deep=True) for t in items]

    async def get_cached_intake(self, cache_key: str) -> IntakeAttributes | None:
        async with self._lock:
            cached = self._intake_cache.get(cache_key)
            return cached.model_copy(deep=True) if cached else None

    async def set_cached_intake(
        self, cache_key: str, attrs: IntakeAttributes
    ) -> None:
        async with self._lock:
            self._intake_cache[cache_key] = attrs.model_copy(deep=True)


class InMemoryMediaStorage:
    """In-memory media store fallback for local runs and offline tests."""

    def __init__(self) -> None:
        self._blobs: dict[str, tuple[bytes, str]] = {}
        self._lock = asyncio.Lock()

    async def save_image(
        self, image_id: str, data: bytes, content_type: str
    ) -> str:
        async with self._lock:
            self._blobs[image_id] = (data, content_type)
        return f"/api/images/{image_id}"

    async def get_image(self, image_id: str) -> tuple[bytes, str] | None:
        async with self._lock:
            return self._blobs.get(image_id)


class FirestoreRepository:
    """Google Cloud Firestore persistence implementation."""

    def __init__(
        self,
        project_id: str,
        database: str = "(default)",
        client: Any | None = None,
    ) -> None:
        from google.api_core.exceptions import GoogleAPICallError, RetryError
        from google.cloud import firestore  # lazy import so offline tests need no ADC
        from google.cloud.firestore_v1.base_query import FieldFilter

        self._client = client or firestore.AsyncClient(
            project=project_id or None, database=database
        )
        self._field_filter = FieldFilter
        self._api_errors = (GoogleAPICallError, RetryError)

    async def save_report(self, report: ItemReport) -> ItemReport:
        try:
            await self._client.collection("reports").document(report.id).set(
                report.model_dump(mode="json")
            )
        except self._api_errors as exc:
            logger.error("Firestore save_report error (%s)", type(exc).__name__)
            raise StorageBackendError("Unable to persist report to Firestore.") from None
        return report

    async def get_report(self, report_id: str) -> ItemReport | None:
        try:
            snap = await self._client.collection("reports").document(report_id).get()
        except self._api_errors as exc:
            logger.error("Firestore get_report error (%s)", type(exc).__name__)
            raise StorageBackendError("Unable to read report from Firestore.") from None
        if not snap.exists:
            return None
        return ItemReport.model_validate(snap.to_dict())

    async def list_reports(
        self,
        report_type: ReportType | None = None,
        status: ItemStatus | None = None,
    ) -> list[ItemReport]:
        query: Any = self._client.collection("reports")
        if report_type is not None:
            query = query.where(
                filter=self._field_filter("report_type", "==", report_type.value)
            )
        try:
            docs = [
                ItemReport.model_validate(doc.to_dict()) async for doc in query.stream()
            ]
        except self._api_errors as exc:
            logger.error("Firestore list_reports error (%s)", type(exc).__name__)
            raise StorageBackendError("Unable to list reports from Firestore.") from None
        if status is not None:
            docs = [r for r in docs if r.status == status]
        docs.sort(key=lambda r: r.created_at, reverse=True)
        return docs

    async def list_active_opposite_reports(
        self,
        report_type: ReportType,
        reference_time: datetime,
        window_days: int,
    ) -> list[ItemReport]:
        """Query opposite-type reports using a single-field filter and filter window in Python."""
        opposite = (
            ReportType.FOUND if report_type == ReportType.LOST else ReportType.LOST
        )
        ref_utc = (
            reference_time
            if reference_time.tzinfo is not None
            else reference_time.replace(tzinfo=timezone.utc)
        )
        max_hours = window_days * 24.0
        query = self._client.collection("reports").where(
            filter=self._field_filter("report_type", "==", opposite.value)
        )
        results: list[ItemReport] = []
        try:
            async for doc in query.stream():
                report = ItemReport.model_validate(doc.to_dict())
                if (
                    report.status != ItemStatus.RECOVERED
                    and hours_between(report.occurred_at, ref_utc) <= max_hours
                ):
                    results.append(report)
        except self._api_errors as exc:
            logger.error(
                "Firestore list_active_opposite_reports error (%s)",
                type(exc).__name__,
            )
            raise StorageBackendError(
                "Unable to query candidate reports from Firestore."
            ) from None
        return results

    async def update_report(self, report: ItemReport) -> ItemReport:
        return await self.save_report(report)

    async def save_match(self, match: MatchCandidate) -> MatchCandidate:
        try:
            await self._client.collection("matches").document(match.id).set(
                match.model_dump(mode="json")
            )
        except self._api_errors as exc:
            logger.error("Firestore save_match error (%s)", type(exc).__name__)
            raise StorageBackendError("Unable to save match to Firestore.") from None
        return match

    async def get_match(self, match_id: str) -> MatchCandidate | None:
        try:
            snap = await self._client.collection("matches").document(match_id).get()
        except self._api_errors as exc:
            logger.error("Firestore get_match error (%s)", type(exc).__name__)
            raise StorageBackendError("Unable to read match from Firestore.") from None
        return MatchCandidate.model_validate(snap.to_dict()) if snap.exists else None

    async def list_matches_for_report(self, report_id: str) -> list[MatchCandidate]:
        all_matches = await self.list_all_matches()
        filtered = [
            m
            for m in all_matches
            if m.lost_report_id == report_id or m.found_report_id == report_id
        ]
        filtered.sort(key=lambda m: m.score_breakdown.weighted_total, reverse=True)
        return filtered

    async def list_all_matches(self) -> list[MatchCandidate]:
        try:
            docs = [
                MatchCandidate.model_validate(doc.to_dict())
                async for doc in self._client.collection("matches").stream()
            ]
        except self._api_errors as exc:
            logger.error("Firestore list_all_matches error (%s)", type(exc).__name__)
            raise StorageBackendError("Unable to list matches from Firestore.") from None
        docs.sort(key=lambda m: m.created_at, reverse=True)
        return docs

    async def save_challenge(
        self, challenge: VerificationChallenge
    ) -> VerificationChallenge:
        try:
            await self._client.collection("challenges").document(challenge.id).set(
                challenge.model_dump(mode="json")
            )
        except self._api_errors as exc:
            logger.error("Firestore save_challenge error (%s)", type(exc).__name__)
            raise StorageBackendError("Unable to save challenge to Firestore.") from None
        return challenge

    async def get_challenge(
        self, challenge_id: str
    ) -> VerificationChallenge | None:
        try:
            snap = (
                await self._client.collection("challenges").document(challenge_id).get()
            )
        except self._api_errors as exc:
            logger.error("Firestore get_challenge error (%s)", type(exc).__name__)
            raise StorageBackendError("Unable to read challenge from Firestore.") from None
        return (
            VerificationChallenge.model_validate(snap.to_dict())
            if snap.exists
            else None
        )

    async def get_challenge_by_match(
        self, match_id: str
    ) -> VerificationChallenge | None:
        query = (
            self._client.collection("challenges")
            .where(filter=self._field_filter("match_id", "==", match_id))
            .limit(1)
        )
        try:
            async for doc in query.stream():
                return VerificationChallenge.model_validate(doc.to_dict())
        except self._api_errors as exc:
            logger.error(
                "Firestore get_challenge_by_match error (%s)", type(exc).__name__
            )
            raise StorageBackendError("Unable to query challenge from Firestore.") from None
        return None

    async def list_challenges(self) -> list[VerificationChallenge]:
        try:
            docs = [
                VerificationChallenge.model_validate(doc.to_dict())
                async for doc in self._client.collection("challenges").stream()
            ]
        except self._api_errors as exc:
            logger.error("Firestore list_challenges error (%s)", type(exc).__name__)
            raise StorageBackendError("Unable to list challenges from Firestore.") from None
        docs.sort(key=lambda c: c.created_at, reverse=True)
        return docs

    async def add_notification(self, notification: Notification) -> Notification:
        try:
            await self._client.collection("notifications").document(
                notification.id
            ).set(notification.model_dump(mode="json"))
        except self._api_errors as exc:
            logger.error("Firestore add_notification error (%s)", type(exc).__name__)
            raise StorageBackendError(
                "Unable to save notification to Firestore."
            ) from None
        return notification

    async def list_notifications(
        self, report_id: str | None = None
    ) -> list[Notification]:
        query: Any = self._client.collection("notifications")
        if report_id is not None:
            query = query.where(
                filter=self._field_filter("report_id", "==", report_id)
            )
        try:
            docs = [
                Notification.model_validate(doc.to_dict()) async for doc in query.stream()
            ]
        except self._api_errors as exc:
            logger.error("Firestore list_notifications error (%s)", type(exc).__name__)
            raise StorageBackendError(
                "Unable to list notifications from Firestore."
            ) from None
        docs.sort(key=lambda n: n.created_at, reverse=True)
        return docs

    async def mark_notification_read(
        self, notification_id: str
    ) -> Notification | None:
        ref = self._client.collection("notifications").document(notification_id)
        try:
            snap = await ref.get()
            if not snap.exists:
                return None
            await ref.update({"read": True})
        except self._api_errors as exc:
            logger.error("Firestore mark_notification_read error (%s)", type(exc).__name__)
            raise StorageBackendError(
                "Unable to update notification in Firestore."
            ) from None
        updated = Notification.model_validate(snap.to_dict())
        return updated.model_copy(update={"read": True})

    async def add_trace(self, entry: AgentTraceEntry) -> AgentTraceEntry:
        try:
            await self._client.collection("traces").document(entry.id).set(
                entry.model_dump(mode="json")
            )
        except self._api_errors as exc:
            logger.error("Firestore add_trace error (%s)", type(exc).__name__)
            raise StorageBackendError("Unable to save trace to Firestore.") from None
        return entry

    async def list_traces(
        self, report_id: str | None = None
    ) -> list[AgentTraceEntry]:
        query: Any = self._client.collection("traces")
        if report_id is not None:
            query = query.where(
                filter=self._field_filter("report_id", "==", report_id)
            )
        try:
            docs = [
                AgentTraceEntry.model_validate(doc.to_dict())
                async for doc in query.stream()
            ]
        except self._api_errors as exc:
            logger.error("Firestore list_traces error (%s)", type(exc).__name__)
            raise StorageBackendError("Unable to list traces from Firestore.") from None
        docs.sort(key=lambda t: t.timestamp)
        return docs

    async def get_cached_intake(self, cache_key: str) -> IntakeAttributes | None:
        try:
            snap = await self._client.collection("intake_cache").document(cache_key).get()
        except self._api_errors as exc:
            logger.error("Firestore get_cached_intake error (%s)", type(exc).__name__)
            raise StorageBackendError(
                "Unable to read intake cache from Firestore."
            ) from None
        if not snap.exists:
            return None
        return IntakeAttributes.model_validate(snap.to_dict())

    async def set_cached_intake(
        self, cache_key: str, attrs: IntakeAttributes
    ) -> None:
        try:
            await self._client.collection("intake_cache").document(cache_key).set(
                attrs.model_dump(mode="json")
            )
        except self._api_errors as exc:
            logger.error("Firestore set_cached_intake error (%s)", type(exc).__name__)
            raise StorageBackendError(
                "Unable to save intake cache to Firestore."
            ) from None


class GCSMediaStorage:
    """Google Cloud Storage implementation for item photographs."""

    def __init__(self, bucket_name: str, project_id: str = "") -> None:
        from google.cloud import storage

        if not bucket_name:
            raise ValueError(
                "GCS_BUCKET_NAME must be set when STORAGE_BACKEND=gcp."
            )
        self._client = storage.Client(project=project_id or None)
        self._bucket = self._client.bucket(bucket_name)

    def _upload_sync(self, image_id: str, data: bytes, content_type: str) -> None:
        blob = self._bucket.blob(f"items/{image_id}")
        blob.upload_from_string(data, content_type=content_type)

    def _download_sync(self, image_id: str) -> tuple[bytes, str] | None:
        blob = self._bucket.blob(f"items/{image_id}")
        if not blob.exists():
            return None
        blob.reload()
        return blob.download_as_bytes(), (blob.content_type or "image/jpeg")

    async def save_image(
        self, image_id: str, data: bytes, content_type: str
    ) -> str:
        await asyncio.to_thread(self._upload_sync, image_id, data, content_type)
        return f"/api/images/{image_id}"

    async def get_image(self, image_id: str) -> tuple[bytes, str] | None:
        return await asyncio.to_thread(self._download_sync, image_id)


def create_storage(settings: Settings) -> tuple[RecordRepository, MediaStorage]:
    """Instantiate configured storage backend (memory fallback or GCP)."""
    if settings.storage_backend == "gcp":
        repo: RecordRepository = FirestoreRepository(
            project_id=settings.gcp_project_id,
            database=settings.firestore_database,
        )
        media: MediaStorage = GCSMediaStorage(
            bucket_name=settings.gcs_bucket_name,
            project_id=settings.gcp_project_id,
        )
        return repo, media
    return InMemoryRepository(), InMemoryMediaStorage()

