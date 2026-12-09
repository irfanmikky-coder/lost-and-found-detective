"""Notifier Agent: enforces item status transitions and dispatches notifications."""

import logging

from app.db import RecordRepository
from app.models import (
    ItemReport,
    ItemStatus,
    Notification,
    utc_now,
    validate_status_transition,
)
from app.services.sanitizer import sanitize_text

logger = logging.getLogger(__name__)


class InvalidStatusTransitionError(ValueError):
    """Raised when an item status change violates the lifecycle state machine."""


class NotifierAgent:
    """Manages item status lifecycle updates and dual-party notifications."""

    name = "NotifierAgent"

    def __init__(
        self, repo: RecordRepository, enable_email: bool = False
    ) -> None:
        self._repo = repo
        self.enable_email = enable_email

    async def transition_status(
        self, report: ItemReport, target_status: ItemStatus
    ) -> ItemReport:
        """Validate and persist a status transition for an ItemReport."""
        if not validate_status_transition(report.status, target_status):
            raise InvalidStatusTransitionError(
                f"Cannot transition item '{report.id}' from "
                f"'{report.status.value}' to '{target_status.value}'."
            )
        updated = report.model_copy(
            update={"status": target_status, "updated_at": utc_now()}
        )
        await self._repo.update_report(updated)
        return updated

    async def notify_parties(
        self,
        lost_report: ItemReport,
        found_report: ItemReport,
        item_status: ItemStatus,
        title: str,
        lost_message: str,
        found_message: str,
        match_id: str | None = None,
    ) -> list[Notification]:
        """Create notifications for both lost and found reporters."""
        channel = "in_app+email" if self.enable_email else "in_app"
        safe_title = sanitize_text(title, 120)

        lost_ntf = Notification(
            report_id=lost_report.id,
            match_id=match_id,
            recipient_name=lost_report.reporter_name,
            title=safe_title,
            message=sanitize_text(lost_message, 500),
            item_status=item_status,
            channel=channel,
        )
        found_ntf = Notification(
            report_id=found_report.id,
            match_id=match_id,
            recipient_name=found_report.reporter_name,
            title=safe_title,
            message=sanitize_text(found_message, 500),
            item_status=item_status,
            channel=channel,
        )

        await self._repo.add_notification(lost_ntf)
        await self._repo.add_notification(found_ntf)

        if self.enable_email:
            self._dispatch_email_notification(lost_report.reporter_contact, lost_ntf)
            self._dispatch_email_notification(found_report.reporter_contact, found_ntf)

        return [lost_ntf, found_ntf]

    def _dispatch_email_notification(
        self, recipient_contact: str, notification: Notification
    ) -> None:
        """Feature-flagged email hook (logs structured dispatch without raw secrets)."""
        if "@" in recipient_contact:
            logger.info(
                "Email notification queued: notification_id=%s status=%s",
                notification.id,
                notification.item_status.value,
            )

