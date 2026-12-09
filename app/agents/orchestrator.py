"""Autonomous workflow orchestrator coordinating Intake, Matcher, Verifier, and Notifier."""

from dataclasses import dataclass
from typing import Any

from app.agents.intake_agent import IntakeAgent
from app.agents.matcher_agent import MatcherAgent
from app.agents.notifier_agent import NotifierAgent
from app.agents.verifier_agent import VerifierAgent
from app.db import MediaStorage, RecordRepository
from app.models import (
    AgentTraceEntry,
    GeoLocation,
    HandoverRequest,
    ItemReport,
    ItemStatus,
    MatchCandidate,
    ReportCreate,
    ReportType,
    VerificationChallenge,
    VerificationResult,
    VerificationSubmission,
    new_id,
    utc_now,
)
from app.services.sanitizer import sanitize_text


class WorkflowNotFoundError(LookupError):
    """Raised when a referenced report, match, or challenge does not exist."""


class WorkflowStateError(ValueError):
    """Raised when an operation is invalid for the current workflow state."""


@dataclass
class ReportWorkflowOutcome:
    """Result returned after autonomous orchestration of a newly submitted report."""

    report: ItemReport
    matches: list[MatchCandidate]
    challenges: list[VerificationChallenge]
    ai_mode: str = "live_gemini"


class AgentOrchestrator:
    """Coordinates the autonomous Lost & Found multi-agent lifecycle."""

    def __init__(
        self,
        repo: RecordRepository,
        media: MediaStorage,
        intake_agent: IntakeAgent,
        matcher_agent: MatcherAgent,
        verifier_agent: VerifierAgent,
        notifier_agent: NotifierAgent,
    ) -> None:
        self._repo = repo
        self._media = media
        self._intake = intake_agent
        self._matcher = matcher_agent
        self._verifier = verifier_agent
        self._notifier = notifier_agent

    async def _trace(
        self,
        report_id: str,
        agent_name: str,
        step: str,
        decision: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        await self._repo.add_trace(
            AgentTraceEntry(
                report_id=report_id,
                agent_name=agent_name,
                step=step,
                decision=decision,
                details=details or {},
            )
        )

    async def submit_report(
        self,
        payload: ReportCreate,
        image_bytes: bytes | None = None,
        image_mime: str | None = None,
        image_hash: str | None = None,
    ) -> ReportWorkflowOutcome:
        """Persist a new report and run Intake -> Match -> Verify -> Notify."""
        image_id: str | None = None
        image_url: str | None = None
        if image_bytes is not None and image_mime is not None:
            image_id = new_id("img")
            image_url = await self._media.save_image(image_id, image_bytes, image_mime)

        report = ItemReport(
            report_type=payload.report_type,
            title=sanitize_text(payload.title, 120),
            description=sanitize_text(payload.description, 2000),
            location=GeoLocation(
                latitude=payload.location.latitude,
                longitude=payload.location.longitude,
                label=sanitize_text(payload.location.label, 200),
            ),
            occurred_at=payload.occurred_at,
            reporter_name=sanitize_text(payload.reporter_name, 80),
            reporter_contact=sanitize_text(payload.reporter_contact, 120),
            image_id=image_id,
            image_url=image_url,
            image_hash=image_hash,
            status=ItemStatus.REPORTED,
        )
        await self._repo.save_report(report)
        await self._trace(
            report.id,
            "Orchestrator",
            "report_received",
            f"Registered {report.report_type.value} report '{report.title}'.",
            {"has_image": bool(image_bytes), "location": report.location.label},
        )

        # 1. Intake Agent
        ai_mode = "live_gemini" if self._intake.is_live else "offline_fallback"
        attrs, cache_hit = await self._intake.analyze(
            title=report.title,
            description=report.description,
            image_bytes=image_bytes,
            image_mime=image_mime,
            image_hash=image_hash,
        )
        report = report.model_copy(update={"intake": attrs, "updated_at": utc_now()})
        await self._repo.update_report(report)
        decision_msg = (
            f"Classified as {attrs.category} ({attrs.colour}, brand: {attrs.brand})."
            if ai_mode == "live_gemini"
            else (
                f"[OFFLINE FALLBACK] Heuristic classified as {attrs.category} "
                f"({attrs.colour}, brand: {attrs.brand}); Gemini API key not configured."
            )
        )
        await self._trace(
            report.id,
            self._intake.name,
            "extract_attributes",
            decision_msg,
            {
                "ai_mode": ai_mode,
                "cache_hit": cache_hit,
                "private_clues_count": len(attrs.private_details),
                "confidence": attrs.confidence,
            },
        )

        # 2. Matcher Agent
        candidate_matches = await self._matcher.find_matches(report)
        existing_pairs = {
            (m.lost_report_id, m.found_report_id)
            for m in await self._repo.list_matches_for_report(report.id)
        }
        new_matches = [
            m
            for m in candidate_matches
            if (m.lost_report_id, m.found_report_id) not in existing_pairs
        ]

        await self._trace(
            report.id,
            self._matcher.name,
            "evaluate_candidates",
            f"Found {len(new_matches)} match(es) above threshold {self._matcher.match_threshold}.",
            {
                "matches_found": len(new_matches),
                "top_score": new_matches[0].score_breakdown.weighted_total
                if new_matches
                else 0.0,
            },
        )

        # 3. Verifier & Notifier Agents for each match
        challenges: list[VerificationChallenge] = []
        for match in new_matches:
            lost_rep = await self._repo.get_report(match.lost_report_id)
            found_rep = await self._repo.get_report(match.found_report_id)
            if lost_rep is None or found_rep is None:
                continue

            if lost_rep.status == ItemStatus.REPORTED:
                lost_rep = await self._notifier.transition_status(
                    lost_rep, ItemStatus.MATCHED
                )
            if found_rep.status == ItemStatus.REPORTED:
                found_rep = await self._notifier.transition_status(
                    found_rep, ItemStatus.MATCHED
                )

            challenge = await self._verifier.create_challenge(
                match=match,
                lost_report=lost_rep,
                found_report=found_rep,
            )
            await self._repo.save_challenge(challenge)
            challenges.append(challenge)

            match = match.model_copy(update={"status": "verification_pending"})
            await self._repo.save_match(match)

            lost_rep = await self._notifier.transition_status(
                lost_rep, ItemStatus.VERIFICATION_PENDING
            )
            found_rep = await self._notifier.transition_status(
                found_rep, ItemStatus.VERIFICATION_PENDING
            )

            score_pct = int(round(match.score_breakdown.weighted_total * 100))
            await self._notifier.notify_parties(
                lost_report=lost_rep,
                found_report=found_rep,
                item_status=ItemStatus.VERIFICATION_PENDING,
                title=f"Potential Match ({score_pct}%) - Verification Ready",
                lost_message=(
                    f"We found a {score_pct}% match for '{lost_rep.title}'. "
                    "Answer the ownership verification questions to claim it."
                ),
                found_message=(
                    f"A {score_pct}% match was linked to '{found_rep.title}'. "
                    "Ownership verification questions have been sent to the claimant."
                ),
                match_id=match.id,
            )

            for rid in (lost_rep.id, found_rep.id):
                await self._trace(
                    rid,
                    self._verifier.name,
                    "generate_questions",
                    f"Generated {len(challenge.questions)} non-leaking verification question(s).",
                    {"match_id": match.id, "challenge_id": challenge.id},
                )
                await self._trace(
                    rid,
                    self._notifier.name,
                    "notify_match_and_verify",
                    "Updated status to Verification Pending and notified both parties.",
                    {"match_id": match.id, "score": match.score_breakdown.weighted_total},
                )

            # Refresh the local report reference if it was updated
            if report.id == lost_rep.id:
                report = lost_rep
            elif report.id == found_rep.id:
                report = found_rep

        return ReportWorkflowOutcome(
            report=report,
            matches=new_matches,
            challenges=challenges,
            ai_mode=ai_mode,
        )

    async def submit_verification(
        self, challenge_id: str, submission: VerificationSubmission
    ) -> VerificationResult:
        """Grade claimant verification answers and advance or reset item state."""
        challenge = await self._repo.get_challenge(challenge_id)
        if challenge is None:
            raise WorkflowNotFoundError(f"Verification challenge '{challenge_id}' not found.")
        if challenge.status == "verified":
            raise WorkflowStateError("This verification challenge is already verified.")

        match = await self._repo.get_match(challenge.match_id)
        lost_rep = await self._repo.get_report(challenge.lost_report_id)
        found_rep = await self._repo.get_report(challenge.found_report_id)
        if match is None or lost_rep is None or found_rep is None:
            raise WorkflowNotFoundError("Linked match or item report not found.")

        result = await self._verifier.grade_submission(
            challenge=challenge,
            found_report=found_rep,
            submission=submission,
        )

        updated_challenge = challenge.model_copy(
            update={
                "status": result.verdict,
                "confidence_score": result.confidence_score,
                "verdict_reasoning": result.reasoning,
                "evaluated_at": result.evaluated_at,
            }
        )
        await self._repo.save_challenge(updated_challenge)

        if result.verdict == "verified":
            match = match.model_copy(update={"status": "verified"})
            await self._repo.save_match(match)
            lost_rep = await self._notifier.transition_status(
                lost_rep, ItemStatus.VERIFIED
            )
            found_rep = await self._notifier.transition_status(
                found_rep, ItemStatus.VERIFIED
            )
            await self._notifier.notify_parties(
                lost_report=lost_rep,
                found_report=found_rep,
                item_status=ItemStatus.VERIFIED,
                title="Ownership Verified",
                lost_message=(
                    f"Ownership verified ({int(result.confidence_score * 100)}% confidence). "
                    "You can now arrange a safe handover."
                ),
                found_message=(
                    f"Claimant verified ({int(result.confidence_score * 100)}% confidence) "
                    f"for '{found_rep.title}'. Ready to arrange handover."
                ),
                match_id=match.id,
            )
        elif result.verdict == "rejected":
            match = match.model_copy(update={"status": "rejected"})
            await self._repo.save_match(match)
            lost_rep = await self._notifier.transition_status(
                lost_rep, ItemStatus.MATCHED
            )
            found_rep = await self._notifier.transition_status(
                found_rep, ItemStatus.MATCHED
            )
            await self._notifier.notify_parties(
                lost_report=lost_rep,
                found_report=found_rep,
                item_status=ItemStatus.MATCHED,
                title="Verification Unsuccessful",
                lost_message="Verification answers did not sufficiently match the found item.",
                found_message="Claimant did not pass ownership verification.",
                match_id=match.id,
            )
        else:
            await self._notifier.notify_parties(
                lost_report=lost_rep,
                found_report=found_rep,
                item_status=ItemStatus.VERIFICATION_PENDING,
                title="Verification Needs Review",
                lost_message="Your answers partially matched. Please review details or retry.",
                found_message="Claimant answers require review before handover.",
                match_id=match.id,
            )

        for rid in (lost_rep.id, found_rep.id):
            await self._trace(
                rid,
                self._verifier.name,
                "grade_answers",
                f"Verdict: {result.verdict} (confidence: {result.confidence_score:.2f}).",
                {
                    "challenge_id": challenge.id,
                    "confidence_score": result.confidence_score,
                    "reasoning": result.reasoning,
                },
            )

        return result

    async def arrange_handover(
        self, match_id: str, request: HandoverRequest
    ) -> MatchCandidate:
        """Move a verified match to Handover Arranged and notify both parties."""
        match = await self._repo.get_match(match_id)
        if match is None:
            raise WorkflowNotFoundError(f"Match '{match_id}' not found.")
        if match.status != "verified":
            raise WorkflowStateError(
                "Ownership must be verified before arranging handover."
            )

        lost_rep = await self._repo.get_report(match.lost_report_id)
        found_rep = await self._repo.get_report(match.found_report_id)
        if lost_rep is None or found_rep is None:
            raise WorkflowNotFoundError("Linked reports not found.")

        place = sanitize_text(request.meeting_place, 200)
        notes = sanitize_text(request.notes, 500)

        lost_rep = await self._notifier.transition_status(
            lost_rep, ItemStatus.HANDOVER_ARRANGED
        )
        found_rep = await self._notifier.transition_status(
            found_rep, ItemStatus.HANDOVER_ARRANGED
        )

        note_suffix = f" Notes: {notes}" if notes else ""
        await self._notifier.notify_parties(
            lost_report=lost_rep,
            found_report=found_rep,
            item_status=ItemStatus.HANDOVER_ARRANGED,
            title="Handover Arranged",
            lost_message=(
                f"Meet {found_rep.reporter_name} at '{place}' to recover '{lost_rep.title}'.{note_suffix}"
            ),
            found_message=(
                f"Meet {lost_rep.reporter_name} at '{place}' to return '{found_rep.title}'.{note_suffix}"
            ),
            match_id=match.id,
        )

        for rid in (lost_rep.id, found_rep.id):
            await self._trace(
                rid,
                self._notifier.name,
                "arrange_handover",
                f"Handover arranged at '{place}'.",
                {"match_id": match.id, "meeting_place": place},
            )

        return match

    async def mark_recovered(self, match_id: str) -> MatchCandidate:
        """Mark both matched reports as Recovered and log completion."""
        match = await self._repo.get_match(match_id)
        if match is None:
            raise WorkflowNotFoundError(f"Match '{match_id}' not found.")

        lost_rep = await self._repo.get_report(match.lost_report_id)
        found_rep = await self._repo.get_report(match.found_report_id)
        if lost_rep is None or found_rep is None:
            raise WorkflowNotFoundError("Linked reports not found.")

        lost_rep = await self._notifier.transition_status(
            lost_rep, ItemStatus.RECOVERED
        )
        found_rep = await self._notifier.transition_status(
            found_rep, ItemStatus.RECOVERED
        )

        await self._notifier.notify_parties(
            lost_report=lost_rep,
            found_report=found_rep,
            item_status=ItemStatus.RECOVERED,
            title="Item Recovered",
            lost_message=f"'{lost_rep.title}' has been marked Recovered. Case closed!",
            found_message=f"Thank you! '{found_rep.title}' has been marked Recovered.",
            match_id=match.id,
        )

        for rid in (lost_rep.id, found_rep.id):
            await self._trace(
                rid,
                self._notifier.name,
                "mark_recovered",
                "Item recovery confirmed; case closed.",
                {"match_id": match.id},
            )

        return match

