"""Verifier Agent: generates non-leaking ownership questions and grades answers."""

import re

from app.models import (
    ItemReport,
    MatchCandidate,
    VerificationChallenge,
    VerificationQuestion,
    VerificationResult,
    VerificationSubmission,
)
from app.services.gemini_client import GeminiService
from app.services.sanitizer import sanitize_text


class VerifierAgent:
    """Handles ownership verification Q&A without exposing private item details."""

    name = "VerifierAgent"

    def __init__(self, gemini: GeminiService) -> None:
        self._gemini = gemini

    async def create_challenge(
        self,
        match: MatchCandidate,
        lost_report: ItemReport,
        found_report: ItemReport,
    ) -> VerificationChallenge:
        """Generate 2-3 ownership verification questions from found item's private details."""
        payload = await self._gemini.generate_verification_questions(
            found_report=found_report,
            lost_report=lost_report,
        )
        private_details = (
            found_report.intake.private_details if found_report.intake else []
        )
        safe_questions = [
            VerificationQuestion(
                prompt=_redact_leaked_tokens(
                    sanitize_text(q_text, max_length=300), private_details
                )
            )
            for q_text in payload.questions[:3]
        ]
        return VerificationChallenge(
            match_id=match.id,
            lost_report_id=lost_report.id,
            found_report_id=found_report.id,
            questions=safe_questions,
        )

    async def grade_submission(
        self,
        challenge: VerificationChallenge,
        found_report: ItemReport,
        submission: VerificationSubmission,
    ) -> VerificationResult:
        """Grade claimant answers against found item's private details."""
        prompt_by_id = {q.id: q.prompt for q in challenge.questions}
        qa_pairs: list[tuple[str, str]] = []
        for ans_item in submission.answers:
            q_prompt = prompt_by_id.get(ans_item.question_id)
            if q_prompt is None:
                raise ValueError(
                    f"Unknown question_id '{ans_item.question_id}' for challenge."
                )
            qa_pairs.append((q_prompt, sanitize_text(ans_item.answer, max_length=500)))

        judgment = await self._gemini.grade_verification(
            found_report=found_report,
            qa_pairs=qa_pairs,
        )
        return VerificationResult(
            challenge_id=challenge.id,
            match_id=challenge.match_id,
            confidence_score=judgment.confidence_score,
            verdict=judgment.verdict,
            reasoning=sanitize_text(judgment.reasoning, max_length=500),
        )


def _redact_leaked_tokens(question: str, private_details: list[str]) -> str:
    """Defense-in-depth guard ensuring numeric/quoted secrets aren't leaked in prompts."""
    cleaned = question
    for detail in private_details:
        # Redact specific 3+ digit numbers (e.g. transit card last 4 digits, PINs, serials)
        for digits in re.findall(r"\b\d{3,}\b", detail):
            cleaned = re.sub(rf"\b{re.escape(digits)}\b", "[redacted]", cleaned)
    return cleaned

