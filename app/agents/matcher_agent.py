"""Matcher Agent: scores opposite-type candidates by attributes, time, and location."""

from app.db import RecordRepository
from app.models import ItemReport, MatchCandidate, ReportType, ScoreBreakdown
from app.services.gemini_client import GeminiService
from app.services.geo import (
    hours_between,
    haversine_km,
    location_proximity_score,
    time_proximity_score,
)

WEIGHT_ATTRIBUTE = 0.50
WEIGHT_TIME = 0.25
WEIGHT_LOCATION = 0.25


class MatcherAgent:
    """Matches new reports against active opposite-type items within a time window."""

    name = "MatcherAgent"

    def __init__(
        self,
        repo: RecordRepository,
        gemini: GeminiService,
        match_threshold: float = 0.55,
        match_window_days: int = 30,
    ) -> None:
        self._repo = repo
        self._gemini = gemini
        self.match_threshold = match_threshold
        self.match_window_days = match_window_days

    async def find_matches(self, report: ItemReport) -> list[MatchCandidate]:
        """Score opposite-type reports and return candidates >= match_threshold."""
        candidates = await self._repo.list_active_opposite_reports(
            report_type=report.report_type,
            reference_time=report.occurred_at,
            window_days=self.match_window_days,
        )

        matches: list[MatchCandidate] = []
        for other in candidates:
            dist_km = haversine_km(
                report.location.latitude,
                report.location.longitude,
                other.location.latitude,
                other.location.longitude,
            )
            loc_score = location_proximity_score(dist_km)
            hrs_apart = hours_between(report.occurred_at, other.occurred_at)
            time_score = time_proximity_score(
                report.occurred_at,
                other.occurred_at,
                max_window_days=self.match_window_days,
            )

            sim_judgment = await self._gemini.score_similarity(report, other)
            attr_score = sim_judgment.similarity_score

            weighted = round(
                WEIGHT_ATTRIBUTE * attr_score
                + WEIGHT_TIME * time_score
                + WEIGHT_LOCATION * loc_score,
                4,
            )

            if weighted < self.match_threshold:
                continue

            if report.report_type == ReportType.LOST:
                lost_id, found_id = report.id, other.id
            else:
                lost_id, found_id = other.id, report.id

            breakdown = ScoreBreakdown(
                attribute_similarity=round(attr_score, 4),
                time_proximity=round(time_score, 4),
                location_proximity=round(loc_score, 4),
                weighted_total=weighted,
                distance_km=dist_km,
                hours_apart=hrs_apart,
                rationale=sim_judgment.rationale,
            )
            matches.append(
                MatchCandidate(
                    lost_report_id=lost_id,
                    found_report_id=found_id,
                    score_breakdown=breakdown,
                )
            )

        matches.sort(key=lambda m: m.score_breakdown.weighted_total, reverse=True)
        return matches

