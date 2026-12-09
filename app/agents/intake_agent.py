"""Intake Agent: analyzes item photos and descriptions into structured attributes."""

import hashlib

from app.db import RecordRepository
from app.models import IntakeAttributes
from app.services.gemini_client import GeminiService
from app.services.sanitizer import sanitize_text


class IntakeAgent:
    """Extracts structured attributes and private verification clues with caching."""

    name = "IntakeAgent"

    def __init__(self, repo: RecordRepository, gemini: GeminiService) -> None:
        self._repo = repo
        self._gemini = gemini

    @property
    def is_live(self) -> bool:
        """Return True when backed by live Gemini credentials rather than offline fallback."""
        return bool(getattr(self._gemini, "is_live", True))

    @staticmethod
    def compute_cache_key(
        title: str, description: str, image_hash: str | None
    ) -> str:
        """Build deterministic SHA-256 key to avoid duplicate Gemini intake calls."""
        normalized = (
            f"{image_hash or 'no-image'}|"
            f"{sanitize_text(title, 120).lower()}|"
            f"{sanitize_text(description, 2000).lower()}"
        )
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    async def analyze(
        self,
        title: str,
        description: str,
        image_bytes: bytes | None = None,
        image_mime: str | None = None,
        image_hash: str | None = None,
    ) -> tuple[IntakeAttributes, bool]:
        """Return (IntakeAttributes, cache_hit) using cached result when available."""
        cache_key = self.compute_cache_key(title, description, image_hash)
        cached = await self._repo.get_cached_intake(cache_key)
        if cached is not None:
            return cached, True

        attrs = await self._gemini.analyze_item(
            title=sanitize_text(title, 120),
            description=sanitize_text(description, 2000),
            image_bytes=image_bytes,
            image_mime=image_mime,
        )
        await self._repo.set_cached_intake(cache_key, attrs)
        return attrs, False

