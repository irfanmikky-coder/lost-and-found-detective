"""FastAPI application entrypoint, REST endpoints, security middleware, and static UI."""

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from app.agents.intake_agent import IntakeAgent
from app.agents.matcher_agent import MatcherAgent
from app.agents.notifier_agent import InvalidStatusTransitionError, NotifierAgent
from app.agents.orchestrator import (
    AgentOrchestrator,
    WorkflowNotFoundError,
    WorkflowStateError,
)
from app.agents.verifier_agent import VerifierAgent
from app.config import Settings, get_settings
from app.db import (
    MediaStorage,
    RecordRepository,
    StorageBackendError,
    create_storage,
)
from app.models import (
    AgentTraceEntry,
    GeoLocation,
    HandoverRequest,
    ItemStatus,
    MatchCandidate,
    Notification,
    PublicItemReport,
    ReportCreate,
    ReportType,
    VerificationChallenge,
    VerificationResult,
    VerificationSubmission,
)
from app.services.gemini_client import (
    GeminiClient,
    GeminiService,
    GeminiServiceError,
)
from app.services.image_service import ImageValidationError, process_uploaded_image
from app.services.rate_limit import SlidingWindowRateLimiter, extract_client_ip
from app.services.seed import seed_demo_data

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    settings: Settings | None = None,
    gemini_service: GeminiService | None = None,
    repo: RecordRepository | None = None,
    media: MediaStorage | None = None,
) -> FastAPI:
    """Construct and configure the FastAPI application."""
    cfg = settings or get_settings()
    if repo is None or media is None:
        default_repo, default_media = create_storage(cfg)
        repo = repo or default_repo
        media = media or default_media

    gemini: GeminiService = gemini_service or GeminiClient(
        api_key=cfg.gemini_api_key,
        model_name=cfg.gemini_model,
    )
    intake_agent = IntakeAgent(repo=repo, gemini=gemini)
    matcher_agent = MatcherAgent(
        repo=repo,
        gemini=gemini,
        match_threshold=cfg.match_threshold,
        match_window_days=cfg.match_window_days,
    )
    verifier_agent = VerifierAgent(gemini=gemini)
    notifier_agent = NotifierAgent(
        repo=repo, enable_email=cfg.enable_email_notifications
    )
    orchestrator = AgentOrchestrator(
        repo=repo,
        media=media,
        intake_agent=intake_agent,
        matcher_agent=matcher_agent,
        verifier_agent=verifier_agent,
        notifier_agent=notifier_agent,
    )
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=cfg.rate_limit_per_minute, window_seconds=60
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if cfg.seed_demo_data:
            try:
                await seed_demo_data(repo, orchestrator)
            except Exception as exc:
                logger.warning(
                    "Demo seeding skipped during startup (%s)", type(exc).__name__
                )
        yield

    app = FastAPI(
        title=cfg.app_name,
        version="1.0.0",
        docs_url="/docs",
        redoc_url=None,
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.repo = repo
    app.state.media = media
    app.state.orchestrator = orchestrator
    app.state.rate_limiter = rate_limiter

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=()"
        )
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "img-src 'self' data: blob:; "
            "style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; "
            "connect-src 'self'; "
            "frame-ancestors 'none';"
        )
        if (
            request.url.scheme == "https"
            or request.headers.get("x-forwarded-proto", "").strip().lower() == "https"
        ):
            response.headers["Strict-Transport-Security"] = (
                "max-age=31536000; includeSubDomains"
            )
        return response

    @app.exception_handler(WorkflowNotFoundError)
    async def not_found_handler(
        _request: Request, exc: WorkflowNotFoundError
    ) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(WorkflowStateError)
    @app.exception_handler(InvalidStatusTransitionError)
    async def conflict_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(ImageValidationError)
    async def image_error_handler(
        _request: Request, exc: ImageValidationError
    ) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(GeminiServiceError)
    async def gemini_error_handler(
        _request: Request, exc: GeminiServiceError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code, content={"detail": str(exc)}
        )

    @app.exception_handler(StorageBackendError)
    async def storage_error_handler(
        _request: Request, exc: StorageBackendError
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        _request: Request, exc: Exception
    ) -> JSONResponse:
        logger.error("Unhandled server error: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "An unexpected internal error occurred."},
        )

    async def enforce_rate_limit(request: Request) -> None:
        client_ip = extract_client_ip(request)
        await rate_limiter.check(client_ip)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_frontend() -> Response:
        index_path = STATIC_DIR / "index.html"
        if index_path.exists():
            return FileResponse(index_path)
        return JSONResponse({"service": cfg.app_name, "status": "ok"})

    @app.get("/health", tags=["system"])
    async def health_check() -> dict[str, object]:
        """Return service health and active backend status."""
        return {
            "status": "ok",
            "service": cfg.app_name,
            "storage_backend": cfg.storage_backend,
            "gemini_model": cfg.gemini_model,
            "gemini_mode": "live" if cfg.gemini_api_key.strip() else "offline_fallback",
            "seed_demo_data": cfg.seed_demo_data,
        }

    @app.post(
        "/api/reports",
        status_code=status.HTTP_201_CREATED,
        tags=["reports"],
        dependencies=[Depends(enforce_rate_limit)],
    )
    async def create_report(
        report_type: Annotated[ReportType, Form()],
        title: Annotated[str, Form()],
        description: Annotated[str, Form()],
        latitude: Annotated[float, Form()],
        longitude: Annotated[float, Form()],
        location_label: Annotated[str, Form()],
        occurred_at: Annotated[datetime, Form()],
        reporter_name: Annotated[str, Form()],
        reporter_contact: Annotated[str, Form()],
        image: UploadFile | None = File(default=None),
    ) -> dict[str, object]:
        """Submit a lost or found report and run the autonomous agent pipeline."""
        try:
            payload = ReportCreate(
                report_type=report_type,
                title=title,
                description=description,
                location=GeoLocation(
                    latitude=latitude,
                    longitude=longitude,
                    label=location_label,
                ),
                occurred_at=occurred_at,
                reporter_name=reporter_name,
                reporter_contact=reporter_contact,
            )
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=exc.errors(include_url=False),
            ) from exc

        image_bytes: bytes | None = None
        image_mime: str | None = None
        image_hash: str | None = None
        if image is not None and image.filename:
            raw = await image.read(cfg.max_upload_bytes + 1)
            processed = process_uploaded_image(
                raw_bytes=raw,
                declared_content_type=image.content_type,
                max_bytes=cfg.max_upload_bytes,
            )
            image_bytes = processed.data
            image_mime = processed.content_type
            image_hash = processed.sha256

        outcome = await orchestrator.submit_report(
            payload=payload,
            image_bytes=image_bytes,
            image_mime=image_mime,
            image_hash=image_hash,
        )
        return {
            "report": outcome.report.to_public(reveal_private_details=False).model_dump(
                mode="json"
            ),
            "matches": [m.model_dump(mode="json") for m in outcome.matches],
            "challenges": [c.model_dump(mode="json") for c in outcome.challenges],
            "ai_mode": outcome.ai_mode,
        }

    @app.get("/api/reports", response_model=list[PublicItemReport], tags=["reports"])
    async def list_reports(
        report_type: ReportType | None = None,
        status_filter: ItemStatus | None = None,
    ) -> list[PublicItemReport]:
        """List lost and found reports with sanitized public projections."""
        reports = await repo.list_reports(
            report_type=report_type, status=status_filter
        )
        return [r.to_public(reveal_private_details=False) for r in reports]

    @app.get(
        "/api/reports/{report_id}",
        response_model=PublicItemReport,
        tags=["reports"],
    )
    async def get_report(report_id: str) -> PublicItemReport:
        """Fetch a single report by ID."""
        report = await repo.get_report(report_id)
        if report is None:
            raise WorkflowNotFoundError(f"Report '{report_id}' not found.")
        return report.to_public(reveal_private_details=False)

    @app.get("/api/images/{image_id}", tags=["media"])
    async def get_image(image_id: str) -> Response:
        """Serve stored normalized item photograph."""
        blob = await media.get_image(image_id)
        if blob is None:
            raise WorkflowNotFoundError(f"Image '{image_id}' not found.")
        data, content_type = blob
        return Response(
            content=data,
            media_type=content_type,
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.get("/api/matches", tags=["matches"])
    async def list_matches(report_id: str | None = None) -> list[dict[str, object]]:
        """List match candidates enriched with linked report summaries and challenges."""
        matches = (
            await repo.list_matches_for_report(report_id)
            if report_id
            else await repo.list_all_matches()
        )
        enriched: list[dict[str, object]] = []
        for match in matches:
            lost = await repo.get_report(match.lost_report_id)
            found = await repo.get_report(match.found_report_id)
            challenge = await repo.get_challenge_by_match(match.id)
            enriched.append(
                {
                    "match": match.model_dump(mode="json"),
                    "lost_report": lost.to_public().model_dump(mode="json")
                    if lost
                    else None,
                    "found_report": found.to_public().model_dump(mode="json")
                    if found
                    else None,
                    "challenge": challenge.model_dump(mode="json")
                    if challenge
                    else None,
                }
            )
        return enriched

    @app.get(
        "/api/verifications/{challenge_id}",
        response_model=VerificationChallenge,
        tags=["verification"],
    )
    async def get_verification(challenge_id: str) -> VerificationChallenge:
        """Retrieve ownership verification questions for a match."""
        challenge = await repo.get_challenge(challenge_id)
        if challenge is None:
            raise WorkflowNotFoundError(
                f"Verification challenge '{challenge_id}' not found."
            )
        return challenge

    @app.post(
        "/api/verifications/{challenge_id}/submit",
        response_model=VerificationResult,
        tags=["verification"],
        dependencies=[Depends(enforce_rate_limit)],
    )
    async def submit_verification(
        challenge_id: str, submission: VerificationSubmission
    ) -> VerificationResult:
        """Submit claimant answers for grading by the Verifier Agent."""
        return await orchestrator.submit_verification(challenge_id, submission)

    @app.post(
        "/api/matches/{match_id}/handover",
        response_model=MatchCandidate,
        tags=["recovery"],
        dependencies=[Depends(enforce_rate_limit)],
    )
    async def arrange_handover(
        match_id: str, handover: HandoverRequest
    ) -> MatchCandidate:
        """Arrange safe handover for a verified match."""
        return await orchestrator.arrange_handover(match_id, handover)

    @app.post(
        "/api/matches/{match_id}/recover",
        response_model=MatchCandidate,
        tags=["recovery"],
        dependencies=[Depends(enforce_rate_limit)],
    )
    async def mark_recovered(match_id: str) -> MatchCandidate:
        """Confirm item recovery and close the matched reports."""
        return await orchestrator.mark_recovered(match_id)

    @app.get(
        "/api/notifications",
        response_model=list[Notification],
        tags=["notifications"],
    )
    async def list_notifications(report_id: str | None = None) -> list[Notification]:
        """List in-app notifications, optionally filtered by report ID."""
        return await repo.list_notifications(report_id=report_id)

    @app.post(
        "/api/notifications/{notification_id}/read",
        response_model=Notification,
        tags=["notifications"],
        dependencies=[Depends(enforce_rate_limit)],
    )
    async def mark_notification_read(notification_id: str) -> Notification:
        """Mark a notification as read."""
        updated = await repo.mark_notification_read(notification_id)
        if updated is None:
            raise WorkflowNotFoundError(
                f"Notification '{notification_id}' not found."
            )
        return updated

    @app.get("/api/traces", response_model=list[AgentTraceEntry], tags=["traces"])
    async def list_traces(report_id: str | None = None) -> list[AgentTraceEntry]:
        """Return timestamped Agent Trace logs showing autonomous decisions."""
        return await repo.list_traces(report_id=report_id)

    return app


app = create_app()
