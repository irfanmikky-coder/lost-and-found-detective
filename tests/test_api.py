"""API integration tests using FastAPI TestClient and mocked Gemini."""

import io
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from tests.test_agents import FakeGeminiService


def _make_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (400, 300), color=(110, 70, 40))
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_seeded_demo_mode_works_offline() -> None:
    """Verify seeded demo mode populates reports, matches, notifications, and traces."""
    settings = Settings(storage_backend="memory", seed_demo_data=True, gemini_api_key="")
    app = create_app(settings=settings)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["gemini_mode"] == "offline_fallback"

        reports = client.get("/api/reports").json()
        assert len(reports) == 4
        # Ensure private_details are never exposed in /api/reports
        assert all(r["private_details"] is None for r in reports)

        matches = client.get("/api/matches").json()
        assert len(matches) >= 1

        traces = client.get("/api/traces").json()
        assert len(traces) >= 4

        notifications = client.get("/api/notifications").json()
        assert len(notifications) >= 2


def test_full_api_workflow_with_image_upload_and_recovery() -> None:
    """Test POST /api/reports with image upload -> verify -> handover -> recover."""
    settings = Settings(
        storage_backend="memory",
        seed_demo_data=False,
        rate_limit_per_minute=30,
        match_threshold=0.55,
    )
    app = create_app(settings=settings, gemini_service=FakeGeminiService(similarity=0.92))
    now = datetime.now(timezone.utc)
    jpeg_bytes = _make_jpeg_bytes()

    with TestClient(app) as client:
        # 1. Submit found item with photo
        found_resp = client.post(
            "/api/reports",
            data={
                "report_type": "found",
                "title": "Found Brown Bellroy Wallet",
                "description": "Found brown wallet near library plaza with card 4421.",
                "latitude": "37.7750",
                "longitude": "-122.4190",
                "location_label": "Library Plaza",
                "occurred_at": (now - timedelta(hours=2)).isoformat(),
                "reporter_name": "Bob",
                "reporter_contact": "bob@example.com",
            },
            files={"image": ("wallet.jpg", jpeg_bytes, "image/jpeg")},
        )
        assert found_resp.status_code == 201
        found_data = found_resp.json()["report"]
        assert found_data["image_url"].startswith("/api/images/")

        # Verify uploaded image is retrievable
        img_resp = client.get(found_data["image_url"])
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/jpeg"

        # 2. Submit matching lost item
        lost_resp = client.post(
            "/api/reports",
            data={
                "report_type": "lost",
                "title": "Lost Brown Bellroy Wallet",
                "description": "Lost my brown leather Bellroy wallet near Library Plaza.",
                "latitude": "37.7751",
                "longitude": "-122.4191",
                "location_label": "Library Plaza",
                "occurred_at": (now - timedelta(hours=1)).isoformat(),
                "reporter_name": "Alice",
                "reporter_contact": "alice@example.com",
            },
        )
        assert lost_resp.status_code == 201
        lost_payload = lost_resp.json()
        assert len(lost_payload["matches"]) == 1
        assert len(lost_payload["challenges"]) == 1

        match_id = lost_payload["matches"][0]["id"]
        challenge = lost_payload["challenges"][0]

        # 3. Verify challenge endpoint omits private answers
        ch_resp = client.get(f"/api/verifications/{challenge['id']}")
        assert ch_resp.status_code == 200
        assert "4421" not in ch_resp.text

        # 4. Submit verification answers
        ver_resp = client.post(
            f"/api/verifications/{challenge['id']}/submit",
            json={
                "answers": [
                    {
                        "question_id": challenge["questions"][0]["id"],
                        "answer": "Ends in 4421",
                    },
                    {
                        "question_id": challenge["questions"][1]["id"],
                        "answer": "Blue library sticker",
                    },
                ]
            },
        )
        assert ver_resp.status_code == 200
        assert ver_resp.json()["verdict"] == "verified"

        # 5. Arrange handover and mark recovered
        ho_resp = client.post(
            f"/api/matches/{match_id}/handover",
            json={"meeting_place": "Library Security Desk", "notes": "5pm today"},
        )
        assert ho_resp.status_code == 200

        rec_resp = client.post(f"/api/matches/{match_id}/recover")
        assert rec_resp.status_code == 200

        lost_final = client.get(f"/api/reports/{lost_payload['report']['id']}").json()
        assert lost_final["status"] == "Recovered"


def test_api_rejects_bad_image_and_enforces_rate_limit() -> None:
    """Verify invalid uploads return 400 and exceeding rate limit returns 429."""
    settings = Settings(
        storage_backend="memory",
        seed_demo_data=False,
        rate_limit_per_minute=2,
    )
    app = create_app(settings=settings, gemini_service=FakeGeminiService())
    now = datetime.now(timezone.utc).isoformat()

    with TestClient(app) as client:
        bad_upload = client.post(
            "/api/reports",
            data={
                "report_type": "lost",
                "title": "Lost Phone",
                "description": "Black smartphone lost near transit stop.",
                "latitude": "37.77",
                "longitude": "-122.41",
                "location_label": "Transit Stop",
                "occurred_at": now,
                "reporter_name": "Eve",
                "reporter_contact": "eve@example.com",
            },
            files={"image": ("fake.jpg", b"not-a-real-image", "image/jpeg")},
            headers={"X-Forwarded-For": "198.51.100.77, 10.0.0.2"},
        )
        assert bad_upload.status_code == 400

        # 2nd request from same X-Forwarded-For succeeds (limit=2)
        ok_req = client.post(
            "/api/reports",
            data={
                "report_type": "lost",
                "title": "Lost Phone",
                "description": "Black smartphone lost near transit stop.",
                "latitude": "37.77",
                "longitude": "-122.41",
                "location_label": "Transit Stop",
                "occurred_at": now,
                "reporter_name": "Eve",
                "reporter_contact": "eve@example.com",
            },
            headers={"X-Forwarded-For": "198.51.100.77, 10.0.0.2"},
        )
        assert ok_req.status_code == 201

        # 3rd request from same X-Forwarded-For hits rate limit -> 429
        limited = client.post(
            "/api/reports",
            data={
                "report_type": "lost",
                "title": "Lost Phone",
                "description": "Black smartphone lost near transit stop.",
                "latitude": "37.77",
                "longitude": "-122.41",
                "location_label": "Transit Stop",
                "occurred_at": now,
                "reporter_name": "Eve",
                "reporter_contact": "eve@example.com",
            },
            headers={"X-Forwarded-For": "198.51.100.77, 10.0.0.2"},
        )
        assert limited.status_code == 429
        assert "Retry-After" in limited.headers


def test_frontend_static_and_accessibility_landmarks() -> None:
    """Verify static frontend loads cleanly with required WCAG/semantic landmarks."""
    settings = Settings(storage_backend="memory", seed_demo_data=True, gemini_api_key="")
    app = create_app(settings=settings)
    with TestClient(app) as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        html = index_resp.text
        for landmark in (
            "<header",
            "<nav",
            "<main",
            "<footer",
            'class="skip-link"',
            'aria-live="polite"',
            'role="alert"',
        ):
            assert landmark in html

        css_resp = client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert "prefers-reduced-motion" in css_resp.text
        assert ":focus-visible" in css_resp.text

        js_resp = client.get("/static/app.js")
        assert js_resp.status_code == 200
        assert "innerHTML" not in js_resp.text
