# Lost & Found Detective

An AI-powered **Lost & Found** platform that autonomously matches lost and found items across images, descriptions, timestamps, and geographic coordinates, verifies ownership through non-leaking questions, notifies both parties, and coordinates item recovery through an observable multi-agent workflow.

---

## Problem Statement

Develop an AI-powered Lost & Found platform that intelligently matches lost and found items using images, descriptions, timestamps, and locations. The system autonomously identifies potential matches, verifies ownership through relevant questions, notifies users, and facilitates item recovery through an agentic workflow.

---

## Architecture

```mermaid
flowchart TD
    UI["Accessible Web UI (Semantic HTML, CSS, Vanilla JS)"] --> API["FastAPI REST API & Security Middleware"]
    API --> RL["Rate Limiter (X-Forwarded-For)"]
    API --> IMG["Image Validator & Pillow Compressor"]
    API --> ORCH["AgentOrchestrator"]

    ORCH --> INTAKE["IntakeAgent (Vision + Text JSON)"]
    ORCH --> MATCHER["MatcherAgent (50% AI + 25% Time + 25% Haversine)"]
    ORCH --> VERIFIER["VerifierAgent (Q&A Generation & Grading)"]
    ORCH --> NOTIFIER["NotifierAgent (State Machine & Alerts)"]

    INTAKE --> GEMINI["Google Gemini (google-genai SDK)"]
    MATCHER --> GEMINI
    VERIFIER --> GEMINI

    ORCH --> REPO["RecordRepository (Firestore or In-Memory Fallback)"]
    IMG --> MEDIA["MediaStorage (Google Cloud Storage or In-Memory)"]
```

---

## Cooperating Agents (`app/agents/`)

1. **Intake Agent (`intake_agent.py`)**: Sends uploaded photos (resized/compressed and EXIF-stripped) plus sanitized descriptions to Gemini and returns structured JSON (`category`, `colour`, `brand`, `distinguishing_marks`, `condition`, `summary`, and `private_details` for ownership verification). Results are cached by SHA-256 hash to prevent duplicate Gemini calls.
2. **Matcher Agent (`matcher_agent.py`)**: Queries active opposite-type reports within a configurable time window (`MATCH_WINDOW_DAYS`) and computes a weighted match score:
   - **50%** Attribute & description similarity (Gemini reasoning)
   - **25%** Time proximity decay
   - **25%** Geographic proximity via Haversine distance
   Returns candidates meeting `MATCH_THRESHOLD` with a full score breakdown.
3. **Verifier Agent (`verifier_agent.py`)**: Generates 2–3 ownership verification questions from the found item's `private_details` without revealing answers (backed by regex secret redaction), then grades claimant answers and returns a `confidence_score` and verdict (`verified`, `needs_review`, or `rejected`).
4. **Notifier Agent (`notifier_agent.py`)**: Enforces valid item lifecycle transitions (`Reported -> Matched -> Verification Pending -> Verified -> Handover Arranged -> Recovered`) and delivers dual-party in-app notifications (plus feature-flagged email logging via `ENABLE_EMAIL_NOTIFICATIONS`).
5. **Orchestrator (`orchestrator.py`)**: Autonomously executes `intake -> match -> verification setup -> notify`, drives verification grading, handover, and recovery, and persists timestamped `AgentTraceEntry` records for every decision.

---

## Google Services Used

- **Google Gemini (`google-genai`)**: Multimodal (image + text) structured extraction, semantic similarity scoring, verification question generation, and answer grading using `GEMINI_MODEL` (default `gemini-2.5-flash`).
- **Google Cloud Firestore**: Stores reports, match candidates, verification challenges, notifications, agent traces, and intake cache documents (`STORAGE_BACKEND=gcp`).
- **Google Cloud Storage**: Stores normalized, EXIF-stripped item photographs (`GCS_BUCKET_NAME`).
- **Google Cloud Run**: Hosts the containerized FastAPI application listening on `$PORT` (default `8080`).

---

## Local Setup & Running

### 1. Create a virtual environment and install pinned dependencies

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

For an instant **offline, zero-credential demo** (seeded text-only reports, matches, notifications, and agent traces):

```env
STORAGE_BACKEND=memory
SEED_DEMO_DATA=true
GEMINI_API_KEY=
```

To enable live Gemini multimodal reasoning, set `GEMINI_API_KEY` in `.env`.

### 3. Run the application locally

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
```

Open `http://localhost:8080` in your browser, or check `http://localhost:8080/health`.

---

## Testing & Coverage

All Gemini calls are mocked in the test suite so tests run cleanly offline:

```bash
pytest -v
pytest --cov=app --cov-report=term-missing
```

---

## Google Cloud Setup & Cloud Run Deployment

> **Persistence Note:** Use `STORAGE_BACKEND=gcp` (Firestore + GCS) for persistent multi-instance Cloud Run deployments. If deploying a **memory-only demo** (`STORAGE_BACKEND=memory`), pass `--max-instances=1` so all requests hit the same in-memory instance.

### 1. Set project variables

```bash
export PROJECT_ID="your-gcp-project-id"
export REGION="us-central1"
export SERVICE_NAME="lost-found-detective"
export BUCKET_NAME="${PROJECT_ID}-lost-found-media"
export SA_NAME="lost-found-runner"
export SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

gcloud config set project "${PROJECT_ID}"
```

### 2. Enable required APIs

```bash
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  firestore.googleapis.com \
  storage.googleapis.com
```

### 3. Create Firestore database, GCS bucket, and Service Account with IAM roles

```bash
# Create Native-mode Firestore database
gcloud firestore databases create \
  --location="${REGION}" \
  --type=firestore-native

# Create Cloud Storage bucket for uploaded item photos
gcloud storage buckets create "gs://${BUCKET_NAME}" \
  --location="${REGION}" \
  --uniform-bucket-level-access

# Create dedicated runtime service account
gcloud iam service-accounts create "${SA_NAME}" \
  --display-name="Lost & Found Detective Cloud Run SA"

# Grant Firestore read/write role
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/datastore.user"

# Grant Cloud Storage object admin role on the media bucket
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/storage.objectAdmin"
```

### 4. Deploy to Cloud Run (Persistent GCP Backend)

```bash
gcloud run deploy "${SERVICE_NAME}" \
  --source . \
  --region "${REGION}" \
  --service-account "${SA_EMAIL}" \
  --allow-unauthenticated \
  --set-env-vars "STORAGE_BACKEND=gcp,GCP_PROJECT_ID=${PROJECT_ID},GCS_BUCKET_NAME=${BUCKET_NAME},GEMINI_MODEL=gemini-2.5-flash,SEED_DEMO_DATA=true,GEMINI_API_KEY=YOUR_GEMINI_API_KEY"
```

### Alternative: Deploy Memory-Only Demo to Cloud Run

```bash
gcloud run deploy "${SERVICE_NAME}" \
  --source . \
  --region "${REGION}" \
  --max-instances=1 \
  --allow-unauthenticated \
  --set-env-vars "STORAGE_BACKEND=memory,SEED_DEMO_DATA=true,GEMINI_MODEL=gemini-2.5-flash"
```

---

## Security Highlights

- **No hardcoded secrets**: All keys and environment settings read via Pydantic `BaseSettings` from environment variables.
- **Strict input & upload validation**: `extra="forbid"` Pydantic v2 models, text sanitization, 5 MB max upload limit, strict MIME + magic-byte verification (`jpeg`/`png`/`webp`), EXIF metadata stripping, and Pillow resizing.
- **Prompt-injection protection**: Untrusted user strings are sanitized and enclosed inside `<untrusted_data>` XML delimiters with explicit system instructions to ignore embedded directives, and model outputs are validated against strict Pydantic schemas.
- **Private detail isolation**: `private_details` and full contact info are stripped from public report/challenge endpoints.
- **Cloud Run-aware rate limiting**: Sliding-window per-IP rate limiter reads the first entry of `X-Forwarded-For` and falls back to the direct client host.
- **HTTP security headers & safe errors**: `CSP`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, and `Permissions-Policy` on all responses; unhandled errors return generic HTTP 500 JSON without stack traces.

---

## Accessibility Highlights

- Semantic HTML5 landmarks (`header`, `nav`, `main`, `footer`) and a skip-to-main-content link.
- Explicit `<label>` associations, `aria-describedby` hints, `aria-live="polite"` status updates, and `role="alert"` error announcements.
- Full keyboard navigation across tabs (`ArrowLeft` / `ArrowRight`) and high-contrast `:focus-visible` outlines.
- WCAG AA colour contrast, responsive layout, descriptive `alt` text on item images, and `prefers-reduced-motion` support.

