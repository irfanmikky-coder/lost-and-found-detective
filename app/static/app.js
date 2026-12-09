"use strict";

const state = {
  reports: [],
  matches: [],
  notifications: [],
  traces: [],
};

const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

function setStatusBanner(message) {
  const live = document.getElementById("live-status");
  const err = document.getElementById("live-error");
  err.hidden = true;
  live.textContent = message;
  live.hidden = !message;
}

function setErrorBanner(message) {
  const err = document.getElementById("live-error");
  err.textContent = message;
  err.hidden = !message;
}

function activateTab(targetTab) {
  tabs.forEach((tab) => {
    const selected = tab === targetTab;
    tab.setAttribute("aria-selected", String(selected));
    const panelId = tab.getAttribute("aria-controls");
    const panel = document.getElementById(panelId);
    if (panel) {
      panel.hidden = !selected;
    }
  });
}

tabs.forEach((tab, idx) => {
  tab.addEventListener("click", () => activateTab(tab));
  tab.addEventListener("keydown", (event) => {
    if (event.key === "ArrowRight") {
      event.preventDefault();
      const next = tabs[(idx + 1) % tabs.length];
      next.focus();
      activateTab(next);
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
      prev.focus();
      activateTab(prev);
    }
  });
});

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function formatDate(isoStr) {
  try {
    return new Date(isoStr).toLocaleString();
  } catch {
    return isoStr;
  }
}

function statusBadgeClass(status) {
  if (status === "Verified" || status === "Handover Arranged" || status === "Recovered") {
    return "badge badge-verified";
  }
  return "badge badge-status";
}

async function fetchJson(url, options) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof data.detail === "string"
      ? data.detail
      : Array.isArray(data.detail)
        ? data.detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
        : `Request failed (${res.status})`;
    throw new Error(detail);
  }
  return data;
}

async function loadHealth() {
  try {
    const health = await fetchJson("/health");
    document.getElementById("pill-storage").textContent = `Storage: ${health.storage_backend}`;
    document.getElementById("pill-gemini").textContent =
      health.gemini_mode === "live"
        ? `Gemini: ${health.gemini_model}`
        : "Gemini: Offline Demo Mode";
  } catch {
    document.getElementById("pill-storage").textContent = "Storage: error";
  }
}

async function refreshAll() {
  try {
    const typeFilter = document.getElementById("filter-report-type").value;
    const reportsUrl = typeFilter ? `/api/reports?report_type=${encodeURIComponent(typeFilter)}` : "/api/reports";
    const traceFilter = document.getElementById("filter-trace-report").value;
    const tracesUrl = traceFilter ? `/api/traces?report_id=${encodeURIComponent(traceFilter)}` : "/api/traces";

    const [reports, matches, notifications, traces] = await Promise.all([
      fetchJson(reportsUrl),
      fetchJson("/api/matches"),
      fetchJson("/api/notifications"),
      fetchJson(tracesUrl),
    ]);

    state.reports = reports;
    state.matches = matches;
    state.notifications = notifications;
    state.traces = traces;

    updateCounts();
    populateTraceFilter(reports);
    renderReports();
    renderMatches();
    renderNotifications();
    renderTraces();
  } catch (err) {
    setErrorBanner(err.message);
  }
}

function updateCounts() {
  document.getElementById("count-reports").textContent = String(state.reports.length);
  document.getElementById("count-matches").textContent = String(state.matches.length);
  const unread = state.notifications.filter((n) => !n.read).length;
  document.getElementById("count-notifications").textContent = String(unread || state.notifications.length);
  document.getElementById("count-traces").textContent = String(state.traces.length);
}

function populateTraceFilter(reports) {
  const select = document.getElementById("filter-trace-report");
  const current = select.value;
  while (select.options.length > 1) {
    select.remove(1);
  }
  reports.forEach((rep) => {
    const opt = document.createElement("option");
    opt.value = rep.id;
    opt.textContent = `${rep.report_type.toUpperCase()}: ${rep.title}`;
    select.appendChild(opt);
  });
  select.value = current;
}

function renderReports() {
  const container = document.getElementById("reports-list");
  container.replaceChildren();
  if (!state.reports.length) {
    container.appendChild(el("p", "card", "No reports yet. Submit a lost or found item to begin."));
    return;
  }

  state.reports.forEach((rep) => {
    const card = el("article", "card");
    if (rep.image_url) {
      const img = document.createElement("img");
      img.className = "item-thumb";
      img.src = rep.image_url;
      img.alt = `Photo of ${rep.title}`;
      card.appendChild(img);
    }

    const meta = el("div", "card-meta");
    meta.appendChild(
      el("span", rep.report_type === "lost" ? "badge badge-lost" : "badge badge-found", rep.report_type.toUpperCase())
    );
    meta.appendChild(el("span", statusBadgeClass(rep.status), rep.status));
    card.appendChild(meta);

    card.appendChild(el("h3", "", rep.title));
    card.appendChild(el("p", "", rep.description));
    card.appendChild(el("p", "field-hint", `Location: ${rep.location.label} · ${formatDate(rep.occurred_at)}`));
    card.appendChild(el("p", "field-hint", `Reporter: ${rep.reporter_name} (${rep.reporter_contact_masked})`));

    if (rep.intake) {
      const chips = el("div", "chip-list");
      chips.appendChild(el("span", "chip", `Category: ${rep.intake.category}`));
      chips.appendChild(el("span", "chip", `Colour: ${rep.intake.colour}`));
      chips.appendChild(el("span", "chip", `Brand: ${rep.intake.brand}`));
      card.appendChild(chips);
    }

    const traceBtn = el("button", "btn-secondary btn-sm", "View Agent Trace");
    traceBtn.type = "button";
    traceBtn.style.marginTop = "0.75rem";
    traceBtn.addEventListener("click", async () => {
      document.getElementById("filter-trace-report").value = rep.id;
      await refreshAll();
      activateTab(document.getElementById("tab-traces"));
    });
    card.appendChild(traceBtn);

    container.appendChild(card);
  });
}

function renderMatches() {
  const container = document.getElementById("matches-list");
  container.replaceChildren();
  if (!state.matches.length) {
    container.appendChild(el("p", "card", "No match candidates yet. When a lost and found item align, matches appear here automatically."));
    return;
  }

  state.matches.forEach((item) => {
    const { match, lost_report: lost, found_report: found, challenge } = item;
    const bd = match.score_breakdown;
    const card = el("article", "card");

    const meta = el("div", "card-meta");
    meta.appendChild(el("span", "badge badge-found", `Overall Match: ${Math.round(bd.weighted_total * 100)}%`));
    meta.appendChild(el("span", statusBadgeClass(lost ? lost.status : "Matched"), `Match Status: ${match.status}`));
    card.appendChild(meta);

    const heading = el(
      "h3",
      "",
      `${lost ? lost.title : match.lost_report_id} ↔ ${found ? found.title : match.found_report_id}`
    );
    card.appendChild(heading);
    card.appendChild(el("p", "", bd.rationale));
    card.appendChild(
      el("p", "field-hint", `Distance: ${bd.distance_km.toFixed(2)} km · Time gap: ${bd.hours_apart.toFixed(1)} hrs`)
    );

    const bars = el("div", "score-bars");
    [
      ["Attribute Similarity (50%)", `${Math.round(bd.attribute_similarity * 100)}%`],
      ["Time Proximity (25%)", `${Math.round(bd.time_proximity * 100)}%`],
      ["Location Proximity (25%)", `${Math.round(bd.location_proximity * 100)}%`],
    ].forEach(([labelText, valText]) => {
      const m = el("div", "score-metric");
      m.appendChild(el("span", "score-metric-label", labelText));
      m.appendChild(el("span", "score-metric-value", valText));
      bars.appendChild(m);
    });
    card.appendChild(bars);

    if (challenge && challenge.status !== "verified") {
      const qBox = el("div", "sub-panel");
      qBox.appendChild(el("h4", "", "Ownership Verification Questions (Verifier Agent)"));
      const form = document.createElement("form");
      form.className = "stack-list";

      challenge.questions.forEach((q, i) => {
        const field = el("div", "field");
        const lbl = document.createElement("label");
        const inputId = `ans-${challenge.id}-${i}`;
        lbl.setAttribute("for", inputId);
        lbl.textContent = `Q${i + 1}: ${q.prompt}`;
        const inp = document.createElement("input");
        inp.type = "text";
        inp.id = inputId;
        inp.required = true;
        inp.dataset.qid = q.id;
        inp.placeholder = "Enter specific ownership detail…";
        field.appendChild(lbl);
        field.appendChild(inp);
        form.appendChild(field);
      });

      const submitBtn = el("button", "btn-primary", "Verify Ownership");
      submitBtn.type = "submit";
      form.appendChild(submitBtn);

      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        setErrorBanner("");
        const answers = Array.from(form.querySelectorAll("input[data-qid]")).map((inp) => ({
          question_id: inp.dataset.qid,
          answer: inp.value.trim(),
        }));
        try {
          const result = await fetchJson(`/api/verifications/${encodeURIComponent(challenge.id)}/submit`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ answers }),
          });
          setStatusBanner(
            `Verification verdict: ${result.verdict.toUpperCase()} (${Math.round(result.confidence_score * 100)}% confidence). ${result.reasoning}`
          );
          await refreshAll();
        } catch (err) {
          setErrorBanner(err.message);
        }
      });

      qBox.appendChild(form);
      card.appendChild(qBox);
    }

    if (challenge && challenge.status === "verified" && lost && lost.status !== "Recovered") {
      const recoveryBox = el("div", "sub-panel");
      recoveryBox.appendChild(el("h4", "", "Ownership Verified — Recovery & Handover"));
      if (challenge.verdict_reasoning) {
        recoveryBox.appendChild(el("p", "field-hint", challenge.verdict_reasoning));
      }

      if (lost.status === "Verified") {
        const hoForm = document.createElement("form");
        hoForm.className = "stack-list";
        const placeField = el("div", "field");
        const placeLbl = document.createElement("label");
        const placeId = `ho-place-${match.id}`;
        placeLbl.setAttribute("for", placeId);
        placeLbl.textContent = "Safe Meeting Place";
        const placeInput = document.createElement("input");
        placeInput.id = placeId;
        placeInput.type = "text";
        placeInput.required = true;
        placeInput.placeholder = "e.g. Main Library Security Desk, 4:00 PM";
        placeField.appendChild(placeLbl);
        placeField.appendChild(placeInput);
        hoForm.appendChild(placeField);

        const hoBtn = el("button", "btn-primary", "Arrange Safe Handover");
        hoBtn.type = "submit";
        hoForm.appendChild(hoBtn);

        hoForm.addEventListener("submit", async (e) => {
          e.preventDefault();
          try {
            await fetchJson(`/api/matches/${encodeURIComponent(match.id)}/handover`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ meeting_place: placeInput.value.trim(), notes: "" }),
            });
            setStatusBanner("Handover arranged! Both parties have been notified.");
            await refreshAll();
          } catch (err) {
            setErrorBanner(err.message);
          }
        });
        recoveryBox.appendChild(hoForm);
      }

      const recBtn = el("button", "btn-secondary", "Confirm Item Recovered");
      recBtn.type = "button";
      recBtn.style.marginTop = "0.6rem";
      recBtn.addEventListener("click", async () => {
        try {
          await fetchJson(`/api/matches/${encodeURIComponent(match.id)}/recover`, { method: "POST" });
          setStatusBanner("Item marked Recovered! Case closed and parties notified.");
          await refreshAll();
        } catch (err) {
          setErrorBanner(err.message);
        }
      });
      recoveryBox.appendChild(recBtn);
      card.appendChild(recoveryBox);
    }

    container.appendChild(card);
  });
}

function renderNotifications() {
  const container = document.getElementById("notifications-list");
  container.replaceChildren();
  if (!state.notifications.length) {
    container.appendChild(el("p", "card", "No notifications yet."));
    return;
  }

  state.notifications.forEach((ntf) => {
    const card = el("article", ntf.read ? "card" : "card unread-card");
    const meta = el("div", "card-meta");
    meta.appendChild(el("span", statusBadgeClass(ntf.item_status), ntf.item_status));
    meta.appendChild(el("span", "field-hint", `${ntf.recipient_name} · ${formatDate(ntf.created_at)}`));
    card.appendChild(meta);
    card.appendChild(el("h3", "", ntf.title));
    card.appendChild(el("p", "", ntf.message));

    if (!ntf.read) {
      const btn = el("button", "btn-secondary btn-sm", "Mark as Read");
      btn.type = "button";
      btn.addEventListener("click", async () => {
        try {
          await fetchJson(`/api/notifications/${encodeURIComponent(ntf.id)}/read`, { method: "POST" });
          await refreshAll();
        } catch (err) {
          setErrorBanner(err.message);
        }
      });
      card.appendChild(btn);
    }
    container.appendChild(card);
  });
}

function renderTraces() {
  const container = document.getElementById("traces-list");
  container.replaceChildren();
  if (!state.traces.length) {
    container.appendChild(el("li", "card", "No agent trace entries recorded yet."));
    return;
  }

  state.traces.forEach((entry) => {
    const li = el("li", "trace-item");
    const meta = el("div", "card-meta");
    meta.appendChild(el("span", "badge badge-found", `${entry.agent_name} · ${entry.step}`));
    meta.appendChild(el("span", "field-hint", formatDate(entry.timestamp)));
    li.appendChild(meta);
    li.appendChild(el("p", "", entry.decision));
    const detailKeys = Object.keys(entry.details || {});
    if (detailKeys.length) {
      const chips = el("div", "chip-list");
      detailKeys.forEach((k) => {
        chips.appendChild(el("span", "chip", `${k}: ${entry.details[k]}`));
      });
      li.appendChild(chips);
    }
    container.appendChild(li);
  });
}

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.getElementById("input-location-label").value = btn.dataset.label;
    document.getElementById("input-latitude").value = btn.dataset.lat;
    document.getElementById("input-longitude").value = btn.dataset.lon;
  });
});

document.getElementById("input-image").addEventListener("change", (event) => {
  const file = event.target.files[0];
  const wrap = document.getElementById("image-preview-wrap");
  const img = document.getElementById("image-preview");
  if (!file) {
    wrap.hidden = true;
    img.src = "";
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    img.src = String(reader.result || "");
    wrap.hidden = false;
  };
  reader.readAsDataURL(file);
});

document.getElementById("report-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  setErrorBanner("");
  setStatusBanner("");
  const form = event.currentTarget;
  const submitBtn = document.getElementById("submit-report-btn");

  const occurredInput = document.getElementById("input-occurred").value;
  if (!form.reportValidity() || !occurredInput) {
    setErrorBanner("Please complete all required fields before submitting.");
    return;
  }

  const formData = new FormData(form);
  formData.set("occurred_at", new Date(occurredInput).toISOString());

  submitBtn.disabled = true;
  submitBtn.textContent = "Running AI Agents…";
  try {
    const result = await fetchJson("/api/reports", {
      method: "POST",
      body: formData,
    });
    const matchCount = (result.matches || []).length;
    const isOffline = result.ai_mode === "offline_fallback";
    const prefix = isOffline
      ? "Report saved using OFFLINE HEURISTIC FALLBACK (GEMINI_API_KEY not configured)."
      : "Report submitted and analyzed by Google Gemini AI!";
    setStatusBanner(
      matchCount > 0
        ? `${prefix} Found ${matchCount} potential match(es) and generated verification questions.`
        : `${prefix} No opposite-type match yet.`
    );
    form.reset();
    document.getElementById("image-preview-wrap").hidden = true;
    setDefaultOccurredAt();
    await refreshAll();
    activateTab(document.getElementById(matchCount > 0 ? "tab-matches" : "tab-reports"));
  } catch (err) {
    setErrorBanner(err.message);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Submit & Run Autonomous Agents";
  }
});

document.getElementById("filter-report-type").addEventListener("change", refreshAll);
document.getElementById("filter-trace-report").addEventListener("change", refreshAll);
document.getElementById("refresh-all-btn").addEventListener("click", refreshAll);

function setDefaultOccurredAt() {
  const now = new Date();
  now.setMinutes(now.getMinutes() - now.getTimezoneOffset());
  document.getElementById("input-occurred").value = now.toISOString().slice(0, 16);
}

setDefaultOccurredAt();
loadHealth();
refreshAll();

