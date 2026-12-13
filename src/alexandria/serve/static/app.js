(() => {
  "use strict";

  const state = {
    authMode: "none",
    caller: null,
    subjects: [],
    activeTab: "search",
    activeSubtab: "changes",
    docSubject: "",
    docsCache: [],
    unitsCache: [],
    unitsTotal: 0,
    unitsLimit: 100,
    unitsFilterTimer: null,
    inboxData: null,
    lintLoaded: false,
    pendingItems: [],
    pendingTotal: 0,
    readyCount: 0,
    pendingLimit: 100,
    factoryData: null,
    jobState: null,
    jobPollTimer: null,
    settingsData: null,
  };

  const $ = (id) => document.getElementById(id);

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add("hidden"), 3200);
  }

  async function apiFetch(url, opts = {}) {
    const { headers: optHeaders = {}, ...rest } = opts;
    const headers = { ...optHeaders };
    if (rest.body !== undefined && !("Content-Type" in headers)) {
      headers["Content-Type"] = "application/json";
    }
    const res = await fetch(url, {
      credentials: "same-origin",
      ...rest,
      headers,
    });
    if (res.status === 401) {
      if (state.authMode === "api_keys") {
        $("auth-gate").classList.remove("hidden");
      }
      throw new Error("Authentication required");
    }
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = { detail: text };
    }
    if (!res.ok) {
      throw new Error((data && data.detail) || `HTTP ${res.status}`);
    }
    return data;
  }

  async function apiFetchWithHeaders(url, opts = {}) {
    const { headers: optHeaders = {}, ...rest } = opts;
    const headers = { ...optHeaders };
    if (rest.body !== undefined && !("Content-Type" in headers)) {
      headers["Content-Type"] = "application/json";
    }
    const res = await fetch(url, {
      credentials: "same-origin",
      ...rest,
      headers,
    });
    if (res.status === 401) {
      if (state.authMode === "api_keys") {
        $("auth-gate").classList.remove("hidden");
      }
      throw new Error("Authentication required");
    }
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = { detail: text };
    }
    if (!res.ok) {
      throw new Error((data && data.detail) || `HTTP ${res.status}`);
    }
    return { data, headers: res.headers };
  }

  function isReviewer() {
    return state.caller && (state.caller.role === "reviewer" || state.caller.role === "admin");
  }

  function isAdmin() {
    return state.caller && state.caller.role === "admin";
  }

  function renderSafeMarkdown(raw) {
    const lines = String(raw || "").replace(/\u0000/g, "").split(/\r?\n/);
    const out = [];
    let inCode = false;
    let codeLines = [];
    for (const line of lines) {
      if (line.trimStart().startsWith("```")) {
        if (inCode) {
          out.push(`<pre class="code-box">${esc(codeLines.join("\n"))}</pre>`);
          codeLines = [];
          inCode = false;
        } else {
          inCode = true;
        }
        continue;
      }
      if (inCode) {
        codeLines.push(line);
        continue;
      }
      let safeLine = esc(line)
        .replace(/`([^`\n]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
      if (safeLine.startsWith("### ")) {
        safeLine = `<h4>${safeLine.slice(4)}</h4>`;
      } else if (safeLine.startsWith("## ")) {
        safeLine = `<h3>${safeLine.slice(3)}</h3>`;
      } else if (safeLine.startsWith("# ")) {
        safeLine = `<h2>${safeLine.slice(2)}</h2>`;
      }
      out.push(safeLine);
    }
    if (inCode) {
      out.push(`<pre class="code-box">${esc(codeLines.join("\n"))}</pre>`);
    }
    return out.join("\n");
  }

  function badgeHtml(label, cls = "") {
    return `<span class="badge ${cls}">${esc(label)}</span>`;
  }

  /* ---- Bootstrap & Auth ---- */

  async function init() {
    wireEvents();
    try {
      const info = await apiFetch("/api/auth/info");
      state.authMode = info.auth_mode || "none";
      $("app-title").textContent = info.name || "Alexandria";
      $("auth-title").textContent = info.name || "Alexandria";
      document.title = info.name || "Alexandria";
    } catch {
      // ignore
    }

    try {
      state.caller = await apiFetch("/api/auth/me");
      onSignedIn();
    } catch {
      if (state.authMode === "api_keys") {
        $("auth-gate").classList.remove("hidden");
      } else {
        showToast("Unable to connect to Alexandria API");
      }
    }
  }

  function isPersonalAcl(acl) {
    return (
      Array.isArray(acl) &&
      acl.length > 0 &&
      !acl.includes("everyone") &&
      acl.some((g) => String(g).startsWith("user:") || String(g).startsWith("key:"))
    );
  }

  function onSignedIn() {
    $("auth-gate").classList.add("hidden");
    const c = state.caller;
    $("caller-pill").textContent = `${c.name} (${c.role})`;
    const privOpt = $("drop-input-visibility")?.querySelector('option[value="private"]');
    if (privOpt && c.personal_group) {
      privOpt.textContent = `My private bucket (${c.personal_group})`;
    }
    $("logout-btn").classList.toggle("hidden", state.authMode !== "api_keys");
    document.querySelectorAll(".reviewer-only").forEach((el) => {
      el.classList.toggle("hidden", !isReviewer());
    });
    document.querySelectorAll(".admin-only").forEach((el) => {
      el.classList.toggle("hidden", !isAdmin());
    });
    if (!isReviewer() && state.activeTab === "inbox") {
      switchTab("search");
    } else if (!isAdmin() && state.activeTab === "settings") {
      switchTab("search");
    } else {
      switchTab(state.activeTab);
    }
    loadSubjects();
    if (isReviewer()) {
      loadInboxBadge();
    }
    if (isAdmin()) {
      apiFetch("/api/jobs/current").then(renderJobControl).catch(() => {});
    }
  }

  async function loadSubjects() {
    try {
      state.subjects = await apiFetch("/api/subjects");
      const opts = ['<option value="">All subjects</option>'].concat(
        state.subjects.map((s) => `<option value="${esc(s.subject)}">${esc(s.subject)} (${s.documents}d / ${s.units}u)</option>`)
      );
      ["facet-subject", "ku-subject", "graph-subject", "inbox-subject-filter"].forEach((id) => {
        const el = $(id);
        if (el) {
          const prev = el.value;
          el.innerHTML = opts.join("");
          if (prev) el.value = prev;
        }
      });
    } catch (e) {
      showToast(e.message);
    }
  }

  async function loadInboxBadge() {
    try {
      const data = await apiFetch("/api/inbox?include_lint=false&include_auto_applied=false&limit=1");
      const pendingTotal = data.pending_total ?? (data.pending_changes || []).length;
      const count = pendingTotal + (data.flags || []).length;
      const badge = $("inbox-badge");
      badge.textContent = String(count);
      badge.classList.toggle("hidden", count === 0);
    } catch {
      // ignore
    }
  }

  /* ---- Navigation ---- */

  function switchTab(name) {
    state.activeTab = name;
    document.querySelectorAll(".nav-tab").forEach((b) => {
      const active = b.dataset.tab === name;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("hidden", p.id !== `tab-${name}`);
    });
    if (name === "inbox") loadInbox();
    if (name === "documents") loadDocuments();
    if (name === "knowledge") loadKnowledge();
    if (name === "factory") loadGraphAndFactory();
    if (name === "settings") loadSettings();
  }

  function switchSubtab(name) {
    state.activeSubtab = name;
    document.querySelectorAll(".subtab").forEach((b) => b.classList.toggle("active", b.dataset.subtab === name));
    document.querySelectorAll(".subtab-panel").forEach((p) => p.classList.toggle("hidden", p.id !== `inbox-${name}`));
    if (name === "lint" && !state.lintLoaded) {
      loadInboxLint();
    }
  }

  /* ---- Tab 1: Ask & Search ---- */

  async function runSearch() {
    const q = $("search-input").value.trim();
    if (!q) return;
    $("ask-card").classList.add("hidden");
    $("search-status").textContent = "Searching…";
    const params = new URLSearchParams({
      q,
      k: "15",
      layer: $("facet-layer").value,
      include_history: $("facet-history").checked ? "true" : "false",
    });
    if ($("facet-subject").value) params.set("subject", $("facet-subject").value);
    if ($("facet-bucket").value) params.set("bucket", $("facet-bucket").value);

    try {
      const hits = await apiFetch(`/api/search?${params}`);
      $("search-status").textContent = `${hits.length} result${hits.length === 1 ? "" : "s"} for "${q}"`;
      renderSearchHits(hits);
    } catch (e) {
      $("search-status").textContent = `Error: ${e.message}`;
    }
  }

  function renderSearchHits(hits) {
    const box = $("search-results");
    if (!hits.length) {
      box.innerHTML = '<div class="card muted">No matching documents or distilled units found.</div>';
      return;
    }
    box.innerHTML = hits
      .map((h) => {
        const badges = [];
        if (h.layer === "unit") {
          badges.push(badgeHtml(h.kind === "brief" ? "brief" : `unit:${h.kind}`, "badge-accent"));
        } else {
          badges.push(badgeHtml(h.bucket || "doc", "badge-teal"));
        }
        badges.push(badgeHtml(h.subject));
        if (h.dirty) badges.push(badgeHtml("dirty", "badge-danger"));
        if (h.stale) badges.push(badgeHtml("stale", "badge-danger"));
        if (h.superseded_by) badges.push(badgeHtml("superseded", "badge-danger"));
        if (h.trust === "external") badges.push(badgeHtml("external"));
        if (isPersonalAcl(h.acl)) badges.push(badgeHtml("private", "badge-accent"));

        const openKind = h.layer === "unit" ? "unit" : "doc";
        const openId = h.layer === "unit" ? h.id : h.doc_id || h.id;
        return `
          <article class="result-card">
            <div class="card-header">
              <div class="badge-row">${badges.join("")}</div>
              <div class="row-gap">
                <span class="muted mono small">score ${Number(h.score).toFixed(4)}</span>
                <button class="btn btn-ghost btn-sm flag-btn" data-kind="${openKind}" data-id="${esc(openId)}" data-title="${esc(h.title)}">Flag</button>
              </div>
            </div>
            <button class="result-title open-item-btn" data-kind="${openKind}" data-id="${esc(openId)}">${esc(h.title)}</button>
            <div class="muted mono small">${esc(h.uri || h.id)}${h.section ? ` · § ${esc(h.section)}` : ""}</div>
            ${h.dirty_reason ? `<div class="small" style="color:#fca5a5;margin-top:4px;">Dirty: ${esc(h.dirty_reason)}</div>` : ""}
            <p class="snippet">${esc((h.text || "").slice(0, 420))}${(h.text || "").length > 420 ? "…" : ""}</p>
          </article>
        `;
      })
      .join("");
  }

  async function runAsk() {
    const question = $("search-input").value.trim();
    if (!question) return;
    const card = $("ask-card");
    card.classList.remove("hidden");
    $("ask-meta").textContent = "Thinking…";
    $("ask-body").innerHTML = '<span class="muted">Gathering cited context and querying model…</span>';
    $("ask-citations").innerHTML = "";
    try {
      const payload = {
        question,
        subject: $("facet-subject").value || null,
        include_history: $("facet-history").checked,
      };
      const ans = await apiFetch("/api/ask", { method: "POST", body: JSON.stringify(payload) });
      const meta = [`${ans.latency_ms}ms`, ans.answered ? "answered" : `abstained (${ans.abstention_reason || "no_context"})`];
      $("ask-meta").textContent = meta.join(" · ");
      $("ask-body").innerHTML = renderSafeMarkdown(ans.answer);
      const cites = ans.citations || [];
      $("ask-citations").innerHTML = cites.length
        ? cites
            .map((c) => {
              const kind = c.kind === "document" ? "doc" : "unit";
              const targetId = kind === "doc" ? c.doc_id || c.id : c.id;
              return `<button class="cite-pill open-item-btn" data-kind="${kind}" data-id="${esc(targetId)}">[${c.n}] ${esc(c.title)}${c.dirty ? " (dirty)" : ""}</button>`;
            })
            .join("")
        : '<span class="muted small">No inline citations returned.</span>';
    } catch (e) {
      $("ask-meta").textContent = "error";
      $("ask-body").innerHTML = `<div class="error-banner">${esc(e.message)}</div>`;
    }
  }

  /* ---- Tab 2: Inbox ---- */

  function updateInboxCounters() {
    const flagsLen = (state.inboxData?.flags || []).length;
    const gapsLen = (state.inboxData?.gaps || []).length;
    const auditLen = (state.inboxData?.auto_applied || []).length;
    const lintCnt = state.inboxData?.lint_count ?? (state.inboxData?.lint_issues || []).length;

    $("cnt-changes").textContent = String(state.pendingTotal);
    $("cnt-signals").textContent = String(flagsLen + gapsLen);
    $("cnt-audit").textContent = String(auditLen);
    $("cnt-lint").textContent = String(lintCnt);

    const badgeCount = state.pendingTotal + flagsLen;
    $("inbox-badge").textContent = String(badgeCount);
    $("inbox-badge").classList.toggle("hidden", badgeCount === 0);

    const summaryEl = $("inbox-changes-summary");
    if (summaryEl) {
      summaryEl.textContent =
        state.pendingTotal > 0
          ? `Showing ${state.pendingItems.length} of ${state.pendingTotal} (${state.readyCount} ready)`
          : "0 pending";
    }
    const bulkBtn = $("bulk-approve-btn");
    if (bulkBtn) {
      const bulkCap = Math.min(state.readyCount, 100);
      bulkBtn.textContent = state.readyCount > 100 ? `Approve Next 100 Ready` : `Approve Ready (${bulkCap})`;
      bulkBtn.classList.toggle("hidden", state.readyCount === 0);
      bulkBtn.disabled = state.readyCount === 0;
    }
    const rejectBtn = $("bulk-reject-btn");
    if (rejectBtn) {
      const hasFilter = Boolean($("inbox-subject-filter")?.value || $("inbox-op-filter")?.value);
      rejectBtn.classList.toggle("hidden", state.pendingTotal === 0 || !hasFilter);
      rejectBtn.disabled = state.pendingTotal === 0 || !hasFilter;
    }
    const sweepBtn = $("sweep-stale-btn");
    if (sweepBtn) {
      sweepBtn.classList.toggle("hidden", state.pendingTotal === 0);
      sweepBtn.disabled = state.pendingTotal === 0;
    }
  }

  async function loadInbox(opts = {}) {
    if (!isReviewer()) return;
    const limit = opts.limit || state.pendingLimit || 100;
    state.pendingLimit = limit;
    try {
      const inbox = await apiFetch(`/api/inbox?include_lint=false&limit=${encodeURIComponent(limit)}`);
      state.inboxData = inbox;
      state.pendingItems = inbox.pending_changes || [];
      state.pendingTotal = inbox.pending_total ?? state.pendingItems.length;
      state.readyCount = inbox.ready_count ?? state.pendingItems.filter((e) => e.ready !== false).length;

      updateInboxCounters();
      renderPendingChanges();
      renderSignals(inbox.flags || [], inbox.gaps || []);
      renderAudit(inbox.auto_applied || []);
      if (state.activeSubtab === "lint") {
        loadInboxLint();
      } else {
        state.lintLoaded = false;
      }
    } catch (e) {
      showToast(`Inbox load failed: ${e.message}`);
    }
  }

  async function loadInboxLint() {
    if (!isReviewer()) return;
    const box = $("inbox-lint");
    box.innerHTML = '<div class="card muted">Loading vault health…</div>';
    try {
      const data = await apiFetch("/api/lint");
      state.lintLoaded = true;
      if (state.inboxData) {
        state.inboxData.lint_count = data.total ?? (data.issues || []).length;
        state.inboxData.lint_issues = data.issues || [];
      }
      $("cnt-lint").textContent = String(data.total ?? (data.issues || []).length);
      renderLint(data.issues || []);
    } catch (e) {
      box.innerHTML = `<div class="error-banner">${esc(e.message)}</div>`;
    }
  }

  function renderPendingChanges() {
    const box = $("inbox-changes-list") || $("inbox-changes");
    const readyFilter = $("inbox-ready-filter")?.value || "all";
    const subjectFilter = $("inbox-subject-filter")?.value || "";
    const opFilter = $("inbox-op-filter")?.value || "";
    const term = ($("inbox-search-filter")?.value || "").trim().toLowerCase();
    updateInboxCounters();

    const items = state.pendingItems.filter((entry) => {
      const c = entry.change;
      const u = c.unit || {};
      const isReady = entry.ready !== false;
      if (readyFilter === "ready" && !isReady) return false;
      if (readyFilter === "blocked" && isReady) return false;
      if (subjectFilter && u.subject !== subjectFilter) return false;
      if (opFilter && c.op !== opFilter) return false;
      if (term) {
        const hay = `${c.id} ${c.op} ${c.rationale || ""} ${u.title || ""} ${u.body || ""} ${u.subject || ""}`.toLowerCase();
        if (!hay.includes(term)) return false;
      }
      return true;
    });

    if (!state.pendingItems.length) {
      box.innerHTML = '<div class="card muted">Review inbox is clear — no pending changes.</div>';
      return;
    }
    if (!items.length) {
      box.innerHTML = '<div class="card muted">No pending changes match the current filter.</div>';
      return;
    }
    const cardsHtml = items
      .map((entry) => {
        const c = entry.change;
        const u = c.unit || {};
        const targets = entry.targets || [];
        const isReady = entry.ready !== false;
        const hasTrace = (u.sources || []).some((s) => s.trust === "trace" || s.connector === "traces");
        const badges = [
          badgeHtml(c.op, "badge-accent"),
          badgeHtml(`conf ${(c.confidence || 0).toFixed(2)}`),
          badgeHtml(u.kind || "unit"),
          badgeHtml(u.subject || "general"),
        ];
        if (c.quarantine) badges.push(badgeHtml("quarantined", "badge-danger"));
        if (c.shared_ancestry) badges.push(badgeHtml("shared ancestry", "badge-danger"));
        if (c.depends_on) {
          badges.push(badgeHtml(isReady ? `after ${c.depends_on}` : `blocked by ${c.depends_on}`, isReady ? "" : "badge-danger"));
        }

        const diffHtml = targets.length
          ? `<div class="diff-grid">
              <div class="diff-pane diff-old">${targets
                .map((t) => `<strong>Current (${esc(t.id)} v${t.version})</strong>\n${esc(t.title)}\n\n${esc(t.body)}`)
                .join("\n\n---\n\n")}</div>
              <div class="diff-pane diff-new"><strong>Proposed</strong>\n${esc(u.title || "")}\n\n${esc(u.body || "")}</div>
            </div>`
          : `<div class="diff-pane diff-new">${esc(u.body || "")}</div>`;

        const quotesHtml = (u.sources || [])
          .map(
            (s) =>
              `<div class="quote-box"><div class="muted mono small">${esc(s.uri || s.doc_id)}${s.author ? ` · ${esc(s.author)}` : ""}</div>"${esc(s.quote || "(no verbatim quote)")}"</div>`
          )
          .join("");

        return `
          <div class="card" data-change-id="${esc(c.id)}" data-ready="${isReady ? "1" : "0"}">
            <div class="card-header">
              <div class="badge-row">${badges.join("")}</div>
              <span class="muted mono small">${esc(c.id)}</span>
            </div>
            <h3 style="margin-bottom:6px;">${esc(u.title || c.id)}</h3>
            <p class="muted small" style="margin:0 0 8px;">${esc(c.rationale || "")}</p>
            ${diffHtml}
            ${quotesHtml}
            <details style="margin:8px 0;">
              <summary class="small muted" style="cursor:pointer;">Edit before approving</summary>
              <label class="field-label">Title <input class="edit-chg-title" data-orig="${esc(u.title || "")}" value="${esc(u.title || "")}" /></label>
              <label class="field-label">Body <textarea class="edit-chg-body" data-orig="${esc(u.body || "")}" rows="4">${esc(u.body || "")}</textarea></label>
              ${hasTrace ? '<label class="facet checkbox-facet"><input type="checkbox" class="edit-chg-redact" /> Redact trace quotes on approval</label>' : ""}
            </details>
            <div class="row-gap" style="margin-top:10px;">
              <button class="btn btn-primary btn-sm approve-chg-btn" data-id="${esc(c.id)}"${isReady ? "" : ` disabled title="Approve ${esc(c.depends_on)} first"`}>Approve</button>
              <button class="btn btn-danger btn-sm reject-chg-btn" data-id="${esc(c.id)}">Reject</button>
            </div>
          </div>
        `;
      })
      .join("");

    const moreHtml =
      state.pendingItems.length < state.pendingTotal
        ? `<div class="card" style="text-align:center;">
             <button type="button" id="inbox-load-more-btn" class="btn btn-subtle btn-sm">
               Load more (${state.pendingTotal - state.pendingItems.length} remaining)
             </button>
           </div>`
        : "";
    box.innerHTML = cardsHtml + moreHtml;
  }

  function renderSignals(flags, gaps) {
    const box = $("inbox-signals");
    const all = [
      ...flags.map((s) => ({ ...s, _label: "FLAG", _cls: "badge-danger" })),
      ...gaps.map((s) => ({ ...s, _label: "UNANSWERED GAP", _cls: "badge-accent" })),
    ];
    if (!all.length) {
      box.innerHTML = '<div class="card muted">No open flags or unanswered questions.</div>';
      return;
    }
    box.innerHTML = all
      .map(
        (s) => `
        <div class="card">
          <div class="card-header">
            <div class="badge-row">${badgeHtml(s._label, s._cls)} <span class="muted mono small">by ${esc(s.reporter)}</span></div>
            <button class="btn btn-subtle btn-sm dismiss-sig-btn" data-id="${esc(s.id)}">Dismiss</button>
          </div>
          <p style="margin:4px 0;">${esc(s.text)}</p>
          ${s.suggested_update ? `<div class="quote-box"><strong>Suggested update:</strong> ${esc(s.suggested_update)}</div>` : ""}
        </div>
      `
      )
      .join("");
  }

  function renderAudit(items) {
    const box = $("inbox-audit");
    if (!items.length) {
      box.innerHTML = '<div class="card muted">No recently auto-applied units yet.</div>';
      return;
    }
    box.innerHTML = items
      .map((c) => {
        const u = c.unit || {};
        return `
          <div class="card">
            <div class="card-header">
              <div class="badge-row">${badgeHtml(c.op, "badge-ok")} ${badgeHtml(u.kind || "unit")} ${badgeHtml(u.subject || "general")}</div>
              <div class="row-gap">
                ${u.id ? `<button class="btn btn-subtle btn-sm open-item-btn" data-kind="unit" data-id="${esc(u.id)}">Inspect</button>` : ""}
                ${u.id ? `<button class="btn btn-danger btn-sm retire-unit-btn" data-id="${esc(u.id)}">Retire</button>` : ""}
              </div>
            </div>
            <strong>${esc(u.title || c.id)}</strong>
            <p class="muted small" style="margin:4px 0 0;">${esc((u.body || "").slice(0, 260))}</p>
          </div>
        `;
      })
      .join("");
  }

  function renderLint(issues) {
    const box = $("inbox-lint");
    if (!issues.length) {
      box.innerHTML = '<div class="card muted">Vault health is spotless — zero upkeep issues.</div>';
      return;
    }
    const counts = {};
    issues.forEach((i) => {
      counts[i.check] = (counts[i.check] || 0) + 1;
    });
    const summary = Object.entries(counts)
      .sort((a, b) => b[1] - a[1])
      .map(([k, v]) => badgeHtml(`${k}: ${v}`, "badge-accent"))
      .join(" ");
    const rows = issues
      .slice(0, 150)
      .map(
        (i) => `<tr><td class="mono">${esc(i.check)}</td><td>${esc(i.subject)}</td><td class="mono">${esc(i.path)}</td><td>${esc(i.message)}</td></tr>`
      )
      .join("");
    box.innerHTML = `
      <div class="card">
        <div class="badge-row" style="margin-bottom:10px;">${summary}</div>
        <table class="data-table">
          <thead><tr><th>Check</th><th>Subject</th><th>Path</th><th>Detail</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
        ${issues.length > 150 ? `<p class="muted small">Showing first 150 of ${issues.length} upkeep items.</p>` : ""}
      </div>
    `;
  }

  /* ---- Tab 3: Documents ---- */

  async function loadDocuments() {
    const sList = $("subject-list");
    sList.innerHTML =
      `<button class="subject-item ${state.docSubject === "" ? "active" : ""}" data-subj=""><span>All subjects</span><span class="mono small muted">${state.subjects.reduce((a, s) => a + s.documents, 0)}</span></button>` +
      state.subjects
        .map(
          (s) =>
            `<button class="subject-item ${state.docSubject === s.subject ? "active" : ""}" data-subj="${esc(s.subject)}"><span>${esc(s.subject)}</span><span class="mono small muted">${s.documents}d · ${s.units}u</span></button>`
        )
        .join("");

    const q = state.docSubject ? `?subject=${encodeURIComponent(state.docSubject)}` : "";
    try {
      state.docsCache = await apiFetch(`/api/documents${q}`);
      renderDocList();
    } catch (e) {
      showToast(e.message);
    }
  }

  function renderDocList() {
    const term = $("doc-filter").value.trim().toLowerCase();
    const filtered = state.docsCache.filter(
      (d) => !term || d.title.toLowerCase().includes(term) || d.uri.toLowerCase().includes(term)
    );
    const box = $("doc-list");
    if (!filtered.length) {
      box.innerHTML = '<div class="card muted">No documents match this filter.</div>';
      return;
    }
    box.innerHTML = filtered
      .slice(0, 180)
      .map((d) => {
        const badges = [badgeHtml(d.bucket, "badge-teal"), badgeHtml(d.subject)];
        if (d.status === "superseded" || d.superseded_by) badges.push(badgeHtml("superseded", "badge-danger"));
        if (isPersonalAcl(d.acl)) badges.push(badgeHtml("private", "badge-accent"));
        return `
          <div class="item-tile open-item-btn" data-kind="doc" data-id="${esc(d.id)}">
            <div class="badge-row">${badges.join("")}</div>
            <strong>${esc(d.title)}</strong>
            <div class="muted mono small">${esc(d.uri)}</div>
          </div>
        `;
      })
      .join("");
  }

  /* ---- Tab 4: Knowledge (Distilled Units & Briefs) ---- */

  async function loadKnowledge(opts = {}) {
    const append = Boolean(opts.append);
    const limit = state.unitsLimit || 100;
    const offset = append ? state.unitsCache.length : 0;
    const params = new URLSearchParams();
    params.set("limit", String(limit));
    params.set("offset", String(offset));
    if ($("ku-kind").value) params.set("kind", $("ku-kind").value);
    if ($("ku-subject").value) params.set("subject", $("ku-subject").value);
    if ($("ku-dirty-only").checked) params.set("dirty_only", "true");
    const term = $("ku-filter").value.trim();
    if (term) params.set("q", term);
    try {
      const { data, headers } = await apiFetchWithHeaders(`/api/units?${params}`);
      const page = Array.isArray(data) ? data : [];
      const hdrTotal = Number(headers.get("x-total-count"));
      state.unitsCache = append ? state.unitsCache.concat(page) : page;
      state.unitsTotal = Number.isFinite(hdrTotal) && hdrTotal >= 0 ? hdrTotal : state.unitsCache.length;
      renderKnowledgeList();
    } catch (e) {
      showToast(e.message);
    }
  }

  function renderKnowledgeList() {
    const list = state.unitsCache;
    const total = Math.max(state.unitsTotal || 0, list.length);
    $("ku-count").textContent =
      total > list.length
        ? `Showing ${list.length} of ${total} active units`
        : `${total} active unit${total === 1 ? "" : "s"}`;
    const box = $("ku-list");
    if (!list.length) {
      box.innerHTML = '<div class="card muted">No distilled units match this filter.</div>';
      return;
    }
    const cardsHtml = list
      .map((u) => {
        const badges = [badgeHtml(u.kind, u.kind === "brief" ? "badge-teal" : "badge-accent"), badgeHtml(u.subject)];
        if (u.dirty) badges.push(badgeHtml("dirty", "badge-danger"));
        if (u.verified_by) badges.push(badgeHtml("verified", "badge-ok"));
        return `
          <div class="item-tile open-item-btn" data-kind="unit" data-id="${esc(u.id)}">
            <div class="badge-row">${badges.join("")} <span class="muted mono small">v${u.version}</span></div>
            <strong>${esc(u.title)}</strong>
            <div class="muted small">${esc((u.body || "").slice(0, 160))}${(u.body || "").length > 160 ? "…" : ""}</div>
          </div>
        `;
      })
      .join("");
    const moreHtml =
      list.length < total
        ? `<div class="card" style="grid-column:1 / -1;text-align:center;">
             <button type="button" id="ku-load-more-btn" class="btn btn-subtle btn-sm">
               Load more (${total - list.length} remaining)
             </button>
           </div>`
        : "";
    box.innerHTML = cardsHtml + moreHtml;
  }

  /* ---- Tab 5: Graph & Factory ---- */

  async function loadGraphAndFactory() {
    loadGraph();
    if (isAdmin()) loadFactory();
  }

  async function loadGraph() {
    const subj = $("graph-subject").value;
    const q = subj ? `?subject=${encodeURIComponent(subj)}&limit=140` : "?limit=140";
    const canvas = $("graph-canvas");
    canvas.innerHTML = '<div class="muted small" style="padding:16px;">Rendering graph…</div>';
    try {
      const data = await apiFetch(`/api/graph${q}`);
      renderSvgGraph(canvas, data.nodes || [], data.edges || []);
    } catch (e) {
      canvas.innerHTML = `<div class="error-banner" style="margin:12px;">${esc(e.message)}</div>`;
    }
  }

  function renderSvgGraph(container, nodes, edges) {
    if (!nodes.length) {
      container.innerHTML = '<div class="muted small" style="padding:16px;">No nodes to display yet.</div>';
      return;
    }
    const W = 900;
    const H = 420;
    // Deterministic subject-clustered radial layout + lightweight spring relaxation.
    const subjects = [...new Set(nodes.map((n) => n.subject))].sort();
    const pos = new Map();
    nodes.forEach((n, idx) => {
      const sIdx = Math.max(0, subjects.indexOf(n.subject));
      const angle = (sIdx / Math.max(1, subjects.length)) * Math.PI * 2 + (idx * 2.39996);
      const r = 65 + (idx % 7) * 22;
      pos.set(n.id, {
        x: W / 2 + Math.cos(angle) * r * 1.45,
        y: H / 2 + Math.sin(angle) * r * 0.85,
      });
    });

    for (let iter = 0; iter < 18; iter++) {
      edges.forEach((e) => {
        const a = pos.get(e.source);
        const b = pos.get(e.target);
        if (!a || !b) return;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 1;
        const pull = (dist - 75) * 0.04;
        a.x += (dx / dist) * pull;
        a.y += (dy / dist) * pull;
        b.x -= (dx / dist) * pull;
        b.y -= (dy / dist) * pull;
      });
    }
    pos.forEach((p) => {
      p.x = Math.max(24, Math.min(W - 24, p.x));
      p.y = Math.max(24, Math.min(H - 24, p.y));
    });

    const linesSvg = edges
      .map((e) => {
        const a = pos.get(e.source);
        const b = pos.get(e.target);
        if (!a || !b) return "";
        const stroke = e.type === "depends_on" ? "#ef4444" : e.type === "cites" ? "#facc15" : "#2c3750";
        return `<line x1="${a.x.toFixed(1)}" y1="${a.y.toFixed(1)}" x2="${b.x.toFixed(1)}" y2="${b.y.toFixed(1)}" stroke="${stroke}" stroke-opacity="0.55" stroke-width="1.2" />`;
      })
      .join("");

    const nodesSvg = nodes
      .map((n) => {
        const p = pos.get(n.id);
        const fill = n.dirty ? "#ef4444" : n.layer === "brief" ? "#22c55e" : n.layer === "unit" ? "#facc15" : "#3b82f6";
        const r = n.layer === "brief" ? 8 : n.layer === "unit" ? 6.5 : 5;
        const kind = n.layer === "doc" ? "doc" : "unit";
        return `<g class="open-item-btn" data-kind="${kind}" data-id="${esc(n.id)}" style="cursor:pointer;">
          <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${r}" fill="${fill}" stroke="#080a0f" stroke-width="1.5">
            <title>${esc(`[${n.layer}] ${n.label} (${n.subject})`)}</title>
          </circle>
        </g>`;
      })
      .join("");

    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Knowledge graph">${linesSvg}${nodesSvg}</svg>`;
  }

  async function loadFactory() {
    try {
      const f = await apiFetch("/api/factory");
      state.factoryData = f;
      const reg = $("regression-banner");
      if (f.regression_open) {
        $("regression-text").textContent = `Regression lock active (opened by ${f.regression_open}): auto-apply paused until cleared.`;
        reg.classList.remove("hidden");
      } else {
        reg.classList.add("hidden");
      }

      const st = f.stats || {};
      const ans = f.answers || {};
      const cards = [
        ["Documents", st.documents ?? 0],
        ["Chunks", st.chunks ?? 0],
        ["Unconsolidated", st.unconsolidated_chunks ?? 0],
        ["Active Units", st.active_units ?? 0],
        ["Dirty Units", st.dirty_units ?? 0],
        ["Pending Review", st.pending_changes ?? 0],
        ["Open Signals", st.open_signals ?? 0],
        ["Answer Rate", ans.answer_rate == null ? "—" : `${Math.round(ans.answer_rate * 100)}%`],
      ];
      $("factory-stats").innerHTML = cards
        .map(([lbl, val]) => `<div class="stat-box"><div class="stat-val">${esc(val)}</div><div class="stat-lbl">${esc(lbl)}</div></div>`)
        .join("");

      const runs = f.sleep_runs || [];
      $("sleep-runs-table").innerHTML = runs.length
        ? `<table class="data-table"><thead><tr><th>Run</th><th>Status</th><th>Chunks</th><th>Applied / Pending</th></tr></thead><tbody>${runs
            .map(
              (r) =>
                `<tr><td class="mono">${esc(r.id)}</td><td>${esc(r.status)}</td><td class="mono">${r.stats?.chunks_read ?? 0}</td><td class="mono">${r.stats?.applied ?? 0} / ${r.stats?.pending ?? 0}</td></tr>`
            )
            .join("")}</tbody></table>`
        : '<p class="muted small">No sleep runs recorded yet.</p>';

      const usage = f.llm_usage || [];
      const callers = (ans.callers || []).map((c) => `${c.caller} (${c.calls})`).join(", ");
      $("usage-table").innerHTML =
        (usage.length
          ? `<table class="data-table"><thead><tr><th>Model</th><th>Purpose</th><th>Calls</th><th>Avg ms</th></tr></thead><tbody>${usage
              .map(
                (u) =>
                  `<tr><td class="mono">${esc(u.model)}</td><td>${esc(u.purpose)}</td><td class="mono">${u.calls}</td><td class="mono">${u.avg_latency_ms}</td></tr>`
              )
              .join("")}</tbody></table>`
          : '<p class="muted small">No LLM usage recorded yet.</p>') +
        (callers ? `<p class="muted small" style="margin-top:10px;">Active callers: <span class="mono">${esc(callers)}</span></p>` : "");

      if (f.job) {
        renderJobControl(f.job);
      }
    } catch (e) {
      showToast(e.message);
    }
  }

  /* ---- Job Control Cluster (Pause / Resume / Abandon / Live Progress) ---- */

  function formatEta(seconds) {
    if (seconds == null || seconds <= 0) return "";
    const h = Math.floor(seconds / 3600);
    const m = Math.floor((seconds % 3600) / 60);
    if (h > 0) return `~${h}h ${m}m left`;
    if (m > 0) return `~${m}m left`;
    return `<1m left`;
  }

  function renderJobControl(job) {
    if (!job || !isAdmin()) return;
    const prevState = state.jobState ? state.jobState.state : null;
    const prevWave = state.jobState ? state.jobState.wave : 0;
    state.jobState = job;

    const st = job.state || "idle";
    const pct = Math.max(0, Math.min(100, Number(job.percent || 0)));
    const etaStr = formatEta(job.eta_seconds);

    const pill = $("topbar-job-pill");
    if (pill) {
      if (st === "running" || st === "paused" || st === "abandoning") {
        const icon = st === "running" ? "●" : st === "paused" ? "⏸" : "■";
        const label = job.kind || "job";
        const hasTotal = job.stage_total > 0 || job.chunks_total > 0;
        const pctTxt = hasTotal ? ` ${pct.toFixed(0)}%` : "";
        const etaTxt = st === "running" && etaStr ? ` · ${etaStr}` : "";
        pill.textContent = `${icon} ${label}${pctTxt}${etaTxt}`;
        pill.className = `job-pill admin-only${st !== "running" ? ` ${st}` : ""}`;
      } else {
        pill.className = "job-pill admin-only hidden";
      }
    }

    const badge = $("job-state-badge");
    badge.textContent = st;
    badge.className = "badge " + (st === "running" ? "badge-teal" : st === "paused" ? "badge-accent" : st === "abandoning" ? "badge-danger" : "");

    $("job-stage-label").textContent =
      job.kind && st !== "idle"
        ? `${job.kind}${job.wave ? ` · wave ${job.wave}` : ""} · ${job.stage || ""}`
        : job.last_status
          ? `last: ${job.last_status}`
          : "";

    const toggleBtn = $("job-toggle-btn");
    const abandonBtn = $("job-abandon-btn");
    const modeSel = $("job-mode-select");

    if (st === "running") {
      toggleBtn.textContent = "Stop";
      toggleBtn.title = "Pause the current run after the active batch (resumable with Start)";
      toggleBtn.className = "btn btn-accent";
      toggleBtn.disabled = false;
      abandonBtn.classList.remove("hidden");
      abandonBtn.disabled = false;
      modeSel.disabled = true;
    } else if (st === "paused") {
      toggleBtn.textContent = "Start";
      toggleBtn.title = "Resume the paused run";
      toggleBtn.className = "btn btn-primary";
      toggleBtn.disabled = false;
      abandonBtn.classList.remove("hidden");
      abandonBtn.disabled = false;
      modeSel.disabled = true;
    } else if (st === "abandoning") {
      toggleBtn.textContent = "Stopping…";
      toggleBtn.className = "btn btn-subtle";
      toggleBtn.disabled = true;
      abandonBtn.classList.remove("hidden");
      abandonBtn.disabled = true;
      modeSel.disabled = true;
    } else {
      toggleBtn.textContent = "Start";
      toggleBtn.title = "Start the selected background job";
      toggleBtn.className = "btn btn-primary";
      toggleBtn.disabled = false;
      abandonBtn.classList.add("hidden");
      modeSel.disabled = false;
    }

    const bar = $("job-progress-bar");
    const fill = $("job-progress-fill");
    bar.setAttribute("aria-valuenow", String(Math.round(pct)));
    fill.style.width = `${st === "running" && pct < 2 ? 2 : pct}%`;
    fill.className = `progress-fill ${st}`;

    $("job-message").textContent = job.message || "Idle";
    const parts = [];
    const unitLbl = job.kind === "reindex" ? "items" : "chunks";
    if (job.stage_total > 0) {
      parts.push(`${job.stage_done}/${job.stage_total} ${job.stage_unit || "items"} (${pct.toFixed(1)}%)`);
      if (job.chunks_total > 0) {
        parts.push(`${job.chunks_done}/${job.chunks_total} ${unitLbl}`);
      }
    } else if (job.chunks_total > 0) {
      parts.push(`${job.chunks_done}/${job.chunks_total} ${unitLbl} (${pct.toFixed(1)}%)`);
    } else if (job.chunks_done > 0) {
      parts.push(`${job.chunks_done} ${unitLbl}`);
    }
    if (job.chunks_per_min) {
      parts.push(`${job.chunks_per_min}/min`);
    }
    if (etaStr) {
      parts.push(etaStr);
    }
    if (job.applied || job.pending) {
      parts.push(`${job.applied} applied / ${job.pending} pending`);
    }
    if (job.deferred_chunks) {
      parts.push(`${job.deferred_chunks} deferred`);
    }
    if (job.remaining_unconsolidated != null) {
      parts.push(`${job.remaining_unconsolidated} left in queue`);
    }
    $("job-counts").textContent = parts.join(" · ");

    if (st === "running" || st === "paused" || st === "abandoning") {
      startJobPolling();
    } else {
      stopJobPolling();
      if (prevState && prevState !== "idle") {
        if (state.activeTab === "factory") loadFactory();
        loadInboxBadge();
        loadSubjects();
      }
    }
    if (prevWave && job.wave && job.wave > prevWave && state.activeTab === "factory") {
      loadFactory();
    }
  }

  function startJobPolling() {
    if (state.jobPollTimer) return;
    state.jobPollTimer = setInterval(async () => {
      if (!isAdmin()) return;
      try {
        const job = await apiFetch("/api/jobs/current");
        renderJobControl(job);
      } catch {
        // ignore transient poll error
      }
    }, 3000);
  }

  function stopJobPolling() {
    if (state.jobPollTimer) {
      clearInterval(state.jobPollTimer);
      state.jobPollTimer = null;
    }
  }

  /* ---- Tab 6: Settings (Admin) ---- */

  const VAULT_BUCKETS = ["reference", "records", "plans", "inbox", "other"];
  const MODEL_ROLES = ["fast", "strong", "answer"];
  const CUSTOM_MODEL_VALUE = "__custom__";

  function syncModelCustomInput(role) {
    const sel = $(`set-model-${role}`);
    const custom = $(`set-model-${role}-custom`);
    if (!sel || !custom) return;
    const isCustom = sel.value === CUSTOM_MODEL_VALUE;
    custom.classList.toggle("hidden", !isCustom);
    custom.required = isCustom;
  }

  function populateModelSelect(role, avail, currentVal) {
    const sel = $(`set-model-${role}`);
    const custom = $(`set-model-${role}-custom`);
    if (!sel) return;
    const cur = (currentVal || "").trim();
    const opts = [];
    const seen = new Set();
    for (const m of avail) {
      if (!m || seen.has(m)) continue;
      seen.add(m);
      opts.push(`<option value="${esc(m)}">${esc(m)}</option>`);
    }
    if (cur && !seen.has(cur)) {
      opts.unshift(`<option value="${esc(cur)}">${esc(cur)} (not currently loaded)</option>`);
    }
    opts.push(`<option value="${CUSTOM_MODEL_VALUE}">Custom model…</option>`);
    sel.innerHTML = opts.join("");
    if (cur) {
      sel.value = cur;
      if (custom) custom.value = "";
    } else if (avail.length > 0) {
      sel.value = avail[0];
    } else {
      sel.value = CUSTOM_MODEL_VALUE;
    }
    syncModelCustomInput(role);
  }

  function getModelRoleValue(role) {
    const sel = $(`set-model-${role}`);
    if (!sel) return "";
    if (sel.value === CUSTOM_MODEL_VALUE) {
      return ($(`set-model-${role}-custom`)?.value || "").trim();
    }
    return sel.value.trim();
  }

  function renderModelPickers(avail, models) {
    const statusEl = $("settings-models-status");
    if (statusEl) {
      statusEl.textContent = avail.length
        ? `${avail.length} live model${avail.length === 1 ? "" : "s"} discovered via /v1/models`
        : "No models returned by /v1/models — use Custom model… to enter a model ID";
    }
    for (const role of MODEL_ROLES) {
      populateModelSelect(role, avail, models[role]);
    }
  }

  async function refreshAvailableModels() {
    if (!isAdmin()) return;
    const btn = $("refresh-models-btn");
    const statusEl = $("settings-models-status");
    const currentSelection = {};
    for (const role of MODEL_ROLES) currentSelection[role] = getModelRoleValue(role);
    if (btn) btn.disabled = true;
    if (statusEl) statusEl.textContent = "Querying /v1/models…";
    try {
      const s = await apiFetch("/api/settings");
      const avail = s.llm.available_models || [];
      renderModelPickers(avail, currentSelection);
      showToast(avail.length ? `Found ${avail.length} live models` : "No models returned by endpoint");
    } catch (err) {
      if (statusEl) statusEl.textContent = `Refresh failed: ${err.message}`;
      showToast(err.message);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function loadSettings() {
    if (!isAdmin()) return;
    $("settings-feedback").textContent = "Loading settings…";
    try {
      const s = await apiFetch("/api/settings");
      state.settingsData = s;
      $("settings-config-path").textContent = s.config_path ? `Config file: ${s.config_path}` : "In-memory config";
      $("settings-llm-base").textContent = `Endpoint: ${s.llm.base_url}`;

      renderModelPickers(s.llm.available_models || [], s.llm.models || {});
      $("set-llm-temp").value = s.llm.temperature ?? 0.1;
      $("set-llm-max-tokens").value = s.llm.max_tokens ?? 4096;
      $("set-llm-timeout").value = s.llm.timeout_s ?? 180;
      $("set-llm-read-timeout").value = s.llm.read_timeout_s ?? 60;
      $("set-llm-stream").checked = s.llm.stream !== false;
      $("set-llm-thinking").checked = Boolean(s.llm.enable_thinking);

      const rev = s.review || {};
      const autoOps = new Set(rev.auto_apply_ops || ["ADD", "MERGE"]);
      $("set-review-min-conf").value = rev.min_confidence ?? 0.75;
      $("set-review-op-add").checked = autoOps.has("ADD");
      $("set-review-op-merge").checked = autoOps.has("MERGE");
      $("set-review-op-update").checked = autoOps.has("UPDATE");
      const sameDocChk = $("set-review-same-doc-update");
      if (sameDocChk) sameDocChk.checked = rev.auto_apply_same_doc_updates !== false;
      $("set-review-traces").checked = rev.traces_need_review !== false;

      $("set-sleep-batch").value = s.sleep.batch_chunks ?? 4;
      $("set-sleep-concurrency").value = s.sleep.concurrency ?? 1;
      $("set-sleep-max").value = s.sleep.max_chunks_per_run ?? 200;
      $("set-catchup-wave").value = s.sleep.catchup_wave_size ?? 400;
      $("set-sleep-probes").value = s.sleep.probe_sample ?? 10;
      $("set-catchup-briefs").checked = Boolean(s.sleep.catchup_briefs_at_end);
      $("set-catchup-rehearsal").checked = Boolean(s.sleep.catchup_rehearsal_at_end);

      $("set-auto-enabled").checked = Boolean(s.auto.enabled);
      $("set-auto-ingest").value = s.auto.ingest_every_minutes ?? 10;
      $("set-auto-sleep-at").value = s.auto.sleep_at || "";
      $("set-auto-buffer").value = s.auto.sleep_when_buffer ?? 0;
      $("set-auto-flags").value = s.auto.sleep_when_flags ?? 3;
      $("set-auto-gap").value = s.auto.min_minutes_between_sleeps ?? 60;

      const srcBox = $("settings-sources-list");
      srcBox.innerHTML = (s.sources || [])
        .map((src) => {
          const isVault = src.type === "vault";
          const isTraces = src.type === "traces";
          const policy = src.distill_policy || {};
          const bucketSelects = isVault
            ? `<div class="policy-grid">${VAULT_BUCKETS.map((b) => {
                const cur = policy[b] || (b === "reference" || b === "records" ? "auto" : "review");
                return `<label>${esc(b)}
                  <select class="src-policy-sel" data-source="${esc(src.name)}" data-bucket="${esc(b)}">
                    <option value="auto"${cur === "auto" ? " selected" : ""}>auto</option>
                    <option value="review"${cur === "review" ? " selected" : ""}>review</option>
                    <option value="skip"${cur === "skip" ? " selected" : ""}>skip</option>
                  </select>
                </label>`;
              }).join("")}</div>`
            : "";
          const distillControl = isTraces
            ? `<label class="facet checkbox-facet muted" title="Traces are never distilled regardless of harness or model">
                <input type="checkbox" class="src-distill-chk" data-source="${esc(src.name)}" disabled /> Never distilled (traces)
              </label>`
            : `<label class="facet checkbox-facet">
                <input type="checkbox" class="src-distill-chk" data-source="${esc(src.name)}"${src.distill ? " checked" : ""} /> Distill
              </label>`;
          return `<div class="settings-source-row" data-source-name="${esc(src.name)}">
            <div class="settings-source-head">
              <div><strong>${esc(src.name)}</strong> <span class="badge">${esc(src.type)}</span> <span class="muted mono small">${esc((src.acl || []).join(", "))}</span></div>
              ${distillControl}
            </div>
            ${bucketSelects}
          </div>`;
        })
        .join("");

      $("settings-feedback").textContent = avail.length
        ? `Loaded live models from provider: ${avail.join(", ")}`
        : "Settings loaded.";
    } catch (e) {
      $("settings-feedback").textContent = `Error: ${e.message}`;
      showToast(e.message);
    }
  }

  /* ---- Inspector Drawer ---- */

  function closeDrawer() {
    $("drawer-backdrop").classList.add("hidden");
  }

  async function openDocumentDrawer(docId) {
    $("drawer-backdrop").classList.remove("hidden");
    $("drawer-title").textContent = "Loading document…";
    $("drawer-subtitle").textContent = docId;
    $("drawer-badges").innerHTML = "";
    $("drawer-body").innerHTML = '<p class="muted">Fetching…</p>';
    try {
      const doc = await apiFetch(`/api/documents/${encodeURIComponent(docId)}`);
      const badges = [badgeHtml(doc.bucket, "badge-teal"), badgeHtml(doc.subject)];
      if (doc.status) badges.push(badgeHtml(doc.status, doc.status === "superseded" ? "badge-danger" : ""));
      $("drawer-badges").innerHTML = badges.join("");
      $("drawer-title").textContent = doc.title;
      $("drawer-subtitle").textContent = `${doc.source} · ${doc.uri} · ${doc.id}`;

      const derived = (doc.distilled_units || [])
        .map(
          (u) =>
            `<button class="cite-pill open-item-btn" data-kind="unit" data-id="${esc(u.id)}">${esc(u.kind)}: ${esc(u.title)}${u.dirty ? " (dirty)" : ""}</button>`
        )
        .join("");

      const outbound = ((doc.links && doc.links.outbound) || [])
        .filter((l) => l.target_doc_id)
        .map((l) => `<button class="cite-pill open-item-btn" data-kind="doc" data-id="${esc(l.target_doc_id)}">→ ${esc(l.target_raw)}</button>`)
        .join("");
      const inbound = ((doc.links && doc.links.inbound) || [])
        .map((l) => `<button class="cite-pill open-item-btn" data-kind="doc" data-id="${esc(l.source_doc_id)}">← ${esc(l.source_uri)}</button>`)
        .join("");

      $("drawer-body").innerHTML = `
        <div class="row-gap" style="margin-bottom:12px;">
          <button class="btn btn-subtle btn-sm flag-btn" data-kind="doc" data-id="${esc(doc.id)}" data-title="${esc(doc.title)}">Flag Document</button>
        </div>
        ${derived ? `<div class="card"><h3>Derived Distilled Units</h3><div class="citation-strip" style="border:none;padding-top:6px;">${derived}</div></div>` : ""}
        ${outbound || inbound ? `<div class="card"><h3>Wikilinks</h3><div class="citation-strip" style="border:none;padding-top:6px;">${outbound}${inbound}</div></div>` : ""}
        <div class="card"><div class="prose">${renderSafeMarkdown(doc.text)}</div></div>
      `;
    } catch (e) {
      $("drawer-body").innerHTML = `<div class="error-banner">${esc(e.message)}</div>`;
    }
  }

  async function openUnitDrawer(unitId) {
    $("drawer-backdrop").classList.remove("hidden");
    $("drawer-title").textContent = "Loading unit…";
    $("drawer-subtitle").textContent = unitId;
    $("drawer-badges").innerHTML = "";
    $("drawer-body").innerHTML = '<p class="muted">Fetching…</p>';
    try {
      const [u, history] = await Promise.all([
        apiFetch(`/api/units/${encodeURIComponent(unitId)}`),
        apiFetch(`/api/units/${encodeURIComponent(unitId)}/history`).catch(() => []),
      ]);
      const badges = [badgeHtml(u.kind, "badge-accent"), badgeHtml(u.subject), badgeHtml(u.status)];
      if (u.dirty) badges.push(badgeHtml("dirty", "badge-danger"));
      if (u.verified_by) badges.push(badgeHtml(`verified by ${u.verified_by}`, "badge-ok"));
      $("drawer-badges").innerHTML = badges.join("");
      $("drawer-title").textContent = u.title;
      $("drawer-subtitle").textContent = `${u.id} · v${u.version} · conf ${(u.confidence || 0).toFixed(2)} · by ${u.generated_by || "curator"}`;

      const sourcesHtml = (u.sources || [])
        .map((s) => {
          const docId = s.doc_id || "";
          const isUnitRef = docId.startsWith("unit:");
          const isSignalRef = docId.startsWith("signal:");
          const isTraceRef = s.trust === "trace" || s.connector === "traces";
          let labelHtml;
          if (isTraceRef) {
            labelHtml = `<span class="badge">trace (raw hidden): ${esc(s.title || s.uri || docId)}</span>`;
          } else if (isSignalRef || !docId) {
            labelHtml = `<span class="badge">signal: ${esc(s.title || s.uri || docId || "flag")}</span>`;
          } else {
            const targetKind = isUnitRef ? "unit" : "doc";
            const targetId = isUnitRef ? docId.slice(5) : docId;
            labelHtml = `<button class="cite-pill open-item-btn" data-kind="${targetKind}" data-id="${esc(targetId)}">${esc(s.title || s.uri || docId)}</button>`;
          }
          return `<div class="quote-box">
            <div class="row-gap">
              ${labelHtml}
              <span class="muted mono small">${esc(s.trust || "")}</span>
            </div>
            ${s.quote ? `<div style="margin-top:6px;">"${esc(s.quote)}"</div>` : ""}
          </div>`;
        })
        .join("");

      const depsHtml = (u.depends_on || []).length
        ? `<div class="card"><h3>Premise Dependencies</h3><div class="citation-strip" style="border:none;padding-top:6px;">${u.depends_on
            .map((d) => `<button class="cite-pill open-item-btn" data-kind="unit" data-id="${esc(d)}">${esc(d)}</button>`)
            .join("")}</div></div>`
        : "";

      const histHtml = history.length
        ? `<div class="card"><h3>Git Audit History</h3><table class="data-table"><tbody>${history
            .map((h) => `<tr><td class="mono">${esc(h.commit)}</td><td class="mono">${esc(h.date)}</td><td>${esc(h.message)}</td></tr>`)
            .join("")}</tbody></table></div>`
        : "";

      const reviewerControls = isReviewer() && u.status === "active"
        ? `<div class="row-gap" style="margin-bottom:12px;">
            <button class="btn btn-primary btn-sm verify-unit-btn" data-id="${esc(u.id)}">Still True (Verify)</button>
            <button class="btn btn-danger btn-sm retire-unit-btn" data-id="${esc(u.id)}">Retire</button>
            <button class="btn btn-subtle btn-sm flag-btn" data-kind="unit" data-id="${esc(u.id)}" data-title="${esc(u.title)}">Flag</button>
          </div>
          <details class="card">
            <summary class="small" style="cursor:pointer;">Edit distilled unit</summary>
            <form id="edit-unit-form" data-id="${esc(u.id)}">
              <label class="field-label">Title <input id="edit-u-title" value="${esc(u.title)}" /></label>
              <label class="field-label">Body <textarea id="edit-u-body" rows="5">${esc(u.body)}</textarea></label>
              <label class="field-label">Commit note (optional) <input id="edit-u-note" placeholder="Why updated…" /></label>
              <button type="submit" class="btn btn-accent btn-sm">Save Edit</button>
            </form>
          </details>`
        : `<div class="row-gap" style="margin-bottom:12px;">
            <button class="btn btn-subtle btn-sm flag-btn" data-kind="unit" data-id="${esc(u.id)}" data-title="${esc(u.title)}">Flag</button>
          </div>`;

      $("drawer-body").innerHTML = `
        ${u.dirty_reason ? `<div class="error-banner">Dirty: ${esc(u.dirty_reason)}</div>` : ""}
        ${reviewerControls}
        <div class="card"><div class="prose">${renderSafeMarkdown(u.body)}</div></div>
        ${depsHtml}
        <div class="card"><h3>Verified Sources</h3>${sourcesHtml || '<p class="muted small">No source refs.</p>'}</div>
        ${histHtml}
      `;
    } catch (e) {
      $("drawer-body").innerHTML = `<div class="error-banner">${esc(e.message)}</div>`;
    }
  }

  /* ---- Event Wiring ---- */

  function wireEvents() {
    document.querySelectorAll(".nav-tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
    document.querySelectorAll(".subtab").forEach((b) => b.addEventListener("click", () => switchSubtab(b.dataset.subtab)));
    $("topbar-job-pill")?.addEventListener("click", () => switchTab("factory"));

    $("login-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      $("login-error").classList.add("hidden");
      try {
        state.caller = await apiFetch("/api/auth/login", {
          method: "POST",
          body: JSON.stringify({ key: $("api-key-input").value }),
        });
        $("api-key-input").value = "";
        onSignedIn();
      } catch (err) {
        $("login-error").textContent = err.message;
        $("login-error").classList.remove("hidden");
      }
    });

    $("logout-btn").addEventListener("click", async () => {
      await apiFetch("/api/auth/logout", { method: "POST" }).catch(() => {});
      stopJobPolling();
      state.caller = null;
      state.docsCache = [];
      state.unitsCache = [];
      state.inboxData = null;
      state.factoryData = null;
      state.jobState = null;
      state.settingsData = null;
      closeDrawer();
      $("drop-modal").classList.add("hidden");
      $("flag-modal").classList.add("hidden");
      ["search-results", "inbox-changes-list", "inbox-signals", "inbox-audit", "inbox-lint", "doc-list", "ku-list", "factory-stats", "sleep-runs-table", "usage-table", "graph-canvas"].forEach((id) => {
        const el = $(id);
        if (el) el.innerHTML = "";
      });
      state.lintLoaded = false;
      state.pendingItems = [];
      state.pendingTotal = 0;
      state.readyCount = 0;
      $("ask-card").classList.add("hidden");
      $("bisect-output").classList.add("hidden");
      $("bisect-output").textContent = "";
      document.querySelectorAll(".reviewer-only, .admin-only").forEach((el) => el.classList.add("hidden"));
      switchTab("search");
      $("auth-gate").classList.remove("hidden");
    });

    $("search-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runSearch();
    });
    $("ask-btn").addEventListener("click", runAsk);

    $("doc-filter").addEventListener("input", renderDocList);
    $("ku-kind").addEventListener("change", () => loadKnowledge());
    $("ku-subject").addEventListener("change", () => loadKnowledge());
    $("ku-dirty-only").addEventListener("change", () => loadKnowledge());
    $("ku-filter").addEventListener("input", () => {
      clearTimeout(state.unitsFilterTimer);
      state.unitsFilterTimer = setTimeout(() => loadKnowledge(), 220);
    });
    $("refresh-inbox-btn").addEventListener("click", () => loadInbox());
    $("inbox-ready-filter")?.addEventListener("change", renderPendingChanges);
    $("inbox-subject-filter")?.addEventListener("change", renderPendingChanges);
    $("inbox-op-filter")?.addEventListener("change", renderPendingChanges);
    $("inbox-search-filter")?.addEventListener("input", renderPendingChanges);
    $("bulk-approve-btn")?.addEventListener("click", async () => {
      const btn = $("bulk-approve-btn");
      if (!btn || btn.disabled) return;
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Approving…";
      const body = { max_count: 100 };
      const subj = $("inbox-subject-filter")?.value || "";
      const op = $("inbox-op-filter")?.value || "";
      if (subj) body.subject = subj;
      if (op) body.op = op;
      try {
        const res = await apiFetch("/api/changes/bulk-approve", {
          method: "POST",
          body: JSON.stringify(body),
        });
        const staleMsg = res.stale && res.stale.length ? ` (${res.stale.length} marked stale)` : "";
        showToast(`Approved ${res.approved_count} change(s)${staleMsg}`);
        await loadInbox();
        loadSubjects();
      } catch (err) {
        showToast(err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = orig;
        updateInboxCounters();
      }
    });
    $("bulk-reject-btn")?.addEventListener("click", async () => {
      const btn = $("bulk-reject-btn");
      if (!btn || btn.disabled) return;
      const subj = $("inbox-subject-filter")?.value || "";
      const op = $("inbox-op-filter")?.value || "";
      if (!subj && !op) {
        showToast("Select a subject or operation filter before bulk-rejecting.");
        return;
      }
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Rejecting…";
      const body = { max_count: 100 };
      if (subj) body.subject = subj;
      if (op) body.op = op;
      try {
        const res = await apiFetch("/api/changes/bulk-reject", {
          method: "POST",
          body: JSON.stringify(body),
        });
        showToast(`Rejected ${res.rejected_count} change(s)`);
        await loadInbox();
      } catch (err) {
        showToast(err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = orig;
        updateInboxCounters();
      }
    });
    $("sweep-stale-btn")?.addEventListener("click", async () => {
      const btn = $("sweep-stale-btn");
      if (!btn || btn.disabled) return;
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Sweeping…";
      try {
        const res = await apiFetch("/api/changes/sweep-stale", { method: "POST" });
        showToast(`Marked ${res.stale_count} stale change(s)`);
        await loadInbox();
      } catch (err) {
        showToast(err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = orig;
        updateInboxCounters();
      }
    });
    $("graph-subject").addEventListener("change", loadGraph);
    $("reload-graph-btn").addEventListener("click", loadGraph);

    $("close-drawer-btn").addEventListener("click", closeDrawer);
    $("drawer-backdrop").addEventListener("click", (e) => {
      if (e.target === $("drawer-backdrop")) closeDrawer();
    });

    // Drop modal
    const closeDrop = () => $("drop-modal").classList.add("hidden");
    $("open-drop-btn").addEventListener("click", () => {
      $("drop-feedback").textContent = "";
      $("drop-modal").classList.remove("hidden");
    });
    $("close-drop-btn").addEventListener("click", closeDrop);
    $("cancel-drop-btn").addEventListener("click", closeDrop);
    $("drop-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      $("drop-feedback").textContent = "";
      const vis = $("drop-input-visibility").value;
      const pg = state.caller && state.caller.personal_group;
      const acl = vis === "shared" ? ["everyone"] : (pg ? [pg] : ["everyone"]);
      const fileInput = $("drop-input-file");
      const file = fileInput && fileInput.files && fileInput.files[0];
      const textVal = $("drop-input-text").value;
      try {
        let res;
        if (file) {
          $("drop-feedback").textContent = `Uploading ${file.name}…`;
          const buf = await file.arrayBuffer();
          const bytes = new Uint8Array(buf);
          let binary = "";
          for (let i = 0; i < bytes.length; i += 0x8000) {
            binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
          }
          res = await apiFetch("/api/drops/upload", {
            method: "POST",
            body: JSON.stringify({
              filename: file.name,
              content_b64: btoa(binary),
              title: $("drop-input-title").value.trim() || null,
              subject: $("drop-input-subject").value.trim() || "general",
              source_url: $("drop-input-url").value.trim() || null,
              acl,
            }),
          });
        } else {
          if (!textVal.trim()) {
            $("drop-feedback").textContent = "Choose a file or paste text.";
            return;
          }
          res = await apiFetch("/api/drops", {
            method: "POST",
            body: JSON.stringify({
              title: $("drop-input-title").value.trim() || null,
              subject: $("drop-input-subject").value.trim() || "general",
              source_url: $("drop-input-url").value.trim() || null,
              text: textVal,
              acl,
            }),
          });
        }
        if (fileInput) fileInput.value = "";
        $("drop-input-title").value = "";
        $("drop-input-url").value = "";
        $("drop-input-text").value = "";
        closeDrop();
        const scopeLbl = vis === "shared" ? "shared library" : (pg || "private bucket");
        showToast(`Saved to ${scopeLbl} (${res.status}): ${res.doc_id}`);
        loadSubjects();
        if (state.activeTab === "documents") loadDocuments();
      } catch (err) {
        $("drop-feedback").textContent = err.message;
      }
    });

    // Flag modal
    const closeFlag = () => $("flag-modal").classList.add("hidden");
    $("close-flag-btn").addEventListener("click", closeFlag);
    $("cancel-flag-btn").addEventListener("click", closeFlag);
    $("flag-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        await apiFetch("/api/flags", {
          method: "POST",
          body: JSON.stringify({
            text: $("flag-text").value,
            suggested_update: $("flag-suggestion").value.trim() || null,
            unit_id: $("flag-unit-id").value || null,
            doc_id: $("flag-doc-id").value || null,
          }),
        });
        $("flag-text").value = "";
        $("flag-suggestion").value = "";
        closeFlag();
        showToast("Flag submitted for human review");
      } catch (err) {
        showToast(err.message);
      }
    });

    // Factory actions
    $("run-wake-btn").addEventListener("click", async () => {
      $("factory-op-output").textContent = "Starting wake ingest…";
      try {
        const job = await apiFetch("/api/jobs/start", {
          method: "POST",
          body: JSON.stringify({ mode: "wake" }),
        });
        renderJobControl(job);
        $("factory-op-output").textContent = "Wake ingest started in background.";
      } catch (err) {
        $("factory-op-output").textContent = `Wake error: ${err.message}`;
      }
    });

    $("run-sleep-btn").addEventListener("click", async () => {
      $("factory-op-output").textContent = "Starting sleep cycle…";
      try {
        const job = await apiFetch("/api/jobs/start", {
          method: "POST",
          body: JSON.stringify({ mode: "sleep" }),
        });
        renderJobControl(job);
        $("factory-op-output").textContent = "Sleep cycle started in background.";
      } catch (err) {
        $("factory-op-output").textContent = `Sleep error: ${err.message}`;
      }
    });

    $("job-toggle-btn").addEventListener("click", async () => {
      const curState = state.jobState ? state.jobState.state : "idle";
      try {
        if (curState === "running") {
          const job = await apiFetch("/api/jobs/pause", { method: "POST" });
          renderJobControl(job);
          showToast("Pausing job after active batch…");
        } else {
          const mode = $("job-mode-select").value || "catchup";
          const job = await apiFetch("/api/jobs/start", {
            method: "POST",
            body: JSON.stringify({ mode }),
          });
          renderJobControl(job);
          showToast(curState === "paused" ? "Resumed job" : `Started ${mode} job`);
        }
      } catch (err) {
        showToast(err.message);
      }
    });

    $("job-abandon-btn").addEventListener("click", async () => {
      try {
        const job = await apiFetch("/api/jobs/abandon", { method: "POST" });
        renderJobControl(job);
        showToast("Abandoning run (completed batches preserved)…");
      } catch (err) {
        showToast(err.message);
      }
    });

    $("reload-settings-btn").addEventListener("click", loadSettings);
    $("refresh-models-btn")?.addEventListener("click", refreshAvailableModels);
    for (const role of MODEL_ROLES) {
      $(`set-model-${role}`)?.addEventListener("change", () => syncModelCustomInput(role));
    }

    $("settings-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      $("settings-feedback").textContent = "Saving settings…";
      const sources = [];
      document.querySelectorAll(".settings-source-row").forEach((row) => {
        const name = row.dataset.sourceName;
        const chk = row.querySelector(".src-distill-chk");
        const policy = {};
        row.querySelectorAll(".src-policy-sel").forEach((sel) => {
          policy[sel.dataset.bucket] = sel.value;
        });
        const entry = { name, distill: Boolean(chk && chk.checked) };
        if (Object.keys(policy).length > 0) {
          entry.distill_policy = policy;
        }
        sources.push(entry);
      });

      const autoApplyOps = [];
      if ($("set-review-op-add")?.checked) autoApplyOps.push("ADD");
      if ($("set-review-op-merge")?.checked) autoApplyOps.push("MERGE");
      if ($("set-review-op-update")?.checked) autoApplyOps.push("UPDATE");

      const payload = {
        llm: {
          fast: getModelRoleValue("fast"),
          strong: getModelRoleValue("strong"),
          answer: getModelRoleValue("answer"),
          temperature: Number($("set-llm-temp").value),
          max_tokens: Number($("set-llm-max-tokens").value),
          timeout_s: Number($("set-llm-timeout").value),
          read_timeout_s: Number($("set-llm-read-timeout").value),
          stream: Boolean($("set-llm-stream").checked),
          enable_thinking: Boolean($("set-llm-thinking").checked),
        },
        sleep: {
          batch_chunks: Number($("set-sleep-batch").value),
          concurrency: Number($("set-sleep-concurrency").value),
          max_chunks_per_run: Number($("set-sleep-max").value),
          catchup_wave_size: Number($("set-catchup-wave").value),
          probe_sample: Number($("set-sleep-probes").value),
          catchup_briefs_at_end: Boolean($("set-catchup-briefs").checked),
          catchup_rehearsal_at_end: Boolean($("set-catchup-rehearsal").checked),
        },
        review: {
          auto_apply_ops: autoApplyOps,
          auto_apply_same_doc_updates: Boolean($("set-review-same-doc-update")?.checked ?? true),
          min_confidence: Number($("set-review-min-conf").value),
          traces_need_review: Boolean($("set-review-traces").checked),
        },
        auto: {
          enabled: Boolean($("set-auto-enabled").checked),
          ingest_every_minutes: Number($("set-auto-ingest").value),
          sleep_at: $("set-auto-sleep-at").value.trim(),
          sleep_when_buffer: Number($("set-auto-buffer").value),
          sleep_when_flags: Number($("set-auto-flags").value),
          min_minutes_between_sleeps: Number($("set-auto-gap").value),
        },
        sources,
      };

      try {
        const res = await apiFetch("/api/settings", {
          method: "PATCH",
          body: JSON.stringify(payload),
        });
        const suffix = res.wake_triggered ? " Fast policy sync started." : "";
        $("settings-feedback").textContent = `Settings saved & applied live.${suffix}`;
        showToast("Settings saved!");
      } catch (err) {
        $("settings-feedback").textContent = `Save failed: ${err.message}`;
        showToast(err.message);
      }
    });

    $("clear-regression-btn").addEventListener("click", async () => {
      try {
        await apiFetch("/api/regression/clear", { method: "POST" });
        showToast("Regression lock cleared");
        loadFactory();
      } catch (err) {
        showToast(err.message);
      }
    });

    $("bisect-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const out = $("bisect-output");
      out.classList.remove("hidden");
      out.textContent = "Running bisect…";
      try {
        const params = new URLSearchParams({
          q: $("bisect-query").value.trim(),
          target: $("bisect-target").value.trim(),
        });
        const rep = await apiFetch(`/api/bisect?${params}`);
        out.textContent = JSON.stringify(rep, null, 2);
      } catch (err) {
        out.textContent = `Error: ${err.message}`;
      }
    });

    // Delegated clicks for dynamically rendered cards, subjects, drawer buttons, review actions
    document.body.addEventListener("click", async (e) => {
      const target = e.target.closest("button, .open-item-btn, .subject-item");
      if (!target) return;

      if (target.classList.contains("subject-item")) {
        state.docSubject = target.dataset.subj || "";
        loadDocuments();
        return;
      }

      if (target.classList.contains("flag-btn")) {
        e.stopPropagation();
        const kind = target.dataset.kind;
        $("flag-unit-id").value = kind === "unit" ? target.dataset.id : "";
        $("flag-doc-id").value = kind === "doc" ? target.dataset.id : "";
        $("flag-target-label").textContent = `Target: ${target.dataset.title || target.dataset.id} (${target.dataset.id})`;
        $("flag-modal").classList.remove("hidden");
        return;
      }

      if (target.classList.contains("open-item-btn")) {
        const kind = target.dataset.kind;
        const id = target.dataset.id;
        if (kind === "unit") openUnitDrawer(id);
        else openDocumentDrawer(id);
        return;
      }

      if (target.id === "inbox-load-more-btn") {
        loadInbox({ limit: Math.min(500, (state.pendingLimit || 100) + 100) });
        return;
      }

      if (target.id === "ku-load-more-btn") {
        loadKnowledge({ append: true });
        return;
      }

      if (target.classList.contains("approve-chg-btn")) {
        if (target.disabled) return;
        const id = target.dataset.id;
        const card = target.closest("[data-change-id]");
        const titleEl = card?.querySelector(".edit-chg-title");
        const bodyEl = card?.querySelector(".edit-chg-body");
        const redactEl = card?.querySelector(".edit-chg-redact");
        const newTitle = titleEl && titleEl.value !== titleEl.dataset.orig ? titleEl.value : null;
        const newBody = bodyEl && bodyEl.value !== bodyEl.dataset.orig ? bodyEl.value : null;
        const origLabel = target.textContent;
        target.disabled = true;
        target.textContent = "Approving…";
        try {
          await apiFetch(`/api/changes/${encodeURIComponent(id)}/approve`, {
            method: "POST",
            body: JSON.stringify({
              title: newTitle,
              body: newBody,
              redact_trace_quotes: Boolean(redactEl && redactEl.checked),
            }),
          });
          showToast(`Approved ${id}`);
          const hadDependents = state.pendingItems.some((entry) => entry.change.depends_on === id);
          state.pendingItems = state.pendingItems.filter((entry) => entry.change.id !== id);
          state.pendingTotal = Math.max(0, state.pendingTotal - 1);
          state.readyCount = Math.max(0, state.readyCount - 1);
          if (card) card.remove();
          updateInboxCounters();
          if (hadDependents || state.pendingItems.length === 0) {
            loadInbox();
          }
          loadSubjects();
        } catch (err) {
          target.disabled = false;
          target.textContent = origLabel;
          showToast(err.message);
        }
        return;
      }

      if (target.classList.contains("reject-chg-btn")) {
        if (target.disabled) return;
        const id = target.dataset.id;
        const card = target.closest("[data-change-id]");
        const wasReady = card?.dataset.ready !== "0";
        const origLabel = target.textContent;
        target.disabled = true;
        target.textContent = "Rejecting…";
        try {
          await apiFetch(`/api/changes/${encodeURIComponent(id)}/reject`, {
            method: "POST",
            body: JSON.stringify({ note: "Rejected via Web UI" }),
          });
          showToast(`Rejected ${id}`);
          const hadDependents = state.pendingItems.some((entry) => entry.change.depends_on === id);
          state.pendingItems = state.pendingItems.filter((entry) => entry.change.id !== id);
          state.pendingTotal = Math.max(0, state.pendingTotal - 1);
          if (wasReady) state.readyCount = Math.max(0, state.readyCount - 1);
          if (card) card.remove();
          updateInboxCounters();
          if (hadDependents || state.pendingItems.length === 0) {
            loadInbox();
          }
        } catch (err) {
          target.disabled = false;
          target.textContent = origLabel;
          showToast(err.message);
        }
        return;
      }

      if (target.classList.contains("dismiss-sig-btn")) {
        if (target.disabled) return;
        const id = target.dataset.id;
        const origLabel = target.textContent;
        target.disabled = true;
        target.textContent = "Dismissing…";
        try {
          await apiFetch(`/api/signals/${encodeURIComponent(id)}/dismiss`, { method: "POST" });
          showToast(`Dismissed ${id}`);
          loadInbox();
        } catch (err) {
          target.disabled = false;
          target.textContent = origLabel;
          showToast(err.message);
        }
        return;
      }

      if (target.classList.contains("verify-unit-btn")) {
        const id = target.dataset.id;
        try {
          await apiFetch(`/api/units/${encodeURIComponent(id)}/verify`, { method: "POST" });
          showToast(`Verified ${id}`);
          openUnitDrawer(id);
          if (state.activeTab === "knowledge") loadKnowledge();
        } catch (err) {
          showToast(err.message);
        }
        return;
      }

      if (target.classList.contains("retire-unit-btn")) {
        const id = target.dataset.id;
        try {
          await apiFetch(`/api/units/${encodeURIComponent(id)}/retire`, {
            method: "POST",
            body: JSON.stringify({ note: "Retired via Web UI" }),
          });
          showToast(`Retired ${id}`);
          closeDrawer();
          if (state.activeTab === "inbox") loadInbox();
          if (state.activeTab === "knowledge") loadKnowledge();
        } catch (err) {
          showToast(err.message);
        }
      }
    });

    document.body.addEventListener("submit", async (e) => {
      if (e.target && e.target.id === "edit-unit-form") {
        e.preventDefault();
        const id = e.target.dataset.id;
        try {
          await apiFetch(`/api/units/${encodeURIComponent(id)}`, {
            method: "PATCH",
            body: JSON.stringify({
              title: $("edit-u-title").value,
              body: $("edit-u-body").value,
              note: $("edit-u-note").value.trim() || null,
            }),
          });
          showToast(`Updated ${id}`);
          openUnitDrawer(id);
          if (state.activeTab === "knowledge") loadKnowledge();
        } catch (err) {
          showToast(err.message);
        }
      }
    });
  }

  init();
})();
