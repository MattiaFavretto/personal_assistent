/* Brain localhost Web UI */
(() => {
  const state = {
    session: null,
    readOnly: false,
    profiles: {},
    roles: {},
    pendingApprovalId: null,
    settingsData: null,
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || res.statusText);
    }
    return res.json();
  }

  // Minimal safe markdown renderer (headings, bold, inline code, fenced code, lists)
  function renderMarkdown(raw) {
    let text = esc(raw || "");
    text = text.replace(/```([\w-]*)\n([\s\S]*?)```/g, (_m, lang, code) => {
      return `<pre><code class="lang-${lang}">${code}</code></pre>`;
    });
    text = text.replace(/^### (.+)$/gm, "<h4>$1</h4>");
    text = text.replace(/^## (.+)$/gm, "<h3>$1</h3>");
    text = text.replace(/^# (.+)$/gm, "<h2>$1</h2>");
    text = text.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/^- (.+)$/gm, "<li>$1</li>");
    text = text.replace(/(<li>[\s\S]*?<\/li>)/g, "<ul>$1</ul>");
    text = text.replace(/\n{2,}/g, "<br><br>");
    return text;
  }

  function detectBadge(path) {
    if (path.includes(":") && !path.startsWith("/")) return "repo";
    const head = path.split("/")[0];
    if (["drive", "obsidian", "tablet", "_brain"].includes(head)) return head;
    return "drive";
  }

  // ---- Navigation ---------------------------------------------------------
  document.querySelectorAll("#nav-tabs .tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#nav-tabs .tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
      btn.classList.add("active");
      $("view-" + btn.dataset.tab).classList.add("active");
      if (btn.dataset.tab === "settings") loadSettings();
      if (btn.dataset.tab === "indexing") loadIndexingStatus();
      if (btn.dataset.tab === "usage") loadUsage();
    });
  });

  // ---- Chat Initialization ------------------------------------------------
  async function initChatMeta() {
    const [topicsRes, actRes, profRes] = await Promise.all([
      api("/api/topics"),
      api("/api/actions"),
      api("/api/profiles"),
    ]);

    const tSel = $("new-topic");
    tSel.innerHTML = `<option value="">(global — all topics)</option>`;
    for (const t of topicsRes.topics) {
      const depth = t.split("/").length - 1;
      const opt = document.createElement("option");
      opt.value = t;
      opt.textContent = "\u00a0\u00a0".repeat(depth) + t;
      tSel.appendChild(opt);
    }

    const aSel = $("new-action");
    aSel.innerHTML = "";
    for (const a of actRes.actions) {
      const opt = document.createElement("option");
      opt.value = a.id;
      opt.textContent = `${a.id} — ${a.name}`;
      if (a.id === "ask") opt.selected = true;
      aSel.appendChild(opt);
    }

    state.profiles = profRes.profiles;
    state.roles = profRes.roles;
    const ovBox = $("role-overrides-box");
    ovBox.innerHTML = "";
    for (const role of ["reasoner", "retriever", "summarizer"]) {
      const lbl = document.createElement("label");
      lbl.textContent = role + ": ";
      const sel = document.createElement("select");
      sel.dataset.role = role;
      sel.innerHTML = `<option value="">(default: ${esc(state.roles[role] || "none")})</option>`;
      for (const pname of Object.keys(state.profiles)) {
        const o = document.createElement("option");
        o.value = pname;
        o.textContent = pname;
        sel.appendChild(o);
      }
      lbl.appendChild(sel);
      ovBox.appendChild(lbl);
    }

    await loadSessions();
  }

  async function loadSessions(q = "") {
    const data = await api(`/api/sessions?q=${encodeURIComponent(q)}`);
    const ul = $("sessions-list");
    ul.innerHTML = "";
    for (const s of data.sessions) {
      const li = document.createElement("li");
      if (state.session && state.session.id === s.id) li.classList.add("active");
      const badge = s.is_active ? "active" : "ended";
      li.innerHTML = `<strong>#${s.id} ${esc(s.topic || "global")}</strong> <span class="badge badge-${s.is_active ? "repo" : "_brain"}">${badge}</span><div class="muted">${esc(s.action)} · ${esc(s.updated_at || s.created_at)}</div>`;
      li.addEventListener("click", () => openExistingSession(s.id));
      ul.appendChild(li);
    }
  }

  $("session-search").addEventListener("input", (e) => loadSessions(e.target.value));

  $("btn-start-session").addEventListener("click", async () => {
    const roleOverrides = {};
    document.querySelectorAll("#role-overrides-box select").forEach((s) => {
      if (s.value) roleOverrides[s.dataset.role] = s.value;
    });
    const payload = {
      topic: $("new-topic").value || null,
      action: $("new-action").value,
      role_overrides: Object.keys(roleOverrides).length ? roleOverrides : null,
    };
    try {
      const res = await api("/api/sessions", { method: "POST", body: JSON.stringify(payload) });
      setActiveSession(res.session, false);
      $("chat-messages").innerHTML = `<p class="muted">Started session #${res.session.id} with clean context.</p>`;
      $("end-report-box").classList.add("hidden");
      await loadSessions($("session-search").value);
    } catch (e) {
      alert(e.message);
    }
  });

  function setActiveSession(sess, readOnly) {
    state.session = sess;
    state.readOnly = readOnly || !sess.is_active;
    $("chat-title").textContent = `Session #${sess.id} — ${sess.topic || "global"}`;
    $("chat-meta").textContent = ` [${sess.action}${state.readOnly ? ", read-only past session" : ""}]`;
    $("chat-input").disabled = state.readOnly;
    $("btn-send").disabled = state.readOnly;
    $("btn-end-session").disabled = !sess.is_active;
  }

  async function openExistingSession(id) {
    const det = await api(`/api/sessions/${id}`);
    setActiveSession(det.session, true);
    const box = $("chat-messages");
    box.innerHTML = "";
    for (const m of det.messages) {
      appendMessageBubble(m.role, m.content);
    }
    if (det.executed_code.length) {
      const panel = buildSystemPanel(
        det.executed_code.map((c) => ({
          kind: "code",
          role: c.role,
          code: c.code,
          result: { ok: c.ok, stdout: c.stdout, stderr: c.stderr, duration_ms: c.duration_ms },
        })),
        det.tokens_in,
        det.tokens_out,
        det.total_cost_usd
      );
      box.appendChild(panel);
    }
    if (!det.session.is_active) {
      showEndReport({
        summary_message: det.session.summary_path ? `summary written: ${det.session.summary_path}` : "nothing new to save",
        end_reason: det.session.end_reason,
        tokens_in: det.tokens_in,
        tokens_out: det.tokens_out,
        total_cost_usd: det.total_cost_usd,
        write_report: {
          created_files: det.created_files,
          approvals: det.approvals,
          repo_edits: det.repo_edits,
        },
      });
    } else {
      $("end-report-box").classList.add("hidden");
    }
    await loadSessions($("session-search").value);
  }

  function appendMessageBubble(role, content) {
    const div = document.createElement("div");
    div.className = `msg msg-${role === "user" ? "user" : "assistant"}`;
    div.innerHTML = `<div class="msg-role">${esc(role)}</div><div class="msg-body">${renderMarkdown(content)}</div>`;
    $("chat-messages").appendChild(div);
    $("chat-messages").scrollTop = $("chat-messages").scrollHeight;
    return div;
  }

  function buildSystemPanel(steps, tin, tout, costUsd) {
    const details = document.createElement("details");
    details.className = "sys-panel"; // collapsed (hidden) by default
    const costStr = costUsd != null ? `$${costUsd.toFixed(5)}` : "n/a";
    const summary = document.createElement("summary");
    summary.textContent = `What the system did (${steps.length} step(s), ${tin || 0}+${tout || 0} tokens, cost: ${costStr})`;
    details.appendChild(summary);

    for (const s of steps) {
      if (s.kind === "code" || s.code) {
        const blk = document.createElement("div");
        const r = s.result || {};
        blk.innerHTML =
          `<div class="muted"><strong>${esc(s.role || "")}</strong> · ${r.ok === false ? "FAILED" : "ok"} (${r.duration_ms ?? 0}ms)</div>` +
          `<pre>${esc(s.code)}</pre>` +
          (r.stdout ? `<pre>${esc(r.stdout)}</pre>` : "") +
          (r.stderr ? `<pre>${esc(r.stderr)}</pre>` : "");
        details.appendChild(blk);
      }
    }
    return details;
  }

  function appendSourceChips(container, sources) {
    if (!sources || !sources.length) return;
    const bar = document.createElement("div");
    bar.className = "sources-bar";
    for (const sp of sources) {
      const badge = detectBadge(sp);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "source-chip";
      btn.innerHTML = `<span class="badge badge-${esc(badge)}">${esc(badge)}</span><span>${esc(sp)}</span>`;
      btn.addEventListener("click", () => openSourcePreview(sp, badge));
      bar.appendChild(btn);
    }
    container.appendChild(bar);
  }

  async function openSourcePreview(path, badge) {
    $("src-badge").className = `badge badge-${badge}`;
    $("src-badge").textContent = badge;
    $("src-path").textContent = path;
    $("src-content").textContent = "Loading...";
    $("source-modal").classList.remove("hidden");
    try {
      const data = await api(`/api/sources/preview?path=${encodeURIComponent(path)}`);
      $("src-content").textContent = data.content || "(empty)";
    } catch (e) {
      $("src-content").textContent = "Error: " + e.message;
    }
  }
  $("btn-src-close").addEventListener("click", () => $("source-modal").classList.add("hidden"));
  $("source-backdrop").addEventListener("click", () => $("source-modal").classList.add("hidden"));

  // ---- Send Message & SSE Stream ------------------------------------------
  $("chat-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.session || state.readOnly) return;
    const text = $("chat-input").value.trim();
    if (!text) return;
    $("chat-input").value = "";
    $("btn-send").disabled = true;

    appendMessageBubble("user", text);
    const asstDiv = appendMessageBubble("assistant", "Working...");
    const bodyEl = asstDiv.querySelector(".msg-body");
    const liveSteps = [];
    let streamText = "";

    try {
      const { run_id } = await api(`/api/sessions/${state.session.id}/messages`, {
        method: "POST",
        body: JSON.stringify({ text }),
      });

      const es = new EventSource(`/api/runs/${run_id}/events`);
      es.onmessage = (msg) => {
        const ev = JSON.parse(msg.data);
        if (ev.type === "token") {
          streamText += ev.text;
          bodyEl.innerHTML = renderMarkdown(streamText);
        } else if (ev.type === "code") {
          liveSteps.push({ kind: "code", code: ev.code, result: {} });
        } else if (ev.type === "result") {
          const last = liveSteps[liveSteps.length - 1];
          if (last) last.result = { ok: ev.ok, stdout: ev.stdout, stderr: ev.stderr, duration_ms: ev.duration_ms };
        } else if (ev.type === "approval_required") {
          openApprovalModal(ev);
        } else if (ev.type === "done") {
          const r = ev.result;
          bodyEl.innerHTML = renderMarkdown(r.text);
          appendSourceChips(asstDiv, r.sources);
          const stepsToShow = r.steps && r.steps.length ? r.steps : liveSteps;
          asstDiv.appendChild(buildSystemPanel(stepsToShow, r.input_tokens, r.output_tokens, r.session_cost_usd));
          es.close();
          $("btn-send").disabled = state.readOnly;
        } else if (ev.type === "error") {
          bodyEl.textContent = "Error: " + ev.message;
          es.close();
          $("btn-send").disabled = state.readOnly;
        }
      };
      es.onerror = () => {
        es.close();
        $("btn-send").disabled = state.readOnly;
      };
    } catch (err) {
      bodyEl.textContent = "Error: " + err.message;
      $("btn-send").disabled = state.readOnly;
    }
  });

  // ---- Approval Modal -----------------------------------------------------
  function openApprovalModal(ev) {
    state.pendingApprovalId = ev.approval_id;
    const p = ev.payload || {};
    $("ap-action").textContent = ev.action;
    $("ap-target").textContent = p.path || p.repo || "";
    $("ap-reason").textContent = p.reason || (p.reasons ? p.reasons.join("; ") : "");
    $("ap-diff").textContent = p.diff || JSON.stringify(p, null, 2);
    $("approval-modal").classList.remove("hidden");
  }

  async function sendApprovalDecision(approved) {
    if (state.pendingApprovalId == null) return;
    const id = state.pendingApprovalId;
    state.pendingApprovalId = null;
    $("approval-modal").classList.add("hidden");
    await api(`/api/approvals/${id}/decide`, {
      method: "POST",
      body: JSON.stringify({ approved }),
    });
  }
  $("btn-ap-approve").addEventListener("click", () => sendApprovalDecision(true));
  $("btn-ap-reject").addEventListener("click", () => sendApprovalDecision(false));

  // ---- End Chat & End Report ----------------------------------------------
  function showEndReport(rep) {
    const box = $("end-report-box");
    const wr = rep.write_report || {};
    const costStr = rep.total_cost_usd != null ? `$${Number(rep.total_cost_usd).toFixed(5)}` : "n/a";
    const created = (wr.created_files || []).map((f) => `<li><code>${esc(f.path)}</code> ${esc(f.purpose || "")}</li>`).join("");
    const approvals = (wr.approvals || []).map((a) => `<li><code>${esc(a.action)}</code> <strong>${esc(a.status)}</strong></li>`).join("");
    const diffs = (wr.repo_edits || []).map((r) => `<li><code>${esc(r.repo)}:${esc(r.path)}</code> [${esc(r.status)}]<pre>${esc(r.diff || "")}</pre></li>`).join("");
    box.innerHTML =
      `<h3>Session End Report</h3>` +
      `<p><strong>Summary:</strong> ${esc(rep.summary_message)} | <strong>Ended:</strong> ${esc(rep.end_reason)}</p>` +
      `<p><strong>Tokens:</strong> ${rep.tokens_in} in + ${rep.tokens_out} out | <strong>Cost:</strong> ${costStr}</p>` +
      (created ? `<h4>Created Files</h4><ul>${created}</ul>` : "") +
      (approvals ? `<h4>Approvals</h4><ul>${approvals}</ul>` : "") +
      (diffs ? `<h4>Repository Diffs</h4><ul>${diffs}</ul>` : "");
    box.classList.remove("hidden");
  }

  $("btn-end-session").addEventListener("click", async () => {
    if (!state.session) return;
    const rep = await api(`/api/sessions/${state.session.id}/end`, { method: "POST" });
    setActiveSession(rep.session, true);
    showEndReport(rep);
    await loadSessions($("session-search").value);
  });

  // ---- Settings View ------------------------------------------------------
  async function loadSettings() {
    const data = await api("/api/settings");
    state.settingsData = data;
    $("set-git-unpushed").checked = data.git.edit_with_unpushed_commits;
    $("set-git-dirty").checked = data.git.edit_with_dirty_tree;
    $("set-sched-enabled").checked = data.scheduler.enabled;
    $("set-sched-time").value = data.scheduler.daily_time;

    $("set-sb-kind").value = data.sandbox.kind;
    $("set-sb-wall").value = data.sandbox.wall_time_s;
    $("set-sb-cpu").value = data.sandbox.cpu_time_s;
    $("set-sb-mem").value = data.sandbox.memory_mb;
    $("set-sb-rpc").value = data.sandbox.max_rpc_calls;
    $("set-sb-stdout").value = data.sandbox.stdout_cap_chars;

    const rBox = $("set-roles-box");
    rBox.innerHTML = "";
    const pNames = Object.keys(data.models.profiles || {});
    for (const [role, prof] of Object.entries(data.models.roles || {})) {
      const lbl = document.createElement("label");
      lbl.textContent = role;
      const sel = document.createElement("select");
      sel.dataset.role = role;
      for (const pn of pNames) {
        const opt = document.createElement("option");
        opt.value = pn;
        opt.textContent = pn;
        if (pn === prof) opt.selected = true;
        sel.appendChild(opt);
      }
      lbl.appendChild(sel);
      rBox.appendChild(lbl);
    }

    const pBox = $("set-profiles-box");
    pBox.innerHTML = `<table class="data-table"><thead><tr><th>Profile</th><th>Adapter</th><th>Model</th><th>Max tokens</th></tr></thead><tbody>` +
      Object.entries(data.models.profiles || {}).map(([name, p]) =>
        `<tr><td><code>${esc(name)}</code></td><td>${esc(p.adapter)}</td>` +
        `<td><input type="text" data-prof="${esc(name)}" data-field="model" value="${esc(p.model)}" /></td>` +
        `<td><input type="number" data-prof="${esc(name)}" data-field="max_tokens" value="${esc(p.max_tokens)}" /></td></tr>`
      ).join("") + `</tbody></table>`;

    const fBody = $("set-folders-body");
    fBody.innerHTML = "";
    for (const f of data.folders) {
      const tr = document.createElement("tr");
      tr.dataset.key = f.key;
      const badgeIdx = f.index_enabled_overridden ? `<span class="badge-override">override</span>` : `<span class="badge-inherit">inherit</span>`;
      const badgeDet = f.detail_overridden ? `<span class="badge-override">override</span>` : `<span class="badge-inherit">inherit</span>`;
      const badgeOcr = f.ocr_enabled_overridden ? `<span class="badge-override">override</span>` : `<span class="badge-inherit">inherit</span>`;
      tr.innerHTML =
        `<td><code>${esc(f.folder)}</code></td>` +
        `<td><select data-col="index_enabled"><option value="inherit">inherit (${f.index_enabled})</option><option value="true" ${f.index_enabled_overridden && f.index_enabled ? "selected" : ""}>true</option><option value="false" ${f.index_enabled_overridden && !f.index_enabled ? "selected" : ""}>false</option></select> ${badgeIdx}</td>` +
        `<td><select data-col="detail"><option value="inherit">inherit (${f.detail})</option><option value="low" ${f.detail_overridden && f.detail === "low" ? "selected" : ""}>low</option><option value="mid" ${f.detail_overridden && f.detail === "mid" ? "selected" : ""}>mid</option><option value="high" ${f.detail_overridden && f.detail === "high" ? "selected" : ""}>high</option></select> ${badgeDet}</td>` +
        `<td><select data-col="ocr_enabled"><option value="inherit">inherit (${f.ocr_enabled})</option><option value="true" ${f.ocr_enabled_overridden && f.ocr_enabled ? "selected" : ""}>true</option><option value="false" ${f.ocr_enabled_overridden && !f.ocr_enabled ? "selected" : ""}>false</option></select> ${badgeOcr}</td>` +
        `<td><button type="button" class="btn btn-reset">Inherit all</button></td>`;
      tr.querySelector(".btn-reset").addEventListener("click", () => {
        tr.querySelectorAll("select").forEach((s) => (s.value = "inherit"));
      });
      fBody.appendChild(tr);
    }
  }

  $("btn-save-settings").addEventListener("click", async () => {
    const cur = state.settingsData;
    if (!cur) return;
    const folderRules = { ...(cur.folder_rules || {}) };
    document.querySelectorAll("#set-folders-body tr").forEach((tr) => {
      const k = tr.dataset.key;
      const existing = folderRules[k] ? JSON.parse(JSON.stringify(folderRules[k])) : {};
      const idxEn = tr.querySelector('[data-col="index_enabled"]').value;
      const det = tr.querySelector('[data-col="detail"]').value;
      const ocrEn = tr.querySelector('[data-col="ocr_enabled"]').value;
      existing.index = existing.index || {};
      existing.ocr = existing.ocr || {};
      existing.index.enabled = idxEn === "inherit" ? null : idxEn === "true";
      existing.index.detail = det === "inherit" ? null : det;
      existing.ocr.enabled = ocrEn === "inherit" ? null : ocrEn === "true";
      folderRules[k] = existing;
    });

    const models = JSON.parse(JSON.stringify(cur.models));
    document.querySelectorAll("#set-roles-box select").forEach((s) => {
      models.roles[s.dataset.role] = s.value;
    });
    document.querySelectorAll("#set-profiles-box input").forEach((inp) => {
      const pn = inp.dataset.prof;
      const f = inp.dataset.field;
      models.profiles[pn][f] = f === "max_tokens" ? Number(inp.value) : inp.value;
    });

    const payload = {
      folder_rules: folderRules,
      git: {
        edit_with_unpushed_commits: $("set-git-unpushed").checked,
        edit_with_dirty_tree: $("set-git-dirty").checked,
      },
      scheduler: {
        enabled: $("set-sched-enabled").checked,
        daily_time: $("set-sched-time").value,
      },
      sandbox: {
        ...cur.sandbox,
        kind: $("set-sb-kind").value,
        wall_time_s: Number($("set-sb-wall").value),
        cpu_time_s: Number($("set-sb-cpu").value),
        memory_mb: Number($("set-sb-mem").value),
        max_rpc_calls: Number($("set-sb-rpc").value),
        stdout_cap_chars: Number($("set-sb-stdout").value),
      },
      models,
    };
    try {
      await api("/api/settings", { method: "PUT", body: JSON.stringify(payload) });
      $("settings-status").textContent = "Saved.";
      await loadSettings();
    } catch (e) {
      $("settings-status").textContent = "Validation error: " + e.message;
    }
  });

  // ---- Indexing View ------------------------------------------------------
  async function loadIndexingStatus() {
    const data = await api("/api/indexing/status");
    const pend = data.pending_by_topic || {};
    const keys = Object.keys(pend);
    $("idx-pending-box").innerHTML = keys.length
      ? `<table class="data-table"><thead><tr><th>Topic</th><th>New</th><th>Changed</th><th>Deleted</th></tr></thead><tbody>` +
        keys.map((k) => `<tr><td><code>${esc(k)}</code></td><td>${pend[k].new}</td><td>${pend[k].changed}</td><td>${pend[k].deleted}</td></tr>`).join("") +
        `</tbody></table>`
      : `<p class="muted">All indexed files up to date (${data.total_files} files across ${data.total_folders} folders).</p>`;

    $("idx-runs-box").innerHTML = data.runs.length
      ? `<table class="data-table"><thead><tr><th>Kind</th><th>Started</th><th>Stats</th></tr></thead><tbody>` +
        data.runs.map((r) => `<tr><td><code>${esc(r.kind)}</code></td><td>${esc(r.started_at)}</td><td><small>${esc(JSON.stringify(r.stats))}</small></td></tr>`).join("") +
        `</tbody></table>`
      : `<p class="muted">No indexing runs recorded yet.</p>`;
  }

  async function pollIndexingJob(jobId) {
    const banner = $("idx-job-status");
    banner.classList.remove("hidden");
    banner.textContent = `Job ${jobId} running...`;
    const timer = setInterval(async () => {
      const j = await api(`/api/indexing/jobs/${jobId}`);
      if (j.status === "done") {
        clearInterval(timer);
        banner.textContent = `Job ${jobId} (${j.kind}) finished: ${JSON.stringify(j.result)}`;
        loadIndexingStatus();
      } else if (j.status === "error") {
        clearInterval(timer);
        banner.textContent = `Job ${jobId} failed: ${j.error}`;
      }
    }, 500);
  }

  $("btn-idx-scan").addEventListener("click", async () => {
    const res = await api("/api/indexing/scan", { method: "POST", body: "{}" });
    $("idx-job-status").classList.remove("hidden");
    $("idx-job-status").textContent = "Scan complete: " + JSON.stringify(res.stats);
    loadIndexingStatus();
  });
  $("btn-idx-init").addEventListener("click", async () => {
    const { job_id } = await api("/api/indexing/init", { method: "POST", body: JSON.stringify({ no_ocr: true }) });
    pollIndexingJob(job_id);
  });
  $("btn-idx-update").addEventListener("click", async () => {
    const { job_id } = await api("/api/indexing/update", { method: "POST", body: "{}" });
    pollIndexingJob(job_id);
  });
  $("btn-idx-ocr-dry").addEventListener("click", async () => {
    const plan = await api("/api/indexing/ocr/dry-run", { method: "POST", body: "{}" });
    const box = $("ocr-plan-box");
    const cost = plan.estimated_cost_usd != null ? `$${plan.estimated_cost_usd.toFixed(4)}` : "n/a";
    box.innerHTML =
      `<h3>OCR Dry Run</h3>` +
      `<p>${plan.total_files} file(s), ${plan.total_pages} page(s), est. ${plan.est_input_tokens}+${plan.est_output_tokens} tokens, cost: <strong>${cost}</strong></p>` +
      (plan.total_pages > 0 ? `<button id="btn-ocr-confirm" class="btn primary">Confirm &amp; Run OCR</button>` : `<p class="muted">Nothing pending for OCR.</p>`);
    box.classList.remove("hidden");
    const cbtn = $("btn-ocr-confirm");
    if (cbtn) {
      cbtn.addEventListener("click", async () => {
        const { job_id } = await api("/api/indexing/ocr/run", { method: "POST", body: "{}" });
        pollIndexingJob(job_id);
      });
    }
  });

  // ---- Usage & Cost View --------------------------------------------------
  async function loadUsage() {
    const u = await api("/api/usage");
    const t = u.totals;
    const costStr = t.cost_usd != null ? `$${t.cost_usd.toFixed(5)}` : "n/a";
    $("usage-totals").innerHTML =
      `<div class="stat-box"><strong>Calls:</strong> ${t.calls}</div>` +
      `<div class="stat-box"><strong>Input tokens:</strong> ${t.input_tokens}</div>` +
      `<div class="stat-box"><strong>Output tokens:</strong> ${t.output_tokens}</div>` +
      `<div class="stat-box"><strong>Estimated cost:</strong> ${costStr}</div>`;

    const mkTable = (cols, rows) =>
      `<table class="data-table"><thead><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>` +
      rows.map((r) => `<tr>${r.map((v) => `<td>${esc(v)}</td>`).join("")}</tr>`).join("") +
      `</tbody></table>`;

    $("usage-role-box").innerHTML = mkTable(
      ["Role", "Calls", "In", "Out", "Cost"],
      u.per_role.map((r) => [r.role, r.calls, r.input_tokens, r.output_tokens, r.cost_usd != null ? `$${r.cost_usd.toFixed(5)}` : "n/a"])
    );
    $("usage-day-box").innerHTML = mkTable(
      ["Day", "Calls", "In", "Out", "Cost"],
      u.per_day.map((r) => [r.day, r.calls, r.input_tokens, r.output_tokens, r.cost_usd != null ? `$${r.cost_usd.toFixed(5)}` : "n/a"])
    );
    $("usage-session-box").innerHTML = mkTable(
      ["Session", "Topic", "Action", "Calls", "In", "Out", "Cost"],
      u.per_session.map((r) => [r.session_id ?? "-", r.topic || "global", r.action || "-", r.calls, r.input_tokens, r.output_tokens, r.cost_usd != null ? `$${r.cost_usd.toFixed(5)}` : "n/a"])
    );
  }
  $("btn-refresh-usage").addEventListener("click", loadUsage);

  initChatMeta().catch(console.error);
})();
