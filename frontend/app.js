(() => {
  const PRODUCTION_API_URL = "https://google-quantum-api.onrender.com";
  const LOCAL_API_URL = "http://127.0.0.1:8000";
  const STORAGE_KEY = "google_quantum_api_url";

  function resolveInitialApiUrl() {
    const queryApi = new URLSearchParams(window.location.search).get("api");
    if (queryApi) return queryApi.replace(/\/+$/, "");
    if (window.PLE_API_URL) return String(window.PLE_API_URL).replace(/\/+$/, "");
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved) return saved.replace(/\/+$/, "");
    const host = window.location.hostname;
    if (host === "localhost" || host === "127.0.0.1" || host === "") {
      return LOCAL_API_URL;
    }
    return PRODUCTION_API_URL;
  }

  let apiBaseUrl = resolveInitialApiUrl();

  const statusPill = document.getElementById("health-status");
  const apiConfigForm = document.getElementById("api-config-form");
  const apiUrlInput = document.getElementById("api-url-input");
  const resetApiBtn = document.getElementById("reset-api-btn");
  const spectrumForm = document.getElementById("spectrum-form");
  const runBtn = document.getElementById("run-btn");
  const presetFastBtn = document.getElementById("preset-fast-btn");
  const summaryLive = document.getElementById("summary-live");
  const convCanvas = document.getElementById("convergence-canvas");
  const eigenCanvas = document.getElementById("eigen-canvas");
  const rankMeta = document.getElementById("rank-meta");
  const experimentsTbody = document.getElementById("experiments-tbody");
  const trajectoryTbody = document.getElementById("trajectory-tbody");

  apiUrlInput.value = apiBaseUrl;

  function drawConvergence(trajectory) {
    const ctx = convCanvas.getContext("2d");
    const w = convCanvas.width;
    const h = convCanvas.height;
    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, w, h);

    if (!trajectory?.length) return;
    const pad = { top: 24, right: 24, bottom: 34, left: 64 };
    const vals = trajectory.map((pt) => pt.lambda_cost);
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    const span = Math.max(1e-6, maxV - minV);

    ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + ((h - pad.top - pad.bottom) * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(w - pad.right, y);
      ctx.stroke();
      const labelVal = (maxV - (span * i) / 4).toFixed(4);
      ctx.fillStyle = "#94a3b8";
      ctx.font = "12px monospace";
      ctx.fillText(labelVal, 6, y + 4);
    }

    ctx.strokeStyle = "#818cf8";
    ctx.lineWidth = 2.8;
    ctx.beginPath();
    trajectory.forEach((pt, idx) => {
      const x = pad.left + ((w - pad.left - pad.right) * idx) / Math.max(1, trajectory.length - 1);
      const y = pad.top + ((maxV - pt.lambda_cost) / span) * (h - pad.top - pad.bottom);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = "#e2e8f0";
    ctx.font = "600 12px system-ui, sans-serif";
    ctx.fillText(`Step 0 -> Step ${trajectory[trajectory.length - 1].step}`, pad.left, h - 10);
  }

  function drawEigenvalues(initVals, finalVals) {
    const ctx = eigenCanvas.getContext("2d");
    const w = eigenCanvas.width;
    const h = eigenCanvas.height;
    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, w, h);

    if (!initVals?.length) return;
    const pad = { top: 26, right: 24, bottom: 32, left: 48 };
    const all = [...initVals, ...finalVals];
    const minV = Math.min(...all, -0.5);
    const maxV = Math.max(...all, 0.5);
    const span = Math.max(1e-4, maxV - minV);
    const zeroY = pad.top + ((maxV - 0) / span) * (h - pad.top - pad.bottom);

    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.beginPath();
    ctx.moveTo(pad.left, zeroY);
    ctx.lineTo(w - pad.right, zeroY);
    ctx.stroke();

    const groupW = (w - pad.left - pad.right) / initVals.length;
    const barW = Math.min(24, groupW * 0.32);

    initVals.forEach((val, idx) => {
      const gx = pad.left + idx * groupW + groupW * 0.5;
      const y1 = pad.top + ((maxV - val) / span) * (h - pad.top - pad.bottom);
      ctx.fillStyle = "#64748b";
      ctx.fillRect(gx - barW - 2, Math.min(y1, zeroY), barW, Math.max(2, Math.abs(y1 - zeroY)));

      const fVal = finalVals[idx];
      const y2 = pad.top + ((maxV - fVal) / span) * (h - pad.top - pad.bottom);
      ctx.fillStyle = "#34d399";
      ctx.fillRect(gx + 2, Math.min(y2, zeroY), barW, Math.max(2, Math.abs(y2 - zeroY)));

      ctx.fillStyle = "#cbd5e1";
      ctx.font = "11px monospace";
      ctx.fillText(`λ${idx + 1}`, gx - 10, h - 10);
    });

    ctx.fillStyle = "#94a3b8";
    ctx.font = "12px system-ui, sans-serif";
    ctx.fillText("■ Initial   ■ Optimized", w - 165, 18);
  }

  function renderAnalysis(data) {
    summaryLive.replaceChildren();
    const kpiGrid = document.createElement("div");
    kpiGrid.className = "kpi-grid";
    const items = [
      ["Initial Λ Cost", String(data.initial_metrics.lambda_cost)],
      ["Optimized Λ Cost", String(data.final_metrics.lambda_cost)],
      ["Λ Reduction", `${data.lambda_reduction} (${data.lambda_reduction_pct}%)`],
      ["Energy Gap", String(data.final_metrics.e_gap)],
      ["Orbital Match", data.assignment_preserved ? "✓ Preserved" : "⚠ Shifted"],
      ["Active Coeffs", `${data.active_coefficients}/${data.total_coefficients}`],
    ];
    for (const [label, value] of items) {
      const box = document.createElement("div");
      box.className = "kpi";
      const l = document.createElement("span");
      l.className = "kpi-label";
      l.textContent = label;
      const v = document.createElement("strong");
      v.className = "kpi-value";
      v.textContent = value;
      box.append(l, v);
      kpiGrid.append(box);
    }
    summaryLive.append(kpiGrid);

    drawConvergence(data.trajectory);
    drawEigenvalues(data.eigenvalues_initial, data.eigenvalues_final);

    trajectoryTbody.replaceChildren();
    const traj = data.trajectory || [];
    const sampleStep = Math.max(1, Math.floor(traj.length / 8));
    const sampled = traj.filter((_, i) => i === 0 || i === traj.length - 1 || i % sampleStep === 0);
    for (const row of sampled) {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = String(row.step);
      const tdLam = document.createElement("td");
      tdLam.textContent = String(row.lambda_cost);
      const tdGap = document.createElement("td");
      tdGap.textContent = String(row.e_gap);
      const tdErr = document.createElement("td");
      tdErr.textContent = String(row.error_1);
      tr.append(th, tdLam, tdGap, tdErr);
      trajectoryTbody.append(tr);
    }
  }

  async function runSpectrum() {
    if (!spectrumForm.checkValidity()) {
      const invalid = spectrumForm.querySelector(":invalid");
      if (invalid) invalid.focus();
      return;
    }
    const els = spectrumForm.elements;
    const payload = {
      n_orbitals: Number(els.n_orbitals.value),
      groups: Number(els.groups.value),
      basis_rank: Number(els.basis_rank.value),
      steps: Number(els.steps.value),
      step_size: Number(els.step_size.value),
      seed: Number(els.seed.value),
    };

    runBtn.disabled = true;
    runBtn.textContent = "Optimizing…";
    try {
      const res = await fetch(`${apiBaseUrl}/api/spectrum/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      renderAnalysis(data);
    } catch (err) {
      summaryLive.replaceChildren();
      const p = document.createElement("p");
      p.textContent = `✕ Optimization error: ${err.message}`;
      summaryLive.append(p);
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = "Run Spectrum Descent";
    }
  }

  async function loadBackend() {
    statusPill.className = "status-pill status-pending";
    statusPill.textContent = "Checking API…";
    try {
      const res = await fetch(`${apiBaseUrl}/health`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const health = await res.json();
      statusPill.className = "status-pill status-ok";
      statusPill.textContent = `● Connected (NumPy ${health.numpy_version})`;

      const expRes = await fetch(`${apiBaseUrl}/api/experiments`);
      if (expRes.ok) {
        const expData = await expRes.json();
        rankMeta.textContent = `${expData.competition} — Rank ${expData.current_rank} (Best: ${expData.best_displayed_score})`;
        experimentsTbody.replaceChildren();
        for (const exp of expData.experiments || []) {
          const tr = document.createElement("tr");
          const th = document.createElement("th");
          th.scope = "row";
          th.textContent = exp.name;
          const tdScore = document.createElement("td");
          tdScore.textContent = String(exp.leaderboard_score);
          const tdCost = document.createElement("td");
          tdCost.textContent = Number(exp.chemistry_cost).toLocaleString();
          const tdMargin = document.createElement("td");
          tdMargin.textContent = Number(exp.min_error_margin_hartree).toExponential(2);
          tr.append(th, tdScore, tdCost, tdMargin);
          experimentsTbody.append(tr);
        }
      }
      await runSpectrum();
    } catch (err) {
      statusPill.className = "status-pill status-error";
      statusPill.textContent = `✕ Offline (${err.message})`;
    }
  }

  spectrumForm.addEventListener("submit", (e) => {
    e.preventDefault();
    runSpectrum();
  });

  presetFastBtn.addEventListener("click", () => {
    spectrumForm.elements.steps.value = "80";
    spectrumForm.elements.step_size.value = "0.0003";
    runSpectrum();
  });

  apiConfigForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const cleaned = apiUrlInput.value.trim().replace(/\/+$/, "");
    if (!cleaned) return;
    apiBaseUrl = cleaned;
    window.localStorage.setItem(STORAGE_KEY, apiBaseUrl);
    loadBackend();
  });

  resetApiBtn.addEventListener("click", () => {
    window.localStorage.removeItem(STORAGE_KEY);
    apiBaseUrl = resolveInitialApiUrl();
    apiUrlInput.value = apiBaseUrl;
    loadBackend();
  });

  loadBackend();
})();
