(function () {
  "use strict";

  const body = document.body;
  const state = {
    batchId: body.dataset.batchId,
    defaultScore: parseInt(body.dataset.defaultScore, 10) || 4,
    pageSize: parseInt(body.dataset.pageSize, 10) || 60,
    images: [],
    selectedIndex: -1,
    mode: "grid",
    pendingScore: null,
    zoomed: false,
  };

  const el = {
    grid: document.getElementById("grid"),
    focus: document.getElementById("focus"),
    focusImage: document.getElementById("focus-image"),
    focusParams: document.getElementById("focus-params"),
    focusQc: document.getElementById("focus-qc"),
    stats: document.getElementById("stats"),
    statusFilter: document.getElementById("status-filter"),
    toast: document.getElementById("toast"),
    helpOverlay: document.getElementById("help-overlay"),
    helpBtn: document.getElementById("help-btn"),
    helpClose: document.getElementById("help-close"),
    undoBtn: document.getElementById("undo-btn"),
  };

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, isError) {
    el.toast.textContent = message;
    el.toast.classList.add("visible");
    el.toast.classList.toggle("error", !!isError);
    window.setTimeout(() => el.toast.classList.remove("visible"), 2200);
  }

  async function api(path, opts) {
    const res = await fetch(path, opts);
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const body = await res.json();
        detail = body.error || body.detail || detail;
      } catch (err) {
        /* ignore parse error */
      }
      const error = new Error(detail);
      error.status = res.status;
      throw error;
    }
    if (res.status === 204) return null;
    return res.json();
  }

  async function loadStats() {
    const stats = await api(`/api/stats?batch=${encodeURIComponent(state.batchId)}`);
    el.stats.innerHTML = "";
    Object.entries(stats).forEach(([status, count]) => {
      const span = document.createElement("span");
      span.textContent = `${status}: ${count}`;
      el.stats.appendChild(span);
    });
  }

  async function loadImages() {
    const status = el.statusFilter.value;
    const qs = new URLSearchParams({ batch: state.batchId, limit: String(state.pageSize) });
    if (status) qs.set("status", status);
    state.images = await api(`/api/images?${qs.toString()}`);
    if (state.selectedIndex >= state.images.length) {
      state.selectedIndex = state.images.length - 1;
    }
    renderGrid();
    await loadStats();
  }

  function renderGrid() {
    el.grid.innerHTML = "";
    state.images.forEach((img, idx) => {
      const card = document.createElement("div");
      card.className = "card" + (idx === state.selectedIndex ? " selected" : "");
      card.dataset.index = String(idx);

      const image = document.createElement("img");
      image.src = img.thumb_url;
      image.loading = "lazy";
      card.appendChild(image);

      const meta = document.createElement("div");
      meta.className = "meta";
      const badge = document.createElement("span");
      badge.className = "badge " + img.status;
      badge.textContent = img.status;
      meta.appendChild(badge);
      const score = document.createElement("span");
      score.textContent = img.qc_score != null ? String(img.qc_score) : "-";
      meta.appendChild(score);
      card.appendChild(meta);

      const chips = document.createElement("div");
      chips.className = "chips";
      const failed = (img.qc_summary && img.qc_summary.failed) || [];
      failed.forEach((name) => {
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.textContent = name;
        chips.appendChild(chip);
      });
      card.appendChild(chips);

      card.addEventListener("click", () => {
        state.selectedIndex = idx;
        enterFocus();
      });

      el.grid.appendChild(card);
    });
  }

  function currentImage() {
    if (state.selectedIndex < 0 || state.selectedIndex >= state.images.length) return null;
    return state.images[state.selectedIndex];
  }

  async function enterFocus() {
    const img = currentImage();
    if (!img) return;
    state.mode = "focus";
    el.grid.classList.remove("mode-active");
    el.grid.classList.add("mode-hidden");
    el.focus.classList.remove("mode-hidden");
    el.focus.classList.add("mode-active");
    el.focusImage.classList.toggle("zoomed", state.zoomed);
    el.focusImage.src = `/media/${img.id}?size=full`;
    const detail = await api(`/api/images/${img.id}`);
    el.focusParams.innerHTML = `<dl>
      <dt>character</dt><dd>${escapeHtml(detail.character)}</dd>
      <dt>prompt</dt><dd>${escapeHtml(detail.prompt)}</dd>
      <dt>negative</dt><dd>${escapeHtml(detail.negative_prompt)}</dd>
      <dt>seed</dt><dd>${escapeHtml(detail.seed)}</dd>
      <dt>steps</dt><dd>${escapeHtml(detail.steps)}</dd>
      <dt>cfg</dt><dd>${escapeHtml(detail.cfg)}</dd>
      <dt>sampler</dt><dd>${escapeHtml(detail.sampler)}</dd>
      <dt>resolution</dt><dd>${escapeHtml(detail.resolution)}</dd>
    </dl>`;
    el.focusQc.innerHTML = "";
    const qcHeading = document.createElement("h3");
    qcHeading.textContent = "QC";
    el.focusQc.appendChild(qcHeading);
    const qcList = document.createElement("ul");
    (detail.qc_results || []).forEach((r) => {
      const li = document.createElement("li");
      li.textContent = `${r.check_name}: ${r.passed ? "pass" : "FAIL"} (${r.severity})`;
      qcList.appendChild(li);
    });
    el.focusQc.appendChild(qcList);
  }

  function enterGrid() {
    state.mode = "grid";
    el.focus.classList.remove("mode-active");
    el.focus.classList.add("mode-hidden");
    el.grid.classList.remove("mode-hidden");
    el.grid.classList.add("mode-active");
    renderGrid();
  }

  function toggleMode() {
    if (state.mode === "grid") {
      if (state.selectedIndex < 0 && state.images.length > 0) state.selectedIndex = 0;
      enterFocus();
    } else {
      enterGrid();
    }
  }

  function move(delta) {
    if (state.images.length === 0) return;
    state.selectedIndex = Math.max(0, Math.min(state.images.length - 1, state.selectedIndex + delta));
    if (state.mode === "focus") {
      enterFocus();
    } else {
      renderGrid();
    }
  }

  async function submitVerdict(verdict) {
    const img = currentImage();
    if (!img) return;
    const score = state.pendingScore != null ? state.pendingScore : state.defaultScore;
    const prevImages = state.images.slice();
    const prevIndex = state.selectedIndex;
    state.images = state.images.filter((i) => i.id !== img.id);
    if (state.selectedIndex >= state.images.length) state.selectedIndex = state.images.length - 1;
    if (state.mode === "grid") renderGrid();
    try {
      const result = await api(`/api/images/${img.id}/verdict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ verdict: verdict, score: score, note: null }),
      });
      state.pendingScore = null;
      await loadStats();
      if (state.mode === "focus") {
        if (result.next_id) {
          const nextIdx = state.images.findIndex((i) => i.id === result.next_id);
          state.selectedIndex = nextIdx >= 0 ? nextIdx : Math.max(0, state.images.length - 1);
          if (state.images.length > 0) {
            await enterFocus();
          } else {
            enterGrid();
          }
        } else {
          enterGrid();
        }
      }
      showToast(`${verdict} recorded`, false);
    } catch (err) {
      state.images = prevImages;
      state.selectedIndex = prevIndex;
      renderGrid();
      if (state.mode === "focus") await enterFocus();
      showToast(`verdict failed: ${err.message}`, true);
    }
  }

  async function bulkVerdict(ids, verdict, score, note) {
    // Reserved for a future multi-select grid action; exercises the same
    // /api/verdicts/bulk endpoint the review app server exposes.
    return api("/api/verdicts/bulk", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ids: ids,
        verdict: verdict,
        score: score != null ? score : null,
        note: note != null ? note : null,
      }),
    });
  }

  async function undo() {
    const img = currentImage();
    if (!img) return;
    try {
      await api(`/api/images/${img.id}/undo`, { method: "POST" });
      showToast("undo ok", false);
      await loadImages();
    } catch (err) {
      showToast(`undo failed: ${err.message}`, true);
    }
  }

  function toggleHelp() {
    el.helpOverlay.classList.toggle("mode-hidden");
  }

  function toggleZoom() {
    state.zoomed = !state.zoomed;
    el.focusImage.classList.toggle("zoomed", state.zoomed);
  }

  document.addEventListener("keydown", (event) => {
    if (["SELECT", "INPUT", "TEXTAREA"].includes(event.target.tagName)) return;
    switch (event.key) {
      case "j":
      case "J":
      case "ArrowDown":
      case "ArrowRight":
        move(1);
        break;
      case "k":
      case "K":
      case "ArrowUp":
      case "ArrowLeft":
        move(-1);
        break;
      case "p":
      case "P":
        submitVerdict("pass");
        break;
      case "f":
      case "F":
        submitVerdict("fix");
        break;
      case "r":
      case "R":
        submitVerdict("reject");
        break;
      case "u":
      case "U":
        undo();
        break;
      case " ":
        event.preventDefault();
        toggleMode();
        break;
      case "z":
      case "Z":
        toggleZoom();
        break;
      case "?":
        toggleHelp();
        break;
      case "1":
      case "2":
      case "3":
      case "4":
      case "5":
        state.pendingScore = parseInt(event.key, 10);
        showToast(`score set to ${state.pendingScore}`, false);
        break;
      default:
        break;
    }
  });

  el.statusFilter.addEventListener("change", loadImages);
  el.helpBtn.addEventListener("click", toggleHelp);
  el.helpClose.addEventListener("click", toggleHelp);
  el.undoBtn.addEventListener("click", undo);
  document.querySelectorAll("#focus-actions button[data-verdict]").forEach((btn) => {
    btn.addEventListener("click", () => submitVerdict(btn.dataset.verdict));
  });

  loadImages();
})();
