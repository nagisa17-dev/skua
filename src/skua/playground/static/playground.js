(function () {
  "use strict";

  const el = {
    form: document.getElementById("gen-form"),
    blockA: document.getElementById("block-a"),
    blockB: document.getElementById("block-b"),
    blockC: document.getElementById("block-c"),
    chipTarget: document.getElementById("chip-target"),
    chips: document.getElementById("chips"),
    negChips: document.getElementById("neg-chips"),
    tagFilter: document.getElementById("tag-filter"),
    palette: document.getElementById("palette"),
    negative: document.getElementById("negative"),
    preset: document.getElementById("preset"),
    presetSummary: document.getElementById("preset-summary"),
    loraStrength: document.getElementById("lora-strength"),
    loraStrengthValue: document.getElementById("lora-strength-value"),
    detailDetails: document.getElementById("detail-details"),
    detailStages: document.getElementById("detail-stages"),
    detailHint: document.getElementById("detail-hint"),
    seed: document.getElementById("seed"),
    seedLock: document.getElementById("seed-lock"),
    count: document.getElementById("count"),
    size: document.getElementById("size"),
    submitBtn: document.getElementById("submit-btn"),
    results: document.getElementById("results"),
    resultsMoreHint: document.getElementById("results-more-hint"),
    recoverableSection: document.getElementById("recoverable-section"),
    recoverableList: document.getElementById("recoverable-list"),
    toast: document.getElementById("toast"),
    artistStyleChips: document.getElementById("artist-style-chips"),
    styleLoraIndicator: document.getElementById("style-lora-indicator"),
    blenderRows: document.getElementById("blender-rows"),
    blenderAdd: document.getElementById("blender-add"),
    comboName: document.getElementById("combo-name"),
    comboSave: document.getElementById("combo-save"),
    comboLoad: document.getElementById("combo-load"),
    comboDelete: document.getElementById("combo-delete"),
    railTabs: document.getElementById("rail-tabs"),
    tabHistory: document.getElementById("tab-history"),
    historyList: document.getElementById("history-list"),
    historyMore: document.getElementById("history-more"),
    historyPagerStatus: document.getElementById("history-pager-status"),
    tabGallery: document.getElementById("tab-gallery"),
    galleryGrid: document.getElementById("gallery-grid"),
    galleryMore: document.getElementById("gallery-more"),
    galleryPagerStatus: document.getElementById("gallery-pager-status"),
    galleryFavoriteOnly: document.getElementById("gallery-favorite-only"),
    galleryShowExcluded: document.getElementById("gallery-show-excluded"),
    galleryModel: document.getElementById("gallery-model"),
    tabSaved: document.getElementById("tab-saved"),
    tabAb: document.getElementById("tab-ab"),
    savedName: document.getElementById("saved-name"),
    savedMemo: document.getElementById("saved-memo"),
    savedSave: document.getElementById("saved-save"),
    savedList: document.getElementById("saved-list"),
    abBContent: document.getElementById("ab-b-content"),
    abBStyle: document.getElementById("ab-b-style"),
    abRun: document.getElementById("ab-run"),
    abDetailRun: document.getElementById("ab-detail-run"),
    abResult: document.getElementById("ab-result"),
    lightbox: document.getElementById("lightbox"),
    lightboxBackdrop: document.querySelector("#lightbox .lightbox-backdrop"),
    lightboxImg: document.getElementById("lightbox-img"),
    lightboxSeed: document.getElementById("lightbox-seed"),
    lightboxFav: document.getElementById("lightbox-fav"),
    lightboxExclude: document.getElementById("lightbox-exclude"),
    lightboxPrev: document.getElementById("lightbox-prev"),
    lightboxNext: document.getElementById("lightbox-next"),
    lightboxClose: document.getElementById("lightbox-close"),
    lightboxDetail: document.getElementById("lightbox-detail"),
    lightboxDetailPrompt: document.getElementById("lightbox-detail-prompt"),
    lightboxDetailModel: document.getElementById("lightbox-detail-model"),
    lightboxDetailPreset: document.getElementById("lightbox-detail-preset"),
    lightboxDetailCreated: document.getElementById("lightbox-detail-created"),
    lightboxDetailSeq: document.getElementById("lightbox-detail-seq"),
  };

  const PENDING_STATUSES = new Set(["planned", "generating"]);
  const FAILED_STATUSES = new Set(["gen_failed"]);
  // Terminal, user-initiated stop (docs/superpowers/plans/2026-08-28-status-cancel.md §3).
  // Deliberately NOT in PENDING_STATUSES: pollOnce() must stop polling once every image in
  // a run has settled to cancelled, same as it already does for generated/gen_failed.
  const CANCELLED_STATUSES = new Set(["cancelled"]);
  let pollTimer = null;
  let toastTimer = null;
  const runsById = new Map(); // batch_id -> { cardsWrap, imageIds }
  // Subset of runsById's keys that pollOnce() actually polls -- everything except the
  // center-restored stale/terminal history runs (design 2026-08-29-persistent-results.md
  // §2.2: "/api/status가 실제 실행 중이라고 확인한 배치만 polling한다"). Every other run
  // (a fresh submit, an A/B run, a 기록 rerun, an active batch restored from /api/status)
  // is pollable exactly as before this feature.
  const pollableIds = new Set();
  // Center-results boot restore window (design §2.1): 10 batches, matching the "최대 4장 x
  // 10배치 = 40장" budget the design explicitly sizes against.
  const CENTER_RESTORE_LIMIT = 10;
  const presetsById = new Map(); // preset id -> preset object from /api/config
  let savedByName = new Map(); // saved combo name -> {name, memo, body, saved_at}
  let lastSeed = null; // seed of the most recently listed history entry -- for 시드 고정
  let historyEntries = []; // every /api/history entry loaded so far (across 더 보기 pages),
  // for the 다시 생성 click handler and for building a lightbox image set from a batch id.
  let historyCursor = null; // next_cursor of the last loaded page, or null at the end
  let historyHasMore = false;
  let historyLoadingMore = false; // 더 보기 double-click guard

  // Every /api/gallery image loaded so far (across 더 보기 pages) -- also the ordered set
  // the shared lightbox steps through when opened from the gallery grid (design §4's
  // "현재 로드된 grid 범위 안에서 이동"). Each entry carries the full HG-3 response shape
  // (id/batch_id/seq/seed/created_at/status/favorite/excluded/model/prompt/preset), unlike
  // a history entry's image, which only has id/seq/seed/status/favorite/excluded -- that
  // extra shape is what the lightbox detail panel below keys off of.
  let galleryImages = [];
  let galleryCursor = null;
  let galleryHasMore = false;
  let galleryLoadingMore = false; // 더 보기 double-click guard
  let galleryLoaded = false; // lazy-load guard: fetch only the first time the tab is opened

  // Shared lightbox state (design §3/§4): the ordered image set it was opened from --
  // a batch's media-backed images for a history card, later a gallery page's grid -- and
  // the index of the one currently shown. {id, seed, favorite, excluded} per entry.
  let lightboxImages = [];
  let lightboxIndex = 0;
  let lightboxLastFocus = null; // element to restore focus to on close

  const NEGATIVE_CATEGORY = "negative_preset";
  const MAX_ARTISTS = 4; // mirrors skua.playground.artists.MAX_ARTISTS

  let categories = []; // [{id, label, tags}] from /api/tags
  let favorites = []; // tag strings, most-recently-starred order from the server
  let tagCategoryById = new Map(); // tag string -> category id, rebuilt on every loadTags()

  // Two ordered arrays, each the single source of truth for its own chip strip. A tag
  // clicked from the negative_preset category (or a favourite that traces back to it)
  // lands in negChips and is rendered/serialized separately from the positive chips.
  let chips = []; // {tag, weight, category} — positive prompt strip
  let negChips = []; // {tag, weight, category} — negative prompt strip

  let blender = []; // {tag, weight} — up to MAX_ARTISTS entries, feeds [C] via combos
  let combosByName = new Map(); // combo name -> {name, artists} from /api/artist-combos

  // Registered artist-style chips (skua.playground.artist_styles), loaded from
  // /api/config alongside presets. `trained` entries also carry `lora_name` and
  // `default_strength`; `native` entries (ink_lines/soft_light-style) carry neither.
  let artistStyles = []; // [{id, label, prompt_tag, lora_name, default_strength, trained}]
  let artistStylesById = new Map();

  // At most one trained style LoRA selected at a time (design decision 21). `row` is the
  // exact object reference pushed into `blender` for this selection's prompt tag -- used
  // (by identity, not index, since blender rows can be reordered/deleted) both to remove
  // that row again on 해제/replace, and to detect the row was edited/deleted out from under
  // the selection so the indicator doesn't lie about what's actually going to be submitted.
  // `row` is `null` for a selection restored from a recorded body (다시 생성 / 저장된 조합),
  // whose [C] text is already-final plain text, not a live blender row (applyBody's
  // existing "loaded text is the sole source of truth" contract) -- 해제 there just drops
  // the LoRA selection, leaving the loaded text for the user to edit by hand if they want.
  let selectedStyleLora = null; // {id, label, tag, row} | null

  // Matches a tag already in "(core:weight)" form -- typed by hand, or the output of an
  // earlier call to formatWeighted -- so a re-weight doesn't double-wrap it. `core` may
  // contain backslash-escaped parens (`\(`, `\)`) but no *unescaped* ones, so a multi-tag
  // string like "(a:1.2), (b:0.8)" (which has an unescaped ")" then "(" in the middle)
  // fails to match here and passes through unwrapped instead of being swallowed as one
  // giant "weighted tag". Mirrors skua.playground.artists._WEIGHTED_FORM.
  const WEIGHTED_FORM_RE = /^\(((?:\\.|[^()])*):([0-9.]+)\)$/;

  // Mirrors skua.playground.artists._escape_for_weight_syntax exactly: backslash first,
  // then the characters that would otherwise be mistaken for attention-weight syntax.
  function escapeForWeightSyntax(text) {
    return text
      .replace(/\\/g, "\\\\")
      .replace(/\(/g, "\\(")
      .replace(/\)/g, "\\)")
      .replace(/:/g, "\\:");
  }

  // Mirrors skua.playground.artists.format_weighted exactly, so the client and the server
  // never disagree about what "(tag:1.2)" looks like -- including escaping literal
  // parens/colons inside a tag, and not double-wrapping a tag that is already "(core:w)".
  function formatWeighted(tag, weight) {
    const cleaned = tag.trim();
    const match = cleaned.match(WEIGHTED_FORM_RE);
    let core = match ? match[1] : cleaned;
    const w = Math.round(Number(weight) * 100) / 100;
    if (w === 1) return core;
    if (!match) core = escapeForWeightSyntax(core);
    return `(${core}:${String(w)})`;
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // `actions`, when given, is an array of {label, onClick} rendered as compact inline
  // buttons inside the toast (docs/superpowers/plans/2026-08-28-status-cancel.md §3's
  // "생성 중" 409 UX) -- no separate modal. A toast with actions stays up long enough to
  // actually click (8s) instead of the plain 2.6s message flash; clicking either action
  // dismisses the toast immediately, before running the handler.
  function hideToast() {
    el.toast.classList.remove("visible");
  }

  function showToast(message, isError, actions) {
    if (toastTimer) {
      window.clearTimeout(toastTimer);
      toastTimer = null;
    }
    el.toast.innerHTML = "";
    const text = document.createElement("span");
    text.className = "toast-text";
    text.textContent = message;
    el.toast.appendChild(text);
    const hasActions = !!(actions && actions.length);
    if (hasActions) {
      const bar = document.createElement("div");
      bar.className = "toast-actions";
      actions.forEach((action) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "toast-action";
        btn.textContent = action.label;
        btn.addEventListener("click", () => {
          hideToast();
          action.onClick();
        });
        bar.appendChild(btn);
      });
      el.toast.appendChild(bar);
    }
    el.toast.classList.add("visible");
    el.toast.classList.toggle("error", !!isError);
    el.toast.classList.toggle("has-actions", hasActions);
    toastTimer = window.setTimeout(hideToast, hasActions ? 8000 : 2600);
  }

  // Structured error bodies ({code, message, ...} -- generation_queue_full,
  // ab_side_a_already_tracked, recover_*) all carry a Korean `.message`, extracted here
  // uniformly so every caller's plain `err.message` fallback already reads correctly
  // without needing to know which endpoint it came from (docs/superpowers/plans/
  // 2026-09-04-generation-queue.md Task 3 -- generate/ab no longer 409 while busy, so
  // there is no structured-detail consumer left besides this plain-message extraction).
  async function api(path, opts) {
    const res = await fetch(path, opts);
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const body = await res.json();
        const rawDetail = body.detail !== undefined ? body.detail : body.error;
        if (typeof rawDetail === "string") detail = rawDetail;
        else if (rawDetail && typeof rawDetail.message === "string") detail = rawDetail.message;
        else if (Array.isArray(rawDetail) && rawDetail[0] && rawDetail[0].msg)
          // pydantic 배열형 422 — 방어적 요약 (서버 핸들러가 놓친 경로 대비)
          detail = rawDetail[0].msg;
      } catch (err) {
        /* ignore parse error */
      }
      const error = new Error(detail);
      error.status = res.status;
      throw error;
    }
    return res.json();
  }

  el.loraStrength.addEventListener("input", () => {
    el.loraStrengthValue.textContent = Number(el.loraStrength.value).toFixed(2);
  });

  async function loadPresets() {
    try {
      const cfg = await api("/api/config");
      presetsById.clear();
      el.preset.innerHTML = "";
      (cfg.presets || []).forEach((preset, idx) => {
        presetsById.set(preset.id, preset);
        const opt = document.createElement("option");
        opt.value = preset.id;
        opt.textContent = preset.label;
        if (idx === 0) opt.selected = true;
        el.preset.appendChild(opt);
      });
      const detail = cfg.detail || { available: false, stages: [] };
      detailStages = detail.stages || [];
      detailAvailable = !!detail.available;
      detailUnavailableReason = detail.unavailable_reason || "";
      if (detail.denoise) detailDenoiseRange = detail.denoise;
      renderDetailStages();
      applyPreset();
      artistStyles = cfg.artist_styles || [];
      artistStylesById = new Map(artistStyles.map((s) => [s.id, s]));
      renderArtistStyleChips();
    } catch (err) {
      showToast("프리셋 목록을 불러오지 못했습니다", true);
    }
  }

  function applyPreset() {
    const p = presetsById.get(el.preset.value);
    if (!p) return;
    const kind = p.prediction === "v" ? "v-pred" : "eps";
    const rescale = p.rescale_multiplier === null ? "" : ` · RescaleCFG ${p.rescale_multiplier}`;
    el.presetSummary.textContent =
      `${p.model} · ${kind} · CFG ${p.cfg} · ${p.sampler}/${p.scheduler} · ${p.steps} steps${rescale}`;
  }
  el.preset.addEventListener("change", applyPreset);

  // -------------------------------------------------------------- detailer stages
  //
  // Filled from /api/config; the labels, tooltips, defaults and ranges all come from the
  // server (skua.comfy.detailer.DETAILER_STAGES) so there is no second copy to drift.
  let detailStages = [];
  let detailAvailable = false;
  let detailUnavailableReason = "";
  let detailDenoiseRange = { min: 0.35, max: 0.65, step: 0.05 };

  function renderDetailStages() {
    el.detailStages.innerHTML = "";
    detailStages.forEach((stage) => {
      const card = document.createElement("div");
      card.className = "detail-stage";
      card.dataset.stage = stage.key;
      const options = stage.guide_size_options
        .map((v) => `<option value="${v}"${v === stage.default_guide_size ? " selected" : ""}>${v}</option>`)
        .join("");
      card.innerHTML = `
        <label class="detail-toggle">
          <input type="checkbox" class="detail-enabled" data-stage="${escapeHtml(stage.key)}">
          <span>${escapeHtml(stage.label)} 디테일러</span>
        </label>
        <div class="detail-body">
          <label>denoise <span class="detail-denoise-value">${stage.default_denoise.toFixed(2)}</span></label>
          <input type="range" class="detail-denoise"
                 min="${detailDenoiseRange.min}" max="${detailDenoiseRange.max}"
                 step="${detailDenoiseRange.step}" value="${stage.default_denoise}"
                 title="${escapeHtml(stage.tooltip)}">
          <p class="hint-sm">${escapeHtml(stage.tooltip)}</p>
          <label>guide_size</label>
          <select class="detail-guide-size">${options}</select>
          <label>wildcard</label>
          <input type="text" class="detail-wildcard" value="${escapeHtml(stage.default_wildcard)}"
                 placeholder="비우면 프롬프트만 사용">
        </div>
      `;
      el.detailStages.appendChild(card);
    });
    applyDetailAvailability();
    syncDetailBodies();
  }

  // A disabled stage keeps its controls visible but dimmed and non-interactive: the values
  // still travel with the request (that is what makes the A/B OFF leg a real control), so
  // hiding them would misrepresent what is being sent.
  function syncDetailBodies() {
    el.detailStages.querySelectorAll(".detail-stage").forEach((card) => {
      const on = card.querySelector(".detail-enabled").checked;
      card.classList.toggle("is-off", !on);
    });
  }

  function applyDetailAvailability() {
    const inputs = el.detailStages.querySelectorAll("input, select");
    inputs.forEach((node) => {
      node.disabled = !detailAvailable;
      if (!detailAvailable) node.title = detailUnavailableReason || "";
    });
    el.detailHint.textContent = detailAvailable
      ? "1.5배 hires 업스케일 후 손 → 얼굴 순으로 다시 그립니다. 생성 시간이 2~4배 늘어납니다."
      : detailUnavailableReason || "디테일 보정을 사용할 수 없습니다.";
    el.detailHint.classList.toggle("warn", !detailAvailable);
  }

  el.detailStages.addEventListener("change", (event) => {
    if (event.target.classList.contains("detail-enabled")) syncDetailBodies();
  });

  el.detailStages.addEventListener("input", (event) => {
    if (!event.target.classList.contains("detail-denoise")) return;
    const value = Number(event.target.value).toFixed(2);
    event.target.closest(".detail-stage").querySelector(".detail-denoise-value").textContent = value;
  });

  // -------------------------------------------------------------- tag palette

  async function loadTags() {
    try {
      const data = await api("/api/tags");
      categories = data.categories || [];
      favorites = data.favorites || [];
      tagCategoryById = new Map();
      categories.forEach((category) => {
        category.tags.forEach((tag) => {
          if (!tagCategoryById.has(tag)) tagCategoryById.set(tag, category.id);
        });
      });
      renderPalette();
    } catch (err) {
      showToast("태그 팔레트를 불러오지 못했습니다", true);
    }
  }

  function renderPalette() {
    const filterText = el.tagFilter.value.trim().toLowerCase();

    function renderSection(label, tags, categoryId) {
      const filtered = filterText
        ? tags.filter((tag) => tag.toLowerCase().includes(filterText))
        : tags;
      if (!filtered.length) return;
      const section = document.createElement("section");
      const heading = document.createElement("h4");
      heading.textContent = label;
      section.appendChild(heading);
      filtered.forEach((tag) => {
        const isFav = favorites.includes(tag);
        // Favourites have no category of their own — look up the tag's home category so
        // a favourited negative-preset tag still routes to the negative chip strip.
        const tagCategory = categoryId || tagCategoryById.get(tag) || "";
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "tag-btn";
        btn.dataset.tag = tag;
        btn.dataset.category = tagCategory;
        btn.innerHTML = `<span class="tag-star" data-tag="${escapeHtml(tag)}">${isFav ? "★" : "☆"}</span><span class="tag-label">${escapeHtml(tag)}</span>`;
        section.appendChild(btn);
      });
      el.palette.appendChild(section);
    }

    el.palette.innerHTML = "";
    renderSection("★ 즐겨찾기", favorites, null);
    categories.forEach((category) => renderSection(category.label, category.tags, category.id));
  }

  el.tagFilter.addEventListener("input", renderPalette);

  el.palette.addEventListener("click", (event) => {
    const star = event.target.closest(".tag-star");
    if (star) {
      toggleFavorite(star.dataset.tag);
      return;
    }
    const btn = event.target.closest(".tag-btn");
    if (btn) addChip(btn.dataset.tag, btn.dataset.category);
  });

  async function toggleFavorite(tag) {
    const next = favorites.includes(tag)
      ? favorites.filter((t) => t !== tag)
      : [...favorites, tag];
    try {
      const result = await api("/api/tags/favorites", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tags: next }),
      });
      favorites = result.favorites || [];
      renderPalette();
    } catch (err) {
      showToast("즐겨찾기 저장 실패", true);
    }
  }

  // -------------------------------------------------------------- chips
  //
  // Two independent chip strips, each an ordered array that is the sole source of truth
  // for its own DOM (a click anywhere always triggers a pure re-render, never a patch).
  // Which strip a tag lands in is decided once, at add time, by its category: anything
  // from negative_preset goes to negChips and is later folded into the negative textarea
  // on submit; everything else goes to chips and is folded into the positive prompt.

  function addChip(tag, category) {
    const target = category === NEGATIVE_CATEGORY ? negChips : chips;
    if (target.some((c) => c.tag === tag)) return;
    target.push({ tag, weight: 1.0, category: category || "" });
    if (category === NEGATIVE_CATEGORY) renderNegChips();
    else renderChips();
  }

  function renderChipList(container, list) {
    container.innerHTML = "";
    list.forEach((chip, i) => {
      const w = chip.weight ?? 1.0;
      const node = document.createElement("span");
      node.className = "chip";
      node.innerHTML = `
        <button type="button" class="chip-move" data-i="${i}" data-d="-1" title="왼쪽으로">◀</button>
        <span class="chip-text">${escapeHtml(chip.tag)}</span>
        <input type="range" class="chip-w" data-i="${i}" min="0.5" max="1.5" step="0.05" value="${w}">
        <span class="chip-wv" data-i="${i}">${w.toFixed(2)}</span>
        <button type="button" class="chip-move" data-i="${i}" data-d="1" title="오른쪽으로">▶</button>
        <button type="button" class="chip-del" data-i="${i}" title="제거">×</button>
      `;
      container.appendChild(node);
    });
  }

  function renderChips() {
    renderChipList(el.chips, chips);
  }

  function renderNegChips() {
    renderChipList(el.negChips, negChips);
  }

  function wireChipStrip(container, list, render) {
    container.addEventListener("click", (event) => {
      const move = event.target.closest(".chip-move");
      if (move) {
        const i = Number(move.dataset.i);
        const j = i + Number(move.dataset.d);
        if (j < 0 || j >= list.length) return;
        [list[i], list[j]] = [list[j], list[i]];
        render();
        return;
      }
      const del = event.target.closest(".chip-del");
      if (del) {
        list.splice(Number(del.dataset.i), 1);
        render();
      }
    });
    // Delegated `input` listener so a slider drag only patches its own readout — a full
    // re-render mid-drag would tear down the slider element and drop pointer capture.
    container.addEventListener("input", (event) => {
      const slider = event.target.closest(".chip-w");
      if (!slider) return;
      const i = Number(slider.dataset.i);
      const w = Number(slider.value);
      list[i].weight = w;
      const readout = container.querySelector(`.chip-wv[data-i="${i}"]`);
      if (readout) readout.textContent = w.toFixed(2);
    });
  }

  wireChipStrip(el.chips, chips, renderChips);
  wireChipStrip(el.negChips, negChips, renderNegChips);

  // Chips whose exact tag text (case-folded) is already present in the corresponding
  // textarea are dropped before joining — clicking a tag you already typed by hand
  // shouldn't duplicate it in the request body.
  function chipsToText(list, existingText) {
    const haystack = existingText.toLowerCase();
    return list
      .filter((c) => !haystack.includes(c.tag.toLowerCase()))
      .map((c) => formatWeighted(c.tag, c.weight))
      .join(", ");
  }

  // -------------------------------------------------------------- artist blender
  //
  // `blender` is the source of truth for what it renders, but the user can also type
  // directly into [C]. `blenderPrefix` is whatever the user typed that ISN'T blender
  // output, captured ONCE the first time we notice the field diverged from what we last
  // wrote, and then reused as-is on every later write -- `field = [prefix, computed].join`.
  // Capturing it once (instead of re-capturing the whole field, prefix-plus-old-computed
  // included, on every call) is what stops a slider drag from re-appending the computed
  // part on top of itself each tick. `lastBlenderComputed` is only used to detect that
  // divergence: it's the pure blender output half of whatever we last wrote.

  let blenderPrefix = "";
  let lastBlenderComputed = "";

  function updateBlockC() {
    const computed = blender
      .filter((a) => a.tag.trim())
      .map((a) => formatWeighted(a.tag, a.weight))
      .join(", ");
    const current = el.blockC.value;
    const lastWritten = [blenderPrefix, lastBlenderComputed].filter(Boolean).join(", ");
    if (!current.trim()) {
      // The user cleared [C] by hand -- drop the captured prefix and let the blender own
      // the field again.
      blenderPrefix = "";
    } else if (current !== lastWritten) {
      // The field holds something other than what we last wrote -- capture it as the new
      // prefix, once, rather than re-capturing (and thereby re-appending old computed
      // output) on every subsequent call.
      blenderPrefix = current;
    }
    el.blockC.value = [blenderPrefix, computed].filter(Boolean).join(", ");
    lastBlenderComputed = computed;
  }

  function renderBlender() {
    el.blenderRows.innerHTML = "";
    blender.forEach((entry, i) => {
      const row = document.createElement("div");
      row.className = "blender-row";
      row.innerHTML = `
        <input type="text" class="blender-tag" data-i="${i}" value="${escapeHtml(entry.tag)}" placeholder="화가 이름">
        <input type="range" class="blender-w" data-i="${i}" min="0.5" max="1.5" step="0.05" value="${entry.weight}">
        <span class="blender-wv" data-i="${i}">${Number(entry.weight).toFixed(2)}</span>
        <button type="button" class="blender-del" data-i="${i}" title="제거">×</button>
      `;
      el.blenderRows.appendChild(row);
    });
    el.blenderAdd.disabled = blender.length >= MAX_ARTISTS;
    updateBlockC();
  }

  // ---------------------------------------------------- registered artist-style chips

  function renderArtistStyleChips() {
    el.artistStyleChips.innerHTML = "";
    artistStyles.forEach((style) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tag-btn artist-style-chip" + (style.trained ? " is-trained" : "");
      if (selectedStyleLora && selectedStyleLora.id === style.id) {
        btn.classList.add("is-active");
      }
      btn.dataset.id = style.id;
      btn.title = style.trained
        ? `학습된 화풍 LoRA · 기본 강도 ${style.default_strength}`
        : "네이티브 화가 태그 (LoRA 없음)";
      btn.textContent = style.trained ? `🎨 ${style.label}` : style.label;
      el.artistStyleChips.appendChild(btn);
    });
  }

  function renderStyleLoraIndicator() {
    if (!selectedStyleLora) {
      el.styleLoraIndicator.hidden = true;
      el.styleLoraIndicator.innerHTML = "";
      return;
    }
    el.styleLoraIndicator.hidden = false;
    el.styleLoraIndicator.innerHTML = `
      <span>활성 화풍 LoRA: <strong>${escapeHtml(selectedStyleLora.label)}</strong></span>
      <button type="button" id="style-lora-clear">해제</button>
    `;
  }

  // If the row backing the current selection was deleted, or its tag text was edited away
  // from the registered prompt_tag, the selection no longer reflects what will actually be
  // submitted -- drop it rather than keep showing a LoRA indicator for a tag that isn't in
  // [C] (or isn't the artist's tag) any more. A `row` of `null` (a selection restored from
  // a recorded body, not a live blender row) has nothing to check here and is left alone.
  function syncStyleLoraGuard() {
    if (!selectedStyleLora || !selectedStyleLora.row) return;
    const stillPresent =
      blender.includes(selectedStyleLora.row) && selectedStyleLora.row.tag === selectedStyleLora.tag;
    if (!stillPresent) {
      selectedStyleLora = null;
      renderStyleLoraIndicator();
      renderArtistStyleChips();
    }
  }

  function clearStyleLoraSelection() {
    if (!selectedStyleLora) return;
    if (selectedStyleLora.row) {
      const idx = blender.indexOf(selectedStyleLora.row);
      if (idx !== -1) blender.splice(idx, 1);
    }
    selectedStyleLora = null;
    renderBlender();
    renderStyleLoraIndicator();
    renderArtistStyleChips();
  }

  // Adds `tag` to the blender (respecting MAX_ARTISTS and exact-tag dedup, same as a
  // manually typed row) unless it's already there. Returns the row object (existing or
  // newly pushed) on success, or `null` if the blender is full and nothing was added.
  function addBlenderTag(tag) {
    const existing = blender.find((a) => a.tag === tag);
    if (existing) return existing;
    if (blender.length >= MAX_ARTISTS) {
      showToast("최대 4명까지 추가할 수 있어요", true);
      return null;
    }
    const row = { tag, weight: 1.0 };
    blender.push(row);
    return row;
  }

  function addNativeStyleTag(style) {
    const row = addBlenderTag(style.prompt_tag);
    if (row) renderBlender();
  }

  // Clicking a trained chip is atomic (design §화가 블렌더 integration): adds its
  // prompt_tag to [C], selects its LoRA, and sets the strength slider to its
  // default_strength. Selecting a different trained chip replaces the previous one --
  // its blender row is removed first, so at most one trained-chip tag/LoRA pair is ever
  // active at once.
  function selectTrainedStyle(style) {
    clearStyleLoraSelection();
    const row = addBlenderTag(style.prompt_tag);
    if (!row) return; // blender was full even after freeing the previous selection's slot
    selectedStyleLora = { id: style.id, label: style.label, tag: style.prompt_tag, row };
    renderBlender();
    const strength = style.default_strength != null ? style.default_strength : 0.8;
    el.loraStrength.value = strength;
    el.loraStrengthValue.textContent = Number(strength).toFixed(2);
    renderStyleLoraIndicator();
    renderArtistStyleChips();
  }

  el.artistStyleChips.addEventListener("click", (event) => {
    const btn = event.target.closest(".artist-style-chip");
    if (!btn) return;
    const style = artistStylesById.get(btn.dataset.id);
    if (!style) return;
    if (style.trained) selectTrainedStyle(style);
    else addNativeStyleTag(style);
  });

  el.styleLoraIndicator.addEventListener("click", (event) => {
    if (event.target.closest("#style-lora-clear")) clearStyleLoraSelection();
  });

  el.blenderAdd.addEventListener("click", () => {
    if (blender.length >= MAX_ARTISTS) {
      showToast("최대 4명까지 추가할 수 있어요", true);
      return;
    }
    blender.push({ tag: "", weight: 1.0 });
    renderBlender();
  });

  el.blenderRows.addEventListener("input", (event) => {
    const i = Number(event.target.dataset.i);
    if (Number.isNaN(i) || !blender[i]) return;
    if (event.target.classList.contains("blender-tag")) {
      blender[i].tag = event.target.value;
      updateBlockC();
      syncStyleLoraGuard();
    } else if (event.target.classList.contains("blender-w")) {
      blender[i].weight = Number(event.target.value);
      const readout = el.blenderRows.querySelector(`.blender-wv[data-i="${i}"]`);
      if (readout) readout.textContent = blender[i].weight.toFixed(2);
      updateBlockC();
    }
  });

  el.blenderRows.addEventListener("click", (event) => {
    const del = event.target.closest(".blender-del");
    if (del) {
      blender.splice(Number(del.dataset.i), 1);
      renderBlender();
      syncStyleLoraGuard();
    }
  });

  function renderComboOptions() {
    el.comboLoad.innerHTML = '<option value="">저장된 조합 불러오기…</option>';
    combosByName.forEach((combo) => {
      const opt = document.createElement("option");
      opt.value = combo.name;
      opt.textContent = combo.name;
      el.comboLoad.appendChild(opt);
    });
  }

  async function loadCombos() {
    try {
      const data = await api("/api/artist-combos");
      combosByName = new Map((data.combos || []).map((c) => [c.name, c]));
      renderComboOptions();
    } catch (err) {
      // Combos are a convenience feature; a failed load shouldn't block the rest of the UI.
    }
  }

  el.comboLoad.addEventListener("change", () => {
    const combo = combosByName.get(el.comboLoad.value);
    if (!combo) return;
    blender = combo.artists.map((a) => ({ tag: a.tag, weight: a.weight }));
    renderBlender();
    // Saved artist combos (skua.playground.artists) carry only {tag, weight} -- no LoRA
    // identity -- so loading one always drops whatever trained-style selection was active;
    // its row is gone from `blender` regardless, and syncStyleLoraGuard's identity check
    // would already catch that, but this is more direct about *why*.
    syncStyleLoraGuard();
  });

  el.comboSave.addEventListener("click", async () => {
    const name = el.comboName.value.trim();
    if (!name) {
      showToast("조합 이름을 입력하세요", true);
      return;
    }
    const artists = blender.filter((a) => a.tag.trim());
    if (!artists.length) {
      showToast("추가된 화가가 없어요", true);
      return;
    }
    try {
      const data = await api("/api/artist-combos", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, artists }),
      });
      combosByName = new Map((data.combos || []).map((c) => [c.name, c]));
      renderComboOptions();
      el.comboLoad.value = name;
      showToast("조합을 저장했어요");
    } catch (err) {
      showToast(err.message || "조합 저장 실패", true);
    }
  });

  el.comboDelete.addEventListener("click", async () => {
    const name = el.comboLoad.value;
    if (!name) {
      showToast("삭제할 조합을 선택하세요", true);
      return;
    }
    try {
      const data = await api(`/api/artist-combos/${encodeURIComponent(name)}`, {
        method: "DELETE",
      });
      combosByName = new Map((data.combos || []).map((c) => [c.name, c]));
      renderComboOptions();
    } catch (err) {
      showToast(err.message || "조합 삭제 실패", true);
    }
  });

  function buildCard(imageId) {
    const card = document.createElement("div");
    card.className = "card status-planned";
    card.dataset.imageId = imageId;
    card.dataset.cardImageId = imageId;
    card.innerHTML = `
      <div class="spinner-wrap"><div class="spinner"></div></div>
      <div class="caption"><span class="seed"></span><span class="status">대기 중</span></div>
    `;
    return card;
  }

  // -------------------------------------------------------------- favorites (재학습 후보)
  // ------------------------------------------------------------------- excluded (제외)
  //
  // ★ and ✕ are server-driven on every render (`image.favorite`/`image.excluded`,
  // refreshed by each /api/batch or /api/history poll), but a click updates the DOM
  // immediately rather than waiting on the next poll -- polling stops once every image in
  // view is done, so a click on an already-finished card would otherwise never visibly
  // react. Both endpoints echo BOTH flags (the server clears the opposite mark in the
  // same UPDATE -- Repo._set_mark), so a click repaints from the response rather than
  // from local state: that is the only way the *other* control on the same card ever
  // learns it just got cleared. On a failed request the optimistic flip is rolled back
  // and every other control for the same image (a result card and its history thumbnail
  // can both be on screen at once) is kept in sync with whichever one was clicked.

  function favStarHtml(imageId, favorite) {
    return (
      `<button type="button" class="fav-star" data-image-id="${escapeHtml(imageId)}"` +
      ` data-fav="${favorite ? "1" : "0"}" title="재학습 후보로 표시">${favorite ? "★" : "☆"}</button>`
    );
  }

  function excludeBtnHtml(imageId, excluded) {
    return (
      `<button type="button" class="exclude-btn" data-image-id="${escapeHtml(imageId)}"` +
      ` data-excluded="${excluded ? "1" : "0"}" title="제외 (재학습 후보에서 영구 배제)">✕</button>`
    );
  }

  // Patches the in-memory image object (if any) matching `imageId` in `list` so it
  // carries the same favorite/excluded the DOM controls were just repainted with --
  // `list` elements are looked up by reference elsewhere (galleryImages directly,
  // historyEntries[*].images via a filter() that preserves references), so mutating
  // the object in place is enough for every other holder of that reference (including
  // lightboxImages) to see the update the next time it reads the object.
  function patchImageMark(list, imageId, favorite, excluded) {
    const image = list.find((img) => img.id === imageId);
    if (image) {
      image.favorite = favorite;
      image.excluded = excluded;
    }
  }

  // Repaints every ★/✕ control and every card wrapper for one image from a server
  // response that carries both flags. Shared by the favorite and exclude toggle paths so
  // neither one can paint a control the other didn't just hear back about. Also patches
  // galleryImages/historyEntries[*].images (the objects renderLightbox() reads) so a mark
  // made on a grid tile doesn't leave a stale ★/✕ behind for the *next* time that image's
  // lightbox is opened -- DOM repaint alone only fixes the grid tile itself.
  function paintMarks(imageId, favorite, excluded) {
    document.querySelectorAll(`.fav-star[data-image-id="${imageId}"]`).forEach((node) => {
      node.dataset.fav = favorite ? "1" : "0";
      node.textContent = favorite ? "★" : "☆";
    });
    document.querySelectorAll(`.exclude-btn[data-image-id="${imageId}"]`).forEach((node) => {
      node.dataset.excluded = excluded ? "1" : "0";
    });
    document.querySelectorAll(`[data-card-image-id="${imageId}"]`).forEach((node) => {
      node.classList.toggle("is-excluded", !!excluded);
    });
    patchImageMark(galleryImages, imageId, favorite, excluded);
    historyEntries.forEach((entry) => patchImageMark(entry.images, imageId, favorite, excluded));
  }

  async function toggleFavoriteStar(star) {
    const imageId = star.dataset.imageId;
    const wasFav = star.dataset.fav === "1";
    const wasExcluded =
      document.querySelector(`.exclude-btn[data-image-id="${imageId}"]`)?.dataset.excluded ===
      "1";
    const nextFav = !wasFav;
    paintMarks(imageId, nextFav, nextFav ? false : wasExcluded);
    try {
      const result = await api(`/api/images/${encodeURIComponent(imageId)}/favorite`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ value: nextFav }),
      });
      paintMarks(imageId, result.favorite, result.excluded);
    } catch (err) {
      paintMarks(imageId, wasFav, wasExcluded);
      showToast(err.message || "즐겨찾기 갱신 실패", true);
    }
  }

  async function toggleExcludeBtn(btn) {
    const imageId = btn.dataset.imageId;
    const wasExcluded = btn.dataset.excluded === "1";
    const wasFav =
      document.querySelector(`.fav-star[data-image-id="${imageId}"]`)?.dataset.fav === "1";
    const nextExcluded = !wasExcluded;
    paintMarks(imageId, nextExcluded ? false : wasFav, nextExcluded);
    try {
      const result = await api(`/api/images/${encodeURIComponent(imageId)}/excluded`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ value: nextExcluded }),
      });
      paintMarks(imageId, result.favorite, result.excluded);
    } catch (err) {
      paintMarks(imageId, wasFav, wasExcluded);
      showToast(err.message || "제외 표시 실패", true);
    }
  }

  // -------------------------------------------------------------- shared lightbox
  //
  // Generic full-image modal: any caller passes an ordered array of {id, seed, favorite,
  // excluded} (media-backed images only -- no history "대기 중" placeholder ever reaches
  // this) plus the index to start at, and 이전/다음/←/→ step within *that* array only --
  // it never fetches another page itself (design §4's explicit YAGNI). ★/✕ reuse the same
  // .fav-star/.exclude-btn classes and toggleFavoriteStar/toggleExcludeBtn as every other
  // card, so a mark made here is the same DB write paintMarks() reflects everywhere else.
  function renderLightbox() {
    const image = lightboxImages[lightboxIndex];
    if (!image) return;
    el.lightboxImg.src = `/media/${encodeURIComponent(image.id)}?size=full`;
    el.lightboxImg.alt = image.seed != null ? `seed ${image.seed}` : "";
    el.lightboxSeed.textContent = image.seed != null ? `시드 ${image.seed}` : "";
    el.lightboxFav.dataset.imageId = image.id;
    el.lightboxFav.dataset.fav = image.favorite ? "1" : "0";
    el.lightboxFav.textContent = image.favorite ? "★" : "☆";
    el.lightboxExclude.dataset.imageId = image.id;
    el.lightboxExclude.dataset.excluded = image.excluded ? "1" : "0";
    const single = lightboxImages.length <= 1;
    el.lightboxPrev.disabled = single;
    el.lightboxNext.disabled = single;
    renderLightboxDetail(image);
  }

  // Gallery images (design §4) carry prompt/model/preset/created_at alongside seq; history
  // images (design §3) only carry id/seq/seed/status/favorite/excluded. `prompt` is the
  // field only the gallery response ever sets, so its presence is what gates the panel --
  // a lightbox opened from a 기록 card keeps looking exactly as it did before this task.
  function renderLightboxDetail(image) {
    const hasDetail = image.prompt !== undefined;
    el.lightboxDetail.hidden = !hasDetail;
    if (!hasDetail) return;
    el.lightboxDetailPrompt.textContent = image.prompt || "";
    el.lightboxDetailModel.textContent = image.model || "";
    el.lightboxDetailPreset.textContent = image.preset || "—";
    el.lightboxDetailCreated.textContent = image.created_at || "";
    el.lightboxDetailSeq.textContent = image.seq != null ? String(image.seq) : "";
  }

  function onLightboxKeydown(event) {
    if (event.key === "Escape") {
      event.preventDefault();
      closeLightbox();
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      lightboxStep(-1);
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      lightboxStep(1);
    }
  }

  function openLightbox(images, index) {
    if (!images.length) return;
    lightboxImages = images;
    lightboxIndex = Math.max(0, Math.min(index, images.length - 1));
    lightboxLastFocus = document.activeElement;
    renderLightbox();
    el.lightbox.hidden = false;
    el.lightboxClose.focus();
    document.addEventListener("keydown", onLightboxKeydown);
  }

  function closeLightbox() {
    el.lightbox.hidden = true;
    lightboxImages = [];
    document.removeEventListener("keydown", onLightboxKeydown);
    if (lightboxLastFocus && typeof lightboxLastFocus.focus === "function") {
      lightboxLastFocus.focus();
    }
    lightboxLastFocus = null;
  }

  function lightboxStep(delta) {
    if (lightboxImages.length <= 1) return;
    lightboxIndex = (lightboxIndex + delta + lightboxImages.length) % lightboxImages.length;
    renderLightbox();
  }

  // Keeps the in-memory lightboxImages entry in sync with a ★/✕ click made *inside* the
  // lightbox, so stepping away and back (without a full history/gallery reload) still
  // shows the mark that was just set -- paintMarks() already repainted the button itself,
  // this just mirrors that back into the array renderLightbox() reads from.
  function syncLightboxCurrentImage() {
    const image = lightboxImages[lightboxIndex];
    if (!image) return;
    image.favorite = el.lightboxFav.dataset.fav === "1";
    image.excluded = el.lightboxExclude.dataset.excluded === "1";
  }

  el.lightboxClose.addEventListener("click", closeLightbox);
  el.lightboxBackdrop.addEventListener("click", closeLightbox);
  el.lightboxPrev.addEventListener("click", () => lightboxStep(-1));
  el.lightboxNext.addEventListener("click", () => lightboxStep(1));
  el.lightboxFav.addEventListener("click", async (event) => {
    event.preventDefault();
    await toggleFavoriteStar(el.lightboxFav);
    syncLightboxCurrentImage();
  });
  el.lightboxExclude.addEventListener("click", async (event) => {
    event.preventDefault();
    await toggleExcludeBtn(el.lightboxExclude);
    syncLightboxCurrentImage();
  });

  // `opts.stale`, when true, marks a PENDING_STATUSES (planned/generating) cell as a
  // history-only record with no live /api/status batch behind it -- design §2.5's "history
  // 에만 있고 active가 아닌" row: a static "중단됨" label, no spinner (a moving spinner
  // would claim work is still happening). Every other status branch is unaffected by
  // `stale` -- generated/failed/cancelled read the same whether restored or freshly polled.
  function renderCardState(card, image, opts) {
    const stale = !!(opts && opts.stale);
    card.className = `card status-${image.status}${image.excluded ? " is-excluded" : ""}`;
    card.dataset.cardImageId = image.id;
    const caption = card.querySelector(".caption");
    if (image.status === "generated") {
      card.innerHTML = `
        <a href="/media/${encodeURIComponent(image.id)}?size=full" target="_blank" rel="noopener">
          <img src="/media/${encodeURIComponent(image.id)}?size=thumb" alt="generated image" loading="lazy">
        </a>
        ${favStarHtml(image.id, image.favorite)}
        ${excludeBtnHtml(image.id, image.excluded)}
        <div class="caption"><span class="seed">seed ${escapeHtml(image.seed)}</span><span class="status">완료</span></div>
      `;
    } else if (FAILED_STATUSES.has(image.status)) {
      card.innerHTML = `
        <div class="spinner-wrap">⚠</div>
        <div class="caption"><span class="seed">seed ${escapeHtml(image.seed)}</span><span class="status">실패</span></div>
      `;
    } else if (CANCELLED_STATUSES.has(image.status)) {
      card.innerHTML = `
        <div class="spinner-wrap">⊘</div>
        <div class="caption"><span class="seed">seed ${escapeHtml(image.seed)}</span><span class="status">취소됨</span></div>
      `;
    } else if (PENDING_STATUSES.has(image.status)) {
      if (stale) {
        const label = image.status === "generating" ? "생성 중 중단됨" : "대기 중 중단됨";
        card.innerHTML = `
          <div class="spinner-wrap">⏸</div>
          <div class="caption"><span class="seed">seed ${escapeHtml(image.seed)}</span><span class="status">${label}</span></div>
        `;
      } else if (!caption) {
        card.innerHTML = `
          <div class="spinner-wrap"><div class="spinner"></div></div>
          <div class="caption"><span class="seed">seed ${escapeHtml(image.seed)}</span><span class="status">생성 중</span></div>
        `;
      } else {
        caption.querySelector(".status").textContent =
          image.status === "generating" ? "생성 중" : "대기 중";
        caption.querySelector(".seed").textContent = `seed ${image.seed}`;
      }
    } else {
      // Unknown status (design §2.5's last row): static placeholder, never a raw status
      // string, and never a spinner.
      card.innerHTML = `
        <div class="spinner-wrap">?</div>
        <div class="caption"><span class="seed">seed ${escapeHtml(image.seed)}</span><span class="status">상태 미확인</span></div>
      `;
    }
  }

  async function pollOnce() {
    let anyPending = false;
    for (const batchId of pollableIds) {
      const run = runsById.get(batchId);
      if (!run) {
        pollableIds.delete(batchId);
        continue;
      }
      let images;
      try {
        images = await api(`/api/batch/${encodeURIComponent(batchId)}`);
      } catch (err) {
        continue;
      }
      images.forEach((image) => {
        const card = run.cardsWrap.querySelector(`[data-image-id="${image.id}"]`);
        if (card) renderCardState(card, image);
        if (PENDING_STATUSES.has(image.status)) anyPending = true;
      });
    }

    // Once per tick, alongside the per-image polling above: `/api/status` is the queue's
    // authority for badge/position (design §5's "Use it to ... repaint the current
    // batches, update queue positions, move the promoted entry ... settle cards after
    // per-entry cancellation, remove queue controls once terminal"), and also carries the
    // 대기 중이던 작업 list, which needs the same continuous refresh so a card recovered
    // (or reclaimed by doctor) elsewhere disappears here on its own.
    let status = null;
    try {
      status = await api("/api/status");
    } catch (err) {
      // Best-effort each tick -- a transient failure here shouldn't stop the per-image
      // polling above or flip any queue badge to a stale state.
    }
    if (status) {
      applyQueueStatus(status);
      renderRecoverable(status.recoverable || []);
      if (status.running || (status.queued_count || 0) > 0) anyPending = true;
    }

    if (!anyPending && pollTimer) {
      window.clearInterval(pollTimer);
      pollTimer = null;
      // The immediate post-submit loadHistory() call (see submitGenerate/abRun/rerun) only
      // shows the *planned* card -- there is no thumbnail yet because nothing has finished
      // generating. Refresh again now that polling has actually detected completion, so
      // the 기록 tab picks up the finished thumbnail instead of staying stale until the
      // next unrelated action happens to call loadHistory().
      loadHistory();
    }
  }

  function ensurePolling() {
    if (pollTimer) return;
    pollTimer = window.setInterval(pollOnce, 3000);
  }

  // One run's header (prompt text + queue badge + cancel button, the latter two only when
  // `entryId` is given -- a reused/terminal/history-restored run has nothing to track and
  // gets neither) and image grid. Shared by addRun() (center results) and renderAbResult()
  // (A/B side-by-side panels) so both kinds of run card get the exact same queue-badge/
  // cancel wiring (docs/superpowers/plans/2026-09-04-generation-queue.md §5's "reuse
  // existing cards").
  function buildRunSection(prompt, imageIds, entryId) {
    const section = document.createElement("section");
    section.className = "run";
    const header = document.createElement("div");
    header.className = "run-header";
    const promptEl = document.createElement("span");
    promptEl.className = "run-prompt";
    promptEl.textContent = prompt;
    header.appendChild(promptEl);
    let badgeEl = null;
    let cancelBtn = null;
    if (entryId) {
      badgeEl = document.createElement("span");
      badgeEl.className = "run-badge";
      badgeEl.hidden = true;
      header.appendChild(badgeEl);
      cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "run-cancel";
      cancelBtn.dataset.entryId = entryId;
      cancelBtn.hidden = true;
      header.appendChild(cancelBtn);
    }
    const grid = document.createElement("div");
    grid.className = "run-grid";
    imageIds.forEach((id) => grid.appendChild(buildCard(id)));
    section.appendChild(header);
    section.appendChild(grid);
    return { section, grid, badgeEl, cancelBtn };
  }

  // Registers one run's DOM into the shared tracking maps and paints its initial queue
  // badge from an admission response's `queued`/`position`, before the first poll tick
  // ever has a chance to (design §5's "제출 즉시 대기 N번째 배지가 보인다"). Shared by
  // addRun() and renderAbResult().
  function registerRun(batchId, built, opts) {
    const pollable = !opts || opts.pollable !== false;
    const entryId = (opts && opts.entryId) || null;
    const run = {
      sectionEl: built.section,
      cardsWrap: built.grid,
      badgeEl: built.badgeEl,
      cancelBtn: built.cancelBtn,
      entryId,
    };
    runsById.set(batchId, run);
    if (pollable) pollableIds.add(batchId);
    if (entryId) setRunBadge(run, opts.queued ? "waiting" : "current", opts.position || 0);
    return run;
  }

  // Paints one run's header badge + cancel button from its current queue membership.
  // `mode` is "current" (생성 중 -- its cancel button targets the plain, entry-agnostic
  // `POST /api/cancel`, exactly like the pre-queue status/cancel feature always did),
  // "waiting" (대기 N번째 -- its cancel button targets the per-entry `POST
  // /api/queue/{entry_id}/cancel`, Task 2), or `null` (no longer tracked -- settled or
  // terminal, so both are hidden; design §5's "polling ... removes queue controls once
  // terminal").
  function setRunBadge(run, mode, position) {
    if (!run.badgeEl || !run.cancelBtn) return;
    if (mode === "current") {
      run.badgeEl.textContent = "생성 중";
      run.badgeEl.className = "run-badge run-badge-current";
      run.badgeEl.hidden = false;
      run.cancelBtn.textContent = "생성 취소";
      run.cancelBtn.dataset.mode = "current";
      run.cancelBtn.hidden = false;
    } else if (mode === "waiting") {
      run.badgeEl.textContent = `대기 ${position}번째`;
      run.badgeEl.className = "run-badge run-badge-waiting";
      run.badgeEl.hidden = false;
      run.cancelBtn.textContent = "대기 취소";
      run.cancelBtn.dataset.mode = "waiting";
      run.cancelBtn.hidden = false;
    } else {
      run.badgeEl.hidden = true;
      run.cancelBtn.hidden = true;
    }
  }

  // Reconciles every tracked run's badge against a fresh `GET /api/status` (called once per
  // pollOnce() tick): the current entry's id is always its first current batch's id (server
  // contract -- `QueueEntry.id` *is* its first `batch_ids` element), waiting entries carry
  // their own `entry_id`/`position` directly. A run whose `entryId` matches neither has
  // settled (completed/failed/cancelled) since the last tick -- its badge/cancel disappear
  // and `entryId` is cleared so this is a one-time transition, not repeated every tick.
  function applyQueueStatus(status) {
    const currentEntryId =
      status.running && status.batches && status.batches.length ? status.batches[0].id : null;
    const waitingByEntry = new Map((status.queue || []).map((e) => [e.entry_id, e.position]));
    runsById.forEach((run) => {
      if (!run.entryId) return;
      if (run.entryId === currentEntryId) {
        setRunBadge(run, "current", 0);
      } else if (waitingByEntry.has(run.entryId)) {
        setRunBadge(run, "waiting", waitingByEntry.get(run.entryId));
      } else {
        setRunBadge(run, null, 0);
        run.entryId = null;
      }
    });
  }

  // Scrolls to and briefly highlights an already-tracked run -- used when a submission
  // comes back `deduplicated:true` (design decision 9): the user gets pointed at the
  // existing card instead of a second one being created for the same content.
  function scrollToRun(batchId) {
    const run = runsById.get(batchId);
    if (!run || !run.sectionEl) return;
    run.sectionEl.scrollIntoView({ behavior: "smooth", block: "start" });
    run.sectionEl.classList.add("run-highlight");
    window.setTimeout(() => run.sectionEl.classList.remove("run-highlight"), 1600);
  }

  // `opts.pollable` (default true) gates whether pollOnce() ever fetches this batch's
  // `/api/batch/{id}` -- every existing caller (fresh submit, A/B, 기록 rerun, restoring a
  // genuinely-active batch from /api/status) keeps the old always-polled behavior; only the
  // center-restore boot path for stale/terminal history batches passes `pollable: false`
  // (design §2.2). `opts.entryId`/`opts.queued`/`opts.position` (Task 3) come straight off
  // an admission response (`/api/generate`, `/api/ab`, `/api/queue/recover/{id}`) or a
  // restored `/api/status` entry -- absent (or falsy) for a reused/history-restored run,
  // which gets no badge/cancel button at all.
  function addRun(batchId, prompt, imageIds, opts) {
    const built = buildRunSection(prompt, imageIds, opts && opts.entryId);
    el.results.insertBefore(built.section, el.recoverableSection.nextSibling);
    return registerRun(batchId, built, opts);
  }

  // Rebuilds run sections + card state from a `GET /api/status` response -- boot-time
  // bootResults() (docs/superpowers/plans/2026-08-29-persistent-results.md §2.1), now its
  // only caller: the old 409 toast's "진행 상황 보기" action is gone along with the busy
  // 409 itself (docs/superpowers/plans/2026-09-04-generation-queue.md, decision 5). Per the
  // design's explicit YAGNI, this restores each batch as a plain run section labelled by
  // `batch.name`, not the original A/B side-by-side layout -- that display metadata (side,
  // seed label, detail label) was never persisted anywhere to restore it from.
  //
  // Restores both the current entry (`status.batches`) and every waiting entry
  // (`status.queue`), each addRun() call carrying the badge/cancel metadata that entry
  // needs (design §5's "boot 시 대기 카드도 복원"). Processes queue entries furthest-out
  // first, then the current entry last -- addRun() prepends, so processing back-to-front
  // like this is what leaves the *first* logical row (current, then position 1, 2, ...)
  // sitting visually on top, same trick bootResults() already used for `status.batches`
  // alone before this task.
  //
  // Guards on `runsById.has(batch.id)` before calling addRun() so this is safe to call more
  // than once for the same still-tracked batch -- it always repaints card state either way.
  function restoreRunsFromStatus(status) {
    const currentEntryId =
      status.running && status.batches && status.batches.length ? status.batches[0].id : null;

    function restoreBatch(batch, entryId, queued, position) {
      const imageIds = (batch.images || []).map((image) => image.id);
      if (!runsById.has(batch.id)) {
        addRun(batch.id, batch.name, imageIds, { entryId, queued, position });
      }
      const run = runsById.get(batch.id);
      if (!run) return;
      (batch.images || []).forEach((image) => {
        const card = run.cardsWrap.querySelector(`[data-image-id="${image.id}"]`);
        if (card) renderCardState(card, image);
      });
    }

    (status.queue || [])
      .slice()
      .reverse()
      .forEach((entry) => {
        (entry.batches || []).forEach((batch) =>
          restoreBatch(batch, entry.entry_id, true, entry.position)
        );
      });

    (status.batches || [])
      .slice()
      .reverse()
      .forEach((batch) => restoreBatch(batch, currentEntryId, false, 0));

    applyQueueStatus(status);
    renderRecoverable(status.recoverable || []);
    if (status.running || (status.queued_count || 0) > 0) {
      ensurePolling();
      pollOnce();
    }
  }

  // `/api/status.recoverable` entries currently rendered, keyed by batch_id -- looked up by
  // the 대기열에 다시 추가 click handler below to recover the images/name it needs for
  // addRun() without a second round trip (the recover endpoint's own response carries only
  // `batch_id`/`entry_id`/`queued`/`position`/`deduplicated`, no image list).
  let recoverableByBatchId = new Map();

  function recoverableCardHtml(entry) {
    const count = entry.images.length;
    return `
      <div class="recoverable-card" data-batch-id="${escapeHtml(entry.batch_id)}">
        <div class="recoverable-meta">
          <div class="recoverable-name">${escapeHtml(entry.name)}</div>
          <div class="hint-sm">${count}장 · ${escapeHtml(entry.created_at || "")}</div>
        </div>
        <button type="button" class="recoverable-resume" data-batch-id="${escapeHtml(entry.batch_id)}">대기열에 다시 추가</button>
      </div>
    `;
  }

  // Restart-orphaned playground batches (design §1 "Restart policy", decision 2): never
  // auto-resumed, but offered here as a one-click `POST /api/queue/recover/{batch_id}`
  // (Task 2). Rebuilt wholesale from the latest `/api/status.recoverable` on every poll
  // tick and at boot, so a batch disappears on its own once recovered (or reclaimed by
  // doctor) -- no separate removal path needed.
  function renderRecoverable(list) {
    recoverableByBatchId = new Map(list.map((entry) => [entry.batch_id, entry]));
    if (!list.length) {
      el.recoverableSection.hidden = true;
      el.recoverableList.innerHTML = "";
      return;
    }
    el.recoverableSection.hidden = false;
    el.recoverableList.innerHTML = list.map(recoverableCardHtml).join("");
  }

  el.recoverableList.addEventListener("click", async (event) => {
    const btn = event.target.closest(".recoverable-resume");
    if (!btn || btn.disabled) return;
    const batchId = btn.dataset.batchId;
    const entry = recoverableByBatchId.get(batchId);
    btn.disabled = true;
    try {
      const result = await api(`/api/queue/recover/${encodeURIComponent(batchId)}`, {
        method: "POST",
      });
      showToast(
        result.deduplicated ? "이미 대기열에 있는 작업입니다" : "대기열에 다시 추가했습니다"
      );
      if (entry && !runsById.has(result.batch_id)) {
        addRun(result.batch_id, entry.name, entry.images.map((image) => image.id), {
          entryId: result.entry_id,
          queued: result.queued,
          position: result.position,
        });
      }
      ensurePolling();
      pollOnce();
    } catch (err) {
      showToast(err.message || "대기열에 추가하지 못했습니다", true);
      btn.disabled = false;
    }
  });

  // Renders one terminal/stale history batch into a center-results run: a plain run
  // section (design §2.4: no "current session" vs "restored" divider) whose cells are
  // painted from the recorded /api/history status, not the freshly-planned "대기 중"
  // buildCard() default -- restored `generated`/`gen_failed`/`cancelled` cells look exactly
  // like a live poll would leave them, and any lingering `planned`/`generating` cell (a
  // process that died mid-run) reads as stale ("...중단됨"), never with a spinner, and is
  // never polled (`addRun(..., { pollable: false })`, design §2.2/§2.5).
  function restoreHistoryRun(entry) {
    const imageIds = entry.images.map((image) => image.id);
    addRun(entry.batch_id, historyPromptText(entry), imageIds, { pollable: false });
    const run = runsById.get(entry.batch_id);
    if (!run) return;
    entry.images.forEach((image) => {
      const card = run.cardsWrap.querySelector(`[data-image-id="${image.id}"]`);
      if (card) renderCardState(card, image, { stale: true });
    });
  }

  // Boot-time center-results restore (design docs/superpowers/plans/
  // 2026-08-29-persistent-results.md, DECISION LIST 1-11): one shared `/api/history?limit=20`
  // + a parallel `/api/status` (via Promise.allSettled so either failing alone never blocks
  // the other, or the rest of page boot -- §2.6's "복원 실패 시 폼은 계속 사용 가능"). The
  // full 20 history entries feed the existing 기록 tab renderer; the first 10 (after
  // excluding whatever /api/status already reports as genuinely running) restore the center
  // pane, oldest-first into addRun()'s prepend so the DOM ends up newest-on-top, with the
  // real active batches inserted afterward (also reversed, to preserve /api/status's
  // top-to-bottom order) so they land above every restored batch.
  async function bootResults() {
    const [historyResult, statusResult] = await Promise.allSettled([
      api("/api/history?limit=20"),
      api("/api/status"),
    ]);
    const historyData = historyResult.status === "fulfilled" ? historyResult.value : null;
    const statusData = statusResult.status === "fulfilled" ? statusResult.value : null;

    if (historyData) {
      historyCursor = historyData.next_cursor;
      historyHasMore = !!historyData.has_more;
      renderHistory(historyData.entries || [], false);
    }
    updateHistoryPager();

    const activeBatches = (statusData && statusData.batches) || [];
    const queueEntries = (statusData && statusData.queue) || [];
    // Exclude both the current entry's batches and every waiting entry's batches from the
    // ten history restorations (design §5's "exclude both current and queued batch IDs
    // from the ten history restorations") -- those are about to be restored as live
    // current/대기 run cards instead, by restoreRunsFromStatus() below.
    const trackedIds = new Set(activeBatches.map((batch) => batch.id));
    queueEntries.forEach((entry) =>
      (entry.batches || []).forEach((batch) => trackedIds.add(batch.id))
    );
    const entries = (historyData && historyData.entries) || [];
    const restored = entries
      .filter((entry) => !trackedIds.has(entry.batch_id))
      .slice(0, CENTER_RESTORE_LIMIT);

    // Oldest-first so the last addRun() call (the newest restored batch) ends up on top.
    restored
      .slice()
      .reverse()
      .forEach((entry) => restoreHistoryRun(entry));

    // restoreRunsFromStatus() restores both the current entry and every waiting entry
    // (each with its own badge/cancel), starts polling when there is current or queued
    // work, and handles its own prepend ordering so the result lands above the restored
    // history list with /api/status's own current-then-queue order preserved.
    if (statusData) {
      restoreRunsFromStatus(statusData);
    }

    el.resultsMoreHint.hidden = !(
      (historyData && historyData.has_more) || entries.length > CENTER_RESTORE_LIMIT
    );

    // Immediate jump, no smooth scroll (design §2.6) -- the freshest restored result should
    // be visible without the page auto-scrolling out from under the user.
    el.results.scrollTop = 0;
  }

  // Shared request-failure toast for every /api/generate, /api/ab, and 기록 다시 생성 call
  // site. `/api/generate`/`/api/ab` no longer 409 while busy (docs/superpowers/plans/
  // 2026-09-04-generation-queue.md, decision 5 -- a busy request enqueues instead), so the
  // old structured-409 busy-toast branch (진행 상황 보기/생성 취소 actions) is gone; every
  // remaining error (queue-full 429, ab-side-A-tracked 422, or anything else) already
  // carries a Korean message that api()'s error extraction puts on `err.message`.
  function handleRequestError(err, fallbackMessage) {
    showToast((err && err.message) || fallbackMessage, true);
  }

  // Delegated on el.results/el.abResult (not per-card) so a card rebuilt wholesale by
  // renderCardState (status change on poll) never needs its listener rewired.
  function onFavStarClick(event) {
    const star = event.target.closest(".fav-star");
    if (star) {
      event.preventDefault();
      toggleFavoriteStar(star);
      return;
    }
    const exclude = event.target.closest(".exclude-btn");
    if (exclude) {
      event.preventDefault();
      toggleExcludeBtn(exclude);
    }
  }
  el.results.addEventListener("click", onFavStarClick);
  el.abResult.addEventListener("click", onFavStarClick);

  // One run-header 취소 button, current and waiting alike: `setRunBadge()` stamps
  // `dataset.mode` on it each time the badge repaints, so the click handler just routes to
  // whichever endpoint matches what the button is showing right now -- "생성 취소" (current)
  // hits the plain, entry-agnostic `POST /api/cancel` (unchanged from the pre-queue status/
  // cancel feature), "대기 취소" (waiting) hits Task 2's per-entry `POST
  // /api/queue/{entry_id}/cancel`. A click racing a promotion still lands on a live entry
  // either way -- the per-entry endpoint treats "already current" as a cancel too and says
  // so via its own `message` (design decision 7).
  async function onRunCancelClick(event) {
    const btn = event.target.closest(".run-cancel");
    if (!btn || btn.disabled) return;
    const mode = btn.dataset.mode;
    btn.disabled = true;
    try {
      const result =
        mode === "waiting"
          ? await api(`/api/queue/${encodeURIComponent(btn.dataset.entryId)}/cancel`, {
              method: "POST",
            })
          : await api("/api/cancel", { method: "POST" });
      showToast(result.message || "취소를 요청했습니다.");
      ensurePolling();
      pollOnce();
    } catch (err) {
      showToast(err.message || "취소 요청 실패", true);
    } finally {
      btn.disabled = false;
    }
  }
  el.results.addEventListener("click", onRunCancelClick);
  el.abResult.addEventListener("click", onRunCancelClick);

  // Which [A]/[B]/[C] block textarea absorbs the pending chip strip on submit, decided by
  // the "칩 대상 블록" select. Defaults to [B], matching the old plain-prompt behaviour.
  function chipTargetBlockEl() {
    const v = el.chipTarget.value;
    if (v === "a") return el.blockA;
    if (v === "c") return el.blockC;
    return el.blockB;
  }

  // Reads the stage cards into the request shape. `force` makes it emit a `detail` object
  // even when every stage is off -- that is the A/B control leg, which must stay on the
  // same hires pipeline (server-side: presence of `detail`, not the flags, selects the
  // _detail template).
  function currentDetail(force) {
    if (!detailAvailable) return null;
    const stages = {};
    let anyOn = false;
    el.detailStages.querySelectorAll(".detail-stage").forEach((card) => {
      const on = card.querySelector(".detail-enabled").checked;
      if (on) anyOn = true;
      stages[card.dataset.stage] = {
        enabled: on,
        denoise: Number(card.querySelector(".detail-denoise").value),
        guide_size: Number(card.querySelector(".detail-guide-size").value),
        wildcard: card.querySelector(".detail-wildcard").value,
      };
    });
    if (!anyOn && !force) return null;
    return { stages };
  }

  // Same settings, every stage switched off: the honest OFF leg of a detailer A/B.
  // Consumed by Task 10's A/B ON/OFF comparison.
  function detailBodyWithAllStagesOff(detail) {
    if (!detail) return null;
    const stages = {};
    Object.keys(detail.stages).forEach((key) => {
      stages[key] = { ...detail.stages[key], enabled: false };
    });
    return { stages };
  }

  // The single place that knows the request shape: everything else (submit, save, rerun,
  // A/B) builds its body from this, plus overrides.
  function currentBody() {
    const blocks = {
      quality: el.blockA.value.trim(),
      content: el.blockB.value.trim(),
      style: el.blockC.value.trim(),
    };
    const targetEl = chipTargetBlockEl();
    const targetKey = targetEl === el.blockA ? "quality" : targetEl === el.blockC ? "style" : "content";
    const chipText = chipsToText(chips, blocks[targetKey]);
    if (chipText) {
      blocks[targetKey] = [blocks[targetKey], chipText].filter(Boolean).join(", ");
    }
    const seedRaw = el.seed.value.trim();
    const negativeRaw = el.negative.value.trim();
    // No "style" key: the preset dropdown is the only style control now (each fallback
    // preset already bakes in one of the legacy photo/anime/none combinations), and
    // GenerateBody.style is ignored server-side whenever a preset is given.
    return {
      blocks,
      negative: [negativeRaw, chipsToText(negChips, negativeRaw)].filter(Boolean).join(", ") || null,
      preset: el.preset.value || null,
      lora_strength: Number(el.loraStrength.value),
      seed: el.seedLock.checked && seedRaw ? parseInt(seedRaw, 10) : null,
      count: parseInt(el.count.value, 10),
      size: el.size.value,
      detail: currentDetail(false),
      style_lora: selectedStyleLora ? { id: selectedStyleLora.id } : null,
    };
  }

  // Inverse of currentBody(): fills the form from a saved combo or a history entry's
  // recorded request.
  //
  // The saved/recorded `blocks`/`negative` text is already the *final* text -- whatever
  // chips were selected at save time were folded into it by currentBody() before it was
  // ever persisted. So the currently-selected chips (and blender rows, which only exist to
  // compute [C]) belong to a *different*, possibly unrelated, in-progress prompt and must
  // not survive the load: left in place, the next submitGenerate() would call currentBody()
  // again and re-fold them on top of the block text a second time (chipsToText's substring
  // dedup hides an exact re-add, but anything that only *partially* overlaps -- a chip
  // added/re-weighted since the combo was saved -- would double up). The loaded text becomes
  // the sole source of truth; chip/blender state is reset to empty so there is nothing left
  // to fold in.
  function applyBody(body) {
    if (!body) return;
    chips = [];
    negChips = [];
    renderChips();
    renderNegChips();
    // Clear [C] *before* resetting the blender, so updateBlockC() (called from inside
    // renderBlender()) sees an empty field and resets blenderPrefix to "" instead of
    // capturing this stale (pre-load) [C] text as its new "user typed this" prefix.
    el.blockC.value = "";
    blender = [];
    blenderPrefix = "";
    lastBlenderComputed = "";
    renderBlender();
    // The loaded [C] text (below) is already-final plain text, not live blender rows, so
    // there is no `row` to track here (see `selectedStyleLora`'s docstring) -- 해제 just
    // drops the selection; it doesn't try to strip text back out of [C].
    if (body.style_lora && body.style_lora.id) {
      const known = artistStylesById.get(body.style_lora.id);
      selectedStyleLora = {
        id: body.style_lora.id,
        label: known ? known.label : body.style_lora.id,
        tag: known ? known.prompt_tag : "",
        row: null,
      };
    } else {
      selectedStyleLora = null;
    }
    renderStyleLoraIndicator();
    renderArtistStyleChips();
    const blocks = body.blocks || { quality: "", content: body.prompt || "", style: "" };
    el.blockA.value = blocks.quality || "";
    el.blockB.value = blocks.content || body.prompt || "";
    el.blockC.value = blocks.style || "";
    el.negative.value = body.negative || "";
    if (body.preset) el.preset.value = body.preset;
    applyPreset();
    el.loraStrength.value = body.lora_strength != null ? body.lora_strength : 0.7;
    el.loraStrengthValue.textContent = Number(el.loraStrength.value).toFixed(2);
    if (body.seed != null) {
      el.seedLock.checked = true;
      el.seed.disabled = false;
      el.seed.value = body.seed;
    } else {
      el.seedLock.checked = false;
      el.seed.disabled = true;
      el.seed.value = "";
    }
    el.count.value = String(body.count || 1);
    el.size.value = body.size || "1024x1024";
    // Inverse of currentDetail(): a recorded body's detail settings become the form state
    // again, so 다시 생성 / 저장된 조합 reproduce the same pipeline. A body with no
    // `detail` resets every stage to off but keeps the server-provided defaults.
    const stages = (body.detail && body.detail.stages) || {};
    el.detailStages.querySelectorAll(".detail-stage").forEach((card) => {
      const recorded = stages[card.dataset.stage];
      const defaults = detailStages.find((s) => s.key === card.dataset.stage) || {};
      card.querySelector(".detail-enabled").checked = !!(recorded && recorded.enabled);
      const denoise =
        recorded && recorded.denoise != null ? recorded.denoise : defaults.default_denoise;
      const denoiseEl = card.querySelector(".detail-denoise");
      denoiseEl.value = denoise;
      card.querySelector(".detail-denoise-value").textContent = Number(denoise).toFixed(2);
      card.querySelector(".detail-guide-size").value = String(
        recorded && recorded.guide_size != null ? recorded.guide_size : defaults.default_guide_size
      );
      card.querySelector(".detail-wildcard").value =
        recorded && recorded.wildcard != null ? recorded.wildcard : defaults.default_wildcard || "";
    });
    syncDetailBodies();
  }

  el.seedLock.addEventListener("change", () => {
    if (el.seedLock.checked) {
      el.seed.disabled = false;
      if (!el.seed.value.trim() && lastSeed != null) el.seed.value = lastSeed;
    } else {
      el.seed.value = "";
      el.seed.disabled = true;
    }
  });

  // Shared by every /api/generate submission path (fresh submit, 기록 다시 생성): admits
  // the server's queue metadata onto a run card -- a fresh card for a genuinely new/forked
  // batch, or a badge refresh + scroll-to for a request the server matched onto an already
  // current/waiting entry (design decision 9: dedup returns the *existing* entry, no second
  // one is ever created for the same content).
  function handleAdmittedRun(batchId, prompt, result) {
    const existing = runsById.get(batchId);
    if (!existing) {
      addRun(batchId, prompt, result.image_ids, {
        entryId: result.entry_id,
        queued: result.queued,
        position: result.position,
      });
    } else if (result.entry_id) {
      setRunBadge(existing, result.queued ? "waiting" : "current", result.position || 0);
    }
    // `reused: true` means the server matched this exact request (spec_hash) to an
    // already-fully-generated batch and didn't start a new run -- addRun()/pollOnce() still
    // show the (already-finished) images correctly, but say so explicitly rather than
    // silently returning old images and letting the user think this was fresh.
    if (result.reused) {
      showToast("같은 설정의 기존 배치를 재사용했습니다");
    } else if (result.deduplicated) {
      const where = result.queued ? `${result.position}번째` : "생성 중";
      showToast(`이미 같은 요청이 대기열에 있습니다 (${where})`);
      scrollToRun(batchId);
    }
  }

  async function submitGenerate() {
    const body = currentBody();
    if (!body.blocks.content) {
      showToast("[B] 내용을 입력하세요", true);
      return;
    }

    const displayPrompt = [body.blocks.quality, body.blocks.content, body.blocks.style]
      .filter(Boolean)
      .join(", ");

    el.submitBtn.disabled = true;
    try {
      const result = await api("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      handleAdmittedRun(result.batch_id, displayPrompt, result);
      ensurePolling();
      pollOnce();
      loadHistory();
    } catch (err) {
      handleRequestError(err, "생성 요청 실패");
    } finally {
      el.submitBtn.disabled = false;
    }
  }

  el.form.addEventListener("submit", (event) => {
    event.preventDefault();
    submitGenerate();
  });

  document.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      event.preventDefault();
      submitGenerate();
    }
  });

  // -------------------------------------------------------------- rail: tabs

  el.railTabs.addEventListener("click", (event) => {
    const btn = event.target.closest(".rail-tab");
    if (!btn) return;
    document.querySelectorAll(".rail-tab").forEach((b) => b.classList.toggle("is-active", b === btn));
    document.querySelectorAll(".rail-panel").forEach((panel) => {
      panel.hidden = panel.id !== `tab-${btn.dataset.tab}`;
    });
    if (btn.dataset.tab === "saved") loadSaved();
    // Lazy-load (design §4: "탭을 처음 열 때 lazy-load") -- only the first open fetches;
    // reopening the tab later just shows whatever is already rendered.
    if (btn.dataset.tab === "gallery" && !galleryLoaded) {
      galleryLoaded = true;
      loadGallery();
    }
  });

  // -------------------------------------------------------------- rail: history

  function historyPromptText(entry) {
    const req = entry.request;
    if (!req) return "(기록된 요청이 없습니다)";
    if (req.blocks && req.blocks.content) {
      return [req.blocks.quality, req.blocks.content, req.blocks.style].filter(Boolean).join(", ");
    }
    return req.prompt || "";
  }

  // "손 0.50 · 얼굴 OFF" — the two knobs a reader of the history actually needs to compare
  // two runs. Ordering follows the server's stage list, not the recorded object's key
  // order, so a body recorded before a stage existed still reads consistently.
  function historyDetailBadge(entry) {
    const detail = entry.request && entry.request.detail;
    if (!detail || !detail.stages) return "";
    const parts = detailStages
      .filter((stage) => detail.stages[stage.key])
      .map((stage) => {
        const s = detail.stages[stage.key];
        return s.enabled ? `${stage.label} ${Number(s.denoise).toFixed(2)}` : `${stage.label} OFF`;
      });
    return parts.length ? parts.join(" · ") : "";
  }

  // Korean status label for a history mini-grid cell that has no media yet -- "생성되지
  // 않은 셀도 누락하지 않고 상태를 표시한다" (design §3), reusing the same status sets
  // renderCardState() already classifies the live result grid by.
  function historyStatusLabel(status) {
    if (status === "generating") return "생성 중";
    if (status === "planned") return "대기 중";
    if (FAILED_STATUSES.has(status)) return "실패";
    if (CANCELLED_STATUSES.has(status)) return "취소됨";
    return status;
  }

  // Gated on entry.request only, deliberately not on allExcluded: rerun replays the
  // RECORDED REQUEST, not the images it produced last time, so an excluded image must
  // never suppress it (Codex CHANGE-1). ✕ only hides an image from image-level reuse --
  // which image is the card's face, which seed is the "last seed" default -- elsewhere.
  function historyRerunButtonHtml(entry) {
    return `
      <button type="button" class="hist-rerun" data-batch-id="${escapeHtml(entry.batch_id)}"
              ${entry.request ? "" : 'disabled title="기록된 요청이 없습니다"'}>다시 생성</button>
    `;
  }

  // The count=1 and count>1 header both show the same representative thumbnail; factored
  // out so the multi-image card's header doesn't duplicate the count=1 markup. The thumb
  // is now a <button> (not a bare <img>) so a click opens the shared lightbox -- history
  // thumbnails previously had no link at all.
  function historyThumbButtonHtml(entry, image) {
    return `
      <button type="button" class="hist-thumb-btn" data-batch-id="${escapeHtml(entry.batch_id)}"
              data-image-id="${escapeHtml(image.id)}" aria-label="이미지 확대">
        <img src="/media/${encodeURIComponent(image.id)}?size=thumb" alt="">
      </button>
    `;
  }

  function historyHeaderThumbHtml(entry, generated) {
    if (!generated) return `<div class="hist-thumb-empty"></div>`;
    const excludedClass = generated.excluded ? " is-excluded" : "";
    return `
      <div class="hist-thumb-wrap${excludedClass}" data-card-image-id="${escapeHtml(generated.id)}">
        ${historyThumbButtonHtml(entry, generated)}
        ${favStarHtml(generated.id, generated.favorite)}
        ${excludeBtnHtml(generated.id, generated.excluded)}
      </div>
    `;
  }

  // One mini-grid cell for a count>1 card: thumb+★+✕ when the image has media, a Korean
  // status label when it does not (never omitted -- see historyStatusLabel above).
  function historyCellHtml(entry, image) {
    const clickable = image.status === "generated";
    const media = clickable
      ? `${historyThumbButtonHtml(entry, image)}${favStarHtml(image.id, image.favorite)}${excludeBtnHtml(image.id, image.excluded)}`
      : `<div class="hist-cell-status">${escapeHtml(historyStatusLabel(image.status))}</div>`;
    const excludedClass = image.excluded ? " is-excluded" : "";
    const seed = image.seed != null ? image.seed : "";
    return `
      <div class="hist-cell${excludedClass}" data-card-image-id="${escapeHtml(image.id)}">
        <div class="hist-cell-media">${media}</div>
        <div class="hist-cell-seed">시드 ${escapeHtml(seed)}</div>
      </div>
    `;
  }

  // count=1 stays the exact compact card that existed before this task (design §3: "현재
  // 와 같은 단일 64px 썸네일 카드로 유지"), just with a clickable thumb. count>1 adds a
  // header (same shape as count=1) plus a collapsible mini-grid holding every image at
  // its own seed/★/✕/status, fixing "2·3·4번째 시드 확인 불가 + 첫 장만 ★/✕ 가능".
  function buildHistoryCard(entry, generated, allExcluded) {
    const card = document.createElement("div");
    const count = entry.images.length;
    const settings = [entry.workflow, entry.request && entry.request.preset]
      .filter(Boolean)
      .join(" · ");
    const promptHtml = `<div class="prompt">${escapeHtml(historyPromptText(entry))}</div>`;
    const settingsHtml = `<div>${escapeHtml(settings)}</div>`;
    const detailHtml = historyDetailBadge(entry)
      ? `<div class="hist-detail">${escapeHtml(historyDetailBadge(entry))}</div>`
      : "";
    if (count > 1) {
      card.className = "hist-card hist-card-multi";
      card.innerHTML = `
        <div class="hist-card-header">
          ${historyHeaderThumbHtml(entry, generated)}
          <div class="hist-meta">
            ${promptHtml}
            <div>${count}장</div>
            ${settingsHtml}
            ${detailHtml}
            ${historyRerunButtonHtml(entry)}
          </div>
        </div>
        <button type="button" class="hist-expand" aria-expanded="false"
                data-expand-label="이미지 ${count}장 펼치기" data-collapse-label="접기">
          이미지 ${count}장 펼치기
        </button>
        <div class="hist-minigrid" hidden>
          ${entry.images.map((image) => historyCellHtml(entry, image)).join("")}
        </div>
      `;
    } else {
      // Same .hist-thumb-wrap the count>1 header uses (historyHeaderThumbHtml), but
      // `data-card-image-id`/`is-excluded` stay on the *outer* `.hist-card` here --
      // exactly as before this task -- rather than also on the wrap, which would nest
      // two `.is-excluded` elements and double-apply the dimming opacity/filter.
      card.className = allExcluded ? "hist-card is-excluded" : "hist-card";
      card.dataset.cardImageId = generated ? generated.id : "";
      const thumb = generated
        ? `<div class="hist-thumb-wrap">
             ${historyThumbButtonHtml(entry, generated)}
             ${favStarHtml(generated.id, generated.favorite)}
             ${excludeBtnHtml(generated.id, generated.excluded)}
           </div>`
        : `<div class="hist-thumb-empty"></div>`;
      const seed = entry.images[0] ? entry.images[0].seed : "";
      card.innerHTML = `
        ${thumb}
        <div class="hist-meta">
          ${promptHtml}
          <div>seed ${escapeHtml(seed)}</div>
          ${settingsHtml}
          ${detailHtml}
          ${historyRerunButtonHtml(entry)}
        </div>
      `;
    }
    return card;
  }

  function toggleHistoryExpand(btn) {
    const grid = btn.nextElementSibling;
    if (!grid) return;
    const willExpand = grid.hidden;
    grid.hidden = !willExpand;
    btn.setAttribute("aria-expanded", String(willExpand));
    btn.textContent = willExpand ? btn.dataset.collapseLabel : btn.dataset.expandLabel;
  }

  // Builds the lightbox's navigable set from the *batch* a clicked thumbnail belongs to
  // (media-backed images only -- a "대기 중" cell is never clickable in the first place),
  // so 이전/다음 cycles through that batch's other seeds regardless of whether the click
  // came from the count=1 card, a count>1 header thumb, or a mini-grid cell.
  function openHistoryLightbox(batchId, imageId) {
    const entry = historyEntries.find((e) => e.batch_id === batchId);
    if (!entry) return;
    const images = entry.images.filter((img) => img.status === "generated");
    const index = images.findIndex((img) => img.id === imageId);
    if (index === -1) return;
    openLightbox(images, index);
  }

  // `append` distinguishes a fresh load (더 보기 button reset, e.g. after a new
  // generation) from a 더 보기 page (appended to the existing list) -- design §2's
  // "새 생성 완료 후 기록을 갱신할 때는 cursor와 누적 목록을 초기화" vs "각 클릭마다
  // 다음 20개를 기존 목록 뒤에 추가".
  function renderHistory(entries, append) {
    if (!append) {
      historyEntries = [];
      el.historyList.innerHTML = "";
    }
    const baseIndex = historyEntries.length;
    historyEntries = historyEntries.concat(entries);
    entries.forEach((entry, offset) => {
      const globalIndex = baseIndex + offset;
      // Prefer a non-excluded image as the card's face, and only fall back to an
      // excluded one when every image in the batch was rejected -- a rerun/시드 고정
      // default should not be seeded from something the user explicitly threw away.
      // This is image-level reuse (which images), not batch-history rerun (which
      // request) -- ✕ hides an image here but never disables "다시 생성" itself.
      const generated =
        entry.images.find((img) => img.status === "generated" && !img.excluded) ||
        entry.images.find((img) => img.status === "generated");
      const allExcluded = entry.images.length > 0 && entry.images.every((img) => img.excluded);
      if (
        globalIndex === 0 &&
        generated &&
        !allExcluded &&
        typeof entry.images[0].seed === "number"
      ) {
        lastSeed = entry.images[0].seed;
      }
      el.historyList.appendChild(buildHistoryCard(entry, generated, allExcluded));
    });
  }

  function updateHistoryPager() {
    if (historyLoadingMore) {
      el.historyMore.hidden = false;
      el.historyMore.disabled = true;
      el.historyMore.textContent = "불러오는 중…";
      el.historyPagerStatus.hidden = true;
      return;
    }
    if (historyHasMore) {
      el.historyMore.hidden = false;
      el.historyMore.disabled = false;
      el.historyMore.textContent = "더 보기";
      el.historyPagerStatus.hidden = true;
    } else {
      el.historyMore.hidden = true;
      // No "모든 기록을 불러왔습니다" on a genuinely empty history -- there is nothing to
      // have "다 불러온" in that case.
      el.historyPagerStatus.hidden = historyEntries.length === 0;
    }
  }

  async function loadHistory() {
    // Reset cursor + accumulated list to the newest first page (design §2) -- every
    // caller of loadHistory() is "something changed, show me what's current now"
    // (submit, rerun, A/B run, poll completion), never a continuation of 더 보기.
    historyCursor = null;
    historyHasMore = false;
    historyLoadingMore = false;
    try {
      const data = await api("/api/history?limit=20");
      historyCursor = data.next_cursor;
      historyHasMore = !!data.has_more;
      renderHistory(data.entries || [], false);
    } catch (err) {
      // History is a convenience feature; a failed load shouldn't block the rest of the UI.
    }
    updateHistoryPager();
  }

  async function loadMoreHistory() {
    if (historyLoadingMore || !historyHasMore) return; // double-click guard
    historyLoadingMore = true;
    updateHistoryPager();
    try {
      const data = await api(`/api/history?limit=20&cursor=${encodeURIComponent(historyCursor)}`);
      historyCursor = data.next_cursor;
      historyHasMore = !!data.has_more;
      renderHistory(data.entries || [], true);
    } catch (err) {
      showToast(err.message || "기록을 더 불러오지 못했습니다", true);
    } finally {
      historyLoadingMore = false;
      updateHistoryPager();
    }
  }

  el.historyMore.addEventListener("click", loadMoreHistory);

  el.tabHistory.addEventListener("click", async (event) => {
    const star = event.target.closest(".fav-star");
    if (star) {
      event.preventDefault();
      toggleFavoriteStar(star);
      return;
    }
    const exclude = event.target.closest(".exclude-btn");
    if (exclude) {
      event.preventDefault();
      toggleExcludeBtn(exclude);
      return;
    }
    const expandBtn = event.target.closest(".hist-expand");
    if (expandBtn) {
      toggleHistoryExpand(expandBtn);
      return;
    }
    const thumbBtn = event.target.closest(".hist-thumb-btn");
    if (thumbBtn) {
      event.preventDefault();
      openHistoryLightbox(thumbBtn.dataset.batchId, thumbBtn.dataset.imageId);
      return;
    }
    const btn = event.target.closest(".hist-rerun");
    if (!btn || btn.disabled) return;
    const entry = historyEntries.find((e) => e.batch_id === btn.dataset.batchId);
    if (!entry || !entry.request) return;
    btn.disabled = true;
    try {
      const result = await api("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...entry.request, rerun: true }),
      });
      handleAdmittedRun(result.batch_id, historyPromptText(entry), result);
      ensurePolling();
      pollOnce();
      loadHistory();
    } catch (err) {
      handleRequestError(err, "다시 생성 실패");
    } finally {
      btn.disabled = false;
    }
  });

  // -------------------------------------------------------------- rail: gallery
  //
  // Images-first grid (design §4): unlike 기록's batch cards, every cell is one image,
  // newest first, backed by GET /api/gallery (HG-3) -- not /api/history. Filter changes
  // reset the accumulated list + cursor and refetch page 1 (same "something changed, show
  // me what's current now" contract as loadHistory()); 더 보기 appends, same pattern as
  // history's pager. Marks (★/✕) and the lightbox are the exact same shared code the
  // history tab uses -- no gallery-specific mark state.

  function galleryQueryParams(limit) {
    const params = new URLSearchParams();
    params.set("limit", String(limit));
    if (el.galleryFavoriteOnly.checked) params.set("favorite", "true");
    // Checkbox semantics match the HG-3 contract exactly: unchecked omits `excluded`
    // (server default hides excluded images); checked sends `excluded=true` (show both,
    // not excluded-only -- there is no "only excluded" mode).
    if (el.galleryShowExcluded.checked) params.set("excluded", "true");
    if (el.galleryModel.value) params.set("model", el.galleryModel.value);
    return params;
  }

  // Grid cell: thumb + hover/focus overlay for the 시드·모델 caption, but ★/✕ sit
  // directly on .gal-cell so they stay ALWAYS visible/clickable -- marking is the
  // gallery's core workflow and every other grid in this file (results, 기록
  // mini-grid) keeps marks always-on; hover-gating them added friction (controller
  // browser check, design §4 wording adjusted).
  function galleryCellHtml(image) {
    const excludedClass = image.excluded ? " is-excluded" : "";
    const seed = image.seed != null ? image.seed : "";
    return `
      <div class="gal-cell${excludedClass}" data-card-image-id="${escapeHtml(image.id)}">
        <button type="button" class="gal-thumb-btn" data-image-id="${escapeHtml(image.id)}" aria-label="이미지 확대">
          <img src="/media/${encodeURIComponent(image.id)}?size=thumb" alt="" loading="lazy">
        </button>
        <div class="gal-overlay">
          <div class="gal-overlay-info">
            <span>시드 ${escapeHtml(seed)}</span>
            <span class="gal-overlay-model">${escapeHtml(image.model || "")}</span>
          </div>
        </div>
        ${favStarHtml(image.id, image.favorite)}
        ${excludeBtnHtml(image.id, image.excluded)}
      </div>
    `;
  }

  // `append` mirrors renderHistory(): a fresh filter/first-open load (false) clears the grid
  // and the accumulated array the lightbox reads from; a 더 보기 page (true) appends to both.
  function renderGallery(images, append) {
    if (!append) {
      galleryImages = [];
      el.galleryGrid.innerHTML = "";
    }
    galleryImages = galleryImages.concat(images);
    images.forEach((image) => {
      el.galleryGrid.insertAdjacentHTML("beforeend", galleryCellHtml(image));
    });
  }

  // `available_models` (HG-3) is the full playground/file-backed scope, independent of the
  // current filters, so it never shrinks the currently-selected option out from under the
  // user -- rebuilt from every page response, but the selection is only reapplied if it's
  // still present.
  function populateGalleryModels(models) {
    const current = el.galleryModel.value;
    el.galleryModel.innerHTML = '<option value="">모든 모델</option>';
    (models || []).forEach((model) => {
      const opt = document.createElement("option");
      opt.value = model;
      opt.textContent = model;
      el.galleryModel.appendChild(opt);
    });
    if (current && models && models.includes(current)) el.galleryModel.value = current;
  }

  function updateGalleryPager() {
    if (galleryLoadingMore) {
      el.galleryMore.hidden = false;
      el.galleryMore.disabled = true;
      el.galleryMore.textContent = "불러오는 중…";
      el.galleryPagerStatus.hidden = true;
      return;
    }
    if (galleryHasMore) {
      el.galleryMore.hidden = false;
      el.galleryMore.disabled = false;
      el.galleryMore.textContent = "더 보기";
      el.galleryPagerStatus.hidden = true;
    } else {
      el.galleryMore.hidden = true;
      // No "모든 이미지를 불러왔습니다" on a genuinely empty gallery/filter result -- there
      // is nothing to have "다 불러온" in that case (mirrors updateHistoryPager()).
      el.galleryPagerStatus.hidden = galleryImages.length === 0;
    }
  }

  // Resets cursor + accumulated list to the newest first page -- every caller (first tab
  // open, any filter change) is "something changed, show me what's current now", never a
  // continuation of 더 보기 (design §4: "필터 변경 시 기존 grid와 cursor를 초기화").
  async function loadGallery() {
    galleryCursor = null;
    galleryHasMore = false;
    galleryLoadingMore = false;
    try {
      const data = await api(`/api/gallery?${galleryQueryParams(20).toString()}`);
      galleryCursor = data.next_cursor;
      galleryHasMore = !!data.has_more;
      populateGalleryModels(data.available_models);
      renderGallery(data.images || [], false);
    } catch (err) {
      showToast(err.message || "갤러리를 불러오지 못했습니다", true);
    }
    updateGalleryPager();
  }

  async function loadMoreGallery() {
    if (galleryLoadingMore || !galleryHasMore) return; // double-click guard
    galleryLoadingMore = true;
    updateGalleryPager();
    try {
      const params = galleryQueryParams(20);
      params.set("cursor", galleryCursor);
      const data = await api(`/api/gallery?${params.toString()}`);
      galleryCursor = data.next_cursor;
      galleryHasMore = !!data.has_more;
      populateGalleryModels(data.available_models);
      renderGallery(data.images || [], true);
    } catch (err) {
      showToast(err.message || "이미지를 더 불러오지 못했습니다", true);
    } finally {
      galleryLoadingMore = false;
      updateGalleryPager();
    }
  }

  el.galleryMore.addEventListener("click", loadMoreGallery);
  el.galleryFavoriteOnly.addEventListener("change", loadGallery);
  el.galleryShowExcluded.addEventListener("change", loadGallery);
  el.galleryModel.addEventListener("change", loadGallery);

  // The lightbox's navigable set is the full accumulated gallery array (every page loaded
  // via 더 보기 so far), not just the current page -- same "loaded grid set" scope history
  // uses for one batch.
  function openGalleryLightbox(imageId) {
    const index = galleryImages.findIndex((img) => img.id === imageId);
    if (index === -1) return;
    openLightbox(galleryImages, index);
  }

  el.tabGallery.addEventListener("click", (event) => {
    const star = event.target.closest(".fav-star");
    if (star) {
      event.preventDefault();
      toggleFavoriteStar(star);
      return;
    }
    const exclude = event.target.closest(".exclude-btn");
    if (exclude) {
      event.preventDefault();
      toggleExcludeBtn(exclude);
      return;
    }
    const thumbBtn = event.target.closest(".gal-thumb-btn");
    if (thumbBtn) {
      event.preventDefault();
      openGalleryLightbox(thumbBtn.dataset.imageId);
    }
  });

  // -------------------------------------------------------------- rail: saved combos

  function renderSaved() {
    el.savedList.innerHTML = "";
    savedByName.forEach((combo) => {
      const li = document.createElement("li");
      li.innerHTML = `
        <div>${escapeHtml(combo.name)}${combo.memo ? ` <span class="hint-sm">${escapeHtml(combo.memo)}</span>` : ""}</div>
        <button type="button" class="saved-apply" data-name="${escapeHtml(combo.name)}">불러오기</button>
        <button type="button" class="saved-delete" data-name="${escapeHtml(combo.name)}">삭제</button>
      `;
      el.savedList.appendChild(li);
    });
  }

  async function loadSaved() {
    try {
      const data = await api("/api/saved");
      savedByName = new Map((data.combos || []).map((c) => [c.name, c]));
      renderSaved();
    } catch (err) {
      // Saved combos are a convenience feature; a failed load shouldn't block the rest of the UI.
    }
  }

  el.savedList.addEventListener("click", (event) => {
    const applyBtn = event.target.closest(".saved-apply");
    if (applyBtn) {
      const combo = savedByName.get(applyBtn.dataset.name);
      if (combo) applyBody(combo.body);
      return;
    }
    const delBtn = event.target.closest(".saved-delete");
    if (delBtn) deleteSaved(delBtn.dataset.name);
  });

  async function deleteSaved(name) {
    try {
      const data = await api(`/api/saved/${encodeURIComponent(name)}`, { method: "DELETE" });
      savedByName = new Map((data.combos || []).map((c) => [c.name, c]));
      renderSaved();
    } catch (err) {
      showToast(err.message || "삭제 실패", true);
    }
  }

  el.savedSave.addEventListener("click", async () => {
    const name = el.savedName.value.trim();
    if (!name) {
      showToast("조합 이름을 입력하세요", true);
      return;
    }
    const memo = el.savedMemo.value.trim();
    try {
      const data = await api("/api/saved", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, memo, body: currentBody() }),
      });
      savedByName = new Map((data.combos || []).map((c) => [c.name, c]));
      renderSaved();
      showToast("저장했어요");
    } catch (err) {
      showToast(err.message || "저장 실패", true);
    }
  });

  // -------------------------------------------------------------- rail: A/B compare

  async function abRun() {
    const bodyA = currentBody();
    const bContent = el.abBContent.value.trim();
    const bStyle = el.abBStyle.value.trim();
    const bodyB = {
      ...bodyA,
      blocks: {
        ...bodyA.blocks,
        content: bContent || bodyA.blocks.content,
        style: bStyle,
      },
    };
    const payload = { seed: bodyA.seed, a: bodyA, b: bodyB };

    el.abRun.disabled = true;
    try {
      const result = await api("/api/ab", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      renderAbResult(result);
      ensurePolling();
      pollOnce();
      loadHistory();
    } catch (err) {
      handleRequestError(err, "A/B 생성 실패");
    } finally {
      el.abRun.disabled = false;
    }
  }

  // The controlled comparison: identical body, identical seed, identical hires pipeline --
  // only the detectors are switched off on the B leg. `force` makes currentDetail emit a
  // `detail` object even with every stage off, because the *presence* of that object is
  // what keeps B on the _detail template (server-side rule, see spec_builder).
  async function abDetailRun() {
    if (!detailAvailable) {
      showToast(detailUnavailableReason || "디테일 보정을 사용할 수 없습니다", true);
      return;
    }
    const bodyA = { ...currentBody(), detail: currentDetail(true) };
    if (!bodyA.blocks.content) {
      showToast("[B] 내용을 입력하세요", true);
      return;
    }
    const bodyB = { ...bodyA, detail: detailBodyWithAllStagesOff(bodyA.detail) };
    el.abDetailRun.disabled = true;
    try {
      const result = await api("/api/ab", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ seed: bodyA.seed, a: bodyA, b: bodyB }),
      });
      result.a.detail_label = "디테일러 ON";
      result.b.detail_label = "디테일러 OFF";
      renderAbResult(result);
      ensurePolling();
      pollOnce();
      loadHistory();
    } catch (err) {
      handleRequestError(err, "A/B 생성 실패");
    } finally {
      el.abDetailRun.disabled = false;
    }
  }

  // A/B is one atomic queue entry (design §2/§4), but the response only ever carries one
  // top-level `entry_id` -- side B is always force-forked server-side so it is always part
  // of that entry, while side A is only part of it when *not* separately reused/deduped
  // (`ab_compare`'s `to_run` order is `(a, b)` filtered by "not reused", so `entry_id ==
  // to_run[0]`): `entry_id === a.batch_id` therefore holds exactly when A is also tracked
  // by this same entry, with no extra field needed from the server.
  function renderAbResult(result) {
    el.abResult.innerHTML = "";
    const aTracked = result.entry_id != null && result.entry_id === result.a.batch_id;
    ["a", "b"].forEach((side) => {
      const tracked = side === "a" ? aTracked : result.entry_id != null;
      const prompt = (() => {
        const detail = result[side].detail_label ? ` · ${result[side].detail_label}` : "";
        return `${side.toUpperCase()} · seed ${result.seed}${detail}`;
      })();
      const built = buildRunSection(
        prompt,
        result[side].image_ids,
        tracked ? result.entry_id : null
      );
      el.abResult.appendChild(built.section);
      registerRun(
        result[side].batch_id,
        built,
        tracked
          ? { entryId: result.entry_id, queued: result.queued, position: result.position }
          : {}
      );
    });
  }

  el.abRun.addEventListener("click", abRun);
  el.abDetailRun.addEventListener("click", abDetailRun);

  loadPresets();
  loadTags();
  loadCombos();
  renderBlender();
  bootResults();
})();
