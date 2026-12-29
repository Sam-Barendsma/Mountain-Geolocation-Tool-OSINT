/* Mountain OSINT — 6-Step Web UI Wizard & Multi-Layer Ridge Editor */
(() => {
  "use strict";

  const MAP_SQUARE_STEPS_KM = [10, 15, 20, 30, 40, 50, 75, 100, 125, 150, 200, 250];
  const METERS_PER_DEG_LAT = 111195.08;
  const MIN_ZOOM = 0.5;
  const MAX_ZOOM = 10.0;
  const MAX_UNDO = 40;
  const BROAD_SAFE_FOVS = "25,30,36,43,51,60,70";
  const PIP_TIP_STORAGE_KEY = "mountain_osint_pip_tip_dismissed";
  const CACHE_GB_STORAGE_KEY = "mountain_osint_cache_gb";
  const ALLOWED_CACHE_GB = [2, 4, 8];

  const LAKE_SHORT_LABELS = {
    off: "Off",
    shore: "Shore (1.5 km)",
    visible: "Visible (5.0 km)",
  };

  const DEFAULT_LAYER_SPECS = [
    { index: 0, role: "horizon", label: "Red — Main Horizon", shortLabel: "Main Horizon", hex: "#ff3b30" },
    { index: 1, role: "sub_ridge", label: "Cyan — Ridge", shortLabel: "Cyan Ridge", hex: "#00e5ff" },
    { index: 2, role: "sub_ridge", label: "Green — Ridge", shortLabel: "Green Ridge", hex: "#34c759" },
    { index: 3, role: "sub_ridge", label: "Amber — Ridge", shortLabel: "Amber Ridge", hex: "#ff9f0a" },
    { index: 4, role: "sub_ridge", label: "Magenta — Ridge", shortLabel: "Magenta Ridge", hex: "#bf5af2" },
  ];

  const COMPASS_LABELS = {
    0: "North",
    45: "Northeast",
    90: "East",
    135: "Southeast",
    180: "South",
    225: "Southwest",
    270: "West",
    315: "Northwest",
  };

  const VANTAGE_SHORT_LABELS = {
    any: "Any / Skip",
    valley: "Valley / Flat",
    slope: "Mid-Slope / Terrace",
    ridge: "Ridge / Peak",
  };

  const FILTER_LABELS = {
    continent: "Continent",
    climate: "Climate",
    elevation_class: "Elevation",
    relief_type: "Relief Type",
    features: "Features",
  };

  const FEATURE_INFO = {
    any: {
      title: "Any / Skip Features",
      desc: "Don't filter by landform features. Best if the foreground is cropped out or unclear.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M6 44 L30 20 L52 34 L74 14 L90 44 Z" fill="#1f2937" stroke="#7b8796" stroke-width="1.4"/></svg>`,
    },
    glaciated: {
      title: "Glaciated",
      desc: "Valley glaciers, crevassed icefields, or permanent snowfields on high slopes.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M4 46 L30 12 L52 30 L72 10 L92 46 Z" fill="#213548" stroke="#93c5fd" stroke-width="1.4"/><path d="M24 22 Q44 30 62 46 L38 46 Q26 34 24 22 Z" fill="#cfe4ff" fill-opacity="0.85"/></svg>`,
    },
    snow_peaks: {
      title: "Snow Peaks",
      desc: "Snow-covered summits or ridges above darker rocky or wooded lower slopes.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M4 46 L32 14 L54 32 L72 12 L92 46 Z" fill="#233040" stroke="#7b8796" stroke-width="1.3"/><path d="M32 14 L41 24 L35 26 L31 21 L25 25 L23 23 Z" fill="#e6edf3"/><path d="M72 12 L80 23 L74 25 L70 20 L65 24 L63 22 Z" fill="#e6edf3"/></svg>`,
    },
    forested: {
      title: "Forested",
      desc: "Thick tree cover on lower valleys and slopes up to a clear treeline.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M4 46 L34 18 L60 30 L92 46 Z" fill="#1c3528" stroke="#3fb950" stroke-width="1.4"/><path d="M18 46 L24 32 L30 46 M34 46 L40 30 L46 46 M52 46 L58 34 L64 46" stroke="#56d364" stroke-width="1.5"/></svg>`,
    },
    barren: {
      title: "Barren",
      desc: "Bare rock, loose scree, or dry slopes with little to no tree cover.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M4 46 L26 22 L48 30 L70 16 L92 46 Z" fill="#3b2f23" stroke="#d29922" stroke-width="1.4"/><path d="M16 40 L38 34 M56 36 L82 40" stroke="#9e7a48" stroke-width="1.2"/></svg>`,
    },
    canyon: {
      title: "Canyon",
      desc: "Deep V-shaped or steep-walled gorges cutting through high terrain or plateaus.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M4 16 L34 16 L44 44 L52 44 L62 16 L92 16 L92 48 L4 48 Z" fill="#332721" stroke="#d29922" stroke-width="1.4"/></svg>`,
    },
    coastal: {
      title: "Coastal",
      desc: "Mountains rising straight from the ocean, bays, islands, or sea fjords.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M4 38 L28 14 L52 38 L72 16 L92 38 Z" fill="#1c2c3d" stroke="#58a6ff" stroke-width="1.4"/><rect x="4" y="38" width="88" height="10" fill="#123152"/><path d="M12 43 Q24 41 36 43 Q48 45 60 43 Q72 41 84 43" stroke="#00e5ff" stroke-width="1.2"/></svg>`,
    },
    karst: {
      title: "Karst",
      desc: "Pale limestone towers, sheer cliffs, stepped ledges, or jagged rock spires.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M4 46 L16 20 L26 22 L32 34 L42 12 L52 14 L58 32 L68 18 L78 20 L92 46 Z" fill="#2c333c" stroke="#c9d1d9" stroke-width="1.4"/></svg>`,
    },
    lakes: {
      title: "Lakes",
      desc: "Mountain lakes, glacial tarns, or long valley lakes.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M4 36 L26 16 L50 32 L72 14 L92 36 Z" fill="#1c2a38" stroke="#58a6ff" stroke-width="1.3"/><ellipse cx="48" cy="43" rx="34" ry="6" fill="#18436e" stroke="#58a6ff" stroke-width="1.2"/></svg>`,
    },
    plateau: {
      title: "Plateau",
      desc: "Broad flat-topped highlands, mesas, or elevated tablelands.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M4 46 L20 22 L76 22 L92 46 Z" fill="#2b2b30" stroke="#9ba6b5" stroke-width="1.5"/></svg>`,
    },
    volcanic: {
      title: "Volcanic",
      desc: "Conical volcanoes, craters, lava domes, or volcanic island chains.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M6 46 Q36 34 43 12 L53 12 Q60 34 90 46 Z" fill="#2e2533" stroke="#ff9f0a" stroke-width="1.5"/><path d="M43 12 Q48 16 53 12" stroke="#ff9f0a" stroke-width="1.4"/></svg>`,
    },
    river_valley: {
      title: "River Valley",
      desc: "Winding valley floor with a river cutting between rising mountain slopes.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M4 16 L36 38 L60 38 L92 14 L92 48 L4 48 Z" fill="#1e2d2c" stroke="#58a6ff" stroke-width="1.3"/><path d="M48 34 Q42 40 50 44 Q56 47 46 50" stroke="#00e5ff" stroke-width="2.2" stroke-linecap="round"/></svg>`,
    },
    alpine_meadow: {
      title: "Alpine Meadow",
      desc: "Open grassy highlands or pastures above the treeline with rocky peaks behind.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M4 34 L28 14 L50 28 L72 12 L92 34 Z" fill="#223040" stroke="#9ba6b5" stroke-width="1.3"/><path d="M4 34 Q32 28 60 34 Q78 30 92 36 L92 48 L4 48 Z" fill="#1f3b28" stroke="#3fb950" stroke-width="1.4"/></svg>`,
    },
    glacier_lake: {
      title: "Glacier Lake",
      desc: "Turquoise glacial lake or tarn fed by snowfields and ice above.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M4 34 L28 10 L50 28 L70 12 L92 34 Z" fill="#1e2f42" stroke="#93c5fd" stroke-width="1.3"/><path d="M28 10 L36 20 L30 22 L25 18 L21 21 Z" fill="#dce7f5"/><ellipse cx="48" cy="42" rx="34" ry="6.5" fill="#14586e" stroke="#2dd4bf" stroke-width="1.4"/></svg>`,
    },
    fjord: {
      title: "Fjord",
      desc: "Narrow, steep-walled sea inlet carved between dramatic coastal cliffs.",
      svg: `<svg viewBox="0 0 96 54" fill="none"><rect width="96" height="54" rx="5" fill="#0d1117"/><path d="M4 46 L4 12 L34 22 L40 42 L56 42 L62 20 L92 10 L92 46 Z" fill="#1b2938" stroke="#58a6ff" stroke-width="1.4"/><path d="M36 46 L42 36 L54 36 L60 46 Z" fill="#123456" stroke="#00e5ff" stroke-width="1.2"/></svg>`,
    },
  };

  function buildVisionConeSvg(minDeg, maxDeg, isCustom = false) {
    const midDeg = isCustom ? 52 : (minDeg + maxDeg) * 0.5;
    const halfRad = (Math.min(130, Math.max(12, midDeg)) * 0.5 * Math.PI) / 180;
    const cx = 100;
    const cy = 62;
    const r = 52;
    const lx = cx - r * Math.sin(halfRad);
    const ly = cy - r * Math.cos(halfRad);
    const rx = cx + r * Math.sin(halfRad);
    const ry = cy - r * Math.cos(halfRad);

    const peakSpan = Math.max(14, Math.min(78, (rx - lx) * 0.85));
    const p1x = cx - peakSpan * 0.5;
    const p2x = cx - peakSpan * 0.12;
    const p3x = cx + peakSpan * 0.2;
    const p4x = cx + peakSpan * 0.52;
    const peakH = isCustom ? 18 : Math.round(12 + (115 - Math.min(115, midDeg)) * 0.14);

    return `
      <svg viewBox="0 0 200 72" fill="none" aria-hidden="true">
        <rect width="200" height="72" rx="6" fill="#0d1117"/>
        <path d="M${cx} ${cy} L${lx.toFixed(1)} ${ly.toFixed(1)} A${r} ${r} 0 0 1 ${rx.toFixed(1)} ${ry.toFixed(1)} Z"
              fill="#3b82f6" fill-opacity="0.18" stroke="#58a6ff" stroke-width="1.5"/>
        <path d="M${p1x.toFixed(1)} 28 L${p2x.toFixed(1)} ${(28 - peakH * 0.72).toFixed(1)} L${(cx + 2).toFixed(1)} 23 L${p3x.toFixed(1)} ${(28 - peakH).toFixed(1)} L${p4x.toFixed(1)} 28"
              stroke="#93c5fd" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
        <circle cx="${cx}" cy="${cy}" r="4.5" fill="#58a6ff" stroke="#0d1117" stroke-width="1.5"/>
        <text x="10" y="64" fill="#7b8796" font-size="9.5" font-family="monospace">${isCustom ? "custom" : `${minDeg}°–${maxDeg}°`}</text>
      </svg>`;
  }

  function makeMultiFilterState() {
    return { mode: null, values: new Set() }; // mode: null | "any" | "selected"
  }

  const state = {
    step: 1,
    maxUnlockedStep: 1,
    project: null,
    fovPresets: [],
    catalog: [],
    countries: [],
    settings: {
      cacheGb: 4,
    },

    exifTriage: {
      useFov: false,
      useCompass: false,
      usePolarNight: false,
      useTimezone: false,
    },

    editor: {
      img: null,
      cols: 800,
      // Ordered back (farthest, index 0 = Red locked) -> front (closest)
      layers: [],
      visibleSlotCount: 3,
      activeSlot: 0,
      dragSlot: null,
      tool: "brush",
      traceMode: "auto",
      haze3dEnabled: true,
      dirty: false,
      undoStack: [],
      viewW: 0,
      viewH: 0,
      baseScale: 1,
      zoom: 1,
      offsetX: 0,
      offsetY: 0,
      panMode: false,
      spaceDown: false,
      draggingPan: false,
      drawing: false,
      lastDrawImgPt: null,
      dragStartX: 0,
      dragStartY: 0,
      dragOriginOffsetX: 0,
      dragOriginOffsetY: 0,
    },

    pip: {
      open: false,
      showRidges: false,
      img: null,
      viewW: 0,
      viewH: 0,
      baseScale: 1,
      zoom: 1,
      offsetX: 0,
      offsetY: 0,
      draggingPan: false,
      panStartX: 0,
      panStartY: 0,
      panOriginX: 0,
      panOriginY: 0,
      movingPanel: false,
      moveStartX: 0,
      moveStartY: 0,
      panelStartLeft: 0,
      panelStartTop: 0,
      resizingPanel: false,
      resizeStartX: 0,
      resizeStartY: 0,
      resizeStartW: 0,
      resizeStartH: 0,
      positioned: false,
    },

    vantage: {
      chosen: false,
      value: null,
    },
    lakeFilter: "off",

    areaTab: "catalog",
    catalogFilters: {
      searchText: "",
      continent: makeMultiFilterState(),
      climate: makeMultiFilterState(),
      elevation_class: makeMultiFilterState(),
      relief_type: makeMultiFilterState(),
      features: makeMultiFilterState(),
      matchingIds: [],
      selectedIds: new Set(),
      matchingCountryIds: [],
      selectedCountryIds: new Set(),
      map: null,
      layerGroup: null,
    },
    mapPicker: {
      confirmed: false,
      lat: 46.6848,
      lon: 11.0468,
      sizeKm: 30,
      map: null,
      marker: null,
      rect: null,
      estimateTimer: null,
    },

    camera: {
      fovChosen: false,
      fovMode: null, // null | "exif" | "broad_safe" | preset id | "custom"
      customFov: "",
      aziChosen: false,
      compassMode: null, // null | "full" | "narrow" | "exif_compass"
      compassDeg: 0,
      compassMargin: 45,
    },

    scan: {
      scanId: null,
      eventSource: null,
      pollTimer: null,
      lastSnapshot: null,
      lastParams: null,
      resultsMap: null,
      resultsLayer: null,
      coneLayer: null,
      selectedRank: 1,
    },
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  let toastTimer = null;
  function showToast(msg, durationMs = 2800) {
    const el = $("#global-toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), durationMs);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatDuration(sec) {
    if (sec === null || sec === undefined || !Number.isFinite(sec)) return "Calculating...";
    const s = Math.max(0, Math.round(sec));
    if (s < 60) return `${s}s`;
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${m}m ${String(rem).padStart(2, "0")}s`;
  }

  function formatArea(km2) {
    return `${Math.round(km2).toLocaleString("en-US")} km²`;
  }

  function formatDegShort(deg) {
    const rounded = Math.round(deg * 10) / 10;
    return Number.isInteger(rounded) ? `${rounded}` : rounded.toFixed(1);
  }

  function bearingToShortCardinal(deg) {
    const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
    const idx = Math.round((((deg % 360) + 360) % 360) / 45) % 8;
    return dirs[idx];
  }

  function openLightbox(src) {
    if (!src) return;
    $("#lightbox-img").src = src;
    $("#lightbox-modal").classList.remove("hidden");
  }

  function closeLightbox() {
    $("#lightbox-modal").classList.add("hidden");
    $("#lightbox-img").src = "";
  }

  function toggleOpsecPopover(forceState) {
    const pop = $("#opsec-popover");
    const btn = $("#opsec-btn");
    const show = typeof forceState === "boolean" ? forceState : pop.classList.contains("hidden");
    if (show) toggleSettingsPopover(false);
    pop.classList.toggle("hidden", !show);
    btn.setAttribute("aria-expanded", String(show));
  }

  function loadSavedCacheGb() {
    try {
      const raw = Number(window.localStorage.getItem(CACHE_GB_STORAGE_KEY));
      if (ALLOWED_CACHE_GB.includes(raw)) return raw;
    } catch {
      // ignore storage restrictions
    }
    return null;
  }

  function setCacheGbSetting(gb, persist = true) {
    const clean = ALLOWED_CACHE_GB.includes(Number(gb)) ? Number(gb) : 4;
    state.settings.cacheGb = clean;
    if (persist) {
      try {
        window.localStorage.setItem(CACHE_GB_STORAGE_KEY, String(clean));
      } catch {
        // ignore
      }
    }
    const labelEl = $("#settings-btn-label");
    if (labelEl) labelEl.textContent = `${clean} GB`;
    const opsecLimit = $("#opsec-cache-limit");
    if (opsecLimit) opsecLimit.textContent = `${clean} GB`;
    const statusEl = $("#settings-cache-status");
    if (statusEl) statusEl.textContent = `Active limit: ${clean} GB (applied to next scan)`;
    $$("#cache-limit-group .cache-opt-btn").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.cacheGb) === clean);
    });
    refreshStorageSummary();
  }

  function toggleSettingsPopover(forceState) {
    const pop = $("#settings-popover");
    const btn = $("#settings-btn");
    if (!pop || !btn) return;
    const show = typeof forceState === "boolean" ? forceState : pop.classList.contains("hidden");
    if (show) toggleOpsecPopover(false);
    pop.classList.toggle("hidden", !show);
    btn.setAttribute("aria-expanded", String(show));
  }

  function isPipTipDismissed() {
    try {
      return window.localStorage.getItem(PIP_TIP_STORAGE_KEY) === "1";
    } catch {
      return false;
    }
  }

  function dismissPipTip(persist = true) {
    const bubble = $("#pip-tip-bubble");
    if (bubble) bubble.classList.add("hidden");
    if (persist) {
      try {
        window.localStorage.setItem(PIP_TIP_STORAGE_KEY, "1");
      } catch {
        // ignore
      }
    }
  }

  function updatePipTipBubble() {
    const bubble = $("#pip-tip-bubble");
    if (!bubble) return;
    const hasPhoto = Boolean(state.project && state.project.photo_url);
    const shouldShow =
      hasPhoto && (state.step === 2 || state.step === 3) && !state.pip.open && !isPipTipDismissed();
    bubble.classList.toggle("hidden", !shouldShow);
  }

  async function loadHealthMetadata() {
    const saved = loadSavedCacheGb();
    if (saved !== null) {
      setCacheGbSetting(saved, false);
    }
    try {
      const resp = await fetch("/api/health");
      if (!resp.ok) return;
      const data = await resp.json();
      if (saved === null && data.dem_cache_max_gb !== undefined) {
        const gb = Number(data.dem_cache_max_gb);
        if (ALLOWED_CACHE_GB.includes(gb)) {
          setCacheGbSetting(gb, false);
        } else {
          $("#opsec-cache-limit").textContent = gb > 0 ? `${gb} GB` : "unlimited";
        }
      }
    } catch {
      // keep default 4 GB label
    }
  }

  // =========================================================================
  // FLOATING NON-BLOCKING PHOTO VIEWER (PiP)
  // =========================================================================
  function updateFloatingPhotoButton() {
    const btn = $("#floating-photo-toggle-btn");
    if (!btn) return;
    const hasPhoto = Boolean(state.project && state.project.photo_url);
    btn.classList.toggle("hidden", !hasPhoto);
    btn.setAttribute("aria-pressed", String(hasPhoto && state.pip.open));
    updatePipTipBubble();
  }

  function loadPipImage(photoUrl, title) {
    const pip = state.pip;
    const titleEl = $("#pip-title");
    if (titleEl) titleEl.textContent = title || "Photo Viewer";
    if (!photoUrl) {
      pip.img = null;
      return;
    }
    const img = new Image();
    img.dataset.src = photoUrl;
    img.onload = () => {
      pip.img = img;
      if (pip.open) resizePipViewport(true);
    };
    img.src = photoUrl;
  }

  function openPipViewer() {
    if (!state.project) return;
    const panel = $("#photo-pip-panel");
    if (!panel) return;
    state.pip.open = true;
    dismissPipTip(true);
    panel.classList.remove("hidden");
    updateFloatingPhotoButton();
    if (!state.pip.img || state.pip.img.dataset.src !== state.project.photo_url) {
      loadPipImage(state.project.photo_url, state.project.original_filename || "Photo Viewer");
    } else {
      resizePipViewport(true);
    }
  }

  function closePipViewer() {
    const panel = $("#photo-pip-panel");
    state.pip.open = false;
    if (panel) panel.classList.add("hidden");
    updateFloatingPhotoButton();
  }

  function togglePipViewer() {
    if (state.pip.open) closePipViewer();
    else openPipViewer();
  }

  function setPipShowRidges(showRidges) {
    state.pip.showRidges = Boolean(showRidges);
    const btnOrig = $("#pip-mode-original");
    const btnRidges = $("#pip-mode-ridges");
    if (btnOrig) {
      btnOrig.classList.toggle("is-active", !state.pip.showRidges);
      btnOrig.setAttribute("aria-pressed", String(!state.pip.showRidges));
    }
    if (btnRidges) {
      btnRidges.classList.toggle("is-active", state.pip.showRidges);
      btnRidges.setAttribute("aria-pressed", String(state.pip.showRidges));
    }
    drawPipCanvas();
  }

  function getPipScale() {
    return state.pip.baseScale * state.pip.zoom;
  }

  function updatePipZoomReadout() {
    const el = $("#pip-zoom-label");
    if (el) el.textContent = `${Math.round(state.pip.zoom * 100)}%`;
  }

  function resizePipViewport(resetFit = false) {
    const viewport = $("#pip-viewport");
    const canvas = $("#pip-canvas");
    const pip = state.pip;
    const img = pip.img;
    if (!viewport || !canvas || !img || !img.naturalWidth || !img.naturalHeight) return;

    const rect = viewport.getBoundingClientRect();
    const viewW = Math.max(120, Math.round(rect.width));
    const viewH = Math.max(100, Math.round(rect.height));
    const dpr = window.devicePixelRatio || 1;

    let centerImgX = img.naturalWidth / 2;
    let centerImgY = img.naturalHeight / 2;
    if (!resetFit && pip.viewW > 0 && pip.viewH > 0) {
      const oldS = getPipScale();
      centerImgX = (pip.viewW / 2 - pip.offsetX) / oldS;
      centerImgY = (pip.viewH / 2 - pip.offsetY) / oldS;
    }

    canvas.width = Math.round(viewW * dpr);
    canvas.height = Math.round(viewH * dpr);
    pip.viewW = viewW;
    pip.viewH = viewH;
    pip.baseScale = Math.min((viewW * 0.98) / img.naturalWidth, (viewH * 0.98) / img.naturalHeight);

    if (resetFit) {
      pip.zoom = 1.0;
      const s = getPipScale();
      pip.offsetX = (viewW - img.naturalWidth * s) / 2;
      pip.offsetY = (viewH - img.naturalHeight * s) / 2;
    } else {
      const s = getPipScale();
      pip.offsetX = viewW / 2 - centerImgX * s;
      pip.offsetY = viewH / 2 - centerImgY * s;
    }
    updatePipZoomReadout();
    drawPipCanvas();
  }

  function zoomPipAt(factor, anchorVx, anchorVy) {
    const pip = state.pip;
    if (!pip.img) return;
    const oldS = getPipScale();
    const newZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, pip.zoom * factor));
    if (Math.abs(newZoom - pip.zoom) < 1e-4) return;
    const imgX = (anchorVx - pip.offsetX) / oldS;
    const imgY = (anchorVy - pip.offsetY) / oldS;
    pip.zoom = newZoom;
    const newS = getPipScale();
    pip.offsetX = anchorVx - imgX * newS;
    pip.offsetY = anchorVy - imgY * newS;
    updatePipZoomReadout();
    drawPipCanvas();
  }

  function drawPipCanvas() {
    const canvas = $("#pip-canvas");
    const pip = state.pip;
    if (!canvas || !pip.open || !pip.img || pip.viewW <= 0 || pip.viewH <= 0) return;

    const dpr = window.devicePixelRatio || 1;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, pip.viewW, pip.viewH);

    const s = getPipScale();
    const imgW = pip.img.naturalWidth * s;
    const imgH = pip.img.naturalHeight * s;

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(pip.img, pip.offsetX, pip.offsetY, imgW, imgH);

    if (!pip.showRidges) return;

    // Draw ridge layers in back-to-front depth order so closer ridges render cleanly over farther ones
    const ed = state.editor;
    const cols = ed.cols;
    if (!cols || !ed.layers.length) return;
    const xStep = imgW / Math.max(1, cols - 1);

    ed.layers.forEach((L, slotIdx) => {
      if (!L.visible) return;
      const arr = L.data;
      const isMain = slotIdx === 0;
      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.globalAlpha = isMain ? 1.0 : 0.9;

      const strokePolyline = (strokeStyle, lineWidth) => {
        ctx.strokeStyle = strokeStyle;
        ctx.lineWidth = lineWidth;
        let inRun = false;
        ctx.beginPath();
        for (let c = 0; c < cols; c++) {
          const v = arr[c];
          if (Number.isFinite(v)) {
            const vx = pip.offsetX + c * xStep;
            const vy = pip.offsetY + (1.0 - v) * imgH;
            if (!inRun) {
              ctx.moveTo(vx, vy);
              inRun = true;
            } else {
              ctx.lineTo(vx, vy);
            }
          } else {
            inRun = false;
          }
        }
        ctx.stroke();
      };

      strokePolyline("rgba(10, 14, 20, 0.9)", isMain ? 4.4 : 3.6);
      strokePolyline(L.hex, isMain ? 2.4 : 1.9);
      ctx.restore();
    });
  }

  // Step navigation
  function goToStep(stepNum) {
    if (stepNum > state.maxUnlockedStep) return;
    state.step = stepNum;

    $$(".step-panel").forEach((p) => p.classList.remove("active"));
    const targetPanel = $(`#step-${stepNum}`);
    if (targetPanel) targetPanel.classList.add("active");

    $$(".step-pill").forEach((pill) => {
      const s = Number(pill.dataset.step);
      pill.disabled = s > state.maxUnlockedStep;
      pill.classList.toggle("active", s === stepNum);
      pill.classList.toggle("done", s < stepNum && s <= state.maxUnlockedStep);
    });

    window.scrollTo({ top: 0, behavior: "smooth" });
    updateFloatingPhotoButton();

    if (stepNum === 2) {
      enterStep2Editor();
    } else if (stepNum === 3) {
      renderStep3Vantage();
    } else if (stepNum === 4) {
      initStep4Maps();
      refreshStep4ActiveMap();
      renderCatalogFilterUI();
      updateStep4Footer();
    } else if (stepNum === 5) {
      renderStep5FovAzimuth();
    } else if (stepNum === 6) {
      renderStep6PreScan();
      if (state.scan.resultsMap) {
        setTimeout(() => state.scan.resultsMap.invalidateSize(), 120);
      }
    }
  }

  function unlockStep(stepNum) {
    if (stepNum > state.maxUnlockedStep) {
      state.maxUnlockedStep = stepNum;
    }
    $$(".step-pill").forEach((pill) => {
      const s = Number(pill.dataset.step);
      pill.disabled = s > state.maxUnlockedStep;
    });
  }

  // =========================================================================
  // STEP 1: PHOTO & METADATA
  // =========================================================================
  async function handlePhotoFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/") && !/\.(jpe?g|png|webp|avif|bmp|tiff?)$/i.test(file.name)) {
      showToast("Pick a valid image file (JPEG, PNG, WebP, AVIF, or TIFF).");
      return;
    }

    stopScanStreams();
    closePipViewer();
    resetAllScanFilters();
    state.project = null;
    state.maxUnlockedStep = 1;
    updateFloatingPhotoButton();
    $$(".step-pill").forEach((pill) => {
      const s = Number(pill.dataset.step);
      pill.disabled = s > 1;
      pill.classList.toggle("active", s === 1);
      pill.classList.remove("done");
    });

    $("#upload-zone").classList.add("hidden");
    $("#exif-step-card").classList.add("hidden");
    $("#upload-loading").classList.remove("hidden");

    const formData = new FormData();
    formData.append("file", file, file.name || "pasted_photo.png");

    try {
      const resp = await fetch("/api/projects/upload", { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Upload failed");

      state.project = data;
      initExifTriageFromProject(data);
      initEditorLayersFromPayload(data.ridges, data.haze_3d);
      initCameraDefaultsFromProject(data);
      loadPipImage(data.photo_url, data.original_filename || "Photo Viewer");
      unlockStep(2);
      renderStep1ExifCard();
      updateFloatingPhotoButton();
      renderCatalogMatches();
      showToast("Photo loaded. Check the metadata, then continue to Skyline.");
    } catch (err) {
      $("#upload-zone").classList.remove("hidden");
      showToast(`Error: ${err.message}`, 4000);
    } finally {
      $("#upload-loading").classList.add("hidden");
    }
  }

  function initExifTriageFromProject(project) {
    const act = project?.exif_report?.actionable || {};
    state.exifTriage.useFov = Boolean(act.fov && act.fov.default_enabled && !act.fov.possible_crop);
    // EXIF compass is strictly opt-in (never preselected)
    state.exifTriage.useCompass = false;
    state.exifTriage.usePolarNight = Boolean(
      act.polar_night && act.polar_night.default_enabled && (act.polar_night.excluded_names || []).length > 0
    );
    state.exifTriage.useTimezone = Boolean(act.timezone && act.timezone.default_enabled);
  }

  function initCameraDefaultsFromProject(project) {
    const act = project?.exif_report?.actionable || {};
    if (act.fov && act.fov.default_enabled && !act.fov.possible_crop && state.exifTriage.useFov) {
      state.camera.fovChosen = true;
      state.camera.fovMode = "exif";
    } else {
      state.camera.fovChosen = false;
      state.camera.fovMode = null;
    }
    state.camera.customFov = "";
    const customInput = $("#custom-fov-input");
    if (customInput) customInput.value = "";

    // Compass direction is never preselected from EXIF; user must choose explicitly in Step 5
    state.camera.aziChosen = false;
    state.camera.compassMode = null;
    state.camera.compassDeg = act.compass ? Number(act.compass.bearing_deg) : 0;
    state.camera.compassMargin = 45;
  }

  function renderPhotoBadges() {
    const p = state.project;
    if (!p) return;
    const act = p.exif_report?.actionable || {};
    const fovSig = act.fov;

    const badges = [
      `<span class="badge">${p.width} &times; ${p.height} px</span>`,
      `<span class="badge">${p.orientation === "portrait" ? "Portrait" : "Landscape"}</span>`,
    ];
    if (fovSig && state.exifTriage.useFov && !fovSig.possible_crop) {
      const cam = fovSig.camera ? ` · ${escapeHtml(fovSig.camera)}` : "";
      badges.push(
        `<span class="badge badge-success">EXIF ${Math.round(fovSig.f35_mm)}mm eq. (~${fovSig.hfov_deg.toFixed(1)}&deg; FOV)${cam}</span>`
      );
    } else if (fovSig && fovSig.possible_crop) {
      badges.push(`<span class="badge badge-warning">EXIF lens info may be cropped</span>`);
    } else if (fovSig) {
      badges.push(`<span class="badge">EXIF FOV ignored</span>`);
    } else {
      badges.push(`<span class="badge badge-warning">No focal length in EXIF</span>`);
    }

    const html = badges.join("");
    const step1Badges = $("#exif-photo-badges");
    if (step1Badges) step1Badges.innerHTML = html;
    const step2Badges = $("#photo-badges");
    if (step2Badges) step2Badges.innerHTML = html;
  }

  function renderStep1ExifCard() {
    const p = state.project;
    if (!p) return;
    $("#exif-photo-name").textContent = p.original_filename || "Uploaded Photo";
    $("#upload-preview-img").src = p.photo_url;
    renderPhotoBadges();
    renderExifTriage();
    $("#upload-zone").classList.add("hidden");
    $("#exif-step-card").classList.remove("hidden");
  }

  function renderExifTriage() {
    const panel = $("#exif-triage-panel");
    const p = state.project;
    if (!panel || !p) return;

    const report = p.exif_report;
    panel.classList.remove("hidden");

    if (!report || !report.has_exif) {
      panel.innerHTML = `<div class="exif-empty-note">No EXIF data in this photo.</div>`;
      return;
    }

    const gps = report.gps;
    const act = report.actionable || {};
    const otherTags = report.other_tags || [];
    const t = state.exifTriage;
    const anyChecked = t.useFov || t.useCompass || t.usePolarNight || t.useTimezone;
    const parts = [];

    parts.push(`
      <div class="exif-triage-header">
        <div class="exif-triage-title-wrap">
          <span class="exif-triage-title">Photo Metadata (EXIF)</span>
          ${gps ? `<span class="badge badge-warning">GPS present (reference only)</span>` : ""}
        </div>
        <button id="exif-ignore-all-btn" class="btn btn-ghost btn-sm" type="button" ${anyChecked ? "" : "disabled"}>
          Ignore all EXIF
        </button>
      </div>
    `);

    if (gps) {
      const altHtml =
        gps.altitude_m !== null && gps.altitude_m !== undefined
          ? `<span class="exif-gps-alt">Alt ${gps.altitude_m} m</span>`
          : "";
      parts.push(`
        <div class="exif-section">
          <div class="exif-section-label">GPS Coordinates (Reference Only &mdash; Not Used to Filter)</div>
          <div class="exif-gps-box">
            <div class="exif-gps-top">
              <div>
                <span class="exif-gps-coords">${escapeHtml(gps.formatted)}</span>
                ${altHtml}
              </div>
              <div class="exif-gps-actions">
                <button id="exif-copy-gps-btn" class="btn btn-secondary btn-sm" type="button" data-copy="${escapeHtml(gps.formatted)}">
                  Copy
                </button>
                <a class="btn btn-secondary btn-sm" href="${escapeHtml(gps.google_maps_url)}" target="_blank" rel="noopener noreferrer">
                  Google Maps
                </a>
                <a class="btn btn-secondary btn-sm" href="${escapeHtml(gps.osm_url)}" target="_blank" rel="noopener noreferrer">
                  OpenStreetMap
                </a>
              </div>
            </div>
            <div class="exif-gps-warning">Shown for reference only. GPS tags are never used to narrow the scan because they can be inaccurate or edited.</div>
          </div>
        </div>
      `);
    }

    const signalRows = [];
    if (act.fov) {
      const f = act.fov;
      const camBits = [f.camera, f.lens_label].filter(Boolean).join(" · ");
      const cropWarn = f.possible_crop
        ? `<div class="exif-signal-warn">${escapeHtml(f.warning || "Photo looks cropped or resized, so the EXIF lens angle may be too wide.")}</div>`
        : "";
      signalRows.push(`
        <label class="exif-signal-row ${t.useFov ? "is-checked" : ""}">
          <input id="exif-cb-fov" type="checkbox" ${t.useFov ? "checked" : ""} />
          <div class="exif-signal-body">
            <div class="exif-signal-head">
              <span class="exif-signal-title">Camera Lens (FOV) &rarr; Step 5</span>
              <span class="exif-signal-value">${Math.round(f.f35_mm)}mm eq. &rarr; ~${f.hfov_deg.toFixed(1)}&deg; (${escapeHtml(f.fovs_str)}&deg;)</span>
            </div>
            <div class="exif-signal-note">${escapeHtml(camBits || "Camera lens")} &middot; ${escapeHtml(f.source)}</div>
            ${cropWarn}
          </div>
        </label>
      `);
    }

    if (act.compass) {
      const c = act.compass;
      signalRows.push(`
        <div class="exif-signal-row is-readonly">
          <div class="exif-signal-body">
            <div class="exif-signal-head">
              <span class="exif-signal-title">Compass Bearing (Opt-in in Step 5)</span>
              <span class="exif-signal-value">${formatDegShort(c.bearing_deg)}&deg; ${escapeHtml(c.cardinal)} (${escapeHtml(c.ref_label)})</span>
            </div>
            <div class="exif-signal-note">Phone compasses often drift 20&ndash;40&deg;. Available as an optional choice in Step 5.</div>
          </div>
        </div>
      `);
    }

    if (act.polar_night) {
      const pn = act.polar_night;
      const exclCount = (pn.excluded_ranges || []).length;
      if (pn.applicable && exclCount > 0) {
        const namesList = pn.excluded_ranges
          .slice(0, 3)
          .map((r) => `${r.name} (max sun ${r.max_sun_elev_deg.toFixed(1)}°)`)
          .join(", ");
        signalRows.push(`
          <label class="exif-signal-row ${t.usePolarNight ? "is-checked" : ""}">
            <input id="exif-cb-polar" type="checkbox" ${t.usePolarNight ? "checked" : ""} />
            <div class="exif-signal-body">
              <div class="exif-signal-head">
                <span class="exif-signal-title">Date &amp; Daylight Check &rarr; Step 4</span>
                <span class="exif-signal-value">${escapeHtml(pn.date_iso)} &middot; hides ${exclCount} range${exclCount === 1 ? "" : "s"}</span>
              </div>
              <div class="exif-signal-note">Polar night on this date: ${escapeHtml(namesList)}${exclCount > 3 ? "…" : ""}.</div>
            </div>
          </label>
        `);
      } else {
        signalRows.push(`
          <div class="exif-signal-row is-readonly">
            <div class="exif-signal-body">
              <div class="exif-signal-head">
                <span class="exif-signal-title">Date Taken</span>
                <span class="exif-signal-value">${escapeHtml(pn.datetime_display)}</span>
              </div>
              <div class="exif-signal-note">All mountain ranges had daylight on this date.</div>
            </div>
          </div>
        `);
      }
    }

    if (act.timezone) {
      const tz = act.timezone;
      const matchCount = (tz.matching_names || []).length;
      const lonLo = Math.round(tz.lon_center - tz.lon_half_band_deg);
      const lonHi = Math.round(tz.lon_center + tz.lon_half_band_deg);
      signalRows.push(`
        <label class="exif-signal-row ${t.useTimezone ? "is-checked" : ""}">
          <input id="exif-cb-tz" type="checkbox" ${t.useTimezone ? "checked" : ""} />
          <div class="exif-signal-body">
            <div class="exif-signal-head">
              <span class="exif-signal-title">Timezone Offset (Optional) &rarr; Step 4</span>
              <span class="exif-signal-value">UTC${escapeHtml(tz.offset_str)} &rarr; ${lonLo}&deg;..${lonHi}&deg; lon (${matchCount}/${state.catalog.length || 167} ranges)</span>
            </div>
            <div class="exif-signal-note">Optional &mdash; camera clocks are often left on a traveler's home timezone.</div>
          </div>
        </label>
      `);
    }

    if (signalRows.length) {
      parts.push(`
        <div class="exif-section">
          <div class="exif-section-label">Camera &amp; Date Signals</div>
          <div class="exif-signal-list">${signalRows.join("")}</div>
        </div>
      `);
    }

    if (otherTags.length) {
      const rowsHtml = otherTags
        .map((item) => `<tr><td>${escapeHtml(item.tag)}</td><td>${escapeHtml(item.value)}</td></tr>`)
        .join("");
      parts.push(`
        <details class="exif-forensic-details">
          <summary>All EXIF tags (${otherTags.length})</summary>
          <div class="exif-forensic-table-wrap">
            <table class="exif-forensic-table"><tbody>${rowsHtml}</tbody></table>
          </div>
        </details>
      `);
    }

    panel.innerHTML = parts.join("");

    const copyGpsBtn = $("#exif-copy-gps-btn");
    if (copyGpsBtn) {
      copyGpsBtn.addEventListener("click", async () => {
        const coords = copyGpsBtn.dataset.copy;
        try {
          await navigator.clipboard.writeText(coords);
          copyGpsBtn.textContent = "Copied";
          setTimeout(() => (copyGpsBtn.textContent = "Copy"), 1400);
        } catch {
          showToast(`GPS: ${coords}`);
        }
      });
    }

    const ignoreBtn = $("#exif-ignore-all-btn");
    if (ignoreBtn) {
      ignoreBtn.addEventListener("click", () => {
        state.exifTriage.useFov = false;
        state.exifTriage.useCompass = false;
        state.exifTriage.usePolarNight = false;
        state.exifTriage.useTimezone = false;
        initCameraDefaultsFromProject(state.project);
        renderExifTriage();
        renderPhotoBadges();
        renderCatalogMatches();
        showToast("EXIF signals turned off.");
      });
    }

    const cbFov = $("#exif-cb-fov");
    if (cbFov) {
      cbFov.addEventListener("change", () => {
        state.exifTriage.useFov = cbFov.checked;
        if (cbFov.checked && act.fov && !act.fov.possible_crop) {
          state.camera.fovChosen = true;
          state.camera.fovMode = "exif";
        } else if (state.camera.fovMode === "exif") {
          state.camera.fovChosen = false;
          state.camera.fovMode = null;
        }
        renderExifTriage();
        renderPhotoBadges();
      });
    }

    const cbPolar = $("#exif-cb-polar");
    if (cbPolar) {
      cbPolar.addEventListener("change", () => {
        state.exifTriage.usePolarNight = cbPolar.checked;
        renderExifTriage();
        renderCatalogMatches();
      });
    }

    const cbTz = $("#exif-cb-tz");
    if (cbTz) {
      cbTz.addEventListener("change", () => {
        state.exifTriage.useTimezone = cbTz.checked;
        renderExifTriage();
        renderCatalogMatches();
      });
    }
  }

  // =========================================================================
  // STEP 2: INTERACTIVE MULTI-LAYER RIDGE EDITOR + DEPTH ORDER + 3D HAZE
  // =========================================================================
  function createEmptyLayerArray(cols) {
    const arr = new Float32Array(cols);
    arr.fill(NaN);
    return arr;
  }

  function initEditorLayersFromPayload(ridgesPayload, haze3dReport) {
    const ed = state.editor;
    const cols = ridgesPayload?.editor_cols || 800;
    ed.cols = cols;
    ed.layers = DEFAULT_LAYER_SPECS.map((spec) => ({
      origIndex: spec.index,
      role: spec.role,
      label: spec.label,
      shortLabel: spec.shortLabel,
      hex: spec.hex,
      visible: true,
      source: "auto",
      data: createEmptyLayerArray(cols),
    }));

    let highestPopulatedSlot = 0;
    if (ridgesPayload && Array.isArray(ridgesPayload.layers)) {
      const usedOrig = new Set([0]);
      const orderedSubs = [];

      ridgesPayload.layers.forEach((lm) => {
        const idx = Number(lm.index);
        if (!Array.isArray(lm.y_norm)) return;
        const arr = createEmptyLayerArray(cols);
        const n = Math.min(cols, lm.y_norm.length);
        let validCount = 0;
        for (let i = 0; i < n; i++) {
          const v = lm.y_norm[i];
          if (v !== null && v !== undefined && Number.isFinite(Number(v))) {
            arr[i] = Math.max(0, Math.min(1, Number(v)));
            validCount++;
          }
        }
        if (idx === 0 || lm.role === "horizon") {
          ed.layers[0].data = arr;
          ed.layers[0].source = lm.source || "auto";
          ed.layers[0].visible = lm.visible !== false;
        } else {
          const hexLow = String(lm.color_hex || "").toLowerCase();
          const matchedSpec =
            DEFAULT_LAYER_SPECS.find((s) => s.index > 0 && s.hex.toLowerCase() === hexLow && !usedOrig.has(s.index)) ||
            DEFAULT_LAYER_SPECS.find((s) => s.index === idx && !usedOrig.has(s.index)) ||
            DEFAULT_LAYER_SPECS.find((s) => s.index > 0 && !usedOrig.has(s.index));
          if (matchedSpec) {
            usedOrig.add(matchedSpec.index);
            orderedSubs.push({
              origIndex: matchedSpec.index,
              role: "sub_ridge",
              label: matchedSpec.label,
              shortLabel: matchedSpec.shortLabel,
              hex: matchedSpec.hex,
              visible: lm.visible !== false,
              source: lm.source || "auto",
              data: arr,
              hasData: validCount > 0,
            });
          }
        }
      });

      const remainingSubs = DEFAULT_LAYER_SPECS.filter((s) => s.index > 0 && !usedOrig.has(s.index)).map((spec) => ({
        origIndex: spec.index,
        role: spec.role,
        label: spec.label,
        shortLabel: spec.shortLabel,
        hex: spec.hex,
        visible: true,
        source: "auto",
        data: createEmptyLayerArray(cols),
        hasData: false,
      }));

      ed.layers = [ed.layers[0], ...orderedSubs, ...remainingSubs];
      ed.layers.forEach((L, slot) => {
        if (slot > 0 && countValidCols(L.data) > 0 && slot > highestPopulatedSlot) {
          highestPopulatedSlot = slot;
        }
      });
    }

    ed.visibleSlotCount = Math.max(3, Math.min(5, highestPopulatedSlot + 1));
    ed.activeSlot = 0;
    ed.tool = "brush";
    ed.traceMode = ridgesPayload?.trace_mode === "manual" ? "manual" : "auto";
    ed.dirty = false;
    ed.undoStack = [];
    ed.panMode = false;
    ed.spaceDown = false;
    ed.draggingPan = false;
    ed.drawing = false;

    const h3d = haze3dReport || ridgesPayload?.haze_3d || {};
    ed.haze3dEnabled = h3d.recommended_enabled !== undefined ? Boolean(h3d.recommended_enabled) : true;
    renderHaze3dPanel(h3d);
    renderLayerControls();
    updateEditorToolButtons();
    updateTraceModeBanner();
    drawPipCanvas();
  }

  function countValidCols(arr) {
    let n = 0;
    for (let i = 0; i < arr.length; i++) {
      if (Number.isFinite(arr[i])) n++;
    }
    return n;
  }

  function getActiveLayerCount() {
    let count = 0;
    state.editor.layers.forEach((L) => {
      if (L.visible && countValidCols(L.data) >= 4) count++;
    });
    return Math.max(1, count);
  }

  function renderHaze3dPanel(haze3d) {
    const panel = $("#haze-3d-panel");
    const cb = $("#haze-3d-checkbox");
    const scorePill = $("#haze-3d-score-pill");
    const statusNote = $("#haze-3d-status-note");
    const warnBox = $("#haze-3d-warnings");
    if (!panel || !cb) return;

    const report = haze3d || state.project?.haze_3d || {};
    const conf = Number(report.confidence_score ?? 0);
    const reliable = Boolean(report.reliable);
    const recEnabled = report.recommended_enabled !== undefined ? Boolean(report.recommended_enabled) : true;
    const warnings = Array.isArray(report.warnings) ? report.warnings : [];

    cb.checked = state.editor.haze3dEnabled;
    panel.classList.remove("is-reliable", "is-warning");

    if (reliable) {
      panel.classList.add("is-reliable");
      scorePill.className = "badge badge-success";
      scorePill.textContent = `Clear depth · ${(conf * 100).toFixed(0)}%`;
      statusNote.textContent = "On by default — clear ridge layering detected in this photo.";
    } else if (recEnabled) {
      panel.classList.add("is-warning");
      scorePill.className = "badge badge-warning";
      scorePill.textContent = `Moderate · ${(conf * 100).toFixed(0)}%`;
      statusNote.textContent = "On by default — turn off if the photo looks hazy, flat, or single-ridge.";
    } else {
      panel.classList.add("is-warning");
      scorePill.className = "badge badge-warning";
      scorePill.textContent = `Weak depth · ${(conf * 100).toFixed(0)}%`;
      statusNote.textContent = "Off by default because ridge separation looks weak. You can still turn it on.";
    }

    if (warnings.length) {
      warnBox.innerHTML = warnings.map((w) => `<div>&bull; ${escapeHtml(w)}</div>`).join("");
      warnBox.classList.remove("hidden");
    } else {
      warnBox.innerHTML = "";
      warnBox.classList.add("hidden");
    }
  }

  function updateTraceModeBanner() {
    const ed = state.editor;
    const banner = $("#trace-mode-banner");
    const pill = $("#trace-mode-pill");
    const text = $("#trace-mode-text");

    if (banner && pill && text) {
      const isManual = ed.traceMode === "manual";
      banner.classList.toggle("is-manual", isManual);
      banner.classList.toggle("is-auto", !isManual);
      pill.textContent = isManual ? "MANUAL" : "AUTO";
      if (isManual) {
        text.innerHTML =
          'Calculation mode: <strong>MANUAL</strong> &mdash; The whole skyline will be scored in Manual detail mode (finer peaks and small ridges weighted higher). Click "Reset to Auto" to switch back.';
      } else {
        text.innerHTML =
          "Calculation mode: <strong>AUTO</strong> &mdash; Using the detected skyline (standard weighting). Draw or edit any section to switch to Manual detail mode.";
      }
    }

    const cntBadge = $("#active-layers-badge");
    if (cntBadge) {
      const n = getActiveLayerCount();
      cntBadge.textContent = `${n} active layer${n === 1 ? "" : "s"}`;
    }

    const covEl = $("#editor-coverage-readout");
    if (covEl && ed.layers.length) {
      const mainPct = Math.round((100 * countValidCols(ed.layers[0].data)) / Math.max(1, ed.cols));
      const activeL = ed.layers[ed.activeSlot];
      const actPct = Math.round((100 * countValidCols(activeL.data)) / Math.max(1, ed.cols));
      covEl.textContent =
        ed.activeSlot === 0
          ? `Main horizon: ${mainPct}%`
          : `Main: ${mainPct}% · ${activeL.shortLabel}: ${actPct}%`;
    }
  }

  function moveSubLayer(fromSlot, toSlot) {
    const ed = state.editor;
    const maxSlot = ed.visibleSlotCount - 1;
    if (fromSlot < 1 || toSlot < 1 || fromSlot > maxSlot || toSlot > maxSlot || fromSlot === toSlot) {
      return;
    }
    const activeLayerRef = ed.layers[ed.activeSlot];
    const [moved] = ed.layers.splice(fromSlot, 1);
    ed.layers.splice(toSlot, 0, moved);
    ed.activeSlot = ed.layers.indexOf(activeLayerRef);
    ed.traceMode = "manual";
    ed.dirty = true;
    renderLayerControls();
    updateTraceModeBanner();
    drawEditorCanvas();
    drawPipCanvas();
  }

  function renderLayerControls() {
    const ed = state.editor;
    const container = $("#layer-controls-list");
    const addBtn = $("#add-ridge-layer-btn");
    if (!container) return;

    const visibleCount = ed.visibleSlotCount;
    const visibleLayers = ed.layers.slice(0, visibleCount);

    container.innerHTML = visibleLayers
      .map((L, slot) => {
        const pct = Math.round((100 * countValidCols(L.data)) / Math.max(1, ed.cols));
        const activeCls = ed.activeSlot === slot ? "is-active" : "";
        const hiddenCls = L.visible ? "" : "is-hidden-layer";
        const isLocked = slot === 0;
        const dragCls = isLocked ? "is-locked" : "is-draggable";
        const eyeLabel = L.visible ? "Hide" : "Show";
        const eyeCls = L.visible ? "" : "is-off";

        let depthTag = `${slot + 1}`;
        if (slot === 0) depthTag = "1 · Back (Skyline)";
        else if (slot === visibleCount - 1) depthTag = `${slot + 1} · Front`;

        const moveControls = isLocked
          ? ""
          : `<span class="layer-move-group">
               <button class="layer-move-btn" data-move-left="${slot}" type="button" title="Move farther back" ${slot <= 1 ? "disabled" : ""}>&#9664;</button>
               <button class="layer-move-btn" data-move-right="${slot}" type="button" title="Move closer to front" ${slot >= visibleCount - 1 ? "disabled" : ""}>&#9654;</button>
             </span>`;

        return `
          <div class="layer-chip ${activeCls} ${hiddenCls} ${dragCls}"
               data-layer-slot="${slot}"
               draggable="${isLocked ? "false" : "true"}">
            ${isLocked ? "" : '<span class="layer-drag-handle" title="Drag to change depth order">&#8942;&#8942;</span>'}
            <span class="layer-depth-tag">${depthTag}</span>
            <button class="layer-select-btn" data-select-slot="${slot}" type="button">
              <span class="layer-swatch" style="background:${L.hex}"></span>
              <span>${escapeHtml(L.label)}</span>
              <span class="layer-cov">${pct}%</span>
            </button>
            ${moveControls}
            <button class="layer-icon-btn ${eyeCls}" data-eye-slot="${slot}" type="button" title="${eyeLabel} layer on canvas">
              ${L.visible ? "&#128065;" : "Off"}
            </button>
            <button class="layer-icon-btn" data-clear-slot="${slot}" type="button" title="Clear this layer">
              Clear
            </button>
          </div>`;
      })
      .join("");

    container.querySelectorAll("[data-select-slot]").forEach((btn) => {
      btn.addEventListener("click", () => {
        ed.activeSlot = Number(btn.dataset.selectSlot);
        if (!ed.layers[ed.activeSlot].visible) {
          ed.layers[ed.activeSlot].visible = true;
        }
        renderLayerControls();
        updateTraceModeBanner();
        drawEditorCanvas();
        drawPipCanvas();
      });
    });

    container.querySelectorAll("[data-move-left]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const slot = Number(btn.dataset.moveLeft);
        moveSubLayer(slot, slot - 1);
      });
    });

    container.querySelectorAll("[data-move-right]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const slot = Number(btn.dataset.moveRight);
        moveSubLayer(slot, slot + 1);
      });
    });

    container.querySelectorAll("[data-eye-slot]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const slot = Number(btn.dataset.eyeSlot);
        ed.layers[slot].visible = !ed.layers[slot].visible;
        ed.traceMode = "manual";
        ed.dirty = true;
        renderLayerControls();
        updateTraceModeBanner();
        drawEditorCanvas();
        drawPipCanvas();
      });
    });

    container.querySelectorAll("[data-clear-slot]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const slot = Number(btn.dataset.clearSlot);
        pushUndoSnapshot(slot);
        ed.layers[slot].data.fill(NaN);
        ed.layers[slot].source = "manual";
        ed.traceMode = "manual";
        ed.dirty = true;
        renderLayerControls();
        updateTraceModeBanner();
        drawEditorCanvas();
        drawPipCanvas();
      });
    });

    // HTML5 drag-and-drop depth reordering for sub-ridge chips (slots >= 1)
    container.querySelectorAll(".layer-chip.is-draggable").forEach((chip) => {
      const slot = Number(chip.dataset.layerSlot);

      chip.addEventListener("dragstart", (e) => {
        ed.dragSlot = slot;
        chip.classList.add("is-dragging");
        if (e.dataTransfer) {
          e.dataTransfer.effectAllowed = "move";
          e.dataTransfer.setData("text/plain", String(slot));
        }
      });

      chip.addEventListener("dragend", () => {
        ed.dragSlot = null;
        container.querySelectorAll(".layer-chip").forEach((c) => c.classList.remove("is-dragging", "drag-over"));
      });

      chip.addEventListener("dragover", (e) => {
        if (ed.dragSlot === null || ed.dragSlot === slot) return;
        e.preventDefault();
        if (e.dataTransfer) e.dataTransfer.dropEffect = "move";
        chip.classList.add("drag-over");
      });

      chip.addEventListener("dragleave", () => {
        chip.classList.remove("drag-over");
      });

      chip.addEventListener("drop", (e) => {
        e.preventDefault();
        chip.classList.remove("drag-over");
        const fromSlot = ed.dragSlot;
        ed.dragSlot = null;
        if (fromSlot !== null && fromSlot >= 1 && slot >= 1 && fromSlot !== slot) {
          moveSubLayer(fromSlot, slot);
        }
      });
    });

    if (addBtn) {
      addBtn.disabled = ed.visibleSlotCount >= 5;
      addBtn.textContent =
        ed.visibleSlotCount >= 5 ? "All 5 layers shown" : `+ Add ridge layer (${ed.visibleSlotCount}/5)`;
    }
  }

  function pushUndoSnapshot(slot) {
    const ed = state.editor;
    const L = ed.layers[slot];
    if (!L) return;
    ed.undoStack.push({
      layerRef: L,
      data: new Float32Array(L.data),
      source: L.source,
      traceMode: ed.traceMode,
      dirty: ed.dirty,
    });
    if (ed.undoStack.length > MAX_UNDO) {
      ed.undoStack.shift();
    }
  }

  function editorUndo() {
    const ed = state.editor;
    if (!ed.undoStack.length) {
      showToast("Nothing to undo.", 1400);
      return;
    }
    const snap = ed.undoStack.pop();
    if (snap.layerRef) {
      snap.layerRef.data = snap.data;
      snap.layerRef.source = snap.source;
    }
    ed.traceMode = snap.traceMode;
    ed.dirty = snap.dirty;
    renderLayerControls();
    updateTraceModeBanner();
    drawEditorCanvas();
    drawPipCanvas();
  }

  function updateEditorToolButtons() {
    const ed = state.editor;
    const brushBtn = $("#ed-brush-btn");
    const eraserBtn = $("#ed-eraser-btn");
    const panBtn = $("#ed-pan-btn");
    if (brushBtn) {
      const isBrush = ed.tool === "brush" && !ed.panMode;
      brushBtn.classList.toggle("is-active", isBrush);
      brushBtn.setAttribute("aria-pressed", String(isBrush));
    }
    if (eraserBtn) {
      const isErase = ed.tool === "eraser" && !ed.panMode;
      eraserBtn.classList.toggle("is-active", isErase);
      eraserBtn.setAttribute("aria-pressed", String(isErase));
    }
    if (panBtn) {
      panBtn.classList.toggle("is-active", ed.panMode);
      panBtn.setAttribute("aria-pressed", String(ed.panMode));
    }
    updateCanvasCursor();
  }

  function getEffectiveScale() {
    return state.editor.baseScale * state.editor.zoom;
  }

  function updateCanvasCursor() {
    const canvas = $("#manual-canvas");
    if (!canvas) return;
    const ed = state.editor;
    const isPan = ed.panMode || ed.spaceDown;
    canvas.classList.toggle("is-dragging", ed.draggingPan);
    canvas.classList.toggle("is-panning", isPan && !ed.draggingPan);
    canvas.classList.toggle("is-erasing", !isPan && ed.tool === "eraser");
  }

  function updateZoomReadout() {
    const lbl = $("#ed-zoom-label");
    if (lbl) lbl.textContent = `${Math.round(state.editor.zoom * 100)}%`;
  }

  function resizeEditorViewport(resetFit = false) {
    const viewport = $("#canvas-viewport");
    const canvas = $("#manual-canvas");
    const ed = state.editor;
    const img = ed.img;
    if (!viewport || !canvas || !img || !img.naturalWidth || !img.naturalHeight) return;

    const rect = viewport.getBoundingClientRect();
    const viewW = Math.max(320, Math.round(rect.width));
    const viewH = Math.max(320, Math.round(rect.height));
    const dpr = window.devicePixelRatio || 1;

    let centerImgX = img.naturalWidth / 2;
    let centerImgY = img.naturalHeight / 2;
    if (!resetFit && ed.viewW > 0 && ed.viewH > 0) {
      const oldS = getEffectiveScale();
      centerImgX = (ed.viewW / 2 - ed.offsetX) / oldS;
      centerImgY = (ed.viewH / 2 - ed.offsetY) / oldS;
    }

    canvas.width = Math.round(viewW * dpr);
    canvas.height = Math.round(viewH * dpr);
    ed.viewW = viewW;
    ed.viewH = viewH;
    ed.baseScale = Math.min((viewW * 0.98) / img.naturalWidth, (viewH * 0.98) / img.naturalHeight);

    if (resetFit) {
      ed.zoom = 1.0;
      const s = getEffectiveScale();
      ed.offsetX = (viewW - img.naturalWidth * s) / 2;
      ed.offsetY = (viewH - img.naturalHeight * s) / 2;
    } else {
      const s = getEffectiveScale();
      ed.offsetX = viewW / 2 - centerImgX * s;
      ed.offsetY = viewH / 2 - centerImgY * s;
    }

    updateZoomReadout();
    drawEditorCanvas();
  }

  function zoomEditorAt(factor, anchorVx, anchorVy) {
    const ed = state.editor;
    if (!ed.img) return;
    const oldS = getEffectiveScale();
    const newZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, ed.zoom * factor));
    if (Math.abs(newZoom - ed.zoom) < 1e-4) return;

    const imgX = (anchorVx - ed.offsetX) / oldS;
    const imgY = (anchorVy - ed.offsetY) / oldS;
    ed.zoom = newZoom;
    const newS = getEffectiveScale();
    ed.offsetX = anchorVx - imgX * newS;
    ed.offsetY = anchorVy - imgY * newS;

    updateZoomReadout();
    drawEditorCanvas();
  }

  function screenToImagePx(clientX, clientY) {
    const canvas = $("#manual-canvas");
    const ed = state.editor;
    if (!canvas || !ed.img) return null;
    const rect = canvas.getBoundingClientRect();
    const vx = clientX - rect.left;
    const vy = clientY - rect.top;
    const s = getEffectiveScale();
    const ix = (vx - ed.offsetX) / s;
    const iy = (vy - ed.offsetY) / s;

    const marginImg = 12 / Math.max(1e-6, s);
    if (
      ix < -marginImg ||
      ix > ed.img.naturalWidth - 1 + marginImg ||
      iy < -marginImg ||
      iy > ed.img.naturalHeight - 1 + marginImg
    ) {
      return null;
    }
    return [
      Math.max(0, Math.min(ed.img.naturalWidth - 1, ix)),
      Math.max(0, Math.min(ed.img.naturalHeight - 1, iy)),
    ];
  }

  function applyBrushStroke(ptA, ptB) {
    const ed = state.editor;
    const img = ed.img;
    const L = ed.layers[ed.activeSlot];
    if (!img || !L) return;

    const w = Math.max(1, img.naturalWidth - 1);
    const h = Math.max(1, img.naturalHeight);
    const cols = ed.cols;

    const cA = Math.round((ptA[0] / w) * (cols - 1));
    const cB = Math.round((ptB[0] / w) * (cols - 1));
    const yNormA = Math.max(0, Math.min(1, 1.0 - ptA[1] / h));
    const yNormB = Math.max(0, Math.min(1, 1.0 - ptB[1] / h));

    const cMin = Math.max(0, Math.min(cA, cB));
    const cMax = Math.min(cols - 1, Math.max(cA, cB));

    if (ed.tool === "eraser") {
      const pad = Math.max(3, Math.round(6 / Math.max(0.8, ed.zoom)));
      const lo = Math.max(0, cMin - pad);
      const hi = Math.min(cols - 1, cMax + pad);
      for (let c = lo; c <= hi; c++) {
        L.data[c] = NaN;
      }
    } else {
      if (cA === cB) {
        L.data[cMin] = yNormB;
      } else {
        for (let c = cMin; c <= cMax; c++) {
          const t = (c - cA) / (cB - cA);
          L.data[c] = Math.max(0, Math.min(1, yNormA + t * (yNormB - yNormA)));
        }
      }
    }

    L.source = "manual";
    ed.traceMode = "manual";
    ed.dirty = true;
    updateTraceModeBanner();
    drawEditorCanvas();
    drawPipCanvas();
  }

  function drawEditorCanvas() {
    const canvas = $("#manual-canvas");
    const ed = state.editor;
    if (!canvas || !ed.img || ed.viewW <= 0 || ed.viewH <= 0) return;

    const dpr = window.devicePixelRatio || 1;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, ed.viewW, ed.viewH);

    const s = getEffectiveScale();
    const imgW = ed.img.naturalWidth * s;
    const imgH = ed.img.naturalHeight * s;

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(ed.img, ed.offsetX, ed.offsetY, imgW, imgH);

    ctx.strokeStyle = "rgba(155, 166, 181, 0.25)";
    ctx.lineWidth = 1;
    ctx.strokeRect(ed.offsetX + 0.5, ed.offsetY + 0.5, imgW, imgH);

    // Draw in back-to-front order with active slot on top
    const drawSlots = ed.layers
      .map((L, slot) => ({ L, slot }))
      .filter(({ L }) => L.visible)
      .sort((a, b) => (a.slot === ed.activeSlot ? 1 : b.slot === ed.activeSlot ? -1 : a.slot - b.slot));

    const cols = ed.cols;
    const xStep = imgW / Math.max(1, cols - 1);

    drawSlots.forEach(({ L, slot }) => {
      const isAct = slot === ed.activeSlot;
      const arr = L.data;
      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.globalAlpha = isAct ? 1.0 : 0.78;

      const strokePolyline = (strokeStyle, lineWidth) => {
        ctx.strokeStyle = strokeStyle;
        ctx.lineWidth = lineWidth;
        let inRun = false;
        ctx.beginPath();
        for (let c = 0; c < cols; c++) {
          const v = arr[c];
          if (Number.isFinite(v)) {
            const vx = ed.offsetX + c * xStep;
            const vy = ed.offsetY + (1.0 - v) * imgH;
            if (!inRun) {
              ctx.moveTo(vx, vy);
              inRun = true;
            } else {
              ctx.lineTo(vx, vy);
            }
          } else {
            inRun = false;
          }
        }
        ctx.stroke();
      };

      strokePolyline("rgba(10, 14, 20, 0.9)", isAct ? 5.2 : 4.0);
      strokePolyline(L.hex, isAct ? 2.8 : 2.0);
      ctx.restore();
    });
  }

  function enterStep2Editor() {
    if (!state.project) return;
    renderPhotoBadges();
    renderHaze3dPanel(state.project.haze_3d);
    renderLayerControls();
    updateEditorToolButtons();
    updateTraceModeBanner();

    const ed = state.editor;
    if (ed.img && ed.img.dataset.src === state.project.photo_url && ed.img.complete) {
      resizeEditorViewport(false);
      return;
    }
    const img = new Image();
    img.dataset.src = state.project.photo_url;
    img.onload = () => {
      ed.img = img;
      resizeEditorViewport(true);
    };
    img.src = state.project.photo_url;
  }

  async function resetEditorToAuto() {
    if (!state.project) return;
    const btn = $("#ed-reset-auto-btn");
    btn.disabled = true;
    try {
      const resp = await fetch(`/api/projects/${encodeURIComponent(state.project.project_id)}/skyline/reset-auto`, {
        method: "POST",
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Reset failed");
      state.project.mode = "auto";
      state.project.trace_mode = "auto";
      state.project.haze_3d = data.haze_3d;
      state.project.ridges = data.ridges;
      state.project.skyline_stats = data.skyline_stats;
      initEditorLayersFromPayload(data.ridges, data.haze_3d);
      drawEditorCanvas();
      showToast("Switched back to the auto-detected skyline.");
    } catch (err) {
      showToast(`Reset error: ${err.message}`, 3500);
    } finally {
      btn.disabled = false;
    }
  }

  async function saveRidgesIfNeededAndContinue() {
    if (!state.project) return;
    const ed = state.editor;
    const mainValid = countValidCols(ed.layers[0].data);
    if (mainValid < Math.max(8, Math.floor(ed.cols * 0.02))) {
      showToast("The Red main horizon line needs at least a short valid section before continuing.", 3200);
      return;
    }

    const contBtn = $("#skyline-continue-btn");
    if (ed.dirty) {
      contBtn.disabled = true;
      contBtn.textContent = "Saving ridges...";
      try {
        // Send layers in exact back-to-front depth order
        const layersPayload = ed.layers.map((L, slot) => ({
          index: slot,
          source: L.source,
          visible: L.visible,
          color_hex: L.hex,
          label: L.label,
          y_norm: Array.from(L.data, (v) => (Number.isFinite(v) ? Number(v.toFixed(4)) : null)),
        }));
        const resp = await fetch(`/api/projects/${encodeURIComponent(state.project.project_id)}/skyline/ridges`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            layers: layersPayload,
            trace_mode: ed.traceMode,
            haze_3d_enabled: ed.haze3dEnabled,
          }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "Could not save ridge layers");
        state.project.mode = data.trace_mode;
        state.project.trace_mode = data.trace_mode;
        state.project.active_layers = data.active_layers;
        state.project.haze_3d = data.haze_3d;
        state.project.skyline_stats = data.skyline_stats;
        ed.dirty = false;
      } catch (err) {
        showToast(`Save error: ${err.message}`, 3500);
        contBtn.disabled = false;
        contBtn.innerHTML = "Continue to Vantage &rarr;";
        return;
      } finally {
        contBtn.disabled = false;
        contBtn.innerHTML = "Continue to Vantage &rarr;";
      }
    }

    unlockStep(3);
    goToStep(3);
  }

  // =========================================================================
  // STEP 3: CAMERA VANTAGE
  // =========================================================================
  function closeAllInfoPopovers() {
    $$(".info-tip-wrap.is-open").forEach((wrap) => {
      wrap.classList.remove("is-open");
      const btn = wrap.querySelector(".info-icon-btn");
      if (btn) btn.setAttribute("aria-expanded", "false");
    });
  }

  function renderStep3Vantage() {
    $$("#vantage-cards-grid .vantage-choice-card").forEach((card) => {
      card.classList.toggle("active", state.vantage.chosen && card.dataset.vantage === state.vantage.value);
    });
    $$("#lake-filter-grid .lake-opt-card").forEach((btn) => {
      const isAct = btn.dataset.lakeFilter === state.lakeFilter;
      btn.classList.toggle("active", isAct);
      btn.setAttribute("aria-pressed", String(isAct));
    });
    const nextBtn = $("#step3-continue-btn");
    const summary = $("#step3-selection-summary");
    if (state.vantage.chosen && state.vantage.value) {
      nextBtn.disabled = false;
      const vLbl = VANTAGE_SHORT_LABELS[state.vantage.value] || state.vantage.value;
      const lakeSuffix =
        state.lakeFilter !== "off" ? ` · Lake: ${LAKE_SHORT_LABELS[state.lakeFilter] || state.lakeFilter}` : "";
      summary.textContent = `Selected: ${vLbl}${lakeSuffix}`;
    } else {
      nextBtn.disabled = true;
      summary.textContent = "Pick a vantage option or Any / Skip";
    }
  }

  // =========================================================================
  // STEP 4: SEARCH AREA (MULTI-SELECT ON ALL 5 CATEGORIES + CUSTOM BOX)
  // =========================================================================
  function createTileLayer() {
    return L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution: "&copy; OpenStreetMap contributors",
    });
  }

  function makeSquareRegion(lat, lon, sizeKm) {
    const halfM = (sizeKm * 1000) / 2;
    const dLat = halfM / METERS_PER_DEG_LAT;
    const cosLat = Math.max(0.05, Math.cos((lat * Math.PI) / 180));
    const dLon = halfM / (METERS_PER_DEG_LAT * cosLat);
    return {
      name: `Custom Box (${lat.toFixed(3)}, ${lon.toFixed(3)} · ${sizeKm}×${sizeKm} km)`,
      lat_min: Math.max(-89.0, lat - dLat),
      lat_max: Math.min(89.0, lat + dLat),
      lon_min: Math.max(-179.9, lon - dLon),
      lon_max: Math.min(179.9, lon + dLon),
      subtitle: `${sizeKm}×${sizeKm} km custom box`,
      polygon_geojson: null,
    };
  }

  function catalogItemToRegion(item) {
    return {
      name: `${item.name} (${item.region})`,
      lat_min: item.lat_min,
      lat_max: item.lat_max,
      lon_min: item.lon_min,
      lon_max: item.lon_max,
      subtitle: item.region,
      polygon_geojson: null,
    };
  }

  function countryItemToRegion(item) {
    return {
      name: item.name,
      lat_min: item.lat_min,
      lat_max: item.lat_max,
      lon_min: item.lon_min,
      lon_max: item.lon_max,
      subtitle: item.country || item.region || "",
      polygon_geojson: null,
    };
  }

  function setAccordionOpen(accordionId, isOpen) {
    const acc = $(`#${accordionId}`);
    if (!acc) return;
    const toggle = acc.querySelector(".accordion-toggle-btn");
    const body = acc.querySelector(".accordion-body");
    acc.classList.toggle("is-open", isOpen);
    if (toggle) toggle.setAttribute("aria-expanded", String(isOpen));
    if (body) body.classList.toggle("hidden", !isOpen);
  }

  function renderFeaturePreview(featureKey) {
    const box = $("#feature-preview-card");
    if (!box) return;
    const info = FEATURE_INFO[featureKey] || FEATURE_INFO.any;
    box.innerHTML = `
      <div class="feature-preview-svg">${info.svg}</div>
      <div>
        <div class="feature-preview-title">${escapeHtml(info.title)}</div>
        <div class="feature-preview-desc">${escapeHtml(info.desc)}</div>
      </div>
    `;
  }

  function toggleMultiCategoryValue(categoryKey, val) {
    const cat = state.catalogFilters[categoryKey];
    if (!cat) return;
    if (val === "any") {
      cat.mode = "any";
      cat.values.clear();
    } else {
      if (cat.mode !== "selected") {
        cat.mode = "selected";
        cat.values.clear();
      }
      if (cat.values.has(val)) {
        cat.values.delete(val);
        if (cat.values.size === 0) cat.mode = null;
      } else {
        cat.values.add(val);
      }
    }
    renderCatalogFilterUI();
    renderCatalogMatches();
  }

  function formatCategoryStatusLabel(cat) {
    if (!cat || cat.mode === null) return "";
    if (cat.mode === "any") return "Any / Skip";
    if (cat.values.size === 1) {
      const only = Array.from(cat.values)[0];
      return String(only).replace(/_/g, " ");
    }
    return `${cat.values.size} selected`;
  }

  function getMissingCatalogFilters() {
    const cf = state.catalogFilters;
    const keys = ["continent", "climate", "elevation_class", "relief_type", "features"];
    return keys.filter((k) => cf[k].mode === null);
  }

  function setFilterPillState(elId, isChosen, labelText) {
    const el = $(elId);
    if (!el) return;
    el.classList.toggle("is-done", isChosen);
    el.classList.toggle("is-pending", !isChosen);
    el.textContent = isChosen ? labelText : "Not set";
  }

  function syncMultiButtons(selector, cat) {
    $$(selector).forEach((b) => {
      const v = b.dataset.value;
      if (v === "any") {
        b.classList.toggle("active", cat.mode === "any");
      } else {
        b.classList.toggle("active", cat.mode === "selected" && cat.values.has(v));
      }
    });
  }

  function renderCatalogFilterUI() {
    const cf = state.catalogFilters;

    syncMultiButtons("#cat-continent-pills .filter-pill", cf.continent);
    setFilterPillState("#status-filter-continent", cf.continent.mode !== null, formatCategoryStatusLabel(cf.continent));

    syncMultiButtons("#cat-climate-cards .visual-opt-card", cf.climate);
    setFilterPillState("#status-filter-climate", cf.climate.mode !== null, formatCategoryStatusLabel(cf.climate));

    syncMultiButtons("#cat-elevation-cards .visual-opt-card", cf.elevation_class);
    setFilterPillState(
      "#status-filter-elevation_class",
      cf.elevation_class.mode !== null,
      formatCategoryStatusLabel(cf.elevation_class)
    );

    syncMultiButtons("#cat-relief-cards .visual-opt-card", cf.relief_type);
    setFilterPillState("#status-filter-relief_type", cf.relief_type.mode !== null, formatCategoryStatusLabel(cf.relief_type));

    syncMultiButtons("#cat-features-pills .filter-pill", cf.features);
    setFilterPillState("#status-filter-features", cf.features.mode !== null, formatCategoryStatusLabel(cf.features));

    const statusBar = $("#catalog-filter-status");
    const missing = getMissingCatalogFilters();
    if (statusBar) {
      if (missing.length === 0) {
        statusBar.className = "filter-status-bar is-complete";
        statusBar.innerHTML = `<span><strong>Filters ready.</strong> Pick one or more ranges or countries below to continue.</span>`;
      } else {
        const names = missing.map((k) => FILTER_LABELS[k]).join(", ");
        statusBar.className = "filter-status-bar is-pending";
        statusBar.innerHTML = `<span>Pick at least one option (or <em>Any / Skip</em>) for: <strong>${escapeHtml(names)}</strong></span>`;
      }
    }
  }

  function getActiveExifRangeExclusions() {
    const act = state.project?.exif_report?.actionable || {};
    const excludedMap = new Map();
    const notes = [];

    if (state.exifTriage.usePolarNight && act.polar_night && (act.polar_night.excluded_ranges || []).length) {
      act.polar_night.excluded_ranges.forEach((r) => excludedMap.set(r.name, r.reason));
      notes.push(
        `Polar night (${act.polar_night.date_iso}): hid ${act.polar_night.excluded_ranges
          .map((r) => `${r.name} [${r.max_sun_elev_deg.toFixed(1)}°]`)
          .join(", ")}`
      );
    }

    if (state.exifTriage.useTimezone && act.timezone && (act.timezone.excluded_ranges || []).length) {
      act.timezone.excluded_ranges.forEach((r) => {
        if (!excludedMap.has(r.name)) excludedMap.set(r.name, r.reason);
      });
      notes.push(
        `Timezone UTC${act.timezone.offset_str} (${Math.round(
          act.timezone.lon_center - act.timezone.lon_half_band_deg
        )}°..${Math.round(act.timezone.lon_center + act.timezone.lon_half_band_deg)}° lon)`
      );
    }

    return { excludedMap, notes };
  }

  function matchesCatalogFilters(item, cf, q, excludedMap) {
    if (cf.continent.mode === "selected" && cf.continent.values.size > 0) {
      const aliasesLow = (item.aliases || []).map((a) => a.toLowerCase());
      const ok = Array.from(cf.continent.values).some(
        (val) => item.continent === val || aliasesLow.includes(val.replace("_", " "))
      );
      if (!ok) return false;
    }

    if (cf.climate.mode === "selected" && cf.climate.values.size > 0) {
      const itemClims = new Set((item.climate || []).map((c) => String(c).toLowerCase()));
      const ok = Array.from(cf.climate.values).some((val) => itemClims.has(val));
      if (!ok) return false;
    }

    if (cf.elevation_class.mode === "selected" && cf.elevation_class.values.size > 0) {
      if (!cf.elevation_class.values.has(String(item.elevation_class || "").toLowerCase())) return false;
    }

    if (cf.relief_type.mode === "selected" && cf.relief_type.values.size > 0) {
      const rt = String(item.relief_type || "").toLowerCase();
      if (rt) {
        if (!cf.relief_type.values.has(rt)) return false;
      } else {
        const legacy = new Set((item.relief || []).map((r) => String(r).toLowerCase()));
        const ok = Array.from(cf.relief_type.values).some((val) => legacy.has(val));
        if (!ok) return false;
      }
    }

    // Strict AND for Notable Features: every selected tag must be present
    if (cf.features.mode === "selected" && cf.features.values.size > 0) {
      const itemFeats = new Set((item.features || []).map((f) => String(f).toLowerCase()));
      const ok = Array.from(cf.features.values).every((val) => itemFeats.has(val));
      if (!ok) return false;
    }

    if (q) {
      const hay = [
        item.name,
        item.code || "",
        item.country || "",
        item.region || "",
        item.continent || "",
        ...(item.countries || []),
        ...(item.aliases || []),
        ...(item.features || []).map((f) => f.replace("_", " ")),
        String(item.relief_type || "").replace("_", " "),
      ]
        .join(" ")
        .toLowerCase();
      if (!hay.includes(q)) return false;
    }
    if (excludedMap && excludedMap.has(item.name)) return false;
    return true;
  }

  function renderCatalogMatches() {
    const cf = state.catalogFilters;
    const { excludedMap, notes } = getActiveExifRangeExclusions();
    const q = cf.searchText.trim().toLowerCase();

    const matching = state.catalog.filter((item) => matchesCatalogFilters(item, cf, q, excludedMap));
    const matchingCountries = state.countries.filter((item) => matchesCatalogFilters(item, cf, q, null));

    const exifBar = $("#funnel-exif-bar");
    if (exifBar) {
      if (notes.length) {
        exifBar.innerHTML = `
          <div class="exif-funnel-bar-text">
            <strong>EXIF filter active</strong>
            <span class="exif-funnel-bar-sub">${escapeHtml(notes.join(" · "))}</span>
          </div>
          <button id="funnel-clear-exif-btn" class="btn btn-secondary btn-sm" type="button">
            Turn off EXIF filter
          </button>
        `;
        exifBar.classList.remove("hidden");
        $("#funnel-clear-exif-btn").addEventListener("click", () => {
          state.exifTriage.usePolarNight = false;
          state.exifTriage.useTimezone = false;
          renderExifTriage();
          renderCatalogMatches();
          showToast("EXIF range filters turned off.");
        });
      } else {
        exifBar.classList.add("hidden");
        exifBar.innerHTML = "";
      }
    }

    const prevSelected = cf.selectedIds;
    cf.matchingIds = matching.map((m) => m.id);
    const nextSelected = new Set();
    cf.matchingIds.forEach((id) => {
      if (prevSelected.has(id)) nextSelected.add(id);
    });

    const prevCountries = cf.selectedCountryIds;
    cf.matchingCountryIds = matchingCountries.map((c) => c.id);
    const nextSelectedCountries = new Set();
    cf.matchingCountryIds.forEach((id) => {
      if (prevCountries.has(id)) nextSelectedCountries.add(id);
    });

    if (nextSelected.size === 0 && nextSelectedCountries.size === 0 && matching.length > 0 && matching.length <= 12) {
      cf.matchingIds.forEach((id) => nextSelected.add(id));
    }
    cf.selectedIds = nextSelected;
    cf.selectedCountryIds = nextSelectedCountries;

    $("#funnel-match-count").textContent = `Mountain Ranges (${matching.length} / ${state.catalog.length})`;
    const countryCountEl = $("#funnel-country-count");
    if (countryCountEl) {
      countryCountEl.textContent = `Countries & Regions (${matchingCountries.length} / ${state.countries.length})`;
    }

    if (q && matching.length === 0 && matchingCountries.length > 0) {
      setAccordionOpen("accordion-countries", true);
    }

    const listEl = $("#funnel-range-list");
    if (!matching.length) {
      listEl.innerHTML = `<div class="empty-hint">No mountain ranges match these filters. Try Countries &amp; Regions below, adjust a filter, or clear the search box.</div>`;
    } else {
      listEl.innerHTML = matching
        .map((m) => {
          const checked = cf.selectedIds.has(m.id) ? "checked" : "";
          const metaLine = [
            m.region,
            m.elevation_class ? `${m.elevation_class} elev` : "",
            m.relief_type ? m.relief_type.replace("_", " ") : "",
          ]
            .filter(Boolean)
            .join(" · ");
          return `
            <label class="funnel-range-row">
              <span class="funnel-range-left">
                <input type="checkbox" data-range-id="${m.id}" ${checked} />
                <span>
                  <div class="sug-name">${escapeHtml(m.name)}</div>
                  <div class="sug-meta">${escapeHtml(metaLine)}</div>
                </span>
              </span>
              <span class="sug-area">${formatArea(m.area_km2)}</span>
            </label>`;
        })
        .join("");

      listEl.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
        cb.addEventListener("change", () => {
          const id = Number(cb.dataset.rangeId);
          if (cb.checked) cf.selectedIds.add(id);
          else cf.selectedIds.delete(id);
          renderFunnelMap();
          updateFunnelTotals();
        });
      });
    }

    const countryListEl = $("#funnel-country-list");
    if (countryListEl) {
      if (!matchingCountries.length) {
        countryListEl.innerHTML = `<div class="empty-hint">No countries or regions match these filters.</div>`;
      } else {
        countryListEl.innerHTML = matchingCountries
          .map((c) => {
            const checked = cf.selectedCountryIds.has(c.id) ? "checked" : "";
            const kindTag = c.is_whole_country
              ? `<span class="country-kind-tag">Whole country</span>`
              : `<span class="country-kind-tag is-subregion">Sub-region</span>`;
            const tileTxt = `~${c.est_tiles} tile${c.est_tiles === 1 ? "" : "s"}`;
            const dlTxt = `~${c.est_download_mb} MB`;
            const overlapTxt = !c.is_whole_country && c.overlap_km > 0 ? `${c.overlap_km} km overlap` : "";
            const metaLine = [tileTxt, dlTxt, overlapTxt].filter(Boolean).join(" · ");
            return `
              <label class="funnel-range-row">
                <span class="funnel-range-left">
                  <input type="checkbox" data-country-id="${c.id}" ${checked} />
                  <span>
                    <div class="sug-name">${escapeHtml(c.name)}${kindTag}</div>
                    <div class="sug-meta">${escapeHtml(metaLine)}</div>
                  </span>
                </span>
                <span class="sug-area">${formatArea(c.area_km2)}</span>
              </label>`;
          })
          .join("");

        countryListEl.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
          cb.addEventListener("change", () => {
            const id = Number(cb.dataset.countryId);
            if (cb.checked) cf.selectedCountryIds.add(id);
            else cf.selectedCountryIds.delete(id);
            renderFunnelMap();
            updateFunnelTotals();
          });
        });
      }
    }

    renderFunnelMap();
    updateFunnelTotals();
  }

  function getFunnelSelectedRegions() {
    const cf = state.catalogFilters;
    const rangeRegs = state.catalog.filter((c) => cf.selectedIds.has(c.id)).map(catalogItemToRegion);
    const countryRegs = state.countries.filter((c) => cf.selectedCountryIds.has(c.id)).map(countryItemToRegion);
    return [...rangeRegs, ...countryRegs];
  }

  function renderFunnelMap() {
    const cf = state.catalogFilters;
    if (!cf.map || !cf.layerGroup) return;
    cf.layerGroup.clearLayers();

    const selectedRanges = state.catalog.filter((c) => cf.selectedIds.has(c.id));
    const selectedCountries = state.countries.filter((c) => cf.selectedCountryIds.has(c.id));
    if (!selectedRanges.length && !selectedCountries.length) return;

    const boundsList = [];
    selectedRanges.forEach((m) => {
      const b = [
        [m.lat_min, m.lon_min],
        [m.lat_max, m.lon_max],
      ];
      const rect = L.rectangle(b, {
        color: "#58a6ff",
        weight: 1.8,
        fillColor: "#3b82f6",
        fillOpacity: 0.2,
      })
        .bindTooltip(`${m.name} (${m.region})`)
        .addTo(cf.layerGroup);
      boundsList.push(rect.getBounds());
    });

    selectedCountries.forEach((c) => {
      const b = [
        [c.lat_min, c.lon_min],
        [c.lat_max, c.lon_max],
      ];
      const rect = L.rectangle(b, {
        color: "#3fb950",
        weight: 1.8,
        dashArray: c.is_whole_country ? null : "6 4",
        fillColor: "#2ea043",
        fillOpacity: 0.16,
      })
        .bindTooltip(`${c.name} (~${c.est_tiles} tiles, ~${c.est_download_mb} MB)`)
        .addTo(cf.layerGroup);
      boundsList.push(rect.getBounds());
    });

    let union = boundsList[0];
    for (let i = 1; i < boundsList.length; i++) union = union.extend(boundsList[i]);
    cf.map.fitBounds(union, { padding: [22, 22], maxZoom: 7 });
  }

  function getCurrentFovCountForEstimate() {
    const raw = getEffectiveFovs();
    if (!raw) return 6;
    const count = raw.split(",").filter(Boolean).length;
    return count > 0 ? count : 6;
  }

  async function updateFunnelTotals() {
    const cf = state.catalogFilters;
    const regions = getFunnelSelectedRegions();
    const bar = $("#funnel-total-bar");
    const warnEl = $("#funnel-area-warning");

    if (!regions.length) {
      bar.innerHTML = `<span>0 areas selected</span><span>0 km²</span>`;
      warnEl.classList.add("hidden");
      updateStep4Footer();
      return;
    }

    const nRanges = cf.selectedIds.size;
    const nCountries = cf.selectedCountryIds.size;
    const selParts = [];
    if (nRanges) selParts.push(`<strong>${nRanges}</strong> range${nRanges === 1 ? "" : "s"}`);
    if (nCountries) selParts.push(`<strong>${nCountries}</strong> countr${nCountries === 1 ? "y" : "ies"}/region${nCountries === 1 ? "" : "s"}`);
    const selLabel = selParts.join(" + ");

    const rawRangeArea = state.catalog
      .filter((c) => cf.selectedIds.has(c.id))
      .reduce((acc, c) => acc + c.area_km2, 0);
    const rawCountryArea = state.countries
      .filter((c) => cf.selectedCountryIds.has(c.id))
      .reduce((acc, c) => acc + c.area_km2, 0);
    const rawArea = rawRangeArea + rawCountryArea;

    bar.innerHTML = `<span>${selLabel} selected</span><span>Area: <strong>${formatArea(rawArea)}</strong></span>`;

    try {
      const resp = await fetch("/api/area/estimate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          regions,
          num_fovs: getCurrentFovCountForEstimate(),
          vantage: state.vantage.value || "any",
          lake_filter: state.lakeFilter || "off",
        }),
      });
      if (resp.ok) {
        const est = await resp.json();
        bar.innerHTML = `<span>${selLabel} · Coarse grid ${est.coarse_step_m.toLocaleString("en-US")} m</span><span>Area: <strong>${formatArea(est.total_area_km2)}</strong> (${est.est_duration_label})</span>`;
        if (est.warning) {
          warnEl.textContent = est.warning;
          warnEl.classList.remove("hidden");
        } else {
          warnEl.classList.add("hidden");
        }
      }
    } catch {
      // ignore transient estimate failure
    }

    updateStep4Footer();
  }

  function initStep4Maps() {
    if (typeof L === "undefined") {
      showToast("Map library failed to load.");
      return;
    }

    if (!state.catalogFilters.map) {
      state.catalogFilters.map = L.map("map-funnel-preview").setView([30, 12], 2);
      createTileLayer().addTo(state.catalogFilters.map);
      state.catalogFilters.layerGroup = L.layerGroup().addTo(state.catalogFilters.map);
      renderFunnelMap();
    }

    if (!state.mapPicker.map) {
      const mp = state.mapPicker;
      mp.map = L.map("map-picker").setView([mp.lat, mp.lon], 9);
      createTileLayer().addTo(mp.map);

      mp.marker = L.marker([mp.lat, mp.lon], { draggable: true }).addTo(mp.map);
      mp.marker.on("drag", (e) => {
        const ll = e.target.getLatLng();
        mp.lat = ll.lat;
        mp.lon = ll.lng;
        mp.confirmed = true;
        updateMapSquareGraphic(false);
      });
      mp.marker.on("dragend", () => requestMapAreaEstimate());

      mp.map.on("click", (e) => {
        mp.lat = e.latlng.lat;
        mp.lon = e.latlng.lng;
        mp.confirmed = true;
        mp.marker.setLatLng(e.latlng);
        updateMapSquareGraphic(true);
      });

      updateMapSquareGraphic(false);
    }
  }

  function refreshStep4ActiveMap() {
    setTimeout(() => {
      if (state.areaTab === "catalog" && state.catalogFilters.map) {
        state.catalogFilters.map.invalidateSize();
        renderFunnelMap();
      } else if (state.areaTab === "map" && state.mapPicker.map) {
        state.mapPicker.map.invalidateSize();
        if (state.mapPicker.rect) {
          state.mapPicker.map.fitBounds(state.mapPicker.rect.getBounds(), { padding: [36, 36], maxZoom: 12 });
        }
      }
    }, 100);
  }

  function updateMapSquareGraphic(fitView = false) {
    const mp = state.mapPicker;
    const reg = makeSquareRegion(mp.lat, mp.lon, mp.sizeKm);
    const bounds = [
      [reg.lat_min, reg.lon_min],
      [reg.lat_max, reg.lon_max],
    ];

    if (mp.map) {
      if (mp.rect) {
        mp.rect.setBounds(bounds);
      } else {
        mp.rect = L.rectangle(bounds, {
          color: "#58a6ff",
          weight: 2,
          fillColor: "#3b82f6",
          fillOpacity: 0.16,
        }).addTo(mp.map);
      }
      if (fitView) {
        mp.map.fitBounds(bounds, { padding: [36, 36], maxZoom: 12 });
      }
    }

    const areaKm2 = mp.sizeKm * mp.sizeKm;
    const gridStep = areaKm2 <= 35000 ? 500 : areaKm2 <= 55000 ? 750 : areaKm2 <= 100000 ? 1000 : 1250;

    $("#map-size-value").innerHTML = `${mp.sizeKm} &times; ${mp.sizeKm} km`;
    $("#metric-center").textContent = `${mp.lat.toFixed(4)}, ${mp.lon.toFixed(4)}`;
    $("#metric-dim").innerHTML = `${mp.sizeKm} &times; ${mp.sizeKm} km`;
    $("#metric-area").textContent = formatArea(areaKm2);
    $("#metric-grid").textContent = `${gridStep.toLocaleString("en-US")} m`;

    const statusEl = $("#map-box-status");
    if (statusEl) {
      statusEl.classList.toggle("is-confirmed", mp.confirmed);
      statusEl.textContent = mp.confirmed
        ? `Search box set (${mp.sizeKm}×${mp.sizeKm} km).`
        : "Click the map, drag the pin, or adjust size to place your search box.";
    }

    clearTimeout(mp.estimateTimer);
    mp.estimateTimer = setTimeout(() => requestMapAreaEstimate(), 180);
    updateStep4Footer();
  }

  async function requestMapAreaEstimate() {
    const mp = state.mapPicker;
    const reg = makeSquareRegion(mp.lat, mp.lon, mp.sizeKm);
    try {
      const resp = await fetch("/api/area/estimate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          regions: [reg],
          num_fovs: getCurrentFovCountForEstimate(),
          vantage: state.vantage.value || "any",
          lake_filter: state.lakeFilter || "off",
        }),
      });
      if (!resp.ok) return;
      const est = await resp.json();
      $("#metric-area").textContent = formatArea(est.total_area_km2);
      $("#metric-grid").textContent = `${est.coarse_step_m.toLocaleString("en-US")} m`;
      $("#metric-eta").textContent = est.est_duration_label;

      const warnEl = $("#map-area-warning");
      if (est.warning) {
        warnEl.textContent = est.warning;
        warnEl.classList.remove("hidden");
      } else {
        warnEl.classList.add("hidden");
      }
    } catch {
      // ignore
    }
  }

  async function runMapNominatimJump() {
    const q = $("#map-place-input").value.trim();
    if (q.length < 2) {
      showToast("Type at least 2 characters to search.");
      return;
    }

    const btn = $("#nominatim-search-btn");
    const wrap = $("#nominatim-results-wrap");
    const listEl = $("#nominatim-results");
    wrap.classList.remove("hidden");
    listEl.innerHTML = `<div class="empty-hint">Searching for "${escapeHtml(q)}"...</div>`;
    btn.disabled = true;

    try {
      const resp = await fetch(`/api/nominatim?q=${encodeURIComponent(q)}`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Place search failed");

      const hits = data.results || [];
      if (!hits.length) {
        listEl.innerHTML = `<div class="empty-hint">No places found for "${escapeHtml(q)}".</div>`;
        return;
      }

      listEl.innerHTML = hits
        .map(
          (item, i) => `
          <button class="suggestion-item" data-nom-idx="${i}" type="button">
            <div>
              <div class="sug-name">${escapeHtml(item.short_name)}</div>
              <div class="sug-meta">${escapeHtml(item.display_name)}</div>
            </div>
            <span class="sug-area">${formatArea(item.area_km2)}</span>
          </button>`
        )
        .join("");

      listEl.querySelectorAll(".suggestion-item").forEach((el) => {
        el.addEventListener("click", () => {
          const item = hits[Number(el.dataset.nomIdx)];
          if (!item) return;
          const cLat = 0.5 * (item.lat_min + item.lat_max);
          const cLon = 0.5 * (item.lon_min + item.lon_max);
          state.mapPicker.lat = cLat;
          state.mapPicker.lon = cLon;
          state.mapPicker.confirmed = true;
          if (state.mapPicker.marker) state.mapPicker.marker.setLatLng([cLat, cLon]);
          updateMapSquareGraphic(true);
          wrap.classList.add("hidden");
        });
      });
    } catch (err) {
      listEl.innerHTML = `<div class="empty-hint">Search error: ${escapeHtml(err.message)}</div>`;
    } finally {
      btn.disabled = false;
    }
  }

  function getActiveRegions() {
    if (state.areaTab === "map") {
      if (!state.mapPicker.confirmed) return [];
      return [makeSquareRegion(state.mapPicker.lat, state.mapPicker.lon, state.mapPicker.sizeKm)];
    }
    return getFunnelSelectedRegions();
  }

  function updateStep4Footer() {
    const summary = $("#step4-selection-summary");
    const contBtn = $("#step4-continue-btn");
    if (!summary || !contBtn) return;

    if (state.areaTab === "catalog") {
      const missing = getMissingCatalogFilters();
      const regions = getFunnelSelectedRegions();
      if (missing.length > 0) {
        contBtn.disabled = true;
        summary.textContent = `Still needed: ${missing.map((k) => FILTER_LABELS[k]).join(", ")}`;
        return;
      }
      if (!regions.length) {
        contBtn.disabled = true;
        summary.textContent = "Pick at least one mountain range or country/region";
        return;
      }
      contBtn.disabled = false;
      const nR = state.catalogFilters.selectedIds.size;
      const nC = state.catalogFilters.selectedCountryIds.size;
      if (regions.length === 1) {
        summary.textContent = `Selected: ${regions[0].name}`;
      } else if (nR > 0 && nC > 0) {
        summary.textContent = `Selected: ${nR} range${nR === 1 ? "" : "s"} + ${nC} countr${nC === 1 ? "y" : "ies"}/region${nC === 1 ? "" : "s"}`;
      } else if (nC > 0) {
        summary.textContent = `Selected: ${nC} countries/regions`;
      } else {
        summary.textContent = `Selected: ${nR} mountain ranges`;
      }
      return;
    }

    if (!state.mapPicker.confirmed) {
      contBtn.disabled = true;
      summary.textContent = "Click the map or drag the pin to place a search box";
      return;
    }
    contBtn.disabled = false;
    summary.textContent = `Custom Box: ${state.mapPicker.sizeKm}×${state.mapPicker.sizeKm} km at ${state.mapPicker.lat.toFixed(
      3
    )}, ${state.mapPicker.lon.toFixed(3)}`;
  }

  async function loadCatalog() {
    try {
      const [catResp, countryResp] = await Promise.all([fetch("/api/catalog"), fetch("/api/countries")]);
      if (catResp.ok) {
        const data = await catResp.json();
        state.catalog = data.ranges || [];
        const badge = $("#catalog-total-badge");
        if (badge) badge.textContent = String(state.catalog.length);
      }
      if (countryResp.ok) {
        const cData = await countryResp.json();
        state.countries = cData.countries || [];
        const cBadge = $("#country-total-badge");
        if (cBadge) cBadge.textContent = String(state.countries.length);
      }
      renderCatalogMatches();
    } catch {
      showToast("Could not load catalog data.");
    }
  }

  // =========================================================================
  // STEP 5: FIELD OF VIEW & COMPASS DIRECTION
  // =========================================================================
  async function loadFovPresets() {
    try {
      const resp = await fetch("/api/fov-presets");
      if (!resp.ok) return;
      const data = await resp.json();
      state.fovPresets = data.presets || [];
      renderFovPresetsGrid();
    } catch {
      state.fovPresets = [
        { id: "ultrawide", label: "Wide / Action", range_label: "70°–115°", min_deg: 70, max_deg: 115, fovs: "70,78,86,95,105,115", equiv_mm: "14–22mm eq.", desc: "Action cams and 0.5x phone lenses. Wide view where distant peaks look small." },
        { id: "standard", label: "Standard / Phone 1x", range_label: "45°–75°", min_deg: 45, max_deg: 75, fovs: "45,50,55,60,65,70,75", equiv_mm: "24–40mm eq.", desc: "Normal phone camera or standard lens. Natural perspective, similar to your own eyes." },
        { id: "telephoto_mid", label: "Light Zoom / Crop", range_label: "25°–50°", min_deg: 25, max_deg: 50, fovs: "25,28,31,35,40,45,50", equiv_mm: "40–80mm eq.", desc: "2x–3x phone zoom or a lightly cropped photo. Distant ridges look a bit larger." },
        { id: "telephoto", label: "Telephoto", range_label: "20°–42°", min_deg: 20, max_deg: 42, fovs: "20,23,26,29,33,37,42", equiv_mm: "50–100mm eq.", desc: "Dedicated zoom lens or 3x–4x telephoto. Distant ridges look tall and closer together." },
        { id: "heavy_tele", label: "Heavy Telephoto", range_label: "10°–26°", min_deg: 10, max_deg: 26, fovs: "10,12,14,16,18,20,23,26", equiv_mm: "85–200mm+ eq.", desc: "Long zoom (>5x) or tight crop. Peaks fill most of the frame with very little foreground." },
      ];
      renderFovPresetsGrid();
    }
  }

  function renderFovPresetsGrid() {
    const grid = $("#fov-presets-grid");
    if (!grid) return;

    const cards = state.fovPresets.map(
      (p) => `
      <button class="fov-preset-card" data-fov-preset="${escapeHtml(p.id)}" type="button">
        <div class="fov-cone-svg">${buildVisionConeSvg(p.min_deg, p.max_deg, false)}</div>
        <div class="fov-card-head">
          <span class="fov-card-title">${escapeHtml(p.label)}</span>
          <span class="fov-card-range">${escapeHtml(p.range_label)}</span>
        </div>
        <div class="fov-card-equiv">${escapeHtml(p.equiv_mm)} &middot; steps: ${escapeHtml(p.fovs)}&deg;</div>
        <div class="fov-card-desc">${escapeHtml(p.desc)}</div>
      </button>`
    );

    cards.push(`
      <button class="fov-preset-card" data-fov-preset="custom" type="button">
        <div class="fov-cone-svg">${buildVisionConeSvg(30, 60, true)}</div>
        <div class="fov-card-head">
          <span class="fov-card-title">Custom FOV List</span>
          <span class="fov-card-range">Manual</span>
        </div>
        <div class="fov-card-equiv">Exact degrees</div>
        <div class="fov-card-desc">Type your own list of horizontal angles (e.g. 26,30,34,38) if you know the lens specs.</div>
      </button>
    `);

    grid.innerHTML = cards.join("");

    grid.querySelectorAll(".fov-preset-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.fovPreset;
        state.camera.fovMode = mode;
        state.camera.fovChosen = true;
        renderStep5FovAzimuth();
        if (mode === "custom") {
          const inp = $("#custom-fov-input");
          if (inp) inp.focus();
        }
      });
    });
  }

  function validateCustomFovString(raw) {
    const parts = String(raw || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    if (!parts.length) return null;
    const nums = [];
    for (const p of parts) {
      const v = Number(p);
      if (!Number.isFinite(v) || v <= 1 || v >= 170) return null;
      nums.push(String(v));
    }
    return nums.join(",");
  }

  function getEffectiveFovs() {
    const mode = state.camera.fovMode;
    if (!mode) return "";
    if (mode === "exif") {
      const f = state.project?.exif_report?.actionable?.fov;
      return f?.fovs_str || "";
    }
    if (mode === "broad_safe") {
      return BROAD_SAFE_FOVS;
    }
    if (mode === "custom") {
      return validateCustomFovString($("#custom-fov-input").value) || "";
    }
    const preset = state.fovPresets.find((p) => p.id === mode);
    return preset ? preset.fovs : "";
  }

  function getEffectiveFovDisplayLabel() {
    const mode = state.camera.fovMode;
    if (!mode) return "Not set";
    if (mode === "exif") {
      const f = state.project?.exif_report?.actionable?.fov;
      return f ? `EXIF (~${f.hfov_deg.toFixed(1)}°, ${f.fovs_str}°)` : "EXIF";
    }
    if (mode === "broad_safe") {
      return "Broad Safe (25°–75°)";
    }
    if (mode === "custom") {
      const v = validateCustomFovString($("#custom-fov-input").value);
      return v ? `Custom (${v}°)` : "Custom (enter valid list)";
    }
    const preset = state.fovPresets.find((p) => p.id === mode);
    return preset ? `${preset.label} (${preset.range_label})` : mode;
  }

  function getEffectiveAzimuthRange() {
    if (state.camera.compassMode === "full") {
      return { aziMin: 0, aziMax: 360, label: "Full 360°" };
    }
    if (state.camera.compassMode === "narrow" || state.camera.compassMode === "exif_compass") {
      const center = Number(state.camera.compassDeg);
      const margin = Number(state.camera.compassMargin);
      const aziMin = Math.round(((center - margin + 360) % 360) * 10) / 10;
      const aziMax = Math.round(((center + margin) % 360) * 10) / 10;
      const dirName = COMPASS_LABELS[center] || `${bearingToShortCardinal(center)} (${formatDegShort(center)}°)`;
      return { aziMin, aziMax, label: `${dirName} (${formatDegShort(aziMin)}° → ${formatDegShort(aziMax)}°)` };
    }
    return { aziMin: 0, aziMax: 360, label: "Not set" };
  }

  function renderStep5FovAzimuth() {
    const p = state.project;
    const act = p?.exif_report?.actionable || {};
    const fovSig = act.fov;
    const compassSig = act.compass;
    const hasReliableExifFov = Boolean(fovSig && !fovSig.possible_crop && state.exifTriage.useFov);

    // 1. Option #1 EXIF Card
    const exifCard = $("#fov-exif-card");
    const exifPill = $("#fov-exif-state-pill");
    const exifTitle = $("#fov-exif-title");
    const exifDesc = $("#fov-exif-desc");
    const exifActions = $("#fov-exif-actions");

    exifCard.classList.remove("is-reliable", "is-suspect", "is-disabled", "active");
    if (fovSig && !fovSig.possible_crop) {
      exifCard.classList.add("is-reliable");
      exifCard.setAttribute("aria-disabled", "false");
      if (state.camera.fovMode === "exif") exifCard.classList.add("active");
      exifPill.className = "badge badge-success";
      exifPill.textContent = "EXIF Found";
      const camStr = [fovSig.camera, fovSig.lens_label].filter(Boolean).join(" · ");
      exifTitle.textContent = `${camStr || "Camera EXIF"} — ${Math.round(fovSig.f35_mm)}mm eq. (~${fovSig.hfov_deg.toFixed(1)}° FOV)`;
      exifDesc.textContent = `Tests horizontal angles: ${fovSig.fovs_str}° (${fovSig.source}).`;
      exifActions.classList.add("hidden");
    } else if (fovSig && fovSig.possible_crop) {
      exifCard.classList.add("is-suspect");
      exifCard.setAttribute("aria-disabled", "false");
      if (state.camera.fovMode === "exif") exifCard.classList.add("active");
      exifPill.className = "badge badge-warning";
      exifPill.textContent = "Possible Crop";
      const camStr = [fovSig.camera, fovSig.lens_label].filter(Boolean).join(" · ");
      exifTitle.textContent = `${camStr || "Camera EXIF"} — ${Math.round(fovSig.f35_mm)}mm eq. (~${fovSig.hfov_deg.toFixed(1)}° FOV) may be too wide`;
      exifDesc.textContent =
        fovSig.warning || "This photo looks cropped or resized, so the EXIF lens angle may not match the frame.";
      exifActions.classList.remove("hidden");
    } else {
      exifCard.classList.add("is-disabled");
      exifCard.setAttribute("aria-disabled", "true");
      exifPill.className = "badge";
      exifPill.textContent = "No EXIF FOV";
      exifTitle.textContent = "No focal length in this photo";
      exifDesc.textContent = "Pick a preset below, or use the Broad Safe Range if you aren't sure.";
      exifActions.classList.add("hidden");
    }

    // 2. Elongated 7th Opt-In Broad Safe Range tile (shown when no reliable EXIF FOV, never preselected)
    const broadCard = $("#fov-broad-safe-card");
    const aspectHint = $("#fov-aspect-hint");
    if (broadCard) {
      const showBroad = !hasReliableExifFov;
      broadCard.classList.toggle("hidden", !showBroad);
      broadCard.classList.toggle("active", state.camera.fovMode === "broad_safe");

      if (aspectHint && p) {
        const aspect = Number(p.aspect_ratio || 1.5);
        if (aspect < 0.95) {
          aspectHint.textContent =
            "Portrait photo detected — the horizontal field of view is usually narrower than a standard landscape shot.";
          aspectHint.classList.remove("hidden");
        } else if (aspect > 2.1) {
          aspectHint.textContent = `Wide banner crop detected (${aspect.toFixed(1)}:1) — cropped frames often have a narrower horizontal angle than a standard full frame.`;
          aspectHint.classList.remove("hidden");
        } else {
          aspectHint.textContent = "";
          aspectHint.classList.add("hidden");
        }
      }
    }

    // Highlight active FOV preset card
    $$("#fov-presets-grid .fov-preset-card").forEach((card) => {
      card.classList.toggle("active", state.camera.fovMode === card.dataset.fovPreset);
    });
    $("#custom-fov-wrap").classList.toggle("hidden", state.camera.fovMode !== "custom");

    const fovsValid = Boolean(getEffectiveFovs());
    setFilterPillState("#status-fov-choice", state.camera.fovChosen && fovsValid, getEffectiveFovDisplayLabel());

    // 3. Azimuth Section (including Opt-in Red Warning EXIF Compass Card when present)
    const exifAziCard = $("#azi-exif-card");
    if (exifAziCard) {
      if (compassSig) {
        exifAziCard.classList.remove("hidden");
        exifAziCard.classList.toggle("active", state.camera.compassMode === "exif_compass");
        const bText = `${formatDegShort(compassSig.bearing_deg)}° ${compassSig.cardinal || bearingToShortCardinal(compassSig.bearing_deg)} (±45°)`;
        const titleEl = $("#azi-exif-title");
        const pillEl = $("#azi-exif-bearing-pill");
        if (titleEl) titleEl.textContent = `Use EXIF Compass Direction (${formatDegShort(compassSig.bearing_deg)}° ${compassSig.cardinal || ""})`;
        if (pillEl) pillEl.textContent = bText;
      } else {
        exifAziCard.classList.add("hidden");
        exifAziCard.classList.remove("active");
      }
    }

    const isSectorActive = state.camera.compassMode === "narrow" || state.camera.compassMode === "exif_compass";
    $("#azi-full-card").classList.toggle("active", state.camera.compassMode === "full");
    $("#azi-narrow-card").classList.toggle("active", state.camera.compassMode === "narrow");
    $("#compass-picker-wrap").classList.toggle("hidden", !isSectorActive);

    const degInput = $("#compass-deg-input");
    if (degInput && document.activeElement !== degInput) {
      degInput.value = String(Math.round(state.camera.compassDeg));
    }
    $("#compass-margin-select").value = String(state.camera.compassMargin);

    const nearestRose = (Math.round((((state.camera.compassDeg % 360) + 360) % 360) / 45) * 45) % 360;
    $$("#compass-rose .compass-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.deg) === nearestRose);
    });

    const aziObj = getEffectiveAzimuthRange();
    setFilterPillState("#status-azi-choice", state.camera.aziChosen && state.camera.compassMode !== null, aziObj.label);
    updateCompassPreviewText();

    // Gate Step 5 -> Step 6 button
    const contBtn = $("#step5-continue-btn");
    const summaryEl = $("#step5-selection-summary");
    const ready = state.camera.fovChosen && fovsValid && state.camera.aziChosen && state.camera.compassMode !== null;
    contBtn.disabled = !ready;
    if (ready) {
      summaryEl.textContent = `FOV: ${getEffectiveFovDisplayLabel()} · Direction: ${aziObj.label}`;
    } else if (!state.camera.fovChosen || !fovsValid) {
      summaryEl.textContent = "Pick a field of view and direction to continue";
    } else {
      summaryEl.textContent = "Pick Full 360° or a compass direction to continue";
    }
  }

  function updateCompassPreviewText() {
    const center = Number(state.camera.compassDeg);
    const margin = Number(state.camera.compassMargin);
    const aziMin = Math.round(((center - margin + 360) % 360) * 10) / 10;
    const aziMax = Math.round(((center + margin) % 360) * 10) / 10;
    const dirName = COMPASS_LABELS[center] || `${formatDegShort(center)}° (${bearingToShortCardinal(center)})`;
    const shortTag =
      { 0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW" }[center] ||
      bearingToShortCardinal(center);
    $("#compass-center-readout").innerHTML = `${shortTag}<br/><small>${formatDegShort(center)}&deg;</small>`;
    $("#compass-range-preview").textContent = `Search sector: ${formatDegShort(aziMin)}° → ${formatDegShort(
      aziMax
    )}° (centered on ${dirName})`;
  }

  // =========================================================================
  // STEP 6: SCAN & RESULTS
  // =========================================================================
  function buildCurrentScanParamsPreview() {
    const regions = getActiveRegions();
    const areaLabel = regions.length === 1 ? regions[0].name : `${regions.length} areas`;
    const vantageKey = state.vantage.value || "any";
    const lakeKey = state.lakeFilter || "off";
    const azi = getEffectiveAzimuthRange();
    return {
      area_label: areaLabel,
      vantage: vantageKey,
      vantage_label: VANTAGE_SHORT_LABELS[vantageKey] || "Any",
      lake_filter: lakeKey,
      lake_filter_label: LAKE_SHORT_LABELS[lakeKey] || "Off",
      cache_gb: state.settings.cacheGb,
      fovs: getEffectiveFovs(),
      azi_label: azi.label,
      haze_3d_enabled: state.editor.haze3dEnabled,
      trace_mode: state.editor.traceMode,
      active_layers: getActiveLayerCount(),
    };
  }

  function renderScanParamsBar(params) {
    const bar = $("#scan-params-bar");
    if (!bar) return;
    if (!params) {
      bar.classList.add("hidden");
      bar.innerHTML = "";
      return;
    }
    const vantageKey = params.vantage || "any";
    const vantageLabel = params.vantage_label || VANTAGE_SHORT_LABELS[vantageKey] || "Any";
    const lakeKey = params.lake_filter || "off";
    const lakeLabel = LAKE_SHORT_LABELS[lakeKey] || params.lake_filter_label || "Off";
    const aziLabel = params.azi_label || "Full 360°";
    const hazeOn = params.haze_3d_enabled !== false;
    const isManual = params.trace_mode === "manual";
    const nLayers = Number(params.active_layers || 1);
    const modeLabel = isManual
      ? `MANUAL (${nLayers} layer${nLayers === 1 ? "" : "s"})`
      : `AUTO (${nLayers} layer${nLayers === 1 ? "" : "s"})`;

    bar.innerHTML = `
      <span class="scan-param-item"><strong>Area:</strong> <span class="scan-param-val">${escapeHtml(params.area_label || "—")}</span></span>
      <span class="scan-param-item"><strong>Vantage:</strong> <span class="scan-param-val ${vantageKey !== "any" ? "is-filtered" : ""}">${escapeHtml(vantageLabel)}</span></span>
      <span class="scan-param-item"><strong>Lake:</strong> <span class="scan-param-val ${lakeKey !== "off" ? "is-filtered" : ""}">${escapeHtml(lakeLabel)}</span></span>
      <span class="scan-param-item"><strong>FOV:</strong> <span class="scan-param-val">${escapeHtml(params.fovs || "—")}&deg;</span></span>
      <span class="scan-param-item"><strong>Direction:</strong> <span class="scan-param-val ${aziLabel !== "Full 360°" ? "is-filtered" : ""}">${escapeHtml(aziLabel)}</span></span>
      <span class="scan-param-item"><strong>3D Haze:</strong> <span class="scan-param-val ${hazeOn ? "is-filtered" : ""}">${hazeOn ? "ON" : "OFF"}</span></span>
      <span class="scan-param-item"><strong>Mode:</strong> <span class="scan-param-mode-pill ${isManual ? "is-manual" : "is-auto"}">${escapeHtml(modeLabel)}</span></span>
    `;
    bar.classList.remove("hidden");
  }

  function renderStep6PreScan() {
    const snap = state.scan.lastSnapshot;
    const isRunning = snap && ["queued", "running"].includes(snap.status);
    const isCompleted = snap && snap.status === "completed";

    if (!isRunning && !isCompleted) {
      renderScanParamsBar(buildCurrentScanParamsPreview());
      $("#scan-launch-card").classList.remove("hidden");
      $("#scan-progress-card").classList.add("hidden");
      $("#results-dashboard").classList.add("hidden");
      $("#step6-desc").textContent = "Check your settings below and click Start Scan.";
    }
  }

  function stopScanStreams() {
    if (state.scan.eventSource) {
      state.scan.eventSource.close();
      state.scan.eventSource = null;
    }
    if (state.scan.pollTimer) {
      clearInterval(state.scan.pollTimer);
      state.scan.pollTimer = null;
    }
  }

  async function startScan() {
    if (!state.project) {
      showToast("Upload a photo first.");
      return;
    }
    const regions = getActiveRegions();
    if (!regions.length) {
      showToast("Pick a search area first.");
      return;
    }
    const fovs = getEffectiveFovs();
    if (!fovs) {
      showToast("Pick a field of view first.");
      return;
    }

    const azi = getEffectiveAzimuthRange();
    const vantage = state.vantage.value || "any";
    const lakeFilter = state.lakeFilter || "off";
    const cacheGb = state.settings.cacheGb || 4;
    const btn = $("#start-scan-btn");
    btn.disabled = true;

    try {
      const resp = await fetch("/api/scans", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          project_id: state.project.project_id,
          regions,
          fovs,
          azi_min: azi.aziMin,
          azi_max: azi.aziMax,
          vantage,
          lake_filter: lakeFilter,
          cache_gb: cacheGb,
          haze_3d_enabled: state.editor.haze3dEnabled,
          trace_mode: state.editor.traceMode,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Could not start scan");

      stopScanStreams();
      state.scan.scanId = data.scan_id;
      state.scan.lastSnapshot = { status: "queued" };
      state.scan.lastParams = data.scan_params || buildCurrentScanParamsPreview();
      state.scan.selectedRank = 1;

      renderScanParamsBar(state.scan.lastParams);
      $("#scan-launch-card").classList.add("hidden");
      $("#scan-progress-card").classList.remove("hidden");
      $("#results-dashboard").classList.add("hidden");
      $("#cancel-scan-btn").classList.remove("hidden");
      $("#cancel-scan-btn").disabled = false;
      $("#cancel-scan-btn").textContent = "Cancel Scan";
      $("#retry-after-cancel-btn").classList.add("hidden");
      $("#step6-desc").textContent = "Matching your skyline against Copernicus 30 m elevation data...";

      subscribeToScan(data.scan_id);
    } catch (err) {
      showToast(`Error: ${err.message}`, 4000);
    } finally {
      btn.disabled = false;
    }
  }

  function subscribeToScan(scanId) {
    stopScanStreams();
    if (typeof EventSource !== "undefined") {
      const es = new EventSource(`/api/scans/${encodeURIComponent(scanId)}/events`);
      state.scan.eventSource = es;

      es.onmessage = (evt) => {
        try {
          const snap = JSON.parse(evt.data);
          renderScanProgress(snap);
          if (["completed", "cancelled", "failed"].includes(snap.status)) stopScanStreams();
        } catch {
          // ignore
        }
      };

      es.onerror = () => {
        if (state.scan.eventSource) {
          state.scan.eventSource.close();
          state.scan.eventSource = null;
        }
        startScanPolling(scanId);
      };
    } else {
      startScanPolling(scanId);
    }
  }

  function startScanPolling(scanId) {
    if (state.scan.pollTimer) clearInterval(state.scan.pollTimer);
    const tick = async () => {
      try {
        const resp = await fetch(`/api/scans/${encodeURIComponent(scanId)}`);
        if (!resp.ok) return;
        const snap = await resp.json();
        renderScanProgress(snap);
        if (["completed", "cancelled", "failed"].includes(snap.status)) stopScanStreams();
      } catch {
        // ignore
      }
    };
    tick();
    state.scan.pollTimer = setInterval(tick, 900);
  }

  function renderScanProgress(snap) {
    state.scan.lastSnapshot = snap;
    if (snap.scan_params && Object.keys(snap.scan_params).length > 0) {
      state.scan.lastParams = snap.scan_params;
      renderScanParamsBar(snap.scan_params);
    }

    for (let r = 1; r <= 3; r++) {
      const chip = $(`#round-chip-${r}`);
      chip.classList.remove("active", "done");
      if (snap.status === "completed" || snap.round > r) chip.classList.add("done");
      else if (snap.round === r) chip.classList.add("active");
    }

    $("#progress-round-label").textContent = snap.round_label || "Starting scan...";
    $("#progress-status-msg").textContent = snap.status_message || "";
    $("#progress-pct-label").textContent = `${Math.round(snap.overall_percent || 0)}%`;
    $("#progress-bar-fill").style.width = `${Math.min(100, Math.max(0, snap.overall_percent || 0))}%`;

    const unit = snap.round === 1 ? "chunks" : "candidates";
    $("#progress-counter").textContent = snap.round_total > 0 ? `${snap.round_current} / ${snap.round_total} ${unit}` : "";
    $("#progress-region").textContent = snap.current_region || "";

    $("#scan-elapsed").textContent = formatDuration(snap.elapsed_seconds);
    $("#scan-eta").textContent =
      snap.status === "completed"
        ? "Done"
        : snap.status === "cancelled" || snap.status === "failed"
        ? "—"
        : formatDuration(snap.eta_seconds);
    $("#scan-best-ncc").textContent =
      snap.best_ncc !== null && snap.best_ncc !== undefined ? snap.best_ncc.toFixed(4) : "—";

    const statusLabels = {
      queued: "Queued",
      running: "Running",
      completed: "Done",
      cancelled: "Cancelled",
      failed: "Failed",
    };
    $("#scan-state-badge").textContent = statusLabels[snap.status] || snap.status;

    if (snap.status === "completed") {
      $("#scan-progress-card").classList.add("hidden");
      $("#scan-launch-card").classList.add("hidden");
      renderResultsDashboard(snap);
    } else if (snap.status === "cancelled" || snap.status === "failed") {
      $("#cancel-scan-btn").classList.add("hidden");
      $("#retry-after-cancel-btn").classList.remove("hidden");
      if (snap.error) $("#progress-status-msg").textContent = `Error: ${snap.error}`;
    }
  }

  async function cancelActiveScan() {
    const scanId = state.scan.scanId;
    if (!scanId) return;
    const btn = $("#cancel-scan-btn");
    btn.disabled = true;
    btn.textContent = "Cancelling...";
    try {
      await fetch(`/api/scans/${encodeURIComponent(scanId)}/cancel`, { method: "POST" });
      showToast("Cancelling scan...");
    } catch {
      btn.disabled = false;
      btn.textContent = "Cancel Scan";
    }
  }

  function renderResultsDashboard(snap) {
    $("#results-dashboard").classList.remove("hidden");
    if (snap.scan_params && Object.keys(snap.scan_params).length > 0) {
      renderScanParamsBar(snap.scan_params);
    } else if (state.scan.lastParams) {
      renderScanParamsBar(state.scan.lastParams);
    }
    $("#step6-desc").textContent = `Done in ${formatDuration(snap.elapsed_seconds)}. Compare the Top #1 overlay and open PeakFinder to confirm.`;

    const conf = snap.confidence || {
      level: "LOW",
      label: "LOW / AMBIGUOUS",
      top1: 0,
      gap: 0,
      tip: "No strong matches found.",
    };
    const banner = $("#confidence-banner");
    banner.className = `confidence-banner level-${conf.level}`;
    const zTxt = conf.z_score !== null && conf.z_score !== undefined ? ` · Z: ${conf.z_score.toFixed(2)}` : "";
    banner.innerHTML = `
      <div>
        <div class="conf-title-row">
          <span class="conf-pill">${escapeHtml(conf.label)}</span>
          <span class="conf-metrics">Top #1: ${Number(conf.top1 || 0).toFixed(4)} · Lead over #2: +${Number(conf.gap || 0).toFixed(4)}${zTxt}</span>
        </div>
        <div class="conf-tip">${escapeHtml(conf.tip)}</div>
      </div>
    `;

    const plotImg = $("#top1-plot-img");
    const plotEmpty = $("#top1-plot-empty");
    if (snap.plot_url) {
      plotImg.src = snap.plot_url;
      plotImg.classList.remove("hidden");
      plotEmpty.classList.add("hidden");
    } else {
      plotImg.classList.add("hidden");
      plotEmpty.classList.remove("hidden");
    }

    const results = snap.results || [];
    const listEl = $("#match-cards-list");
    if (!results.length) {
      listEl.innerHTML = `<div class="card empty-hint">No matches found in this area. Try widening the search area, choosing a broader FOV range, or checking the skyline line.</div>`;
    } else {
      listEl.innerHTML = results
        .map((m) => {
          const nccCls = m.ncc >= 0.88 ? "ncc-high" : m.ncc >= 0.75 ? "ncc-med" : "ncc-low";
          const rollStr = `${m.roll >= 0 ? "+" : ""}${m.roll.toFixed(1)}°`;
          const coordText = `${m.lat.toFixed(5)}, ${m.lon.toFixed(5)}`;
          return `
            <div class="match-card rank-${m.rank} ${m.rank === 1 ? "active" : ""}" data-rank="${m.rank}" tabindex="0">
              <div class="match-rank">#${m.rank}</div>
              <div>
                <div class="match-main-top">
                  <span class="match-region">${escapeHtml(m.region)}</span>
                  <span class="ncc-badge ${nccCls}">Score ${m.ncc.toFixed(4)}</span>
                </div>
                <div class="match-specs">
                  <button class="copy-coords-btn" data-copy="${coordText}" type="button" title="Copy Lat, Lon">
                    ${coordText} · Copy
                  </button>
                  <span>Elev <strong>${Math.round(m.elev)} m</strong></span>
                  <span>Bearing <strong>${m.azi.toFixed(1)}&deg;</strong></span>
                  <span>FOV <strong>${m.fov.toFixed(0)}&deg;</strong></span>
                  <span>Tilt <strong>${rollStr}</strong></span>
                </div>
              </div>
              <div class="match-actions">
                <a class="btn btn-primary btn-sm" href="${escapeHtml(m.peakfinder_url)}" target="_blank" rel="noopener noreferrer">
                  PeakFinder
                </a>
                <a class="btn btn-secondary btn-sm" href="${escapeHtml(m.google_maps_url)}" target="_blank" rel="noopener noreferrer">
                  Google Maps
                </a>
              </div>
            </div>`;
        })
        .join("");

      listEl.querySelectorAll(".match-card").forEach((card) => {
        card.addEventListener("click", (e) => {
          if (e.target.closest("a") || e.target.closest(".copy-coords-btn")) return;
          focusResultMatch(Number(card.dataset.rank), results);
        });
      });

      listEl.querySelectorAll(".copy-coords-btn").forEach((btn) => {
        btn.addEventListener("click", async (e) => {
          e.stopPropagation();
          const txt = btn.dataset.copy;
          try {
            await navigator.clipboard.writeText(txt);
            const orig = btn.textContent;
            btn.textContent = "Copied";
            setTimeout(() => (btn.textContent = orig), 1400);
          } catch {
            showToast(`Coordinates: ${txt}`);
          }
        });
      });
    }

    renderResultsMap(results);
    refreshStorageSummary();
  }

  function buildFovConeLatLngs(lat, lon, aziDeg, fovDeg, radiusKm = 18) {
    const pts = [[lat, lon]];
    const halfFov = Math.max(8, Math.min(85, fovDeg / 2));
    const steps = 24;
    const latRad = (lat * Math.PI) / 180;
    const rMeters = radiusKm * 1000;
    for (let i = 0; i <= steps; i++) {
      const bearingDeg = aziDeg - halfFov + (i / steps) * (2 * halfFov);
      const bRad = (bearingDeg * Math.PI) / 180;
      const dLat = (rMeters * Math.cos(bRad)) / METERS_PER_DEG_LAT;
      const dLon = (rMeters * Math.sin(bRad)) / (METERS_PER_DEG_LAT * Math.max(0.05, Math.cos(latRad)));
      pts.push([lat + dLat, lon + dLon]);
    }
    pts.push([lat, lon]);
    return pts;
  }

  function renderResultsMap(results) {
    if (typeof L === "undefined") return;
    if (!state.scan.resultsMap) {
      state.scan.resultsMap = L.map("map-results").setView([46.5, 11.0], 7);
      createTileLayer().addTo(state.scan.resultsMap);
      state.scan.resultsLayer = L.layerGroup().addTo(state.scan.resultsMap);
      state.scan.coneLayer = L.layerGroup().addTo(state.scan.resultsMap);
    }

    setTimeout(() => {
      state.scan.resultsMap.invalidateSize();
      if (results.length) focusResultMatch(1, results, true);
    }, 100);
  }

  function focusResultMatch(rank, results, fitAllFirst = false) {
    state.scan.selectedRank = rank;
    $("#active-match-pill").textContent = `#${rank} Active`;

    $$(".match-card").forEach((c) => {
      c.classList.toggle("active", Number(c.dataset.rank) === rank);
    });

    const map = state.scan.resultsMap;
    if (!map || !results.length) return;

    state.scan.resultsLayer.clearLayers();
    state.scan.coneLayer.clearLayers();

    const active = results.find((m) => m.rank === rank) || results[0];
    const conePts = buildFovConeLatLngs(active.lat, active.lon, active.azi, active.fov, 18);
    const cone = L.polygon(conePts, {
      color: "#58a6ff",
      weight: 2,
      fillColor: "#3b82f6",
      fillOpacity: 0.22,
    }).addTo(state.scan.coneLayer);

    results.forEach((m) => {
      const isAct = m.rank === active.rank;
      const icon = L.divIcon({
        className: "",
        html: `<div class="rank-pin ${isAct ? "active" : ""}">${m.rank}</div>`,
        iconSize: [28, 28],
        iconAnchor: [14, 14],
      });
      const marker = L.marker([m.lat, m.lon], { icon, zIndexOffset: isAct ? 500 : 100 })
        .bindTooltip(`#${m.rank} · ${m.region} (Score ${m.ncc.toFixed(4)})`)
        .addTo(state.scan.resultsLayer);
      marker.on("click", () => focusResultMatch(m.rank, results, false));
    });

    if (fitAllFirst && results.length > 1) {
      const grpBounds = L.latLngBounds(results.map((m) => [m.lat, m.lon])).extend(cone.getBounds());
      map.fitBounds(grpBounds, { padding: [34, 34], maxZoom: 11 });
    } else {
      map.fitBounds(cone.getBounds(), { padding: [36, 36], maxZoom: 11 });
    }
  }

  async function refreshStorageSummary() {
    const noteEl = $("#cleanup-storage-note");
    if (!noteEl) return;
    try {
      const resp = await fetch("/api/runs");
      if (!resp.ok) return;
      const data = await resp.json();
      const activeLimitGb = state.settings.cacheGb || data.dem_cache_max_gb || 4;
      noteEl.innerHTML = `Saved runs: <strong>${data.total_runs}</strong> (${data.total_runs_mb.toFixed(
        1
      )} MB) · Elevation cache: ${data.dem_cache_files} tiles (${data.dem_cache_mb.toFixed(
        1
      )} MB / <strong>${activeLimitGb} GB</strong> limit) is kept.`;
    } catch {
      // ignore
    }
  }

  async function deleteCurrentRun() {
    if (!state.project) return;
    const pid = state.project.project_id;
    try {
      const resp = await fetch(`/api/runs/${encodeURIComponent(pid)}`, { method: "DELETE" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Delete failed");
      showToast(`Deleted run (${data.freed_mb} MB freed).`);
      resetToNewPhoto();
      refreshStorageSummary();
    } catch (err) {
      showToast(`Error: ${err.message}`, 3500);
    }
  }

  async function cleanupAllRuns() {
    try {
      const resp = await fetch("/api/runs/cleanup-all", { method: "POST" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Cleanup failed");
      showToast(`Removed ${data.removed_runs} run(s) (${data.freed_mb} MB freed).`);
      if (state.project && data.removed_runs > 0) resetToNewPhoto();
      refreshStorageSummary();
    } catch (err) {
      showToast(`Error: ${err.message}`, 3500);
    }
  }

  // =========================================================================
  // FULL STATE RESET
  // =========================================================================
  function resetAllScanFilters() {
    state.exifTriage = { useFov: false, useCompass: false, usePolarNight: false, useTimezone: false };

    const cols = state.editor.cols || 800;
    state.editor.img = null;
    state.editor.layers = DEFAULT_LAYER_SPECS.map((spec) => ({
      origIndex: spec.index,
      role: spec.role,
      label: spec.label,
      shortLabel: spec.shortLabel,
      hex: spec.hex,
      visible: true,
      source: "auto",
      data: createEmptyLayerArray(cols),
    }));
    state.editor.visibleSlotCount = 3;
    state.editor.activeSlot = 0;
    state.editor.dragSlot = null;
    state.editor.tool = "brush";
    state.editor.traceMode = "auto";
    state.editor.haze3dEnabled = true;
    state.editor.dirty = false;
    state.editor.undoStack = [];
    state.editor.panMode = false;
    state.editor.spaceDown = false;
    state.editor.draggingPan = false;
    state.editor.drawing = false;
    const hazeCb = $("#haze-3d-checkbox");
    if (hazeCb) hazeCb.checked = true;
    renderLayerControls();
    updateEditorToolButtons();
    updateTraceModeBanner();

    state.vantage = { chosen: false, value: null };
    state.lakeFilter = "off";
    const lakeInfoPanel = $("#lake-info-panel");
    const lakeInfoToggle = $("#lake-info-toggle");
    if (lakeInfoPanel) lakeInfoPanel.classList.add("hidden");
    if (lakeInfoToggle) lakeInfoToggle.setAttribute("aria-expanded", "false");
    closeAllInfoPopovers();
    renderStep3Vantage();

    state.areaTab = "catalog";
    $$(".mode-tab").forEach((t) => {
      const act = t.dataset.tab === "catalog";
      t.classList.toggle("active", act);
      t.setAttribute("aria-selected", String(act));
    });
    $$(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === "tab-catalog"));

    state.catalogFilters.searchText = "";
    state.catalogFilters.continent = makeMultiFilterState();
    state.catalogFilters.climate = makeMultiFilterState();
    state.catalogFilters.elevation_class = makeMultiFilterState();
    state.catalogFilters.relief_type = makeMultiFilterState();
    state.catalogFilters.features = makeMultiFilterState();
    state.catalogFilters.selectedIds = new Set();
    state.catalogFilters.selectedCountryIds = new Set();
    const textFilter = $("#catalog-text-filter");
    if (textFilter) textFilter.value = "";
    renderFeaturePreview("any");
    renderCatalogFilterUI();

    state.mapPicker.confirmed = false;
    state.mapPicker.lat = 46.6848;
    state.mapPicker.lon = 11.0468;
    state.mapPicker.sizeKm = 30;
    const sliderEl = $("#map-size-slider");
    if (sliderEl) sliderEl.value = "3";
    const placeInp = $("#map-place-input");
    if (placeInp) placeInp.value = "";
    const nomWrap = $("#nominatim-results-wrap");
    if (nomWrap) nomWrap.classList.add("hidden");
    const nomRes = $("#nominatim-results");
    if (nomRes) nomRes.innerHTML = "";
    if (state.mapPicker.marker) {
      state.mapPicker.marker.setLatLng([state.mapPicker.lat, state.mapPicker.lon]);
      updateMapSquareGraphic(false);
    }
    const mapWarn = $("#map-area-warning");
    if (mapWarn) mapWarn.classList.add("hidden");

    state.camera = {
      fovChosen: false,
      fovMode: null,
      customFov: "",
      aziChosen: false,
      compassMode: null,
      compassDeg: 0,
      compassMargin: 45,
    };
    const customFovEl = $("#custom-fov-input");
    if (customFovEl) customFovEl.value = "";
    renderStep5FovAzimuth();

    state.scan.scanId = null;
    state.scan.lastSnapshot = null;
    state.scan.lastParams = null;
    state.scan.selectedRank = 1;
    renderScanParamsBar(null);
    $("#scan-launch-card").classList.remove("hidden");
    $("#scan-progress-card").classList.add("hidden");
    $("#results-dashboard").classList.add("hidden");
    updateStep4Footer();
  }

  function resetToNewPhoto() {
    stopScanStreams();
    closePipViewer();
    state.pip.img = null;
    setPipShowRidges(false);
    state.project = null;
    state.maxUnlockedStep = 1;
    updateFloatingPhotoButton();
    resetAllScanFilters();
    $("#exif-triage-panel").classList.add("hidden");
    $("#exif-triage-panel").innerHTML = "";
    $("#exif-step-card").classList.add("hidden");
    $("#upload-zone").classList.remove("hidden");
    $("#photo-file-input").value = "";
    renderCatalogMatches();
    goToStep(1);
  }

  // =========================================================================
  // EVENT BINDINGS
  // =========================================================================
  function bindPipEvents() {
    $("#floating-photo-toggle-btn").addEventListener("click", togglePipViewer);
    $("#pip-close-btn").addEventListener("click", closePipViewer);
    $("#pip-mode-original").addEventListener("click", () => setPipShowRidges(false));
    $("#pip-mode-ridges").addEventListener("click", () => setPipShowRidges(true));
    $("#pip-zoom-in").addEventListener("click", () => zoomPipAt(1.3, state.pip.viewW / 2, state.pip.viewH / 2));
    $("#pip-zoom-out").addEventListener("click", () => zoomPipAt(1 / 1.3, state.pip.viewW / 2, state.pip.viewH / 2));
    $("#pip-zoom-fit").addEventListener("click", () => resizePipViewport(true));

    const panel = $("#photo-pip-panel");
    const header = $("#pip-header");
    const resizeHandle = $("#pip-resize-handle");
    const pipCanvas = $("#pip-canvas");

    header.addEventListener("mousedown", (e) => {
      if (e.target.closest("button")) return;
      e.preventDefault();
      const rect = panel.getBoundingClientRect();
      panel.style.left = `${rect.left}px`;
      panel.style.top = `${rect.top}px`;
      panel.style.right = "auto";
      panel.style.bottom = "auto";
      state.pip.movingPanel = true;
      state.pip.moveStartX = e.clientX;
      state.pip.moveStartY = e.clientY;
      state.pip.panelStartLeft = rect.left;
      state.pip.panelStartTop = rect.top;
    });

    resizeHandle.addEventListener("mousedown", (e) => {
      e.preventDefault();
      e.stopPropagation();
      const rect = panel.getBoundingClientRect();
      panel.style.left = `${rect.left}px`;
      panel.style.top = `${rect.top}px`;
      panel.style.right = "auto";
      panel.style.bottom = "auto";
      state.pip.resizingPanel = true;
      state.pip.resizeStartX = e.clientX;
      state.pip.resizeStartY = e.clientY;
      state.pip.resizeStartW = rect.width;
      state.pip.resizeStartH = rect.height;
    });

    pipCanvas.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || !state.pip.img) return;
      e.preventDefault();
      state.pip.draggingPan = true;
      state.pip.panStartX = e.clientX;
      state.pip.panStartY = e.clientY;
      state.pip.panOriginX = state.pip.offsetX;
      state.pip.panOriginY = state.pip.offsetY;
      pipCanvas.classList.add("is-dragging");
    });

    pipCanvas.addEventListener(
      "wheel",
      (e) => {
        if (!state.pip.open || !state.pip.img) return;
        e.preventDefault();
        const rect = pipCanvas.getBoundingClientRect();
        const vx = e.clientX - rect.left;
        const vy = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        zoomPipAt(factor, vx, vy);
      },
      { passive: false }
    );

    window.addEventListener("mousemove", (e) => {
      const pip = state.pip;
      if (pip.movingPanel) {
        const w = panel.offsetWidth;
        const h = panel.offsetHeight;
        const maxLeft = Math.max(8, window.innerWidth - w - 8);
        const maxTop = Math.max(8, window.innerHeight - h - 8);
        const nextLeft = Math.max(8, Math.min(maxLeft, pip.panelStartLeft + (e.clientX - pip.moveStartX)));
        const nextTop = Math.max(8, Math.min(maxTop, pip.panelStartTop + (e.clientY - pip.moveStartY)));
        panel.style.left = `${nextLeft}px`;
        panel.style.top = `${nextTop}px`;
        return;
      }
      if (pip.resizingPanel) {
        const maxW = window.innerWidth - panel.getBoundingClientRect().left - 12;
        const maxH = window.innerHeight - panel.getBoundingClientRect().top - 12;
        const nextW = Math.max(280, Math.min(maxW, pip.resizeStartW + (e.clientX - pip.resizeStartX)));
        const nextH = Math.max(220, Math.min(maxH, pip.resizeStartH + (e.clientY - pip.resizeStartY)));
        panel.style.width = `${nextW}px`;
        panel.style.height = `${nextH}px`;
        resizePipViewport(false);
        return;
      }
      if (pip.draggingPan) {
        pip.offsetX = pip.panOriginX + (e.clientX - pip.panStartX);
        pip.offsetY = pip.panOriginY + (e.clientY - pip.panStartY);
        drawPipCanvas();
      }
    });

    window.addEventListener("mouseup", () => {
      if (state.pip.movingPanel) state.pip.movingPanel = false;
      if (state.pip.resizingPanel) state.pip.resizingPanel = false;
      if (state.pip.draggingPan) {
        state.pip.draggingPan = false;
        pipCanvas.classList.remove("is-dragging");
      }
    });

    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => {
        if (state.pip.open && state.pip.img) resizePipViewport(false);
      });
      ro.observe($("#pip-viewport"));
    }
  }

  function bindEvents() {
    bindPipEvents();

    // One-time View Photo tip bubble
    $("#pip-tip-dismiss").addEventListener("click", () => dismissPipTip(true));

    // Settings (DEM cache limit) popover
    $("#settings-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      toggleSettingsPopover();
    });
    $("#settings-close").addEventListener("click", () => toggleSettingsPopover(false));
    $$("#cache-limit-group .cache-opt-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const gb = Number(btn.dataset.cacheGb);
        setCacheGbSetting(gb, true);
        showToast(`Local DEM cache limit set to ${gb} GB.`);
      });
    });

    // Privacy / Network popover
    $("#opsec-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      toggleOpsecPopover();
    });
    $("#opsec-close").addEventListener("click", () => toggleOpsecPopover(false));
    document.addEventListener("click", (e) => {
      if (!e.target.closest(".opsec-wrap")) toggleOpsecPopover(false);
      if (!e.target.closest(".settings-wrap")) toggleSettingsPopover(false);
      if (!e.target.closest(".info-tip-wrap")) closeAllInfoPopovers();
    });

    // Stepper & back buttons
    $$(".step-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const s = Number(btn.dataset.step);
        if (s <= state.maxUnlockedStep) goToStep(s);
      });
    });
    $$("[data-goto]").forEach((btn) => {
      btn.addEventListener("click", () => goToStep(Number(btn.dataset.goto)));
    });

    // Step 1: Upload & Ctrl+V paste
    const dropZone = $("#upload-zone");
    const fileInput = $("#photo-file-input");

    $("#browse-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      fileInput.click();
    });
    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) handlePhotoFile(fileInput.files[0]);
    });

    ["dragenter", "dragover"].forEach((ev) => {
      dropZone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropZone.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      dropZone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropZone.classList.remove("drag-over");
      });
    });
    dropZone.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) handlePhotoFile(f);
    });

    window.addEventListener("paste", (e) => {
      if (state.step !== 1) return;
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type && item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) {
            e.preventDefault();
            handlePhotoFile(blob);
            return;
          }
        }
      }
    });

    $("#change-photo-btn").addEventListener("click", resetToNewPhoto);
    $("#skyline-change-photo-btn").addEventListener("click", resetToNewPhoto);

    $("#exif-continue-btn").addEventListener("click", () => {
      if (!state.project) return;
      unlockStep(2);
      goToStep(2);
    });

    // Step 2: 3D Haze toggle, Layers, Brush / Eraser, Zoom / Pan
    $("#haze-3d-checkbox").addEventListener("change", (e) => {
      state.editor.haze3dEnabled = e.target.checked;
      state.editor.dirty = true;
    });

    $("#add-ridge-layer-btn").addEventListener("click", () => {
      const ed = state.editor;
      if (ed.visibleSlotCount < 5) {
        ed.activeSlot = ed.visibleSlotCount;
        ed.visibleSlotCount += 1;
        ed.layers[ed.activeSlot].visible = true;
        renderLayerControls();
        updateTraceModeBanner();
        drawEditorCanvas();
        drawPipCanvas();
      }
    });

    $("#ed-brush-btn").addEventListener("click", () => {
      state.editor.panMode = false;
      state.editor.tool = "brush";
      updateEditorToolButtons();
    });
    $("#ed-eraser-btn").addEventListener("click", () => {
      state.editor.panMode = false;
      state.editor.tool = state.editor.tool === "eraser" ? "brush" : "eraser";
      updateEditorToolButtons();
    });
    $("#ed-undo-btn").addEventListener("click", editorUndo);
    $("#ed-reset-auto-btn").addEventListener("click", resetEditorToAuto);
    $("#ed-zoom-in-btn").addEventListener("click", () => {
      zoomEditorAt(1.3, state.editor.viewW / 2, state.editor.viewH / 2);
    });
    $("#ed-zoom-out-btn").addEventListener("click", () => {
      zoomEditorAt(1 / 1.3, state.editor.viewW / 2, state.editor.viewH / 2);
    });
    $("#ed-zoom-fit-btn").addEventListener("click", () => resizeEditorViewport(true));
    $("#ed-pan-btn").addEventListener("click", () => {
      state.editor.panMode = !state.editor.panMode;
      updateEditorToolButtons();
    });

    $("#skyline-continue-btn").addEventListener("click", saveRidgesIfNeededAndContinue);

    const canvas = $("#manual-canvas");
    canvas.addEventListener("mousedown", (e) => {
      const ed = state.editor;
      if (state.step !== 2 || !ed.img) return;
      e.preventDefault();

      if (e.button === 1 || (e.button === 0 && (ed.panMode || ed.spaceDown))) {
        ed.draggingPan = true;
        ed.dragStartX = e.clientX;
        ed.dragStartY = e.clientY;
        ed.dragOriginOffsetX = ed.offsetX;
        ed.dragOriginOffsetY = ed.offsetY;
        updateCanvasCursor();
        return;
      }

      if (e.button !== 0) return;
      const imgPt = screenToImagePx(e.clientX, e.clientY);
      if (!imgPt) return;

      if (!ed.layers[ed.activeSlot].visible) {
        ed.layers[ed.activeSlot].visible = true;
      }
      pushUndoSnapshot(ed.activeSlot);
      ed.drawing = true;
      ed.lastDrawImgPt = imgPt;
      applyBrushStroke(imgPt, imgPt);
    });

    window.addEventListener("mousemove", (e) => {
      const ed = state.editor;
      if (ed.draggingPan) {
        ed.offsetX = ed.dragOriginOffsetX + (e.clientX - ed.dragStartX);
        ed.offsetY = ed.dragOriginOffsetY + (e.clientY - ed.dragStartY);
        drawEditorCanvas();
        return;
      }
      if (ed.drawing && state.step === 2) {
        const imgPt = screenToImagePx(e.clientX, e.clientY);
        if (imgPt && ed.lastDrawImgPt) {
          applyBrushStroke(ed.lastDrawImgPt, imgPt);
          ed.lastDrawImgPt = imgPt;
        }
      }
    });

    window.addEventListener("mouseup", () => {
      const ed = state.editor;
      if (ed.draggingPan) {
        ed.draggingPan = false;
        updateCanvasCursor();
      }
      if (ed.drawing) {
        ed.drawing = false;
        ed.lastDrawImgPt = null;
        renderLayerControls();
        updateTraceModeBanner();
        drawPipCanvas();
      }
    });

    canvas.addEventListener(
      "wheel",
      (e) => {
        if (state.step !== 2 || !state.editor.img) return;
        e.preventDefault();
        const rect = canvas.getBoundingClientRect();
        const vx = e.clientX - rect.left;
        const vy = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        zoomEditorAt(factor, vx, vy);
      },
      { passive: false }
    );
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    window.addEventListener("resize", () => {
      if (state.step === 2 && state.editor.img) resizeEditorViewport(false);
      if (state.pip.open && state.pip.img) resizePipViewport(false);
    });

    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (!$("#lightbox-modal").classList.contains("hidden")) {
          closeLightbox();
          return;
        }
        toggleOpsecPopover(false);
        toggleSettingsPopover(false);
        closeAllInfoPopovers();
        return;
      }
      if (state.step !== 2) return;
      if (e.target && ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;

      if (e.code === "Space") {
        e.preventDefault();
        if (!state.editor.spaceDown) {
          state.editor.spaceDown = true;
          updateCanvasCursor();
        }
        return;
      }

      const k = e.key.toLowerCase();
      if ((e.ctrlKey && k === "z") || (!e.ctrlKey && k === "z")) {
        e.preventDefault();
        editorUndo();
      } else if (k === "n") {
        e.preventDefault();
        state.editor.panMode = false;
        state.editor.tool = state.editor.tool === "eraser" ? "brush" : "eraser";
        updateEditorToolButtons();
      } else if (k === "b") {
        e.preventDefault();
        state.editor.panMode = false;
        state.editor.tool = "brush";
        updateEditorToolButtons();
      } else if (k === "+" || k === "=") {
        e.preventDefault();
        zoomEditorAt(1.3, state.editor.viewW / 2, state.editor.viewH / 2);
      } else if (k === "-") {
        e.preventDefault();
        zoomEditorAt(1 / 1.3, state.editor.viewW / 2, state.editor.viewH / 2);
      } else if (k === "0") {
        e.preventDefault();
        resizeEditorViewport(true);
      }
    });

    window.addEventListener("keyup", (e) => {
      if (e.code === "Space" && state.editor.spaceDown) {
        state.editor.spaceDown = false;
        updateCanvasCursor();
      }
    });

    // Lightbox
    $("#upload-preview-img").addEventListener("click", () => openLightbox($("#upload-preview-img").src));
    $("#top1-plot-img").addEventListener("click", () => openLightbox($("#top1-plot-img").src));
    $("#lightbox-close").addEventListener("click", closeLightbox);
    $("#lightbox-modal").addEventListener("click", (e) => {
      if (e.target === $("#lightbox-modal")) closeLightbox();
    });

    // Step 3: Camera Vantage & inline info buttons
    $$("#vantage-cards-grid .info-icon-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const wrap = btn.closest(".info-tip-wrap");
        const wasOpen = wrap.classList.contains("is-open");
        closeAllInfoPopovers();
        if (!wasOpen) {
          wrap.classList.add("is-open");
          btn.setAttribute("aria-expanded", "true");
        }
      });
    });

    $$("#vantage-cards-grid .vantage-choice-card").forEach((card) => {
      const selectVantage = () => {
        state.vantage.chosen = true;
        state.vantage.value = card.dataset.vantage;
        renderStep3Vantage();
      };
      card.addEventListener("click", (e) => {
        if (e.target.closest(".info-tip-wrap")) return;
        selectVantage();
      });
      card.addEventListener("keydown", (e) => {
        if (e.target.closest(".info-tip-wrap")) return;
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectVantage();
        }
      });
    });

    $("#lake-info-toggle").addEventListener("click", () => {
      const panel = $("#lake-info-panel");
      const btn = $("#lake-info-toggle");
      if (!panel || !btn) return;
      const open = panel.classList.contains("hidden");
      panel.classList.toggle("hidden", !open);
      btn.setAttribute("aria-expanded", String(open));
    });

    $$("#lake-filter-grid .lake-opt-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.lakeFilter = btn.dataset.lakeFilter || "off";
        renderStep3Vantage();
      });
    });

    $("#step3-continue-btn").addEventListener("click", () => {
      if (!state.vantage.chosen || !state.vantage.value) return;
      unlockStep(4);
      goToStep(4);
    });

    // Step 4: Mode Tabs (Catalog vs Custom Box) & Multi-select on all 5 categories
    $$(".mode-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.areaTab = tab.dataset.tab;
        $$(".mode-tab").forEach((t) => {
          const act = t === tab;
          t.classList.toggle("active", act);
          t.setAttribute("aria-selected", String(act));
        });
        $$(".tab-pane").forEach((p) => p.classList.remove("active"));
        $(`#tab-${state.areaTab}`).classList.add("active");
        refreshStep4ActiveMap();
        updateStep4Footer();
      });
    });

    $("#catalog-text-filter").addEventListener("input", (e) => {
      state.catalogFilters.searchText = e.target.value;
      renderCatalogMatches();
    });

    $("#catalog-reset-filters-btn").addEventListener("click", () => {
      state.catalogFilters.searchText = "";
      state.catalogFilters.continent = makeMultiFilterState();
      state.catalogFilters.climate = makeMultiFilterState();
      state.catalogFilters.elevation_class = makeMultiFilterState();
      state.catalogFilters.relief_type = makeMultiFilterState();
      state.catalogFilters.features = makeMultiFilterState();
      state.catalogFilters.selectedIds = new Set();
      state.catalogFilters.selectedCountryIds = new Set();
      $("#catalog-text-filter").value = "";
      renderFeaturePreview("any");
      renderCatalogFilterUI();
      renderCatalogMatches();
    });

    $$("#cat-continent-pills .filter-pill").forEach((btn) => {
      btn.addEventListener("click", () => toggleMultiCategoryValue("continent", btn.dataset.value));
    });

    $$("#cat-climate-cards .visual-opt-card").forEach((btn) => {
      btn.addEventListener("click", () => toggleMultiCategoryValue("climate", btn.dataset.value));
    });

    $$("#cat-elevation-cards .visual-opt-card").forEach((btn) => {
      btn.addEventListener("click", () => toggleMultiCategoryValue("elevation_class", btn.dataset.value));
    });

    $$("#cat-relief-cards .visual-opt-card").forEach((btn) => {
      btn.addEventListener("click", () => toggleMultiCategoryValue("relief_type", btn.dataset.value));
    });

    $$("#cat-features-pills .filter-pill").forEach((btn) => {
      const val = btn.dataset.value;
      btn.addEventListener("mouseenter", () => renderFeaturePreview(val));
      btn.addEventListener("focus", () => renderFeaturePreview(val));
      btn.addEventListener("click", () => {
        renderFeaturePreview(val);
        toggleMultiCategoryValue("features", val);
      });
    });

    $("#accordion-ranges-toggle").addEventListener("click", () => {
      const isOpen = $("#accordion-ranges").classList.contains("is-open");
      setAccordionOpen("accordion-ranges", !isOpen);
    });
    $("#accordion-countries-toggle").addEventListener("click", () => {
      const isOpen = $("#accordion-countries").classList.contains("is-open");
      setAccordionOpen("accordion-countries", !isOpen);
    });

    $("#funnel-select-all").addEventListener("click", () => {
      state.catalogFilters.selectedIds = new Set(state.catalogFilters.matchingIds);
      $$('#funnel-range-list input[type="checkbox"]').forEach((cb) => (cb.checked = true));
      renderFunnelMap();
      updateFunnelTotals();
    });
    $("#funnel-clear-all").addEventListener("click", () => {
      state.catalogFilters.selectedIds.clear();
      $$('#funnel-range-list input[type="checkbox"]').forEach((cb) => (cb.checked = false));
      renderFunnelMap();
      updateFunnelTotals();
    });

    $("#funnel-countries-select-all").addEventListener("click", () => {
      state.catalogFilters.selectedCountryIds = new Set(state.catalogFilters.matchingCountryIds);
      $$('#funnel-country-list input[type="checkbox"]').forEach((cb) => (cb.checked = true));
      setAccordionOpen("accordion-countries", true);
      renderFunnelMap();
      updateFunnelTotals();
    });
    $("#funnel-countries-clear-all").addEventListener("click", () => {
      state.catalogFilters.selectedCountryIds.clear();
      $$('#funnel-country-list input[type="checkbox"]').forEach((cb) => (cb.checked = false));
      renderFunnelMap();
      updateFunnelTotals();
    });

    $("#map-size-slider").addEventListener("input", (e) => {
      const idx = Number(e.target.value);
      state.mapPicker.sizeKm = MAP_SQUARE_STEPS_KM[idx] || 30;
      state.mapPicker.confirmed = true;
      updateMapSquareGraphic(true);
    });
    $("#map-place-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        runMapNominatimJump();
      }
    });
    $("#nominatim-search-btn").addEventListener("click", runMapNominatimJump);

    $("#step4-continue-btn").addEventListener("click", () => {
      if ($("#step4-continue-btn").disabled) return;
      unlockStep(5);
      goToStep(5);
    });

    // Step 5: FOV & Azimuth
    $("#fov-exif-card").addEventListener("click", (e) => {
      if (e.target.closest("#fov-pick-manual-btn")) return;
      const f = state.project?.exif_report?.actionable?.fov;
      if (!f) return;
      state.camera.fovMode = "exif";
      state.camera.fovChosen = true;
      renderStep5FovAzimuth();
    });

    $("#fov-pick-manual-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      if (state.camera.fovMode === "exif") {
        state.camera.fovMode = null;
        state.camera.fovChosen = false;
        renderStep5FovAzimuth();
      }
      const grid = $("#fov-presets-grid");
      if (grid) grid.scrollIntoView({ behavior: "smooth", block: "center" });
    });

    $("#fov-broad-safe-card").addEventListener("click", () => {
      state.camera.fovMode = "broad_safe";
      state.camera.fovChosen = true;
      renderStep5FovAzimuth();
    });

    $("#custom-fov-input").addEventListener("input", () => {
      state.camera.customFov = $("#custom-fov-input").value;
      renderStep5FovAzimuth();
    });

    $("#azi-exif-card").addEventListener("click", () => {
      const c = state.project?.exif_report?.actionable?.compass;
      if (!c) return;
      state.camera.compassMode = "exif_compass";
      state.camera.aziChosen = true;
      state.camera.compassDeg = Number(c.bearing_deg);
      state.camera.compassMargin = 45;
      renderStep5FovAzimuth();
    });

    $("#azi-full-card").addEventListener("click", () => {
      state.camera.compassMode = "full";
      state.camera.aziChosen = true;
      renderStep5FovAzimuth();
    });
    $("#azi-narrow-card").addEventListener("click", () => {
      state.camera.compassMode = "narrow";
      state.camera.aziChosen = true;
      renderStep5FovAzimuth();
    });

    $$("#compass-rose .compass-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.camera.compassDeg = Number(btn.dataset.deg);
        state.camera.compassMode = "narrow";
        state.camera.aziChosen = true;
        renderStep5FovAzimuth();
      });
    });

    $("#compass-deg-input").addEventListener("input", (e) => {
      const val = Number(e.target.value);
      if (Number.isFinite(val)) {
        state.camera.compassDeg = ((val % 360) + 360) % 360;
        if (state.camera.compassMode !== "exif_compass") {
          state.camera.compassMode = "narrow";
        }
        state.camera.aziChosen = true;
        updateCompassPreviewText();
        const aziObj = getEffectiveAzimuthRange();
        setFilterPillState("#status-azi-choice", true, aziObj.label);
      }
    });

    $("#compass-margin-select").addEventListener("change", (e) => {
      state.camera.compassMargin = Number(e.target.value);
      renderStep5FovAzimuth();
    });

    $("#step5-continue-btn").addEventListener("click", () => {
      if ($("#step5-continue-btn").disabled) return;
      state.scan.lastSnapshot = null;
      unlockStep(6);
      goToStep(6);
    });

    // Step 6: Scan & Results
    $("#start-scan-btn").addEventListener("click", startScan);
    $("#cancel-scan-btn").addEventListener("click", cancelActiveScan);
    $("#retry-after-cancel-btn").addEventListener("click", () => {
      state.scan.lastSnapshot = null;
      renderStep6PreScan();
    });
    $("#btn-adjust-scan").addEventListener("click", () => {
      state.scan.lastSnapshot = null;
      goToStep(4);
    });
    $("#btn-new-scan").addEventListener("click", resetToNewPhoto);
    $("#btn-delete-run").addEventListener("click", deleteCurrentRun);
    $("#btn-cleanup-all").addEventListener("click", cleanupAllRuns);
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    renderFeaturePreview("any");
    renderCatalogFilterUI();
    renderStep3Vantage();
    loadHealthMetadata();
    loadFovPresets();
    loadCatalog();
  });
})();
