(() => {
  "use strict";

  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* Theme toggle (shared solis:theme storage, synchronous zero-flash switch) */
  const themeBtn = document.getElementById("theme-toggle");
  function applyTheme(next) {
    const root = document.documentElement;
    root.classList.add("theme-switching");
    root.setAttribute("data-theme", next);
    root.style.colorScheme = next;
    void root.offsetHeight;
    root.classList.remove("theme-switching");
    try { localStorage.setItem("solis:theme", next); } catch (_) {}
  }

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
      applyTheme(cur === "dark" ? "light" : "dark");
    });
  }

  /* Header scroll state (transparent over hero, frosted surface on scroll > 8px) */
  const header = document.getElementById("site-header");
  if (header && !header.classList.contains("solid")) {
    const syncHeader = () => {
      const y = Math.max(window.scrollY || 0, document.documentElement.scrollTop || 0, document.body.scrollTop || 0);
      const scrolled = y > 8;
      header.classList.toggle("scrolled", scrolled);
      header.classList.toggle("over-hero", !scrolled);
    };
    window.addEventListener("scroll", syncHeader, { passive: true });
    document.addEventListener("scroll", syncHeader, { passive: true });
    syncHeader();
  }

  /* Toast & Copy */
  const toastEl = document.getElementById("toast");
  let toastTimer = null;

  function showToast(msg) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 1900);
  }

  function copyText(text, msg) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(
        () => showToast(msg || "Copied"),
        () => fallbackCopy(text, msg)
      );
    } else {
      fallbackCopy(text, msg);
    }
  }

  function fallbackCopy(text, msg) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      showToast(msg || "Copied");
    } catch (_) {
      showToast("Copy unavailable");
    }
    document.body.removeChild(ta);
  }

  document.querySelectorAll("[data-copy]").forEach((btn) => {
    btn.addEventListener("click", () => {
      copyText(btn.getAttribute("data-copy"), btn.getAttribute("data-copy-msg") || "Copied");
    });
  });

  /* Hero Slideshow + Real Render Telemetry OSD */
  const heroMeta = [
    "433k tris \u00b7 512 spp \u00b7 10.6 s \u00b7 125 Mrays/s",
    "33k tris \u00b7 512 spp \u00b7 22.0 s \u00b7 45.5 dB PSNR",
    "55mm f/1.4 \u00b7 Physical Sky \u00b7 Gaussian Bloom"
  ];
  const heroSlides = Array.from(document.querySelectorAll("#hero-slides .hero-slide"));
  const heroDots = Array.from(document.querySelectorAll(".hero-picker .hero-dot"));
  const heroOsd = document.getElementById("hero-osd");
  let slideIdx = 0;
  let autoTimer = null;

  function showSlide(i) {
    slideIdx = ((i % heroSlides.length) + heroSlides.length) % heroSlides.length;
    heroSlides.forEach((img, idx) => img.classList.toggle("active", idx === slideIdx));
    heroDots.forEach((btn, idx) => {
      const on = idx === slideIdx;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", on ? "true" : "false");
    });
    if (heroOsd && heroMeta[slideIdx]) {
      heroOsd.textContent = heroMeta[slideIdx];
    }
  }

  function startAuto() {
    clearInterval(autoTimer);
    if (heroSlides.length < 2) return;
    autoTimer = setInterval(() => {
      if (!document.hidden) showSlide(slideIdx + 1);
    }, 8000);
  }

  heroDots.forEach((btn, idx) => {
    btn.addEventListener("click", () => {
      showSlide(idx);
      clearInterval(autoTimer);
    });
  });

  if (heroSlides.length > 1) startAuto();

  /* Interactive 3D XYZ Orientation Gizmo */
  const heroEl = document.getElementById("hero");
  const gizmoCanvas = document.getElementById("vp-gizmo");

  if (gizmoCanvas && gizmoCanvas.getContext) {
    const ctx = gizmoCanvas.getContext("2d");
    let targetYaw = -0.58;
    let targetPitch = 0.34;
    let curYaw = targetYaw;
    let curPitch = targetPitch;
    let rafId = 0;

    const axes = [
      { label: "X", v: [1, 0, 0], color: "#ef4444" },
      { label: "Y", v: [0, 1, 0], color: "#22c55e" },
      { label: "Z", v: [0, 0, 1], color: "#3b82f6" },
      { label: "", v: [-1, 0, 0], color: "rgba(239,68,68,0.34)", neg: true },
      { label: "", v: [0, -1, 0], color: "rgba(34,197,94,0.34)", neg: true },
      { label: "", v: [0, 0, -1], color: "rgba(59,130,246,0.34)", neg: true }
    ];

    function project(v, yaw, pitch) {
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const x1 = v[0] * cy + v[2] * sy;
      const z1 = -v[0] * sy + v[2] * cy;
      const y2 = v[1] * cp - z1 * sp;
      const z2 = v[1] * sp + z1 * cp;
      return [x1, -y2, z2];
    }

    function drawGizmo(yaw, pitch) {
      const w = gizmoCanvas.width;
      const h = gizmoCanvas.height;
      const cx = w * 0.5;
      const cy = h * 0.5;
      const len = w * 0.31;
      ctx.clearRect(0, 0, w, h);

      const items = axes.map((a) => {
        const p = project(a.v, yaw, pitch);
        return { a, x: cx + p[0] * len, y: cy + p[1] * len, z: p[2] };
      });
      items.sort((m, n) => m.z - n.z);

      for (const it of items) {
        if (!it.a.neg) {
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(it.x, it.y);
          ctx.strokeStyle = it.a.color;
          ctx.lineWidth = 3;
          ctx.lineCap = "round";
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(it.x, it.y, 11.5, 0, Math.PI * 2);
          ctx.fillStyle = it.a.color;
          ctx.fill();

          ctx.fillStyle = "#ffffff";
          ctx.font = "600 13px Onest, sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(it.a.label, it.x, it.y + 0.5);
        } else {
          ctx.beginPath();
          ctx.arc(it.x, it.y, 6, 0, Math.PI * 2);
          ctx.fillStyle = it.a.color;
          ctx.fill();
        }
      }
    }

    function tick() {
      curYaw += (targetYaw - curYaw) * 0.14;
      curPitch += (targetPitch - curPitch) * 0.14;

      drawGizmo(curYaw, curPitch);

      const settled =
        Math.abs(targetYaw - curYaw) < 0.001 &&
        Math.abs(targetPitch - curPitch) < 0.001;

      if (!settled) {
        rafId = requestAnimationFrame(tick);
      } else {
        rafId = 0;
      }
    }

    function kick() {
      if (!rafId) rafId = requestAnimationFrame(tick);
    }

    drawGizmo(curYaw, curPitch);

    if (heroEl && !reducedMotion) {
      heroEl.addEventListener("pointermove", (e) => {
        const rect = heroEl.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        const nx = (e.clientX - rect.left) / rect.width - 0.5;
        const ny = (e.clientY - rect.top) / rect.height - 0.5;
        targetYaw = -0.58 + nx * 0.95;
        targetPitch = 0.34 + ny * 0.65;
        kick();
      }, { passive: true });

      heroEl.addEventListener("pointerleave", () => {
        targetYaw = -0.58;
        targetPitch = 0.34;
        kick();
      });
    }
  }

  /* Spring Indicator Helper for LineTabs & Segmented */
  const indicatorUpdaters = [];

  function bindIndicator(container, itemSelector, activeSelector, indicatorSelector) {
    if (!container) return () => {};
    const indicator = container.querySelector(indicatorSelector);
    if (!indicator) return () => {};

    const update = () => {
      const active = container.querySelector(activeSelector);
      if (!active) return;
      const w = active.offsetWidth;
      const x = active.offsetLeft;
      if (w === 0) return;
      indicator.style.width = `${w}px`;
      indicator.style.transform = `translateX(${x}px)`;
    };

    indicatorUpdaters.push(update);
    requestAnimationFrame(update);
    return update;
  }

  window.addEventListener("resize", () => {
    indicatorUpdaters.forEach((fn) => fn());
  });
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => indicatorUpdaters.forEach((fn) => fn()));
  }

  /* Showcase LineTabs (Compare / Renders / Benchmarks) */
  const showcaseTabs = document.getElementById("showcase-tabs");
  const tabBtns = showcaseTabs ? Array.from(showcaseTabs.querySelectorAll(".line-tab")) : [];
  const compareSeg = document.getElementById("compare-seg");
  const updateShowcaseLine = bindIndicator(showcaseTabs, ".line-tab", '[aria-selected="true"]', ".line-indicator");

  function activateShowcaseTab(panelName) {
    tabBtns.forEach((btn) => {
      const on = btn.getAttribute("data-panel") === panelName;
      btn.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `panel-${panelName}`);
    });
    if (compareSeg) {
      compareSeg.style.display = panelName === "compare" ? "inline-flex" : "none";
      if (panelName === "compare") {
        updateCompareSeg();
        requestAnimationFrame(() => updateCompareSeg());
      }
    }
    updateShowcaseLine();
    requestAnimationFrame(updateShowcaseLine);
  }

  tabBtns.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateShowcaseTab(btn.getAttribute("data-panel")));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const dir = e.key === "ArrowRight" ? 1 : -1;
        const next = tabBtns[(idx + dir + tabBtns.length) % tabBtns.length];
        next.focus();
        activateShowcaseTab(next.getAttribute("data-panel"));
      }
    });
  });

  document.querySelectorAll("[data-jump-tab]").forEach((link) => {
    link.addEventListener("click", () => {
      activateShowcaseTab(link.getAttribute("data-jump-tab"));
    });
  });

  /* 3D AOV Compare Wipe + Segmented Control */
  const comparePairs = {
    quad: {
      before: "images/v135_quad_wire.jpg",
      after: "images/v135_quad_pt.jpg",
      left: "Quad Wireframe",
      right: "Path Traced"
    },
    bust: {
      before: "images/v13_bust_wire.jpg",
      after: "images/v13_bust_pbr.jpg",
      left: "Low-Poly Wire",
      right: "Smart PBR"
    },
    uv: {
      before: "images/v13_bust_uv.jpg",
      after: "images/v13_bust_pbr.jpg",
      left: "Auto-UV LSCM",
      right: "Baked PBR"
    },
    paint: {
      before: "images/v15_paint_channels.jpg",
      after: "images/v15_paint.jpg",
      left: "PBR Channels",
      right: "3D Paint"
    }
  };

  const updateCompareSeg = bindIndicator(compareSeg, ".seg-btn", '[aria-checked="true"]', ".seg-thumb");
  const compareBox = document.getElementById("compare-box");
  const compareBefore = document.getElementById("compare-before");
  const compareLine = document.getElementById("compare-line");
  const compareKnob = document.getElementById("compare-knob");
  const compareReadout = document.getElementById("compare-readout");
  const compareBeforeImg = document.getElementById("compare-before-img");
  const compareAfterImg = document.getElementById("compare-after-img");
  const compareLeftPill = document.getElementById("compare-left-pill");
  const compareRightPill = document.getElementById("compare-right-pill");

  let splitPct = 50;
  let dragging = false;

  function setSplit(pct) {
    splitPct = Math.max(0, Math.min(100, pct));
    const rounded = Math.round(splitPct);
    if (compareBefore) compareBefore.style.clipPath = `inset(0 ${100 - splitPct}% 0 0)`;
    if (compareLine) compareLine.style.left = `${splitPct}%`;
    if (compareKnob) compareKnob.style.left = `${splitPct}%`;
    if (compareReadout) compareReadout.textContent = `${rounded}%`;
    if (compareBox) compareBox.setAttribute("aria-valuenow", String(rounded));
  }

  function splitAtClientX(clientX) {
    if (!compareBox) return;
    const rect = compareBox.getBoundingClientRect();
    if (rect.width > 0) setSplit(((clientX - rect.left) / rect.width) * 100);
  }

  function selectComparePair(key) {
    const pair = comparePairs[key];
    if (!pair || !compareSeg) return;
    compareSeg.querySelectorAll(".seg-btn").forEach((b) => {
      b.setAttribute("aria-checked", b.getAttribute("data-compare") === key ? "true" : "false");
    });
    if (compareBeforeImg) compareBeforeImg.src = pair.before;
    if (compareAfterImg) compareAfterImg.src = pair.after;
    if (compareLeftPill) compareLeftPill.textContent = pair.left;
    if (compareRightPill) compareRightPill.textContent = pair.right;
    updateCompareSeg();
  }

  if (compareBox) {
    compareBox.addEventListener("pointerdown", (e) => {
      dragging = true;
      compareBox.setPointerCapture(e.pointerId);
      splitAtClientX(e.clientX);
    });
    compareBox.addEventListener("pointermove", (e) => {
      if (dragging) splitAtClientX(e.clientX);
    });
    const stopDrag = () => { dragging = false; };
    compareBox.addEventListener("pointerup", stopDrag);
    compareBox.addEventListener("pointercancel", stopDrag);
    compareBox.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") { e.preventDefault(); setSplit(splitPct - 4); }
      if (e.key === "ArrowRight") { e.preventDefault(); setSplit(splitPct + 4); }
      const keys = { "1": "quad", "2": "bust", "3": "uv", "4": "paint" };
      if (keys[e.key]) selectComparePair(keys[e.key]);
    });
    setSplit(50);
  }

  if (compareSeg) {
    compareSeg.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => selectComparePair(btn.getAttribute("data-compare")));
    });
  }

  /* Lightbox */
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxCap = document.getElementById("lightbox-cap");

  function openLightbox(src, alt, cap) {
    if (!lightbox || !lightboxImg) return;
    lightboxImg.src = src;
    lightboxImg.alt = alt || "";
    if (lightboxCap) lightboxCap.textContent = cap || alt || "";
    lightbox.classList.add("open");
  }

  function closeLightbox() {
    if (lightbox) lightbox.classList.remove("open");
  }

  if (lightbox) {
    lightbox.addEventListener("click", closeLightbox);
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeLightbox();
    });
  }

  document.querySelectorAll("[data-zoom]").forEach((el) => {
    el.addEventListener("click", () => {
      const src = el.getAttribute("data-zoom");
      const cap = el.getAttribute("data-zoom-cap") || "";
      const img = el.tagName === "IMG" ? el : el.querySelector("img");
      openLightbox(src, img ? img.alt : "", cap);
    });
  });

  /* MCP Config Segmented Control + Subtle JSON Highlight */
  const mcpConfigs = {
    live: JSON.stringify({
      mcpServers: {
        "solis-studio": {
          command: "solis",
          args: ["mcp", "--live"]
        }
      }
    }, null, 2),
    offline: JSON.stringify({
      mcpServers: {
        "solis-offline": {
          command: "solis",
          args: ["mcp"]
        }
      }
    }, null, 2),
    secured: JSON.stringify({
      mcpServers: {
        "solis-studio": {
          command: "solis",
          args: ["mcp", "--live"],
          env: {
            SOLIS_API_KEY: "your-local-secret-token",
            SOLIS_RATE_LIMIT: "120"
          }
        }
      }
    }, null, 2)
  };

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function highlightJson(json) {
    return escapeHtml(json).replace(
      /(&quot;(?:(?!&quot;).)*?&quot;)(\s*:)?|([{}[\],:])/g,
      (m, str, colon, punct) => {
        if (str) {
          return colon
            ? `<span class="tok-k">${str}</span><span class="tok-p">${colon}</span>`
            : `<span class="tok-s">${str}</span>`;
        }
        if (punct) return `<span class="tok-p">${punct}</span>`;
        return m;
      }
    );
  }

  const cfgSeg = document.getElementById("cfg-seg");
  const cfgPre = document.getElementById("mcp-config-pre");
  const cfgCopyBtn = document.getElementById("mcp-copy-btn");
  const updateCfgSeg = bindIndicator(cfgSeg, ".seg-btn", '[aria-checked="true"]', ".seg-thumb");
  let activeCfg = "live";

  function renderCfg(key) {
    if (!mcpConfigs[key]) return;
    activeCfg = key;
    if (cfgPre) cfgPre.innerHTML = highlightJson(mcpConfigs[key]);
  }

  renderCfg("live");

  if (cfgSeg) {
    const btns = Array.from(cfgSeg.querySelectorAll(".seg-btn"));
    btns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-cfg");
        if (!mcpConfigs[key]) return;
        btns.forEach((b) => b.setAttribute("aria-checked", b === btn ? "true" : "false"));
        renderCfg(key);
        updateCfgSeg();
      });
    });
  }

  if (cfgCopyBtn) {
    cfgCopyBtn.addEventListener("click", () => {
      copyText(mcpConfigs[activeCfg], "Copied MCP JSON");
    });
  }

  /* 112 MCP Tools Search + Custom Category Menu + Expandable Inspector */
  const allTools = Array.isArray(window.SOLIS_MCP_TOOLS) ? window.SOLIS_MCP_TOOLS : [];
  const searchInput = document.getElementById("mcp-search");
  const catMenu = document.getElementById("cat-menu");
  const catTrigger = document.getElementById("cat-trigger");
  const catLabel = document.getElementById("cat-label");
  const catPop = document.getElementById("cat-pop");
  const hintSeg = document.getElementById("hint-seg");
  const updateHintSeg = bindIndicator(hintSeg, ".seg-btn", '[aria-checked="true"]', ".seg-thumb");
  const countEl = document.getElementById("mcp-count");
  const listEl = document.getElementById("mcp-tool-list");

  const catOrder = [
    "All",
    "Scene & CSG",
    "Quad & UV",
    "Render 2.0",
    "Paint & PBR",
    "Game Asset",
    "Rig & Anim",
    "Prefab & IK",
    "Morphs",
    "Physics",
    "Sculpt & Hair",
    "World",
    "Offline"
  ];

  function categorize(name) {
    if (["render", "scene_info", "diff"].includes(name)) return "Offline";
    if (name.startsWith("poly_") || name === "add_poly_mesh" || name === "add_quad_profile" || name === "add_curve_sweep" || name === "unwrap_uv_seams" || name === "transform_uv_island") return "Quad & UV";
    if (["set_sky", "add_light", "edit_light", "clear_lights", "set_post_process", "set_camera_lens", "render_turntable"].includes(name)) return "Render 2.0";
    if (name.startsWith("paint_pbr") || name.startsWith("paint_fill") || name.startsWith("paint_sample") || name.startsWith("paint_clear") || name.includes("smart_material") || name.includes("material_layers") || name === "bake_smart_textures" || name === "export_textured_glb" || name === "export_texture_pack") return "Paint & PBR";
    if (["decimate_mesh", "unwrap_uv", "bake_maps", "run_asset_pipeline", "export_game_asset"].includes(name)) return "Game Asset";
    if (name.includes("blendshapes") || name.includes("morph") || name.includes("import_glb_anim") || name.includes("retarget") || name === "export_character_glb") return "Morphs";
    if (["solve_ik", "add_socket", "attach_to_socket", "detach_rig_socket", "bake_anim_pack", "generate_colliders", "export_game_prefab"].includes(name)) return "Prefab & IK";
    if (name.includes("rig") || name.includes("skin") || name.includes("anim") || name.includes("keyframe") || name.includes("bone") || name.includes("pose") || name.includes("clip")) return "Rig & Anim";
    if (name.includes("physics") || name.includes("fracture") || name.includes("cloth") || name.includes("soft_body") || name.includes("fluid")) return "Physics";
    if (name.startsWith("sculpt_") || name.startsWith("hair_")) return "Sculpt & Hair";
    if (name.includes("terrain") || name.includes("scatter") || name.includes("level_blockout") || name === "export_world_glb") return "World";
    return "Scene & CSG";
  }

  let activeCat = "All";
  let activeHint = "all";
  let openTool = null;

  function setCatMenuOpen(open) {
    if (!catMenu || !catTrigger) return;
    catMenu.classList.toggle("open", open);
    catTrigger.setAttribute("aria-expanded", open ? "true" : "false");
  }

  function renderCatMenu() {
    if (!catPop) return;
    const counts = { All: allTools.length };
    allTools.forEach((t) => {
      const c = categorize(t.name);
      counts[c] = (counts[c] || 0) + 1;
    });
    catPop.innerHTML = catOrder.map((c) => {
      const label = c === "All" ? "All categories" : c;
      const sel = activeCat === c;
      return `<button class="cat-opt" type="button" role="option" aria-selected="${sel ? "true" : "false"}" data-cat-val="${escapeHtml(c)}">
        <span class="cat-opt-left"><span class="cat-opt-dot" aria-hidden="true"></span><span>${escapeHtml(label)}</span></span>
        <span class="cat-opt-num">${counts[c] || 0}</span>
      </button>`;
    }).join("");
    if (catLabel) catLabel.textContent = activeCat === "All" ? "All categories" : activeCat;
  }

  function selectCategory(val) {
    activeCat = val || "All";
    renderCatMenu();
    setCatMenuOpen(false);
    renderTools();
  }

  if (catTrigger && catPop) {
    catTrigger.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = !catMenu.classList.contains("open");
      setCatMenuOpen(willOpen);
      if (willOpen) {
        const cur = catPop.querySelector('[aria-selected="true"]');
        if (cur) cur.focus();
      }
    });

    catPop.addEventListener("click", (e) => {
      const opt = e.target.closest("[data-cat-val]");
      if (!opt) return;
      selectCategory(opt.getAttribute("data-cat-val"));
      catTrigger.focus();
    });

    catPop.addEventListener("keydown", (e) => {
      const opts = Array.from(catPop.querySelectorAll(".cat-opt"));
      const idx = opts.indexOf(document.activeElement);
      if (e.key === "Escape") {
        e.preventDefault();
        setCatMenuOpen(false);
        catTrigger.focus();
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        opts[(idx + 1) % opts.length].focus();
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        opts[(idx - 1 + opts.length) % opts.length].focus();
      } else if (e.key === "Home") {
        e.preventDefault();
        opts[0].focus();
      } else if (e.key === "End") {
        e.preventDefault();
        opts[opts.length - 1].focus();
      }
    });

    document.addEventListener("click", (e) => {
      if (catMenu && !catMenu.contains(e.target)) setCatMenuOpen(false);
    });
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") setCatMenuOpen(false);
    });
  }

  function resetFilters() {
    activeCat = "All";
    activeHint = "all";
    openTool = null;
    if (searchInput) searchInput.value = "";
    renderCatMenu();
    if (hintSeg) {
      hintSeg.querySelectorAll(".seg-btn").forEach((b) => {
        b.setAttribute("aria-checked", b.getAttribute("data-hint") === "all" ? "true" : "false");
      });
      updateHintSeg();
    }
    renderTools();
  }

  function renderTools() {
    if (!listEl) return;
    const q = (searchInput ? searchInput.value : "").trim().toLowerCase();
    const filtered = allTools.filter((t) => {
      if (activeCat !== "All" && categorize(t.name) !== activeCat) return false;
      if (activeHint === "ro" && !t.ro) return false;
      if (activeHint === "dest" && !t.dest) return false;
      if (q && !t.name.toLowerCase().includes(q) && !t.desc.toLowerCase().includes(q)) return false;
      return true;
    });

    if (countEl) countEl.textContent = `${filtered.length} / ${allTools.length}`;

    if (filtered.length === 0) {
      listEl.innerHTML = `<div class="tool-empty">
        <img class="mascot-empty" src="images/solis_mascot.webp" alt="Solis mascot" width="112" height="82" />
        <div>Nothing matched.<button type="button" id="reset-tools">Reset</button></div>
      </div>`;
      const rb = document.getElementById("reset-tools");
      if (rb) rb.addEventListener("click", resetFilters);
      return;
    }

    listEl.innerHTML = filtered.map((t) => {
      const isOpen = openTool === t.name;
      const flag = t.ro
        ? `<span class="tool-flag">read</span>`
        : t.dest
          ? `<span class="tool-flag dest">destructive</span>`
          : `<span class="tool-flag">write</span>`;
      const reqStr = Array.isArray(t.req) && t.req.length ? t.req.join(", ") : "none";
      return `<div class="tool-item${isOpen ? " open" : ""}" data-tool="${escapeHtml(t.name)}">
        <button class="tool-row" type="button" aria-expanded="${isOpen ? "true" : "false"}">
          <span class="tool-name">${escapeHtml(t.name)}</span>
          <span class="tool-desc">${escapeHtml(t.desc)}</span>
          ${flag}
        </button>
        <div class="tool-detail">
          <div class="tool-hints">
            <span class="hint-kv">req: <strong>${escapeHtml(reqStr)}</strong></span>
            <span class="hint-kv">readOnly: <strong>${t.ro ? "true" : "false"}</strong></span>
            <span class="hint-kv${t.dest ? " warn" : ""}">destructive: <strong>${t.dest ? "true" : "false"}</strong></span>
            <span class="hint-kv">idempotent: <strong>${t.idem ? "true" : "false"}</strong></span>
          </div>
          <button class="tool-copy-mini" type="button" data-copy-tool="${escapeHtml(t.name)}">Copy name</button>
        </div>
      </div>`;
    }).join("");
  }

  if (listEl) {
    listEl.addEventListener("click", (e) => {
      const copyBtn = e.target.closest("[data-copy-tool]");
      if (copyBtn) {
        const name = copyBtn.getAttribute("data-copy-tool");
        copyText(name, `Copied: ${name}`);
        return;
      }
      const row = e.target.closest(".tool-row");
      if (!row) return;
      const item = row.closest(".tool-item");
      if (!item) return;
      const name = item.getAttribute("data-tool");
      openTool = openTool === name ? null : name;
      listEl.querySelectorAll(".tool-item").forEach((el) => {
        const active = el.getAttribute("data-tool") === openTool;
        el.classList.toggle("open", active);
        const btn = el.querySelector(".tool-row");
        if (btn) btn.setAttribute("aria-expanded", active ? "true" : "false");
      });
    });
  }

  if (searchInput) {
    searchInput.addEventListener("input", renderTools);
    window.addEventListener("keydown", (e) => {
      if (e.key === "/" && document.activeElement !== searchInput && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) {
        e.preventDefault();
        searchInput.focus();
      }
    });
  }

  if (hintSeg) {
    const btns = Array.from(hintSeg.querySelectorAll(".seg-btn"));
    btns.forEach((btn) => {
      btn.addEventListener("click", () => {
        activeHint = btn.getAttribute("data-hint") || "all";
        btns.forEach((b) => b.setAttribute("aria-checked", b === btn ? "true" : "false"));
        updateHintSeg();
        renderTools();
      });
    });
  }

  /* Footer mascot tap easter egg */
  const mascotBtn = document.getElementById("mascot-btn");
  if (mascotBtn) {
    const quips = ["512 spp", "125 Mrays/s", "zero unwrap()", "Ctrl+Z ready", "18 MiB"];
    let qIdx = 0;
    mascotBtn.addEventListener("click", () => {
      mascotBtn.classList.remove("boop");
      void mascotBtn.offsetWidth;
      mascotBtn.classList.add("boop");
      setTimeout(() => mascotBtn.classList.remove("boop"), 280);
      showToast(quips[qIdx++ % quips.length]);
    });
  }

  renderCatMenu();
  renderTools();
})();
