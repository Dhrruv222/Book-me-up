/* Book Me Up — Three-Page Vanilla JavaScript Controller */

(() => {
  "use strict";

  const state = {
    currentPage: "upload",
    projectId: null,
    project: null,
    currentChapterIndex: 0,
    pollTimer: null,
    fontScale: 1.18,
  };

  // DOM References
  const pages = {
    upload: document.getElementById("page-upload"),
    characters: document.getElementById("page-characters"),
    reader: document.getElementById("page-reader"),
  };

  const navBtns = {
    upload: document.getElementById("nav-upload"),
    characters: document.getElementById("nav-characters"),
    reader: document.getElementById("nav-reader"),
  };

  const els = {
    brandLink: document.getElementById("brand-link"),
    modePillText: document.getElementById("mode-pill-text"),
    dropzone: document.getElementById("dropzone"),
    dropzoneTitle: document.getElementById("dropzone-title"),
    fileInput: document.getElementById("file-input"),
    uploadError: document.getElementById("upload-error"),
    btnTrySample: document.getElementById("btn-try-sample"),
    recentBooks: document.getElementById("recent-books"),
    recentGrid: document.getElementById("recent-grid"),

    ctxTitle: document.getElementById("ctx-book-title"),
    ctxAuthor: document.getElementById("ctx-book-author"),
    ctxOverview: document.getElementById("ctx-overview"),
    ctxWorldOverview: document.getElementById("ctx-world-overview"),
    btnOpenReader: document.getElementById("btn-open-reader"),
    progressStage: document.getElementById("progress-stage"),
    progressMessage: document.getElementById("progress-message"),
    progressPercent: document.getElementById("progress-percent"),
    progressFill: document.getElementById("progress-fill"),
    progressBarWrap: document.getElementById("progress-bar-wrap"),
    statCharacters: document.getElementById("stat-characters"),
    statScenes: document.getElementById("stat-scenes"),
    statCache: document.getElementById("stat-cache"),
    statConsistency: document.getElementById("stat-consistency"),
    characterGrid: document.getElementById("character-grid"),
    styleStrip: document.getElementById("style-strip"),
    styleArt: document.getElementById("style-art"),
    stylePalette: document.getElementById("style-palette"),
    styleLighting: document.getElementById("style-lighting"),
    locationGrid: document.getElementById("location-grid"),

    readerBookTitle: document.getElementById("reader-book-title"),
    readerChapterIndicator: document.getElementById("reader-chapter-indicator"),
    btnDownloadPdf: document.getElementById("btn-download-pdf"),
    readerLiveBanner: document.getElementById("reader-live-banner"),
    readerLiveText: document.getElementById("reader-live-text"),
    tocDrawer: document.getElementById("toc-drawer"),
    tocList: document.getElementById("toc-list"),
    btnToggleToc: document.getElementById("btn-toggle-toc"),
    btnCloseToc: document.getElementById("btn-close-toc"),
    chapterKicker: document.getElementById("chapter-kicker"),
    chapterHeading: document.getElementById("chapter-heading"),
    chapterBody: document.getElementById("chapter-body"),
    btnPrevChapter: document.getElementById("btn-prev-chapter"),
    btnNextChapter: document.getElementById("btn-next-chapter"),
    pagerStatus: document.getElementById("pager-status"),
    btnFontDec: document.getElementById("btn-font-dec"),
    btnFontInc: document.getElementById("btn-font-inc"),

    lightbox: document.getElementById("lightbox"),
    lightboxImg: document.getElementById("lightbox-img"),
    lightboxCaption: document.getElementById("lightbox-caption"),
    lightboxClose: document.getElementById("lightbox-close"),
  };

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text || "";
    return div.innerHTML;
  }

  function assetUrl(projectId, relPath) {
    return `/api/projects/${encodeURIComponent(projectId)}/assets/${relPath}`;
  }

  // ===================================================================
  // Navigation across the 3 Pages
  // ===================================================================
  function navigate(page, projectId = state.projectId, pushHistory = true) {
    if ((page === "characters" || page === "reader") && !projectId) {
      page = "upload";
    }
    state.currentPage = page;
    if (projectId) {
      state.projectId = projectId;
    }

    Object.entries(pages).forEach(([key, section]) => {
      const active = key === page;
      section.hidden = !active;
      section.classList.toggle("active", active);
    });

    Object.entries(navBtns).forEach(([key, btn]) => {
      btn.classList.toggle("active", key === page);
    });

    const hasProject = Boolean(state.projectId);
    navBtns.characters.disabled = !hasProject;
    navBtns.reader.disabled = !hasProject;

    if (pushHistory) {
      let url = "/";
      if (page === "characters" && state.projectId) {
        url = `/book/${state.projectId}/characters`;
      } else if (page === "reader" && state.projectId) {
        url = `/book/${state.projectId}/reader`;
      }
      if (window.location.pathname !== url) {
        window.history.pushState({ page, projectId: state.projectId }, "", url);
      }
    }

    if (page === "upload") {
      stopPolling();
      loadRecentBooks();
    } else if (state.projectId) {
      fetchAndRenderProject(state.projectId);
    }

    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function syncFromUrl() {
    const path = window.location.pathname;
    const mChars = path.match(/^\/book\/([^/]+)\/characters$/);
    const mRead = path.match(/^\/book\/([^/]+)\/reader$/);
    if (mChars) {
      navigate("characters", mChars[1], false);
    } else if (mRead) {
      navigate("reader", mRead[1], false);
    } else {
      navigate("upload", null, false);
    }
  }

  // ===================================================================
  // System Status & Recent Books
  // ===================================================================
  async function loadSystemStatus() {
    try {
      const res = await fetch("/api/system/status");
      if (!res.ok) return;
      const data = await res.json();
      const modeLabel =
        data.effective_mode === "live"
          ? `Live API • ${data.cv_backend}`
          : `Demo Mode ($0) • ${data.cv_backend}`;
      els.modePillText.textContent = modeLabel;
    } catch {
      els.modePillText.textContent = "Ready";
    }
  }

  async function loadRecentBooks() {
    try {
      const res = await fetch("/api/projects");
      if (!res.ok) return;
      const data = await res.json();
      const projects = data.projects || [];
      if (!projects.length) {
        els.recentBooks.hidden = true;
        return;
      }
      els.recentBooks.hidden = false;
      els.recentGrid.innerHTML = projects
        .slice(0, 6)
        .map(
          (p) => `
          <button type="button" class="recent-card" data-open-project="${escapeHtml(p.project_id)}">
            <div class="recent-card-title">${escapeHtml(p.title)}</div>
            <div class="recent-card-meta">${escapeHtml(p.author)}</div>
            <div class="recent-card-meta">${p.chapter_count} chapters • ${p.scene_count} scenes • ${p.percent}%</div>
          </button>
        `
        )
        .join("");

      els.recentGrid.querySelectorAll("[data-open-project]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const pid = btn.getAttribute("data-open-project");
          state.currentChapterIndex = 0;
          navigate("characters", pid);
        });
      });
    } catch {
      // Ignore silently on initial load
    }
  }

  // ===================================================================
  // Page 1: Upload & Sample Launch
  // ===================================================================
  function showUploadError(msg) {
    if (!msg) {
      els.uploadError.hidden = true;
      els.uploadError.textContent = "";
      return;
    }
    els.uploadError.hidden = false;
    els.uploadError.textContent = msg;
  }

  async function handleBookUpload(file) {
    if (!file) return;
    showUploadError("");
    const origLabel = els.dropzoneTitle.textContent;
    els.dropzoneTitle.textContent = `Uploading "${file.name}"…`;

    const form = new FormData();
    form.append("file", file);

    try {
      const res = await fetch("/api/projects/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Upload failed.");
      }
      state.currentChapterIndex = 0;
      navigate("characters", data.project_id);
    } catch (err) {
      showUploadError(err.message || "Could not process the uploaded file.");
    } finally {
      els.dropzoneTitle.textContent = origLabel;
      els.fileInput.value = "";
    }
  }

  async function launchSampleBook() {
    showUploadError("");
    els.btnTrySample.disabled = true;
    const prev = els.btnTrySample.innerHTML;
    els.btnTrySample.textContent = "Opening sample book…";
    try {
      const res = await fetch("/api/projects/sample", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Could not start sample book.");
      state.currentChapterIndex = 0;
      navigate("characters", data.project_id);
    } catch (err) {
      showUploadError(err.message);
    } finally {
      els.btnTrySample.disabled = false;
      els.btnTrySample.innerHTML = prev;
    }
  }

  // ===================================================================
  // Live Polling & Project Hydration
  // ===================================================================
  function stopPolling() {
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
  }

  async function fetchAndRenderProject(projectId) {
    stopPolling();
    try {
      const res = await fetch(`/api/projects/${encodeURIComponent(projectId)}`);
      if (!res.ok) return;
      const project = await res.json();
      state.project = project;

      renderCharactersPage(project);
      renderReaderPage(project);

      const stage = project.progress?.stage;
      if (stage && stage !== "completed" && stage !== "failed" && state.currentPage !== "upload") {
        state.pollTimer = setTimeout(() => fetchAndRenderProject(projectId), 1100);
      }
    } catch {
      if (state.currentPage !== "upload") {
        state.pollTimer = setTimeout(() => fetchAndRenderProject(projectId), 2000);
      }
    }
  }

  // ===================================================================
  // Page 2: Characters & Context Rendering
  // ===================================================================
  function formatStageLabel(stage) {
    const labels = {
      queued: "Queued",
      parsing: "Parsing",
      analyzing_book: "Reading Book",
      generating_characters: "Character Identities",
      selecting_scenes: "Directing Scenes",
      illustrating_scenes: "Illustrating",
      completed: "Complete",
      failed: "Error",
    };
    return labels[stage] || stage;
  }

  function renderCharactersPage(project) {
    els.ctxTitle.textContent = project.title || "Untitled Book";
    els.ctxAuthor.textContent = project.author ? `by ${project.author}` : "";

    const prog = project.progress || {};
    const pct = prog.percent ?? 0;
    els.progressStage.textContent = formatStageLabel(prog.stage);
    els.progressStage.classList.toggle("done", prog.stage === "completed");
    els.progressMessage.textContent = prog.message || "";
    els.progressPercent.textContent = `${pct}%`;
    els.progressFill.style.width = `${pct}%`;
    els.progressBarWrap.setAttribute("aria-valuenow", String(pct));

    const totalCached = (project.characters || []).reduce(
      (acc, c) => acc + (c.cached_references ? c.cached_references.length : 0),
      0
    );
    const verifiedScenes = (project.scenes || []).filter((s) => s.verification);
    const avgScore = verifiedScenes.length
      ? Math.round(
          (verifiedScenes.reduce((sum, s) => sum + s.verification.overall_score, 0) /
            verifiedScenes.length) *
            100
        )
      : null;

    els.statCharacters.textContent = `Characters: ${prog.characters_completed || 0} / ${prog.characters_total || (project.characters || []).length}`;
    els.statScenes.textContent = `Illustrations: ${prog.scenes_completed || 0} / ${prog.scenes_total || (project.scenes || []).length}`;
    els.statCache.textContent = `Geometry Cache: ${totalCached} view${totalCached === 1 ? "" : "s"}`;
    els.statConsistency.textContent = `Consistency: ${avgScore !== null ? avgScore + "%" : "—"}`;

    els.ctxOverview.textContent =
      project.spoiler_safe_overview ||
      "Nemotron is reading the book to craft a spoiler-safe overview…";

    // Characters Grid
    const chars = project.characters || [];
    if (!chars.length) {
      els.characterGrid.innerHTML = `<div class="empty-shimmer">Discovering recurring characters from the narrative…</div>`;
    } else {
      els.characterGrid.innerHTML = chars
        .map((c) => {
          const portraitHtml = c.canonical_portrait_path
            ? `<img src="${assetUrl(project.project_id, c.canonical_portrait_path)}" alt="Portrait of ${escapeHtml(c.name)}" loading="lazy" />`
            : `<div class="portrait-placeholder">Generating canonical portrait…</div>`;

          const cacheCount = (c.cached_references || []).length;
          const badgeText = c.canonical_portrait_path
            ? `Identity Locked • ${cacheCount} cached angle${cacheCount === 1 ? "" : "s"}`
            : "Pending Identity";

          const tags = (c.distinguishing_features || [])
            .slice(0, 3)
            .map((t) => `<span class="trait-tag">${escapeHtml(t)}</span>`)
            .join("");

          const desc = c.spoiler_safe_description || c.permanent_physical_traits || "";

          return `
            <article class="character-card">
              <div class="character-portrait-wrap">
                ${portraitHtml}
                <span class="identity-badge">${escapeHtml(badgeText)}</span>
              </div>
              <div class="character-body">
                <div class="character-name-row">
                  <h3 class="character-name">${escapeHtml(c.name)}</h3>
                  <span class="character-role">${escapeHtml(c.is_human ? c.role : c.species_or_type)}</span>
                </div>
                <p class="character-desc">${escapeHtml(desc)}</p>
                ${tags ? `<div class="trait-tags">${tags}</div>` : ""}
              </div>
            </article>
          `;
        })
        .join("");
    }

    // World & Style Context
    els.ctxWorldOverview.textContent = project.world_overview || "";
    const sb = project.style_bible;
    if (sb && sb.art_direction) {
      els.styleStrip.hidden = false;
      els.styleArt.textContent = sb.art_direction;
      els.stylePalette.textContent = sb.color_palette;
      els.styleLighting.textContent = sb.lighting_style;
    }

    const locs = project.locations || [];
    els.locationGrid.innerHTML = locs
      .map(
        (loc) => `
        <article class="location-card">
          <h3 class="location-name">${escapeHtml(loc.name)}</h3>
          <p class="location-desc">${escapeHtml(loc.description)}</p>
          ${loc.lighting_motif ? `<div class="location-light">${escapeHtml(loc.lighting_motif)}</div>` : ""}
        </article>
      `
      )
      .join("");
  }

  // ===================================================================
  // Page 3: Illustrated Reader Rendering (100% Verbatim Text)
  // ===================================================================
  function renderReaderPage(project) {
    const chapters = project.chapters || [];
    if (!chapters.length) return;

    if (state.currentChapterIndex >= chapters.length) {
      state.currentChapterIndex = 0;
    }

    els.readerBookTitle.textContent = project.title;
    els.btnDownloadPdf.href = `/api/projects/${encodeURIComponent(project.project_id)}/export/pdf`;

    const stage = project.progress?.stage;
    const isBusy = stage && stage !== "completed" && stage !== "failed";
    els.readerLiveBanner.hidden = !isBusy;
    if (isBusy) {
      els.readerLiveText.textContent = `${project.progress.message} (${project.progress.percent}%)`;
    }

    // Build scene counts per chapter
    const scenesByChapter = new Map();
    (project.scenes || []).forEach((s) => {
      if (!s.image_path) return;
      if (!scenesByChapter.has(s.chapter_index)) scenesByChapter.set(s.chapter_index, []);
      scenesByChapter.get(s.chapter_index).push(s);
    });

    // Table of Contents
    els.tocList.innerHTML = chapters
      .map((ch, idx) => {
        const count = (scenesByChapter.get(ch.index) || []).length;
        return `
          <li>
            <button type="button" class="toc-item ${idx === state.currentChapterIndex ? "active" : ""}" data-ch-idx="${idx}">
              <span>${escapeHtml(ch.title)}</span>
              ${count ? `<span class="toc-illu-count">${count} ✦</span>` : ""}
            </button>
          </li>
        `;
      })
      .join("");

    els.tocList.querySelectorAll("[data-ch-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.currentChapterIndex = Number(btn.getAttribute("data-ch-idx"));
        renderReaderPage(state.project);
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });

    // Render active chapter verbatim + seamlessly embedded illustrations
    const chapter = chapters[state.currentChapterIndex];
    els.readerChapterIndicator.textContent = `${chapter.title} (${state.currentChapterIndex + 1} of ${chapters.length})`;
    els.chapterKicker.textContent = `Chapter ${state.currentChapterIndex + 1} of ${chapters.length}`;
    els.chapterHeading.textContent = chapter.title;

    const chapterScenes = scenesByChapter.get(chapter.index) || [];
    const anchorMap = new Map();
    chapterScenes.forEach((sc) => {
      if (!anchorMap.has(sc.after_paragraph_index)) anchorMap.set(sc.after_paragraph_index, []);
      anchorMap.get(sc.after_paragraph_index).push(sc);
    });

    const htmlChunks = [];
    (chapter.paragraphs || []).forEach((p) => {
      htmlChunks.push(`<p class="book-paragraph">${escapeHtml(p.text).replace(/\n/g, "<br/>")}</p>`);
      const attached = anchorMap.get(p.index) || [];
      attached.forEach((sc) => {
        const imgSrc = assetUrl(project.project_id, sc.image_path);
        const capText = sc.caption || sc.title;
        htmlChunks.push(`
          <figure class="scene-figure">
            <img
              src="${imgSrc}"
              alt="${escapeHtml(sc.title)}"
              loading="lazy"
              data-lightbox-src="${imgSrc}"
              data-lightbox-cap="${escapeHtml(sc.title + (sc.caption ? " — " + sc.caption : ""))}"
            />
            <figcaption>
              <span class="fig-title">${escapeHtml(sc.title)}</span>
              ${escapeHtml(capText)}
            </figcaption>
          </figure>
        `);
      });
    });

    els.chapterBody.innerHTML = htmlChunks.join("");
    els.chapterBody.querySelectorAll("[data-lightbox-src]").forEach((img) => {
      img.addEventListener("click", () => {
        openLightbox(
          img.getAttribute("data-lightbox-src"),
          img.getAttribute("data-lightbox-cap")
        );
      });
    });

    // Chapter pager
    els.btnPrevChapter.disabled = state.currentChapterIndex === 0;
    els.btnNextChapter.disabled = state.currentChapterIndex >= chapters.length - 1;
    els.pagerStatus.textContent = `Chapter ${state.currentChapterIndex + 1} of ${chapters.length}`;
  }

  // ===================================================================
  // Lightbox & Reader Comfort Preferences
  // ===================================================================
  function openLightbox(src, caption) {
    els.lightboxImg.src = src;
    els.lightboxCaption.textContent = caption || "";
    els.lightbox.hidden = false;
  }

  function closeLightbox() {
    els.lightbox.hidden = true;
    els.lightboxImg.src = "";
  }

  function setReadingTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    document.querySelectorAll("[data-theme-choice]").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-theme-choice") === theme);
    });
    try {
      localStorage.setItem("bmu_theme", theme);
    } catch {}
  }

  function adjustFontSize(delta) {
    state.fontScale = Math.max(0.95, Math.min(1.5, Number((state.fontScale + delta).toFixed(2))));
    document.documentElement.style.setProperty("--reader-font-size", `${state.fontScale}rem`);
  }

  // ===================================================================
  // Event Wiring
  // ===================================================================
  function bindEvents() {
    els.brandLink.addEventListener("click", (e) => {
      e.preventDefault();
      navigate("upload");
    });

    navBtns.upload.addEventListener("click", () => navigate("upload"));
    navBtns.characters.addEventListener("click", () => navigate("characters"));
    navBtns.reader.addEventListener("click", () => navigate("reader"));
    els.btnOpenReader.addEventListener("click", () => navigate("reader"));

    // Upload dropzone
    els.dropzone.addEventListener("click", () => els.fileInput.click());
    els.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        els.fileInput.click();
      }
    });
    els.fileInput.addEventListener("change", () => {
      if (els.fileInput.files && els.fileInput.files[0]) {
        handleBookUpload(els.fileInput.files[0]);
      }
    });
    ["dragenter", "dragover"].forEach((evt) => {
      els.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      els.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.dropzone.classList.remove("dragover");
      });
    });
    els.dropzone.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) handleBookUpload(file);
    });

    els.btnTrySample.addEventListener("click", launchSampleBook);

    // Reader controls
    els.btnToggleToc.addEventListener("click", () => els.tocDrawer.classList.toggle("collapsed"));
    els.btnCloseToc.addEventListener("click", () => els.tocDrawer.classList.add("collapsed"));
    els.btnPrevChapter.addEventListener("click", () => {
      if (state.currentChapterIndex > 0) {
        state.currentChapterIndex -= 1;
        renderReaderPage(state.project);
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    });
    els.btnNextChapter.addEventListener("click", () => {
      if (state.project && state.currentChapterIndex < state.project.chapters.length - 1) {
        state.currentChapterIndex += 1;
        renderReaderPage(state.project);
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    });

    document.querySelectorAll("[data-theme-choice]").forEach((btn) => {
      btn.addEventListener("click", () => setReadingTheme(btn.getAttribute("data-theme-choice")));
    });
    els.btnFontDec.addEventListener("click", () => adjustFontSize(-0.08));
    els.btnFontInc.addEventListener("click", () => adjustFontSize(0.08));

    els.lightboxClose.addEventListener("click", closeLightbox);
    els.lightbox.addEventListener("click", (e) => {
      if (e.target === els.lightbox) closeLightbox();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !els.lightbox.hidden) closeLightbox();
    });

    window.addEventListener("popstate", syncFromUrl);
  }

  // Init
  try {
    const savedTheme = localStorage.getItem("bmu_theme");
    if (savedTheme) setReadingTheme(savedTheme);
  } catch {}

  bindEvents();
  loadSystemStatus();
  syncFromUrl();
})();
