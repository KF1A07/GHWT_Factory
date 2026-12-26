/* GHWT_Factory — Skeuomorphic Hardware Deck Controller */
(() => {
  "use strict";

  const STAGE_ORDER = [
    "00_intake",
    "01_stems_and_tempo",
    "02_chart_instruments",
    "03_chart_vocals",
    "04_merge_and_validate",
    "05_build_reaper",
  ];
  const STEM_KEYS = ["song", "vocals", "guitar", "bass", "drums", "other"];

  const state = {
    songs: [],
    selectedSlug: null,
    selectedDetail: null,
    jobRunning: false,
    config: null,
    // Web Audio 6-stem sample-locked engine (AudioBufferSourceNode)
    audioCtx: null,
    analyser: null,
    stems: {}, // key -> { url, buffer: AudioBuffer|null, source: AudioBufferSourceNode|null, gain: GainNode|null, level, muted, solo }
    loadedStemsSlug: null,
    loadedStemCount: 0,
    stemsDecodePromise: null,
    stemsLoadGen: 0,
    isPlaying: false,
    playStartCtxTime: 0,
    playOffsetSec: 0,
    playbackRate: 1.0,
    shuttleSpeed: 0, // 0 = off, <0 = reverse shuttle (-1, -2, -4)
    _shuttleLastMs: 0,
    _keysDown: new Set(),
    durationSec: 0,
    isScrubbing: false,
    // Pending dropped files & modal state
    droppedAudioFile: null,
    droppedMidiFile: null,
    editingSlug: null,
    pendingDeleteSlug: null,
    vocalPhrases: [],
    lastKaraokeIdx: -1,
    // In-Game GHWT Highway Previewer & Interactive Piano-Roll Editor state
    chartData: null,
    chartSlug: null,
    chartUpdatedAt: null,
    previewInst: "guitar",
    previewDiff: "hard",
    previewSpeed: 1.0,
    previewMode: "highway", // "highway" | "editor" | "split"
    // Library browser filters & batch selection
    songCategory: "active",
    songSearch: "",
    songSort: "default",
    selectedSlugs: new Set(),
    // Sequential Job Queue
    queue: { running: false, current: null, pending: [], history: [] },
    // Dynamic Re-Lookup tracking
    intakeLoadedArtist: "",
    intakeLoadedTitle: "",
    lastQuickSearch: null,
    // Interactive Note Editor working state
    editorNotes: [],
    editorSelected: new Set(),
    editorUndoStack: [],
    editorRedoStack: [],
    editorDirty: false,
    editorDraftRestored: false,
    editorLoadedKey: null,
    editorDrafts: new Map(),
    editorSessionHistory: new Map(),
    editorTool: "draw", // "select" | "draw" | "blade" | "track_fwd"
    editorKeymap: (typeof localStorage !== "undefined" && localStorage.getItem("ghwt_ed_keymap")) || "davinci",
    editorSnapEnabled: (typeof localStorage === "undefined" || localStorage.getItem("ghwt_ed_snap_on") !== "0"),
    editorLoopIO: false,
    editorMarkers: [],
    editorMarkersSlug: null,
    _editingMarkerId: null,
    _editingMarkerColor: "#4da3ff",
    editorClipboard: [],
    editorMarquee: null,
    editorShowWaveform: (typeof localStorage === "undefined" || localStorage.getItem("ghwt_ed_waveform_on") !== "0"),
    editorWaveformStem: (typeof localStorage !== "undefined" && localStorage.getItem("ghwt_ed_waveform_stem")) || "auto",
    editorCascadeMode: (typeof localStorage !== "undefined" && localStorage.getItem("ghwt_ed_cascade_mode")) || "hard",
    editorMarkTooClose: (typeof localStorage !== "undefined" && localStorage.getItem("ghwt_ed_mark_close") === "1"),
    _lastCloseJumpTick: -1,
    _lastCloseBadgeKey: "",
    waveformCache: new Map(),
    waveformInflight: new Set(),
    editorScrollSec: 0,
    editorZoomPxPerSec: 150,
    editorSnapTicks: 120,
    editorFollowPlayhead: true,
    editorRegStartSec: null,
    editorRegEndSec: null,
    editorTiming: null,
    editorTimingDraft: null,
    editorTimingDirty: false,
    editorDrag: null,
    // Private Ideas & Feedback Pad
    ideasItems: [],
    ideasSync: null,
    ideasFilter: "open",
    ideasSyncing: false,
  };

  const STAGE_FRIENDLY = {
    "00_intake": "Step 1/6: Reading audio, lyrics & chords",
    "01_stems_and_tempo": "Step 2/6: Separating Vocals, Guitar, Bass & Drums (GPU)",
    "02_chart_instruments": "Step 3/6: Charting Guitar, Bass & Drums MIDI",
    "03_chart_vocals": "Step 4/6: Aligning & Pitch-Tracking Vocals (GPU)",
    "04_merge_and_validate": "Step 5/6: Merging & Validating notes.mid",
    "05_build_reaper": "Step 6/6: Building REAPER (.rpp) Project",
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function fmtMMSS(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const m = Math.floor(s / 60);
    const r = Math.floor(s % 60);
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  async function apiGet(url) {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  async function apiPost(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const rawMsg = data.error || data.message || `HTTP ${res.status}`;
      if (String(rawMsg).toLowerCase().includes("unknown api endpoint")) {
        throw new Error("OUTDATED SERVER ON PORT 7860 — Double-click Launch_GHWT_Factory.bat to load the updated backend!");
      }
      throw new Error(rawMsg);
    }
    return data;
  }

  function setVfdLine(text) {
    $("#vfdStatusLine").textContent = `> ${text}`;
  }

  // ==================== SKIN SWITCHER ====================
  function applySkin(skin) {
    document.documentElement.setAttribute("data-theme", skin);
    localStorage.setItem("ghwt_skin", skin);
    $$(".skin-btn").forEach((b) => b.classList.toggle("active", b.dataset.skin === skin));
  }

  $$(".skin-btn").forEach((btn) => {
    btn.addEventListener("click", () => applySkin(btn.dataset.skin));
  });
  applySkin(localStorage.getItem("ghwt_skin") || "chrome");

  // ==================== CRT TABS ====================
  function switchTab(tabName) {
    $$(".hw-tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === tabName));
    $$(".crt-pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${tabName}`));
    if (tabName === "preview" && state.selectedSlug && (!state.chartData || state.chartSlug !== state.selectedSlug)) {
      loadChartPreview(state.selectedSlug);
    }
  }
  $$(".hw-tab").forEach((tab) => {
    tab.addEventListener("click", () => switchTab(tab.dataset.tab));
  });

  // ==================== MACHINED ROTARY KNOBS ====================
  function updateKnobVisual(unitEl, val) {
    const min = parseFloat(unitEl.dataset.min);
    const max = parseFloat(unitEl.dataset.max);
    const step = parseFloat(unitEl.dataset.step);
    const clamped = Math.max(min, Math.min(max, Math.round(val / step) * step));
    const fixed = step < 1 ? clamped.toFixed(1) : String(Math.round(clamped));
    unitEl.dataset.value = fixed;

    const frac = (clamped - min) / (max - min);
    const deg = -135 + frac * 270;
    const dial = unitEl.querySelector(".knob-dial");
    dial.style.transform = `rotate(${deg}deg)`;
    unitEl.querySelector(".knob-val").textContent = `${fixed}${unitEl.dataset.unit || ""}`;

    const pips = unitEl.querySelectorAll(".knob-pips i");
    const litCount = Math.max(1, Math.round(frac * pips.length));
    pips.forEach((p, i) => p.classList.toggle("lit", i < litCount));
  }

  function initKnobs() {
    $$(".knob-unit").forEach((unit) => {
      updateKnobVisual(unit, parseFloat(unit.dataset.value));
      const dial = unit.querySelector(".knob-dial");

      // Mouse wheel
      dial.addEventListener("wheel", (e) => {
        e.preventDefault();
        const step = parseFloat(unit.dataset.step);
        const cur = parseFloat(unit.dataset.value);
        updateKnobVisual(unit, cur + (e.deltaY < 0 ? step : -step));
      });

      // Vertical drag
      dial.addEventListener("mousedown", (e) => {
        e.preventDefault();
        const startY = e.clientY;
        const startVal = parseFloat(unit.dataset.value);
        const min = parseFloat(unit.dataset.min);
        const max = parseFloat(unit.dataset.max);
        const onMove = (ev) => {
          const dy = startY - ev.clientY;
          const next = startVal + (dy / 90) * (max - min);
          updateKnobVisual(unit, next);
        };
        const onUp = () => {
          window.removeEventListener("mousemove", onMove);
          window.removeEventListener("mouseup", onUp);
        };
        window.addEventListener("mousemove", onMove);
        window.addEventListener("mouseup", onUp);
      });
    });
  }

  // ==================== WEB AUDIO 6-STEM SAMPLE-LOCKED MIXER ENGINE ====================
  function ensureAudioContext() {
    if (!state.audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new AC();
      state.analyser = state.audioCtx.createAnalyser();
      state.analyser.fftSize = 256;
      state.analyser.smoothingTimeConstant = 0.78;
      state.analyser.connect(state.audioCtx.destination);
    }
    if (state.audioCtx.state === "suspended") {
      state.audioCtx.resume();
    }
  }

  function stopSourceNodes() {
    Object.values(state.stems).forEach((s) => {
      if (s.source) {
        try {
          s.source.onended = null;
          s.source.stop();
          s.source.disconnect();
        } catch (_) {}
        s.source = null;
      }
    });
  }

  function getPlaybackPositionSec() {
    if (!state.isPlaying || !state.audioCtx) return state.playOffsetSec;
    const elapsed = Math.max(0, state.audioCtx.currentTime - state.playStartCtxTime);
    const rate = Math.max(0.25, Number(state.playbackRate) || 1.0);
    return Math.min(state.durationSec || (state.playOffsetSec + elapsed * rate), state.playOffsetSec + elapsed * rate);
  }

  function updateShuttleBadge() {
    const el = $("#edShuttleBadge");
    if (!el) return;
    el.classList.remove("fwd", "rev");
    if (state.shuttleSpeed < 0) {
      el.textContent = `\u25C2\u25C2 ${state.shuttleSpeed}x`;
      el.classList.add("rev");
    } else if (state.isPlaying) {
      const r = Number(state.playbackRate) || 1.0;
      const lbl = Number.isInteger(r) ? `${r}.0x` : `${r}x`;
      el.textContent = `\u25B8 ${lbl}`;
      el.classList.add("fwd");
    } else {
      el.textContent = "1.0x";
    }
  }

  function setForwardPlaybackRate(nextRate) {
    const rate = Math.max(0.5, Math.min(2.0, Number(nextRate) || 1.0));
    if (state.isPlaying && state.audioCtx) {
      state.playOffsetSec = getPlaybackPositionSec();
      state.playStartCtxTime = state.audioCtx.currentTime;
      for (const s of Object.values(state.stems)) {
        if (s.source && s.source.playbackRate) {
          try {
            s.source.playbackRate.setValueAtTime(rate, state.audioCtx.currentTime);
          } catch (_) {}
        }
      }
    }
    state.playbackRate = rate;
    updateShuttleBadge();
  }

  const SHUTTLE_FWD_STEPS = [1.0, 1.25, 1.5, 2.0];
  const SHUTTLE_REV_STEPS = [-1, -2, -4];

  function shuttleForward() {
    state.shuttleSpeed = 0;
    if (!state.isPlaying) {
      state.playbackRate = 1.0;
      playAudio();
      return;
    }
    const idx = SHUTTLE_FWD_STEPS.findIndex((v) => Math.abs(v - state.playbackRate) < 0.01);
    const next = SHUTTLE_FWD_STEPS[Math.min(SHUTTLE_FWD_STEPS.length - 1, idx >= 0 ? idx + 1 : 1)];
    setForwardPlaybackRate(next);
  }

  function shuttlePause() {
    const wasActive = state.isPlaying || state.shuttleSpeed !== 0;
    state.shuttleSpeed = 0;
    state.playbackRate = 1.0;
    if (state.isPlaying) pauseAudio();
    else updateShuttleBadge();
    if (wasActive) setVfdLine("SHUTTLE PAUSED (1.0x)");
  }

  function shuttleReverse() {
    if (!Object.values(state.stems).length) return;
    if (state.isPlaying) pauseAudio();
    state.playbackRate = 1.0;
    const idx = SHUTTLE_REV_STEPS.indexOf(state.shuttleSpeed);
    state.shuttleSpeed = SHUTTLE_REV_STEPS[Math.min(SHUTTLE_REV_STEPS.length - 1, idx >= 0 ? idx + 1 : 0)];
    state._shuttleLastMs = performance.now();
    updateShuttleBadge();
  }

  function stepBySnap(dir) {
    state.shuttleSpeed = 0;
    if (state.isPlaying) pauseAudio();
    const step = Math.max(15, state.editorSnapTicks || 120);
    const curTick = secToTick(getPlaybackPositionSec());
    const nextTick = Math.max(0, curTick + (dir < 0 ? -step : step));
    seekToSeconds(tickToSec(nextTick), false);
    updateShuttleBadge();
  }

  function unloadStems() {
    state.stemsLoadGen += 1;
    stopSourceNodes();
    Object.values(state.stems).forEach((s) => {
      try {
        if (s.gain) s.gain.disconnect();
      } catch (_) {}
    });
    state.stems = {};
    state.loadedStemsSlug = null;
    state.loadedStemCount = 0;
    state.stemsDecodePromise = null;
    state.isPlaying = false;
    state.playOffsetSec = 0;
    state.durationSec = 0;
    $("#btnPlayPause").innerHTML = "&#9654;";
    $("#timeReadout").textContent = "00:00";
    $("#scrubDur").textContent = "00:00";
    $("#scrubCur").textContent = "00:00";
    $("#audioScrub").value = 0;
  }

  function applyMixerGains() {
    const anySolo = Object.values(state.stems).some((s) => s.solo);
    for (const [key, s] of Object.entries(state.stems)) {
      const audible = anySolo ? s.solo : !s.muted;
      const target = audible ? s.level : 0.0;
      if (s.gain && state.audioCtx) {
        s.gain.gain.setTargetAtTime(target, state.audioCtx.currentTime, 0.015);
      }
      const strip = $(`.fader-strip[data-stem="${key}"]`);
      if (strip) {
        strip.querySelector(".mute-btn").classList.toggle("active", s.muted);
        strip.querySelector(".solo-btn").classList.toggle("active", s.solo);
      }
    }
  }

  function loadSongStems(slug, stemFiles) {
    unloadStems();
    state.loadedStemsSlug = slug;
    state.loadedStemCount = (stemFiles && stemFiles.length) || 0;
    $("#stemsReadyTag").textContent = `${state.loadedStemCount} STEMS`;
    if (!stemFiles || stemFiles.length === 0) return;

    const available = new Set(stemFiles.map((f) => f.replace(/\.wav$/i, "")));
    STEM_KEYS.forEach((key) => {
      const strip = $(`.fader-strip[data-stem="${key}"]`);
      const hasStem = available.has(key);
      if (strip) strip.style.opacity = hasStem ? "1" : "0.35";
      if (!hasStem) return;

      const sliderVal = strip ? parseFloat(strip.querySelector(".v-fader").value) / 100 : 0.85;
      const defaultMuted = key === "song";

      state.stems[key] = {
        url: `/api/stems/${encodeURIComponent(slug)}/${key}.wav`,
        buffer: null,
        source: null,
        gain: null,
        level: sliderVal,
        muted: defaultMuted,
        solo: false,
      };
    });

    if (state.selectedDetail && state.selectedDetail.duration_sec) {
      state.durationSec = Number(state.selectedDetail.duration_sec) || 0;
      $("#scrubDur").textContent = fmtMMSS(state.durationSec);
    }

    for (const [key, s] of Object.entries(state.stems)) {
      const strip = $(`.fader-strip[data-stem="${key}"]`);
      if (strip) {
        strip.querySelector(".mute-btn").classList.toggle("active", s.muted);
        strip.querySelector(".solo-btn").classList.toggle("active", s.solo);
      }
    }
  }

  async function ensureStemsDecoded() {
    const entries = Object.entries(state.stems);
    if (!entries.length) return false;
    if (entries.every(([, s]) => s.buffer !== null)) return true;
    if (state.stemsDecodePromise) return state.stemsDecodePromise;

    ensureAudioContext();
    const myGen = state.stemsLoadGen;
    setVfdLine(`SYNCING ${entries.length} STEMS FOR SAMPLE-ACCURATE PLAYBACK...`);

    state.stemsDecodePromise = (async () => {
      let decodedCount = 0;
      await Promise.all(
        entries.map(async ([, s]) => {
          const resp = await fetch(s.url, { cache: "no-store" });
          if (!resp.ok) throw new Error(`Stem fetch failed (${resp.status})`);
          const arrBuf = await resp.arrayBuffer();
          if (myGen !== state.stemsLoadGen) return;
          const audioBuf = await state.audioCtx.decodeAudioData(arrBuf);
          if (myGen !== state.stemsLoadGen) return;
          s.buffer = audioBuf;
          decodedCount += 1;
          if (!s.gain) {
            s.gain = state.audioCtx.createGain();
            s.gain.connect(state.analyser);
          }
          state.durationSec = Math.max(state.durationSec, audioBuf.duration || 0);
        })
      );
      if (myGen !== state.stemsLoadGen) return false;
      $("#scrubDur").textContent = fmtMMSS(state.durationSec);
      applyMixerGains();
      setVfdLine(`SAMPLE-LOCKED: ${decodedCount} STEMS READY (0.00ms DRIFT).`);
      return decodedCount > 0;
    })()
      .catch((err) => {
        setVfdLine(`STEM DECODE ERROR: ${err.message}`);
        return false;
      })
      .finally(() => {
        if (myGen === state.stemsLoadGen) state.stemsDecodePromise = null;
      });

    return state.stemsDecodePromise;
  }

  async function playAudio() {
    const entries = Object.values(state.stems);
    if (!entries.length) {
      setVfdLine("NO STEMS LOADED FOR THIS SONG YET — CLICK 'CONVERT SONG' FIRST.");
      return;
    }
    ensureAudioContext();
    const ready = await ensureStemsDecoded();
    if (!ready) return;

    stopSourceNodes();
    state.shuttleSpeed = 0;
    if (state.durationSec > 0 && state.playOffsetSec >= state.durationSec - 0.05) {
      state.playOffsetSec = 0;
    }

    // Schedule ALL 6 stems on the exact same Web Audio hardware clock timestamp -> 0.000ms drift!
    const offset = Math.max(0, state.playOffsetSec);
    const startAt = state.audioCtx.currentTime + 0.04;
    const rate = Math.max(0.25, Number(state.playbackRate) || 1.0);
    let leadAttached = false;

    for (const s of Object.values(state.stems)) {
      if (!s.buffer) continue;
      if (!s.gain) {
        s.gain = state.audioCtx.createGain();
        s.gain.connect(state.analyser);
      }
      const src = state.audioCtx.createBufferSource();
      src.buffer = s.buffer;
      src.playbackRate.value = rate;
      src.connect(s.gain);
      if (!leadAttached) {
        leadAttached = true;
        src.onended = () => {
          if (state.isPlaying && getPlaybackPositionSec() >= state.durationSec - 0.15) {
            stopAudio();
          }
        };
      }
      src.start(startAt, Math.min(offset, Math.max(0, s.buffer.duration - 0.01)));
      s.source = src;
    }

    applyMixerGains();
    state.playStartCtxTime = startAt;
    state.isPlaying = true;
    $("#btnPlayPause").innerHTML = "&#10074;&#10074;";
    updateShuttleBadge();
  }

  function pauseAudio() {
    if (state.isPlaying) {
      state.playOffsetSec = getPlaybackPositionSec();
    }
    stopSourceNodes();
    state.isPlaying = false;
    state.shuttleSpeed = 0;
    $("#btnPlayPause").innerHTML = "&#9654;";
    updateShuttleBadge();
  }

  function stopAudio() {
    stopSourceNodes();
    state.isPlaying = false;
    state.shuttleSpeed = 0;
    state.playbackRate = 1.0;
    state.playOffsetSec = 0;
    $("#btnPlayPause").innerHTML = "&#9654;";
    $("#timeReadout").textContent = "00:00";
    $("#scrubCur").textContent = "00:00";
    $("#audioScrub").value = 0;
    updateShuttleBadge();
  }

  function seekToSeconds(sec, autoPlay = false, soloStem = null) {
    const entries = Object.values(state.stems);
    if (!entries.length) return;
    const t = Math.max(0, Math.min(state.durationSec || 9999, sec));
    if (soloStem && state.stems[soloStem]) {
      for (const [k, s] of Object.entries(state.stems)) {
        s.solo = k === soloStem;
      }
    }
    const wasPlaying = state.isPlaying;
    state.playOffsetSec = t;
    $("#timeReadout").textContent = fmtMMSS(t);
    $("#scrubCur").textContent = fmtMMSS(t);
    if (state.durationSec > 0) {
      $("#audioScrub").value = Math.min(1000, Math.round((t / state.durationSec) * 1000));
    }
    updateLiveKaraoke(t);

    if (autoPlay || wasPlaying) {
      playAudio();
    } else if (state.audioCtx) {
      applyMixerGains();
    }
  }

  // Wire fader strips
  $$(".fader-strip").forEach((strip) => {
    const key = strip.dataset.stem;
    const slider = strip.querySelector(".v-fader");
    const muteBtn = strip.querySelector(".mute-btn");
    const soloBtn = strip.querySelector(".solo-btn");

    slider.addEventListener("input", () => {
      const s = state.stems[key];
      if (!s) return;
      s.level = parseFloat(slider.value) / 100;
      applyMixerGains();
    });
    muteBtn.addEventListener("click", () => {
      const s = state.stems[key];
      if (!s) return;
      s.muted = !s.muted;
      if (s.muted) s.solo = false;
      applyMixerGains();
    });
    soloBtn.addEventListener("click", () => {
      const s = state.stems[key];
      if (!s) return;
      s.solo = !s.solo;
      if (s.solo) s.muted = false;
      applyMixerGains();
    });
  });

  $("#btnResetMixer").addEventListener("click", () => {
    $$(".fader-strip").forEach((strip) => {
      const key = strip.dataset.stem;
      const def = key === "vocals" ? 95 : key === "other" ? 75 : 85;
      strip.querySelector(".v-fader").value = def;
      if (state.stems[key]) {
        state.stems[key].level = def / 100;
        state.stems[key].muted = key === "song";
        state.stems[key].solo = false;
      }
    });
    applyMixerGains();
  });

  $("#btnPlayPause").addEventListener("click", () => {
    if (state.isPlaying) pauseAudio();
    else playAudio();
  });
  $("#btnStopAudio").addEventListener("click", stopAudio);

  $("#audioScrub").addEventListener("mousedown", () => { state.isScrubbing = true; });
  $("#audioScrub").addEventListener("mouseup", () => { state.isScrubbing = false; });
  $("#audioScrub").addEventListener("input", (e) => {
    if (!state.durationSec) return;
    const t = (parseFloat(e.target.value) / 1000) * state.durationSec;
    $("#timeReadout").textContent = fmtMMSS(t);
    $("#scrubCur").textContent = fmtMMSS(t);
    updateLiveKaraoke(t);
  });
  $("#audioScrub").addEventListener("change", (e) => {
    state.isScrubbing = false;
    if (!state.durationSec) return;
    const t = (parseFloat(e.target.value) / 1000) * state.durationSec;
    seekToSeconds(t, state.isPlaying);
  });

  // ==================== CANVAS CRT ORB & SPECTRUM RENDERER ====================
  const orbCanvas = $("#orbCanvas");
  const orbCtx = orbCanvas.getContext("2d");
  const specCanvas = $("#specCanvas");
  const specCtx = specCanvas.getContext("2d");
  let animPhase = 0;

  function renderVisuals() {
    animPhase += 0.035;
    const styles = getComputedStyle(document.documentElement);
    const accent = styles.getPropertyValue("--accent").trim() || "#3d7bff";
    const bright = styles.getPropertyValue("--accent-bright").trim() || "#7eb2ff";

    // Reverse J-shuttle stepping & Loop In↔Out playback
    if (state.shuttleSpeed < 0 && !state.isScrubbing) {
      const nowMs = performance.now();
      const dt = Math.min(0.1, Math.max(0, (nowMs - (state._shuttleLastMs || nowMs)) / 1000));
      state._shuttleLastMs = nowMs;
      const nextT = Math.max(0, state.playOffsetSec + dt * state.shuttleSpeed);
      state.playOffsetSec = nextT;
      $("#timeReadout").textContent = fmtMMSS(nextT);
      $("#scrubCur").textContent = fmtMMSS(nextT);
      if (state.durationSec > 0) {
        $("#audioScrub").value = Math.min(1000, Math.round((nextT / state.durationSec) * 1000));
      }
      updateLiveKaraoke(nextT);
      if (nextT <= 0.001) {
        state.shuttleSpeed = 0;
        updateShuttleBadge();
      }
    }

    // Sync scrub, clock & live karaoke lyrics
    if (state.isPlaying && !state.isScrubbing) {
      const cur = getPlaybackPositionSec();
      if (state.editorLoopIO && state.editorRegStartSec !== null && state.editorRegEndSec !== null) {
        const la = Math.min(state.editorRegStartSec, state.editorRegEndSec);
        const lb = Math.max(state.editorRegStartSec, state.editorRegEndSec);
        if (lb - la >= 0.25 && cur >= lb - 0.02) {
          seekToSeconds(la, true);
        }
      }
      $("#timeReadout").textContent = fmtMMSS(cur);
      $("#scrubCur").textContent = fmtMMSS(cur);
      if (state.durationSec > 0) {
        $("#audioScrub").value = Math.min(1000, Math.round((cur / state.durationSec) * 1000));
      }
      updateLiveKaraoke(cur);
    }

    // Grab frequency & waveform data
    let timeData = new Uint8Array(128).fill(128);
    let freqData = new Uint8Array(64).fill(0);
    if (state.analyser && state.isPlaying) {
      state.analyser.getByteTimeDomainData(timeData);
      state.analyser.getByteFrequencyData(freqData);
    }

    // --- 1. Circular CRT Orb Oscilloscope ---
    const W = orbCanvas.width;
    const H = orbCanvas.height;
    const cx = W / 2;
    const cy = H / 2;
    orbCtx.clearRect(0, 0, W, H);

    // Subtle radar/CRT graticule rings
    orbCtx.strokeStyle = "rgba(255,255,255,0.12)";
    orbCtx.lineWidth = 1;
    [38, 72, 102].forEach((r) => {
      orbCtx.beginPath();
      orbCtx.arc(cx, cy, r, 0, Math.PI * 2);
      orbCtx.stroke();
    });
    orbCtx.beginPath();
    orbCtx.moveTo(0, cy); orbCtx.lineTo(W, cy);
    orbCtx.moveTo(cx, 0); orbCtx.lineTo(cx, H);
    orbCtx.stroke();

    // Waveform trace
    orbCtx.save();
    orbCtx.strokeStyle = bright;
    orbCtx.shadowColor = accent;
    orbCtx.shadowBlur = 12;
    orbCtx.lineWidth = 2.2;
    orbCtx.beginPath();
    const pts = timeData.length;
    for (let i = 0; i < pts; i++) {
      const x = (i / (pts - 1)) * W;
      let norm = (timeData[i] - 128) / 128;
      if (!state.isPlaying) {
        norm = Math.sin(i * 0.16 + animPhase) * 0.22 * Math.sin((i / pts) * Math.PI);
      }
      const y = cy + norm * (H * 0.34);
      if (i === 0) orbCtx.moveTo(x, y);
      else orbCtx.lineTo(x, y);
    }
    orbCtx.stroke();
    orbCtx.restore();

    // --- 2. 14-Band LED Spectrum Analyzer in LCD ---
    const sw = specCanvas.width;
    const sh = specCanvas.height;
    specCtx.clearRect(0, 0, sw, sh);
    const bars = 14;
    const bw = Math.floor((sw - 12) / bars) - 3;
    for (let b = 0; b < bars; b++) {
      let val = 0;
      if (state.isPlaying) {
        val = freqData[b * 2 + 1] / 255;
      } else {
        val = 0.12 + 0.12 * Math.abs(Math.sin(animPhase * 0.9 + b * 0.55));
      }
      const segs = 9;
      const lit = Math.round(val * segs);
      const x = 6 + b * (bw + 3);
      for (let s = 0; s < segs; s++) {
        const y = sh - 5 - (s + 1) * 5.5;
        if (s < lit) {
          specCtx.fillStyle = s >= 7 ? "#ff4d5a" : s >= 5 ? "#ffbe3b" : bright;
        } else {
          specCtx.fillStyle = "rgba(255,255,255,0.08)";
        }
        specCtx.fillRect(x, y, bw, 4);
      }
    }

    // --- 3. Stem VU LEDs ---
    const avgLevel = state.isPlaying
      ? freqData.slice(0, 24).reduce((a, b) => a + b, 0) / (24 * 255)
      : 0;
    const anySolo = Object.values(state.stems).some((s) => s.solo);
    $$(".fader-strip").forEach((strip, idx) => {
      const s = state.stems[strip.dataset.stem];
      const fill = strip.querySelector(".vu-fill");
      if (!s || !state.isPlaying) {
        fill.style.width = "0%";
        return;
      }
      const audible = anySolo ? s.solo : !s.muted;
      const pct = audible ? Math.min(100, Math.round((avgLevel * 125 + Math.sin(animPhase * 4 + idx) * 14) * s.level)) : 0;
      fill.style.width = `${Math.max(0, pct)}%`;
    });

    // --- 4. Real-Time GHWT Highway, Vocal Pitch-Tube & Piano-Roll Editor (60 FPS when Tab 06 active) ---
    const previewPane = $("#pane-preview");
    if (previewPane && previewPane.classList.contains("active")) {
      const curSec = getPlaybackPositionSec();
      try {
        if (state.previewMode !== "editor") {
          renderVocalHighway(curSec);
          renderInstrumentHighway(curSec);
        }
        if (state.previewMode !== "highway") {
          renderNoteEditor(curSec);
        }
      } catch (err) {
        if (!state._previewErrLogged) {
          state._previewErrLogged = true;
          console.error("Preview render error:", err);
        }
      }
      const pBtn = $("#btnPrevPlayPause");
      if (pBtn) pBtn.innerHTML = state.isPlaying ? "&#10074;&#10074; PAUSE" : "&#9654; PLAY";
    }

    requestAnimationFrame(renderVisuals);
  }

  // ==================== GHWT IN-GAME HIGHWAY & VOCAL TUBE RENDERER ====================
  const FRET_COLORS = ["#2de65e", "#ff3b4e", "#ffd936", "#389aff", "#ff8c24"];
  const DRUM_COLORS = ["#c850ff", "#ff3b4e", "#ffd936", "#389aff", "#2de65e"];

  async function loadChartPreview(slug, chartUpdatedAt = null) {
    const isSameSong = slug && state.chartSlug === slug && Boolean(state.chartData);
    if (!isSameSong) {
      state.chartData = null;
      state.chartUpdatedAt = null;
    }
    state.chartSlug = slug;
    const badge = $("#previewStatsBadge");
    if (!slug) {
      state.chartData = null;
      state.chartUpdatedAt = null;
      if (badge) badge.textContent = "NO CHART LOADED";
      return;
    }
    if (!isSameSong && badge) badge.textContent = "LOADING MIDI CHART...";
    try {
      const data = await apiGet(`/api/chart/${encodeURIComponent(slug)}`);
      if (state.selectedSlug !== slug) return;
      state.chartData = data;
      state.chartUpdatedAt = data.chart_updated ?? chartUpdatedAt ?? (state.selectedDetail && state.selectedDetail.chart_updated) ?? null;
      const diffKey = state.previewDiff || "hard";
      const gCnt = (data.guitar && data.guitar.difficulties[diffKey] && data.guitar.difficulties[diffKey].length) || 0;
      const bCnt = (data.bass && data.bass.difficulties[diffKey] && data.bass.difficulties[diffKey].length) || 0;
      const dCnt = (data.drums && data.drums.difficulties[diffKey] && data.drums.difficulties[diffKey].length) || 0;
      const vCnt = (data.vocals && data.vocals.notes.length) || 0;
      if (badge) badge.textContent = `${data.ticks_per_beat} TPB · ${diffKey.toUpperCase()} · GTR ${gCnt} · BASS ${bCnt} · DRUM ${dCnt} · VOX ${vCnt}`;
      syncEditorFromChart(false);
      if (state.editorShowWaveform && state.previewMode !== "highway") {
        ensureEditorWaveformLoaded();
      }
    } catch (_) {
      if (isSameSong) return; // Keep existing loaded chart intact on transient poll error
      syncEditorFromChart(false);
      if (state.selectedDetail && state.selectedDetail.has_notes_mid) {
        if (badge) badge.textContent = "SERVER RESTART NEEDED — DOUBLE-CLICK Launch_GHWT_Factory.bat";
      } else {
        if (badge) badge.textContent = "CONVERT SONG FIRST TO PREVIEW MIDI";
      }
    }
  }

  function renderVocalHighway(curSec) {
    const cvs = $("#vocalHighwayCanvas");
    if (!cvs) return;
    const ctx = cvs.getContext("2d");
    const W = cvs.width;
    const H = cvs.height;
    ctx.clearRect(0, 0, W, H);

    // Subtle vocal tube backdrop
    const bg = ctx.createLinearGradient(0, 0, 0, H);
    bg.addColorStop(0, "#09101c");
    bg.addColorStop(0.5, "#0d1728");
    bg.addColorStop(1, "#060b14");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    // Horizontal pitch guide staff
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 5; i++) {
      const y = 18 + (i / 6) * (H - 42);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    }

    const nowX = Math.round(W * 0.18);
    const pxPerSec = 250 * state.previewSpeed;
    const timeToX = (t) => nowX + (t - curSec) * pxPerSec;

    if (!state.chartData || !state.chartData.vocals) {
      ctx.fillStyle = "rgba(180,205,235,0.55)";
      ctx.font = "bold 13px Consolas, monospace";
      ctx.textAlign = "center";
      ctx.fillText("NO VOCAL MIDI DATA — CONVERT A SONG TO PREVIEW VOCAL PITCHES & LYRICS", W / 2, H / 2 + 4);
      ctx.textAlign = "left";
      return;
    }

    const vnotes = state.chartData.vocals.notes || [];
    const phrases = state.chartData.vocals.phrases || [];
    const minVisible = curSec - 1.5;
    const maxVisible = curSec + (W - nowX) / pxPerSec + 0.5;

    // Auto-center pitch range around song's voiced pitches
    let minP = 48;
    let maxP = 76;
    if (vnotes.length) {
      const pitches = vnotes.filter((n) => !n.talkie).map((n) => n.pitch);
      if (pitches.length) {
        minP = Math.max(36, Math.min(...pitches) - 3);
        maxP = Math.min(84, Math.max(...pitches) + 3);
        if (maxP - minP < 14) {
          const mid = (minP + maxP) / 2;
          minP = mid - 7;
          maxP = mid + 7;
        }
      }
    }
    const pitchToY = (p) => {
      const norm = Math.max(0, Math.min(1, (p - minP) / Math.max(1, maxP - minP)));
      return H - 30 - norm * (H - 52);
    };

    // Draw Note 105 phrase regions
    for (const ph of phrases) {
      if (ph.e < minVisible || ph.t > maxVisible) continue;
      const x0 = timeToX(ph.t);
      const x1 = timeToX(ph.e);
      ctx.fillStyle = "rgba(61, 123, 255, 0.11)";
      ctx.fillRect(x0, 14, Math.max(2, x1 - x0), H - 38);
      ctx.strokeStyle = "rgba(126, 178, 255, 0.35)";
      ctx.beginPath();
      ctx.moveTo(x0, 14);
      ctx.lineTo(x0, H - 24);
      ctx.moveTo(x1, 14);
      ctx.lineTo(x1, H - 24);
      ctx.stroke();
    }

    // Draw vocal pitch bars, '+' slide connectors, '#' talkies & anti-overlap Hungarian syllables
    ctx.font = "bold 11.5px Consolas, monospace";
    const rowRightX = [-9999, -9999];
    const rowY = [H - 18, H - 5];
    for (let i = 0; i < vnotes.length; i++) {
      const n = vnotes[i];
      if (n.e < minVisible || n.t > maxVisible) continue;
      const x0 = timeToX(n.t);
      const x1 = Math.max(x0 + 6, timeToX(n.e));
      const y = n.talkie ? H * 0.42 : Math.min(H - 34, pitchToY(n.pitch));
      const isNow = curSec >= n.t - 0.04 && curSec <= n.e + 0.04;

      // Pitch slide connector from previous note
      if (n.slide && i > 0) {
        const prev = vnotes[i - 1];
        ctx.strokeStyle = isNow ? "#ffffff" : "#58f0ff";
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(timeToX(prev.e), Math.min(H - 34, pitchToY(prev.pitch)));
        ctx.lineTo(x0, y);
        ctx.stroke();
      }

      if (n.talkie) {
        ctx.fillStyle = isNow ? "#ffe484" : "#e8a530";
        ctx.fillRect(x0, y - 5, x1 - x0, 10);
        ctx.strokeStyle = "#3a2500";
        ctx.lineWidth = 1;
        ctx.strokeRect(x0, y - 5, x1 - x0, 10);
      } else {
        ctx.save();
        ctx.fillStyle = isNow ? "#ffffff" : "#34f5a8";
        ctx.shadowColor = isNow ? "#ffffff" : "#2eff8f";
        ctx.shadowBlur = isNow ? 14 : 6;
        ctx.beginPath();
        ctx.roundRect(x0, y - 4.5, x1 - x0, 9, 4.5);
        ctx.fill();
        ctx.restore();
      }

      if (n.lyric && !n.slide) {
        const textW = ctx.measureText(n.lyric).width;
        // Pick row 0 if clear, else row 1, else whichever ends earlier (prevents colliding text on fast rap/rock!)
        let chosenRow = 0;
        if (x0 < rowRightX[0] + 4) {
          chosenRow = x0 >= rowRightX[1] + 4 ? 1 : rowRightX[0] <= rowRightX[1] ? 0 : 1;
        }
        const drawX = Math.max(x0, rowRightX[chosenRow] + 4);
        ctx.fillStyle = isNow ? "#ffe970" : "#e2f1ff";
        ctx.fillText(n.lyric, drawX, rowY[chosenRow]);
        rowRightX[chosenRow] = drawX + textW;
      }
    }

    // Glowing NOW LINE
    ctx.save();
    ctx.strokeStyle = "#ff5840";
    ctx.shadowColor = "#ff5840";
    ctx.shadowBlur = 10;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(nowX, 0);
    ctx.lineTo(nowX, H);
    ctx.stroke();
    ctx.restore();
  }

  function renderInstrumentHighway(curSec) {
    const cvs = $("#instHighwayCanvas");
    if (!cvs) return;
    const ctx = cvs.getContext("2d");
    const W = cvs.width;
    const H = cvs.height;
    ctx.clearRect(0, 0, W, H);

    // Stage background
    const bg = ctx.createRadialGradient(W / 2, H * 0.2, 40, W / 2, H * 0.6, W * 0.6);
    bg.addColorStop(0, "#141d2e");
    bg.addColorStop(1, "#05070c");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    // Perspective highway geometry
    const topY = 18;
    const strikeY = H - 46;
    const topHalfW = 118;
    const botHalfW = 310;
    const cx = W / 2;
    const lookAhead = 1.85 / state.previewSpeed;
    const lookBehind = 0.22;

    // Map time delta (dt = noteTime - curSec) into perspective depth z in [0..1]
    // z = 0 at horizon (topY), z = 1 at strikeline (strikeY)
    const dtToZ = (dt) => 1.0 - dt / lookAhead;
    const zToY = (z) => {
      // Nonlinear perspective foreshortening (notes speed up visually as they approach strikeline)
      const p = Math.pow(Math.max(0, z), 1.55);
      return topY + p * (strikeY - topY);
    };
    const yToHalfW = (y) => {
      const frac = (y - topY) / (strikeY - topY);
      return topHalfW + frac * (botHalfW - topHalfW);
    };

    const isDrums = state.previewInst === "drums";
    const numCols = isDrums ? 4 : 5;
    const laneCenterX = (colIdx, y) => {
      const hw = yToHalfW(y);
      const left = cx - hw;
      return left + ((colIdx + 0.5) / numCols) * (hw * 2);
    };

    // Draw trapezoid fretboard surface
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(cx - topHalfW, topY);
    ctx.lineTo(cx + topHalfW, topY);
    ctx.lineTo(cx + botHalfW + 18, H);
    ctx.lineTo(cx - botHalfW - 18, H);
    ctx.closePath();
    // Check if inside a MIDI Note 103 Guitar Solo section for electric blue highway glow!
    const partObjPre = state.chartData && state.chartData[state.previewInst];
    const soloList = (partObjPre && partObjPre.solos) || [];
    const inSoloNow = !isDrums && soloList.some((sl) => curSec >= sl.t - 0.05 && curSec <= sl.e + 0.05);

    const boardGrad = ctx.createLinearGradient(0, topY, 0, H);
    if (inSoloNow) {
      boardGrad.addColorStop(0, "#07142b");
      boardGrad.addColorStop(0.5, "#0d264d");
      boardGrad.addColorStop(1, "#081833");
    } else {
      boardGrad.addColorStop(0, "#090d14");
      boardGrad.addColorStop(0.5, "#151c27");
      boardGrad.addColorStop(1, "#0d121a");
    }
    ctx.fillStyle = boardGrad;
    ctx.fill();

    // Chrome highway side rails (electric cyan during Guitar Solo!)
    ctx.strokeStyle = inSoloNow ? "#4ce8ff" : "#8ea0b8";
    ctx.lineWidth = inSoloNow ? 5 : 4;
    ctx.beginPath();
    ctx.moveTo(cx - topHalfW, topY);
    ctx.lineTo(cx - botHalfW - 18, H);
    ctx.moveTo(cx + topHalfW, topY);
    ctx.lineTo(cx + botHalfW + 18, H);
    ctx.stroke();

    // Vertical lane strings/dividers
    ctx.strokeStyle = "rgba(255,255,255,0.13)";
    ctx.lineWidth = 1.2;
    for (let c = 1; c < numCols; c++) {
      const tx = cx - topHalfW + (c / numCols) * (topHalfW * 2);
      const bx = cx - (botHalfW + 18) + (c / numCols) * ((botHalfW + 18) * 2);
      ctx.beginPath();
      ctx.moveTo(tx, topY);
      ctx.lineTo(bx, H);
      ctx.stroke();
    }

    if (!state.chartData) {
      ctx.restore();
      ctx.fillStyle = "rgba(180,205,235,0.6)";
      ctx.font = "bold 14px Consolas, monospace";
      ctx.textAlign = "center";
      ctx.fillText("CONVERT A SONG TO LAUNCH THE 3D GUITAR HERO HIGHWAY PREVIEW", W / 2, H / 2);
      ctx.textAlign = "left";
      return;
    }

    // Draw scrolling beat & bar fretlines
    const beats = state.chartData.beats || [];
    for (const b of beats) {
      const dt = b.t - curSec;
      if (dt < -lookBehind || dt > lookAhead) continue;
      const z = dtToZ(dt);
      if (z <= 0) continue;
      const y = zToY(z);
      const hw = yToHalfW(y);
      ctx.strokeStyle = b.bar ? "rgba(220, 236, 255, 0.55)" : "rgba(160, 180, 210, 0.2)";
      ctx.lineWidth = b.bar ? 2.4 : 1.1;
      ctx.beginPath();
      ctx.moveTo(cx - hw, y);
      ctx.lineTo(cx + hw, y);
      ctx.stroke();
    }

    // Current practice section label
    const secs = state.chartData.sections || [];
    let curSection = "";
    for (const sc of secs) {
      if (sc.t <= curSec + 0.05) curSection = sc.name;
    }
    const tagEl = $("#instHighwayTag");
    if (tagEl) {
      const secSuffix = curSection ? ` · [${curSection.toUpperCase()}]` : "";
      const soloSuffix = inSoloNow ? " · ★ GUITAR SOLO ★" : "";
      tagEl.textContent = `PART ${state.previewInst.toUpperCase()} // ${state.previewDiff.toUpperCase()}${secSuffix}${soloSuffix}`;
    }

    // Draw strikeline fret rings
    const hitActive = new Array(5).fill(false);
    const partObj = state.chartData[state.previewInst];
    let notes = (partObj && partObj.difficulties && partObj.difficulties[state.previewDiff]) || [];
    if (state.editorDirty && state.editorLoadedKey === getEditorKey()) {
      notes = state.editorNotes.map((n) => ({
        t: tickToSec(n.tick),
        e: tickToSec(n.end_tick),
        lane: n.lane,
        hopo: !isDrums && (n.force_hopo || (n.hopo && !n.force_strum)),
      }));
    }
    const spList = (partObj && partObj.star_power) || [];

    const isStarPowerAt = (t) => spList.some((sp) => t >= sp.t - 0.02 && t <= sp.e + 0.02);

    // Strikeline bar
    ctx.strokeStyle = "rgba(255,255,255,0.4)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx - botHalfW, strikeY);
    ctx.lineTo(cx + botHalfW, strikeY);
    ctx.stroke();

    for (let c = 0; c < numCols; c++) {
      const sx = laneCenterX(c, strikeY);
      const col = isDrums ? DRUM_COLORS[c + 1] : FRET_COLORS[c];
      ctx.strokeStyle = col;
      ctx.lineWidth = 3;
      ctx.fillStyle = "rgba(10,14,22,0.85)";
      ctx.beginPath();
      ctx.ellipse(sx, strikeY, 26, 11, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // Collect visible notes sorted back-to-front (farther dt drawn first)
    const visible = [];
    for (const n of notes) {
      const dtStart = n.t - curSec;
      const dtEnd = n.e - curSec;
      if (dtEnd < -lookBehind || dtStart > lookAhead) continue;
      if (Math.abs(dtStart) < 0.08) hitActive[n.lane] = true;
      visible.push(n);
    }
    visible.sort((a, b) => b.t - a.t);

    // 1. Draw sustain tails first (for guitar/bass notes > 0.25s)
    if (!isDrums) {
      for (const n of visible) {
        if (n.e - n.t < 0.25) continue;
        const z0 = Math.max(0.01, Math.min(1.06, dtToZ(n.t - curSec)));
        const z1 = Math.max(0.01, Math.min(1.06, dtToZ(n.e - curSec)));
        const y0 = zToY(z0);
        const y1 = zToY(z1);
        const x0 = laneCenterX(n.lane, y0);
        const x1 = laneCenterX(n.lane, y1);
        const isSP = isStarPowerAt(n.t);
        const col = isSP ? "#58e6ff" : FRET_COLORS[n.lane];
        ctx.strokeStyle = col;
        ctx.lineWidth = Math.max(4, 12 * z0);
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
      }
    }

    // 1b. Draw glowing horizontal chord-connector bars linking simultaneous 2-note & 3-note guitar/bass chords!
    if (!isDrums) {
      const chordGroups = new Map();
      for (const n of visible) {
        const dt = n.t - curSec;
        if (dt < -lookBehind || dt > lookAhead) continue;
        const key = Math.round(n.t * 1000);
        if (!chordGroups.has(key)) chordGroups.set(key, []);
        chordGroups.get(key).push(n);
      }
      for (const grp of chordGroups.values()) {
        if (grp.length < 2) continue;
        const dt = grp[0].t - curSec;
        const z = dtToZ(dt);
        if (z <= 0) continue;
        const y = zToY(z);
        const scale = 0.36 + 0.68 * Math.pow(z, 1.3);
        const lanesSorted = grp.map((g) => g.lane).sort((a, b) => a - b);
        const xL = laneCenterX(lanesSorted[0], y);
        const xR = laneCenterX(lanesSorted[lanesSorted.length - 1], y);
        const isSP = isStarPowerAt(grp[0].t);
        ctx.save();
        ctx.strokeStyle = isSP ? "rgba(110, 240, 255, 0.85)" : "rgba(235, 244, 255, 0.72)";
        ctx.lineWidth = Math.max(2.5, 6 * scale);
        ctx.beginPath();
        ctx.moveTo(xL, y);
        ctx.lineTo(xR, y);
        ctx.stroke();
        ctx.restore();
      }
    }

    // 2. Draw drum kicks & note gems (with classic bright white HOPO inner cap!)
    for (const n of visible) {
      const dt = n.t - curSec;
      if (dt < -lookBehind || dt > lookAhead) continue;
      const z = dtToZ(dt);
      if (z <= 0) continue;
      const y = zToY(z);
      const scale = 0.36 + 0.68 * Math.pow(z, 1.3);
      const isSP = isStarPowerAt(n.t);
      const isHopo = !isDrums && Boolean(n.hopo);

      if (isDrums && n.lane === 0) {
        // Wide Kick Pedal Bar across highway
        const hw = yToHalfW(y) * 0.94;
        const barH = Math.max(4, 11 * scale);
        ctx.save();
        ctx.fillStyle = isSP ? "#58e6ff" : "#ff8826";
        ctx.shadowColor = isSP ? "#58e6ff" : "#ff6600";
        ctx.shadowBlur = 10;
        ctx.fillRect(cx - hw, y - barH / 2, hw * 2, barH);
        ctx.fillStyle = "rgba(255,255,255,0.65)";
        ctx.fillRect(cx - hw, y - barH / 2, hw * 2, Math.max(1.5, barH * 0.25));
        ctx.restore();
        continue;
      }

      const colIdx = isDrums ? n.lane - 1 : n.lane;
      if (colIdx < 0 || colIdx >= numCols) continue;
      const x = laneCenterX(colIdx, y);
      const color = isSP ? "#58e6ff" : isDrums ? DRUM_COLORS[n.lane] : FRET_COLORS[n.lane];
      const rx = 25 * scale;
      const ry = 10.5 * scale;

      ctx.save();
      ctx.shadowColor = isHopo ? "#ffffff" : color;
      ctx.shadowBlur = isHopo ? 15 : isSP ? 14 : 8;
      // Outer metallic gem bezel (bright white halo ring for HOPOs!)
      ctx.fillStyle = isHopo ? "#ffffff" : "#10151e";
      ctx.beginPath();
      ctx.ellipse(x, y, rx + 2.5 * scale, ry + 2 * scale, 0, 0, Math.PI * 2);
      ctx.fill();
      // Colored gem body
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
      // Glossy inner core (extra-wide bright glowing cap on HOPO notes just like GHWT / AutoChart!)
      ctx.fillStyle = isHopo ? "#ffffff" : "rgba(255,255,255,0.78)";
      ctx.beginPath();
      ctx.ellipse(x, y - 1.4 * scale, rx * (isHopo ? 0.68 : 0.45), ry * (isHopo ? 0.58 : 0.38), 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // 3. Strikeline hit flames when notes cross curSec
    for (let l = 0; l < 5; l++) {
      if (!hitActive[l]) continue;
      if (isDrums && l === 0) {
        ctx.save();
        ctx.fillStyle = "rgba(255, 140, 36, 0.35)";
        ctx.fillRect(cx - botHalfW, strikeY - 8, botHalfW * 2, 16);
        ctx.restore();
      } else {
        const colIdx = isDrums ? l - 1 : l;
        if (colIdx < 0 || colIdx >= numCols) continue;
        const sx = laneCenterX(colIdx, strikeY);
        const color = isDrums ? DRUM_COLORS[l] : FRET_COLORS[l];
        ctx.save();
        const flare = ctx.createRadialGradient(sx, strikeY, 4, sx, strikeY, 38);
        flare.addColorStop(0, "#ffffff");
        flare.addColorStop(0.45, color);
        flare.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = flare;
        ctx.beginPath();
        ctx.arc(sx, strikeY, 38, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }

    ctx.restore();
  }

  // ==================== SONGS, PATCHBAY & QA RENDERING ====================
  function renderPatchbay(stages) {
    let doneCount = 0;
    let runningStage = null;
    STAGE_ORDER.forEach((stName, idx) => {
      const status = (stages && stages[stName]) || "pending";
      if (status === "done") doneCount++;
      if (status === "running") runningStage = stName;
      const node = $(`.socket-node[data-stage="${stName}"]`);
      if (node) {
        const led = node.querySelector(".led-dot");
        led.className = `led-dot ${status}`;
      }
      if (idx > 0) {
        const cable = $(`#cable-${idx - 1}`);
        if (cable) {
          const prevStatus = (stages && stages[STAGE_ORDER[idx - 1]]) || "pending";
          cable.classList.toggle("energized", prevStatus === "done");
        }
      }
    });
    $("#stageCounter").textContent = `${doneCount} / ${STAGE_ORDER.length} STAGES`;
    const pct = Math.round(((doneCount + (runningStage ? 0.5 : 0)) / STAGE_ORDER.length) * 100);
    const bar = $("#lcdProgressFill");
    if (bar) bar.style.width = `${Math.min(100, pct)}%`;
    if (runningStage && STAGE_FRIENDLY[runningStage]) {
      setVfdLine(STAGE_FRIENDLY[runningStage]);
    }
  }

  const SOURCE_NAMES = { guitar: "GUITAR", synth_keys: "SYNTH/PIANO", mix: "GTR + SYNTH", external_midi: "IMPORTED MIDI" };

  function formatWhen(epochSec) {
    if (!epochSec) return "";
    const d = new Date(epochSec * 1000);
    const p = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
  }

  /** One line on what PART GUITAR was charted from and what the stems suggest. */
  function describeGuitarSource(s) {
    const g = s.guitar_source_info || {};
    if (!g.recommended) return "";
    const share = g.used === "mix" && typeof g.synth_share === "number" ? ` (${Math.round(g.synth_share * 100)}% synth-led)` : "";
    const used = g.used ? `${SOURCE_NAMES[g.used] || g.used}${share}` : "NOT RECORDED";
    const rec = g.used === g.recommended ? "as recommended" : `recommended: ${SOURCE_NAMES[g.recommended]}`;
    const changed = g.setting_changed ? " · setting changed, RE-CHART to apply" : "";
    return `GUITAR PLAYS: ${used} · ${rec}${changed}`;
  }

  function describeBuilds(s) {
    const b = s.builds || {};
    return [["ghwt", "GHWT"], ["clone_hero", "CLONE HERO"]]
      .filter(([k]) => b[k] && b[k].updated)
      .map(([k, name]) => `${name} build ${b[k].outdated ? "OUTDATED, rebuild" : "current"}`)
      .join(" · ");
  }

  function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  }

  /** What the self-check found, fixed and still doubts, in plain words. */
  function describeQuality(s) {
    const q = s.quality || { state: "none" };
    if (q.state === "none") return "";
    const line = (cls, text) => `<div class="micro-mono quality-line ${cls}">${escapeHtml(text)}</div>`;
    if (q.state === "unchecked") return line("badge-warn", "NOT CHECKED YET: press CHECK & REPAIR");
    const out = [];
    if (q.state === "old_version") out.push(line("badge-warn", "CHECKED BY AN OLDER VERSION: press CHECK & REPAIR to refresh"));
    if (q.state === "changed") out.push(line("badge-warn", "CHART CHANGED SINCE THE LAST CHECK: press CHECK & REPAIR"));
    if ((q.checked || []).length) out.push(line("badge-ok", `CHECKED: ${q.checked.join(" · ")}`));
    if ((q.fixed || []).length) out.push(line("badge-ok", `FIXED: ${q.fixed.join(" · ")}`));
    if (q.note) out.push(line("badge-warn", q.note));
    const doubts = q.doubts || [];
    if (doubts.length) {
      out.push(
        `<details class="micro-mono quality-line badge-warn" data-slug="${s.slug}"${openDoubts.has(s.slug) ? " open" : ""}><summary>STILL DOUBTFUL (${doubts.length})</summary>${doubts
          .map((d) => `<div>${escapeHtml(d)}</div>`)
          .join("")}</details>`
      );
    }
    return out.join("");
  }

  // The table is redrawn on every refresh, so remember which lists the user has open
  const openDoubts = new Set();

  async function startRepair(slug) {
    try {
      const busy = Boolean(state.jobRunning);
      const res = await apiPost("/api/pipeline/repair", {
        ...(slug ? { song: slug } : {}),
        enqueue: true,
      });
      if (res.queue) {
        state.queue = res.queue;
        renderJobQueue();
      }
      if (busy) {
        setVfdLine(slug ? `QUEUED CHECK & REPAIR FOR '${slug}' (RUNS NEXT)...` : "QUEUED CHECK & REPAIR ALL (RUNS AFTER CURRENT JOB)...");
      } else {
        setVfdLine(slug ? `CHECKING AND REPAIRING '${slug}'...` : "CHECKING AND REPAIRING ALL SONGS...");
      }
      switchTab("console");
      refreshAll(true);
    } catch (err) {
      setVfdLine(`CHECK ERROR: ${err.message}`);
    }
  }

  function songMatchesCategory(s, cat) {
    if (cat === "all") return true;
    if (cat === "ticked") return Boolean(s.ticked) || s.category === "ticked";
    if (cat === "active") return !s.ticked && s.category !== "ticked";
    if (cat === "needs_attention") {
      if (s.category) return s.category === "needs_attention";
      return !s.ticked && ((s.diagnostic_count || 0) > 0 || s.qa_valid === false);
    }
    if (cat === "ready_to_export") {
      if (s.category) return s.category === "ready_to_export";
      return !s.ticked && Boolean(s.has_notes_mid) && !((s.builds && s.builds.ghwt && s.builds.ghwt.updated && !s.builds.ghwt.outdated) || (s.builds && s.builds.clone_hero && s.builds.clone_hero.updated && !s.builds.clone_hero.outdated));
    }
    if (cat === "exported") {
      if (s.category) return s.category === "exported";
      const b = s.builds || {};
      return !s.ticked && Boolean((b.ghwt && b.ghwt.updated && !b.ghwt.outdated) || (b.clone_hero && b.clone_hero.updated && !b.clone_hero.outdated));
    }
    return true;
  }

  function updateCategoryCounts() {
    const songs = state.songs || [];
    const cnt = (c) => songs.filter((s) => songMatchesCategory(s, c)).length;
    const set = (id, v) => { const el = $(id); if (el) el.textContent = String(v); };
    set("#cntCatActive", cnt("active"));
    set("#cntCatAttention", cnt("needs_attention"));
    set("#cntCatReady", cnt("ready_to_export"));
    set("#cntCatExported", cnt("exported"));
    set("#cntCatTicked", cnt("ticked"));
    set("#cntCatAll", songs.length);
  }

  function getFilteredSortedSongs() {
    const q = (state.songSearch || "").trim().toLowerCase();
    let list = (state.songs || []).filter((s) => {
      if (!songMatchesCategory(s, state.songCategory)) return false;
      if (!q) return true;
      const hay = `${s.artist || ""} ${s.title || ""} ${s.slug || ""} ${s.year || ""} ${s.genre || ""}`.toLowerCase();
      return hay.includes(q);
    });

    const sortKey = state.songSort || "default";
    list = list.slice().sort((a, b) => {
      // Always keep ticked-off songs cleanly at the bottom in ALL view on default sort
      if (state.songCategory === "all" && sortKey === "default") {
        const ta = a.ticked ? 1 : 0;
        const tb = b.ticked ? 1 : 0;
        if (ta !== tb) return ta - tb;
      }
      if (sortKey === "artist") {
        return String(a.artist || a.slug).localeCompare(String(b.artist || b.slug));
      }
      if (sortKey === "title") {
        return String(a.title || a.slug).localeCompare(String(b.title || b.slug));
      }
      if (sortKey === "year") {
        return (Number(b.year) || 0) - (Number(a.year) || 0);
      }
      if (sortKey === "bpm") {
        return (Number(b.bpm) || 0) - (Number(a.bpm) || 0);
      }
      if (sortKey === "updated") {
        return (Number(b.chart_updated) || 0) - (Number(a.chart_updated) || 0);
      }
      // Default: pinned first, then original order
      const pa = a.pinned ? 1 : 0;
      const pb = b.pinned ? 1 : 0;
      return pb - pa;
    });
    return list;
  }

  function renderSelectedDiagnostics(detail) {
    const strip = $("#selectedDiagStrip");
    if (!strip) return;
    const summarySong = (state.songs || []).find((s) => s.slug === (detail && detail.slug || state.selectedSlug));
    const diags = (detail && Array.isArray(detail.diagnostics) && detail.diagnostics.length ? detail.diagnostics : (summarySong && summarySong.diagnostics)) || [];
    if (!diags.length) {
      strip.classList.add("hidden");
      strip.classList.remove("has-error");
      strip.innerHTML = "";
      return;
    }
    const hasErr = diags.some((d) => d.severity === "error");
    strip.classList.toggle("has-error", hasErr);
    strip.classList.remove("hidden");
    const slugLbl = escapeHtml((detail && (detail.title || detail.slug)) || state.selectedSlug || "");
    strip.innerHTML = `<div class="micro-mono" style="font-weight:800;opacity:0.9;">DIAGNOSTICS FOR ${slugLbl} (${diags.length}):</div>` + diags
      .map((d) => {
        const sev = escapeHtml(d.severity || "warning");
        const act = d.action ? ` <span class="badge-dim">→ ${escapeHtml(d.action)}</span>` : "";
        return `<div class="diag-item"><span class="diag-sev ${sev}">${sev}</span><span>${escapeHtml(d.message || d.code || "")}${act}</span></div>`;
      })
      .join("");
  }

  function updateBatchActionBar(visibleSlugs) {
    const bar = $("#batchActionBar");
    const lbl = $("#batchCountLbl");
    const master = $("#chkSelectAllVisible");
    // Drop selections that no longer exist
    const validSet = new Set((state.songs || []).map((s) => s.slug));
    for (const sl of Array.from(state.selectedSlugs)) {
      if (!validSet.has(sl)) state.selectedSlugs.delete(sl);
    }
    const count = state.selectedSlugs.size;
    if (bar) bar.classList.toggle("hidden", count === 0);
    if (lbl) lbl.textContent = `${count} SONG${count === 1 ? "" : "S"} SELECTED`;
    if (master) {
      const vis = visibleSlugs || [];
      master.checked = vis.length > 0 && vis.every((sl) => state.selectedSlugs.has(sl));
      master.indeterminate = vis.some((sl) => state.selectedSlugs.has(sl)) && !master.checked;
    }
  }

  async function toggleSongTick(slug, nextTicked) {
    try {
      const res = await apiPost(`/api/songs/${encodeURIComponent(slug)}/state`, { ticked: Boolean(nextTicked) });
      const idx = state.songs.findIndex((s) => s.slug === slug);
      if (idx >= 0 && res.song) state.songs[idx] = res.song;
      else if (idx >= 0) state.songs[idx].ticked = Boolean(nextTicked);
      setVfdLine(nextTicked ? `TICKED OFF '${slug}' (MOVED TO TICKED OFF ✓).` : `RESTORED '${slug}' TO ACTIVE.`);
      renderSongTable();
      refreshAll(true);
    } catch (err) {
      setVfdLine(`TICK STATE ERROR: ${err.message}`);
    }
  }

  async function openExportsFolder(subdir = "") {
    try {
      const res = await apiPost("/api/open_exports", { subdir });
      setVfdLine(`OPENED EXPORTS FOLDER: ${res.opened || subdir || "exports/"}`);
    } catch (err) {
      setVfdLine(`OPEN EXPORTS ERROR: ${err.message}`);
    }
  }

  async function enqueueJobs(items, jumpToQueue = false) {
    if (!items || !items.length) return;
    try {
      const exportTypes = new Set(["export_ghwt", "export_clone_hero", "export_both"]);
      const exportSlugs = Array.from(
        new Set(items.filter((it) => it && exportTypes.has(it.type) && it.slug).map((it) => it.slug))
      );
      for (const sl of exportSlugs) {
        const pending = listUnsavedDraftsForSong(sl);
        if (pending.length > 0) {
          setVfdLine(`AUTO-SAVING ${pending.length} UNSAVED DRAFT(S) FOR ${sl.toUpperCase()} TO notes.mid BEFORE EXPORT...`);
          const flushed = await flushUnsavedDraftsForSong(sl, { quiet: false });
          if (!flushed) {
            setVfdLine(`EXPORT QUEUE CANCELLED — FAILED TO SAVE UNSAVED DRAFTS FOR ${sl.toUpperCase()}.`);
            return;
          }
        }
      }
      const res = await apiPost("/api/queue/add", { items });
      if (res.queue) {
        state.queue = res.queue;
        renderJobQueue();
      }
      setVfdLine(`ADDED ${items.length} JOB${items.length === 1 ? "" : "S"} TO SEQUENTIAL QUEUE.`);
      if (jumpToQueue) switchTab("console");
      refreshAll(true);
    } catch (err) {
      setVfdLine(`QUEUE ERROR: ${err.message}`);
    }
  }

  function renderJobQueue() {
    const q = state.queue || { running: false, current: null, pending: [], history: [] };
    const pending = q.pending || [];
    const history = q.history || [];
    const cur = q.current || null;
    const totalActive = pending.length + (q.running || cur ? 1 : 0);

    const pill = $("#queueStatusPill");
    if (pill) {
      pill.textContent = pending.length > 0 ? `QUEUE: ${pending.length} PENDING` : q.running ? "QUEUE: RUNNING" : "QUEUE: 0";
      pill.classList.toggle("has-pending", totalActive > 0);
    }
    const tabCnt = $("#queueTabCount");
    if (tabCnt) tabCnt.textContent = String(totalActive);

    const hdr = $("#queueSummaryHdr");
    if (hdr) {
      hdr.textContent = `SEQUENTIAL JOB QUEUE // ${q.running ? "RUNNING" : "IDLE"} · ${pending.length} PENDING · ${history.length} RECENT`;
    }

    const curBox = $("#queueCurrentBox");
    if (curBox) {
      if (cur) {
        curBox.classList.remove("hidden");
        const tLbl = escapeHtml(String(cur.type || "job").toUpperCase());
        const lbl = escapeHtml(cur.label || cur.slug || "Working...");
        curBox.innerHTML = `<div class="queue-row-left"><span class="led-dot running"></span><span class="pill-tag warn">${tLbl}</span><strong class="queue-row-lbl">${lbl}</strong></div><span class="badge-warn">RUNNING</span>`;
      } else {
        curBox.classList.add("hidden");
        curBox.innerHTML = "";
      }
    }

    const pendEl = $("#queuePendingList");
    if (pendEl) {
      if (!pending.length) {
        pendEl.innerHTML = `<div class="queue-empty">QUEUE EMPTY — USE BATCH CHECKBOXES IN TAB 01 OR '+ QUEUE' BUTTONS IN TAB 05.</div>`;
      } else {
        pendEl.innerHTML = pending
          .map((item, idx) => {
            const tLbl = escapeHtml(String(item.type || "job").toUpperCase());
            const lbl = escapeHtml(item.label || item.slug || item.id);
            const idAttr = escapeHtml(item.id);
            return `
              <div class="queue-row" data-qid="${idAttr}">
                <div class="queue-row-left">
                  <span class="badge-dim">#${idx + 1}</span>
                  <span class="pill-tag accent">${tLbl}</span>
                  <span class="queue-row-lbl">${lbl}</span>
                </div>
                <div style="display:flex;gap:3px;flex-shrink:0;">
                  <button type="button" class="row-mini-btn q-up-btn" data-qid="${idAttr}" title="Move up" ${idx === 0 ? "disabled" : ""}>&#8593;</button>
                  <button type="button" class="row-mini-btn q-down-btn" data-qid="${idAttr}" title="Move down" ${idx === pending.length - 1 ? "disabled" : ""}>&#8595;</button>
                  <button type="button" class="row-mini-btn del-btn q-rem-btn" data-qid="${idAttr}" title="Remove from queue">&#10005;</button>
                </div>
              </div>
            `;
          })
          .join("");
        pendEl.querySelectorAll(".q-up-btn").forEach((b) => {
          b.addEventListener("click", async () => {
            try {
              const r = await apiPost("/api/queue/reorder", { id: b.dataset.qid, direction: "up" });
              if (r.queue) { state.queue = r.queue; renderJobQueue(); } else refreshAll(true);
            } catch (err) { setVfdLine(`REORDER ERR: ${err.message}`); }
          });
        });
        pendEl.querySelectorAll(".q-down-btn").forEach((b) => {
          b.addEventListener("click", async () => {
            try {
              const r = await apiPost("/api/queue/reorder", { id: b.dataset.qid, direction: "down" });
              if (r.queue) { state.queue = r.queue; renderJobQueue(); } else refreshAll(true);
            } catch (err) { setVfdLine(`REORDER ERR: ${err.message}`); }
          });
        });
        pendEl.querySelectorAll(".q-rem-btn").forEach((b) => {
          b.addEventListener("click", async () => {
            try {
              const r = await apiPost("/api/queue/remove", { id: b.dataset.qid });
              if (r.queue) { state.queue = r.queue; renderJobQueue(); } else refreshAll(true);
            } catch (err) { setVfdLine(`REMOVE ERR: ${err.message}`); }
          });
        });
      }
    }

    const histEl = $("#queueHistoryList");
    if (histEl) {
      if (!history.length) {
        histEl.innerHTML = `<div class="queue-empty">NO RECENT COMPLETED JOBS.</div>`;
      } else {
        histEl.innerHTML = history
          .slice(0, 12)
          .map((h) => {
            const ok = h.status === "done" || h.status === "ok" || h.status === "completed";
            const cls = ok ? "ok" : h.status === "cancelled" ? "warn" : "err";
            const tLbl = escapeHtml(String(h.type || "job").toUpperCase());
            const lbl = escapeHtml(h.label || h.slug || "");
            const msg = h.message ? ` <span class="badge-dim">— ${escapeHtml(h.message)}</span>` : "";
            return `
              <div class="queue-row">
                <div class="queue-row-left">
                  <span class="pill-tag ${cls}">${escapeHtml(String(h.status || "done").toUpperCase())}</span>
                  <span class="pill-tag dim">${tLbl}</span>
                  <span class="queue-row-lbl">${lbl}${msg}</span>
                </div>
              </div>
            `;
          })
          .join("");
      }
    }
  }

  function renderSongTable() {
    const tbody = $("#songTableBody");
    updateCategoryCounts();
    const visible = getFilteredSortedSongs();
    updateBatchActionBar(visible.map((s) => s.slug));

    if (!state.songs.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="crt-empty">NO SONGS YET — PASTE A YOUTUBE LINK ABOVE, DRAG &amp; DROP AUDIO, OR CLICK '+ ADD / DROP'!</td></tr>`;
      return;
    }
    if (!visible.length) {
      const msg = state.songSearch
        ? `NO SONGS MATCH "${escapeHtml(state.songSearch)}" IN THIS CATEGORY.`
        : state.songCategory === "active"
          ? `ALL SONGS ARE TICKED OFF! SWITCH TO 'TICKED OFF ✓' OR 'ALL' TO VIEW THEM.`
          : `NO SONGS IN THIS CATEGORY.`;
      tbody.innerHTML = `<tr><td colspan="5" class="crt-empty">${msg}</td></tr>`;
      return;
    }

    tbody.innerHTML = visible
      .map((s) => {
        const sel = s.slug === state.selectedSlug ? "selected" : "";
        const tickCls = s.ticked ? "is-ticked" : "";
        const checked = state.selectedSlugs.has(s.slug) ? "checked" : "";
        const bpmStr = s.bpm ? Number(s.bpm).toFixed(1) : "--";
        const pct = Math.round((s.done_count / Math.max(1, s.total_stages || 6)) * 100);

        const pills = [];
        if (s.qa_valid === true) {
          pills.push(`<span class="pill-tag ok">READY</span>`);
        } else if (s.qa_valid === false) {
          pills.push(`<span class="pill-tag err">NEEDS FIX (${s.qa_errors || 0}E)</span>`);
        } else if (s.done_count > 0) {
          pills.push(`<span class="pill-tag warn">${s.done_count}/${s.total_stages} (${pct}%)</span>`);
        } else {
          pills.push(`<span class="pill-tag dim">UNCONVERTED</span>`);
        }

        const builds = s.builds || {};
        if (builds.ghwt && builds.ghwt.updated) {
          pills.push(builds.ghwt.outdated ? `<span class="pill-tag warn">GHWT OUTDATED</span>` : `<span class="pill-tag ok">GHWT &#10003;</span>`);
        }
        if (builds.clone_hero && builds.clone_hero.updated) {
          pills.push(builds.clone_hero.outdated ? `<span class="pill-tag warn">CH OUTDATED</span>` : `<span class="pill-tag ok">CH &#10003;</span>`);
        }

        const diags = s.diagnostics || [];
        const diagCnt = typeof s.diagnostic_count === "number" ? s.diagnostic_count : diags.length;
        if (diagCnt > 0) {
          const hasErr = diags.some((d) => d.severity === "error");
          pills.push(`<span class="pill-tag ${hasErr ? "err" : "warn"}">&#9888; ${diagCnt} WARN${diagCnt === 1 ? "" : "S"}</span>`);
        }
        if (s.language && s.language !== "auto") {
          pills.push(`<span class="pill-tag dim">${escapeHtml(String(s.language).toUpperCase())}</span>`);
        }

        const label = s.artist && s.artist !== "Unknown Artist" ? `${s.artist} — ${s.title}` : s.title || s.slug;
        const yearHtml = s.year ? ` <span class="song-row-year">(${escapeHtml(s.year)})</span>` : "";
        const canPlay = s.stems && s.stems.length > 0;

        // Compact expandable disclosure ONLY when there are details/diagnostics/quality notes
        const detailLines = [];
        for (const d of diags) {
          const cls = d.severity === "error" ? "badge-err" : d.severity === "warning" ? "badge-warn" : "badge-dim";
          detailLines.push(`<div class="${cls}">[${escapeHtml(String(d.severity || "warn").toUpperCase())}] ${escapeHtml(d.message || d.code || "")}</div>`);
        }
        const gLine = describeGuitarSource(s);
        if (gLine) detailLines.push(`<div class="${/RE-CHART/.test(gLine) ? "badge-warn" : "badge-dim"}">${escapeHtml(gLine)}</div>`);
        const qHtml = describeQuality(s);
        if (qHtml) detailLines.push(qHtml);
        if (s.chart_updated) detailLines.push(`<div class="badge-dim">Chart updated: ${formatWhen(s.chart_updated)}</div>`);

        const detailsHtml = detailLines.length
          ? `<details class="song-details-disclosure" data-slug="${escapeHtml(s.slug)}"${openDoubts.has(s.slug) ? " open" : ""}><summary>Details (${diagCnt ? `${diagCnt} alerts · ` : ""}${escapeHtml(s.slug)})</summary><div class="song-details-body">${detailLines.join("")}</div></details>`
          : "";

        return `
          <tr class="${sel} ${tickCls}" data-slug="${escapeHtml(s.slug)}">
            <td style="text-align:center;"><input type="checkbox" class="song-select-chk" data-slug="${escapeHtml(s.slug)}" ${checked} /></td>
            <td style="text-align:center;">
              <button type="button" class="tick-btn ${s.ticked ? "ticked" : ""}" data-slug="${escapeHtml(s.slug)}" data-ticked="${s.ticked ? "1" : "0"}" title="${s.ticked ? "Restore song to Active" : "Tick off completed song"}">&#10003;</button>
            </td>
            <td>
              <div class="song-row-head">
                <span class="song-row-title">${escapeHtml(label)}</span>${yearHtml}
                ${pills.join("")}
              </div>
              ${detailsHtml}
            </td>
            <td>${bpmStr}</td>
            <td>
              <div class="row-actions">
                ${canPlay ? `<button class="row-mini-btn act-play" data-slug="${escapeHtml(s.slug)}" title="Load & play separated stems">&#9654;</button>` : ""}
                ${s.has_notes_mid ? `<button class="row-mini-btn act-preview" data-slug="${escapeHtml(s.slug)}" title="Open 3D Highway Preview & Interactive Note Editor">PREVIEW/EDIT</button>` : ""}
                ${s.has_notes_mid || s.has_rpp ? `<button class="row-mini-btn act-files" data-slug="${escapeHtml(s.slug)}" title="Export GHWT:DE / Clone Hero & browse output files">EXPORT</button>` : ""}
                <button class="row-mini-btn act-edit" data-slug="${escapeHtml(s.slug)}" title="Edit Artist, Title, Year, Language, Lyrics, or Chords">&#9998;</button>
                <button class="row-mini-btn act-dup" data-slug="${escapeHtml(s.slug)}" title="Duplicate song (independent copy — experiment without affecting the original)">&#10697;</button>
                <button class="row-mini-btn del-btn act-del" data-slug="${escapeHtml(s.slug)}" title="Remove song & delete files">&#10005;</button>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("tr[data-slug]").forEach((row) => {
      row.addEventListener("click", (e) => {
        if (e.target.closest("button, details, input")) return;
        selectSong(row.dataset.slug, true);
      });
    });

    tbody.querySelectorAll(".song-select-chk").forEach((chk) => {
      chk.addEventListener("change", (e) => {
        e.stopPropagation();
        if (chk.checked) state.selectedSlugs.add(chk.dataset.slug);
        else state.selectedSlugs.delete(chk.dataset.slug);
        updateBatchActionBar(visible.map((s) => s.slug));
      });
    });

    tbody.querySelectorAll(".tick-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const cur = btn.dataset.ticked === "1";
        toggleSongTick(btn.dataset.slug, !cur);
      });
    });

    tbody.querySelectorAll(".act-play").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        await selectSong(btn.dataset.slug, true);
        setTimeout(() => playAudio(), 120);
      });
    });

    tbody.querySelectorAll(".act-preview").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        await selectSong(btn.dataset.slug, true);
        switchTab("preview");
      });
    });

    tbody.querySelectorAll("details[data-slug]").forEach((el) => {
      el.addEventListener("toggle", () => (el.open ? openDoubts.add(el.dataset.slug) : openDoubts.delete(el.dataset.slug)));
    });

    tbody.querySelectorAll(".act-edit").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        openEditModeForSong(btn.dataset.slug);
      });
    });

    tbody.querySelectorAll(".act-dup").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        promptDuplicateSong(btn.dataset.slug);
      });
    });

    tbody.querySelectorAll(".act-files").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        await selectSong(btn.dataset.slug, false);
        await refreshOutputFiles(btn.dataset.slug);
        switchTab("files");
      });
    });

    tbody.querySelectorAll(".act-del").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        promptDeleteSong(btn.dataset.slug);
      });
    });
  }

  function updateLiveKaraoke(curSec) {
    const phrases = state.vocalPhrases || [];
    const el = $("#lcdKaraokeLine");
    if (!el || !phrases.length) return;
    let activeIdx = -1;
    for (let i = 0; i < phrases.length; i++) {
      if (curSec >= phrases[i].start_sec - 0.25 && curSec <= phrases[i].end_sec + 0.5) {
        activeIdx = i;
        break;
      }
    }
    if (activeIdx !== state.lastKaraokeIdx) {
      state.lastKaraokeIdx = activeIdx;
      if (activeIdx >= 0) {
        el.textContent = `♪ ${phrases[activeIdx].text}`;
      } else {
        const nextP = phrases.find((p) => p.start_sec > curSec);
        el.textContent = nextP ? `♪ (next ${nextP.timestamp_mmss}) ${nextP.text}` : "♪ [INSTRUMENTAL / OUTRO]";
      }
      $$(".lyric-sync-row").forEach((r, idx) => r.classList.toggle("active-now", idx === activeIdx));
    }
  }

  function renderSyncedLyrics(detail) {
    const vqa = detail && detail.vocals_qa;
    const phrases = (vqa && vqa.phrases) || [];
    state.vocalPhrases = phrases;
    state.lastKaraokeIdx = -1;

    const list = $("#syncedLyricsList");
    const hdr = $("#lyricsHeaderLine");
    const lcdK = $("#lcdKaraokeLine");

    if (!phrases.length) {
      if (hdr) hdr.textContent = "SYNCED VOCAL PHRASES (NONE YET)";
      if (lcdK) lcdK.textContent = "♪ NO LYRICS GENERATED YET — RUN CONVERT SONG";
      if (list) list.innerHTML = `<div class="crt-empty">NO VOCAL PHRASES FOUND YET. CLICK 'CONVERT SONG' OR '✎ EDIT'.</div>`;
      return;
    }

    const backend = (vqa && vqa.align_backend) || "";
    const audit = (vqa && vqa.audit) || null;
    const auditPhrases = (audit && audit.phrases) || [];
    const auditBanner = $("#vocalAuditBanner");
    if (auditBanner) {
      if (audit && typeof audit.overall_sync_score === "number") {
        auditBanner.classList.remove("hidden");
        const eml = audit.early_mid_late || {};
        const progStr = ["early", "mid", "late"]
          .filter((k) => eml[k])
          .map((k) => `${k.toUpperCase()}: ${Math.round(eml[k].mean_sync_score)}/100`)
          .join(" · ");
        const cls = audit.verdict === "LOCKED" ? "badge-ok" : audit.verdict === "MINOR DRIFT" ? "badge-warn" : "badge-err";
        auditBanner.innerHTML = `SYNC AUDIT: <strong class="${cls}">${audit.overall_sync_score}/100 (${audit.verdict})</strong> · ${audit.locked_phrases} OK / ${audit.drift_phrases} DRIFT / ${audit.off_phrases} OFF${progStr ? ` · ${progStr}` : ""}`;
      } else {
        auditBanner.classList.add("hidden");
      }
    }
    if (hdr) hdr.textContent = `SYNCED LYRICS (${phrases.length} PHRASES · ${backend})`;
    if (lcdK) lcdK.textContent = `♪ ${phrases[0].text}  (${phrases.length} vocal phrases ready — press Play!)`;

    if (list) {
      list.innerHTML = phrases
        .map((p, idx) => {
          const ap = auditPhrases[idx];
          let badgeHtml = "";
          if (ap && typeof ap.sync_score === "number") {
            const bCls = ap.status === "LOCKED" ? "badge-ok" : ap.status === "DRIFT" ? "badge-warn" : "badge-err";
            const lagTxt = Math.abs(ap.onset_lag_ms || 0) >= 80 ? ` ${ap.onset_lag_ms > 0 ? "+" : ""}${Math.round(ap.onset_lag_ms)}ms` : "";
            const tip = (ap.issues && ap.issues.length) ? ` title="${ap.issues.join("; ").replace(/"/g, "&quot;")}"` : "";
            badgeHtml = `<span class="${bCls}" style="font-size:10px;white-space:nowrap;"${tip}>${ap.status} ${ap.sync_score}${lagTxt}</span> `;
          }
          return `
          <div class="lyric-sync-row" data-idx="${idx}">
            <button class="qa-ts-btn lyric-seek-btn" data-sec="${p.start_sec}">[${p.timestamp_mmss}]</button>
            ${badgeHtml}<span>${p.text}</span>
          </div>
        `;
        })
        .join("");
      list.querySelectorAll(".lyric-seek-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const sec = parseFloat(btn.dataset.sec) || 0;
          seekToSeconds(Math.max(0, sec - 0.2), true, "vocals");
          setVfdLine(`AUDITIONING VOCALS AT ${btn.textContent}`);
        });
      });
    }
  }

  function renderQAFindings(detail) {
    renderSyncedLyrics(detail);
    const qa = detail && detail.qa_report;
    const list = $("#qaFindingsList");
    if (!qa) {
      $("#qaTabCount").textContent = "0";
      $("#qaSummaryLine").textContent = `NO QA REPORT FOR '${detail ? detail.slug : "NONE"}' YET.`;
      list.innerHTML = `<div class="crt-empty">RUN PIPELINE OR CLICK 'VALIDATE MIDI' TO GENERATE TIMESTAMPED QA FINDINGS.</div>`;
      return;
    }

    const findings = qa.findings || [];
    $("#qaTabCount").textContent = String(findings.length);
    $("#qaSummaryLine").innerHTML = `${detail.slug}: ${
      qa.valid ? '<span class="badge-ok">PASS (0 FATAL ERRORS)</span>' : `<span class="badge-err">FAIL (${qa.error_count} ERRORS)</span>`
    } · ${qa.warning_count} WARNINGS`;

    if (!findings.length) {
      list.innerHTML = `<div class="crt-empty badge-ok">ZERO ERRORS AND ZERO WARNINGS — READY FOR REAPER &amp; GH TOOLKIT!</div>`;
      return;
    }

    list.innerHTML = findings
      .map(
        (f) => `
      <div class="qa-row ${f.severity}">
        <button class="qa-ts-btn" data-sec="${f.timestamp_sec}" data-track="${f.track}">[${f.timestamp_mmss}]</button>
        <span class="qa-track-tag">${f.track}</span>
        <span>${f.message}</span>
      </div>
    `
      )
      .join("");

    list.querySelectorAll(".qa-ts-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sec = parseFloat(btn.dataset.sec) || 0;
        const track = btn.dataset.track || "";
        const solo = track === "PART VOCALS" ? "vocals" : track === "PART GUITAR" ? "guitar" : track === "PART BASS" ? "bass" : track === "PART DRUMS" ? "drums" : null;
        seekToSeconds(Math.max(0, sec - 0.5), true, solo);
        setVfdLine(`AUDITIONING [${btn.textContent}] (${track})`);
      });
    });
  }

  async function selectSong(slug, reloadStems = true) {
    if (state.selectedSlug && state.selectedSlug !== slug) {
      saveCurrentEditorDraftNow();
    }
    state.selectedSlug = slug;
    renderSongTable();
    try {
      const detail = await apiGet(`/api/songs/${encodeURIComponent(slug)}`);
      state.selectedDetail = detail;

      const langTag = String(detail.language || "auto").toUpperCase();
      $("#orbTitle").textContent = detail.title || slug;
      $("#orbSub").textContent = detail.artist || "GHWT:DE";
      $("#lcdMetaTag").textContent = `GHWT:DE // 480 TPB // LANG: ${langTag}`;
      $("#lcdTrackName").textContent = `${detail.artist} — ${detail.title} [${slug}]`;
      $("#lcdTrackSub").textContent = `KEY: ${detail.key || "?"} · BPM: ${detail.bpm || "--"} · LANG: ${langTag} · STEMS: ${detail.stems.length} · RPP: ${detail.has_rpp ? "READY" : "NONE"}`;
      $("#bpmReadout").textContent = detail.bpm ? Number(detail.bpm).toFixed(1) : "---.-";
      $("#errReadout").textContent = String(detail.qa_errors || 0).padStart(2, "0");
      $("#footerPath").textContent = `READY DIR: ${detail.ready_dir}`;

      renderPatchbay(detail.stages);
      renderQAFindings(detail);
      renderSelectedDiagnostics(detail);
      refreshOutputFiles(slug);
      const chartChanged =
        state.chartSlug !== slug
        || (!state.chartData && detail.has_notes_mid)
        || (Boolean(detail.chart_updated) && state.chartUpdatedAt !== null && Math.abs(Number(detail.chart_updated) - Number(state.chartUpdatedAt)) > 0.01);
      if (chartChanged && !(state.chartSlug === slug && state.editorDirty)) {
        loadChartPreview(slug, detail.chart_updated);
      } else if (state.chartSlug === slug && detail.chart_updated && state.chartUpdatedAt === null) {
        state.chartUpdatedAt = detail.chart_updated;
      }

      const stemsAlreadyLoaded =
        state.loadedStemsSlug === slug
        && state.loadedStemCount === (detail.stems || []).length
        && state.loadedStemCount > 0;
      if (reloadStems && !stemsAlreadyLoaded && !(state.isPlaying && state.loadedStemsSlug === slug)) {
        loadSongStems(slug, detail.stems || []);
      }
    } catch (err) {
      setVfdLine(`ERROR LOADING '${slug}': ${err.message}`);
    }
  }

  async function refreshAll(preserveSelection = true) {
    try {
      const [status, songsResp] = await Promise.all([apiGet("/api/status"), apiGet("/api/songs")]);
      state.songs = songsResp.songs || [];
      state.config = status.config;

      // Update GPU telemetry
      const cuda = status.cuda || {};
      if (cuda.cuda_available) {
        const cap = (cuda.compute_capability || [6, 1]).join(".");
        $("#gpuBadge").textContent = `${(cuda.device_name || "CUDA GPU").replace("NVIDIA GeForce ", "")} · sm_${cap.replace(".", "")}`;
      } else {
        $("#gpuBadge").textContent = "CPU MODE";
      }

      // Sync Job State & Sequential Queue
      const running = Boolean((status.job && status.job.running) || (status.queue && status.queue.running));
      state.jobRunning = running;
      const runLabel = (status.job && status.job.running && status.job.song)
        || (status.queue && status.queue.current && (status.queue.current.slug || status.queue.current.label))
        || "";
      $("#jobStatePill").textContent = running ? `RUNNING: ${runLabel || "JOB"}` : "IDLE";
      $("#jobStatePill").classList.toggle("busy", running);
      $("#runLed").className = running ? "led-dot running" : "led-dot";
      if (status.queue) {
        state.queue = status.queue;
        renderJobQueue();
      } else {
        setVfdLine("SERVER RESTART NEEDED — Double-click Launch_GHWT_Factory.bat to upgrade the running port 7860 backend!");
        const strip = $("#selectedDiagStrip");
        if (strip) {
          strip.classList.remove("hidden");
          strip.innerHTML = `<div class="diag-item diag-err"><strong>⚠ OUTDATED BACKEND SERVER RUNNING:</strong> Your browser loaded the new UI, but an older server is still running on port 7860. Double-click <strong>Launch_GHWT_Factory.bat</strong> to seamlessly restart it so YouTube Import, Tick-Off, Queue, and GHWT Export work!</div>`;
        }
      }
      const rechartBtn = $("#btnPrevRechart");
      if (rechartBtn) {
        rechartBtn.disabled = running;
        rechartBtn.textContent = running ? "↻ CHARTING..." : "↻ RE-CHART";
      }

      // Sync Config Rack Controls (only on first load)
      if (!state._cfgInitialized && state.config) {
        state._cfgInitialized = true;
        const c = state.config;
        $("#cfgDemucsModel").value = (c.stems && c.stems.demucs_model) || "htdemucs_6s";
        $("#cfgWhisperModel").value = (c.vocals && c.vocals.whisperx_model) || "medium";
        // The default-language box offers the same languages as the song editor
        const otherLangs = $("#inLanguage optgroup");
        if ($("#cfgVocalLang") && otherLangs && !$("#cfgVocalLang optgroup")) $("#cfgVocalLang").append(otherLangs.cloneNode(true));
        if ($("#cfgVocalLang")) $("#cfgVocalLang").value = (c.vocals && c.vocals.language) || "auto";
        $("#cfgSanitizeFonts").checked = c.vocals ? c.vocals.sanitize_hungarian_fonts !== false : true;
        $("#cfgStarPower").checked = c.instruments ? c.instruments.generate_star_power !== false : true;
        if ($("#cfgGuitarSource")) $("#cfgGuitarSource").value = (c.instruments && c.instruments.guitar_source) || "auto";
        if ($("#cfgChordsStyle")) $("#cfgChordsStyle").value = (c.instruments && c.instruments.chords_style) || "auto";
        if ($("#cfgHopoStyle")) $("#cfgHopoStyle").value = (c.instruments && c.instruments.hopo_style) || "auto";
        if ($("#cfgGameplayEnhancement")) $("#cfgGameplayEnhancement").value = (c.instruments && c.instruments.gameplay_enhancement) || "balanced";
        if ($("#cfgSustainSens")) $("#cfgSustainSens").value = (c.instruments && c.instruments.sustain_sensitivity) || "auto";
        if ($("#cfgRhythmFill")) $("#cfgRhythmFill").value = (c.instruments && c.instruments.rhythm_fill) || "auto";
        if ($("#cfgAccentMode")) $("#cfgAccentMode").value = (c.vocals && c.vocals.ghwt_accent_mode) || "creative";
        updateKnobVisual($('.knob-unit[data-knob="demucs_segment"]'), (c.stems && c.stems.demucs_segment) || 7);
        updateKnobVisual($('.knob-unit[data-knob="peak_normalize_db"]'), (c.audio && c.audio.peak_normalize_db) ?? -1.0);
        updateKnobVisual($('.knob-unit[data-knob="phrase_gap_seconds"]'), (c.vocals && c.vocals.phrase_gap_seconds) ?? 1.5);
        const densKnob = $('.knob-unit[data-knob="note_density"]');
        if (densKnob) updateKnobVisual(densKnob, (c.instruments && c.instruments.note_density) ?? 1.0);
        $("#sylSanitizeState").textContent = `LANG: ${String((c.vocals && c.vocals.language) || "auto").toUpperCase()} · ACCENTS: ${String((c.vocals && c.vocals.ghwt_accent_mode) || "creative").toUpperCase()} · SANITIZE: ${$("#cfgSanitizeFonts").checked ? "ON" : "OFF"}`;
      }

      renderSongTable();

      if (state.songs.length) {
        const target =
          preserveSelection && state.selectedSlug && state.songs.some((s) => s.slug === state.selectedSlug)
            ? state.selectedSlug
            : state.songs[0].slug;
        const targetSong = state.songs.find((s) => s.slug === target);
        const targetStemCount = (targetSong && targetSong.stems && targetSong.stems.length) || 0;
        const needStemReload =
          state.loadedStemsSlug !== target || state.loadedStemCount !== targetStemCount;
        await selectSong(target, needStemReload);
      } else {
        state.selectedSlug = null;
        state.selectedDetail = null;
        unloadStems();
        $("#orbTitle").textContent = "NO DECK LOADED";
        $("#orbSub").textContent = "DROP AUDIO OR CLICK + ADD SONG";
        $("#lcdTrackName").textContent = "EMPTY QUEUE — DROP AN AUDIO FILE TO BEGIN";
        $("#lcdTrackSub").textContent = "100% LOCAL GPU WORKSTATION · ZERO TOKENS REQUIRED";
        $("#bpmReadout").textContent = "---.-";
        $("#errReadout").textContent = "00";
        renderPatchbay({});
        renderQAFindings(null);
        renderSelectedDiagnostics(null);
      }
    } catch (err) {
      setVfdLine(`SYNC ERROR: ${err.message}`);
    }
  }

  // ==================== PIPELINE, VALIDATE & REAPER BUTTONS ====================
  $("#btnRunSong").addEventListener("click", async () => {
    if (!state.selectedSlug) {
      setVfdLine("SELECT A SONG IN QUEUE OR LOAD ONE IN TAB 02 FIRST.");
      return;
    }
    try {
      const busy = Boolean(state.jobRunning);
      await apiPost("/api/pipeline/run", {
        song: state.selectedSlug,
        force: $("#chkForce").checked,
        skip_gpu_models: $("#chkSkipGpu").checked,
        max_retries: 2,
        enqueue: busy,
      });
      switchTab("console");
      setVfdLine(busy ? `QUEUED CONVERT FOR '${state.selectedSlug}'...` : `PIPELINE STARTED FOR '${state.selectedSlug}'...`);
      refreshAll(true);
    } catch (err) {
      setVfdLine(`CANNOT START: ${err.message}`);
    }
  });

  $("#btnRunAll").addEventListener("click", async () => {
    try {
      const busy = Boolean(state.jobRunning);
      await apiPost("/api/pipeline/run", {
        song: null,
        force: $("#chkForce").checked,
        skip_gpu_models: $("#chkSkipGpu").checked,
        max_retries: 2,
        enqueue: busy,
      });
      switchTab("console");
      setVfdLine(busy ? "QUEUED BATCH CONVERT FOR ALL INBOX SONGS..." : "BATCH PIPELINE STARTED FOR ALL INBOX SONGS...");
      refreshAll(true);
    } catch (err) {
      setVfdLine(`CANNOT START: ${err.message}`);
    }
  });

  $("#btnStopJob").addEventListener("click", async () => {
    try {
      const r = await apiPost("/api/pipeline/stop", {});
      setVfdLine(r.message || "STOP SIGNAL SENT.");
    } catch (err) {
      setVfdLine(`STOP ERROR: ${err.message}`);
    }
  });

  $("#btnValidate").addEventListener("click", async () => {
    if (!state.selectedSlug) return;
    try {
      const rep = await apiPost(`/api/validate/${encodeURIComponent(state.selectedSlug)}`, {});
      setVfdLine(`VALIDATE: ${rep.valid ? "PASS" : "FAIL"} (${rep.error_count} err / ${rep.warning_count} warn)`);
      await selectSong(state.selectedSlug, false);
      switchTab("qa");
    } catch (err) {
      setVfdLine(`VALIDATE ERROR: ${err.message}`);
    }
  });

  $("#btnOpenReaper").addEventListener("click", async () => {
    if (!state.selectedSlug) return;
    try {
      await apiPost(`/api/open/${encodeURIComponent(state.selectedSlug)}`, { target: "reaper" });
      setVfdLine(`LAUNCHING REAPER PROJECT FOR '${state.selectedSlug}'...`);
    } catch (err) {
      setVfdLine(`OPEN REAPER FAILED: ${err.message}`);
    }
  });

  function fmtLocalTimestamp(ts) {
    if (ts === null || ts === undefined || ts === "") return "";
    let ms = typeof ts === "number" ? ts : Number(ts);
    if (!Number.isFinite(ms)) {
      const parsed = Date.parse(String(ts));
      if (!Number.isFinite(parsed)) return "";
      ms = parsed;
    } else if (ms < 1e12) {
      ms = ms * 1000;
    }
    const d = new Date(ms);
    if (Number.isNaN(d.getTime())) return "";
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  async function refreshOutputFiles(slug) {
    const tbody = $("#outputFilesBody");
    const hdr = $("#filesFolderPath");
    if (!slug) return;
    try {
      const data = await apiGet(`/api/files/${encodeURIComponent(slug)}`);
      hdr.textContent = `FOLDER: ${data.folder}`;
      hdr.dataset.path = data.folder;
      const modBanner = $("#ghwtModBanner");
      const openModBtn = $("#btnOpenGhwtMod");
      if (data.ghwt_mod_dir) {
        if (openModBtn) openModBtn.classList.remove("hidden");
        if (modBanner) {
          modBanner.classList.remove("hidden");
          const builtTs = fmtLocalTimestamp(data.ghwt_updated);
          const tsTag = builtTs ? ` [COMPILED ${builtTs}]` : "";
          modBanner.textContent = `GHWT:DE MOD READY${tsTag} -> ${data.ghwt_mod_dir} — Replace any old '${data.ghwt_checksum}' folder in GHWT:DE DATA\\MODS\\`;
        }
      } else {
        if (openModBtn) openModBtn.classList.add("hidden");
        if (modBanner) {
          modBanner.classList.remove("hidden");
          const expNote = data.exports_dir ? ` Unified exports: ${data.exports_dir}` : "";
          modBanner.textContent = `NOTE: ready_to_edit/ is for REAPER editing. Click BUILD GHWT:DE MOD or EXPORT CLONE HERO above for drop-in game folders.${expNote}`;
        }
      }
      const chBanner = $("#cloneHeroBanner");
      const openChBtn = $("#btnOpenCloneHero");
      if (data.clone_hero_dir) {
        if (openChBtn) openChBtn.classList.remove("hidden");
        if (chBanner) {
          chBanner.classList.remove("hidden");
          const expTs = fmtLocalTimestamp(data.clone_hero_updated);
          const tsTag = expTs ? ` [EXPORTED ${expTs}]` : "";
          chBanner.textContent = `CLONE HERO READY${tsTag} -> ${data.clone_hero_dir} (copy '${data.clone_hero_folder}' into Clone Hero Songs/)`;
        }
      } else {
        if (openChBtn) openChBtn.classList.add("hidden");
        if (chBanner) chBanner.classList.add("hidden");
      }
      const files = data.files || [];
      if (!files.length) {
        tbody.innerHTML = `<tr><td colspan="3" class="crt-empty">NO OUTPUT FILES GENERATED YET — RUN THE PIPELINE FIRST.</td></tr>`;
        return;
      }
      tbody.innerHTML = files
        .map((f) => {
          const kb = f.size_bytes >= 1048576 ? `${(f.size_bytes / 1048576).toFixed(2)} MB` : `${(f.size_bytes / 1024).toFixed(1)} KB`;
          return `
            <tr>
              <td><strong>${f.name}</strong></td>
              <td>${kb}</td>
              <td><a class="qa-ts-btn" style="text-decoration:none;" href="${f.download_url}" download>DOWNLOAD</a></td>
            </tr>
          `;
        })
        .join("");
    } catch (_) {
      tbody.innerHTML = `<tr><td colspan="3" class="crt-empty">UNABLE TO LIST OUTPUT FILES.</td></tr>`;
    }
  }

  async function openFolderForSelected() {
    if (!state.selectedSlug) return;
    await refreshOutputFiles(state.selectedSlug);
    switchTab("files");
    try {
      const res = await apiPost(`/api/open/${encodeURIComponent(state.selectedSlug)}`, { target: "folder" });
      setVfdLine(`OPENED FOLDER: ${res.opened || state.selectedSlug}`);
    } catch (err) {
      setVfdLine(`EXPLORER NOTE (${err.message}) — ALL OUTPUT FILES ARE LISTED IN TAB 05 BELOW.`);
    }
  }

  const btnBuildGhwtMod = $("#btnBuildGhwtMod");
  if (btnBuildGhwtMod) {
    btnBuildGhwtMod.addEventListener("click", async () => {
      if (!state.selectedSlug) return;
      const targetSlug = state.selectedSlug;
      if (state.jobRunning || (state.queue && state.queue.running)) {
        await enqueueJobs([{ type: "export_ghwt", slug: targetSlug }], false);
        return;
      }
      btnBuildGhwtMod.disabled = true;
      const origTxt = btnBuildGhwtMod.textContent;
      try {
        const pendingDrafts = listUnsavedDraftsForSong(targetSlug);
        if (pendingDrafts.length > 0) {
          btnBuildGhwtMod.textContent = "SAVING DRAFTS...";
          setVfdLine(`AUTO-SAVING ${pendingDrafts.length} UNSAVED EDITOR DRAFT(S) TO notes.mid BEFORE GHWT:DE COMPILE...`);
          const flushed = await flushUnsavedDraftsForSong(targetSlug, { quiet: false });
          if (!flushed) {
            setVfdLine("GHWT:DE COMPILE ABORTED — COULD NOT FLUSH UNSAVED EDITOR DRAFTS TO notes.mid.");
            return;
          }
        }
        if (state.editorTimingDirty && (state.chartSlug === targetSlug || state.selectedSlug === targetSlug)) {
          btnBuildGhwtMod.textContent = "APPLYING TIMING...";
          const okTiming = await applySongTimingToServer();
          if (!okTiming) {
            setVfdLine("GHWT:DE COMPILE ABORTED — COULD NOT SAVE SONG TIMING BOUNDS.");
            return;
          }
        }
        btnBuildGhwtMod.textContent = "COMPILING MOD...";
        setVfdLine(`COMPILING GHWT:DE MOD (.pak.xen + FSB4) FOR ${targetSlug.toUpperCase()}...`);
        const res = await apiPost(`/api/compile_ghwt/${encodeURIComponent(targetSlug)}`, {});
        const stamp = fmtLocalTimestamp(res.compiled_at || Date.now());
        const outDir = res.mod_dir || `exports/GHWT_DE/${res.checksum}/`;
        setVfdLine(`GHWT:DE MOD READY [${stamp}] -> ${outDir} (REPLACE '${res.checksum}' IN DATA\\MODS\\)`);
        await refreshOutputFiles(targetSlug);
        const modBanner = $("#ghwtModBanner");
        if (modBanner) {
          modBanner.classList.remove("hidden");
          modBanner.textContent = `GHWT:DE MOD READY [COMPILED ${stamp}] -> ${outDir} — Replace any old '${res.checksum}' folder in GHWT:DE DATA\\MODS\\`;
        }
        refreshAll(true);
      } catch (err) {
        const msg = String(err.message || err);
        if (msg.toLowerCase().includes("unknown api endpoint")) {
          setVfdLine("SERVER OUTDATED — DOUBLE-CLICK Launch_GHWT_Factory.bat TO RELOAD THE BACKEND!");
        } else {
          setVfdLine(`GHWT:DE MOD COMPILE ERROR: ${msg}`);
        }
      } finally {
        btnBuildGhwtMod.disabled = false;
        btnBuildGhwtMod.textContent = origTxt;
      }
    });
  }

  const btnOpenGhwtMod = $("#btnOpenGhwtMod");
  if (btnOpenGhwtMod) {
    btnOpenGhwtMod.addEventListener("click", async () => {
      if (!state.selectedSlug) return;
      try {
        const res = await apiPost(`/api/open/${encodeURIComponent(state.selectedSlug)}`, { target: "ghwt_mod" });
        setVfdLine(`OPENED GHWT MOD FOLDER: ${res.opened || state.selectedSlug}`);
      } catch (err) {
        setVfdLine(`OPEN MOD FOLDER ERROR: ${err.message}`);
      }
    });
  }

  const btnExportCloneHero = $("#btnExportCloneHero");
  if (btnExportCloneHero) {
    btnExportCloneHero.addEventListener("click", async () => {
      if (!state.selectedSlug) return;
      const targetSlug = state.selectedSlug;
      if (state.jobRunning || (state.queue && state.queue.running)) {
        await enqueueJobs([{ type: "export_clone_hero", slug: targetSlug }], false);
        return;
      }
      btnExportCloneHero.disabled = true;
      const origTxt = btnExportCloneHero.textContent;
      try {
        const pendingDrafts = listUnsavedDraftsForSong(targetSlug);
        if (pendingDrafts.length > 0) {
          btnExportCloneHero.textContent = "SAVING DRAFTS...";
          setVfdLine(`AUTO-SAVING ${pendingDrafts.length} UNSAVED EDITOR DRAFT(S) TO notes.mid BEFORE CLONE HERO EXPORT...`);
          const flushed = await flushUnsavedDraftsForSong(targetSlug, { quiet: false });
          if (!flushed) {
            setVfdLine("CLONE HERO EXPORT ABORTED — COULD NOT FLUSH UNSAVED EDITOR DRAFTS TO notes.mid.");
            return;
          }
        }
        if (state.editorTimingDirty && (state.chartSlug === targetSlug || state.selectedSlug === targetSlug)) {
          btnExportCloneHero.textContent = "APPLYING TIMING...";
          const okTiming = await applySongTimingToServer();
          if (!okTiming) {
            setVfdLine("CLONE HERO EXPORT ABORTED — COULD NOT SAVE SONG TIMING BOUNDS.");
            return;
          }
        }
        btnExportCloneHero.textContent = "EXPORTING CH...";
        setVfdLine(`EXPORTING CLONE HERO SONG (OGG STEMS + MIDI + SONG.INI) FOR ${targetSlug.toUpperCase()}...`);
        const res = await apiPost(`/api/export_clone_hero/${encodeURIComponent(targetSlug)}`, {});
        const stamp = fmtLocalTimestamp(res.exported_at || Date.now());
        const outDir = res.export_dir || `exports/Clone_Hero/${res.folder_name}/`;
        setVfdLine(`CLONE HERO READY [${stamp}] -> ${outDir} (COPY '${res.folder_name}' INTO Songs/)`);
        await refreshOutputFiles(targetSlug);
        const chBanner = $("#cloneHeroBanner");
        if (chBanner) {
          chBanner.classList.remove("hidden");
          chBanner.textContent = `CLONE HERO READY [EXPORTED ${stamp}] -> ${outDir} (copy '${res.folder_name}' into Clone Hero Songs/)`;
        }
        refreshAll(true);
      } catch (err) {
        setVfdLine(`CLONE HERO EXPORT ERROR: ${err.message}`);
      } finally {
        btnExportCloneHero.disabled = false;
        btnExportCloneHero.textContent = origTxt;
      }
    });
  }

  const btnQueueGhwt = $("#btnQueueGhwt");
  if (btnQueueGhwt) {
    btnQueueGhwt.addEventListener("click", () => {
      if (state.selectedSlug) enqueueJobs([{ type: "export_ghwt", slug: state.selectedSlug }], false);
    });
  }
  const btnQueueCloneHero = $("#btnQueueCloneHero");
  if (btnQueueCloneHero) {
    btnQueueCloneHero.addEventListener("click", () => {
      if (state.selectedSlug) enqueueJobs([{ type: "export_clone_hero", slug: state.selectedSlug }], false);
    });
  }
  const btnQueueBoth = $("#btnQueueBoth");
  if (btnQueueBoth) {
    btnQueueBoth.addEventListener("click", () => {
      if (state.selectedSlug) enqueueJobs([{ type: "export_both", slug: state.selectedSlug }], false);
    });
  }
  const btnOpenExportsTab1 = $("#btnOpenExportsTab1");
  if (btnOpenExportsTab1) btnOpenExportsTab1.addEventListener("click", () => openExportsFolder(""));
  const btnOpenExportsTab5 = $("#btnOpenExportsTab5");
  if (btnOpenExportsTab5) btnOpenExportsTab5.addEventListener("click", () => openExportsFolder(""));

  const btnOpenCloneHero = $("#btnOpenCloneHero");
  if (btnOpenCloneHero) {
    btnOpenCloneHero.addEventListener("click", async () => {
      if (!state.selectedSlug) return;
      try {
        const res = await apiPost(`/api/open/${encodeURIComponent(state.selectedSlug)}`, { target: "clone_hero" });
        setVfdLine(`OPENED CLONE HERO FOLDER: ${res.opened || state.selectedSlug}`);
      } catch (err) {
        setVfdLine(`OPEN CLONE HERO ERROR: ${err.message}`);
      }
    });
  }

  const btnAuditVocals = $("#btnAuditVocals");
  if (btnAuditVocals) {
    btnAuditVocals.addEventListener("click", async () => {
      if (!state.selectedSlug) return;
      btnAuditVocals.disabled = true;
      const origTxt = btnAuditVocals.textContent;
      btnAuditVocals.textContent = "AUDITING...";
      setVfdLine(`RUNNING RIGOROUS VOCAL ALIGNMENT AUDIT FOR ${state.selectedSlug.toUpperCase()}...`);
      try {
        const res = await apiPost(`/api/audit_vocals/${encodeURIComponent(state.selectedSlug)}`, {});
        const a = res.audit || {};
        setVfdLine(`VOCAL AUDIT: ${a.overall_sync_score}/100 (${a.verdict}) — ${a.off_phrases || 0} OFF, ${a.drift_phrases || 0} DRIFT`);
        await selectSong(state.selectedSlug, false);
      } catch (err) {
        setVfdLine(`VOCAL AUDIT ERROR: ${err.message}`);
      } finally {
        btnAuditVocals.disabled = false;
        btnAuditVocals.textContent = origTxt;
      }
    });
  }

  $("#btnOpenFolder").addEventListener("click", openFolderForSelected);
  $("#btnOpenFolderInline").addEventListener("click", openFolderForSelected);
  $("#btnCopyPath").addEventListener("click", async () => {
    const p = $("#filesFolderPath").dataset.path || "";
    if (!p) return;
    try {
      await navigator.clipboard.writeText(p);
      setVfdLine(`COPIED PATH TO CLIPBOARD: ${p}`);
    } catch (_) {
      window.prompt("Copy folder path:", p);
    }
  });

  $("#btnRefresh").addEventListener("click", () => refreshAll(true));

  $("#btnPrevSong").addEventListener("click", () => {
    if (!state.songs.length) return;
    const idx = state.songs.findIndex((s) => s.slug === state.selectedSlug);
    const nextIdx = (idx - 1 + state.songs.length) % state.songs.length;
    selectSong(state.songs[nextIdx].slug, true);
  });
  $("#btnNextSong").addEventListener("click", () => {
    if (!state.songs.length) return;
    const idx = state.songs.findIndex((s) => s.slug === state.selectedSlug);
    const nextIdx = (idx + 1) % state.songs.length;
    selectSong(state.songs[nextIdx].slug, true);
  });

  // ==================== SAVE CONFIG.YAML ====================
  async function saveCurrentConfig() {
    const payload = {
      demucs_model: $("#cfgDemucsModel").value,
      whisperx_model: $("#cfgWhisperModel").value,
      language: ($("#cfgVocalLang") && $("#cfgVocalLang").value) || "auto",
      sanitize_hungarian_fonts: $("#cfgSanitizeFonts").checked,
      generate_star_power: $("#cfgStarPower").checked,
      demucs_segment: parseInt($('.knob-unit[data-knob="demucs_segment"]').dataset.value, 10),
      peak_normalize_db: parseFloat($('.knob-unit[data-knob="peak_normalize_db"]').dataset.value),
      phrase_gap_seconds: parseFloat($('.knob-unit[data-knob="phrase_gap_seconds"]').dataset.value),
      note_density: parseFloat(($('.knob-unit[data-knob="note_density"]') || { dataset: { value: "1.0" } }).dataset.value),
      guitar_source: ($("#cfgGuitarSource") && $("#cfgGuitarSource").value) || "auto",
      chords_style: ($("#cfgChordsStyle") && $("#cfgChordsStyle").value) || "auto",
      hopo_style: ($("#cfgHopoStyle") && $("#cfgHopoStyle").value) || "auto",
      gameplay_enhancement: ($("#cfgGameplayEnhancement") && $("#cfgGameplayEnhancement").value) || "balanced",
      sustain_sensitivity: ($("#cfgSustainSens") && $("#cfgSustainSens").value) || "auto",
      rhythm_fill: ($("#cfgRhythmFill") && $("#cfgRhythmFill").value) || "auto",
      ghwt_accent_mode: ($("#cfgAccentMode") && $("#cfgAccentMode").value) || "creative",
    };
    await apiPost("/api/config", payload);
    $("#sylSanitizeState").textContent = `LANG: ${String(payload.language).toUpperCase()} · ACCENTS: ${String(payload.ghwt_accent_mode).toUpperCase()} · SANITIZE: ${payload.sanitize_hungarian_fonts ? "ON" : "OFF"}`;
    return payload;
  }

  $("#btnSaveConfig").addEventListener("click", async () => {
    try {
      await saveCurrentConfig();
      setVfdLine("EEPROM WRITE OK -> config.yaml UPDATED.");
      triggerSyllabifyPreview();
    } catch (err) {
      setVfdLine(`CONFIG SAVE ERROR: ${err.message}`);
    }
  });

  // ==================== INBOX LOADER & SMART FILENAME PARSER ====================
  function translitHungarianSlug(text) {
    const map = { á: "a", é: "e", í: "i", ó: "o", ö: "o", ő: "o", ú: "u", ü: "u", ű: "u" };
    return text
      .toLowerCase()
      .replace(/[áéíóöőúüű]/g, (c) => map[c] || c)
      .normalize("NFKD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "");
  }

  function stripFilenameJunkJs(s) {
    let out = String(s || "").trim();
    for (let i = 0; i < 4; i++) {
      const prev = out;
      out = out
        .replace(/[\s_\-\.]*[\(\[][A-Za-z0-9_\-]{11}[\)\]]\s*$/g, "")
        .replace(/\s*[-–—]\s*(?=[A-Za-z0-9_\-]{11}\s*$)(?=.*[A-Z])(?=.*[a-z])(?=.*[0-9_\-])[A-Za-z0-9_\-]{11}\s*$/g, "")
        .replace(/\s*[-–—]\s*topic\s*$/i, "")
        .replace(/\s*[\(\[](?:official\s*(?:hd\s*|4k\s*)?(?:music\s*)?(?:video|audio|lyric(?:s)?(?:\s*video)?|visualizer)|(?:with\s+)?lyric(?:s)?(?:\s*video)?|(?:hd|hq|4k|1080p|720p)\s*(?:music\s*)?(?:video|audio)?|audio|320\s*kbps|(?:\d{4}\s+)?remaster(?:ed)?(?:\s*\d{4})?|radio\s*edit|album\s*version|single\s*version|deluxe\s*edition|bonus\s*track|explicit|clean|live|visualizer|mv|topic)[\)\]]/gi, "")
        .trim();
      if (out === prev) break;
    }
    return out.replace(/\s{2,}/g, " ").trim();
  }

  function parseFilenameLocally(filename) {
    let base = filename.replace(/\.[^.]+$/, "");
    // Strip yt-dlp 11-char IDs BEFORE replacing underscores so IDs with '_' stay intact!
    base = stripFilenameJunkJs(base);
    if (base.includes("_-_")) base = base.replace(/_-_/g, " - ").replace(/_/g, " ");
    else if (!base.includes(" ") && base.includes("_")) base = base.replace(/_/g, " ");

    base = stripFilenameJunkJs(base).replace(/^\s*\d{1,3}\s*(?:[\.\)\-_]|\s-\s)\s*/, "").trim();
    base = stripFilenameJunkJs(base);

    let year = "";
    const ym = base.match(/\s*[\(\[]?(19[5-9]\d|20[0-3]\d)[\)\]]?\s*$/);
    if (ym) {
      year = ym[1];
      base = base.slice(0, ym.index).replace(/[\s\-–—]+$/, "");
    }

    let artist = "";
    let title = base.replace(/\s{2,}/g, " ").trim();
    for (const sep of [" - ", " – ", " — "]) {
      const idx = title.indexOf(sep);
      if (idx > 0) {
        artist = stripFilenameJunkJs(title.slice(0, idx));
        title = stripFilenameJunkJs(title.slice(idx + sep.length));
        break;
      }
    }
    // Collapse spaced band tokens like "30 y" -> "30Y"
    artist = artist.replace(/\b(\d+)\s+([a-zA-Z])\b/g, (_, d, ch) => `${d}${ch.toUpperCase()}`);
    const slug = translitHungarianSlug(artist ? `${artist} ${title}` : title) || "song";
    return { artist, title, year, slug };
  }

  async function autoIdentifyMetadata(rawName, offerLyrics = true, audioFile = null) {
    if (!rawName && !audioFile && !state.editingSlug) return;
    const fb = $("#intakeFeedback");
    fb.textContent = audioFile ? "READING EMBEDDED AUDIO TAGS..." : "IDENTIFYING ARTIST & TITLE...";
    try {
      let info;
      if (audioFile) {
        const res = await fetch(`/api/probe/metadata?filename=${encodeURIComponent(audioFile.name)}`, {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: audioFile,
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        info = await res.json();
      } else {
        info = await apiPost("/api/lookup/metadata", {
          filename: rawName || "",
          slug: state.editingSlug || "",
        });
      }

      if (info.artist) $("#inArtist").value = info.artist;
      if (info.title) $("#inTitle").value = info.title;
      if (info.year) $("#inYear").value = String(info.year);
      if (info.genre) $("#inGenre").value = info.genre;
      if (!state.editingSlug && info.slug) $("#inSlug").value = info.slug;
      state.intakeLoadedArtist = ($("#inArtist").value || "").trim();
      state.intakeLoadedTitle = ($("#inTitle").value || "").trim();
      if ($("#relookupBanner")) $("#relookupBanner").classList.add("hidden");

      const srcTag = String(info.matched_via || "filename").toUpperCase();
      if (info.has_embedded_tags || info.matched_via === "lrclib" || info.matched_via === "metadata+lrclib") {
        fb.textContent = `DETECTED (${srcTag}): ${info.artist || "?"} — ${info.title || "?"}`;
        setVfdLine(`AUTO-IDENTIFIED (${srcTag}): ${info.artist} — ${info.title}`);
        if (offerLyrics && info.plain_lyrics && !$("#inLyrics").value.trim()) {
          const box = $("#lyricsLookupBox");
          box.classList.remove("hidden");
          box.innerHTML = `
            <div class="lookup-hit">
              <span>FOUND OFFICIAL LYRICS FOR <strong>${info.artist} — ${info.title}</strong></span>
              <button type="button" class="row-mini-btn" id="btnApplyAutoLyrics">USE LYRICS</button>
            </div>
          `;
          $("#btnApplyAutoLyrics").addEventListener("click", () => {
            $("#inLyrics").value = info.plain_lyrics;
            box.classList.add("hidden");
            triggerSyllabifyPreview();
            setVfdLine(`APPLIED OFFICIAL LYRICS FOR ${info.artist} — ${info.title}.`);
          });
        }
      } else {
        fb.textContent = "PARSED FROM FILENAME.";
      }
    } catch (_) {
      fb.textContent = "";
    }
  }

  function attachAudioFile(file) {
    if (!file) return;
    setIntakeNewMode();
    state.droppedAudioFile = file;
    $("#lblAudioFile").textContent = `${file.name} (${(file.size / 1048576).toFixed(2)} MB)`;

    // 1. Instant local filename cleanup & slug transliteration (while embedded audio tags load)
    const local = parseFilenameLocally(file.name);
    $("#inArtist").value = local.artist;
    $("#inTitle").value = local.title;
    $("#inYear").value = local.year;
    $("#inSlug").value = local.slug;
    state.intakeLoadedArtist = (local.artist || "").trim();
    state.intakeLoadedTitle = (local.title || "").trim();
    if ($("#relookupBanner")) $("#relookupBanner").classList.add("hidden");

    switchTab("intake");
    setVfdLine(`STAGED AUDIO: ${file.name} — READING EMBEDDED METADATA...`);

    // 2. Probe embedded audio metadata tags (ID3/FLAC/OGG/MP4) + LRCLIB official lyrics!
    autoIdentifyMetadata(file.name, true, file);
  }

  $("#btnAutoIdentify").addEventListener("click", () => {
    const file = state.droppedAudioFile || ($("#fileAudio").files && $("#fileAudio").files[0]) || null;
    const raw = (file && file.name) || buildSearchQuery();
    autoIdentifyMetadata(raw, true, file);
  });

  $("#fileAudio").addEventListener("change", (e) => attachAudioFile(e.target.files[0]));
  $("#fileInstMidi").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (!f) return;
    state.droppedMidiFile = f;
    $("#lblMidiFile").textContent = f.name;
  });

  // Unified Drag & Drop handler (works ANYWHERE on the entire window + the glowing CRT orb!)
  async function handleDroppedFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    let handledAny = false;
    // First attach audio if present (resets intake form to New Song mode)
    const audioFiles = files.filter((f) => /\.(flac|wav|mp3|ogg|m4a)$/i.test(f.name));
    if (audioFiles.length) {
      attachAudioFile(audioFiles[0]);
      handledAny = true;
    }
    for (const f of files) {
      if (/\.(mid|midi)$/i.test(f.name)) {
        state.droppedMidiFile = f;
        $("#lblMidiFile").textContent = f.name;
        switchTab("intake");
        handledAny = true;
      } else if (/\.txt$/i.test(f.name)) {
        try {
          const txt = await f.text();
          if (/chord|akkord|tab/i.test(f.name)) {
            $("#inChords").value = txt;
          } else {
            $("#inLyrics").value = txt;
            triggerSyllabifyPreview();
          }
          switchTab("intake");
          handledAny = true;
        } catch (_) {}
      }
    }
    if (!handledAny) {
      setVfdLine("UNSUPPORTED DROP — DROP .MP3, .WAV, .FLAC, .TXT OR .MID FILES.");
    }
  }

  function hasDraggedFiles(e) {
    const dt = e.dataTransfer;
    if (!dt) return false;
    if (dt.types && Array.from(dt.types).includes("Files")) return true;
    return Boolean(dt.files && dt.files.length);
  }

  let windowDragDepth = 0;
  const winOverlay = $("#windowDropOverlay");
  const orbDrop = $("#orbDropZone");

  window.addEventListener("dragenter", (e) => {
    if (!hasDraggedFiles(e)) return;
    e.preventDefault();
    windowDragDepth += 1;
    if (winOverlay) winOverlay.classList.remove("hidden");
    if (orbDrop) orbDrop.classList.add("dragover");
  });

  window.addEventListener("dragover", (e) => {
    if (!hasDraggedFiles(e)) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    if (winOverlay) winOverlay.classList.remove("hidden");
  });

  window.addEventListener("dragleave", (e) => {
    if (!hasDraggedFiles(e)) return;
    e.preventDefault();
    windowDragDepth = Math.max(0, windowDragDepth - 1);
    if (windowDragDepth === 0) {
      if (winOverlay) winOverlay.classList.add("hidden");
      if (orbDrop) orbDrop.classList.remove("dragover");
    }
  });

  window.addEventListener("drop", (e) => {
    if (!hasDraggedFiles(e)) return;
    e.preventDefault();
    windowDragDepth = 0;
    if (winOverlay) winOverlay.classList.add("hidden");
    if (orbDrop) orbDrop.classList.remove("dragover");
    handleDroppedFiles(e.dataTransfer && e.dataTransfer.files);
  });

  async function submitInbox(andRun = false) {
    const fb = $("#intakeFeedback");
    const audioFile = state.droppedAudioFile || $("#fileAudio").files[0];
    if (!audioFile) {
      fb.textContent = "SELECT AN AUDIO FILE FIRST!";
      return;
    }
    fb.textContent = "CREATING INBOX FOLDER...";
    try {
      const created = await apiPost("/api/inbox/create", {
        slug: $("#inSlug").value.trim() || audioFile.name.replace(/\.[^.]+$/, ""),
        artist: $("#inArtist").value.trim(),
        title: $("#inTitle").value.trim(),
        year: $("#inYear").value.trim(),
        genre: $("#inGenre").value.trim(),
        language: ($("#inLanguage") && $("#inLanguage").value) || "auto",
        guitar_source: ($("#inGuitarSource") && $("#inGuitarSource").value) || "auto",
        lyrics: $("#inLyrics").value,
        chords: $("#inChords").value,
      });
      const slug = created.slug;

      fb.textContent = `UPLOADING ${audioFile.name}...`;
      const upRes = await fetch(`/api/inbox/${encodeURIComponent(slug)}/upload?filename=${encodeURIComponent(audioFile.name)}`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: audioFile,
      });
      if (!upRes.ok) throw new Error("Audio upload failed");

      const midiFile = state.droppedMidiFile || $("#fileInstMidi").files[0];
      if (midiFile) {
        fb.textContent = `UPLOADING ${midiFile.name}...`;
        await fetch(`/api/inbox/${encodeURIComponent(slug)}/upload?filename=${encodeURIComponent(midiFile.name)}`, {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: midiFile,
        });
      }

      fb.textContent = `READY: inbox/${slug}/`;
      setVfdLine(`LOADED inbox/${slug}/ SUCCESSFULLY.`);
      state.selectedSlug = slug;
      await refreshAll(true);

      if (andRun) {
        await apiPost("/api/pipeline/run", {
          song: slug,
          force: $("#chkForce").checked,
          skip_gpu_models: $("#chkSkipGpu").checked,
          max_retries: 2,
        });
        switchTab("console");
      } else {
        switchTab("queue");
      }
    } catch (err) {
      fb.textContent = `ERR: ${err.message}`;
    }
  }

  $("#btnLoadInbox").addEventListener("click", () => submitInbox(false));
  $("#btnLoadAndRun").addEventListener("click", () => submitInbox(true));

  // ==================== EDIT EXISTING SONG LYRICS / CHORDS / META ====================
  function setIntakeNewMode() {
    state.editingSlug = null;
    $("#editModeBanner").classList.add("hidden");
    $("#uploadSlotsWrap").classList.remove("hidden");
    $("#btnLoadAndRun").classList.remove("hidden");
    $("#btnLoadInbox").classList.remove("hidden");
    $("#btnSaveInfoOnly").classList.add("hidden");
    $("#btnSaveLyricsAndResync").classList.add("hidden");
    $("#inSlug").disabled = false;
    $("#inSlug").value = "";
    $("#inArtist").value = "";
    $("#inTitle").value = "";
    $("#inYear").value = "";
    $("#inGenre").value = "Alternative Rock";
    if ($("#inLanguage")) $("#inLanguage").value = "auto";
    if ($("#inGuitarSource")) $("#inGuitarSource").value = "auto";
    $("#inLyrics").value = "";
    $("#inChords").value = "";
    $("#lblAudioFile").textContent = "Click or drop .wav / .flac / .mp3 here";
    $("#lblMidiFile").textContent = "Optional (from Autochart etc.)";
    state.droppedAudioFile = null;
    state.droppedMidiFile = null;
    state.intakeLoadedArtist = "";
    state.intakeLoadedTitle = "";
    if ($("#relookupBanner")) $("#relookupBanner").classList.add("hidden");
    $("#intakeFeedback").textContent = "";
    triggerSyllabifyPreview();
  }

  async function openEditModeForSong(slug) {
    try {
      const data = await apiGet(`/api/inbox/${encodeURIComponent(slug)}/texts`);
      state.editingSlug = slug;
      $("#editModeText").textContent =
        data.lyrics_source === "auto_transcribed"
          ? `EDITING '${slug}' — AUTO-TRANSCRIBED LYRICS LOADED BELOW! FIX ANY WORD & CLICK 'SAVE & RE-SYNC VOCALS'.`
          : `EDITING '${slug}' — YOUR SEPARATED STEMS WILL BE KEPT (FAST RE-SYNC)!`;
      $("#editModeBanner").classList.remove("hidden");
      $("#uploadSlotsWrap").classList.add("hidden");
      $("#btnLoadAndRun").classList.add("hidden");
      $("#btnLoadInbox").classList.add("hidden");
      $("#btnSaveInfoOnly").classList.remove("hidden");
      $("#btnSaveLyricsAndResync").classList.remove("hidden");

      $("#inSlug").value = slug;
      $("#inSlug").disabled = true;
      $("#inArtist").value = data.artist || "";
      $("#inTitle").value = data.title || "";
      $("#inYear").value = data.year || "";
      $("#inGenre").value = data.genre || "Alternative Rock";
      if ($("#inLanguage")) $("#inLanguage").value = data.language || "auto";
      // A value the list does not know would leave the box empty
      if ($("#inLanguage") && !$("#inLanguage").value) $("#inLanguage").value = "auto";
      if ($("#inGuitarSource")) $("#inGuitarSource").value = data.guitar_source || "auto";
      $("#inLyrics").value = data.lyrics || "";
      $("#inChords").value = data.chords || "";
      state.intakeLoadedArtist = (data.artist || "").trim();
      state.intakeLoadedTitle = (data.title || "").trim();
      if ($("#relookupBanner")) $("#relookupBanner").classList.add("hidden");
      $("#intakeFeedback").textContent = "";
      switchTab("intake");
      triggerSyllabifyPreview();
    } catch (err) {
      setVfdLine(`COULD NOT LOAD LYRICS FOR '${slug}': ${err.message}`);
    }
  }

  $("#btnQuickAdd").addEventListener("click", () => {
    setIntakeNewMode();
    switchTab("intake");
  });
  $("#btnSwitchToNewSong").addEventListener("click", () => {
    setIntakeNewMode();
    $("#lyricsLookupBox").classList.add("hidden");
    $("#chordVerifyBanner").classList.add("hidden");
  });

  // ==================== LYRICS AUTO-FETCH (LRCLIB) & CHORD VERIFICATION ====================
  function buildSearchQuery() {
    const artist = $("#inArtist").value.trim();
    const title = $("#inTitle").value.trim();
    const slug = $("#inSlug").value.trim();
    const cleanArtist = artist && artist.toLowerCase() !== "unknown artist" ? artist : "";
    const parts = [cleanArtist, title].filter(Boolean).join(" ").trim();
    return parts || slug.replace(/[_\-]+/g, " ").trim();
  }

  $("#btnFetchLyrics").addEventListener("click", async () => {
    const box = $("#lyricsLookupBox");
    const q = buildSearchQuery();
    if (!q) {
      box.classList.remove("hidden");
      box.innerHTML = `<span class="badge-warn">TYPE AN ARTIST OR SONG TITLE FIRST!</span>`;
      return;
    }
    box.classList.remove("hidden");
    box.innerHTML = `<span class="micro-mono">SEARCHING LRCLIB FOR "${q}"...</span>`;
    try {
      const resp = await apiPost("/api/lookup/lyrics", {
        slug: state.editingSlug || state.selectedSlug || "",
        query: q,
        artist: $("#inArtist").value.trim(),
        title: $("#inTitle").value.trim(),
      });
      const hits = resp.results || [];
      if (!hits.length) {
        box.innerHTML = `<span class="badge-warn">NO EXACT HIT ON LRCLIB — TRY THE 'GENIUS' OR 'ZENESZÖVEG' BUTTON NEXT TO IT!</span>`;
        return;
      }
      box.innerHTML = hits
        .map((h, idx) => {
          const matchBadge =
            h.whisper_match_percent !== null && h.whisper_match_percent !== undefined
              ? `<span class="${h.whisper_match_percent >= 40 ? "badge-ok" : "badge-warn"}">(${h.whisper_match_percent}% audio match)</span>`
              : "";
          return `
            <div class="lookup-hit">
              <span><strong>${h.artist}</strong> — ${h.title} ${matchBadge}</span>
              <button type="button" class="row-mini-btn use-lyr-btn" data-idx="${idx}">USE LYRICS</button>
            </div>
          `;
        })
        .join("");

      box.querySelectorAll(".use-lyr-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const chosen = hits[parseInt(btn.dataset.idx, 10)];
          if (!chosen) return;
          $("#inLyrics").value = chosen.plain_lyrics;
          if (!$("#inArtist").value.trim() || $("#inArtist").value.trim() === "Unknown Artist") {
            $("#inArtist").value = chosen.artist;
          }
          if (!$("#inTitle").value.trim()) {
            $("#inTitle").value = chosen.title;
          }
          box.classList.add("hidden");
          triggerSyllabifyPreview();
          setVfdLine(`LOADED OFFICIAL LYRICS: ${chosen.artist} — ${chosen.title} (LRCLIB)`);
        });
      });
    } catch (err) {
      box.innerHTML = `<span class="badge-err">LOOKUP ERROR: ${err.message}</span>`;
    }
  });

  $("#btnDetectChords").addEventListener("click", async () => {
    const slug = state.editingSlug || state.selectedSlug;
    const banner = $("#chordVerifyBanner");
    if (!slug) {
      banner.classList.remove("hidden");
      banner.innerHTML = `<span class="badge-warn">SELECT OR CONVERT A SONG FIRST SO STEMS EXIST.</span>`;
      return;
    }
    banner.classList.remove("hidden");
    banner.innerHTML = `<span class="micro-mono">ANALYZING GUITAR &amp; BASS STEMS OFFLINE...</span>`;
    try {
      const res = await apiPost(`/api/analyze/chords/${encodeURIComponent(slug)}`, {
        user_chords: $("#inChords").value,
      });
      const ver = res.verification;
      const verHtml = ver
        ? ` · YOUR CHORDS: <span class="${ver.match_percent >= 70 ? "badge-ok" : "badge-warn"}">${ver.match_percent}% (${ver.verdict})</span>`
        : "";
      banner.innerHTML = `
        <span>AUDIO KEY: <strong class="badge-ok">${res.key}</strong> · TOP: <strong>${(res.top_chords || []).join(" ")}</strong>${verHtml}</span>
        <button type="button" class="row-mini-btn" id="btnApplyDetectedChords">USE DETECTED CHORDS</button>
      `;
      $("#btnApplyDetectedChords").addEventListener("click", () => {
        $("#inChords").value = res.chords_text;
        setVfdLine(`APPLIED OFFLINE DETECTED CHORDS (KEY ${res.key}).`);
      });
    } catch (err) {
      banner.innerHTML = `<span class="badge-err">${err.message}</span>`;
    }
  });

  async function openExternalInFirefox(url) {
    try {
      await apiPost("/api/open_url", { url });
    } catch (_) {
      window.open(url, "_blank");
    }
  }

  const btnWebGenius = $("#btnWebGenius");
  if (btnWebGenius) {
    btnWebGenius.addEventListener("click", () => {
      const q = encodeURIComponent(buildSearchQuery());
      openExternalInFirefox(`https://genius.com/search?q=${q}`);
    });
  }
  $("#btnWebZeneszoveg").addEventListener("click", () => {
    const q = encodeURIComponent(`${buildSearchQuery()} zeneszöveg`);
    openExternalInFirefox(`https://www.google.com/search?q=site:zeneszoveg.hu+${q}`);
  });
  $("#btnWebGitartab").addEventListener("click", () => {
    const q = encodeURIComponent(`${buildSearchQuery()} akkord`);
    openExternalInFirefox(`https://www.google.com/search?q=site:gitartab.hu+OR+site:akord.hu+${q}`);
  });
  $("#btnWebUG").addEventListener("click", () => {
    const q = encodeURIComponent(buildSearchQuery());
    openExternalInFirefox(`https://www.ultimate-guitar.com/search.php?search_type=title&value=${q}`);
  });
  const btnEditCur = $("#btnEditCurrentLyrics");
  if (btnEditCur) {
    btnEditCur.addEventListener("click", () => {
      if (state.selectedSlug) openEditModeForSong(state.selectedSlug);
    });
  }

  $("#btnSaveInfoOnly").addEventListener("click", async () => {
    const slug = state.editingSlug;
    if (!slug) return;
    const fb = $("#intakeFeedback");
    fb.textContent = "SAVING ARTIST / TITLE / SONG.INI...";
    try {
      await apiPost(`/api/inbox/${encodeURIComponent(slug)}/texts`, {
        artist: $("#inArtist").value.trim(),
        title: $("#inTitle").value.trim(),
        year: $("#inYear").value.trim(),
        genre: $("#inGenre").value.trim(),
        language: ($("#inLanguage") && $("#inLanguage").value) || "auto",
        guitar_source: ($("#inGuitarSource") && $("#inGuitarSource").value) || "auto",
        metadata_only: true,
      });
      fb.textContent = "SAVED! SONG.INI & .RPP UPDATED.";
      setVfdLine(`UPDATED METADATA FOR '${slug}' (NO RE-CONVERSION NEEDED).`);
      await refreshAll(true);
      switchTab("queue");
    } catch (err) {
      fb.textContent = `ERR: ${err.message}`;
    }
  });

  $("#btnSaveLyricsAndResync").addEventListener("click", async () => {
    const slug = state.editingSlug;
    if (!slug) return;
    const fb = $("#intakeFeedback");
    fb.textContent = "SAVING LYRICS & RE-SYNCING VOCALS...";
    try {
      await apiPost(`/api/inbox/${encodeURIComponent(slug)}/texts`, {
        artist: $("#inArtist").value.trim(),
        title: $("#inTitle").value.trim(),
        year: $("#inYear").value.trim(),
        genre: $("#inGenre").value.trim(),
        language: ($("#inLanguage") && $("#inLanguage").value) || "auto",
        guitar_source: ($("#inGuitarSource") && $("#inGuitarSource").value) || "auto",
        lyrics: $("#inLyrics").value,
        chords: $("#inChords").value,
        invalidate_instruments: Boolean($("#inChords").value.trim()) || (($("#inGuitarSource") && $("#inGuitarSource").value) !== "auto"),
      });
      await apiPost("/api/pipeline/run", {
        song: slug,
        force: false,
        skip_gpu_models: $("#chkSkipGpu").checked,
        max_retries: 2,
      });
      state.selectedSlug = slug;
      fb.textContent = "RE-SYNC STARTED!";
      switchTab("console");
      refreshAll(true);
    } catch (err) {
      fb.textContent = `ERR: ${err.message}`;
    }
  });

  // Allow dragging audio onto Tab 02 upload pad as well as the Orb
  const audioPad = $("#audioDropPad");
  if (audioPad) {
    ["dragenter", "dragover"].forEach((ev) => {
      audioPad.addEventListener(ev, (e) => {
        e.preventDefault();
        audioPad.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      audioPad.addEventListener(ev, (e) => {
        e.preventDefault();
        audioPad.classList.remove("dragover");
      });
    });
    audioPad.addEventListener("drop", (e) => {
      const f = Array.from(e.dataTransfer.files || []).find((x) => /\.(flac|wav|mp3|ogg|m4a)$/i.test(x.name));
      if (f) attachAudioFile(f);
    });
  }

  // ==================== CLONE HERO .ZIP DIRECT IMPORT ====================
  async function handleCloneHeroZipUpload(file) {
    if (!file) return;
    if (!/\.zip$/i.test(file.name)) {
      setVfdLine("CLONE HERO IMPORT REQUIRES A .ZIP FILE.");
      return;
    }
    const statusEl = $("#chZipStatus");
    const btn1 = $("#btnImportChZipTab1");
    const btn2 = $("#btnImportChZip");
    const orig1 = btn1 ? btn1.textContent : "";
    const orig2 = btn2 ? btn2.textContent : "";
    if (btn1) { btn1.disabled = true; btn1.textContent = "IMPORTING ZIP..."; }
    if (btn2) { btn2.disabled = true; btn2.textContent = "IMPORTING ZIP..."; }
    if (statusEl) statusEl.textContent = `IMPORTING "${file.name}" (${(file.size / 1048576).toFixed(1)} MB) — DECODING STEMS & NORMALIZING CHART...`;
    setVfdLine(`IMPORTING CLONE HERO ZIP "${file.name}"...`);

    try {
      const resp = await fetch(`/api/input/import_clone_hero_zip?filename=${encodeURIComponent(file.name)}`, {
        method: "POST",
        headers: { "Content-Type": "application/zip" },
        body: file,
      });
      const data = await resp.json().catch(() => ({ ok: false, error: `HTTP ${resp.status}` }));
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      if (statusEl) {
        statusEl.textContent = `IMPORTED "${data.artist} - ${data.title}" (.${data.chart_format}, ${data.stems.length} stems) — OPENING NOTE EDITOR!`;
      }
      setVfdLine(
        `IMPORTED CLONE HERO "${data.artist} - ${data.title}" (${data.slug}) — READY TO EDIT & EXPORT TO GHWT:DE!`
      );
      await refreshAll(true);
      await selectSong(data.slug);
      switchTab("preview");
      if (typeof setPreviewMode === "function") setPreviewMode("editor");
    } catch (err) {
      if (statusEl) statusEl.textContent = `IMPORT ERROR: ${err.message}`;
      setVfdLine(`CLONE HERO IMPORT ERROR: ${err.message}`);
    } finally {
      if (btn1) { btn1.disabled = false; btn1.textContent = orig1; }
      if (btn2) { btn2.disabled = false; btn2.textContent = orig2; }
      const inp = $("#fileChZip");
      if (inp) inp.value = "";
    }
  }

  const fileChZip = $("#fileChZip");
  if (fileChZip) {
    fileChZip.addEventListener("change", () => {
      if (fileChZip.files && fileChZip.files[0]) {
        handleCloneHeroZipUpload(fileChZip.files[0]);
      }
    });
  }
  if ($("#btnImportChZip")) {
    $("#btnImportChZip").addEventListener("click", () => { if (fileChZip) fileChZip.click(); });
  }
  if ($("#btnImportChZipTab1")) {
    $("#btnImportChZipTab1").addEventListener("click", () => { if (fileChZip) fileChZip.click(); });
  }
  const chZipDropZone = $("#chZipDropZone");
  if (chZipDropZone) {
    ["dragenter", "dragover"].forEach((ev) => {
      chZipDropZone.addEventListener(ev, (e) => {
        e.preventDefault();
        chZipDropZone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      chZipDropZone.addEventListener(ev, (e) => {
        e.preventDefault();
        chZipDropZone.classList.remove("dragover");
      });
    });
    chZipDropZone.addEventListener("drop", (e) => {
      const f = Array.from(e.dataTransfer.files || []).find((x) => /\.zip$/i.test(x.name));
      if (f) handleCloneHeroZipUpload(f);
    });
  }

  // ==================== DUPLICATE SONG MODAL ====================
  function promptDuplicateSong(slug) {
    const song = (state.songs || []).find((x) => x.slug === slug);
    const origTitle = (song && song.title) || slug;
    state.pendingDuplicateSlug = slug;
    const msgEl = $("#duplicateModalMsg");
    if (msgEl) {
      msgEl.textContent = `Create an independent copy of "${origTitle}" (stems, MIDI, lyrics & metadata) so you can edit or experiment without affecting the original.`;
    }
    const titleIn = $("#dupNewTitle");
    const slugIn = $("#dupNewSlug");
    if (titleIn) titleIn.value = `${origTitle} (Copy)`;
    if (slugIn) slugIn.value = "";
    const modal = $("#duplicateModal");
    if (modal) modal.classList.remove("hidden");
    if (titleIn) {
      titleIn.focus();
      titleIn.select();
    }
  }

  async function confirmDuplicateSong() {
    const slug = state.pendingDuplicateSlug;
    if (!slug) return;
    const titleVal = ($("#dupNewTitle") && $("#dupNewTitle").value.trim()) || "";
    const slugVal = ($("#dupNewSlug") && $("#dupNewSlug").value.trim()) || "";
    const btn = $("#btnConfirmDuplicate");
    const origTxt = btn ? btn.textContent : "";
    if (btn) {
      btn.disabled = true;
      btn.textContent = "DUPLICATING...";
    }
    setVfdLine(`DUPLICATING '${slug}' (COPYING STEMS & CHART)...`);
    try {
      const res = await apiPost(`/api/songs/${encodeURIComponent(slug)}/duplicate`, {
        title: titleVal || undefined,
        slug: slugVal || undefined,
      });
      state.pendingDuplicateSlug = null;
      if ($("#duplicateModal")) $("#duplicateModal").classList.add("hidden");
      await refreshAll(true);
      if (res.slug) await selectSong(res.slug, false);
      setVfdLine(`DUPLICATED '${slug}' -> '${res.slug}' (${res.title}) — ORIGINAL UNTOUCHED!`);
    } catch (err) {
      setVfdLine(`DUPLICATE ERROR: ${err.message}`);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = origTxt;
      }
    }
  }

  if ($("#btnCancelDuplicate")) {
    $("#btnCancelDuplicate").addEventListener("click", () => {
      state.pendingDuplicateSlug = null;
      if ($("#duplicateModal")) $("#duplicateModal").classList.add("hidden");
    });
  }
  if ($("#btnConfirmDuplicate")) {
    $("#btnConfirmDuplicate").addEventListener("click", confirmDuplicateSong);
  }
  ["#dupNewTitle", "#dupNewSlug"].forEach((sel) => {
    const el = $(sel);
    if (el) {
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          confirmDuplicateSong();
        }
      });
    }
  });

  // ==================== SAFE SONG DELETE MODAL ====================
  function promptDeleteSong(slug) {
    state.pendingDeleteSlug = slug;
    $("#deleteModalMsg").textContent = `Remove "${slug}" from your queue and permanently delete its inbox, work, and ready_to_edit files?`;
    $("#deleteModal").classList.remove("hidden");
  }

  $("#btnCancelDelete").addEventListener("click", () => {
    state.pendingDeleteSlug = null;
    $("#deleteModal").classList.add("hidden");
  });

  $("#btnConfirmDelete").addEventListener("click", async () => {
    const slug = state.pendingDeleteSlug;
    $("#deleteModal").classList.add("hidden");
    state.pendingDeleteSlug = null;
    if (!slug) return;
    try {
      if (state.loadedStemsSlug === slug) unloadStems();
      await apiPost(`/api/songs/${encodeURIComponent(slug)}/delete`, {});
      if (state.selectedSlug === slug) state.selectedSlug = null;
      if (state.editingSlug === slug) setIntakeNewMode();
      setVfdLine(`REMOVED SONG '${slug}' FROM QUEUE.`);
      await refreshAll(true);
    } catch (err) {
      setVfdLine(`DELETE FAILED: ${err.message}`);
    }
  });

  // ==================== QUICK START GUIDE MODAL ====================
  $("#btnQuickGuide").addEventListener("click", () => $("#guideModal").classList.remove("hidden"));

  // ==================== GAME PREVIEWER CONTROLS ====================
  function setPreviewMode(mode) {
    state.previewMode = mode;
    $$(".prev-mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
    const hwWrap = $("#highwayStackWrap");
    const edWrap = $("#noteEditorWrap");
    if (hwWrap) hwWrap.classList.toggle("hidden", mode === "editor");
    if (edWrap) edWrap.classList.toggle("hidden", mode === "highway");
    if (mode !== "highway") {
      // Never wipe unsaved edits when switching between 3D Highway, Note Editor, and Split View!
      syncEditorFromChart(false);
      updateEditorCanvasHeight();
      if (state.editorShowWaveform) ensureEditorWaveformLoaded();
    }
  }
  $$(".prev-mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => setPreviewMode(btn.dataset.mode));
  });

  $$(".prev-inst-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.dataset.inst === state.previewInst) return;
      saveCurrentEditorDraftNow();
      state.previewInst = btn.dataset.inst;
      $$(".prev-inst-btn").forEach((b) => b.classList.toggle("active", b === btn));
      syncEditorFromChart(false);
      if (state.editorShowWaveform && state.previewMode !== "highway") ensureEditorWaveformLoaded();
    });
  });
  $$(".prev-diff-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.dataset.diff === state.previewDiff) return;
      saveCurrentEditorDraftNow();
      state.previewDiff = btn.dataset.diff;
      $$(".prev-diff-btn").forEach((b) => b.classList.toggle("active", b === btn));
      syncEditorFromChart(false);
    });
  });
  $("#prevSpeedSel").addEventListener("change", (e) => {
    state.previewSpeed = parseFloat(e.target.value) || 1.0;
  });
  $("#btnPrevPlayPause").addEventListener("click", () => {
    if (state.isPlaying) pauseAudio();
    else playAudio();
  });
  $("#btnPrevBack5").addEventListener("click", () => {
    seekToSeconds(Math.max(0, getPlaybackPositionSec() - 5), state.isPlaying);
  });
  $("#btnPrevFwd5").addEventListener("click", () => {
    seekToSeconds(Math.min(state.durationSec || 999, getPlaybackPositionSec() + 5), state.isPlaying);
  });
  $("#btnRepairAll").addEventListener("click", () => startRepair(null));
  const btnPrevRechart = $("#btnPrevRechart");
  if (btnPrevRechart) {
    btnPrevRechart.addEventListener("click", async () => {
      if (!state.selectedSlug) {
        setVfdLine("SELECT A CONVERTED SONG FIRST TO RE-CHART INSTRUMENTS.");
        return;
      }
      if (listUnsavedDraftsForSong(state.selectedSlug).length > 0) {
        if (!window.confirm("You have unsaved note edits on this song. Full RE-CHART will overwrite notes.mid — continue?")) {
          return;
        }
      }
      try {
        btnPrevRechart.disabled = true;
        btnPrevRechart.textContent = "↻ CHARTING...";
        await saveCurrentConfig();
        const busy = Boolean(state.jobRunning);
        await apiPost(`/api/pipeline/rechart/${encodeURIComponent(state.selectedSlug)}`, { enqueue: busy });
        setVfdLine(
          busy
            ? `QUEUED RE-CHART FOR '${state.selectedSlug}' (RUNS AFTER CURRENT JOB)...`
            : `FAST RE-CHARTING GUITAR/BASS/DRUMS FOR '${state.selectedSlug}' (THEN CHECKING AGAINST THE RECORDING)...`
        );
        refreshAll(true);
      } catch (err) {
        btnPrevRechart.disabled = false;
        btnPrevRechart.textContent = "↻ RE-CHART";
        setVfdLine(`RE-CHART ERROR: ${err.message}`);
      }
    });
  }
  $("#btnCloseGuide").addEventListener("click", () => $("#guideModal").classList.add("hidden"));
  $("#guideModal").addEventListener("click", (e) => {
    if (e.target === $("#guideModal")) $("#guideModal").classList.add("hidden");
  });
  $("#deleteModal").addEventListener("click", (e) => {
    if (e.target === $("#deleteModal")) $("#deleteModal").classList.add("hidden");
  });

  // ==================== LIVE MULTI-LANGUAGE SYLLABIFIER PREVIEW ====================
  let sylTimer = null;
  async function triggerSyllabifyPreview() {
    const text = $("#inLyrics").value;
    const box = $("#syllablePreview");
    const reqLang = ($("#inLanguage") && $("#inLanguage").value) || "auto";
    const sanitize = $("#cfgSanitizeFonts").checked;
    const accentMode = ($("#cfgAccentMode") && $("#cfgAccentMode").value) || "creative";
    if (!text.trim()) {
      $("#sylSanitizeState").textContent = `LANG: ${reqLang.toUpperCase()} · ACCENTS: ${accentMode.toUpperCase()} · SANITIZE: ${sanitize ? "ON" : "OFF"}`;
      box.innerHTML = `<div class="crt-empty">TYPE LYRICS ABOVE TO PREVIEW HYPHENATED SYLLABLES &amp; # TALKIES...</div>`;
      return;
    }
    try {
      const resp = await apiPost("/api/syllabify", {
        text,
        sanitize,
        language: reqLang,
        accent_mode: accentMode,
      });
      const det = String(resp.detected_language || reqLang || "auto").toUpperCase();
      const langLbl = det === "UNKNOWN" ? "OTHER (WILL LISTEN TO THE RECORDING)" : reqLang === "auto" ? `${det} (AUTO)` : det;
      $("#sylSanitizeState").textContent = `LANG: ${langLbl} · ACCENTS: ${accentMode.toUpperCase()} · SANITIZE: ${sanitize ? "ON" : "OFF"}`;
      if (!resp.lines.length) {
        box.innerHTML = `<div class="crt-empty">NO SYLLABLES PARSED.</div>`;
        return;
      }
      box.innerHTML = resp.lines
        .map((ln) => {
          const chips = (ln.syllables || [])
            .map((s) => `<span class="syl-chip ${s.endsWith("#") ? "talkie" : ""}">${escapeHtml(s)}</span>`)
            .join("");
          const ascii = ln.ghwt_ascii
            ? `<div class="syl-ascii-preview">GHWT ASCII: <code>${escapeHtml(ln.ghwt_ascii)}</code></div>`
            : "";
          return `<div class="syl-line">${chips}</div>${ascii}`;
        })
        .join("");
    } catch (_) {}
  }

  $("#inLyrics").addEventListener("input", () => {
    clearTimeout(sylTimer);
    sylTimer = setTimeout(triggerSyllabifyPreview, 180);
  });
  if ($("#inLanguage")) {
    $("#inLanguage").addEventListener("change", () => triggerSyllabifyPreview());
  }
  $("#cfgSanitizeFonts").addEventListener("change", () => {
    triggerSyllabifyPreview();
  });
  if ($("#cfgAccentMode")) {
    $("#cfgAccentMode").addEventListener("change", () => {
      triggerSyllabifyPreview();
    });
  }

  // ==================== LIVE VFD CONSOLE STREAM (SSE) ====================
  function appendLog(entry) {
    const con = $("#vfdConsole");
    const div = document.createElement("div");
    div.className = `log-line ${entry.level || "info"}`;
    const hhmmss = (entry.ts || "").slice(11, 19);
    div.textContent = `[${hhmmss}] ${entry.text}`;
    con.appendChild(div);
    if (con.children.length > 350) con.removeChild(con.firstChild);
    con.parentElement.scrollTop = con.parentElement.scrollHeight;
    setVfdLine(entry.text);
  }

  $("#btnCopyLog").addEventListener("click", async () => {
    const lines = Array.from($("#vfdConsole").querySelectorAll(".log-line")).map((el) => el.textContent);
    const fullText = lines.join("\n");
    if (!fullText) {
      setVfdLine("LOG IS EMPTY — NOTHING TO COPY.");
      return;
    }
    try {
      await navigator.clipboard.writeText(fullText);
      setVfdLine(`COPIED ${lines.length} LOG LINES TO CLIPBOARD.`);
    } catch (_) {
      const ta = document.createElement("textarea");
      ta.value = fullText;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      setVfdLine(`COPIED ${lines.length} LOG LINES TO CLIPBOARD.`);
    }
  });

  $("#btnClearLog").addEventListener("click", () => {
    $("#vfdConsole").innerHTML = "";
    setVfdLine("LOG DISPLAY CLEARED.");
  });

  function connectLogStream() {
    const es = new EventSource("/api/logs/stream");
    es.onmessage = (ev) => {
      try {
        const entry = JSON.parse(ev.data);
        appendLog(entry);
        if (/\[DONE\]|\[FAIL\]|JOB FINISHED|VALIDATE|INBOX READY/.test(entry.text)) {
          refreshAll(true);
        }
      } catch (_) {}
    };
    es.onerror = () => {
      es.close();
      setTimeout(connectLogStream, 3000);
    };
  }

  // ==================== LIBRARY BROWSER & BATCH QUEUE CONTROLS ====================
  $$("#songCategoryPills .cat-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.songCategory = pill.dataset.cat || "active";
      $$("#songCategoryPills .cat-pill").forEach((p) => p.classList.toggle("active", p === pill));
      renderSongTable();
    });
  });

  const songSearchInput = $("#songSearchInput");
  if (songSearchInput) {
    songSearchInput.addEventListener("input", () => {
      state.songSearch = songSearchInput.value;
      renderSongTable();
    });
  }

  const songSortSelect = $("#songSortSelect");
  if (songSortSelect) {
    songSortSelect.addEventListener("change", () => {
      state.songSort = songSortSelect.value || "default";
      renderSongTable();
    });
  }

  const chkSelectAllVisible = $("#chkSelectAllVisible");
  if (chkSelectAllVisible) {
    chkSelectAllVisible.addEventListener("change", () => {
      const visible = getFilteredSortedSongs();
      if (chkSelectAllVisible.checked) {
        visible.forEach((s) => state.selectedSlugs.add(s.slug));
      } else {
        visible.forEach((s) => state.selectedSlugs.delete(s.slug));
      }
      renderSongTable();
    });
  }

  const btnClearSelection = $("#btnClearSelection");
  if (btnClearSelection) {
    btnClearSelection.addEventListener("click", () => {
      state.selectedSlugs.clear();
      renderSongTable();
    });
  }

  $$("#batchActionBar [data-batch]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const slugs = Array.from(state.selectedSlugs);
      if (!slugs.length) return;
      const action = btn.dataset.batch;
      if (action === "tick_on" || action === "tick_off") {
        try {
          await apiPost("/api/songs/bulk_state", { slugs, ticked: action === "tick_on" });
          state.selectedSlugs.clear();
          setVfdLine(action === "tick_on" ? `TICKED OFF ${slugs.length} SONGS.` : `RESTORED ${slugs.length} SONGS TO ACTIVE.`);
          await refreshAll(true);
        } catch (err) {
          setVfdLine(`BULK STATE ERROR: ${err.message}`);
        }
        return;
      }
      const items = slugs.map((slug) => ({ type: action, slug }));
      state.selectedSlugs.clear();
      renderSongTable();
      await enqueueJobs(items, true);
    });
  });

  // Queue pill in Deck A + Queue buttons in Tab 04
  const queueStatusPill = $("#queueStatusPill");
  if (queueStatusPill) {
    queueStatusPill.addEventListener("click", () => switchTab("console"));
  }
  const btnQueueStopCurrent = $("#btnQueueStopCurrent");
  if (btnQueueStopCurrent) {
    btnQueueStopCurrent.addEventListener("click", async () => {
      try {
        const r = await apiPost("/api/pipeline/stop", {});
        setVfdLine(r.message || "STOP SIGNAL SENT.");
        refreshAll(true);
      } catch (err) {
        setVfdLine(`STOP ERROR: ${err.message}`);
      }
    });
  }
  const btnClearQueue = $("#btnClearQueue");
  if (btnClearQueue) {
    btnClearQueue.addEventListener("click", async () => {
      try {
        const r = await apiPost("/api/queue/clear", {});
        if (r.queue) { state.queue = r.queue; renderJobQueue(); }
        setVfdLine("CLEARED ALL PENDING JOBS FROM QUEUE.");
        refreshAll(true);
      } catch (err) {
        setVfdLine(`CLEAR QUEUE ERROR: ${err.message}`);
      }
    });
  }

  // ==================== STREAMLINED QUICK-IMPORT & DYNAMIC ONLINE RE-LOOKUP ====================
  function renderChordLookupBanner(res, autoFillIfEmpty = true) {
    const banner = $("#chordVerifyBanner");
    if (!banner || !res) return;
    banner.classList.remove("hidden");

    const ver = res.verification || null;
    const status = String(res.status || "").toLowerCase();
    let badgeHtml = "";
    if (ver && typeof ver.match_percent === "number") {
      const pct = Math.round(ver.match_percent);
      const capo = ver.capo_shift && ver.capo_shift !== 0 ? ` · CAPO ${ver.capo_shift > 0 ? "+" : ""}${ver.capo_shift} MATCH` : "";
      if (status.includes("mismatch") || (ver.verdict && String(ver.verdict).toLowerCase().includes("mismatch"))) {
        badgeHtml = `<span class="pill-tag err">MISMATCH WARNING (${pct}%) — USING AUDIO CHORDS</span>`;
      } else if (pct >= 70) {
        badgeHtml = `<span class="pill-tag ok">VERIFIED ${pct}%${capo}</span>`;
      } else {
        badgeHtml = `<span class="pill-tag warn">${escapeHtml(String(ver.verdict || "PARTIAL").toUpperCase())} ${pct}%${capo}</span>`;
      }
    } else if (status) {
      const cls = status.includes("verified") || status === "ok" ? "ok" : status.includes("warn") || status.includes("mismatch") ? "warn" : "accent";
      badgeHtml = `<span class="pill-tag ${cls}">${escapeHtml(status.toUpperCase())}</span>`;
    }

    const srcParts = [];
    if (res.source) srcParts.push(`SOURCE: <strong>${escapeHtml(res.source)}</strong>`);
    if (res.audio_analysis && res.audio_analysis.key) {
      srcParts.push(`AUDIO KEY: <strong class="badge-ok">${escapeHtml(res.audio_analysis.key)}</strong>`);
    }
    const warnHtml = (res.warnings || []).length
      ? `<div class="badge-warn" style="width:100%;font-size:10.5px;">&#9888; ${escapeHtml(res.warnings.join(" · "))}</div>`
      : "";

    const links = [];
    if (res.source_url) {
      links.push(`<button type="button" class="row-mini-btn chord-ext-link" data-url="${escapeHtml(res.source_url)}">OPEN SOURCE</button>`);
    }
    if (res.songsterr_url) {
      links.push(`<button type="button" class="row-mini-btn chord-ext-link" data-url="${escapeHtml(res.songsterr_url)}">SONGSTERR</button>`);
    }
    if (res.chords_text) {
      links.push(`<button type="button" class="row-mini-btn accent-mini" id="btnApplyLookupChords">USE CHORDS</button>`);
    }

    banner.innerHTML = `
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">${badgeHtml}<span>${srcParts.join(" · ")}</span></div>
      <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;">${links.join("")}</div>
      ${warnHtml}
    `;

    banner.querySelectorAll(".chord-ext-link").forEach((b) => {
      b.addEventListener("click", () => openExternalInFirefox(b.dataset.url));
    });
    const applyBtn = $("#btnApplyLookupChords");
    if (applyBtn && res.chords_text) {
      applyBtn.addEventListener("click", () => {
        $("#inChords").value = res.chords_text;
        setVfdLine(`APPLIED VERIFIED CHORDS (${res.source || "ONLINE/AUDIO"}).`);
      });
    }
    if (autoFillIfEmpty && res.chords_text && !$("#inChords").value.trim()) {
      $("#inChords").value = res.chords_text;
    }
  }

  async function runQuickSearch(queryOverride = null) {
    const inp = $("#quickImportInput");
    const box = $("#quickSearchResults");
    if (!inp || !box) return;
    const q = (queryOverride !== null ? queryOverride : inp.value).trim();
    if (!q) {
      box.classList.remove("hidden");
      box.innerHTML = `<span class="badge-warn">PASTE A YOUTUBE URL OR TYPE 'ARTIST - SONG' FIRST.</span>`;
      return;
    }
    if (queryOverride !== null) inp.value = q;
    box.classList.remove("hidden");
    box.innerHTML = `<span class="micro-mono">SEARCHING YOUTUBE &amp; METADATA FOR "${escapeHtml(q)}"...</span>`;
    try {
      const resp = await apiPost("/api/input/search", { query: q, limit: 5 });
      state.lastQuickSearch = resp;
      const meta = resp.metadata || {};
      const ytList = resp.youtube_results || [];
      const warns = [].concat(resp.warnings || [], meta.warnings || []);

      let html = "";
      if (meta.artist || meta.title || meta.year) {
        const yr = meta.year ? ` (${escapeHtml(meta.year)})` : "";
        const gn = meta.genre ? ` · ${escapeHtml(meta.genre)}` : "";
        html += `<div class="micro-mono badge-ok">DETECTED METADATA: <strong>${escapeHtml(meta.artist || "?")} — ${escapeHtml(meta.title || "?")}</strong>${yr}${gn}${meta.plain_lyrics ? " · LYRICS FOUND" : ""}</div>`;
      }
      if (warns.length) {
        html += `<div class="micro-mono badge-warn">&#9888; ${escapeHtml(warns.join(" · "))}</div>`;
      }

      if (ytList.length) {
        html += ytList
          .map((item, idx) => {
            const parsed = item.parsed_artist && item.parsed_title
              ? `${item.parsed_artist} — ${item.parsed_title}`
              : item.title || item.url;
            const dur = item.duration_sec ? fmtMMSS(item.duration_sec) : "--:--";
            const yr = item.upload_year ? ` · ${item.upload_year}` : "";
            const sub = `${item.uploader || "YouTube"} · ${dur}${yr}${item.title && item.title !== parsed ? ` · "${item.title}"` : ""}`;
            const iWarns = (item.warnings || []).length
              ? `<div class="badge-warn" style="font-size:10px;">&#9888; ${escapeHtml(item.warnings.join(" · "))}</div>`
              : "";
            return `
              <div class="yt-match-row">
                <div class="yt-match-info">
                  <div class="yt-match-title">${escapeHtml(parsed)}</div>
                  <div class="yt-match-meta">${escapeHtml(sub)}</div>
                  ${iWarns}
                </div>
                <div class="yt-match-actions">
                  <button type="button" class="row-mini-btn accent-mini yt-imp-btn" data-idx="${idx}">&#11015; IMPORT</button>
                  <button type="button" class="row-mini-btn yt-queue-btn" data-idx="${idx}" title="Queue YouTube import">+ QUEUE</button>
                </div>
              </div>
            `;
          })
          .join("");
      } else if (resp.is_url) {
        html += `
          <div class="yt-match-row">
            <div class="yt-match-info"><div class="yt-match-title">${escapeHtml(q)}</div><div class="yt-match-meta">Direct URL ready to download</div></div>
            <div class="yt-match-actions">
              <button type="button" class="row-mini-btn accent-mini" id="btnDirectUrlImport">&#11015; IMPORT URL</button>
            </div>
          </div>
        `;
      } else {
        html += `<div class="badge-warn">NO YOUTUBE MATCHES FOUND. TRY A MORE SPECIFIC QUERY OR DROP A LOCAL AUDIO FILE BELOW.</div>`;
      }

      box.innerHTML = html;
      box.querySelectorAll(".yt-imp-btn").forEach((b) => {
        b.addEventListener("click", () => {
          const item = ytList[parseInt(b.dataset.idx, 10)];
          if (item) importYoutubeItem(item, meta, false);
        });
      });
      box.querySelectorAll(".yt-queue-btn").forEach((b) => {
        b.addEventListener("click", () => {
          const item = ytList[parseInt(b.dataset.idx, 10)];
          if (item) importYoutubeItem(item, meta, true);
        });
      });
      const directBtn = $("#btnDirectUrlImport");
      if (directBtn) {
        directBtn.addEventListener("click", () => importYoutubeItem({ url: q }, meta, false));
      }
      return resp;
    } catch (err) {
      box.innerHTML = `<span class="badge-err">SEARCH ERROR: ${escapeHtml(err.message)}</span>`;
      return null;
    }
  }

  async function importYoutubeItem(item, meta = {}, forceQueue = false) {
    const box = $("#quickSearchResults");
    const fb = $("#intakeFeedback");
    const autoLyrics = $("#chkQuickLyrics") ? $("#chkQuickLyrics").checked : true;
    const autoChords = $("#chkQuickChords") ? $("#chkQuickChords").checked : true;
    const autoConvert = $("#chkQuickConvert") ? $("#chkQuickConvert").checked : false;
    const enqueue = Boolean(forceQueue || state.jobRunning || (state.queue && state.queue.running));

    const payload = {
      url: item.url || "",
      artist: item.parsed_artist || meta.artist || "",
      title: item.parsed_title || meta.title || "",
      year: meta.year || item.upload_year || "",
      genre: meta.genre || "",
      language: ($("#inLanguage") && $("#inLanguage").value) || "auto",
      auto_lyrics: autoLyrics,
      auto_chords: autoChords,
      auto_convert: autoConvert,
      enqueue,
    };

    if (box) {
      box.classList.remove("hidden");
      box.innerHTML = `<span class="micro-mono badge-ok">${enqueue ? "QUEUEING" : "DOWNLOADING AUDIO & FETCHING METADATA / LYRICS / VERIFIED CHORDS"} FOR ${escapeHtml(payload.artist || payload.title || payload.url)}...</span>`;
    }
    setVfdLine(`${enqueue ? "QUEUEING" : "IMPORTING"} YOUTUBE AUDIO: ${payload.artist || ""} ${payload.title || payload.url}`);

    try {
      const res = await apiPost("/api/input/import_youtube", payload);
      if (res.queued) {
        if (box) box.innerHTML = `<span class="badge-ok">QUEUED YOUTUBE IMPORT! CHECK TAB 04 // QUEUE &amp; LOG.</span>`;
        setVfdLine("YOUTUBE IMPORT ADDED TO SEQUENTIAL QUEUE.");
        await refreshAll(true);
        return;
      }
      const slug = res.slug;
      const warns = res.warnings || [];
      if (box) {
        box.innerHTML = `<span class="badge-ok">IMPORTED '${escapeHtml(slug)}' SUCCESSFULLY!${warns.length ? ` <span class="badge-warn">(${escapeHtml(warns.join(" · "))})</span>` : ""}</span>`;
      }
      state.selectedSlug = slug;
      await refreshAll(true);
      if (autoConvert) {
        switchTab("console");
      } else if (slug) {
        await openEditModeForSong(slug);
        if (res.chords_result) {
          renderChordLookupBanner(res.chords_result, true);
        }
        if (fb && warns.length) fb.textContent = `NOTES: ${warns.join(" | ")}`;
      }
      setVfdLine(`IMPORTED '${slug}' WITH AUTO-FILLED METADATA, YEAR, LYRICS & CHORDS.`);
    } catch (err) {
      if (box) box.innerHTML = `<span class="badge-err">IMPORT ERROR: ${escapeHtml(err.message)}</span>`;
      setVfdLine(`IMPORT ERROR: ${err.message}`);
    }
  }

  const btnQuickSearch = $("#btnQuickSearch");
  if (btnQuickSearch) btnQuickSearch.addEventListener("click", () => runQuickSearch());
  const quickImportInput = $("#quickImportInput");
  if (quickImportInput) {
    quickImportInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        runQuickSearch();
      }
    });
  }
  const btnQuickImportNow = $("#btnQuickImportNow");
  if (btnQuickImportNow) {
    btnQuickImportNow.addEventListener("click", async () => {
      const q = (quickImportInput && quickImportInput.value.trim()) || "";
      if (!q) {
        runQuickSearch("");
        return;
      }
      if (/^https?:\/\//i.test(q) || /youtu\.?be/i.test(q)) {
        await importYoutubeItem({ url: q }, {}, false);
      } else {
        const resp = await runQuickSearch(q);
        if (resp && resp.youtube_results && resp.youtube_results.length) {
          await importYoutubeItem(resp.youtube_results[0], resp.metadata || {}, false);
        }
      }
    });
  }

  // Tab 01 inline Quick-Add bar jumps to Tab 02 and runs search
  const tab1QuickInput = $("#tab1QuickInput");
  const btnTab1QuickFind = $("#btnTab1QuickFind");
  if (btnTab1QuickFind) {
    btnTab1QuickFind.addEventListener("click", () => {
      const q = (tab1QuickInput && tab1QuickInput.value.trim()) || "";
      setIntakeNewMode();
      switchTab("intake");
      if (q) runQuickSearch(q);
      else if (quickImportInput) quickImportInput.focus();
    });
  }
  if (tab1QuickInput) {
    tab1QuickInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        if (btnTab1QuickFind) btnTab1QuickFind.click();
      }
    });
  }

  // Dynamic Re-Lookup when editing Artist or Title
  function checkArtistTitleChanged() {
    const banner = $("#relookupBanner");
    if (!banner) return;
    const curA = ($("#inArtist").value || "").trim();
    const curT = ($("#inTitle").value || "").trim();
    const changed = (curA !== state.intakeLoadedArtist || curT !== state.intakeLoadedTitle) && Boolean(curA || curT);
    banner.classList.toggle("hidden", !changed);
  }
  $("#inArtist").addEventListener("input", checkArtistTitleChanged);
  $("#inTitle").addEventListener("input", checkArtistTitleChanged);

  const btnDismissRelookup = $("#btnDismissRelookup");
  if (btnDismissRelookup) {
    btnDismissRelookup.addEventListener("click", () => {
      state.intakeLoadedArtist = ($("#inArtist").value || "").trim();
      state.intakeLoadedTitle = ($("#inTitle").value || "").trim();
      if ($("#relookupBanner")) $("#relookupBanner").classList.add("hidden");
    });
  }

  async function runSmartRefresh() {
    const artist = ($("#inArtist").value || "").trim();
    const title = ($("#inTitle").value || "").trim();
    const fb = $("#intakeFeedback");
    if (!artist && !title) {
      if (fb) fb.textContent = "TYPE ARTIST OR SONG TITLE FIRST!";
      return;
    }
    if (fb) fb.textContent = "FETCHING YEAR, GENRE, LYRICS & VERIFIED TABS...";
    setVfdLine(`RE-FETCHING METADATA, YEAR, LYRICS & CHORDS FOR ${artist} — ${title}...`);
    try {
      const res = await apiPost("/api/lookup/refresh", {
        slug: state.editingSlug || state.selectedSlug || "",
        artist,
        title,
        fetch_lyrics: true,
        fetch_chords: true,
      });
      if (res.artist) $("#inArtist").value = res.artist;
      if (res.title) $("#inTitle").value = res.title;
      if (res.year) $("#inYear").value = String(res.year);
      if (res.genre) $("#inGenre").value = res.genre;

      state.intakeLoadedArtist = ($("#inArtist").value || "").trim();
      state.intakeLoadedTitle = ($("#inTitle").value || "").trim();
      if ($("#relookupBanner")) $("#relookupBanner").classList.add("hidden");

      // Lyrics handling: auto-fill if empty, or offer 1-click replace / results picker
      const lyrBox = $("#lyricsLookupBox");
      const lyrHits = res.lyrics_results || [];
      if (res.lyrics && !$("#inLyrics").value.trim()) {
        $("#inLyrics").value = res.lyrics;
        triggerSyllabifyPreview();
      } else if (lyrBox && (res.lyrics || lyrHits.length)) {
        lyrBox.classList.remove("hidden");
        const items = lyrHits.length ? lyrHits : [{ artist: res.artist || artist, title: res.title || title, plain_lyrics: res.lyrics }];
        lyrBox.innerHTML = items
          .slice(0, 4)
          .map((h, i) => `
            <div class="lookup-hit">
              <span><strong>${escapeHtml(h.artist || artist)}</strong> — ${escapeHtml(h.title || title)}</span>
              <button type="button" class="row-mini-btn accent-mini ref-use-lyr" data-idx="${i}">REPLACE LYRICS</button>
            </div>
          `)
          .join("");
        lyrBox.querySelectorAll(".ref-use-lyr").forEach((b) => {
          b.addEventListener("click", () => {
            const chosen = items[parseInt(b.dataset.idx, 10)];
            if (chosen && chosen.plain_lyrics) {
              $("#inLyrics").value = chosen.plain_lyrics;
              lyrBox.classList.add("hidden");
              triggerSyllabifyPreview();
            }
          });
        });
      }

      if (res.chords) {
        renderChordLookupBanner(res.chords, true);
      }

      const warns = res.warnings || [];
      const summary = [
        res.year ? `YEAR ${res.year}` : "",
        res.genre ? res.genre : "",
        res.lyrics ? "LYRICS READY" : "",
        res.chords && res.chords.status ? `CHORDS: ${String(res.chords.status).toUpperCase()}` : "",
      ].filter(Boolean).join(" · ");
      if (fb) fb.textContent = warns.length ? `${summary} | ⚠ ${warns.join("; ")}` : `UPDATED: ${summary || "DONE"}`;
      setVfdLine(`SMART REFRESH COMPLETE: ${summary || "DONE"}`);
    } catch (err) {
      if (fb) fb.textContent = `REFRESH ERR: ${err.message}`;
      setVfdLine(`REFRESH ERROR: ${err.message}`);
    }
  }

  const btnRelookupChanged = $("#btnRelookupChanged");
  if (btnRelookupChanged) btnRelookupChanged.addEventListener("click", runSmartRefresh);
  const btnSmartRefresh = $("#btnSmartRefresh");
  if (btnSmartRefresh) btnSmartRefresh.addEventListener("click", runSmartRefresh);

  // Auto-Find & Verify Online Tabs button next to #inChords
  const btnLookupChords = $("#btnLookupChords");
  if (btnLookupChords) {
    btnLookupChords.addEventListener("click", async () => {
      const artist = ($("#inArtist").value || "").trim();
      const title = ($("#inTitle").value || "").trim();
      const banner = $("#chordVerifyBanner");
      if (!artist && !title) {
        if (banner) {
          banner.classList.remove("hidden");
          banner.innerHTML = `<span class="badge-warn">ENTER ARTIST &amp; TITLE FIRST TO SEARCH TABS!</span>`;
        }
        return;
      }
      if (banner) {
        banner.classList.remove("hidden");
        banner.innerHTML = `<span class="micro-mono">SEARCHING ONLINE TABS &amp; VERIFYING AGAINST AUDIO STEMS...</span>`;
      }
      try {
        const res = await apiPost("/api/lookup/chords", {
          slug: state.editingSlug || state.selectedSlug || "",
          artist,
          title,
          existing_chords: $("#inChords").value,
        });
        renderChordLookupBanner(res, true);
        setVfdLine(`CHORD LOOKUP: ${String(res.status || "DONE").toUpperCase()} (${res.source || "AUTO"})`);
      } catch (err) {
        if (banner) banner.innerHTML = `<span class="badge-err">TAB LOOKUP ERROR: ${escapeHtml(err.message)}</span>`;
      }
    });
  }

  // ==================== INTERACTIVE PIANO-ROLL NOTE EDITOR & REGION RE-CHART ====================
  const ED_GUTTER_W = 54;
  const ED_RULER_H = 24;
  const ED_WAVE_STRIP_H = 60;
  const ED_GUITAR_LABELS = ["G", "R", "Y", "B", "O"];
  const ED_DRUM_LABELS = ["KICK", "RED", "YEL", "BLU", "GRN"];
  const ED_DRAFT_PREFIX = "ghwt_ed_draft_v1::";

  let _edDraftSaveTimer = null;

  const ED_PARTS_ORDER = ["guitar", "bass", "drums"];
  const ED_DIFFS_ORDER = ["expert", "hard", "medium", "easy"];

  function parseEditorKey(key) {
    if (!key || typeof key !== "string") return null;
    const parts = key.split("::");
    if (parts.length !== 3) return null;
    const [slug, part, diff] = parts;
    if (!slug || !ED_PARTS_ORDER.includes(part) || !ED_DIFFS_ORDER.includes(diff)) return null;
    return { slug, part, diff };
  }

  function getEditorKey(slug = state.chartSlug || state.selectedSlug, part = state.previewInst, diff = state.previewDiff) {
    if (!slug) return "";
    return `${slug}::${part || "guitar"}::${diff || "hard"}`;
  }

  function getMaxLaneForPartDiff(part, diff) {
    if (part === "drums") return 4;
    if (diff === "easy") return 2;
    if (diff === "medium") return 3;
    return 4;
  }

  function getEditorMaxLane() {
    return getMaxLaneForPartDiff(state.previewInst, state.previewDiff);
  }

  function getEditorTopH() {
    return ED_RULER_H + (state.editorShowWaveform ? ED_WAVE_STRIP_H : 0);
  }

  function updateEditorCanvasHeight() {
    const cvs = $("#noteEditorCanvas");
    if (!cvs) return;
    const wantH = state.editorShowWaveform ? 296 : 236;
    if (cvs.height !== wantH) cvs.height = wantH;
  }

  function getEditorTpb() {
    return (state.chartData && state.chartData.ticks_per_beat) || 480;
  }

  function getBeatAnchors() {
    const beats = (state.chartData && state.chartData.beats) || [];
    const out = [];
    for (let i = 0; i < beats.length; i++) {
      const b = beats[i];
      if (typeof b.t === "number") {
        const tick = typeof b.tick === "number" ? b.tick : i * getEditorTpb();
        out.push({ tick, t: b.t, bar: Boolean(b.bar) });
      }
    }
    return out;
  }

  function tickToSec(tick) {
    const anchors = getBeatAnchors();
    const tpb = getEditorTpb();
    if (!anchors.length) {
      const bpm = (state.selectedDetail && Number(state.selectedDetail.bpm)) || 120;
      return (tick / tpb) * (60 / bpm);
    }
    if (tick <= anchors[0].tick) {
      const rate = anchors.length > 1
        ? (anchors[1].t - anchors[0].t) / Math.max(1, anchors[1].tick - anchors[0].tick)
        : 0.5 / tpb;
      return Math.max(0, anchors[0].t + (tick - anchors[0].tick) * rate);
    }
    const last = anchors[anchors.length - 1];
    if (tick >= last.tick) {
      const prev = anchors.length > 1 ? anchors[anchors.length - 2] : { tick: 0, t: 0 };
      const rate = (last.t - prev.t) / Math.max(1, last.tick - prev.tick);
      return last.t + (tick - last.tick) * rate;
    }
    let lo = 0;
    let hi = anchors.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (anchors[mid].tick <= tick) lo = mid;
      else hi = mid;
    }
    const a = anchors[lo];
    const b = anchors[hi];
    const frac = (tick - a.tick) / Math.max(1, b.tick - a.tick);
    return a.t + frac * (b.t - a.t);
  }

  function secToTick(sec) {
    const anchors = getBeatAnchors();
    const tpb = getEditorTpb();
    if (!anchors.length) {
      const bpm = (state.selectedDetail && Number(state.selectedDetail.bpm)) || 120;
      return Math.max(0, Math.round((sec / (60 / bpm)) * tpb));
    }
    if (sec <= anchors[0].t) {
      const rate = anchors.length > 1
        ? (anchors[1].tick - anchors[0].tick) / Math.max(0.001, anchors[1].t - anchors[0].t)
        : tpb * 2;
      return Math.max(0, Math.round(anchors[0].tick + (sec - anchors[0].t) * rate));
    }
    const last = anchors[anchors.length - 1];
    if (sec >= last.t) {
      const prev = anchors.length > 1 ? anchors[anchors.length - 2] : { tick: 0, t: 0 };
      const rate = (last.tick - prev.tick) / Math.max(0.001, last.t - prev.t);
      return Math.max(0, Math.round(last.tick + (sec - last.t) * rate));
    }
    let lo = 0;
    let hi = anchors.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (anchors[mid].t <= sec) lo = mid;
      else hi = mid;
    }
    const a = anchors[lo];
    const b = anchors[hi];
    const frac = (sec - a.t) / Math.max(0.0001, b.t - a.t);
    return Math.max(0, Math.round(a.tick + frac * (b.tick - a.tick)));
  }

  function snapTick(tick) {
    const step = Math.max(15, state.editorSnapTicks || 120);
    return Math.max(0, Math.round(tick / step) * step);
  }

  function maybeSnapTick(tick) {
    return state.editorSnapEnabled ? snapTick(tick) : Math.max(0, Math.round(tick));
  }

  // ---- NLE Keymap Presets (DaVinci Resolve | Adobe Premiere Pro) ----
  const ED_MARKERS_PREFIX = "ghwt_ed_markers_v1::";
  const NLE_KEYMAPS = {
    davinci: {
      id: "davinci",
      label: "DaVinci Resolve",
      select: "A",
      draw: "P",
      blade: "B",
      track_fwd: "Alt+Y",
      razor_playhead: "Ctrl+B",
      snap: "N",
      strum: "S",
      clear_io: "Alt+X",
      prev_marker: "Shift+Up",
      next_marker: "Shift+Down",
      ripple_hint: "Del / Shift+Del",
      status: "PIANO ROLL // DAVINCI · J/K/L SHUTTLE · I/O RANGE · B BLADE · ALT+Y FWD · N SNAP · M MARKER · ? SHORTCUTS",
      groups: [
        {
          title: "TRANSPORT & SHUTTLE",
          rows: [
            ["Space", "Play / Pause", false],
            ["L", "Forward / Speed up (1x → 2x)", false],
            ["K", "Pause shuttle (reset 1.0x)", false],
            ["J", "Reverse scrub (-1x / -2x / -4x)", false],
            ["K+J / ,", "Step back 1 snap grid", false],
            ["K+L / .", "Step forward 1 snap grid", false],
          ],
        },
        {
          title: "IN / OUT & RANGE OPS",
          rows: [
            ["I / O", "Set In / Out point at playhead", false],
            ["Shift+I / Shift+O", "Jump to In / Out point", false],
            ["X", "Mark Selection (or current bar)", false],
            ["Alt+X", "Clear In / Out points", true],
            ["Alt+/", "Toggle Loop In ↔ Out playback", false],
            ["Backspace", "Lift Delete [In, Out] (keep gap)", false],
            ["Del / Shift+Del", "Ripple Delete [In, Out] (close gap)", true],
          ],
        },
        {
          title: "TOOLS & EDITING",
          rows: [
            ["A", "Selection / Marquee tool", true],
            ["P", "Draw / Pen tool", false],
            ["B", "Blade / Razor split tool", true],
            ["Ctrl+B", "Razor-split at playhead", true],
            ["Alt+Y", "Track Select Forward tool", true],
            ["N", "Toggle grid Snap ON / OFF", true],
            ["[ / Q  ·  ] / W", "Trim note start / end to playhead", false],
            ["H  ·  S", "Forced HOPO · Forced Strum", true],
            ["Arrows", "Nudge / transpose selected notes", false],
            ["Ctrl+C / V / D", "Copy / Paste / Duplicate", false],
            ["Ctrl+Z / Y · Ctrl+S", "Undo / Redo · Save MIDI", false],
          ],
        },
        {
          title: "MARKERS & VIEW",
          rows: [
            ["M", "Drop timeline marker at playhead", false],
            ["Shift+Up / Down", "Jump Prev / Next marker", true],
            ["Shift+W", "Toggle Waveform strip", false],
            ["Ctrl+Wheel", "Horizontal zoom", false],
            ["Ctrl+A", "Select visible or In/Out notes", false],
            ["?", "Toggle this shortcuts cheat-sheet", false],
          ],
        },
      ],
    },
    premiere: {
      id: "premiere",
      label: "Premiere Pro",
      select: "V",
      draw: "P",
      blade: "C",
      track_fwd: "A",
      razor_playhead: "Ctrl+K",
      snap: "S",
      strum: "F",
      clear_io: "Ctrl+Shift+X",
      prev_marker: "Shift+M",
      next_marker: "Ctrl+Shift+M",
      ripple_hint: "Shift+Del",
      status: "PIANO ROLL // PREMIERE · J/K/L SHUTTLE · I/O RANGE · C RAZOR · A FWD · S SNAP · F STRUM · M MARKER · ? SHORTCUTS",
      groups: [
        {
          title: "TRANSPORT & SHUTTLE",
          rows: [
            ["Space", "Play / Pause", false],
            ["L", "Forward / Speed up (1x → 2x)", false],
            ["K", "Pause shuttle (reset 1.0x)", false],
            ["J", "Reverse scrub (-1x / -2x / -4x)", false],
            ["K+J / ,", "Step back 1 snap grid", false],
            ["K+L / .", "Step forward 1 snap grid", false],
          ],
        },
        {
          title: "IN / OUT & RANGE OPS",
          rows: [
            ["I / O", "Set In / Out point at playhead", false],
            ["Shift+I / Shift+O", "Jump to In / Out point", false],
            ["X", "Mark Selection (or current bar)", false],
            ["Ctrl+Shift+X", "Clear In / Out points", true],
            ["Alt+/", "Toggle Loop In ↔ Out playback", false],
            ["Backspace", "Lift Delete [In, Out] (keep gap)", false],
            ["Shift+Del", "Ripple Extract [In, Out] (close gap)", true],
          ],
        },
        {
          title: "TOOLS & EDITING",
          rows: [
            ["V", "Selection / Marquee tool", true],
            ["P", "Draw / Pen tool", false],
            ["C", "Razor / Blade split tool", true],
            ["Ctrl+K", "Razor-split at playhead", true],
            ["A", "Track Select Forward tool", true],
            ["S", "Toggle grid Snap ON / OFF", true],
            ["[ / Q  ·  ] / W", "Trim note start / end to playhead", false],
            ["H  ·  F (Shift+S)", "Forced HOPO · Forced Strum", true],
            ["Arrows", "Nudge / transpose selected notes", false],
            ["Ctrl+C / V / D", "Copy / Paste / Duplicate", false],
            ["Ctrl+Z / Y · Ctrl+S", "Undo / Redo · Save MIDI", false],
          ],
        },
        {
          title: "MARKERS & VIEW",
          rows: [
            ["M", "Drop timeline marker at playhead", false],
            ["Shift+M / Ctrl+Shift+M", "Jump Prev / Next marker", true],
            ["Shift+W", "Toggle Waveform strip", false],
            ["Ctrl+Wheel", "Horizontal zoom", false],
            ["Ctrl+A", "Select visible or In/Out notes", false],
            ["?", "Toggle this shortcuts cheat-sheet", false],
          ],
        },
      ],
    },
  };

  function getActiveKeymap() {
    return NLE_KEYMAPS[state.editorKeymap] || NLE_KEYMAPS.davinci;
  }

  function applyEditorKeymap(presetId, persist = true) {
    const id = presetId === "premiere" ? "premiere" : "davinci";
    state.editorKeymap = id;
    if (persist) {
      try { localStorage.setItem("ghwt_ed_keymap", id); } catch (_) {}
    }
    const km = getActiveKeymap();
    const sel = $("#edKeymapSel");
    if (sel && sel.value !== id) sel.value = id;

    const btnSel = $("#btnEdToolSelect");
    if (btnSel) {
      btnSel.textContent = `\u25A2 SELECT (${km.select})`;
      btnSel.title = `Selection / Marquee tool (${km.select})`;
    }
    const btnDraw = $("#btnEdToolDraw");
    if (btnDraw) {
      btnDraw.textContent = `\u270E DRAW (${km.draw})`;
      btnDraw.title = `Draw / Pen tool (${km.draw})`;
    }
    const btnBlade = $("#btnEdToolBlade");
    if (btnBlade) {
      btnBlade.textContent = `\u2702 BLADE (${km.blade})`;
      btnBlade.title = `Blade / Razor split tool (${km.blade}) — click sustain note to split`;
    }
    const btnFwd = $("#btnEdToolTrackFwd");
    if (btnFwd) {
      btnFwd.textContent = `\u21E5 FWD (${km.track_fwd})`;
      btnFwd.title = `Track Select Forward (${km.track_fwd}) — click timeline to select all notes forward`;
    }
    const btnSnap = $("#btnEdSnap");
    if (btnSnap) {
      btnSnap.textContent = `${state.editorSnapEnabled ? "\uD83E\uDDF2 SNAP ON" : "SNAP OFF"} (${km.snap})`;
      btnSnap.classList.toggle("active", state.editorSnapEnabled);
      btnSnap.title = `Toggle grid snap ON/OFF (${km.snap})`;
    }
    const btnSplit = $("#btnEdSplitPlayhead");
    if (btnSplit) {
      btnSplit.textContent = `\u2702 SPLIT (${km.razor_playhead})`;
      btnSplit.title = `Razor-split notes intersecting playhead (${km.razor_playhead})`;
    }
    const btnStrum = $("#btnEdStrum");
    if (btnStrum) {
      btnStrum.textContent = `STRUM (${km.strum})`;
      btnStrum.title = id === "premiere"
        ? `Toggle Forced Strum on selected notes (F or Shift+S — S toggles Snap in Premiere)`
        : `Toggle Forced Strum on selected notes (S)`;
    }
    const btnPrevM = $("#btnEdPrevMarker");
    if (btnPrevM) btnPrevM.title = `Jump to previous marker (${km.prev_marker})`;
    const btnNextM = $("#btnEdNextMarker");
    if (btnNextM) btnNextM.title = `Jump to next marker (${km.next_marker})`;
    const btnClr = $("#btnEdRegClear");
    if (btnClr) btnClr.title = `Clear In/Out points (${km.clear_io})`;
    const btnRip = $("#btnEdRippleIO");
    if (btnRip) btnRip.title = `Ripple delete [In, Out] and shift later notes earlier (${km.ripple_hint})`;
    const tag = $("#editorStatusTag");
    if (tag) tag.textContent = km.status;

    const btnScD = $("#btnScPresetDavinci");
    const btnScP = $("#btnScPresetPremiere");
    if (btnScD) btnScD.classList.toggle("active", id === "davinci");
    if (btnScP) btnScP.classList.toggle("active", id === "premiere");
    renderShortcutsModal();
  }

  function renderShortcutsModal() {
    const body = $("#shortcutsModalBody");
    if (!body) return;
    const km = getActiveKeymap();
    const groupsHtml = km.groups
      .map((g) => {
        const rowsHtml = g.rows
          .map(
            ([k, desc, diff]) =>
              `<div class="sc-row"><span>${escapeHtml(desc)}</span><span class="sc-key ${diff ? "diff" : ""}">${escapeHtml(k)}</span></div>`
          )
          .join("");
        return `<div class="sc-group"><div class="sc-group-title">${escapeHtml(g.title)}</div>${rowsHtml}</div>`;
      })
      .join("");
    body.innerHTML = `<div class="micro-mono" style="margin-bottom:8px;color:var(--crt-dim);">ACTIVE PRESET: <strong style="color:var(--accent-bright);">${escapeHtml(km.label.toUpperCase())}</strong> · Highlighted keys differ between DaVinci Resolve and Premiere Pro.</div><div class="shortcuts-grid">${groupsHtml}</div>`;
  }

  // ---- Per-song Timeline Markers (localStorage) ----
  const MARKER_COLORS = ["#4da3ff", "#2eff8f", "#ffbe3b", "#ff4d5a", "#c478ff"];

  function updateMarkerCountLabel() {
    const el = $("#edMarkerCountLbl");
    if (el) el.textContent = `${state.editorMarkers.length} MARKER${state.editorMarkers.length === 1 ? "" : "S"}`;
  }

  function loadEditorMarkersForSong(slug) {
    if (!slug) {
      state.editorMarkers = [];
      state.editorMarkersSlug = null;
      updateMarkerCountLabel();
      return;
    }
    if (state.editorMarkersSlug === slug) return;
    state.editorMarkersSlug = slug;
    try {
      const raw = localStorage.getItem(ED_MARKERS_PREFIX + slug);
      const parsed = raw ? JSON.parse(raw) : [];
      state.editorMarkers = Array.isArray(parsed)
        ? parsed.filter((m) => m && typeof m.sec === "number").sort((a, b) => a.sec - b.sec)
        : [];
    } catch (_) {
      state.editorMarkers = [];
    }
    updateMarkerCountLabel();
  }

  function persistEditorMarkers() {
    if (!state.editorMarkersSlug) return;
    state.editorMarkers.sort((a, b) => a.sec - b.sec);
    try {
      localStorage.setItem(ED_MARKERS_PREFIX + state.editorMarkersSlug, JSON.stringify(state.editorMarkers));
    } catch (_) {}
    updateMarkerCountLabel();
  }

  function openMarkerModal(marker) {
    if (!marker) return;
    state._editingMarkerId = marker.id;
    state._editingMarkerColor = marker.color || MARKER_COLORS[0];
    const tm = $("#markerModalTime");
    if (tm) tm.textContent = fmtMMSS(marker.sec);
    const inp = $("#markerLabelInput");
    if (inp) inp.value = marker.label || "";
    $$("#markerColorRow .mk-swatch").forEach((sw) => {
      sw.classList.toggle("active", sw.dataset.color === state._editingMarkerColor);
    });
    const modal = $("#markerModal");
    if (modal) modal.classList.remove("hidden");
    if (inp) setTimeout(() => inp.focus(), 20);
  }

  function addOrEditMarkerAtPlayhead() {
    const slug = state.chartSlug || state.selectedSlug;
    if (!slug) return;
    loadEditorMarkersForSong(slug);
    const curSec = getPlaybackPositionSec();
    const existing = state.editorMarkers.find((m) => Math.abs(m.sec - curSec) < 0.18);
    if (existing) {
      openMarkerModal(existing);
      return;
    }
    const idx = state.editorMarkers.length;
    const mk = {
      id: `mk_${Date.now()}_${Math.floor(Math.random() * 1000)}`,
      sec: Number(curSec.toFixed(3)),
      tick: secToTick(curSec),
      label: `M${idx + 1}`,
      color: MARKER_COLORS[idx % MARKER_COLORS.length],
    };
    state.editorMarkers.push(mk);
    persistEditorMarkers();
    setVfdLine(`DROPPED MARKER '${mk.label}' AT ${fmtMMSS(mk.sec)}.`);
  }

  function jumpToMarker(dir) {
    const slug = state.chartSlug || state.selectedSlug;
    if (slug) loadEditorMarkersForSong(slug);
    if (!state.editorMarkers.length) {
      setVfdLine("NO MARKERS YET — PRESS M TO DROP A MARKER AT PLAYHEAD.");
      return;
    }
    const cur = getPlaybackPositionSec();
    const sorted = [...state.editorMarkers].sort((a, b) => a.sec - b.sec);
    let target = null;
    if (dir < 0) {
      for (let i = sorted.length - 1; i >= 0; i--) {
        if (sorted[i].sec < cur - 0.08) { target = sorted[i]; break; }
      }
      if (!target) target = sorted[0];
    } else {
      target = sorted.find((m) => m.sec > cur + 0.08) || sorted[sorted.length - 1];
    }
    if (target) {
      seekToSeconds(target.sec, state.isPlaying);
      if (!state.editorFollowPlayhead) state.editorScrollSec = Math.max(0, target.sec - 1.5);
      setVfdLine(`MARKER '${target.label}' [${fmtMMSS(target.sec)}]`);
    }
  }

  function normalizeEditorNotesList(raw) {
    return (raw || []).map((n) => {
      const tick = typeof n.tick === "number" ? Math.max(0, Math.round(n.tick)) : secToTick(n.t || 0);
      const endTick = typeof n.end_tick === "number"
        ? Math.max(tick + 60, Math.round(n.end_tick))
        : Math.max(tick + 60, secToTick(n.e || (n.t || 0) + 0.1));
      return {
        tick,
        end_tick: endTick,
        lane: Math.max(0, Math.min(4, Number(n.lane) || 0)),
        force_hopo: Boolean(n.force_hopo),
        force_strum: Boolean(n.force_strum),
        hopo: Boolean(n.hopo || n.force_hopo),
      };
    });
  }

  // ---- Bulletproof Auto-Saved Draft Store (in-memory + localStorage per song/part/diff) ----
  function loadDraftFromStorage(key) {
    if (!key) return null;
    if (state.editorDrafts.has(key)) return state.editorDrafts.get(key);
    try {
      const raw = localStorage.getItem(ED_DRAFT_PREFIX + key);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (parsed && Array.isArray(parsed.notes)) {
        state.editorDrafts.set(key, parsed);
        return parsed;
      }
    } catch (_) {
      // Ignore storage read errors
    }
    return null;
  }

  function persistDraftEntry(key, notes) {
    if (!key) return;
    const entry = {
      key,
      notes: notes.map((n) => ({
        tick: Math.max(0, Math.round(n.tick)),
        end_tick: Math.max(Math.round(n.tick) + 60, Math.round(n.end_tick)),
        lane: Math.max(0, Math.min(4, Math.round(n.lane))),
        force_hopo: Boolean(n.force_hopo),
        force_strum: Boolean(n.force_strum),
        hopo: Boolean(n.hopo || n.force_hopo),
      })),
      savedAt: Date.now(),
    };
    state.editorDrafts.set(key, entry);
    try {
      localStorage.setItem(ED_DRAFT_PREFIX + key, JSON.stringify(entry));
    } catch (_) {
      // If localStorage is full, prune oldest draft keys and retry once
      try {
        const draftKeys = [];
        for (let i = 0; i < localStorage.length; i++) {
          const k = localStorage.key(i);
          if (k && k.startsWith(ED_DRAFT_PREFIX) && k !== ED_DRAFT_PREFIX + key) {
            let ts = 0;
            try { ts = JSON.parse(localStorage.getItem(k) || "{}").savedAt || 0; } catch (__) {}
            draftKeys.push({ k, ts });
          }
        }
        draftKeys.sort((a, b) => a.ts - b.ts);
        for (let i = 0; i < Math.min(3, draftKeys.length); i++) localStorage.removeItem(draftKeys[i].k);
        localStorage.setItem(ED_DRAFT_PREFIX + key, JSON.stringify(entry));
      } catch (__) {}
    }
  }

  function clearEditorDraft(key) {
    if (!key) return;
    state.editorDrafts.delete(key);
    try {
      localStorage.removeItem(ED_DRAFT_PREFIX + key);
    } catch (_) {}
    updateDraftIndicators();
  }

  function saveCurrentEditorDraftNow() {
    if (_edDraftSaveTimer) {
      clearTimeout(_edDraftSaveTimer);
      _edDraftSaveTimer = null;
    }
    const key = state.editorLoadedKey;
    if (!key) return;
    state.editorSessionHistory.set(key, {
      undoStack: state.editorUndoStack.slice(),
      redoStack: state.editorRedoStack.slice(),
      scrollSec: state.editorScrollSec,
    });
    if (state.editorDirty) {
      persistDraftEntry(key, state.editorNotes);
    }
    updateDraftIndicators();
  }

  function scheduleEditorDraftSave() {
    const key = state.editorLoadedKey;
    if (!key || !state.editorDirty) return;
    // Update in-memory copy immediately so fast switches never miss an edit
    state.editorDrafts.set(key, { key, notes: JSON.parse(JSON.stringify(state.editorNotes)), savedAt: Date.now() });
    if (_edDraftSaveTimer) clearTimeout(_edDraftSaveTimer);
    _edDraftSaveTimer = setTimeout(() => {
      _edDraftSaveTimer = null;
      if (state.editorDirty && state.editorLoadedKey) {
        persistDraftEntry(state.editorLoadedKey, state.editorNotes);
        updateDraftIndicators();
      }
    }, 180);
  }

  function listUnsavedDraftsForSong(slug) {
    if (!slug) return [];
    const bySubKey = new Map();
    const prefix = `${slug}::`;
    const lsPrefix = ED_DRAFT_PREFIX + prefix;

    try {
      for (let i = 0; i < localStorage.length; i++) {
        const lsKey = localStorage.key(i);
        if (!lsKey || !lsKey.startsWith(lsPrefix)) continue;
        const fullKey = lsKey.slice(ED_DRAFT_PREFIX.length);
        const parsedKey = parseEditorKey(fullKey);
        if (!parsedKey || parsedKey.slug !== slug) continue;
        try {
          const parsed = JSON.parse(localStorage.getItem(lsKey) || "null");
          if (parsed && Array.isArray(parsed.notes)) {
            bySubKey.set(`${parsedKey.part}::${parsedKey.diff}`, {
              key: fullKey,
              slug,
              part: parsedKey.part,
              diff: parsedKey.diff,
              notes: parsed.notes,
            });
          }
        } catch (_) {}
      }
    } catch (_) {}

    for (const [fullKey, entry] of state.editorDrafts.entries()) {
      if (!fullKey.startsWith(prefix) || !entry || !Array.isArray(entry.notes)) continue;
      const parsedKey = parseEditorKey(fullKey);
      if (!parsedKey || parsedKey.slug !== slug) continue;
      bySubKey.set(`${parsedKey.part}::${parsedKey.diff}`, {
        key: fullKey,
        slug,
        part: parsedKey.part,
        diff: parsedKey.diff,
        notes: entry.notes,
      });
    }

    if (state.editorDirty && state.editorLoadedKey && state.editorLoadedKey.startsWith(prefix)) {
      const parsedKey = parseEditorKey(state.editorLoadedKey);
      if (parsedKey && parsedKey.slug === slug) {
        bySubKey.set(`${parsedKey.part}::${parsedKey.diff}`, {
          key: state.editorLoadedKey,
          slug,
          part: parsedKey.part,
          diff: parsedKey.diff,
          notes: state.editorNotes,
        });
      }
    }

    // Order per part: expert -> hard -> medium -> easy so Expert cascade never overwrites custom lower-difficulty edits
    return Array.from(bySubKey.values()).sort((a, b) => {
      const pCmp = ED_PARTS_ORDER.indexOf(a.part) - ED_PARTS_ORDER.indexOf(b.part);
      if (pCmp !== 0) return pCmp;
      return ED_DIFFS_ORDER.indexOf(a.diff) - ED_DIFFS_ORDER.indexOf(b.diff);
    });
  }

  function hasAnyUnsavedEditorDrafts() {
    if (state.editorDirty || state.editorDrafts.size > 0) return true;
    try {
      for (let i = 0; i < localStorage.length; i++) {
        const k = localStorage.key(i);
        if (k && k.startsWith(ED_DRAFT_PREFIX)) return true;
      }
    } catch (_) {}
    return false;
  }

  function updateDraftIndicators() {
    const slug = state.chartSlug || state.selectedSlug;
    const discardBtn = $("#btnEdDiscardDraft");
    if (discardBtn) discardBtn.classList.toggle("hidden", !state.editorDirty);

    const songDrafts = slug ? listUnsavedDraftsForSong(slug) : [];
    const b = $("#edDirtyBadge");
    if (b) {
      if (state.editorDirty) {
        const extra = songDrafts.length > 1 ? ` · ${songDrafts.length} PARTS` : "";
        b.textContent = state.editorDraftRestored
          ? `UNSAVED TO MIDI* (BROWSER DRAFT) · RESTORED${extra}`
          : `UNSAVED TO MIDI* (BROWSER DRAFT)${extra}`;
        b.classList.add("dirty");
        b.classList.remove("saved");
      } else if (songDrafts.length > 0) {
        b.textContent = `UNSAVED TO MIDI* (BROWSER DRAFT) · ${songDrafts.length} OTHER PART${songDrafts.length > 1 ? "S" : ""}`;
        b.classList.add("dirty");
        b.classList.remove("saved");
      } else {
        b.textContent = "SAVED";
        b.classList.remove("dirty");
        b.classList.add("saved");
      }
    }

    if (!slug) return;
    const diffs = ["expert", "hard", "medium", "easy"];
    $$(".prev-inst-btn").forEach((btn) => {
      const p = btn.dataset.inst;
      const has = diffs.some((d) => Boolean(loadDraftFromStorage(getEditorKey(slug, p, d))));
      btn.classList.toggle("has-draft", has);
    });
    $$(".prev-diff-btn").forEach((btn) => {
      const d = btn.dataset.diff;
      const has = Boolean(loadDraftFromStorage(getEditorKey(slug, state.previewInst, d)));
      btn.classList.toggle("has-draft", has);
    });
  }

  function setEditorDirty(dirty, restored = false) {
    state.editorDirty = Boolean(dirty);
    state.editorDraftRestored = Boolean(dirty && restored);
    updateDraftIndicators();
  }

  function pushEditorUndoSnapshot() {
    state.editorUndoStack.push(JSON.stringify(state.editorNotes));
    if (state.editorUndoStack.length > 80) state.editorUndoStack.shift();
    state.editorRedoStack = [];
    setEditorDirty(true, false);
    scheduleEditorDraftSave();
  }

  function syncEditorFromChart(forceReload = false) {
    const slug = state.chartSlug || state.selectedSlug;
    if (slug) loadEditorMarkersForSong(slug);
    const key = getEditorKey();
    const backupEl = $("#edBackupCount");
    if (backupEl) backupEl.textContent = String((state.chartData && state.chartData.backup_count) || 0);

    // If same (slug, part, diff) is already loaded and we aren't forcing a reload from disk,
    // keep the user's current working notes, selection, and undo history completely intact!
    if (!forceReload && key && state.editorLoadedKey === key && (state.editorDirty || state.editorNotes.length > 0)) {
      updateRegionLabels();
      syncTimingUiFromChart(false);
      updateDraftIndicators();
      return;
    }

    // Flush any unsaved work on the previous key before switching
    if (state.editorLoadedKey && state.editorLoadedKey !== key) {
      saveCurrentEditorDraftNow();
    }

    state.editorSelected.clear();
    state.editorMarquee = null;
    state._lastCloseJumpTick = -1;
    state._lastCloseBadgeKey = "";
    state.editorLoadedKey = key || null;

    const savedHist = key ? state.editorSessionHistory.get(key) : null;
    if (savedHist && !forceReload) {
      state.editorUndoStack = savedHist.undoStack.slice();
      state.editorRedoStack = savedHist.redoStack.slice();
      if (typeof savedHist.scrollSec === "number") state.editorScrollSec = savedHist.scrollSec;
    } else {
      state.editorUndoStack = [];
      state.editorRedoStack = [];
    }

    if (!forceReload && key) {
      const draft = loadDraftFromStorage(key);
      if (draft && Array.isArray(draft.notes)) {
        state.editorNotes = normalizeEditorNotesList(draft.notes);
        setEditorDirty(true, true);
        updateRegionLabels();
        syncTimingUiFromChart(false);
        return;
      }
    }

    const partObj = state.chartData && state.chartData[state.previewInst];
    const raw = (partObj && partObj.difficulties && partObj.difficulties[state.previewDiff]) || [];
    state.editorNotes = normalizeEditorNotesList(raw);
    setEditorDirty(false, false);
    updateRegionLabels();
    syncTimingUiFromChart(forceReload);
  }

  // ---- Song Start / End Timing Controls (Before Lead-In & After Outro / Glitch Tail Fix) ----
  function fmtMMSSDec(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const m = Math.floor(s / 60);
    const rem = s - m * 60;
    return `${String(m).padStart(2, "0")}:${rem < 10 ? "0" : ""}${rem.toFixed(1)}`;
  }

  function computeLocalTimingPreview(baseTiming, draft) {
    if (!baseTiming) return null;
    const rawAudio = Number(baseTiming.audio_duration_sec || state.durationSec || 0);
    const firstNote = Number(baseTiming.first_note_sec || 0);
    const lastNote = Number(baseTiming.last_note_sec || 0);
    const barSec = Math.max(0.2, Number(baseTiming.bar_sec || 2.0));
    const defaultMinLead = Number(baseTiming.default_min_lead_in_sec || 2.5);

    const leadIn = draft && draft.lead_in_sec !== null && draft.lead_in_sec !== undefined ? Math.max(0, Number(draft.lead_in_sec)) : null;
    const startTrim = draft && draft.start_trim_sec ? Math.max(0, Math.min(Math.max(0, rawAudio - 1), Number(draft.start_trim_sec))) : 0;
    const outro = draft && draft.outro_sec !== null && draft.outro_sec !== undefined ? Math.max(0, Number(draft.outro_sec)) : null;
    const songEnd = draft && draft.song_end_sec !== null && draft.song_end_sec !== undefined ? Math.max(startTrim + 1, Number(draft.song_end_sec)) : null;

    const postTrimFirst = Math.max(0, firstNote - startTrim);
    const targetLead = leadIn === null ? defaultMinLead : leadIn;
    let padBars = 0;
    let padSec = 0;
    if (targetLead > 0.001 && postTrimFirst < targetLead - 0.001) {
      padBars = Math.max(1, Math.ceil((targetLead - postTrimFirst) / barSec));
      padSec = padBars * barSec;
    }

    let effectiveEnd = rawAudio;
    let endMode = "auto";
    if (songEnd !== null) {
      effectiveEnd = Math.max(startTrim + 1, songEnd);
      endMode = "explicit";
    } else if (outro !== null) {
      const anchor = lastNote > startTrim ? lastNote : rawAudio;
      effectiveEnd = Math.max(startTrim + 1, anchor + outro);
      endMode = "outro";
    } else {
      effectiveEnd = Math.max(rawAudio, startTrim + 1);
      endMode = "auto";
    }

    const rawTail = Math.max(0, rawAudio - lastNote);
    const effTail = Math.max(0, effectiveEnd - lastNote);
    const tailTrimmed = Math.max(0, rawAudio - effectiveEnd);
    const tailPadded = Math.max(0, effectiveEnd - rawAudio);

    return {
      ...baseTiming,
      lead_in_sec: leadIn,
      lead_in_is_auto: leadIn === null,
      start_trim_sec: Number(startTrim.toFixed(2)),
      outro_sec: outro,
      song_end_sec: songEnd,
      end_mode: endMode,
      pad_bars: padBars,
      pad_sec: Number(padSec.toFixed(2)),
      effective_end_sec: Number(effectiveEnd.toFixed(2)),
      effective_tail_sec: Number(effTail.toFixed(2)),
      tail_trimmed_sec: Number(tailTrimmed.toFixed(2)),
      tail_padded_sec: Number(tailPadded.toFixed(2)),
      exported_first_note_sec: Number((postTrimFirst + padSec).toFixed(2)),
      exported_duration_sec: Number((Math.max(0, effectiveEnd - startTrim) + padSec).toFixed(2)),
      tail_glitch_warning: endMode === "auto" && rawTail > 6.0,
    };
  }

  function renderTimingSummary() {
    const base = state.editorTiming;
    const view = computeLocalTimingPreview(base, state.editorTimingDraft || base);
    const sumEl = $("#edTimingSummary");
    const stLbl = $("#edStartTrimLbl");
    const clrSt = $("#btnEdClearStartTrim");
    const endLbl = $("#edSongEndLbl");
    const fixBtn = $("#btnEdFixTail");
    const applyBtn = $("#btnEdApplyTiming");

    if (!view) {
      if (sumEl) {
        sumEl.textContent = "LOAD A CONVERTED SONG TO EDIT BEFORE / AFTER TIMING BOUNDS.";
        sumEl.classList.remove("timing-warn", "timing-dirty");
      }
      return;
    }

    if (stLbl) stLbl.textContent = view.start_trim_sec > 0 ? fmtMMSSDec(view.start_trim_sec) : "00:00";
    if (clrSt) clrSt.classList.toggle("hidden", !(view.start_trim_sec > 0));
    if (endLbl) {
      endLbl.textContent =
        view.end_mode === "explicit"
          ? fmtMMSSDec(view.effective_end_sec)
          : view.end_mode === "outro"
            ? `+${Number(view.outro_sec).toFixed(1)}s`
            : "AUTO";
    }
    if (fixBtn) fixBtn.classList.toggle("has-warn", Boolean(view.tail_glitch_warning));
    if (applyBtn) applyBtn.classList.toggle("is-dirty", Boolean(state.editorTimingDirty));

    if (sumEl) {
      const leadDesc = view.lead_in_is_auto
        ? `AUTO >=${view.default_min_lead_in_sec}s`
        : `${Number(view.lead_in_sec).toFixed(1)}s`;
      const padDesc =
        view.pad_sec > 0
          ? `+${Number(view.pad_sec).toFixed(1)}s (${view.pad_bars} bar${view.pad_bars === 1 ? "" : "s"}) -> 1st note ${fmtMMSSDec(view.exported_first_note_sec)}`
          : `0s pad -> 1st note ${fmtMMSSDec(view.exported_first_note_sec)}`;
      const trimStartPart = view.start_trim_sec > 0 ? ` · CUT START ${fmtMMSSDec(view.start_trim_sec)}` : "";

      let endPart = `END ${fmtMMSSDec(view.effective_end_sec)} (tail +${Number(view.effective_tail_sec).toFixed(1)}s)`;
      if (view.tail_trimmed_sec > 0.1) {
        endPart += ` · TRIMS ${Number(view.tail_trimmed_sec).toFixed(1)}s TAIL`;
      } else if (view.tail_padded_sec > 0.1) {
        endPart += ` · ADDS +${Number(view.tail_padded_sec).toFixed(1)}s SILENCE`;
      } else if (view.tail_glitch_warning) {
        endPart += ` ⚠ EXTRA ${Number(view.raw_tail_sec).toFixed(1)}s AFTER LAST NOTE`;
      }

      const unsavedTag = state.editorTimingDirty ? " [UNSAVED — CLICK APPLY TIMING]" : "";
      sumEl.textContent = `BEFORE: ${leadDesc} (${padDesc})${trimStartPart} | LAST NOTE ${fmtMMSSDec(view.last_note_sec)} · ${endPart}${unsavedTag}`;
      sumEl.classList.toggle("timing-dirty", Boolean(state.editorTimingDirty));
      sumEl.classList.toggle("timing-warn", !state.editorTimingDirty && Boolean(view.tail_glitch_warning));
    }
  }

  function syncTimingUiFromChart(forceResetDraft = false) {
    const t = state.chartData && state.chartData.timing ? state.chartData.timing : null;
    const prevSlug = state.editorTiming && state.editorTiming._slug;
    const curSlug = state.chartSlug || state.selectedSlug;
    state.editorTiming = t ? { ...t, _slug: curSlug } : null;

    if (forceResetDraft || !state.editorTimingDirty || prevSlug !== curSlug) {
      state.editorTimingDraft = t
        ? {
            lead_in_sec: t.lead_in_sec ?? null,
            start_trim_sec: Number(t.start_trim_sec || 0),
            outro_sec: t.outro_sec ?? null,
            song_end_sec: t.song_end_sec ?? null,
          }
        : null;
      state.editorTimingDirty = false;
      const inLead = $("#edLeadInSec");
      const inOutro = $("#edOutroSec");
      if (inLead) inLead.value = t && t.lead_in_sec !== null && t.lead_in_sec !== undefined ? String(t.lead_in_sec) : "";
      if (inOutro) inOutro.value = t && t.outro_sec !== null && t.outro_sec !== undefined ? String(t.outro_sec) : "";
    }
    renderTimingSummary();
  }

  async function applySongTimingToServer(draftOverride = null) {
    const slug = state.chartSlug || state.selectedSlug;
    if (!slug || !state.chartData) return false;
    const d = draftOverride || state.editorTimingDraft || {};
    const btn = $("#btnEdApplyTiming");
    const origTxt = btn ? btn.textContent : "";
    if (btn) {
      btn.disabled = true;
      btn.textContent = "APPLYING...";
    }
    try {
      const res = await apiPost(`/api/chart/${encodeURIComponent(slug)}/timing`, {
        lead_in_sec: d.lead_in_sec ?? null,
        start_trim_sec: Number(d.start_trim_sec || 0),
        outro_sec: d.outro_sec ?? null,
        song_end_sec: d.song_end_sec ?? null,
      });
      if (res.chart) {
        state.chartData = res.chart;
        if (typeof res.backups_remaining === "number") state.chartData.backup_count = res.backups_remaining;
        if (res.chart_updated) state.chartUpdatedAt = res.chart_updated;
      }
      if (res.timing) {
        if (state.chartData) state.chartData.timing = res.timing;
      }
      state.editorTimingDirty = false;
      syncTimingUiFromChart(true);
      const tm = res.timing || {};
      setVfdLine(
        `SONG TIMING SAVED: LEAD-IN ${tm.lead_in_is_auto ? "AUTO >=2.5s" : tm.lead_in_sec + "s"} (+${Number(tm.pad_sec || 0).toFixed(1)}s) · END ${fmtMMSSDec(tm.effective_end_sec || 0)} (RE-EXPORT TO APPLY TO GAME).`
      );
      return true;
    } catch (err) {
      setVfdLine(`SONG TIMING ERROR: ${err.message}`);
      return false;
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = origTxt;
      }
    }
  }

  // ---- Toggleable Audio Waveform Engine (Server API + Instant Web Audio Fallback) ----
  function resolveWaveformStem() {
    if (state.editorWaveformStem && state.editorWaveformStem !== "auto") {
      return state.editorWaveformStem;
    }
    if (state.previewInst === "bass") return "bass";
    if (state.previewInst === "drums") return "drums";
    return "guitar";
  }

  function computeEnvelopeFromAudioBuffer(audioBuf, hz = 50) {
    const sr = audioBuf.sampleRate || 44100;
    const nSamples = audioBuf.length || 0;
    const nCh = audioBuf.numberOfChannels || 1;
    const ch0 = audioBuf.getChannelData(0);
    const ch1 = nCh > 1 ? audioBuf.getChannelData(1) : null;
    const step = Math.max(1, Math.round(sr / hz));
    const nBins = Math.max(1, Math.ceil(nSamples / step));
    const rawPeaks = new Float32Array(nBins);
    const rawRms = new Float32Array(nBins);

    for (let b = 0; b < nBins; b++) {
      const start = b * step;
      const end = Math.min(nSamples, start + step);
      let pk = 0;
      let sumSq = 0;
      const cnt = Math.max(1, end - start);
      for (let i = start; i < end; i++) {
        const v = ch1 ? 0.5 * (ch0[i] + ch1[i]) : ch0[i];
        const av = Math.abs(v);
        if (av > pk) pk = av;
        sumSq += v * v;
      }
      rawPeaks[b] = pk;
      rawRms[b] = Math.sqrt(sumSq / cnt);
    }

    // 99.5th-percentile normalization matching the server envelope
    const sorted = Float32Array.from(rawPeaks).sort();
    const ref = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.995))] || 1.0;
    const scale = 1.0 / Math.max(ref, 0.08);
    const peaks = new Array(nBins);
    const rms = new Array(nBins);
    for (let b = 0; b < nBins; b++) {
      peaks[b] = Math.min(1000, Math.max(0, Math.round(rawPeaks[b] * scale * 1000)));
      rms[b] = Math.min(1000, Math.max(0, Math.round(rawRms[b] * scale * 1000)));
    }
    return {
      hz: sr / step,
      duration_sec: nSamples / sr,
      bins: nBins,
      peaks,
      rms,
    };
  }

  async function ensureEditorWaveformLoaded() {
    if (!state.editorShowWaveform) return;
    const slug = state.chartSlug || state.selectedSlug;
    if (!slug) return;
    const stem = resolveWaveformStem();
    const cacheKey = `${slug}::${stem}`;
    if (state.waveformCache.has(cacheKey) || state.waveformInflight.has(cacheKey)) return;

    // Fast path 1: If Web Audio already decoded this exact stem for the current song, build envelope locally in ~15ms!
    if (state.loadedStemsSlug === slug && state.stems[stem] && state.stems[stem].buffer) {
      const env = computeEnvelopeFromAudioBuffer(state.stems[stem].buffer, 50);
      state.waveformCache.set(cacheKey, { ...env, stem });
      return;
    }

    state.waveformInflight.add(cacheKey);
    try {
      const resp = await fetch(`/api/waveform/${encodeURIComponent(slug)}?stem=${encodeURIComponent(stem)}&hz=50`, { cache: "no-store" });
      if (resp.ok) {
        const data = await resp.json();
        if (data && Array.isArray(data.peaks) && data.peaks.length) {
          state.waveformCache.set(cacheKey, data);
          return;
        }
      }
      // Fallback (e.g. if an older port 7860 server is still running): fetch & decode just this stem in browser!
      const stemResp = await fetch(`/api/stems/${encodeURIComponent(slug)}/${encodeURIComponent(stem)}.wav`, { cache: "no-store" });
      if (stemResp.ok) {
        ensureAudioContext();
        const arrBuf = await stemResp.arrayBuffer();
        const audioBuf = await state.audioCtx.decodeAudioData(arrBuf);
        const env = computeEnvelopeFromAudioBuffer(audioBuf, 50);
        state.waveformCache.set(cacheKey, { ...env, stem });
      }
    } catch (_) {
      // Non-fatal: editor works cleanly without waveform
    } finally {
      state.waveformInflight.delete(cacheKey);
    }
  }

  function setEditorWaveformEnabled(enabled) {
    state.editorShowWaveform = Boolean(enabled);
    try { localStorage.setItem("ghwt_ed_waveform_on", state.editorShowWaveform ? "1" : "0"); } catch (_) {}
    const btn = $("#btnEdWaveform");
    if (btn) btn.classList.toggle("active", state.editorShowWaveform);
    const sel = $("#edWaveStemSel");
    if (sel) sel.classList.toggle("hidden", !state.editorShowWaveform);
    updateEditorCanvasHeight();
    if (state.editorShowWaveform) ensureEditorWaveformLoaded();
  }

  function setEditorTool(tool) {
    const allowed = new Set(["select", "draw", "blade", "track_fwd"]);
    state.editorTool = allowed.has(tool) ? tool : "draw";
    $$(".ed-tool-btn").forEach((b) => b.classList.toggle("active", b.dataset.tool === state.editorTool));
  }

  function setEditorSnapEnabled(enabled) {
    state.editorSnapEnabled = Boolean(enabled);
    try { localStorage.setItem("ghwt_ed_snap_on", state.editorSnapEnabled ? "1" : "0"); } catch (_) {}
    applyEditorKeymap(state.editorKeymap, false);
    setVfdLine(`GRID SNAP: ${state.editorSnapEnabled ? "ON" : "OFF (FREE)"}`);
  }

  function setEditorLoopIO(enabled) {
    state.editorLoopIO = Boolean(enabled);
    const btn = $("#btnEdLoopIO");
    if (btn) btn.classList.toggle("active", state.editorLoopIO);
    if (state.editorLoopIO && (state.editorRegStartSec === null || state.editorRegEndSec === null)) {
      setVfdLine("LOOP I/O ARMED — SET IN [I] & OUT [O] POINTS TO LOOP.");
    } else {
      setVfdLine(`LOOP I/O: ${state.editorLoopIO ? "ON" : "OFF"}`);
    }
  }

  function updateRegionLabels() {
    const sEl = $("#edRegStartLbl");
    const eEl = $("#edRegEndLbl");
    if (sEl) sEl.textContent = state.editorRegStartSec !== null ? fmtMMSS(state.editorRegStartSec) : "--:--";
    if (eEl) eEl.textContent = state.editorRegEndSec !== null ? fmtMMSS(state.editorRegEndSec) : "--:--";
  }

  function getEditorTotalSec() {
    let dur = state.durationSec || 0;
    if (state.chartData && state.chartData.beats && state.chartData.beats.length) {
      dur = Math.max(dur, state.chartData.beats[state.chartData.beats.length - 1].t + 4);
    }
    const tm = computeLocalTimingPreview(state.editorTiming, state.editorTimingDraft || state.editorTiming);
    if (tm) {
      dur = Math.max(dur, Number(tm.audio_duration_sec || 0), Number(tm.effective_end_sec || 0) + 2);
    }
    return Math.max(30, dur);
  }

  function getNoteVisualRect(n, cvsW, cvsH) {
    const topH = getEditorTopH();
    const laneH = (cvsH - topH) / 5;
    const t0 = tickToSec(n.tick);
    const t1 = tickToSec(n.end_tick);
    const x0 = ED_GUTTER_W + (t0 - state.editorScrollSec) * state.editorZoomPxPerSec;
    const rawW = (t1 - t0) * state.editorZoomPxPerSec;
    const w = Math.max(14, rawW);
    const y = topH + n.lane * laneH + 5;
    const h = Math.max(16, laneH - 10);
    return { x: x0, y, w, h, t0, t1 };
  }

  function drawEditorWaveform(ctx, W, H, topH, timelineW, secToX, visibleSec) {
    if (!state.editorShowWaveform) return;
    const slug = state.chartSlug || state.selectedSlug;
    const stem = resolveWaveformStem();
    const cacheKey = slug ? `${slug}::${stem}` : "";
    const wf = cacheKey ? state.waveformCache.get(cacheKey) : null;

    // Dedicated waveform strip backdrop
    ctx.fillStyle = "#0a1220";
    ctx.fillRect(ED_GUTTER_W, ED_RULER_H, timelineW, ED_WAVE_STRIP_H);
    const midY = ED_RULER_H + ED_WAVE_STRIP_H * 0.5;
    ctx.strokeStyle = "rgba(120, 175, 225, 0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(ED_GUTTER_W, midY);
    ctx.lineTo(W, midY);
    ctx.stroke();

    // Divider below waveform strip
    ctx.strokeStyle = "rgba(88, 210, 255, 0.35)";
    ctx.beginPath();
    ctx.moveTo(ED_GUTTER_W, topH);
    ctx.lineTo(W, topH);
    ctx.stroke();

    if (!wf || !wf.peaks || !wf.peaks.length) {
      if (slug && state.waveformInflight.has(cacheKey)) {
        ctx.fillStyle = "rgba(130, 200, 245, 0.55)";
        ctx.font = "10px Consolas, monospace";
        ctx.fillText(`LOADING ${stem.toUpperCase()} WAVEFORM...`, ED_GUTTER_W + 10, midY + 4);
      }
      return;
    }

    const hz = wf.hz || 50;
    const peaks = wf.peaks;
    const rms = wf.rms || peaks;
    const halfH = ED_WAVE_STRIP_H * 0.44;
    const lanesMidY = topH + (H - topH) * 0.5;
    const lanesHalfH = (H - topH) * 0.44;

    // Render 1 column per pixel across the timeline for crispness at any zoom level
    const stepPx = 1;
    ctx.save();
    for (let px = ED_GUTTER_W; px < W; px += stepPx) {
      const t0 = state.editorScrollSec + (px - ED_GUTTER_W) / state.editorZoomPxPerSec;
      const t1 = state.editorScrollSec + (px + stepPx - ED_GUTTER_W) / state.editorZoomPxPerSec;
      if (t1 < 0) continue;
      const b0 = Math.max(0, Math.floor(t0 * hz));
      const b1 = Math.min(peaks.length - 1, Math.max(b0, Math.floor(t1 * hz)));
      if (b0 >= peaks.length) break;

      let pk = 0;
      let rm = 0;
      for (let b = b0; b <= b1; b++) {
        if (peaks[b] > pk) pk = peaks[b];
        if (rms[b] > rm) rm = rms[b];
      }
      const pkNorm = pk / 1000;
      const rmNorm = rm / 1000;
      if (pkNorm < 0.008) continue;

      const ph = Math.max(1, pkNorm * halfH);
      const rh = Math.max(1, rmNorm * halfH);

      // Peak silhouette in waveform strip
      ctx.fillStyle = "rgba(68, 198, 255, 0.42)";
      ctx.fillRect(px, midY - ph, stepPx, ph * 2);

      // Brighter RMS core
      ctx.fillStyle = "rgba(135, 236, 255, 0.82)";
      ctx.fillRect(px, midY - rh, stepPx, rh * 2);

      // Subtle translucent transient backdrop behind the 5 piano-roll lanes so note starts align to attacks
      const lh = pkNorm * lanesHalfH;
      ctx.fillStyle = "rgba(72, 196, 255, 0.065)";
      ctx.fillRect(px, lanesMidY - lh, stepPx, lh * 2);
    }
    ctx.restore();
  }

  function renderNoteEditor(curSec) {
    const cvs = $("#noteEditorCanvas");
    if (!cvs) return;
    updateEditorCanvasHeight();
    const ctx = cvs.getContext("2d");
    const W = cvs.width;
    const H = cvs.height;
    const topH = getEditorTopH();
    const timelineW = W - ED_GUTTER_W;
    const totalSec = getEditorTotalSec();
    const visibleSec = timelineW / state.editorZoomPxPerSec;

    if ((state.isPlaying || state.shuttleSpeed < 0) && state.editorFollowPlayhead) {
      const targetScroll = Math.max(0, Math.min(Math.max(0, totalSec - visibleSec * 0.5), curSec - visibleSec * 0.22));
      state.editorScrollSec = targetScroll;
      const sc = $("#edScrollRange");
      if (sc && totalSec > 0) sc.value = String(Math.min(1000, Math.round((state.editorScrollSec / totalSec) * 1000)));
    }
    const vtLbl = $("#edViewTimeLbl");
    if (vtLbl) vtLbl.textContent = fmtMMSS(state.editorScrollSec);

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#080c14";
    ctx.fillRect(0, 0, W, H);

    const laneH = (H - topH) / 5;
    const isDrums = state.previewInst === "drums";
    const maxLane = getEditorMaxLane();
    const labels = isDrums ? ED_DRUM_LABELS : ED_GUITAR_LABELS;
    const colors = isDrums ? DRUM_COLORS : FRET_COLORS;

    // Alternating lane backgrounds (dim lanes unused on Medium/Easy)
    for (let l = 0; l < 5; l++) {
      const ly = topH + l * laneH;
      if (l > maxLane) {
        ctx.fillStyle = "rgba(0,0,0,0.48)";
      } else {
        ctx.fillStyle = l % 2 === 0 ? "rgba(255,255,255,0.025)" : "rgba(0,0,0,0.22)";
      }
      ctx.fillRect(ED_GUTTER_W, ly, timelineW, laneH);
      ctx.strokeStyle = "rgba(255,255,255,0.09)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ED_GUTTER_W, ly);
      ctx.lineTo(W, ly);
      ctx.stroke();
    }

    const secToX = (s) => ED_GUTTER_W + (s - state.editorScrollSec) * state.editorZoomPxPerSec;
    const minVisSec = state.editorScrollSec - 0.5;
    const maxVisSec = state.editorScrollSec + visibleSec + 0.5;

    // Optional toggleable audio waveform strip + translucent lane transient guide
    drawEditorWaveform(ctx, W, H, topH, timelineW, secToX, visibleSec);

    // Region Re-Chart highlight band
    if (state.editorRegStartSec !== null || state.editorRegEndSec !== null) {
      const r0 = state.editorRegStartSec !== null ? state.editorRegStartSec : Math.max(0, curSec - 4);
      const r1 = state.editorRegEndSec !== null ? state.editorRegEndSec : Math.min(totalSec, curSec + 4);
      const a = Math.min(r0, r1);
      const b = Math.max(r0, r1);
      const rx0 = Math.max(ED_GUTTER_W, secToX(a));
      const rx1 = Math.min(W, secToX(b));
      if (rx1 > rx0) {
        ctx.fillStyle = "rgba(88, 210, 255, 0.12)";
        ctx.fillRect(rx0, ED_RULER_H, rx1 - rx0, H - ED_RULER_H);
        ctx.strokeStyle = "rgba(88, 210, 255, 0.7)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(rx0, ED_RULER_H); ctx.lineTo(rx0, H);
        ctx.moveTo(rx1, ED_RULER_H); ctx.lineTo(rx1, H);
        ctx.stroke();
      }
    }

    // Top ruler backdrop
    ctx.fillStyle = "#0e1522";
    ctx.fillRect(ED_GUTTER_W, 0, timelineW, ED_RULER_H);

    // Beat / Bar / Snap vertical gridlines (run continuously across waveform + lanes)
    const anchors = getBeatAnchors();
    const tpb = getEditorTpb();
    const subDiv = Math.max(1, Math.round(tpb / Math.max(60, state.editorSnapTicks || 120)));
    ctx.font = "10px Consolas, monospace";
    if (anchors.length) {
      for (let i = 0; i < anchors.length; i++) {
        const b = anchors[i];
        if (b.t < minVisSec - 2) continue;
        if (b.t > maxVisSec + 2) break;
        const bx = secToX(b.t);
        if (bx >= ED_GUTTER_W && bx <= W) {
          ctx.strokeStyle = b.bar ? "rgba(220,238,255,0.34)" : "rgba(160,185,220,0.14)";
          ctx.lineWidth = b.bar ? 1.5 : 1;
          ctx.beginPath();
          ctx.moveTo(bx, ED_RULER_H);
          ctx.lineTo(bx, H);
          ctx.stroke();
          if (b.bar) {
            ctx.fillStyle = "#8eb4dc";
            ctx.fillText(fmtMMSS(b.t), bx + 3, 15);
          }
        }
        // Snap subdivisions inside beat
        if (i + 1 < anchors.length && subDiv > 1) {
          const nextT = anchors[i + 1].t;
          for (let s = 1; s < subDiv; s++) {
            const st = b.t + ((nextT - b.t) * s) / subDiv;
            const sx = secToX(st);
            if (sx >= ED_GUTTER_W && sx <= W) {
              ctx.strokeStyle = "rgba(255,255,255,0.05)";
              ctx.lineWidth = 1;
              ctx.beginPath();
              ctx.moveTo(sx, topH);
              ctx.lineTo(sx, H);
              ctx.stroke();
            }
          }
        }
      }
    }

    // Star Power & Solo strips in ruler
    const partObj = state.chartData && state.chartData[state.previewInst];
    if (partObj) {
      for (const sp of partObj.star_power || []) {
        if (sp.e < minVisSec || sp.t > maxVisSec) continue;
        const x0 = Math.max(ED_GUTTER_W, secToX(sp.t));
        const x1 = Math.min(W, secToX(sp.e));
        if (x1 > x0) {
          ctx.fillStyle = "rgba(88, 230, 255, 0.38)";
          ctx.fillRect(x0, 0, x1 - x0, 4);
        }
      }
      for (const sl of partObj.solos || []) {
        if (sl.e < minVisSec || sl.t > maxVisSec) continue;
        const x0 = Math.max(ED_GUTTER_W, secToX(sl.t));
        const x1 = Math.min(W, secToX(sl.e));
        if (x1 > x0) {
          ctx.fillStyle = "rgba(180, 110, 255, 0.45)";
          ctx.fillRect(x0, ED_RULER_H - 4, x1 - x0, 4);
        }
      }
    }

    // Song Start Trim / Song End Bounds visual overlay (shows trimmed intro/outro glitch tails & added silence)
    const tmView = computeLocalTimingPreview(state.editorTiming, state.editorTimingDraft || state.editorTiming);
    if (tmView) {
      const audioEnd = Number(tmView.audio_duration_sec || state.durationSec || 0);
      const stTrim = Number(tmView.start_trim_sec || 0);
      const effEnd = Number(tmView.effective_end_sec || audioEnd);

      // Dimmed trimmed-off intro region [0 .. start_trim_sec]
      if (stTrim > 0.01) {
        const sx0 = Math.max(ED_GUTTER_W, secToX(0));
        const sx1 = Math.min(W, secToX(stTrim));
        if (sx1 > sx0) {
          ctx.fillStyle = "rgba(255, 72, 88, 0.14)";
          ctx.fillRect(sx0, ED_RULER_H, sx1 - sx0, H - ED_RULER_H);
        }
        const bx = secToX(stTrim);
        if (bx >= ED_GUTTER_W && bx <= W) {
          ctx.save();
          ctx.strokeStyle = "#2de65e";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(bx, ED_RULER_H);
          ctx.lineTo(bx, H);
          ctx.stroke();
          ctx.fillStyle = "#2de65e";
          ctx.fillRect(bx, 0, 36, 12);
          ctx.fillStyle = "#041608";
          ctx.font = "bold 9px Consolas, monospace";
          ctx.fillText("START", bx + 3, 9);
          ctx.restore();
        }
      }

      // Dimmed trimmed-off trailing glitch region [effEnd .. audioEnd] or padded silence [audioEnd .. effEnd]
      if (tmView.end_mode !== "auto" || tmView.tail_glitch_warning) {
        if (tmView.end_mode !== "auto" && effEnd < audioEnd - 0.05) {
          const tx0 = Math.max(ED_GUTTER_W, secToX(effEnd));
          const tx1 = Math.min(W, secToX(audioEnd));
          if (tx1 > tx0) {
            ctx.fillStyle = "rgba(255, 72, 88, 0.17)";
            ctx.fillRect(tx0, ED_RULER_H, tx1 - tx0, H - ED_RULER_H);
          }
        } else if (tmView.end_mode !== "auto" && effEnd > audioEnd + 0.05) {
          const px0 = Math.max(ED_GUTTER_W, secToX(audioEnd));
          const px1 = Math.min(W, secToX(effEnd));
          if (px1 > px0) {
            ctx.fillStyle = "rgba(88, 230, 255, 0.09)";
            ctx.fillRect(px0, ED_RULER_H, px1 - px0, H - ED_RULER_H);
          }
        }
        const ex = secToX(effEnd);
        if (ex >= ED_GUTTER_W && ex <= W) {
          ctx.save();
          const endCol = tmView.end_mode !== "auto" ? "#ff6b6b" : "#ffbe3b";
          ctx.strokeStyle = endCol;
          ctx.lineWidth = 2;
          ctx.setLineDash(tmView.end_mode !== "auto" ? [] : [5, 4]);
          ctx.beginPath();
          ctx.moveTo(ex, ED_RULER_H);
          ctx.lineTo(ex, H);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = endCol;
          const lbl = tmView.end_mode !== "auto" ? "END" : "AUDIO";
          const lw = lbl.length * 6 + 6;
          ctx.fillRect(Math.max(ED_GUTTER_W, ex - lw), 0, lw, 12);
          ctx.fillStyle = "#1a0808";
          ctx.font = "bold 9px Consolas, monospace";
          ctx.fillText(lbl, Math.max(ED_GUTTER_W + 2, ex - lw + 3), 9);
          ctx.restore();
        }
      }
    }

    // Crisp IN / OUT point flags on the ruler
    if (state.editorRegStartSec !== null) {
      const ix = secToX(state.editorRegStartSec);
      if (ix >= ED_GUTTER_W && ix <= W) {
        ctx.fillStyle = "#58e6ff";
        ctx.fillRect(ix, 0, 18, 12);
        ctx.fillStyle = "#04121b";
        ctx.font = "bold 9px Consolas, monospace";
        ctx.fillText("IN", ix + 3, 9);
      }
    }
    if (state.editorRegEndSec !== null) {
      const ox = secToX(state.editorRegEndSec);
      if (ox >= ED_GUTTER_W && ox <= W) {
        ctx.fillStyle = "#ffbe3b";
        ctx.fillRect(Math.max(ED_GUTTER_W, ox - 22), 0, 22, 12);
        ctx.fillStyle = "#181000";
        ctx.font = "bold 9px Consolas, monospace";
        ctx.fillText("OUT", Math.max(ED_GUTTER_W + 2, ox - 20), 9);
      }
    }

    // Timeline Markers (flags on ruler + dashed vertical guides)
    for (const mk of state.editorMarkers) {
      if (mk.sec < minVisSec || mk.sec > maxVisSec) continue;
      const mx = secToX(mk.sec);
      if (mx < ED_GUTTER_W || mx > W) continue;
      const col = mk.color || "#4da3ff";
      ctx.save();
      ctx.strokeStyle = col;
      ctx.globalAlpha = 0.45;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(mx, ED_RULER_H);
      ctx.lineTo(mx, H);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1.0;
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.moveTo(mx, 2);
      ctx.lineTo(mx + 6, 8);
      ctx.lineTo(mx, 14);
      ctx.closePath();
      ctx.fill();
      if (mk.label) {
        ctx.font = "bold 9px Consolas, monospace";
        ctx.fillText(mk.label.slice(0, 12), mx + 8, 11);
      }
      ctx.restore();
    }

    // Optional too-close-for-difficulty spacing audit overlay
    const closeAudit = state.editorMarkTooClose
      ? computeTooCloseNotes(state.editorNotes, state.previewInst, state.previewDiff, tpb)
      : null;
    updateTooCloseBadge(closeAudit);
    if (closeAudit && closeAudit.pairs.length) {
      ctx.save();
      for (const pair of closeAudit.pairs) {
        const s0 = tickToSec(pair.aTick);
        const s1 = tickToSec(pair.bTick);
        if (s1 < minVisSec || s0 > maxVisSec) continue;
        const x0 = Math.max(ED_GUTTER_W, secToX(s0));
        const x1 = Math.min(W, Math.max(x0 + 4, secToX(s1)));
        if (x1 > x0) {
          // Hazard highlight across offending lane (drums) or full lanes (guitar/bass)
          const by = pair.lane !== null ? topH + pair.lane * laneH : topH;
          const bh = pair.lane !== null ? laneH : H - topH;
          ctx.fillStyle = pair.reason === "tail" ? "rgba(255, 176, 59, 0.14)" : "rgba(255, 68, 88, 0.16)";
          ctx.fillRect(x0, by, x1 - x0, bh);
          // Bright warning pip on ruler
          ctx.fillStyle = pair.reason === "tail" ? "#ffb03b" : "#ff4757";
          ctx.fillRect(x0, ED_RULER_H - 5, Math.max(3, x1 - x0), 5);
          if (x1 - x0 >= 18) {
            ctx.font = "bold 9px Consolas, monospace";
            ctx.fillStyle = pair.reason === "tail" ? "#ffd27d" : "#ff8a95";
            ctx.fillText(pair.label, x0 + 2, topH + 11);
          }
        }
      }
      ctx.restore();
    }

    // Draw notes
    for (let i = 0; i < state.editorNotes.length; i++) {
      const n = state.editorNotes[i];
      const r = getNoteVisualRect(n, W, H);
      if (r.x + r.w < ED_GUTTER_W || r.x > W) continue;
      const col = colors[n.lane] || "#7eb2ff";
      const isSel = state.editorSelected.has(i);
      const isHopo = !isDrums && (n.force_hopo || (n.hopo && !n.force_strum));
      const closeReason = closeAudit ? closeAudit.flagged.get(i) : null;

      const drawX = Math.max(ED_GUTTER_W, r.x);
      const drawW = Math.max(4, r.x + r.w - drawX);

      ctx.save();
      ctx.fillStyle = col;
      ctx.globalAlpha = isSel ? 1.0 : 0.88;
      ctx.beginPath();
      ctx.roundRect(drawX, r.y, drawW, r.h, 5);
      ctx.fill();

      // Gloss highlight
      ctx.fillStyle = "rgba(255,255,255,0.28)";
      ctx.fillRect(drawX + 2, r.y + 2, Math.max(0, drawW - 4), Math.max(3, r.h * 0.28));

      // Right resize handle
      ctx.fillStyle = "rgba(255,255,255,0.65)";
      ctx.fillRect(r.x + r.w - 4, r.y + 3, 3, r.h - 6);

      // Selection or Too-Close warning border
      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2.2;
        ctx.shadowColor = closeReason ? "#ff4757" : "#ffffff";
        ctx.shadowBlur = 8;
        ctx.beginPath();
        ctx.roundRect(drawX, r.y, drawW, r.h, 5);
        ctx.stroke();
      } else if (closeReason) {
        ctx.strokeStyle = closeReason === "tail" ? "#ffb03b" : "#ff4757";
        ctx.lineWidth = 2.2;
        ctx.shadowColor = closeReason === "tail" ? "#ffb03b" : "#ff4757";
        ctx.shadowBlur = 6;
        ctx.beginPath();
        ctx.roundRect(drawX, r.y, drawW, r.h, 5);
        ctx.stroke();
      } else {
        ctx.strokeStyle = "rgba(0,0,0,0.65)";
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      // Corner warning badge for too-close notes
      if (closeReason) {
        ctx.shadowBlur = 0;
        const bx = Math.min(drawX + drawW - 9, Math.max(drawX + 1, drawX + drawW - 11));
        const by = r.y - 3;
        ctx.fillStyle = closeReason === "tail" ? "#ffb03b" : "#ff3b4f";
        ctx.beginPath();
        ctx.roundRect(bx, by, 11, 11, 3);
        ctx.fill();
        ctx.fillStyle = "#0a0e14";
        ctx.font = "bold 9px Consolas, monospace";
        ctx.fillText("!", bx + 3, by + 9);
      }

      // HOPO / STRUM tag badge inside note
      if (isHopo && drawW >= 14) {
        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 10px Consolas, monospace";
        ctx.fillText("H", drawX + 4, r.y + r.h - 6);
      } else if (n.force_strum && drawW >= 14) {
        ctx.fillStyle = "#10141c";
        ctx.font = "bold 10px Consolas, monospace";
        ctx.fillText("S", drawX + 4, r.y + r.h - 6);
      }
      ctx.restore();
    }

    // Marquee selection box
    if (state.editorMarquee) {
      const m = state.editorMarquee;
      const mx = Math.max(ED_GUTTER_W, Math.min(m.x0, m.x1));
      const my = Math.max(topH, Math.min(m.y0, m.y1));
      const mw = Math.abs(m.x1 - m.x0);
      const mh = Math.abs(m.y1 - m.y0);
      ctx.save();
      ctx.fillStyle = "rgba(88, 225, 255, 0.16)";
      ctx.strokeStyle = "#58e6ff";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.fillRect(mx, my, mw, mh);
      ctx.strokeRect(mx, my, mw, mh);
      ctx.restore();
    }

    // Playhead red cursor line
    const px = secToX(curSec);
    if (px >= ED_GUTTER_W && px <= W) {
      ctx.save();
      ctx.strokeStyle = "#ff4d4d";
      ctx.shadowColor = "#ff4d4d";
      ctx.shadowBlur = 8;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, H);
      ctx.stroke();
      ctx.restore();
    }

    // Left lane gutter (drawn last so scrolled notes clip cleanly behind it)
    ctx.fillStyle = "#0b1019";
    ctx.fillRect(0, 0, ED_GUTTER_W, H);
    ctx.strokeStyle = "rgba(255,255,255,0.2)";
    ctx.beginPath();
    ctx.moveTo(ED_GUTTER_W, 0);
    ctx.lineTo(ED_GUTTER_W, H);
    ctx.stroke();

    if (state.editorShowWaveform) {
      ctx.fillStyle = "#58d8ff";
      ctx.font = "bold 9px Consolas, monospace";
      ctx.textAlign = "center";
      ctx.fillText("WAVE", ED_GUTTER_W / 2, ED_RULER_H + 24);
      ctx.fillStyle = "#8eb4dc";
      ctx.fillText(resolveWaveformStem().slice(0, 6).toUpperCase(), ED_GUTTER_W / 2, ED_RULER_H + 38);
      ctx.strokeStyle = "rgba(88, 210, 255, 0.35)";
      ctx.beginPath();
      ctx.moveTo(0, topH);
      ctx.lineTo(ED_GUTTER_W, topH);
      ctx.stroke();
    }

    ctx.font = "bold 11px Consolas, monospace";
    ctx.textAlign = "center";
    for (let l = 0; l < 5; l++) {
      const ly = topH + l * laneH;
      ctx.globalAlpha = l > maxLane ? 0.3 : 1.0;
      ctx.fillStyle = colors[l];
      ctx.fillRect(6, ly + 7, 8, laneH - 14);
      ctx.fillStyle = "#e6f0ff";
      ctx.fillText(labels[l], 33, ly + laneH / 2 + 4);
    }
    ctx.globalAlpha = 1.0;
    ctx.textAlign = "left";

    // Empty notice if no chart loaded
    if (!state.chartData) {
      ctx.fillStyle = "rgba(180,205,235,0.6)";
      ctx.font = "bold 13px Consolas, monospace";
      ctx.textAlign = "center";
      ctx.fillText("CONVERT A SONG FIRST TO EDIT NOTES IN THE PIANO ROLL", ED_GUTTER_W + timelineW / 2, topH + (H - topH) / 2 + 4);
      ctx.textAlign = "left";
    }
  }

  function editorCanvasPos(e) {
    const cvs = $("#noteEditorCanvas");
    const rect = cvs.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * cvs.width,
      y: ((e.clientY - rect.top) / rect.height) * cvs.height,
      W: cvs.width,
      H: cvs.height,
    };
  }

  function hitTestEditorNote(cx, cy, W, H) {
    for (let i = state.editorNotes.length - 1; i >= 0; i--) {
      const r = getNoteVisualRect(state.editorNotes[i], W, H);
      if (cx >= r.x && cx <= r.x + r.w && cy >= r.y && cy <= r.y + r.h) {
        const isHandle = cx >= r.x + r.w - 10;
        return { idx: i, isHandle };
      }
    }
    return null;
  }

  function editorDeleteSelected() {
    if (!state.editorSelected.size) return;
    pushEditorUndoSnapshot();
    const toRemove = new Set(state.editorSelected);
    state.editorNotes = state.editorNotes.filter((_, i) => !toRemove.has(i));
    state.editorSelected.clear();
    scheduleEditorDraftSave();
  }

  function _getInOutTicks() {
    if (state.editorRegStartSec === null || state.editorRegEndSec === null) return null;
    const s0 = Math.min(state.editorRegStartSec, state.editorRegEndSec);
    const s1 = Math.max(state.editorRegStartSec, state.editorRegEndSec);
    const t0 = secToTick(s0);
    const t1 = secToTick(s1);
    if (t1 - t0 < 30) return null;
    return { t0, t1, s0, s1 };
  }

  function editorMarkSelectionIO() {
    if (state.editorSelected.size) {
      const sel = Array.from(state.editorSelected).map((i) => state.editorNotes[i]).filter(Boolean);
      if (sel.length) {
        const minTick = Math.min(...sel.map((n) => n.tick));
        const maxTick = Math.max(...sel.map((n) => n.end_tick));
        state.editorRegStartSec = tickToSec(minTick);
        state.editorRegEndSec = tickToSec(maxTick);
        updateRegionLabels();
        setVfdLine(`MARKED IN/OUT [${fmtMMSS(state.editorRegStartSec)} – ${fmtMMSS(state.editorRegEndSec)}] FROM SELECTION.`);
        return;
      }
    }
    const cur = getPlaybackPositionSec();
    const anchors = getBeatAnchors();
    const bars = anchors.filter((a) => a.bar);
    if (bars.length >= 2) {
      let idx = 0;
      for (let i = 0; i < bars.length; i++) {
        if (bars[i].t <= cur + 0.01) idx = i;
      }
      state.editorRegStartSec = bars[idx].t;
      state.editorRegEndSec = idx + 1 < bars.length ? bars[idx + 1].t : bars[idx].t + 2.0;
    } else {
      state.editorRegStartSec = Math.max(0, cur);
      state.editorRegEndSec = cur + 2.0;
    }
    updateRegionLabels();
    setVfdLine(`MARKED IN/OUT [${fmtMMSS(state.editorRegStartSec)} – ${fmtMMSS(state.editorRegEndSec)}] (CURRENT BAR).`);
  }

  function editorLiftInOut() {
    const rng = _getInOutTicks();
    if (!rng) {
      setVfdLine("SET IN [I] AND OUT [O] POINTS FIRST TO LIFT DELETE.");
      return;
    }
    pushEditorUndoSnapshot();
    const nextNotes = [];
    let removed = 0;
    for (const n of state.editorNotes) {
      if (n.tick >= rng.t0 && n.tick < rng.t1) {
        removed += 1;
        continue;
      }
      if (n.tick < rng.t0 && n.end_tick > rng.t0) {
        const trimmed = Math.max(n.tick + 60, rng.t0);
        nextNotes.push({ ...n, end_tick: trimmed });
      } else {
        nextNotes.push(n);
      }
    }
    state.editorNotes = nextNotes;
    state.editorSelected.clear();
    scheduleEditorDraftSave();
    setVfdLine(`LIFTED ${removed} NOTE(S) IN [${fmtMMSS(rng.s0)} – ${fmtMMSS(rng.s1)}] (GAP PRESERVED).`);
  }

  function editorRippleDeleteInOut() {
    const rng = _getInOutTicks();
    if (!rng) {
      setVfdLine("SET IN [I] AND OUT [O] POINTS FIRST TO RIPPLE DELETE.");
      return;
    }
    const delta = rng.t1 - rng.t0;
    pushEditorUndoSnapshot();
    const nextNotes = [];
    let removed = 0;
    let shifted = 0;
    for (const n of state.editorNotes) {
      if (n.tick >= rng.t0 && n.tick < rng.t1) {
        removed += 1;
        continue;
      }
      if (n.tick >= rng.t1) {
        const dur = Math.max(60, n.end_tick - n.tick);
        const nt = Math.max(0, n.tick - delta);
        nextNotes.push({ ...n, tick: nt, end_tick: nt + dur });
        shifted += 1;
      } else if (n.tick < rng.t0 && n.end_tick > rng.t0) {
        const trimmed = Math.max(n.tick + 60, rng.t0);
        nextNotes.push({ ...n, end_tick: trimmed });
      } else {
        nextNotes.push(n);
      }
    }
    state.editorNotes = nextNotes.sort((a, b) => a.tick - b.tick || a.lane - b.lane);
    state.editorSelected.clear();
    scheduleEditorDraftSave();
    seekToSeconds(rng.s0, false);
    setVfdLine(`RIPPLE DELETED ${removed} NOTE(S) IN [${fmtMMSS(rng.s0)} – ${fmtMMSS(rng.s1)}], SHIFTED ${shifted} EARLIER.`);
  }

  function editorRippleDeleteSelectedSpan() {
    if (!state.editorSelected.size) return;
    const sel = Array.from(state.editorSelected).map((i) => state.editorNotes[i]).filter(Boolean);
    if (!sel.length) return;
    const minTick = Math.min(...sel.map((n) => n.tick));
    const maxEnd = Math.max(...sel.map((n) => n.end_tick));
    const delta = Math.max(60, maxEnd - minTick);
    const toRemove = new Set(state.editorSelected);
    pushEditorUndoSnapshot();
    const nextNotes = [];
    let shifted = 0;
    state.editorNotes.forEach((n, idx) => {
      if (toRemove.has(idx)) return;
      if (n.tick >= maxEnd) {
        const dur = Math.max(60, n.end_tick - n.tick);
        const nt = Math.max(0, n.tick - delta);
        nextNotes.push({ ...n, tick: nt, end_tick: nt + dur });
        shifted += 1;
      } else {
        nextNotes.push(n);
      }
    });
    state.editorNotes = nextNotes.sort((a, b) => a.tick - b.tick || a.lane - b.lane);
    state.editorSelected.clear();
    scheduleEditorDraftSave();
    setVfdLine(`RIPPLE DELETED ${toRemove.size} SELECTED NOTE(S), SHIFTED ${shifted} EARLIER.`);
  }

  function editorSplitNoteAt(idx, splitTick) {
    const n = state.editorNotes[idx];
    if (!n) return false;
    const st = Math.round(splitTick);
    if (st <= n.tick + 30 || st >= n.end_tick - 30) return false;
    pushEditorUndoSnapshot();
    const origEnd = n.end_tick;
    n.end_tick = st;
    const right = {
      tick: st,
      end_tick: origEnd,
      lane: n.lane,
      force_hopo: false,
      force_strum: false,
      hopo: false,
      _justSplit: true,
    };
    state.editorNotes.push(right);
    state.editorNotes.sort((a, b) => a.tick - b.tick || a.lane - b.lane);
    state.editorSelected.clear();
    state.editorNotes.forEach((item, i) => {
      if (item._justSplit) {
        delete item._justSplit;
        state.editorSelected.add(i);
      }
    });
    scheduleEditorDraftSave();
    setVfdLine(`RAZOR SPLIT NOTE AT ${fmtMMSS(tickToSec(st))}.`);
    return true;
  }

  function editorRazorAtPlayhead() {
    const playTick = maybeSnapTick(secToTick(getPlaybackPositionSec()));
    const rawTargets = state.editorSelected.size
      ? Array.from(state.editorSelected).filter((i) => {
          const n = state.editorNotes[i];
          return n && playTick > n.tick + 30 && playTick < n.end_tick - 30;
        })
      : [];
    const targets = rawTargets.length
      ? rawTargets
      : state.editorNotes
          .map((n, i) => (playTick > n.tick + 30 && playTick < n.end_tick - 30 ? i : -1))
          .filter((i) => i >= 0);

    if (!targets.length) {
      setVfdLine("NO NOTE INTERSECTS PLAYHEAD TO SPLIT.");
      return 0;
    }
    pushEditorUndoSnapshot();
    const additions = [];
    for (const i of targets) {
      const n = state.editorNotes[i];
      const origEnd = n.end_tick;
      n.end_tick = playTick;
      additions.push({
        tick: playTick,
        end_tick: origEnd,
        lane: n.lane,
        force_hopo: false,
        force_strum: false,
        hopo: false,
        _justSplit: true,
      });
    }
    state.editorNotes.push(...additions);
    state.editorNotes.sort((a, b) => a.tick - b.tick || a.lane - b.lane);
    state.editorSelected.clear();
    state.editorNotes.forEach((item, i) => {
      if (item._justSplit) {
        delete item._justSplit;
        state.editorSelected.add(i);
      }
    });
    scheduleEditorDraftSave();
    setVfdLine(`RAZOR SPLIT ${additions.length} NOTE(S) AT PLAYHEAD (${fmtMMSS(tickToSec(playTick))}).`);
    return additions.length;
  }

  function editorTrackSelectForward(clickTick, additive = false) {
    const anchor = maybeSnapTick(clickTick);
    if (!additive) state.editorSelected.clear();
    let count = 0;
    state.editorNotes.forEach((n, i) => {
      if (n.tick >= anchor - 15) {
        state.editorSelected.add(i);
        count += 1;
      }
    });
    setVfdLine(`SELECTED ${count} NOTE(S) FROM ${fmtMMSS(tickToSec(anchor))} FORWARD.`);
  }

  function editorTrimSelectedToPlayhead(edge) {
    if (!state.editorSelected.size) {
      setVfdLine("SELECT NOTE(S) FIRST TO TRIM TO PLAYHEAD.");
      return 0;
    }
    const targetTick = maybeSnapTick(secToTick(getPlaybackPositionSec()));
    const valid = Array.from(state.editorSelected).filter((i) => {
      const n = state.editorNotes[i];
      if (!n) return false;
      if (edge === "start") return targetTick >= 0 && targetTick < n.end_tick - 60;
      return targetTick > n.tick + 60;
    });
    if (!valid.length) {
      setVfdLine(`PLAYHEAD TOO CLOSE/OUTSIDE SELECTED NOTE(S) FOR ${edge.toUpperCase()} TRIM.`);
      return 0;
    }
    pushEditorUndoSnapshot();
    const keep = new Set();
    for (const i of valid) {
      const n = state.editorNotes[i];
      if (edge === "start") n.tick = targetTick;
      else n.end_tick = targetTick;
      n._keepSel = true;
      keep.add(n);
    }
    state.editorNotes.sort((a, b) => a.tick - b.tick || a.lane - b.lane);
    state.editorSelected.clear();
    state.editorNotes.forEach((n, idx) => {
      if (n._keepSel) {
        delete n._keepSel;
        state.editorSelected.add(idx);
      }
    });
    scheduleEditorDraftSave();
    setVfdLine(`TRIMMED ${valid.length} NOTE ${edge.toUpperCase()}(S) TO ${fmtMMSS(tickToSec(targetTick))}.`);
    return valid.length;
  }

  function editorCopySelected() {
    if (!state.editorSelected.size) {
      setVfdLine("SELECT NOTES FIRST (CLICK OR SHIFT+DRAG) TO COPY.");
      return;
    }
    const sel = Array.from(state.editorSelected)
      .map((i) => state.editorNotes[i])
      .filter(Boolean)
      .sort((a, b) => a.tick - b.tick || a.lane - b.lane);
    if (!sel.length) return;
    const minTick = sel[0].tick;
    state.editorClipboard = sel.map((n) => ({
      relTick: n.tick - minTick,
      durTick: Math.max(60, n.end_tick - n.tick),
      lane: n.lane,
      force_hopo: Boolean(n.force_hopo),
      force_strum: Boolean(n.force_strum),
    }));
    setVfdLine(`COPIED ${state.editorClipboard.length} NOTE(S) TO CLIPBOARD — MOVE PLAYHEAD & PRESS CTRL+V TO PASTE.`);
  }

  function editorPasteAtTick(baseTick) {
    if (!state.editorClipboard.length) {
      setVfdLine("CLIPBOARD IS EMPTY — SELECT NOTES AND PRESS CTRL+C FIRST.");
      return;
    }
    const maxLane = getEditorMaxLane();
    const anchorTick = maybeSnapTick(Math.max(0, baseTick));
    pushEditorUndoSnapshot();
    const pasted = state.editorClipboard.map((c) => ({
      tick: anchorTick + c.relTick,
      end_tick: anchorTick + c.relTick + c.durTick,
      lane: Math.max(0, Math.min(maxLane, c.lane)),
      force_hopo: Boolean(c.force_hopo),
      force_strum: Boolean(c.force_strum),
      hopo: Boolean(c.force_hopo),
      _justPasted: true,
    }));
    state.editorNotes.push(...pasted);
    state.editorNotes.sort((a, b) => a.tick - b.tick || a.lane - b.lane);
    state.editorSelected.clear();
    state.editorNotes.forEach((n, idx) => {
      if (n._justPasted) {
        delete n._justPasted;
        state.editorSelected.add(idx);
      }
    });
    scheduleEditorDraftSave();
    setVfdLine(`PASTED ${pasted.length} NOTE(S) AT ${fmtMMSS(tickToSec(anchorTick))}.`);
  }

  function editorDuplicateSelected() {
    if (!state.editorSelected.size) return;
    const sel = Array.from(state.editorSelected)
      .map((i) => state.editorNotes[i])
      .filter(Boolean)
      .sort((a, b) => a.tick - b.tick || a.lane - b.lane);
    if (!sel.length) return;
    const minTick = sel[0].tick;
    const maxEnd = Math.max(...sel.map((n) => n.end_tick));
    const step = Math.max(getEditorTpb(), state.editorSnapTicks || 120);
    const span = Math.max(step, Math.ceil((maxEnd - minTick) / step) * step);
    state.editorClipboard = sel.map((n) => ({
      relTick: n.tick - minTick,
      durTick: Math.max(60, n.end_tick - n.tick),
      lane: n.lane,
      force_hopo: Boolean(n.force_hopo),
      force_strum: Boolean(n.force_strum),
    }));
    editorPasteAtTick(minTick + span);
  }

  function editorNudgeSelected(dTick, dLane) {
    if (!state.editorSelected.size) return;
    const maxLane = getEditorMaxLane();
    pushEditorUndoSnapshot();
    const tagged = new Set();
    for (const idx of state.editorSelected) {
      const n = state.editorNotes[idx];
      if (!n) continue;
      const dur = Math.max(60, n.end_tick - n.tick);
      n.tick = Math.max(0, n.tick + dTick);
      n.end_tick = n.tick + dur;
      n.lane = Math.max(0, Math.min(maxLane, n.lane + dLane));
      n._keepSel = true;
      tagged.add(n);
    }
    state.editorNotes.sort((a, b) => a.tick - b.tick || a.lane - b.lane);
    state.editorSelected.clear();
    state.editorNotes.forEach((n, idx) => {
      if (n._keepSel) {
        delete n._keepSel;
        state.editorSelected.add(idx);
      }
    });
    scheduleEditorDraftSave();
  }

  function editorSelectVisibleOrRegion() {
    const cvs = $("#noteEditorCanvas");
    if (!cvs) return;
    const visibleSec = (cvs.width - ED_GUTTER_W) / state.editorZoomPxPerSec;
    let a = state.editorScrollSec;
    let b = state.editorScrollSec + visibleSec;
    if (state.editorRegStartSec !== null && state.editorRegEndSec !== null) {
      a = Math.min(state.editorRegStartSec, state.editorRegEndSec);
      b = Math.max(state.editorRegStartSec, state.editorRegEndSec);
    }
    state.editorSelected.clear();
    state.editorNotes.forEach((n, idx) => {
      const t = tickToSec(n.tick);
      if (t >= a - 0.01 && t <= b + 0.01) state.editorSelected.add(idx);
    });
  }

  function editorToggleFlag(flag) {
    if (!state.editorSelected.size) return;
    pushEditorUndoSnapshot();
    for (const idx of state.editorSelected) {
      const n = state.editorNotes[idx];
      if (!n) continue;
      if (flag === "hopo") {
        n.force_hopo = !n.force_hopo;
        if (n.force_hopo) n.force_strum = false;
        n.hopo = n.force_hopo;
      } else if (flag === "strum") {
        n.force_strum = !n.force_strum;
        if (n.force_strum) {
          n.force_hopo = false;
          n.hopo = false;
        }
      }
    }
    scheduleEditorDraftSave();
  }

  function editorUndoLocal() {
    if (!state.editorUndoStack.length) return;
    state.editorRedoStack.push(JSON.stringify(state.editorNotes));
    state.editorNotes = JSON.parse(state.editorUndoStack.pop());
    state.editorSelected.clear();
    const stillDirty = state.editorUndoStack.length > 0 || state.editorDraftRestored;
    setEditorDirty(stillDirty, state.editorDraftRestored);
    if (stillDirty) scheduleEditorDraftSave();
    else clearEditorDraft(state.editorLoadedKey);
  }

  function editorRedoLocal() {
    if (!state.editorRedoStack.length) return;
    state.editorUndoStack.push(JSON.stringify(state.editorNotes));
    state.editorNotes = JSON.parse(state.editorRedoStack.pop());
    state.editorSelected.clear();
    setEditorDirty(true, false);
    scheduleEditorDraftSave();
  }

  async function flushUnsavedDraftsForSong(slug, { quiet = false, fallbackCurrent = false } = {}) {
    if (!slug) return false;
    if (state.editorLoadedKey && state.editorLoadedKey.startsWith(`${slug}::`)) {
      saveCurrentEditorDraftNow();
    }

    let drafts = listUnsavedDraftsForSong(slug);
    const isActiveSong = slug === (state.chartSlug || state.selectedSlug);
    if (!drafts.length) {
      if (fallbackCurrent && isActiveSong && state.chartData) {
        drafts = [
          {
            key: getEditorKey(slug, state.previewInst, state.previewDiff),
            slug,
            part: state.previewInst,
            diff: state.previewDiff,
            notes: state.editorNotes,
          },
        ];
      } else {
        return true;
      }
    }

    const cascadeMode = getActiveCascadeMode();
    const queuedKeys = new Set(drafts.map((d) => d.key));
    let lastRes = null;
    const savedLabels = [];
    let totalNotes = 0;

    for (const draft of drafts) {
      const maxLane = getMaxLaneForPartDiff(draft.part, draft.diff);
      const shouldCascade =
        (cascadeMode === "expert" && draft.diff === "expert") ||
        (cascadeMode === "hard" && draft.diff === "hard");
      const payload = {
        part: draft.part,
        difficulty: draft.diff,
        notes: (draft.notes || []).map((n) => {
          const t = Math.max(0, Math.round(n.tick));
          return {
            tick: t,
            end_tick: Math.max(t + 60, Math.round(n.end_tick)),
            lane: Math.max(0, Math.min(maxLane, Math.round(n.lane))),
            force_hopo: Boolean(n.force_hopo),
            force_strum: Boolean(n.force_strum),
          };
        }),
        cascade_difficulties: shouldCascade,
      };
      const res = await apiPost(`/api/chart/${encodeURIComponent(slug)}/edit`, payload);
      lastRes = res;
      totalNotes += payload.notes.length;
      savedLabels.push(`${draft.part.toUpperCase()} ${draft.diff.toUpperCase()}${shouldCascade ? " (+CASCADE)" : ""}`);
      clearEditorDraft(draft.key);
      if (shouldCascade) {
        const lowerDiffs = draft.diff === "expert" ? ["hard", "medium", "easy"] : ["medium", "easy"];
        lowerDiffs.forEach((ld) => {
          const lk = getEditorKey(slug, draft.part, ld);
          if (!queuedKeys.has(lk)) clearEditorDraft(lk);
        });
      }
    }

    if (isActiveSong && lastRes) {
      if (lastRes.chart) {
        state.chartData = lastRes.chart;
        if (lastRes.timing) state.chartData.timing = lastRes.timing;
        const bcnt = typeof lastRes.backups_remaining === "number" ? lastRes.backups_remaining : lastRes.backup_count;
        if (typeof bcnt === "number") state.chartData.backup_count = bcnt;
        if (lastRes.chart_updated) state.chartUpdatedAt = lastRes.chart_updated;
        syncEditorFromChart(true);
      } else {
        setEditorDirty(false, false);
      }
    } else {
      updateDraftIndicators();
    }

    if (!quiet && savedLabels.length) {
      const qaTxt =
        lastRes && lastRes.qa
          ? `QA: ${lastRes.qa.valid ? "PASS" : "FAIL"} (${lastRes.qa.error_count || 0}E/${lastRes.qa.warning_count || 0}W)`
          : "MIDI UPDATED";
      setVfdLine(`SAVED ${savedLabels.length} PART(S) TO notes.mid (${savedLabels.join(", ")}) — ${totalNotes} NOTES · ${qaTxt}.`);
    }
    return true;
  }

  function getDifficultySpacingRule(part, diff, tpb = 480) {
    const isDrums = part === "drums";
    if (isDrums) {
      if (diff === "easy") {
        return { isDrums: true, defaultGap: tpb, laneGaps: [tpb, tpb, tpb, tpb, tpb], tailPad: 0, label: "1/4" };
      }
      if (diff === "medium") {
        const g8 = Math.round(tpb * 0.5);
        const g16 = Math.round(tpb * 0.25);
        return { isDrums: true, defaultGap: g16, laneGaps: [tpb, g16, g8, g16, g16], tailPad: 0, label: "K:1/4 H:1/8" };
      }
      if (diff === "hard") {
        const g8 = Math.round(tpb * 0.5);
        const g16 = Math.round(tpb * 0.25);
        return { isDrums: true, defaultGap: g16, laneGaps: [g8, g16, g16, g16, g16], tailPad: 0, label: "K:1/8" };
      }
      const g16 = Math.round(tpb * 0.25);
      return { isDrums: true, defaultGap: g16, laneGaps: [g16, g16, g16, g16, g16], tailPad: 0, label: "1/16" };
    }
    if (diff === "easy") {
      return { isDrums: false, minGap: tpb, tailPad: Math.round(tpb * 0.25), label: "1/4" };
    }
    if (diff === "medium") {
      return { isDrums: false, minGap: Math.round(tpb * 0.75), tailPad: Math.round((tpb * 75) / 480), label: "3/16" };
    }
    if (diff === "hard") {
      return { isDrums: false, minGap: Math.round(tpb * 0.5), tailPad: Math.round((tpb * 45) / 480), label: "1/8" };
    }
    return { isDrums: false, minGap: Math.round(tpb * 0.25), tailPad: Math.round((tpb * 30) / 480), label: "1/16" };
  }

  function computeTooCloseNotes(notes, part, diff, tpb = 480) {
    const rule = getDifficultySpacingRule(part, diff, tpb);
    const flagged = new Map(); // noteIdx -> "gap" | "tail" | "overlap"
    const pairs = [];
    if (!Array.isArray(notes) || notes.length < 2) {
      return { flagged, pairs, rule };
    }

    const mark = (idx, reason) => {
      const cur = flagged.get(idx);
      if (!cur || (cur === "tail" && reason !== "tail")) flagged.set(idx, reason);
    };

    if (rule.isDrums) {
      const byLane = [[], [], [], [], []];
      for (let i = 0; i < notes.length; i++) {
        const l = Math.max(0, Math.min(4, Math.round(notes[i].lane || 0)));
        byLane[l].push({ idx: i, tick: Math.round(notes[i].tick || 0) });
      }
      for (let l = 0; l < 5; l++) {
        const arr = byLane[l].sort((a, b) => a.tick - b.tick);
        const minG = rule.laneGaps[l] || rule.defaultGap;
        for (let k = 1; k < arr.length; k++) {
          const dt = arr[k].tick - arr[k - 1].tick;
          if (dt < minG) {
            mark(arr[k - 1].idx, "gap");
            mark(arr[k].idx, "gap");
            pairs.push({
              aTick: arr[k - 1].tick,
              bTick: arr[k].tick,
              dt,
              minGap: minG,
              lane: l,
              reason: "gap",
              label: `<${minG >= tpb ? "1/4" : minG >= tpb * 0.5 ? "1/8" : "1/16"}`,
              indices: [arr[k - 1].idx, arr[k].idx],
            });
          }
        }
      }
      pairs.sort((a, b) => a.aTick - b.aTick);
      return { flagged, pairs, rule };
    }

    // Guitar / Bass: group simultaneous chord notes (within 10 ticks) into one hit
    const sorted = notes
      .map((n, i) => ({
        idx: i,
        tick: Math.round(n.tick || 0),
        end: Math.round(n.end_tick || (n.tick || 0) + 110),
        lane: Math.round(n.lane || 0),
      }))
      .sort((a, b) => a.tick - b.tick || a.lane - b.lane);

    const groups = [];
    for (const item of sorted) {
      const last = groups.length ? groups[groups.length - 1] : null;
      if (last && Math.abs(item.tick - last.tick) <= 10) {
        last.items.push(item);
        last.maxEnd = Math.max(last.maxEnd, item.end);
      } else {
        groups.push({ tick: item.tick, maxEnd: item.end, items: [item] });
      }
    }

    const sustainThresh = Math.round(tpb * 0.75);
    for (let g = 1; g < groups.length; g++) {
      const prev = groups[g - 1];
      const cur = groups[g];
      const dt = cur.tick - prev.tick;
      const prevDur = prev.maxEnd - prev.tick;
      if (dt < rule.minGap) {
        prev.items.forEach((it) => mark(it.idx, "gap"));
        cur.items.forEach((it) => mark(it.idx, "gap"));
        pairs.push({
          aTick: prev.tick,
          bTick: cur.tick,
          dt,
          minGap: rule.minGap,
          lane: null,
          reason: "gap",
          label: `<${rule.label}`,
          indices: [...prev.items.map((it) => it.idx), ...cur.items.map((it) => it.idx)],
        });
      } else if (prevDur >= sustainThresh && cur.tick - prev.maxEnd < rule.tailPad) {
        prev.items.forEach((it) => mark(it.idx, "tail"));
        cur.items.forEach((it) => mark(it.idx, "tail"));
        pairs.push({
          aTick: prev.maxEnd,
          bTick: cur.tick,
          dt: cur.tick - prev.maxEnd,
          minGap: rule.tailPad,
          lane: null,
          reason: "tail",
          label: "TAIL",
          indices: [...prev.items.map((it) => it.idx), ...cur.items.map((it) => it.idx)],
        });
      }
    }
    return { flagged, pairs, rule };
  }

  function updateTooCloseBadge(audit) {
    const btnMark = $("#btnEdMarkClose");
    const btnJump = $("#btnEdJumpClose");
    const on = Boolean(state.editorMarkTooClose);
    const count = audit ? audit.pairs.length : 0;
    const ruleLbl = audit ? audit.rule.label : "";
    const key = `${on ? 1 : 0}:${count}:${ruleLbl}`;
    if (key === state._lastCloseBadgeKey) return;
    state._lastCloseBadgeKey = key;

    if (btnMark) btnMark.classList.toggle("active", on);
    if (btnJump) {
      btnJump.classList.toggle("hidden", !on);
      if (on) {
        if (count > 0) {
          btnJump.textContent = `⚠ ${count} CLOSE (<${ruleLbl}) ▶`;
          btnJump.classList.add("has-warn");
          btnJump.classList.remove("ok");
        } else {
          btnJump.textContent = `✓ SPACING OK (${ruleLbl})`;
          btnJump.classList.remove("has-warn");
          btnJump.classList.add("ok");
        }
      }
    }
  }

  function jumpToNextTooCloseNote() {
    if (!state.chartData || !state.editorNotes.length) return;
    const audit = computeTooCloseNotes(state.editorNotes, state.previewInst, state.previewDiff, getEditorTpb());
    updateTooCloseBadge(audit);
    if (!audit.pairs.length) {
      setVfdLine(`SPACING OK ON ${state.previewInst.toUpperCase()} ${state.previewDiff.toUpperCase()} (MIN GAP ${audit.rule.label}).`);
      return;
    }
    let nextPair = audit.pairs.find((p) => p.bTick > state._lastCloseJumpTick);
    if (!nextPair) nextPair = audit.pairs[0];
    state._lastCloseJumpTick = nextPair.bTick;
    const sec = tickToSec(nextPair.aTick);
    state.editorSelected.clear();
    nextPair.indices.forEach((idx) => state.editorSelected.add(idx));
    seekAudioTo(sec);
    const totalSec = getEditorTotalSec();
    const visibleSec = Math.max(1, ((($("#noteEditorCanvas") && $("#noteEditorCanvas").width) || 1120) - ED_GUTTER_W) / state.editorZoomPxPerSec);
    state.editorScrollSec = Math.max(0, Math.min(Math.max(0, totalSec - visibleSec * 0.5), sec - visibleSec * 0.25));
    const sc = $("#edScrollRange");
    if (sc && totalSec > 0) sc.value = String(Math.min(1000, Math.round((state.editorScrollSec / totalSec) * 1000)));
    const desc =
      nextPair.reason === "tail"
        ? `SUSTAIN TAIL TOO CLOSE (${nextPair.dt}t < ${nextPair.minGap}t release pad)`
        : `NOTES TOO CLOSE (${nextPair.dt}t < ${nextPair.minGap}t min for ${state.previewDiff.toUpperCase()})`;
    setVfdLine(`⚠ ${desc} AT ${fmtMMSS(sec)} [${audit.pairs.length} TOTAL].`);
  }

  function getActiveCascadeMode() {
    const sel = $("#edCascadeMode");
    const v = sel ? sel.value : state.editorCascadeMode;
    return v === "expert" || v === "off" ? v : "hard";
  }

  async function saveEditorToMidi(quiet = false) {
    const slug = state.chartSlug || state.selectedSlug;
    if (!slug || !state.chartData) return false;
    const btnEdSaveMidi = $("#btnEdSaveMidi");
    const origTxt = btnEdSaveMidi ? btnEdSaveMidi.textContent : "";
    if (btnEdSaveMidi) {
      btnEdSaveMidi.disabled = true;
      btnEdSaveMidi.textContent = "SAVING...";
    }
    try {
      const notesOk = await flushUnsavedDraftsForSong(slug, { quiet, fallbackCurrent: true });
      if (notesOk && state.editorTimingDirty && (state.chartSlug === slug || state.selectedSlug === slug)) {
        await applySongTimingToServer();
      }
      return notesOk;
    } catch (err) {
      setVfdLine(`SAVE MIDI ERROR: ${err.message}`);
      return false;
    } finally {
      if (btnEdSaveMidi) {
        btnEdSaveMidi.disabled = false;
        btnEdSaveMidi.textContent = origTxt;
      }
    }
  }

  const edCanvas = $("#noteEditorCanvas");
  if (edCanvas) {
    edCanvas.addEventListener("contextmenu", (e) => e.preventDefault());

    edCanvas.addEventListener("mousedown", (e) => {
      if (!state.chartData) return;
      const p = editorCanvasPos(e);
      if (p.x < ED_GUTTER_W) return;

      const topH = getEditorTopH();
      // Clicking a marker flag on the ruler opens the marker edit/rename/delete modal
      if (p.y < ED_RULER_H) {
        const hitMk = state.editorMarkers.find((mk) => {
          const mx = ED_GUTTER_W + (mk.sec - state.editorScrollSec) * state.editorZoomPxPerSec;
          return p.x >= mx - 3 && p.x <= mx + 46;
        });
        if (hitMk && e.button === 0) {
          openMarkerModal(hitMk);
          return;
        }
      }
      // Clicking or scrubbing on top ruler OR waveform strip seeks playback
      if (p.y < topH) {
        const t = Math.max(0, state.editorScrollSec + (p.x - ED_GUTTER_W) / state.editorZoomPxPerSec);
        seekToSeconds(t, state.isPlaying);
        state.editorDrag = { mode: "scrub" };
        return;
      }

      const hit = hitTestEditorNote(p.x, p.y, p.W, p.H);
      if (e.button === 2) {
        // Right-click deletes hovered note
        if (hit) {
          pushEditorUndoSnapshot();
          state.editorNotes.splice(hit.idx, 1);
          state.editorSelected.clear();
          scheduleEditorDraftSave();
        }
        return;
      }
      if (e.button !== 0) return;

      const clickSec = Math.max(0, state.editorScrollSec + (p.x - ED_GUTTER_W) / state.editorZoomPxPerSec);
      const clickTick = secToTick(clickSec);
      const laneH = (p.H - topH) / 5;
      const maxLane = getEditorMaxLane();
      const clickLane = Math.max(0, Math.min(maxLane, Math.floor((p.y - topH) / laneH)));

      // Track Select Forward tool: select every note from clicked point onward
      if (state.editorTool === "track_fwd") {
        editorTrackSelectForward(clickTick, e.shiftKey);
        return;
      }

      // Blade / Razor tool: click any sustain note to split cleanly at (snapped) tick
      if (state.editorTool === "blade") {
        if (hit) {
          const splitTick = maybeSnapTick(clickTick);
          if (!editorSplitNoteAt(hit.idx, splitTick)) {
            setVfdLine("CLICK INSIDE A LONGER NOTE TO RAZOR-SPLIT IT.");
          }
        }
        return;
      }

      if (hit) {
        if (e.shiftKey) {
          if (state.editorSelected.has(hit.idx)) state.editorSelected.delete(hit.idx);
          else state.editorSelected.add(hit.idx);
          return;
        }
        if (!state.editorSelected.has(hit.idx)) {
          state.editorSelected.clear();
          state.editorSelected.add(hit.idx);
        }
        const snapBase = new Map();
        for (const idx of state.editorSelected) {
          const n = state.editorNotes[idx];
          if (n) snapBase.set(idx, { tick: n.tick, end_tick: n.end_tick, lane: n.lane });
        }
        state.editorDrag = {
          mode: hit.isHandle ? "resize" : "move",
          targetIdx: hit.idx,
          startTick: clickTick,
          startLane: clickLane,
          origMap: snapBase,
          pushedUndo: false,
        };
      } else if (state.editorTool === "select" || e.shiftKey || e.altKey) {
        // Marquee box-select without adding notes
        if (!e.shiftKey) state.editorSelected.clear();
        state.editorMarquee = { x0: p.x, y0: p.y, x1: p.x, y1: p.y, additive: e.shiftKey };
        state.editorDrag = { mode: "marquee" };
      } else {
        // Left-click empty cell in DRAW mode -> add new note at snapped tick & lane
        const newTick = maybeSnapTick(clickTick);
        const durTicks = Math.max(60, state.editorSnapTicks || 120);
        pushEditorUndoSnapshot();
        state.editorNotes.push({
          tick: newTick,
          end_tick: newTick + durTicks,
          lane: clickLane,
          force_hopo: false,
          force_strum: false,
          hopo: false,
        });
        state.editorNotes.sort((a, b) => a.tick - b.tick || a.lane - b.lane);
        const addedIdx = state.editorNotes.findIndex((n) => n.tick === newTick && n.lane === clickLane);
        state.editorSelected.clear();
        if (addedIdx >= 0) state.editorSelected.add(addedIdx);
        scheduleEditorDraftSave();
      }
    });

    edCanvas.addEventListener("mousemove", (e) => {
      if (state.editorDrag || !state.chartData) return;
      const p = editorCanvasPos(e);
      if (p.y < getEditorTopH()) {
        edCanvas.style.cursor = "pointer";
        return;
      }
      if (state.editorTool === "track_fwd") {
        edCanvas.style.cursor = "e-resize";
        return;
      }
      const hit = hitTestEditorNote(p.x, p.y, p.W, p.H);
      if (state.editorTool === "blade") {
        edCanvas.style.cursor = hit ? "col-resize" : "crosshair";
      } else if (hit) {
        edCanvas.style.cursor = hit.isHandle ? "ew-resize" : "grab";
      } else {
        edCanvas.style.cursor = state.editorTool === "select" ? "default" : "crosshair";
      }
    });

    edCanvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      if (e.ctrlKey) {
        const nextZoom = Math.max(60, Math.min(420, state.editorZoomPxPerSec + (e.deltaY < 0 ? 20 : -20)));
        state.editorZoomPxPerSec = nextZoom;
        if ($("#edZoomRange")) $("#edZoomRange").value = String(Math.round(nextZoom));
      } else {
        const deltaSec = ((e.deltaY || e.deltaX) > 0 ? 1 : -1) * (180 / state.editorZoomPxPerSec);
        const total = getEditorTotalSec();
        state.editorScrollSec = Math.max(0, Math.min(total, state.editorScrollSec + deltaSec));
        if ($("#edScrollRange")) $("#edScrollRange").value = String(Math.min(1000, Math.round((state.editorScrollSec / total) * 1000)));
      }
    }, { passive: false });
  }

  window.addEventListener("mousemove", (e) => {
    const drag = state.editorDrag;
    if (!drag || !edCanvas) return;
    const p = editorCanvasPos(e);

    if (drag.mode === "scrub") {
      const t = Math.max(0, state.editorScrollSec + (p.x - ED_GUTTER_W) / state.editorZoomPxPerSec);
      seekToSeconds(t, state.isPlaying);
      return;
    }

    if (drag.mode === "marquee" && state.editorMarquee) {
      state.editorMarquee.x1 = p.x;
      state.editorMarquee.y1 = p.y;
      return;
    }

    const topH = getEditorTopH();
    const curSec = Math.max(0, state.editorScrollSec + (p.x - ED_GUTTER_W) / state.editorZoomPxPerSec);
    const curTick = secToTick(curSec);
    const laneH = (p.H - topH) / 5;
    const maxLane = getEditorMaxLane();
    const curLane = Math.max(0, Math.min(maxLane, Math.floor((p.y - topH) / laneH)));

    if (!drag.pushedUndo) {
      pushEditorUndoSnapshot();
      drag.pushedUndo = true;
    }

    if (drag.mode === "resize") {
      const anchorOrig = drag.origMap.get(drag.targetIdx);
      if (anchorOrig) {
        const snappedEnd = Math.max(anchorOrig.tick + 60, maybeSnapTick(curTick));
        const dEnd = snappedEnd - anchorOrig.end_tick;
        for (const [idx, orig] of drag.origMap.entries()) {
          const n = state.editorNotes[idx];
          if (!n) continue;
          n.end_tick = Math.max(orig.tick + 60, orig.end_tick + dEnd);
        }
      }
    } else if (drag.mode === "move") {
      const dTick = maybeSnapTick(curTick) - maybeSnapTick(drag.startTick);
      const dLane = curLane - drag.startLane;
      for (const [idx, orig] of drag.origMap.entries()) {
        const n = state.editorNotes[idx];
        if (!n) continue;
        const dur = Math.max(60, orig.end_tick - orig.tick);
        const nextTick = Math.max(0, orig.tick + dTick);
        n.tick = nextTick;
        n.end_tick = nextTick + dur;
        n.lane = Math.max(0, Math.min(maxLane, orig.lane + dLane));
      }
    }
  });

  window.addEventListener("mouseup", () => {
    const drag = state.editorDrag;
    if (!drag) return;
    if (drag.mode === "marquee" && state.editorMarquee && edCanvas) {
      const m = state.editorMarquee;
      const xMin = Math.min(m.x0, m.x1);
      const xMax = Math.max(m.x0, m.x1);
      const yMin = Math.min(m.y0, m.y1);
      const yMax = Math.max(m.y0, m.y1);
      if (xMax - xMin >= 4 || yMax - yMin >= 4) {
        if (!m.additive) state.editorSelected.clear();
        for (let i = 0; i < state.editorNotes.length; i++) {
          const r = getNoteVisualRect(state.editorNotes[i], edCanvas.width, edCanvas.height);
          if (r.x + r.w >= xMin && r.x <= xMax && r.y + r.h >= yMin && r.y <= yMax) {
            state.editorSelected.add(i);
          }
        }
      }
      state.editorMarquee = null;
      state.editorDrag = null;
      return;
    }

    const wasEdit = drag.mode === "move" || drag.mode === "resize";
    const selNotes = wasEdit ? Array.from(state.editorSelected).map((i) => state.editorNotes[i]).filter(Boolean) : [];
    selNotes.forEach((n) => { n._keepSel = true; });
    state.editorDrag = null;
    if (wasEdit) {
      state.editorNotes.sort((a, b) => a.tick - b.tick || a.lane - b.lane);
      state.editorSelected.clear();
      state.editorNotes.forEach((n, idx) => {
        if (n._keepSel) {
          delete n._keepSel;
          state.editorSelected.add(idx);
        }
      });
      if (drag.pushedUndo) scheduleEditorDraftSave();
    }
  });

  // Warn on page close/reload if any unsaved editor draft exists, and flush synchronously to localStorage
  window.addEventListener("beforeunload", (e) => {
    saveCurrentEditorDraftNow();
    if (hasAnyUnsavedEditorDrafts()) {
      e.preventDefault();
      e.returnValue = "You have unsaved note edits (a local draft is auto-saved, but notes.mid has not been updated yet).";
    }
  });

  // Editor toolbar bindings
  $$(".ed-tool-btn").forEach((btn) => {
    btn.addEventListener("click", () => setEditorTool(btn.dataset.tool));
  });
  const edKeymapSel = $("#edKeymapSel");
  if (edKeymapSel) {
    edKeymapSel.addEventListener("change", () => applyEditorKeymap(edKeymapSel.value, true));
  }
  const btnEdSnap = $("#btnEdSnap");
  if (btnEdSnap) {
    btnEdSnap.addEventListener("click", () => setEditorSnapEnabled(!state.editorSnapEnabled));
  }
  const btnEdShortcuts = $("#btnEdShortcuts");
  if (btnEdShortcuts) {
    btnEdShortcuts.addEventListener("click", () => {
      renderShortcutsModal();
      const m = $("#shortcutsModal");
      if (m) m.classList.remove("hidden");
    });
  }
  if ($("#btnCloseShortcuts")) $("#btnCloseShortcuts").addEventListener("click", () => $("#shortcutsModal").classList.add("hidden"));
  if ($("#shortcutsModal")) $("#shortcutsModal").addEventListener("click", (e) => { if (e.target === $("#shortcutsModal")) $("#shortcutsModal").classList.add("hidden"); });
  if ($("#btnScPresetDavinci")) $("#btnScPresetDavinci").addEventListener("click", () => applyEditorKeymap("davinci", true));
  if ($("#btnScPresetPremiere")) $("#btnScPresetPremiere").addEventListener("click", () => applyEditorKeymap("premiere", true));

  // Marker modal bindings
  if ($("#btnCloseMarkerModal")) $("#btnCloseMarkerModal").addEventListener("click", () => $("#markerModal").classList.add("hidden"));
  if ($("#markerModal")) $("#markerModal").addEventListener("click", (e) => { if (e.target === $("#markerModal")) $("#markerModal").classList.add("hidden"); });
  $$("#markerColorRow .mk-swatch").forEach((sw) => {
    sw.addEventListener("click", () => {
      state._editingMarkerColor = sw.dataset.color || "#4da3ff";
      $$("#markerColorRow .mk-swatch").forEach((el) => el.classList.toggle("active", el === sw));
    });
  });
  if ($("#btnSaveMarker")) {
    $("#btnSaveMarker").addEventListener("click", () => {
      const mk = state.editorMarkers.find((m) => m.id === state._editingMarkerId);
      if (mk) {
        const inp = $("#markerLabelInput");
        mk.label = (inp && inp.value.trim()) || mk.label || "Marker";
        mk.color = state._editingMarkerColor || mk.color;
        persistEditorMarkers();
      }
      $("#markerModal").classList.add("hidden");
    });
  }
  if ($("#btnDeleteMarker")) {
    $("#btnDeleteMarker").addEventListener("click", () => {
      state.editorMarkers = state.editorMarkers.filter((m) => m.id !== state._editingMarkerId);
      persistEditorMarkers();
      $("#markerModal").classList.add("hidden");
    });
  }
  if ($("#btnJumpMarker")) {
    $("#btnJumpMarker").addEventListener("click", () => {
      const mk = state.editorMarkers.find((m) => m.id === state._editingMarkerId);
      if (mk) seekToSeconds(mk.sec, state.isPlaying);
      $("#markerModal").classList.add("hidden");
    });
  }

  // LAN Sync / Update Other PC modal bindings
  async function refreshLanSyncModal() {
    const banner = $("#lanSyncStatusBanner");
    const urlInput = $("#lanSyncUrlInput");
    const fb = $("#lanSyncFeedback");
    if (banner) {
      banner.textContent = "CHECKING LAN UPDATE STATUS...";
      banner.classList.remove("online", "local");
    }
    try {
      const info = await apiGet("/api/lan_update/info");
      const urls = Array.isArray(info.lan_urls) ? info.lan_urls : [];
      const primaryUrl = urls[0] || `http://127.0.0.1:${info.port || 7860}`;
      if (urlInput) urlInput.value = primaryUrl;
      if ($("#lanVerHash")) $("#lanVerHash").textContent = info.version_hash || "—";
      if ($("#lanFileCount")) $("#lanFileCount").textContent = String(info.file_count ?? "—");
      if ($("#lanZipSize")) $("#lanZipSize").textContent = `${((Number(info.zip_bytes) || 0) / 1024).toFixed(0)} KB`;
      if ($("#lanBindState")) $("#lanBindState").textContent = info.lan_enabled ? `0.0.0.0:${info.port} (LAN)` : `127.0.0.1:${info.port} (LOCAL)`;
      if (banner) {
        if (info.lan_enabled) {
          banner.textContent = `\u25CF LAN SHARING ACTIVE — SECOND PC CAN UPDATE FROM ${primaryUrl}`;
          banner.classList.add("online");
        } else {
          banner.textContent = `\u25CB LOCAL-ONLY MODE — RUN Share_LAN_Update.bat ON THIS PC TO ENABLE WIFI UPDATES (PREVIEW URL: ${primaryUrl})`;
          banner.classList.add("local");
        }
      }
      if (fb) fb.textContent = `Updated ${new Date().toLocaleTimeString()}`;
    } catch (err) {
      if (banner) {
        banner.textContent = `ERROR: ${err.message}`;
        banner.classList.add("local");
      }
    }
  }
  // GitHub Update bindings (KF1A07/GHWT_Factory)
  async function checkGitHubUpdateUI() {
    const stEl = $("#ghUpdateStatus");
    const metaEl = $("#ghUpdateMeta");
    const btnApply = $("#btnApplyGhUpdate");
    if (stEl) stEl.textContent = "CHECKING GITHUB (KF1A07/GHWT_Factory @ main)...";
    try {
      const info = await apiGet("/api/github_update/check");
      if (!info.ok) throw new Error(info.error || "GitHub check failed");
      const localLbl = info.local_short_sha || "untracked";
      const remoteLbl = info.remote_short_sha || "?";
      if (info.up_to_date) {
        if (stEl) stEl.textContent = `\u2713 UP TO DATE WITH GITHUB (${info.repo}@${info.branch} #${remoteLbl})`;
        if (btnApply) btnApply.textContent = "\u2B07 RE-APPLY GITHUB";
      } else {
        if (stEl) stEl.textContent = `\u2B07 UPDATE AVAILABLE: local #${localLbl} \u2192 latest #${remoteLbl}`;
        if (btnApply) btnApply.textContent = "\u2B07 UPDATE FROM GITHUB";
      }
      if (metaEl) {
        const msg = info.remote_message ? `Latest commit: "${info.remote_message}"` : "Ready to pull latest code.";
        metaEl.textContent = `${msg} (${info.remote_date || ""})`;
      }
    } catch (err) {
      if (stEl) stEl.textContent = `GITHUB CHECK ERROR: ${err.message}`;
    }
  }

  async function applyGitHubUpdateUI() {
    const stEl = $("#ghUpdateStatus");
    const btnApply = $("#btnApplyGhUpdate");
    const origTxt = btnApply ? btnApply.textContent : "";
    if (btnApply) { btnApply.disabled = true; btnApply.textContent = "UPDATING..."; }
    if (stEl) stEl.textContent = "DOWNLOADING & APPLYING LATEST CODE FROM GITHUB (SONGS & .CACHE PRESERVED)...";
    try {
      const res = await apiPost("/api/github_update/apply", { force: false });
      if (!res.ok) throw new Error(res.error || "GitHub update failed");
      if (res.already_up_to_date) {
        if (stEl) stEl.textContent = `\u2713 ALREADY UP TO DATE (#${res.remote_short_sha}).`;
        setVfdLine(`GITHUB UPDATE: ALREADY UP TO DATE (#${res.remote_short_sha}).`);
      } else {
        const nUp = (res.updated_files || []).length;
        const nAdd = (res.added_files || []).length;
        if (stEl) {
          stEl.textContent = `\u2713 UPDATED TO #${res.remote_short_sha} (${nUp} updated, ${nAdd} added) — RESTART GHWT_FACTORY TO RELOAD!`;
        }
        setVfdLine(`GITHUB UPDATE APPLIED (#${res.remote_short_sha}: ${nUp} updated, ${nAdd} added). RESTART APP!`);
      }
    } catch (err) {
      if (stEl) stEl.textContent = `GITHUB UPDATE ERROR: ${err.message}`;
      setVfdLine(`GITHUB UPDATE ERROR: ${err.message}`);
    } finally {
      if (btnApply) { btnApply.disabled = false; btnApply.textContent = origTxt; }
    }
  }

  if ($("#btnCheckGhUpdate")) $("#btnCheckGhUpdate").addEventListener("click", checkGitHubUpdateUI);
  if ($("#btnApplyGhUpdate")) $("#btnApplyGhUpdate").addEventListener("click", applyGitHubUpdateUI);

  if ($("#btnLanSync")) {
    $("#btnLanSync").addEventListener("click", () => {
      $("#lanSyncModal").classList.remove("hidden");
      refreshLanSyncModal();
      checkGitHubUpdateUI();
    });
  }
  if ($("#btnCloseLanSync")) $("#btnCloseLanSync").addEventListener("click", () => $("#lanSyncModal").classList.add("hidden"));
  if ($("#lanSyncModal")) $("#lanSyncModal").addEventListener("click", (e) => { if (e.target === $("#lanSyncModal")) $("#lanSyncModal").classList.add("hidden"); });
  if ($("#btnRefreshLanInfo")) $("#btnRefreshLanInfo").addEventListener("click", refreshLanSyncModal);
  if ($("#btnCopyLanUrl")) {
    $("#btnCopyLanUrl").addEventListener("click", async () => {
      const inp = $("#lanSyncUrlInput");
      const val = inp ? inp.value : "";
      const fb = $("#lanSyncFeedback");
      try {
        await navigator.clipboard.writeText(val);
        if (fb) fb.textContent = "COPIED URL!";
      } catch (_) {
        if (inp) { inp.select(); document.execCommand("copy"); }
        if (fb) fb.textContent = "COPIED URL!";
      }
    });
  }

  // ==================== PRIVATE IDEAS & FEEDBACK PAD ====================
  function getActiveTabLabel() {
    const activeTabBtn = $(".hw-tab.active");
    if (!activeTabBtn) return "";
    return (activeTabBtn.textContent || activeTabBtn.dataset.tab || "").trim().slice(0, 40);
  }

  function refreshIdeaContextChip() {
    const chip = $("#ideaCtxChip");
    if (!chip) return;
    const slug = state.selectedSlug || "";
    const tabLbl = getActiveTabLabel();
    const curSec = typeof getPlaybackPositionSec === "function" ? getPlaybackPositionSec() : 0;
    if (!slug) {
      chip.textContent = tabLbl ? `ATTACH CONTEXT: ${tabLbl}` : "ATTACH CURRENT TAB";
      return;
    }
    const timePart = curSec > 0.2 ? ` · ${fmtMMSS(curSec)}` : "";
    chip.textContent = `ATTACH: ${slug}${timePart}${tabLbl ? ` · ${tabLbl}` : ""}`;
  }

  function setIdeasFeedback(msg, isErr = false) {
    const el = $("#ideaFormFeedback");
    if (!el) return;
    el.textContent = msg || "";
    el.classList.toggle("err", Boolean(isErr));
  }

  function setIdeasSetupFeedback(msg, isErr = false) {
    const el = $("#ideasSetupFeedback");
    if (!el) return;
    el.textContent = msg || "";
    el.style.color = isErr ? "#ff6b78" : "var(--accent-bright)";
  }

  function formatShortDate(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso).slice(0, 16);
    return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  }

  function updateIdeasHeaderBadges() {
    const sync = state.ideasSync || {};
    const items = Array.isArray(state.ideasItems) ? state.ideasItems : [];
    const openItems = items.filter((it) => it.remote_state !== "closed");
    const doneItems = items.filter((it) => it.remote_state === "closed");
    const pendingItems = items.filter((it) => it.sync_state === "pending_push" || it.sync_state === "error");
    const localOnlyItems = items.filter((it) => it.sync_state === "local_only" && !it.remote_number);

    const led = $("#ideasLed");
    if (led) {
      led.classList.toggle("active", Boolean(sync.enabled));
    }
    const badge = $("#ideasBadge");
    if (badge) {
      if (openItems.length > 0) {
        badge.textContent = String(openItems.length);
        badge.classList.remove("hidden");
      } else {
        badge.classList.add("hidden");
      }
    }
    const pill = $("#ideasSyncPill");
    if (pill) {
      if (sync.enabled) {
        pill.textContent = pendingItems.length > 0 ? `SYNCED · ${pendingItems.length} PENDING` : "PRIVATE SYNC ON";
        pill.classList.add("ok");
      } else {
        pill.textContent = "LOCAL ONLY";
        pill.classList.remove("ok");
      }
    }
    const addBtn = $("#btnAddIdea");
    if (addBtn) {
      addBtn.textContent = sync.enabled ? "+ SAVE & SYNC" : "+ SAVE LOCALLY";
    }
    const authorInp = $("#ideaAuthorInput");
    if (authorInp && !authorInp.value && sync.author_name) {
      authorInp.value = sync.author_name;
    }
    if ($("#ideasOpenCnt")) $("#ideasOpenCnt").textContent = String(openItems.length);
    if ($("#ideasDoneCnt")) $("#ideasDoneCnt").textContent = String(doneItems.length);
    if ($("#ideasAllCnt")) $("#ideasAllCnt").textContent = String(items.length);

    const pushLocalBtn = $("#btnPushLocalIdeas");
    if (pushLocalBtn) {
      if (sync.enabled && localOnlyItems.length > 0) {
        pushLocalBtn.textContent = `\u2B06 PUSH ${localOnlyItems.length} LOCAL DRAFT${localOnlyItems.length === 1 ? "" : "S"}`;
        pushLocalBtn.classList.remove("hidden");
      } else {
        pushLocalBtn.classList.add("hidden");
      }
    }

    const lastSyncLbl = $("#ideasLastSyncLbl");
    if (lastSyncLbl) {
      if (sync.enabled) {
        const when = sync.last_sync_at ? formatShortDate(sync.last_sync_at) : "never";
        lastSyncLbl.textContent = `${sync.repo} · Synced ${when}`;
      } else {
        lastSyncLbl.textContent = "LOCAL SCRATCHPAD (NOT LINKED)";
      }
    }

    const setupState = $("#ideasSetupStateLbl");
    if (setupState) {
      if (sync.enabled) {
        setupState.textContent = `LINKED: ${sync.repo} (${sync.token_masked || "PAT"})`;
      } else {
        setupState.textContent = "NOT LINKED";
      }
    }
    const disBtn = $("#btnDisconnectIdeas");
    if (disBtn) disBtn.classList.toggle("hidden", !sync.enabled);
    const pairBox = $("#ideasPairGenBox");
    if (pairBox) pairBox.classList.toggle("hidden", !sync.enabled);
    const ownerRepo = $("#ideaOwnerRepoInput");
    if (ownerRepo && !ownerRepo.value && sync.repo) ownerRepo.value = sync.repo;
    const ownerName = $("#ideaOwnerNameInput");
    if (ownerName && sync.role === "owner" && sync.author_name) ownerName.value = sync.author_name;
  }

  function renderIdeasList() {
    updateIdeasHeaderBadges();
    const listEl = $("#ideasList");
    if (!listEl) return;

    const all = Array.isArray(state.ideasItems) ? state.ideasItems : [];
    const filt = state.ideasFilter || "open";
    const shown = all.filter((it) => {
      if (filt === "open") return it.remote_state !== "closed";
      if (filt === "done") return it.remote_state === "closed";
      return true;
    });

    if (!shown.length) {
      const msg = filt === "done"
        ? "No completed ideas yet."
        : "No open ideas yet. Jot down an idea above and hit Ctrl+Enter!";
      listEl.innerHTML = `<div class="ideas-empty micro-mono">${escapeHtml(msg)}</div>`;
      return;
    }

    listEl.innerHTML = shown.map((it) => {
      const isClosed = it.remote_state === "closed";
      const cat = String(it.category || "feature").toLowerCase();
      const prio = String(it.priority || "normal").toLowerCase();
      const numTag = it.remote_number ? `#${Number(it.remote_number)}` : "LOCAL";
      let syncTag = "";
      if (it.sync_state === "pending_push") syncTag = `<span class="idea-pill sync-pending">PENDING SYNC</span>`;
      else if (it.sync_state === "error") syncTag = `<span class="idea-pill cat-bug" title="${escapeHtml(it.last_error || "")}">SYNC ERROR</span>`;
      else if (isClosed) syncTag = `<span class="idea-pill sync-done">DONE</span>`;

      const ctxParts = [];
      if (it.song_slug) ctxParts.push(it.song_slug);
      if (it.time_sec !== null && it.time_sec !== undefined) ctxParts.push(fmtMMSS(it.time_sec));
      if (it.active_tab) ctxParts.push(it.active_tab);
      const ctxHtml = ctxParts.length
        ? `<button type="button" class="idea-ctx-link" data-jump-slug="${escapeHtml(it.song_slug || "")}" data-jump-sec="${it.time_sec !== null && it.time_sec !== undefined ? Number(it.time_sec) : ""}" title="Jump to this song &amp; timestamp">&#127925; ${escapeHtml(ctxParts.join(" · "))}</button>`
        : "";

      const comments = Array.isArray(it.comments) ? it.comments : [];
      const commentsHtml = comments.length
        ? `<div class="idea-comments">${comments.map((c) => (
            `<div class="idea-comment-row"><strong>${escapeHtml(c.author || "User")}:</strong> ${escapeHtml(c.body || "")} <span class="micro-mono badge-dim">(${escapeHtml(formatShortDate(c.created_at))})</span></div>`
          )).join("")}</div>`
        : "";

      const ghLinkHtml = (it.remote_url && String(it.remote_url).startsWith("https://github.com/"))
        ? `<a class="row-mini-btn" href="${escapeHtml(it.remote_url)}" target="_blank" rel="noopener noreferrer" style="text-decoration:none;">&#8599; GITHUB</a>`
        : "";
      const delHtml = !it.remote_number
        ? `<button type="button" class="row-mini-btn" data-idea-del="${escapeHtml(it.local_id)}">&#128465; DELETE</button>`
        : "";

      return `
        <div class="idea-card ${isClosed ? "is-closed" : ""} ${prio === "high" ? "is-high" : ""}" data-idea-id="${escapeHtml(it.local_id)}">
          <div class="idea-card-head">
            <div class="idea-badges">
              <span class="idea-pill">${escapeHtml(numTag)}</span>
              <span class="idea-pill cat-${escapeHtml(cat)}">${escapeHtml(cat)}</span>
              ${prio === "high" ? `<span class="idea-pill prio-high">HIGH</span>` : ""}
              ${syncTag}
            </div>
            <span class="micro-mono badge-dim">${escapeHtml(it.author || "Local")} · ${escapeHtml(formatShortDate(it.updated_at || it.created_at))}</span>
          </div>
          <div class="idea-title">${escapeHtml(it.title || "")}</div>
          ${it.body ? `<div class="idea-body-txt">${escapeHtml(it.body)}</div>` : ""}
          ${ctxHtml}
          ${commentsHtml}
          <div class="idea-card-actions">
            <button type="button" class="row-mini-btn" data-idea-toggle-reply="${escapeHtml(it.local_id)}">&#128172; REPLY</button>
            <button type="button" class="row-mini-btn" data-idea-status="${escapeHtml(it.local_id)}" data-next-closed="${isClosed ? "0" : "1"}">${isClosed ? "&#8634; REOPEN" : "&#10003; MARK DONE"}</button>
            ${ghLinkHtml}
            ${delHtml}
          </div>
          <div class="idea-reply-row hidden" id="replyRow_${escapeHtml(it.local_id)}">
            <input type="text" class="crt-inline-input" maxlength="2000" placeholder="Write a quick reply..." data-reply-input="${escapeHtml(it.local_id)}" />
            <button type="button" class="hw-btn mini-btn action-run" data-idea-send-reply="${escapeHtml(it.local_id)}">SEND</button>
          </div>
        </div>
      `;
    }).join("");
  }

  async function loadIdeasLocal(silent = false) {
    try {
      const res = await apiGet("/api/ideas");
      state.ideasItems = Array.isArray(res.items) ? res.items : [];
      state.ideasSync = res.sync || null;
      renderIdeasList();
    } catch (err) {
      if (!silent) setIdeasFeedback(`Load error: ${err.message}`, true);
    }
  }

  async function syncIdeasNow(pushLocalOnly = false) {
    if (state.ideasSyncing) return;
    const btn = $("#btnIdeasSyncNow");
    state.ideasSyncing = true;
    if (btn) { btn.disabled = true; btn.textContent = "SYNCING..."; }
    setIdeasFeedback(pushLocalOnly ? "Uploading local drafts & syncing..." : "Syncing with private GitHub repo...");
    try {
      const res = await apiPost("/api/ideas/sync", { push_local_only: Boolean(pushLocalOnly) });
      state.ideasItems = Array.isArray(res.items) ? res.items : state.ideasItems;
      state.ideasSync = res.sync || state.ideasSync;
      renderIdeasList();
      const pushed = Number(res.pushed || 0);
      const pulled = Number(res.pulled || 0);
      setIdeasFeedback(`\u2713 Synced (${pulled} total, ${pushed} pushed). Digest saved to .ideas_inbox.md.`);
    } catch (err) {
      setIdeasFeedback(`Sync error: ${err.message}`, true);
      await loadIdeasLocal(true);
    } finally {
      state.ideasSyncing = false;
      if (btn) { btn.disabled = false; btn.textContent = "\u21BB SYNC"; }
    }
  }

  async function openIdeasModal() {
    const modal = $("#ideasModal");
    if (!modal) return;
    modal.classList.remove("hidden");
    refreshIdeaContextChip();
    setIdeasFeedback("");
    setIdeasSetupFeedback("");
    await loadIdeasLocal(true);
    const titleEl = $("#ideaTitleInput");
    if (titleEl) titleEl.focus();
    if (state.ideasSync && state.ideasSync.enabled) {
      syncIdeasNow(false);
    }
  }

  async function submitNewIdea() {
    const titleEl = $("#ideaTitleInput");
    const bodyEl = $("#ideaBodyInput");
    const catEl = $("#ideaCategorySel");
    const prioEl = $("#ideaPrioritySel");
    const authorEl = $("#ideaAuthorInput");
    const attachCtx = $("#ideaAttachCtx") ? $("#ideaAttachCtx").checked : false;
    const btn = $("#btnAddIdea");

    const title = titleEl ? titleEl.value.trim() : "";
    const body = bodyEl ? bodyEl.value.trim() : "";
    if (!title && !body) {
      setIdeasFeedback("Type a short idea or note first.", true);
      if (titleEl) titleEl.focus();
      return;
    }

    const curSec = typeof getPlaybackPositionSec === "function" ? getPlaybackPositionSec() : 0;
    const payload = {
      title,
      body,
      category: catEl ? catEl.value : "feature",
      priority: prioEl ? prioEl.value : "normal",
      author: authorEl ? authorEl.value.trim() : "",
      song_slug: attachCtx ? (state.selectedSlug || "") : "",
      active_tab: attachCtx ? getActiveTabLabel() : "",
      time_sec: (attachCtx && state.selectedSlug && curSec > 0.2) ? Math.round(curSec * 10) / 10 : null,
      auto_sync: true,
    };

    if (btn) btn.disabled = true;
    setIdeasFeedback("Saving idea...");
    try {
      const res = await apiPost("/api/ideas", payload);
      state.ideasItems = Array.isArray(res.items) ? res.items : state.ideasItems;
      state.ideasSync = res.sync || state.ideasSync;
      if (titleEl) titleEl.value = "";
      if (bodyEl) bodyEl.value = "";
      state.ideasFilter = "open";
      $$("[data-ideas-filter]").forEach((b) => b.classList.toggle("active", b.dataset.ideasFilter === "open"));
      renderIdeasList();
      if (res.synced) {
        setIdeasFeedback("\u2713 Saved & synced to private repo!");
        setVfdLine("IDEAS: Saved & synced note privately.");
      } else if (res.sync_error) {
        setIdeasFeedback(`Saved locally (will auto-sync when online): ${res.sync_error}`, true);
      } else {
        setIdeasFeedback("\u2713 Saved locally! Link Sync Setup anytime to share.");
      }
      if (titleEl) titleEl.focus();
    } catch (err) {
      setIdeasFeedback(`Save failed: ${err.message}`, true);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function switchIdeasSetupTab(which) {
    const isOwner = which === "owner";
    if ($("#btnIdeasTabFriend")) $("#btnIdeasTabFriend").classList.toggle("active", !isOwner);
    if ($("#btnIdeasTabOwner")) $("#btnIdeasTabOwner").classList.toggle("active", isOwner);
    if ($("#ideasSetupFriend")) $("#ideasSetupFriend").classList.toggle("hidden", isOwner);
    if ($("#ideasSetupOwner")) $("#ideasSetupOwner").classList.toggle("hidden", !isOwner);
  }

  if ($("#btnOpenIdeas")) $("#btnOpenIdeas").addEventListener("click", openIdeasModal);
  if ($("#btnCloseIdeas")) $("#btnCloseIdeas").addEventListener("click", () => $("#ideasModal").classList.add("hidden"));
  if ($("#ideasModal")) {
    $("#ideasModal").addEventListener("click", (e) => {
      if (e.target === $("#ideasModal")) $("#ideasModal").classList.add("hidden");
    });
  }
  if ($("#btnIdeasToggleSetup")) {
    $("#btnIdeasToggleSetup").addEventListener("click", () => {
      const dr = $("#ideasSetupDrawer");
      if (dr) dr.classList.toggle("hidden");
    });
  }
  if ($("#btnIdeasSyncNow")) $("#btnIdeasSyncNow").addEventListener("click", () => syncIdeasNow(false));
  if ($("#btnPushLocalIdeas")) $("#btnPushLocalIdeas").addEventListener("click", () => syncIdeasNow(true));
  if ($("#btnAddIdea")) $("#btnAddIdea").addEventListener("click", submitNewIdea);
  if ($("#btnIdeasTabFriend")) $("#btnIdeasTabFriend").addEventListener("click", () => switchIdeasSetupTab("friend"));
  if ($("#btnIdeasTabOwner")) $("#btnIdeasTabOwner").addEventListener("click", () => switchIdeasSetupTab("owner"));

  for (const inpId of ["#ideaTitleInput", "#ideaBodyInput"]) {
    const el = $(inpId);
    if (el) {
      el.addEventListener("keydown", (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
          e.preventDefault();
          submitNewIdea();
        }
      });
    }
  }

  $$("[data-ideas-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.ideasFilter = btn.dataset.ideasFilter || "open";
      $$("[data-ideas-filter]").forEach((b) => b.classList.toggle("active", b === btn));
      renderIdeasList();
    });
  });

  if ($("#btnConnectPairCode")) {
    $("#btnConnectPairCode").addEventListener("click", async () => {
      const codeEl = $("#ideaPairCodeInput");
      const nameEl = $("#ideaPairNameInput");
      const btn = $("#btnConnectPairCode");
      const pairCode = codeEl ? codeEl.value.trim() : "";
      if (!pairCode) {
        setIdeasSetupFeedback("Paste the GHWT-IDEA1.... Pair Code first.", true);
        return;
      }
      btn.disabled = true;
      setIdeasSetupFeedback("Verifying private repo & syncing...");
      try {
        const res = await apiPost("/api/ideas/connect", {
          pair_code: pairCode,
          author_name: nameEl ? nameEl.value.trim() : "",
        });
        state.ideasItems = Array.isArray(res.items) ? res.items : [];
        state.ideasSync = res.sync || null;
        if (codeEl) codeEl.value = "";
        renderIdeasList();
        setIdeasSetupFeedback(`\u2713 Connected to ${res.sync?.repo || "private repo"}! Sync survives all future updates.`);
      } catch (err) {
        setIdeasSetupFeedback(`Connection failed: ${err.message}`, true);
      } finally {
        btn.disabled = false;
      }
    });
  }

  if ($("#btnSaveOwnerSync")) {
    $("#btnSaveOwnerSync").addEventListener("click", async () => {
      const repoEl = $("#ideaOwnerRepoInput");
      const tokEl = $("#ideaOwnerTokenInput");
      const nameEl = $("#ideaOwnerNameInput");
      const btn = $("#btnSaveOwnerSync");
      btn.disabled = true;
      setIdeasSetupFeedback("Verifying private repo access...");
      try {
        const res = await apiPost("/api/ideas/config", {
          repo: repoEl ? repoEl.value.trim() : "",
          token: tokEl ? tokEl.value.trim() : "",
          author_name: nameEl ? nameEl.value.trim() : "Owner",
          role: "owner",
          verify: true,
          sync_now: true,
        });
        state.ideasItems = Array.isArray(res.items) ? res.items : [];
        state.ideasSync = res.sync || null;
        if (tokEl) tokEl.value = "";
        renderIdeasList();
        setIdeasSetupFeedback(`\u2713 Verified PRIVATE repo ${res.sync?.repo || ""}! You can now generate a Friend Pair Code below.`);
      } catch (err) {
        setIdeasSetupFeedback(`Setup failed: ${err.message}`, true);
      } finally {
        btn.disabled = false;
      }
    });
  }

  if ($("#btnGenPairCode")) {
    $("#btnGenPairCode").addEventListener("click", async () => {
      const fnameEl = $("#ideaGenFriendName");
      const ftokEl = $("#ideaGenFriendToken");
      const outEl = $("#ideaGeneratedPairCode");
      try {
        const res = await apiPost("/api/ideas/pair_code", {
          friend_name: fnameEl ? fnameEl.value.trim() : "Friend",
          friend_token: ftokEl ? ftokEl.value.trim() : "",
        });
        if (outEl) {
          outEl.value = res.pair_code || "";
          outEl.classList.remove("hidden");
        }
        try {
          await navigator.clipboard.writeText(res.pair_code || "");
          setIdeasSetupFeedback("\u2713 Friend Pair Code generated & COPIED to clipboard! DM it privately to your friend.");
        } catch (_) {
          if (outEl) { outEl.select(); document.execCommand("copy"); }
          setIdeasSetupFeedback("\u2713 Friend Pair Code generated below! Copy & DM it privately to your friend.");
        }
      } catch (err) {
        setIdeasSetupFeedback(`Could not generate Pair Code: ${err.message}`, true);
      }
    });
  }

  if ($("#btnDisconnectIdeas")) {
    $("#btnDisconnectIdeas").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/ideas/disconnect", {});
        state.ideasSync = res.sync || null;
        state.ideasItems = Array.isArray(res.items) ? res.items : state.ideasItems;
        const outEl = $("#ideaGeneratedPairCode");
        if (outEl) { outEl.value = ""; outEl.classList.add("hidden"); }
        renderIdeasList();
        setIdeasSetupFeedback("Disconnected sync (local notes preserved).");
      } catch (err) {
        setIdeasSetupFeedback(`Disconnect error: ${err.message}`, true);
      }
    });
  }

  if ($("#ideasList")) {
    $("#ideasList").addEventListener("click", async (e) => {
      const jumpBtn = e.target.closest("[data-jump-slug]");
      if (jumpBtn) {
        const slug = jumpBtn.dataset.jumpSlug || "";
        const secRaw = jumpBtn.dataset.jumpSec;
        if (slug) {
          $("#ideasModal").classList.add("hidden");
          await selectSong(slug, true);
          if (secRaw !== "" && !Number.isNaN(Number(secRaw))) {
            setTimeout(() => seekToSeconds(Number(secRaw), false), 300);
          }
        }
        return;
      }

      const toggleReply = e.target.closest("[data-idea-toggle-reply]");
      if (toggleReply) {
        const id = toggleReply.dataset.ideaToggleReply;
        const row = $(`#replyRow_${CSS.escape(id)}`);
        if (row) {
          row.classList.toggle("hidden");
          const inp = row.querySelector("input");
          if (inp && !row.classList.contains("hidden")) inp.focus();
        }
        return;
      }

      const sendReply = e.target.closest("[data-idea-send-reply]");
      if (sendReply) {
        const id = sendReply.dataset.ideaSendReply;
        const inp = $(`[data-reply-input="${CSS.escape(id)}"]`);
        const body = inp ? inp.value.trim() : "";
        if (!body) return;
        sendReply.disabled = true;
        try {
          const author = $("#ideaAuthorInput") ? $("#ideaAuthorInput").value.trim() : "";
          const res = await apiPost(`/api/ideas/${encodeURIComponent(id)}/comment`, { body, author });
          state.ideasItems = Array.isArray(res.items) ? res.items : state.ideasItems;
          renderIdeasList();
          setIdeasFeedback("\u2713 Reply added!");
        } catch (err) {
          setIdeasFeedback(`Reply failed: ${err.message}`, true);
        } finally {
          sendReply.disabled = false;
        }
        return;
      }

      const statusBtn = e.target.closest("[data-idea-status]");
      if (statusBtn) {
        const id = statusBtn.dataset.ideaStatus;
        const nextClosed = statusBtn.dataset.nextClosed === "1";
        statusBtn.disabled = true;
        try {
          const res = await apiPost(`/api/ideas/${encodeURIComponent(id)}/status`, { closed: nextClosed });
          state.ideasItems = Array.isArray(res.items) ? res.items : state.ideasItems;
          renderIdeasList();
          setIdeasFeedback(nextClosed ? "\u2713 Marked DONE." : "\u21BA Reopened idea.");
        } catch (err) {
          setIdeasFeedback(`Status update failed: ${err.message}`, true);
        } finally {
          statusBtn.disabled = false;
        }
        return;
      }

      const delBtn = e.target.closest("[data-idea-del]");
      if (delBtn) {
        const id = delBtn.dataset.ideaDel;
        delBtn.disabled = true;
        try {
          const res = await apiPost(`/api/ideas/${encodeURIComponent(id)}/delete`, {});
          state.ideasItems = Array.isArray(res.items) ? res.items : state.ideasItems;
          renderIdeasList();
          setIdeasFeedback("Deleted local note.");
        } catch (err) {
          setIdeasFeedback(`Delete failed: ${err.message}`, true);
        } finally {
          delBtn.disabled = false;
        }
      }
    });

    $("#ideasList").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && e.target && e.target.matches("[data-reply-input]")) {
        e.preventDefault();
        const id = e.target.dataset.replyInput;
        const sendBtn = $(`[data-idea-send-reply="${CSS.escape(id)}"]`);
        if (sendBtn) sendBtn.click();
      }
    });
  }

  const btnEdSplitPlayhead = $("#btnEdSplitPlayhead");
  if (btnEdSplitPlayhead) btnEdSplitPlayhead.addEventListener("click", editorRazorAtPlayhead);
  const btnEdTrimStart = $("#btnEdTrimStart");
  if (btnEdTrimStart) btnEdTrimStart.addEventListener("click", () => editorTrimSelectedToPlayhead("start"));
  const btnEdTrimEnd = $("#btnEdTrimEnd");
  if (btnEdTrimEnd) btnEdTrimEnd.addEventListener("click", () => editorTrimSelectedToPlayhead("end"));
  const btnEdAddMarker = $("#btnEdAddMarker");
  if (btnEdAddMarker) btnEdAddMarker.addEventListener("click", addOrEditMarkerAtPlayhead);
  const btnEdPrevMarker = $("#btnEdPrevMarker");
  if (btnEdPrevMarker) btnEdPrevMarker.addEventListener("click", () => jumpToMarker(-1));
  const btnEdNextMarker = $("#btnEdNextMarker");
  if (btnEdNextMarker) btnEdNextMarker.addEventListener("click", () => jumpToMarker(1));
  const btnEdMarkSel = $("#btnEdMarkSel");
  if (btnEdMarkSel) btnEdMarkSel.addEventListener("click", editorMarkSelectionIO);
  const btnEdLoopIO = $("#btnEdLoopIO");
  if (btnEdLoopIO) btnEdLoopIO.addEventListener("click", () => setEditorLoopIO(!state.editorLoopIO));
  const btnEdLiftIO = $("#btnEdLiftIO");
  if (btnEdLiftIO) btnEdLiftIO.addEventListener("click", editorLiftInOut);
  const btnEdRippleIO = $("#btnEdRippleIO");
  if (btnEdRippleIO) btnEdRippleIO.addEventListener("click", editorRippleDeleteInOut);
  const btnEdWaveform = $("#btnEdWaveform");
  if (btnEdWaveform) {
    btnEdWaveform.classList.toggle("active", state.editorShowWaveform);
    btnEdWaveform.addEventListener("click", () => setEditorWaveformEnabled(!state.editorShowWaveform));
  }
  const edWaveStemSel = $("#edWaveStemSel");
  if (edWaveStemSel) {
    edWaveStemSel.value = state.editorWaveformStem || "auto";
    edWaveStemSel.classList.toggle("hidden", !state.editorShowWaveform);
    edWaveStemSel.addEventListener("change", () => {
      state.editorWaveformStem = edWaveStemSel.value || "auto";
      try { localStorage.setItem("ghwt_ed_waveform_stem", state.editorWaveformStem); } catch (_) {}
      ensureEditorWaveformLoaded();
    });
  }
  const edSnapSel = $("#edSnapSel");
  if (edSnapSel) edSnapSel.addEventListener("change", () => { state.editorSnapTicks = parseInt(edSnapSel.value, 10) || 120; });
  const edZoomRange = $("#edZoomRange");
  if (edZoomRange) edZoomRange.addEventListener("input", () => { state.editorZoomPxPerSec = parseFloat(edZoomRange.value) || 150; });
  const chkEdFollow = $("#chkEdFollow");
  if (chkEdFollow) chkEdFollow.addEventListener("change", () => { state.editorFollowPlayhead = chkEdFollow.checked; });
  const edScrollRange = $("#edScrollRange");
  if (edScrollRange) {
    edScrollRange.addEventListener("input", () => {
      state.editorScrollSec = (parseFloat(edScrollRange.value) / 1000) * getEditorTotalSec();
    });
  }

  if ($("#btnEdCopy")) $("#btnEdCopy").addEventListener("click", editorCopySelected);
  if ($("#btnEdPaste")) $("#btnEdPaste").addEventListener("click", () => editorPasteAtTick(secToTick(getPlaybackPositionSec())));
  if ($("#btnEdDup")) $("#btnEdDup").addEventListener("click", editorDuplicateSelected);
  if ($("#btnEdHopo")) $("#btnEdHopo").addEventListener("click", () => editorToggleFlag("hopo"));
  if ($("#btnEdStrum")) $("#btnEdStrum").addEventListener("click", () => editorToggleFlag("strum"));
  if ($("#btnEdDelete")) $("#btnEdDelete").addEventListener("click", editorDeleteSelected);
  if ($("#btnEdUndo")) $("#btnEdUndo").addEventListener("click", editorUndoLocal);
  if ($("#btnEdRedo")) $("#btnEdRedo").addEventListener("click", editorRedoLocal);

  const btnEdDiscardDraft = $("#btnEdDiscardDraft");
  if (btnEdDiscardDraft) {
    btnEdDiscardDraft.addEventListener("click", () => {
      if (!state.editorDirty) return;
      if (!window.confirm("Discard unsaved draft for this part & difficulty and reload from notes.mid?")) return;
      clearEditorDraft(state.editorLoadedKey);
      syncEditorFromChart(true);
      setVfdLine("DISCARDED LOCAL DRAFT — RELOADED FROM notes.mid.");
    });
  }

  const btnEdMarkClose = $("#btnEdMarkClose");
  if (btnEdMarkClose) {
    btnEdMarkClose.classList.toggle("active", Boolean(state.editorMarkTooClose));
    btnEdMarkClose.addEventListener("click", () => {
      state.editorMarkTooClose = !state.editorMarkTooClose;
      state._lastCloseBadgeKey = "";
      state._lastCloseJumpTick = -1;
      try { localStorage.setItem("ghwt_ed_mark_close", state.editorMarkTooClose ? "1" : "0"); } catch (_) {}
      const audit = state.editorMarkTooClose
        ? computeTooCloseNotes(state.editorNotes, state.previewInst, state.previewDiff, getEditorTpb())
        : null;
      updateTooCloseBadge(audit);
      if (state.editorMarkTooClose && audit) {
        setVfdLine(
          audit.pairs.length
            ? `MARKING ${audit.pairs.length} TOO-CLOSE NOTE SPOT(S) FOR ${state.previewDiff.toUpperCase()} (MIN GAP ${audit.rule.label}).`
            : `SPACING CHECK ON: ALL ${state.previewDiff.toUpperCase()} NOTES MEET MIN GAP (${audit.rule.label}).`
        );
      } else {
        setVfdLine("TOO-CLOSE SPACING MARKERS HIDDEN.");
      }
    });
  }
  const btnEdJumpClose = $("#btnEdJumpClose");
  if (btnEdJumpClose) {
    btnEdJumpClose.addEventListener("click", jumpToNextTooCloseNote);
  }
  const edCascadeMode = $("#edCascadeMode");
  if (edCascadeMode) {
    edCascadeMode.value = state.editorCascadeMode || "hard";
    edCascadeMode.addEventListener("change", () => {
      state.editorCascadeMode = edCascadeMode.value;
      try { localStorage.setItem("ghwt_ed_cascade_mode", state.editorCascadeMode); } catch (_) {}
      const labelMap = {
        hard: "HARD -> MEDIUM & EASY (EXPERT STAYS DEFAULT)",
        expert: "EXPERT -> HARD, MEDIUM & EASY",
        off: "OFF (ONLY EDITED DIFFICULTY SAVED)",
      };
      setVfdLine(`CASCADE MODE: ${labelMap[state.editorCascadeMode] || state.editorCascadeMode.toUpperCase()}.`);
    });
  }

  const btnEdSaveMidi = $("#btnEdSaveMidi");
  if (btnEdSaveMidi) {
    btnEdSaveMidi.addEventListener("click", () => saveEditorToMidi(false));
  }

  const btnEdRevertMidi = $("#btnEdRevertMidi");
  if (btnEdRevertMidi) {
    btnEdRevertMidi.addEventListener("click", async () => {
      if (!state.selectedSlug) return;
      try {
        const res = await apiPost(`/api/chart/${encodeURIComponent(state.selectedSlug)}/undo`, {});
        const rem = res.backups_remaining ?? res.remaining_backups ?? 0;
        clearEditorDraft(getEditorKey());
        if (res.chart) {
          state.chartData = res.chart;
          if (res.timing) state.chartData.timing = res.timing;
          state.chartData.backup_count = rem;
          if (res.chart_updated) state.chartUpdatedAt = res.chart_updated;
          syncEditorFromChart(true);
        }
        setVfdLine(`REVERTED notes.mid TO PREVIOUS BACKUP (${rem} REMAINING).`);
      } catch (err) {
        setVfdLine(`REVERT MIDI ERROR: ${err.message}`);
      }
    });
  }

  // Region Re-Chart controls
  if ($("#btnEdRegStart")) {
    $("#btnEdRegStart").addEventListener("click", () => {
      state.editorRegStartSec = getPlaybackPositionSec();
      updateRegionLabels();
    });
  }
  if ($("#btnEdRegEnd")) {
    $("#btnEdRegEnd").addEventListener("click", () => {
      state.editorRegEndSec = getPlaybackPositionSec();
      updateRegionLabels();
    });
  }
  if ($("#btnEdRegClear")) {
    $("#btnEdRegClear").addEventListener("click", () => {
      state.editorRegStartSec = null;
      state.editorRegEndSec = null;
      updateRegionLabels();
    });
  }

  const btnEdRechartRegion = $("#btnEdRechartRegion");
  if (btnEdRechartRegion) {
    btnEdRechartRegion.addEventListener("click", async () => {
      if (!state.selectedSlug || !state.chartData) return;

      // Auto-save any unsaved manual edits first so edits outside the re-charted region are NEVER lost!
      if (listUnsavedDraftsForSong(state.selectedSlug).length > 0) {
        const savedOk = await saveEditorToMidi(true);
        if (!savedOk) return;
      }

      const cur = getPlaybackPositionSec();
      const total = getEditorTotalSec();
      let startSec = state.editorRegStartSec !== null ? state.editorRegStartSec : Math.max(0, cur - 4);
      let endSec = state.editorRegEndSec !== null ? state.editorRegEndSec : Math.min(total, cur + 4);
      if (endSec < startSec) [startSec, endSec] = [endSec, startSec];
      if (endSec - startSec < 0.5) endSec = Math.min(total, startSec + 4);

      const overrides = {};
      const enh = $("#edRegEnhancement") && $("#edRegEnhancement").value;
      const ch = $("#edRegChords") && $("#edRegChords").value;
      const hp = $("#edRegHopo") && $("#edRegHopo").value;
      const dn = $("#edRegDensity") && $("#edRegDensity").value;
      if (enh) overrides.gameplay_enhancement = enh;
      if (ch) overrides.chords_style = ch;
      if (hp) overrides.hopo_style = hp;
      if (dn) overrides.note_density = parseFloat(dn);

      btnEdRechartRegion.disabled = true;
      const origTxt = btnEdRechartRegion.textContent;
      btnEdRechartRegion.textContent = "RE-CHARTING...";
      setVfdLine(`RE-CHARTING ${state.previewInst.toUpperCase()} REGION [${fmtMMSS(startSec)} – ${fmtMMSS(endSec)}]...`);
      try {
        const cascadeMode = getActiveCascadeMode();
        const res = await apiPost(`/api/chart/${encodeURIComponent(state.selectedSlug)}/rechart_region`, {
          part: state.previewInst,
          start_sec: Number(startSec.toFixed(3)),
          end_sec: Number(endSec.toFixed(3)),
          overrides,
          base_difficulty: cascadeMode === "hard" ? "hard" : "expert",
          cascade_difficulties: cascadeMode !== "off",
        });
        if (res.chart) {
          state.chartData = res.chart;
          if (res.timing) state.chartData.timing = res.timing;
          if (typeof res.backup_count === "number") state.chartData.backup_count = res.backup_count;
          if (res.chart_updated) state.chartUpdatedAt = res.chart_updated;
          syncEditorFromChart(true);
        }
        setVfdLine(`REGION [${fmtMMSS(startSec)} – ${fmtMMSS(endSec)}] RE-CHARTED & LOADED INTO 3D HIGHWAY!`);
      } catch (err) {
        setVfdLine(`REGION RE-CHART ERROR: ${err.message}`);
      } finally {
        btnEdRechartRegion.disabled = false;
        btnEdRechartRegion.textContent = origTxt;
      }
    });
  }

  // Song Bounds (Before / After Timing) controls
  function ensureTimingDraftObj() {
    if (!state.editorTimingDraft) {
      const t = state.editorTiming || {};
      state.editorTimingDraft = {
        lead_in_sec: t.lead_in_sec ?? null,
        start_trim_sec: Number(t.start_trim_sec || 0),
        outro_sec: t.outro_sec ?? null,
        song_end_sec: t.song_end_sec ?? null,
      };
    }
    return state.editorTimingDraft;
  }

  const inEdLeadIn = $("#edLeadInSec");
  if (inEdLeadIn) {
    inEdLeadIn.addEventListener("input", () => {
      const d = ensureTimingDraftObj();
      const raw = inEdLeadIn.value.trim();
      if (raw === "") {
        d.lead_in_sec = null;
      } else {
        const v = parseFloat(raw);
        if (!Number.isNaN(v) && v >= 0) d.lead_in_sec = Math.min(30, v);
      }
      state.editorTimingDirty = true;
      renderTimingSummary();
    });
  }

  const inEdOutro = $("#edOutroSec");
  if (inEdOutro) {
    inEdOutro.addEventListener("input", () => {
      const d = ensureTimingDraftObj();
      const raw = inEdOutro.value.trim();
      d.song_end_sec = null; // Typing an outro duration switches from explicit playhead cut to after-last-note mode
      if (raw === "") {
        d.outro_sec = null;
      } else {
        const v = parseFloat(raw);
        if (!Number.isNaN(v) && v >= 0) d.outro_sec = Math.min(60, v);
      }
      state.editorTimingDirty = true;
      renderTimingSummary();
    });
  }

  const btnEdSetStartTrim = $("#btnEdSetStartTrim");
  if (btnEdSetStartTrim) {
    btnEdSetStartTrim.addEventListener("click", () => {
      if (!state.chartData) return;
      const d = ensureTimingDraftObj();
      const pos = Math.max(0, Number(getPlaybackPositionSec().toFixed(2)));
      d.start_trim_sec = pos;
      state.editorTimingDirty = true;
      renderTimingSummary();
      setVfdLine(`START TRIM SET TO ${fmtMMSSDec(pos)} — CLICK APPLY TIMING TO SAVE.`);
    });
  }

  const btnEdClearStartTrim = $("#btnEdClearStartTrim");
  if (btnEdClearStartTrim) {
    btnEdClearStartTrim.addEventListener("click", () => {
      if (!state.chartData) return;
      const d = ensureTimingDraftObj();
      d.start_trim_sec = 0;
      state.editorTimingDirty = true;
      renderTimingSummary();
      setVfdLine("START TRIM CLEARED (00:00) — CLICK APPLY TIMING TO SAVE.");
    });
  }

  const btnEdSetSongEnd = $("#btnEdSetSongEnd");
  if (btnEdSetSongEnd) {
    btnEdSetSongEnd.addEventListener("click", () => {
      if (!state.chartData) return;
      const d = ensureTimingDraftObj();
      const pos = Math.max(1.0, Number(getPlaybackPositionSec().toFixed(2)));
      const lastNote = Number((state.editorTiming && state.editorTiming.last_note_sec) || 0);
      if (lastNote > 0 && pos >= lastNote) {
        // Store cleanly as seconds after last note so note edits stay synced
        d.outro_sec = Number((pos - lastNote).toFixed(2));
        d.song_end_sec = null;
        if (inEdOutro) inEdOutro.value = String(d.outro_sec);
      } else {
        // Playhead is before the last note: use explicit song_end_sec cut point
        d.song_end_sec = pos;
        d.outro_sec = null;
        if (inEdOutro) inEdOutro.value = "";
      }
      state.editorTimingDirty = true;
      renderTimingSummary();
      setVfdLine(`SONG END MARKED AT ${fmtMMSSDec(pos)} — CLICK APPLY TIMING TO SAVE.`);
    });
  }

  const btnEdJumpEnd = $("#btnEdJumpEnd");
  if (btnEdJumpEnd) {
    btnEdJumpEnd.addEventListener("click", () => {
      if (!state.chartData) return;
      const tm = computeLocalTimingPreview(state.editorTiming, state.editorTimingDraft || state.editorTiming);
      const target = tm
        ? Math.max(0, Number(tm.last_note_sec || tm.effective_end_sec || 0) - 2.0)
        : Math.max(0, getEditorTotalSec() - 8.0);
      seekToSeconds(target, false);
      const totalSec = getEditorTotalSec();
      const visibleSec = Math.max(
        1,
        ((($("#noteEditorCanvas") && $("#noteEditorCanvas").width) || 1120) - ED_GUTTER_W) / state.editorZoomPxPerSec
      );
      state.editorScrollSec = Math.max(0, Math.min(Math.max(0, totalSec - visibleSec * 0.5), target - visibleSec * 0.25));
      const sc = $("#edScrollRange");
      if (sc && totalSec > 0) sc.value = String(Math.min(1000, Math.round((state.editorScrollSec / totalSec) * 1000)));
      setVfdLine(`JUMPED TO SONG END (${fmtMMSSDec(target)}).`);
    });
  }

  const btnEdFixTail = $("#btnEdFixTail");
  if (btnEdFixTail) {
    btnEdFixTail.addEventListener("click", async () => {
      if (!state.chartData) return;
      const d = ensureTimingDraftObj();
      d.outro_sec = 3.0;
      d.song_end_sec = null;
      if (inEdOutro) inEdOutro.value = "3";
      state.editorTimingDirty = true;
      renderTimingSummary();
      await applySongTimingToServer(d);
    });
  }

  const btnEdResetTiming = $("#btnEdResetTiming");
  if (btnEdResetTiming) {
    btnEdResetTiming.addEventListener("click", async () => {
      if (!state.chartData) return;
      const fresh = { lead_in_sec: null, start_trim_sec: 0, outro_sec: null, song_end_sec: null };
      state.editorTimingDraft = fresh;
      if (inEdLeadIn) inEdLeadIn.value = "";
      if (inEdOutro) inEdOutro.value = "";
      state.editorTimingDirty = true;
      renderTimingSummary();
      await applySongTimingToServer(fresh);
    });
  }

  const btnEdApplyTiming = $("#btnEdApplyTiming");
  if (btnEdApplyTiming) {
    btnEdApplyTiming.addEventListener("click", async () => {
      await applySongTimingToServer();
    });
  }

  // Keyboard shortcuts for Tab 06 Interactive Note Editor (DaVinci Resolve & Premiere Pro NLE presets)
  window.addEventListener("blur", () => {
    state._keysDown.clear();
  });
  window.addEventListener("keyup", (e) => {
    state._keysDown.delete(e.key.toLowerCase());
  });
  window.addEventListener("keydown", (e) => {
    const keyLower = e.key.toLowerCase();
    state._keysDown.add(keyLower);

    // Escape closes top-most modal cleanly from anywhere
    if (e.key === "Escape") {
      for (const mid of ["markerModal", "shortcutsModal", "ideasModal", "lanSyncModal", "guideModal", "duplicateModal", "deleteModal"]) {
        const el = $(`#${mid}`);
        if (el && !el.classList.contains("hidden")) {
          el.classList.add("hidden");
          return;
        }
      }
    }

    // Alt+I opens/closes the quick Ideas & Feedback Pad from anywhere
    if (e.altKey && !e.ctrlKey && !e.metaKey && keyLower === "i") {
      e.preventDefault();
      const m = $("#ideasModal");
      if (m && !m.classList.contains("hidden")) {
        m.classList.add("hidden");
      } else {
        openIdeasModal();
      }
      return;
    }

    const previewPane = $("#pane-preview");
    if (!previewPane || !previewPane.classList.contains("active")) return;
    if (e.target && /^(INPUT|TEXTAREA|SELECT)$/i.test(e.target.tagName)) return;

    const isMod = e.ctrlKey || e.metaKey;
    const isPremiere = state.editorKeymap === "premiere";

    // Universal transport & shuttle shortcuts (work in Highway, Split & Editor views)
    if (e.code === "Space") {
      e.preventDefault();
      state.shuttleSpeed = 0;
      if (state.isPlaying) pauseAudio();
      else playAudio();
      return;
    }
    if (e.key === "?" || (e.shiftKey && e.key === "/")) {
      e.preventDefault();
      const m = $("#shortcutsModal");
      if (m) {
        renderShortcutsModal();
        m.classList.toggle("hidden");
      }
      return;
    }
    if (e.altKey && !isMod && (e.key === "/" || e.code === "Slash")) {
      e.preventDefault();
      setEditorLoopIO(!state.editorLoopIO);
      return;
    }
    if (!isMod && !e.altKey && keyLower === "k") {
      e.preventDefault();
      shuttlePause();
      return;
    }
    if (!isMod && !e.altKey && keyLower === "l") {
      e.preventDefault();
      if (state._keysDown.has("k")) stepBySnap(1);
      else shuttleForward();
      return;
    }
    if (!isMod && !e.altKey && keyLower === "j") {
      e.preventDefault();
      if (state._keysDown.has("k")) stepBySnap(-1);
      else shuttleReverse();
      return;
    }
    if (!isMod && !e.altKey && e.key === ",") {
      e.preventDefault();
      stepBySnap(-1);
      return;
    }
    if (!isMod && !e.altKey && e.key === ".") {
      e.preventDefault();
      stepBySnap(1);
      return;
    }

    // In / Out markers & navigation (drive BOTH NLE range ops and Region Re-Chart)
    if (!isMod && !e.altKey && keyLower === "i") {
      e.preventDefault();
      if (e.shiftKey) {
        if (state.editorRegStartSec !== null) seekToSeconds(state.editorRegStartSec, state.isPlaying);
      } else {
        state.editorRegStartSec = getPlaybackPositionSec();
        updateRegionLabels();
        setVfdLine(`IN POINT SET AT ${fmtMMSS(state.editorRegStartSec)}`);
      }
      return;
    }
    if (!isMod && !e.altKey && keyLower === "o") {
      e.preventDefault();
      if (e.shiftKey) {
        if (state.editorRegEndSec !== null) seekToSeconds(state.editorRegEndSec, state.isPlaying);
      } else {
        state.editorRegEndSec = getPlaybackPositionSec();
        updateRegionLabels();
        setVfdLine(`OUT POINT SET AT ${fmtMMSS(state.editorRegEndSec)}`);
      }
      return;
    }
    if ((e.altKey && !isMod && keyLower === "x" && !isPremiere) || (isMod && e.shiftKey && keyLower === "x" && isPremiere)) {
      e.preventDefault();
      state.editorRegStartSec = null;
      state.editorRegEndSec = null;
      updateRegionLabels();
      setVfdLine("CLEARED IN / OUT POINTS.");
      return;
    }

    if (state.previewMode === "highway") return;

    // Editor-specific shortcuts (Split View & Note Editor)
    if (isMod && keyLower === "s" && !e.shiftKey) {
      e.preventDefault();
      saveEditorToMidi(false);
    } else if (isMod && keyLower === "z" && !e.shiftKey) {
      e.preventDefault();
      editorUndoLocal();
    } else if (isMod && (keyLower === "y" || (keyLower === "z" && e.shiftKey))) {
      e.preventDefault();
      editorRedoLocal();
    } else if (isMod && keyLower === "c" && !e.shiftKey) {
      if (state.editorSelected.size) {
        e.preventDefault();
        editorCopySelected();
      }
    } else if (isMod && keyLower === "v" && !e.shiftKey) {
      if (state.editorClipboard.length) {
        e.preventDefault();
        editorPasteAtTick(secToTick(getPlaybackPositionSec()));
      }
    } else if (isMod && keyLower === "d" && !e.shiftKey) {
      if (state.editorSelected.size) {
        e.preventDefault();
        editorDuplicateSelected();
      }
    } else if (isMod && keyLower === "a" && !e.shiftKey) {
      e.preventDefault();
      editorSelectVisibleOrRegion();
    } else if ((isMod && !isPremiere && keyLower === "b") || (isMod && isPremiere && keyLower === "k")) {
      e.preventDefault();
      editorRazorAtPlayhead();
    } else if (isMod && e.shiftKey && isPremiere && keyLower === "m") {
      e.preventDefault();
      jumpToMarker(1);
    } else if (e.key === "Escape") {
      state.editorSelected.clear();
      state.editorMarquee = null;
    } else if (e.key === "Delete") {
      e.preventDefault();
      const hasIO = Boolean(_getInOutTicks());
      if (e.shiftKey) {
        if (hasIO) editorRippleDeleteInOut();
        else if (state.editorSelected.size) editorRippleDeleteSelectedSpan();
      } else if (state.editorSelected.size) {
        editorDeleteSelected();
      } else if (!isPremiere && hasIO) {
        editorRippleDeleteInOut();
      }
    } else if (e.key === "Backspace") {
      e.preventDefault();
      if (state.editorSelected.size) editorDeleteSelected();
      else if (_getInOutTicks()) editorLiftInOut();
    } else if (e.altKey && !isMod && !isPremiere && keyLower === "y") {
      e.preventDefault();
      setEditorTool("track_fwd");
    } else if (!isMod && !e.altKey && e.shiftKey && keyLower === "w") {
      e.preventDefault();
      setEditorWaveformEnabled(!state.editorShowWaveform);
    } else if (!isMod && !e.altKey && !e.shiftKey && keyLower === "x") {
      e.preventDefault();
      editorMarkSelectionIO();
    } else if (!isMod && !e.altKey && !e.shiftKey && keyLower === "p") {
      e.preventDefault();
      setEditorTool("draw");
    } else if (!isMod && !e.altKey && !e.shiftKey && ((keyLower === "a" && !isPremiere) || (keyLower === "v" && isPremiere))) {
      e.preventDefault();
      setEditorTool("select");
    } else if (!isMod && !e.altKey && !e.shiftKey && ((keyLower === "b" && !isPremiere) || (keyLower === "c" && isPremiere))) {
      e.preventDefault();
      setEditorTool("blade");
    } else if (!isMod && !e.altKey && !e.shiftKey && isPremiere && keyLower === "a") {
      e.preventDefault();
      setEditorTool("track_fwd");
    } else if (!isMod && !e.altKey && !e.shiftKey && ((keyLower === "n" && !isPremiere) || (keyLower === "s" && isPremiere))) {
      e.preventDefault();
      setEditorSnapEnabled(!state.editorSnapEnabled);
    } else if (!isMod && !e.altKey && !e.shiftKey && keyLower === "m") {
      e.preventDefault();
      addOrEditMarkerAtPlayhead();
    } else if (!isMod && !e.altKey && e.shiftKey && isPremiere && keyLower === "m") {
      e.preventDefault();
      jumpToMarker(-1);
    } else if (!isMod && !e.altKey && e.shiftKey && !isPremiere && e.key === "ArrowUp") {
      e.preventDefault();
      jumpToMarker(-1);
    } else if (!isMod && !e.altKey && e.shiftKey && !isPremiere && e.key === "ArrowDown") {
      e.preventDefault();
      jumpToMarker(1);
    } else if (!isMod && !e.altKey && !e.shiftKey && (e.key === "[" || keyLower === "q")) {
      e.preventDefault();
      editorTrimSelectedToPlayhead("start");
    } else if (!isMod && !e.altKey && !e.shiftKey && (e.key === "]" || keyLower === "w")) {
      e.preventDefault();
      editorTrimSelectedToPlayhead("end");
    } else if (!isMod && !e.altKey && keyLower === "h") {
      if (state.editorSelected.size) {
        e.preventDefault();
        editorToggleFlag("hopo");
      }
    } else if (!isMod && !e.altKey && ((!isPremiere && !e.shiftKey && keyLower === "s") || (isPremiere && (keyLower === "f" || (e.shiftKey && keyLower === "s"))))) {
      if (state.editorSelected.size) {
        e.preventDefault();
        editorToggleFlag("strum");
      }
    } else if (e.key === "ArrowUp" && !e.shiftKey && state.editorSelected.size) {
      e.preventDefault();
      editorNudgeSelected(0, -1);
    } else if (e.key === "ArrowDown" && !e.shiftKey && state.editorSelected.size) {
      e.preventDefault();
      editorNudgeSelected(0, 1);
    } else if (e.key === "ArrowLeft" && state.editorSelected.size) {
      e.preventDefault();
      editorNudgeSelected(-(state.editorSnapTicks || 120), 0);
    } else if (e.key === "ArrowRight" && state.editorSelected.size) {
      e.preventDefault();
      editorNudgeSelected(state.editorSnapTicks || 120, 0);
    }
  });

  // Initialize NLE keymap preset labels, tooltips & shuttle badge
  applyEditorKeymap(state.editorKeymap, false);
  updateShuttleBadge();

  // ==================== BOOTSTRAP ====================
  initKnobs();
  refreshAll(false);
  loadIdeasLocal(true);
  connectLogStream();
  setInterval(() => {
    const qBusy = state.queue && (state.queue.running || (state.queue.pending && state.queue.pending.length > 0));
    if (state.jobRunning || qBusy) refreshAll(true);
  }, 3000);
  requestAnimationFrame(renderVisuals);
})();
