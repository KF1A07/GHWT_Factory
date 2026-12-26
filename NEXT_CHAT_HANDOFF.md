# GHWT_Factory — Next Chat Handover (26 December 2026)

> **Workspace Root:** `K:\PROJEKTEK\GUITAR_HERO`  
> **First Step:** Read `AGENTS.md` (GTX 1070 Pascal `sm_61`, `torch==2.6.0+cu124`, `ctranslate2==4.5.0`, never leave an agent-spawned `gui_server.py` running on port `7860`, Windows PowerShell 5.1, no git repo — always test on copies or back up before touching real songs).

---

## 1. PRIMARY GOAL FOR THIS CHAT: Two-Flow Guitar & Bass Note Process

Redesign/upgrade the Guitar and Bass charting flow (Stage 02, right after Demucs stem separation in Stage 01) into a clean, musical **two-pass audio-first pipeline**:

### Flow 1 — Listen to Note Length FIRST (Dot / Tap vs Sustained Long Note)
After stems (`guitar.wav`, `other.wav`, `bass.wav`) and tempo map (`tempo_meta.json`) are ready:
- Segment the stem into clean, musically true note intervals `(start_sec, end_sec, start_tick, end_tick, kind: "dot" | "sustain")`:
  - Clearly classify whether each played note is a **short dot / staccato tap** or a **longer held/sustained note**, directly from how long the struck note actually rings in the stem (not just overall stem loudness — pads/reverb shouldn't turn dots into sustains).
  - Suppress false re-triggers inside an actively ringing sustained note (only split/start a new note on a genuine re-attack or pitch/harmonic change).
  - Quantize starts & sustain tails cleanly to the beat grid (`480 TPB`) with playable release gaps before the next note, and propagate dot vs sustain cleanly down Expert → Hard → Medium → Easy.

### Flow 2 — Listen to Pitch Height SECOND (High vs Low → Fret Lanes)
Once Flow 1 has established **when each note starts and how long it rings**:
- Measure **high vs low pitch** over each note's **actual steady body** (skipping pick-attack noise in the first ~20–30 ms, using the true sustain body for long notes and a focused post-attack window for dots):
  - Robust fundamental pitch tracking (avoiding octave jumps, harmonic/overtone flips, and bass pitch-wobble false steps).
  - Map relative **low → high** pitch movement cleanly onto GHWT fret lanes (`G, R, Y, B, O` on Expert/Hard; `G–B` on Medium; `G–Y` on Easy):
    - Higher pitch → higher fret, lower pitch → lower fret, same pitch → same fret.
    - Keep polyphonic chord voicing ergonomic (no illegal `G+O` or `G+B` Medium stretches; Easy strictly single notes).
    - Keep repeating riffs/choruses consistent (`enforce_structural_pattern_consistency`).

### Key Files & Exact Code Locations to Start From
| File | Relevant Functions / Lines | Role |
| :--- | :--- | :--- |
| `scripts/02_chart_instruments.py` | `_build_guitar_lead_signal` (L2238), `_build_bass_signal` (L2335) | Builds the mono audio signal from stems (`guitar`/`synth_keys`/`mix` & low-end bass recovery) |
| `scripts/02_chart_instruments.py` | `detect_multicue_note_onsets` (L855), `snap_onsets_to_grid` (L1155) | Current onset detection & grid snapping |
| `scripts/sustain_tracker.py` | `SustainTracker` (L26), `apply_sustains` (L65) | Current CQT matched-filter sustain measurement (currently applied *after* pitch/fret charting instead of Flow 1!) |
| `scripts/02_chart_instruments.py` | `_compute_acoustic_sustain_ticks` (L2191), `_scale_sustains` (L206) | Secondary sustain sizing/scaling |
| `scripts/02_chart_instruments.py` | `map_pitches_to_5_frets` (L785), `extract_low_register_bass_track` (L1331), `smooth_beat_harmonic_bass` (L1389) | Current pitch-to-fret mapping & bass pitch extraction |
| `scripts/02_chart_instruments.py` | `assign_correlated_chord_grips` (L1451), `correlate_single_lanes_with_chords` (L1577), `enforce_structural_pattern_consistency` (L1630) | Chord grips & repeating-pattern lock |
| `scripts/02_chart_instruments.py` | `_chart_guitar` (L2377), `_chart_bass` (L2683), `_reduce_fret_difficulties` (L431) | Main Guitar/Bass orchestrators & Expert→Easy reduction |
| `scripts/chart_quality.py` | Objective stem-vs-chart scorer | Use to benchmark before/after on real stems without overfitting |
| `scripts/common.py` | `CHART_VERSION` | Bump when Stage 02 charting improves |

### Suggested Approach & Verification
1. Inspect `_chart_guitar` (L2377) and `_chart_bass` (L2683) to see how onsets, sustains (`SustainTracker`), and pitch/chord mapping currently interact and where they fight each other.
2. Design a clean, testable intermediate representation (e.g. `SegmentedNote(start_sec, end_sec, start_tick, end_tick, is_sustain, ...)`):
   - **Pass 1 (`segment_note_durations` / Flow 1):** stem audio + tempo grid → dots & sustained notes (with mid-sustain false-onset pruning).
   - **Pass 2 (`estimate_note_pitches_and_frets` / Flow 2):** stem audio + segmented intervals → high/low pitch contour, chords, fret lanes, HOPO/strum markers, difficulty reductions.
3. Add unit tests (synthetic dots + held notes + ascending/descending riffs + basslines) and verify existing suites pass:
   - `.\.venv\Scripts\python.exe -m pytest tests\test_sustains_and_manager.py tests\test_chord_stepping_and_recurrence.py tests\test_midi_editor_and_enhancement.py tests\test_self_repair.py -v`
4. Benchmark on copies of real songs (`work/<slug>/` stems already exist!) using `scripts/chart_quality.py` and `scripts/validate_midi.py` before modifying any real song charts.

---

## 2. Recent Completed Work (25–26 Dec 2026 — Already Built & Passing)

All 24 tests in `tests/test_lan_update.py`, `tests/test_gui_server.py`, and `tests/test_gui_v2_features.py` pass (`node --check gui/app.js` passes).

- **LAN / Offline Upgrade System for Second PC:**
  - `scripts/export_bundle.py`, `scripts/update_app.py`, `gui_server.py` (`GET /api/lan_update/info` & `/api/lan_update/bundle.zip`), `launch_gui.py` (`0.0.0.0` rebind), `Share_LAN_Update.bat`, `Update_From_LAN.bat`, `Update_From_Zip.bat`, and `⇄ SYNC PC` modal in GUI.
- **DaVinci Resolve & Premiere Pro NLE Upgrades in Note Editor (`gui/index.html`, `gui/styles.css`, `gui/app.js`):**
  - Selectable DaVinci / Premiere keymap preset (`localStorage`), `? SHORTCUTS` modal, J/K/L shuttle (`1.0x–2.0x` Web Audio `playbackRate`, `-1x/-2x/-4x` reverse, `K+J`/`K+L` & `,`/`.` step), unified `I`/`O` range & `Alt+/` Loop I/O, `LIFT I/O` / `RIPPLE I/O`, Selection/Draw/Blade/Track-Select-Forward tools, Snap toggle, Trim `[`/`]` (`Q`/`W`), Waveform (`Shift+W`), per-song Timeline Markers (`M`).

---

## 3. Secondary Backlog (Tracked from 26 Dec Playtest — Fix When Requested)

1. **Easy Guitar & Bass Editor Save → GHWT:DE Export UX Bugs:**
   - Verified `Honeycomb.exe` **does** compile Easy (`60–62`) edits into `a<checksum>_song.pak.xen` cleanly (`134,976 B` vs `131,296 B`).
   - Remaining editor/export traps to fix later:
     - `saveEditorToMidi()` (`gui/app.js` L5490) only saves the currently open `(part, diff)`, leaving other edited parts in browser `localStorage` drafts; `btnBuildGhwtMod` / `btnExportCloneHero` don't auto-flush unsaved drafts before compiling `notes.mid`.
     - `scripts/midi_editor.py` L363 should clear all 5 lane pitches (`base..base+4`) on non-Expert edits and pass `root` to `resolve_paths`.
     - `scripts/06_compile_ghwt.py` L72 `make_ghwt_checksum` truncates at `alnum[:24]`, which can collide if `v2` is appended to long titles.
     - `Update_From_LAN.bat` could self-bootstrap `scripts/update_app.py` via PowerShell (`Join-Path $PWD.Path ...`) if copied alone to an older PC.
