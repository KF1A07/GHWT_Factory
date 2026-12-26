# GHWT_Factory — Next Chat Handover (26 December 2026)

> **Workspace Root:** `K:\PROJEKTEK\GUITAR_HERO`  
> **First Step:** Read `AGENTS.md` (GTX 1070 Pascal `sm_61`, `torch==2.6.0+cu124`, `ctranslate2==4.5.0`, `compute_type="int8"` only, never leave an agent-spawned `gui_server.py` running on port `7860`, Windows PowerShell 5.1, test on copies / temp dirs before touching real songs).

---

## 1. Current Project Snapshot

- **Git Repo:** Initialized on `main` at `3fe397b` (*"Fix missing query parsing in /api/github_update/check endpoint"*), following `4f9f221` (*two-flow charter, Hard cascade editor, Clone Hero ZIP import, song duplicate, GitHub updater*).
- **Uncommitted Changes in Working Tree (Ready to Review / Commit):**
  - New **Note Editor Song Bounds (Before / After Song Timing)** feature (see Section 2 below).
- **Test Suite Status:**
  - Full baseline suite: **267 passed** (`pytest -q`).
  - Targeted suite after Song Bounds feature (`test_song_timing_bounds.py`, `test_accents_and_exports.py`, `test_midi_editor_and_enhancement.py`, `test_gui_server.py`, `test_gui_v2_features.py`, `test_intake_and_manifest.py`): **37/37 passed** (`node --check gui/app.js` passed).
  - Total suite now: **272 tests**.
- **Song Library (`ready_to_edit/`):** **22 songs** converted and ready. No real song files were modified in this session.
  - Songs with notable trailing audio tails after their last playable note (good candidates to test `⚡ FIX TAIL (3s)` in Note Editor):
    - `fatboy_slim_ft_bootsy_collins_weapon_of_choice` (`+16.6s` tail, `first=7.18s`)
    - `sixto_rodriguez_sugar_man` (`+14.3s` tail)
    - `blahalouisiana_szivemet_kitepted_a_fishing_on_orfu_2022_es_fesztivalhimnusza` (`+13.0s` tail)
    - `30y_-_p_csi_t_nctan_r_u4gtxe6tmzs` (`+9.4s` tail, `first=6.31s`)
    - `pal_utcai_fiuk_legelo` (`+8.9s` tail)
    - `kiscsillag_-_menetsz_l` (`+8.5s` tail)

---

## 2. Completed in This Session: Note Editor Song Bounds (Before / After Song Timing)

Added non-destructive per-song start/end timing controls that integrate cleanly with the existing **`MIN_LEAD_IN_SECONDS = 2.5`** bar-aligned lead-in rule and fix long glitchy trailing tails on export.

### Modified / Added Files
| File | What Changed |
| :--- | :--- |
| `scripts/common.py` | Added optional fields to `SongMeta`: `lead_in_sec` (`None` = Auto `>= 2.5s`), `start_trim_sec` (`0.0`), `outro_sec` (`None` = full audio), `song_end_sec` (`None`). |
| `scripts/00_intake.py` | Preserves the 4 timing fields when reading `inbox/<slug>/meta.yaml`. |
| `scripts/midi_editor.py` | Added `DEFAULT_MIN_LEAD_IN_SECONDS = 2.5`, `compute_song_timing_plan()`, `get_song_timing()`, `_rewrite_events_end_markers()`, and `update_song_timing()` (persists to `blueprint.json` + mirrors to `meta.yaml`, backs up `notes.mid`, updates `EVENTS` `[music_end]` / `[end]`, re-validates MIDI & refreshes `.rpp`). |
| `scripts/06_compile_ghwt.py` | Added `shape_wav_for_export()` / `_shape_audio_array()` (15 ms anti-click fade-in when trimming start, 0.35 s raised-cosine fade-out when trimming trailing glitch audio, silence append if extended past audio end, lead-in silence prepend). Extended `prepare_ghwt_midi()` with `trim_start_ticks` and `end_tick` (preserves Track 0 tempo state at cut point, cleanly clips/pairs notes & vocal Note 105 phrases, rewrites `[music_end]` / `[end]`). Wired `compile_ghwt_mod()` through `compute_song_timing_plan()`. |
| `scripts/07_export_clone_hero.py` | Wired `export_clone_hero_song()` through `compute_song_timing_plan()`, `prepare_ghwt_midi()`, and `shape_wav_for_export()`, updating `song_length` and `preview_start_time` in `song.ini`. |
| `gui_server.py` | Added `POST /api/chart/<slug>/timing`; attached `timing` telemetry to `GET /api/chart/<slug>` and `/edit`, `/rechart_region`, `/undo`. |
| `gui/index.html`, `gui/styles.css`, `gui/app.js` | Added the **SONG BOUNDS** toolbar inside the Note Editor (`BEFORE (s)`, `START @ ▶`, `AFTER (s)`, `END @ ▶`, `⏭ END`, one-click `⚡ FIX TAIL (3s)`, `RESET`, `✓ APPLY TIMING`, live telemetry readout). Auto-flushes unsaved timing changes on `SAVE TO MIDI`, `BUILD GHWT:DE MOD`, and `EXPORT CLONE HERO`. Added `START` / `END` ruler flags and dimmed trim/pad overlays on the piano-roll canvas. Removed a duplicate event-listener block accidentally left inside `saveEditorToMidi()`. |
| `tests/test_song_timing_bounds.py` | 5 new unit & integration tests covering default `2.5s` auto rule, custom `0s`/`4s` lead-in, start trim + auto lead-in, glitch tail trimming with fade-out, post-song silence padding, mid-song explicit end cut, and HTTP API endpoints. |

### How Before / After Rules Interact
- **Before Song (`lead_in_sec`):** Blank (`None`) keeps the default `>= 2.5s` bar-aligned lead-in rule. Setting `0` disables added lead-in; setting e.g. `4.0` pads whole `4/4` bars so the first playable note lands at `>= 4.0s`. `start_trim_sec` (`START @ ▶`) trims dead intro audio first (snapped to an exact MIDI tick), then applies the lead-in rule afterward.
- **After Song (`outro_sec` / `song_end_sec`):** Blank (`None`) keeps full audio. Setting `outro_sec` (e.g. `3.0` via `⚡ FIX TAIL (3s)`) ends the song `3.0s` after the last playable note (trimming trailing audio with a 0.35 s fade-out or appending silence if shorter). `END @ ▶` sets `outro_sec` when past the last note, or `song_end_sec` when cutting before the last note.

---

## 3. Suggested Next Steps & Open Backlog

1. **Test & Commit Current Work:**
   - Restart the GUI via `Launch_GHWT_Factory.bat`, open **Tab 06 → Note Editor** on a song with a long tail (e.g., `fatboy_slim_ft_bootsy_collins_weapon_of_choice` or `blahalouisiana_...`), test `⚡ FIX TAIL (3s)` / `BEFORE` / `START @ ▶` / `END @ ▶`, re-export to GHWT:DE or Clone Hero, and playtest in-game.
   - Commit the Song Bounds changes (`git status -s`) and optionally push via `Publish_To_GitHub.bat`.
2. **Remaining Known Backlog Items:**
   - `scripts/06_compile_ghwt.py` (`make_ghwt_checksum`, L72): truncates at `alnum[:24]`, which can collide if `v2` is appended to long titles when duplicating songs.
   - `Update_From_LAN.bat`: could self-bootstrap `scripts/update_app.py` via PowerShell if copied standalone to an older PC.
   - `karan_aujla_ykwim`: audio is Yot Club ("YKWIM?", English) while lyrics/artist are Karan Aujla (ask user before changing).
   - **Drums Gameplay Overhaul** (`_chart_drums` in `scripts/02_chart_instruments.py`): pattern consistency, Pro Drums cymbal markers (`110–112`), drum fills, refined Easy→Expert playability.
   - **Playtest & Interactive Play Mode** in `06 // GAME PREVIEW` (`A/S/D/F/G` + `Space`).

---

## 4. Essential Commands (Windows PowerShell 5.1)

```powershell
# Launch / restart Desktop GUI (auto-restarts stale server on port 7860)
.\Launch_GHWT_Factory.bat

# Check JS syntax
node --check gui\app.js

# Run Song Bounds & GUI/Editor/Export tests
.\.venv\Scripts\python.exe -m pytest tests\test_song_timing_bounds.py tests\test_accents_and_exports.py tests\test_midi_editor_and_enhancement.py tests\test_gui_server.py tests\test_gui_v2_features.py -v

# Run full test suite (272 tests)
.\.venv\Scripts\python.exe -m pytest -q

# Dry-run environment & CUDA verification
.\.venv\Scripts\python.exe run_pipeline.py --check
```
