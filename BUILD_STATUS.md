# GHWT_Factory — Build Status

> Autonomous build completed and verified end-to-end.

## Environment Snapshot
- **Workspace:** `K:\PROJEKTEK\GUITAR_HERO`
- **OS:** Windows (64-bit)
- **Python:** `3.12.3` inside dedicated `.venv`
- **GPU:** `NVIDIA GeForce GTX 1070` (8 GB VRAM, Pascal `sm_61`, Driver 581.57)
- **CUDA Verification:** `torch==2.6.0+cu124`, `torch.cuda.is_available() == True`, `512x512` GPU matmul verified on `cuda:0`
- **FFmpeg:** `9.0.2` on PATH
- **Local Model Cache (`./.cache/`):** `2,459.8 MB` cached on `K:` (`HF_HOME`, `TORCH_HOME`, `XDG_CACHE_HOME` active via `.env` and `scripts/common.py`)

## Milestones
- [x] **Milestone 1 (Env & Skeleton):** `.venv` created; `.env` & `./.cache/` configured; core packages + `torch==2.6.0+cu124` + `demucs==4.1.0` + `whisperx==3.4.5` installed & pinned via `constraints.txt`; GTX 1070 CUDA matmul verified; workspace directory layout created.
- [x] **Milestone 2 (Core Scripts + Hungarian Syllabifier + MIDI/RPP Builders):** Implemented `scripts/common.py`, `scripts/hu_syllabify.py`, `scripts/00_intake.py` through `scripts/05_build_reaper.py`, `scripts/validate_midi.py`, `config.yaml`, and `run_pipeline.py`.
- [x] **Milestone 3 (Antigravity Rules & Skills):** Created `AGENTS.md` and `.agents/skills/{ghwt-intake-parser,ghwt-song-runner,ghwt-qa-reviewer}/SKILL.md`.
- [x] **Milestone 4 (End-to-End Synthetic Smoke Test):**
  - Created `tests/synthetic_fixture.py` + `tests/test_hu_syllabify.py` + `tests/test_intake_and_manifest.py` + `tests/test_midi_and_reaper.py`.
  - `pytest -v`: **22 passed in 21.20s** (0 failures).
  - Full GPU end-to-end `python run_pipeline.py --song _smoke_test`: **all 6 stages succeeded** using real `demucs:htdemucs_6s:cuda` (20.4s, BPM 120.19) and real `whisperx_forced_align:hu:cuda` on GTX 1070.
  - `scripts/validate_midi.py ready_to_edit/_smoke_test/notes.mid`: **PASS | errors=0 warnings=0**.
  - Cleaned up `inbox/_smoke_test` (retained generator in `tests/synthetic_fixture.py` and sample output in `ready_to_edit/_smoke_test/`).
- [x] **Milestone 5 (Morning Handoff):** Wrote `MORNING_HANDOFF.md` at repo root.
- [x] **Milestone 6 (Y2K Skeuomorphic Hardware Deck GUI):**
  - Built local stdlib HTTP/SSE/Range backend (`gui_server.py`), desktop launcher (`launch_gui.py`, `Launch_GHWT_Factory.bat`), and Y2K skeuomorphic frontend (`gui/index.html`, `gui/styles.css`, `gui/app.js`) with 3 switchable hardware skins (`CHROME`, `OBSIDIAN`, `TENO OS`).
  - Features glowing circular CRT oscilloscope & drag-and-drop audio orb, 6-stage modular patchbay with energized SVG cables, machined rotary knobs wired to `config.yaml`, live 6-stem Web Audio mixer with recessed vertical faders + Mute/Solo, live Hungarian syllabifier preview, SSE VFD terminal, and clickable `[MM:SS]` QA timestamp auditioning.
  - Added `tests/test_gui_server.py` (**26/26 `pytest` passing**) and visually verified all 3 skins + `1360x920` 3-column layout in browser with 0 console/network errors.

## Notes & Dependency Decisions
- **`torch==2.6.0+cu124` Pinned via `constraints.txt`:** Explicitly pinned to preserve Pascal `sm_61` CUDA kernel support for GTX 1070.
- **Pascal Precision Guardrail:** `config.yaml` and `scripts/common.py:select_whisper_compute_type()` force `compute_type="int8"` (fallback `"float32"`) and forbid `"float16"` on compute capability `< 7.0`.
- **`basic-pitch` Resolution:** `basic-pitch` currently requires `numpy<2` and fails to build `numpy 1.x` from source on Python 3.12 (`pkgutil.ImpImporter` removed in Python 3.12). Rather than breaking the modern `torch 2.6` / `whisperx 3.4.5` / `librosa 1.0.1` / `numpy 2.5.5` stack, vocal pitch tracking runs cleanly on `librosa.pyin` and instrument charting runs on `librosa` onset + CQT chroma + chord-guided heuristics (plus `PrebuiltMidiAdapter` for external `instruments.mid` and `FretformerOnnxAdapter` hook).
- **UTF-8 MIDI Support:** All `mido.MidiFile` reads/writes use `charset="utf-8"` (with `latin-1` read fallback) so both sanitized (`ö`/`ü`) and unsanitized (`ő`/`ű`) Hungarian lyrics serialize safely without `UnicodeEncodeError`.
