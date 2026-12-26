---
name: ghwt-song-runner
description: Run the end-to-end GHWT_Factory pipeline on inbox/ songs with crash-resumable manifest tracking, sequential GPU VRAM safety, and automatic retries (max 2 per stage).
---

# GHWT Song Runner

Use this skill to convert one or all songs in `inbox/` into REAPER (`.rpp`) + `notes.mid` + separated 44.1 kHz / 16-bit `.wav` stems in `ready_to_edit/<song_slug>/`.

## Pre-Flight Check
Always run a quick dry-run check first to verify GPU/CUDA availability, local `.cache/` paths, and inbox folders:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --check
```

## Running the Pipeline (Black-Box CLI)
- Process all songs in `inbox/` (max 2 retries per stage, resumes completed stages automatically):
  ```powershell
  .\.venv\Scripts\python.exe run_pipeline.py --max-retries 2
  ```
- Process a single song:
  ```powershell
  .\.venv\Scripts\python.exe run_pipeline.py --song <song_slug> --max-retries 2
  ```
- Force a clean rebuild from scratch:
  ```powershell
  .\.venv\Scripts\python.exe run_pipeline.py --song <song_slug> --force --max-retries 2
  ```
- Fast CPU-only test mode (skips Demucs & WhisperX GPU models):
  ```powershell
  .\.venv\Scripts\python.exe run_pipeline.py --song <song_slug> --skip-gpu-models
  ```

## Operational Guardrails
- **Never run two instances of `run_pipeline.py` in parallel** — the GTX 1070 (8 GB VRAM) must run Demucs (Stage 01) and WhisperX (Stage 03) strictly sequentially.
- If a stage fails after 2 retries, inspect `work/<song_slug>/manifest.json` (`stages.<stage>.error`) and report the exact stage name and error message instead of looping indefinitely.

## Completion Report
Once finished, report to the user:
- Output project path: `ready_to_edit/<song_slug>/<song_slug>.rpp`
- Validated MIDI path: `ready_to_edit/<song_slug>/notes.mid`
- Stems folder: `ready_to_edit/<song_slug>/stems/`
- Recommend running `/ghwt-qa-reviewer` or reviewing `ready_to_edit/<song_slug>/review_notes.md` before opening REAPER.
