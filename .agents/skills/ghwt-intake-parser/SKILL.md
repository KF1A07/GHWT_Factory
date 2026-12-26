---
name: ghwt-intake-parser
description: Parse inbox/<slug>/ audio, optional meta.yaml, lyrics.txt, and chords.txt into a validated work/<slug>/blueprint.json with sections, key, chords, and language-aware (English/Hungarian) syllabified lyrics.
---

# GHWT Intake Parser

Use this skill to validate a newly dropped song folder in `inbox/<song_slug>/` and generate its structured `work/<song_slug>/blueprint.json` before running heavy audio/ML stages.

## Prerequisites
- Folder exists at `inbox/<song_slug>/` containing at minimum `audio.<flac|wav|mp3|ogg|m4a>`.
- Optional files: `meta.yaml` (supports `language: auto | en | hu`), `lyrics.txt` (English or Hungarian lyrics, `#` for talkie lines), `chords.txt` (Ultimate Guitar / Gitártab style chords + optional `Capo N` & `[Section]` headers), `instruments.mid`.

## Execution (Black-Box Script)
Run Stage 00 directly via the workspace virtual environment:

```powershell
.\.venv\Scripts\python.exe scripts\00_intake.py --song <song_slug>
```

## Verification & Reporting
1. Confirm `work/<song_slug>/blueprint.json` was created and `work/<song_slug>/manifest.json` shows `00_intake.status == "done"`.
2. Inspect `work/<song_slug>/blueprint.json` and summarize for the user:
   - Detected Artist, Title, Key, and whether `instruments.mid` was found.
   - Parsed sections (`midi_name` list, e.g. `intro`, `verse_1`, `chorus_1`).
   - Total chord count and lyric line count (including how many `#` talkie lines were flagged).
   - Sample syllabified lyrics for the detected/configured language (confirming `ő -> ö` / `ű -> ü` & curly-quote font sanitization matches `config.yaml`).
3. If `lyrics.txt` or `chords.txt` has unexpected section formatting or missing chords, suggest quick cleanups to the user before proceeding to `/ghwt-song-runner`.
