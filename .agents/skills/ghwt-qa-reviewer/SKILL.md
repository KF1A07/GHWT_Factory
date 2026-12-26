---
name: ghwt-qa-reviewer
description: Validate ready_to_edit/<slug>/notes.mid via scripts/validate_midi.py and produce/summarize review_notes.md with exact MM:SS timestamps for manual polish in REAPER.
---

# GHWT QA Reviewer

Use this skill after pipeline execution (or after manual REAPER edits and MIDI re-export) to verify GHWT/Rock Band MIDI compliance and generate a timestamped polish checklist.

## Execution (Black-Box Script)
Run the standalone MIDI validator on the target song:

```powershell
.\.venv\Scripts\python.exe scripts\validate_midi.py ready_to_edit\<song_slug>\notes.mid --slug <song_slug> --config config.yaml --qa-json work\<song_slug>\qa_report.json --review-md ready_to_edit\<song_slug>\review_notes.md
```

(Exit code `0` = PASS with 0 fatal errors; exit code `1` = FAIL with one or more fatal MIDI errors.)

## Review & Reporting
1. Read `work/<song_slug>/qa_report.json` and `ready_to_edit/<song_slug>/review_notes.md` (and `work/<song_slug>/tempo_meta.json` / `vocals_qa.json` if present for extra context).
2. Present a concise QA summary to the user grouped by priority:
   - **Fatal Errors** (must fix before AddyMills' GH Toolkit compilation): TPB != 480, missing tracks, overlapping notes, vocal polyphony, vocal pitch outside 36–84, or notes outside Note 105 phrases.
   - **Timestamped Polish Items (`MM:SS`)**: low-confidence vocal words, pitch-clamped outliers, BPM drift segments, or unsanitized `ő`/`ű` glyphs.
3. Remind the user of the exact REAPER polish steps (check `stems/song.wav` against tempo grid, inspect flagged `MM:SS` markers on `PART VOCALS`, then export final `notes.mid`).
