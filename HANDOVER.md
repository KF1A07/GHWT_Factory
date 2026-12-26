# GHWT_Factory — Project Handover

> **Status (25 December 2026):** working and idle, no change half finished. 11 songs converted, checked and repaired; every `notes.mid` has 0 MIDI errors and 0 warnings; 214 tests pass. **No playtest of the repaired charts is on record.** Start with section 0.
>
> **Workspace Root:** `K:\PROJEKTEK\GUITAR_HERO`  
> **GUI URL (when launched via `Launch_GHWT_Factory.bat`):** `http://127.0.0.1:7860/`

---

## 0. Current Status and Next Steps (25 December 2026)

Development moves from Claude Code back to Antigravity (`agy`). Read `AGENTS.md`, then this section. `BUILD_STATUS.md` and `MORNING_HANDOFF.md` describe the first build on 23 December and are out of date.

**Verified on 25 December**
- `pytest`: 214 passed. This run hid the GPU (`CUDA_VISIBLE_DEVICES` empty); the GPU stages last ran on 24 December.
- `run_pipeline.py --check`: CUDA and packages fine, all 11 songs 6/6 stages done.
- `validate_midi.py` on all 11 charts: 0 errors, 0 warnings. All charts are unchanged since their last check (`quality.json` fingerprints match), and no repair was left unfinished.
- No pipeline or GUI server was running.

**Done on 24 December**
1. Self-check and repair for any song, run on all 11 real songs (section 3C has the scores).
2. Song language: text in other languages is no longer taken for Hungarian ("Song language" in section 3).
3. Game exports rebuilt for the five songs that had them: GHWT for Blahalouisiana, Esti Kornél, Omega, Pál Utcai Fiúk and Tame Impala; Clone Hero also for Omega and Tame Impala. The other six songs have never been exported.

**Open, in suggested order**
1. **Playtest.** The scores measure how well notes match the recording, not whether a chart is fun. Kiscsillag and Kispál changed the most. The exports passed the exporter's own check, but no try in a game is on record, and the notes inside the GHWT files were not compared with the charts. Copies already placed in a game folder are old; replace them from `ready_to_edit/<slug>/GHWT_MOD` or `CLONE_HERO`.
2. **`karan_aujla_ykwim` has the wrong lyrics and artist.** The audio is Yot Club, "YKWIM?" (English). Vocals score 13 and no alignment can fix that. The user was asked on 24 December and said **not now**, so ask before changing it. The fix: in EDIT set the artist to Yot Club, paste the right lyrics (or leave them empty and Whisper writes down what it hears, with mistakes), convert again. Do not export it before that.
3. **Kistehén vocals stayed at 67** after three new alignments. Listen around 0:30, 0:49, 2:34 and 3:31.
4. **Weakest instrument parts:** Tame Impala bass 49, 30Y guitar 50, Omega guitar 52. Omega bass and Tame Impala guitar could not be checked automatically.
5. **Languages other than Hungarian and English** have only been tested on text, not on a real recording.
6. **`AGENTS.md` section 3 still describes only English and Hungarian.** The language list, order and general syllabifier are in `scripts/languages.py` and section 3 below.

**Working rules that are easy to miss**
- Not a git repository, so there is no undo: copy files before changing them, and do not change real songs without the user's OK. Test on a copy.
- Run one pipeline or GPU job at a time, and do not edit `scripts/` while one runs: each stage is a new process and would pick up half-finished code.
- Raise `CHART_VERSION` (now 2, `scripts/common.py`) when stages 01-03 improve the charts. The language work did not raise it.
- A GUI window opened before 18:37 on 24 December runs the old server; restart it with `Launch_GHWT_Factory.bat`.

**Backups**

| Path | Holds |
| :--- | :--- |
| `work/<slug>/backup_before_selfcheck_<time>/` | each song before its repair |
| `OTHER/code_backup_before_selfcheck_20261224/` | code before the self-check work |
| `OTHER/code_backup_before_language_20261224/` | code before the language work |
| `OTHER/export_backup_before_rebuild_20261224/` | the old game exports |
| `OTHER/HANDOVER_before_20261225.md` | this file before this update |

---

## 1. Hard Environment & Safety Rules (Read `AGENTS.md` First!)

- **Hardware:** Windows 10 Pro 64-bit, Intel i7-7700K, 48 GB RAM, **NVIDIA GeForce GTX 1070 (8 GB VRAM, Pascal `sm_61`, Driver 581.57)**.
- **Python & Pinned Stack (`.venv`, Python `3.12.3`, `constraints.txt`):**
  - `torch==2.6.0+cu124`, `torchvision==0.21.0+cu124`, `torchaudio==2.6.0+cu124` — **NEVER upgrade to `cu128`/CUDA 13+**, which drop Pascal `sm_61` kernels.
  - `ctranslate2==4.5.0`, `faster-whisper==1.2.1`, `whisperx==3.4.5`, `demucs==4.1.0`, `setuptools<81` (`80.10.2`), `librosa==1.0.1`, `mido==1.3.3`, `pytest==9.2.0`.
- **Precision & VRAM Budget:**
  - Whisper / `faster-whisper` MUST use `compute_type="int8"` (fallback `"float32"`). **NEVER `"float16"`** on GTX 1070 (no Tensor Cores).
  - Run GPU stages sequentially in child subprocesses (`run_pipeline.py`) with `scripts.common.cleanup_gpu()` so peak VRAM stays `< 6 GB`.
- **Local Cache Storage:** Always call `scripts.common.bootstrap_env()` so `HF_HOME`, `TORCH_HOME`, and `XDG_CACHE_HOME` stay inside `K:\PROJEKTEK\GUITAR_HERO\.cache\` (~2.5+ GB cached; zero `C:` bloat).
- **Windows `ctranslate2==4.5.0` Destructor Guard:** In `scripts/03_chart_vocals.py`, `faster-whisper` models MUST be freed via `torch.cuda.synchronize()` + `wm.model.unload_model(to_cpu=False)` and kept in `_RETAINED_CT2_MODELS`, exiting CLI via `os._exit(rc)` to avoid the Windows Pascal CUDA C++ destructor `0xC0000409` (`3221226505`) crash.
- **Port `7860` Rule:** Never leave an agent-spawned `gui_server.py` running on port `7860` (it runs in a hidden desktop session and conflicts with the user's `Launch_GHWT_Factory.bat`). Note that `Launch_GHWT_Factory.bat` automatically detects changes to `gui_server.py` mtime and seamlessly restarts an older server via `POST /api/shutdown`.
- **No GUI-Only `pip install`s:** Never `pip install` desktop apps like `dvar0/autochart`. External charts drop in as `inbox/<slug>/instruments.mid` (`PrebuiltMidiAdapter`), and `FretformerOnnxAdapter` is the hook for future ONNX weights.
- **MIDI Spec (`notes.mid`):** Type 1, strictly **`ticks_per_beat=480`**, tracks: `TEMPO`, `EVENTS`, `PART GUITAR`, `PART BASS`, `PART DRUMS`, `PART VOCALS`. Zero overlapping same-pitch notes; strictly monophonic `PART VOCALS` clamped to MIDI `36–84` wrapped in Note `105` phrases.

---

## 2. Workspace Architecture Map

| Path | Responsibility |
| :--- | :--- |
| `run_pipeline.py` | Crash-resumable CLI orchestrator (`--check`, `--song <slug>`, `--force`, `--skip-gpu-models`, `--max-retries`, `--repair`, `--quality`). Runs each stage in an isolated subprocess tracked by `work/<slug>/manifest.json`. |
| `config.yaml` | Central settings: Demucs (`htdemucs_6s`), Whisper (`medium`, `int8`), Hungarian font sanitizer (`ő→ö`, `ű→ü`), and AutoChart-style gameplay controls (`chords_style`, `hopo_style`, `note_density`, `pattern_consistency`, `mark_solos`). |
| `scripts/00_intake.py` | Validates `inbox/<slug>/`, strips download/yt-dlp filename junk, expands Hungarian song-sheet quirks (`2x`/`4x`, `Refr A:` / `3X Refrén A`, `(x3)`, `(szóló)`, ellipses), writes Pydantic-validated `work/<slug>/blueprint.json`. |
| `scripts/01_stems_and_tempo.py` | Runs Demucs 6-stem separation (`vocals`, `guitar`, `bass`, `drums`, `other`, `song` normalized to 44.1 kHz / 16-bit WAV) + beat/tempo map -> `tempo.mid` + `tempo_meta.json`. |
| `scripts/02_chart_instruments.py` | Pluggable charter (`PrebuiltMidiAdapter`, `FretformerOnnxAdapter`, `LocalHeuristicCharter`). Audio-first multi-cue onset/pitch/sustain detector + Harmonix/RBN & AutoChart-inspired Guitar/Bass authoring + Easy→Expert reduction. |
| `scripts/03_chart_vocals.py` | Hungarian vocal charter: Demucs Vocal-RMS active chunking (replaces Silero VAD) + Whisper cross-attention DTW forced alignment (`ctranslate2.models.Whisper.align`) + Audio-First Lyric Reconciler + BPE→Hungarian syllable timing + `librosa.pyin` pitch & `+` slides. |
| `scripts/04_merge_and_validate.py` | Merges `TEMPO`, `EVENTS` (`[music_start]`, `[section ...]`, `[music_end]`, `[end]`), Guitar, Bass, Drums, and Vocals into `ready_to_edit/<slug>/notes.mid`, runs validator, writes `qa_report.json` + `review_notes.md`. |
| `scripts/05_build_reaper.py` | Generates plain-text REAPER project `<slug>.rpp` (all 6 stems + `notes.mid` + tempo map) AND GHWT:DE `song.ini` (font-sanitized Title/Artist, clean Checksum, Year, Genre). |
| `scripts/06_compile_ghwt.py` | Builds the playable GHWT:DE mod folder in `ready_to_edit/<slug>/GHWT_MOD/` (`--song` or `--all`). Run on demand, not part of a conversion. |
| `scripts/07_export_clone_hero.py` | Builds the Clone Hero / YARG song folder in `ready_to_edit/<slug>/CLONE_HERO/` (`--song` or `--all`). Run on demand. |
| `scripts/chart_quality.py`, `self_repair.py`, `vocal_words.py`, `vocal_merge.py` | Self-check and repair, see section 3C. |
| `scripts/vocal_audit.py`, `vocal_repeats.py` | Check vocal sync line by line; repeated lyric lines must sit as far apart as the recording repeats. |
| `scripts/sustain_tracker.py` | Sustain lengths, following the pitches that were struck instead of the stem's loudness. |
| `scripts/hu_syllabify.py` | Hungarian syllabifier preserving digraphs (`cs, dz, gy, ly, ny, sz, ty, zs`) & trigraph (`dzs`), hyphenation (`vi-`, `lág-`), `#` talkies, `+` pitch slides, and `ő→ö`/`ű→ü` font sanitizer. |
| `scripts/en_syllabify.py` | English syllabifier, and `detect_lyrics_language` (Hungarian, English or undecided). |
| `scripts/languages.py` | All languages other than Hungarian and English: Whisper codes and names, evidence that a text is in another language, and syllables by sound pattern. |
| `scripts/chord_analyzer.py` | Offline CQT chroma chord detector/verifier against user tabs + LRCLIB lyrics lookup + Hungarian filename parser (`30 y pécsi tánctanár` → `30Y — Pécsi tánctanár`). |
| `scripts/validate_midi.py` | Full GHWT/RB MIDI validator (`notes.mid` -> `QAReport`), `review_notes.md` renderer, and millisecond-accurate JSON serializer `extract_chart_for_preview()` (including HOPO flags & Solo spans) for the 3D highway previewer. |
| `scripts/export_bundle.py` | Creates portable ZIP archive (`Export_Shareable_Zip.bat`) for sharing to another Windows PC (excludes `.venv/` and personal songs; optional `--include-models`). |
| `gui_server.py` & `launch_gui.py` | Zero-dependency stdlib `ThreadingHTTPServer` (REST API + SSE live log stream + HTTP 206 byte-range stem streaming + fast `POST /api/pipeline/rechart/<slug>`). |
| `gui/{index.html,styles.css,app.js}` | Y2K skeuomorphic Hardware Deck GUI with 3 skins (`CHROME`, `OBSIDIAN`, `TENO OS`), whole-window drag-and-drop, 6-stem Web Audio mixer, live Hungarian syllabifier preview, Config Rack (`NOTE DENS`, `CHORD STYLE`, `HOPO FEEL`), and real-time **3D GHWT Highway & Vocal Pitch-Tube Previewer**. |
| `.agents/skills/` | 3 Antigravity skills: `ghwt-intake-parser`, `ghwt-song-runner`, `ghwt-qa-reviewer`. |
| `tests/` | `pytest` suite, 214 tests in 12 files plus `synthetic_fixture.py`. |
| `*.bat` | User-friendly Windows launchers: `Launch_GHWT_Factory.bat`, `Create_Desktop_Shortcut.bat`, `Setup_First_Time.bat`, `Export_Shareable_Zip.bat`. |

---

## 3. What Was Built & Verified (Summary of Major Upgrades)

### A. Guitar & Bass Gameplay System (`scripts/02_chart_instruments.py`)
Researched both **Harmonix/RBN/GHWT authoring standards** and **`https://app.autochart.org/`** (Fretformer 3):
- **Audio-First Multi-Cue Detection (`detect_multicue_note_onsets`):**
  - 4 cues: (1) Local-AGC spectral-flux attacks (quiet verses get equal sensitivity to loud choruses), (2) CQT harmonic flux (catches legato chord changes), (3) spectral-dominance-gated pitch-step transitions (catches walking basslines & hammer-ons without overtone spam), and (4) above-median 8th-note rhythm-grid strum fill for compressed distortion.
  - Adaptive `guitar.wav` + `other.wav` lead fusion (`_build_guitar_lead_signal`, captures Hammond organ/synth leads on *Omega — Gyöngyhajú lány*).
  - Low-end harmonic bass recovery (`_build_bass_signal`, extracts `38–240 Hz` when vintage mixes leave `bass.wav` RMS `< 0.012`).
  - `chords.txt` acts as a `+0.16` harmonic prior (`_build_harmonic_chord_prior`) while real stem audio drives exact note timing and chord changes.
- **Playability & Musical Consistency:**
  - **Continuous 5-Fret Melodic Contour (`map_pitches_to_5_frets`):** Eliminates modulo-12 `B → C` wraparound; repeated pitches stay on the same button, ascending riffs move up, descending riffs move down.
  - **Song-Wide Consistent Chord Voicing (`build_song_chord_voicing_map`):** Every occurrence of the same musical chord maps to ONE ergonomic 2-note grip ordered relative to the song tonic, plus compact 3-note chorus climax triads (`G+R+Y`, `R+Y+B`, `Y+B+O`) — **zero illegal `G+O` or `G+Y+O` stretches**.
  - **Whole-Song Structural Pattern Lock (`enforce_structural_pattern_consistency`):** Fretformer-3-inspired 48-dim bar chroma self-similarity matrix locking repeating 2-bar riffs & choruses to identical canonical fret grips.
  - **Authentic HOPOs, Sustains & Solos:** Emits Force HOPO (`101`/`89`) & Force Strum (`102`/`90`) (`build_hopo_and_strum_markers`), real stem-decay acoustic sustains (`_compute_acoustic_sustain_ticks`), instrumental Guitar Solos (`Note 103`, `detect_guitar_solo_sections`), and Solo-avoiding Star Power (`Note 116`).
- **Harmonix/RBN Easy → Medium → Hard → Expert Reduction (`_reduce_fret_difficulties`):**
  - **Beat-hierarchy priority pruning (`_select_musical_ticks`):** Never drops Beat 1 / bar downbeats for a pickup 16th-note.
  - **Contour-preserving lane reduction (`_remap_contour_lanes`):** Preserves UP/DOWN riff shapes when collapsing 5 → 4 (Medium) and 5 → 3 (Easy) frets.
  - **Distinct difficulty curve:**
    - **Easy (`60–62`):** 3 frets (`G–Y`), strictly single notes (0 chords), steady quarter-note groove, generous sustain release padding (`120` ticks).
    - **Medium (`72–75`):** 4 frets (`G–B`), dotted-8th/quarter groove (no continuous 8th-note spam), comfortable 2-note chords ONLY on strong half-bar beats (**never `G+B` stretch**).
    - **Hard (`84–88`):** 5 frets (`G–O`), 8th-note skeleton + isolated 16th-note single-note pickups (drops sustained 16th strum walls), max 2-note ergonomic chords (**never `G+O`**), propagates Force HOPO (`89`)/Strum (`90`).
    - **Expert (`96–100`):** Full 16th-note detail, 2-note & chorus 3-note climax chords, HOPO/Strum markers, and Guitar Solos.
- **AutoChart-Style GUI Controls & Fast Re-Chart:**
  - Config Rack exposes `NOTE DENS` (`0.6x–1.4x`), `CHORD STYLE` (`LOW / AUTO / HIGH`), and `HOPO FEEL` (`STRUMS / AUTO / HOPOs`).
  - `06 // GAME PREVIEW` includes **`↻ RE-CHART`** (`POST /api/pipeline/rechart/<slug>`) which saves settings and re-charts Guitar/Bass/Drums in ~10s while keeping Demucs stems & synced vocals intact, rendering bright white HOPO caps, chord-connector bars, and electric-cyan `★ GUITAR SOLO ★` highway glow.

### B. Hungarian Vocal Sync Engine (`scripts/03_chart_vocals.py`)
- Uses **Demucs Vocal-RMS active chunking** (`_detect_demucs_vocal_chunks`) + `faster-whisper` (`medium`, `int8`, `vad_filter=False, beam_size=2`) so slow ballads and choir outros (`La la la`) are never deleted by speech-only VAD.
- Uses **Whisper cross-attention DTW forced alignment** (`ctranslate2.models.Whisper.align`) + **Audio-First Lyric Reconciliation** (`reconcile_uncovered_audio_with_lyrics`) + sub-word BPE → Hungarian syllable mapping (`assign_syllable_times`) + acoustic silence trim & sustain-tail extension (`refine_words_acoustically`) so elongated chorus notes stay locked to the singer.

---

**Song language (24 December 2026):**
- Order: the user's choice (song editor / `meta.yaml`) → `config.yaml` → Hungarian or English if the lyrics *convincingly* are → the language Whisper hears, averaged over up to six 30 s stretches (`detect_sung_language`) → below 40 % the song gets the warning `vocal_language_uncertain` and the best guess is used.
- "Convincing" (`detect_lyrics_language`): enough of that language's own little words, more than any other language's, and no foreign letters. Otherwise it returns `None`.
- `meta.language_source` in `blueprint.json` is `user` or `text`. Blueprints without it hold old guesses that look like choices; they are judged again unless `meta.yaml` names a language.
- The word check listens for the language in the same way as the aligner.
- **Karan Aujla — YKWIM has the wrong lyrics.** `audio.mp3` is Yot Club, "YKWIM?" (English; see its tags); the lyrics and artist are Karan Aujla's song of the same name. Tests on copies, word check, lines recognised: old chart 1 of 67 checked as Hungarian; after realigning in the detected language (English) 3 of 68; without the lyrics file 15 of 15 (Whisper judging its own words, so only a sign that it can follow the singing). No alignment can repair this; the lyrics and artist must be replaced.
- Limit: Whisper writes Hindi, Punjabi, Russian etc. in their own script, so lyrics in Latin letters give it few matching words for those languages. Not tested on a real recording.

### C. Self-Check and Repair (December 2026)
Every conversion now ends with a loop that needs no AI and knows nothing about particular songs: **check → try alternatives → keep only what measures better → check again → undo if anything got worse**.

- **Start it:** automatic after a conversion or RE-CHART; `CHECK & REPAIR` (one song) and `CHECK & REPAIR ALL` in the manager; `run_pipeline.py --repair [--song <slug>]`; `--quality` checks without changing. "All" skips songs already checked by this version. CONVERT on a finished old song only offers the check, it changes nothing.
- **`scripts/chart_quality.py` (the judge):** scores beat timing, guitar, bass, drums and vocals 0-100 against the stems. It shares no code with the charter: attacks come from its own ~6 ms spectral-rise curve and are compared with chance. Where the audio gives no evidence the answer is "could not be checked", never a guess.
- **`scripts/vocal_words.py`:** asks Whisper whether each charted line fits its moment better than the song's other lines do. "La la la" is always undecided. Runs on the GPU in its own process.
- **`scripts/self_repair.py` (the loop):** issue → action:
  | Weak part | Tried |
  | :--- | :--- |
  | Beat timing | track the beats again; at 1.5x when hits only fit thirds of the beat; notes and vocals keep their real times |
  | Guitar | guitar / guitar+keys / keys (only if the user left the source on auto), then fewer / more notes (only if density is 1.0) |
  | Bass, drums | chart again; bass also with fewer / more notes |
  | Vocals | up to 3 differently seeded alignments, combined line by line (`scripts/vocal_merge.py`) |
- **Safety:** an alternative must win by 3 points (6 on unclear audio). Files are backed up to `work/<slug>/backup_before_selfcheck_<time>/`. The finished `notes.mid` is measured again and everything is put back if a part dropped by more than 2 points or a stage failed. An interrupted repair is undone on the next run (`repair_unfinished.json`). Hand-edited charts are only checked (`--force` overrides); with an imported `instruments.mid` only vocals may change.
- **Result:** `work/<slug>/quality.json` (scores before/after, actions, plain-language summary, fingerprint of `notes.mid`). `CHART_VERSION` in `scripts/common.py` marks what made a song: **raise it when stages 01-03 improve**, and the manager offers every older song for a refresh.
- The guitar source found best is stored as `checked_guitar_source` in `blueprint.json`, so the GHWT and Clone Hero exports route the same audio.
- **Charter faults found and fixed on the way:** beats sat 12-17 ms late; notes flipped between 16ths when a player steadily leads the beat; pattern lock copied rhythms that were not the same; the bass took pitch wobble for new notes; quiet fade-out lines were marked OFF.
- **Cannot be judged automatically:** which fret is right, whether beat 1 of the bar is right, half/double tempo, whether a chart is fun, soft synth pads, near-silent stems, nonsense syllables, and words when there is no `lyrics.txt`. The word check and the aligner both use Whisper, so they can share a blind spot.
- Export folders are not rebuilt by a repair; the manager marks them OUTDATED.

**Scores of the 11 real songs, before → after the repair on 24 December 2026** (`?` = could not be checked, all files 0 MIDI errors).

| Song | Beat timing | Guitar | Bass | Drums | Vocals |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 30Y — Pécsi Tánctanár | 27 → 87 | 40 → 50 | 46 → 68 | 41 → 86 | 92 → 92 |
| BLAHALOUISIANA — Szívemet kitépted | 97 → 97 | 57 → 73 | 57 → 74 | 91 → 91 | 100 → 100 |
| Esti Kornél — Téren | 98 → 98 | 46 → 69 | 50 → 72 | 90 → 90 | 100 → 100 |
| hiperkarma — Lidocain | 49 → 100 | 43 → 66 | 64 → 74 | 65 → 71 | 98 → 98 |
| Karan Aujla — YKWIM | 20 → 100 | 48 → 73 | 52 → 74 | 53 → 87 | 13 → 13 |
| Kiscsillag — Menetszél | 39 → 99 | 18 → 75 | 16 → 69 | 29 → 98 | 100 → 100 |
| Kispál és a Borz — Húsrágó Hídverő | 0 → 100 | 45 → 72 | 17 → 63 | 33 → 75 | 100 → 100 |
| Kistehén — Jó Csávó A Markó | 23 → 100 | 29 → 63 | 26 → 74 | 22 → 94 | 67 → 67 |
| Omega — Gyöngyhajú Lány | 82 → 98 | 42 → 52 | ? → ? | 82 → 82 | 93 → 93 |
| Pál Utcai Fiúk — Legelő | 94 → 99 | 35 → 58 | 41 → 68 | 95 → 94 | 99 → 99 |
| Tame Impala — Let It Happen | 89 → 99 | ? → ? | 42 → 49 | 89 → 89 | 93 → 93 |

A song takes 1-4 minutes; one with doubtful vocals up to about 17, because each new alignment takes about 4.

---

## 4. First 6 Real Songs (audit from before the self-check; note counts are historic)

All 6 songs in `ready_to_edit/` were freshly re-charted and validated with **0 MIDI errors, 0 MIDI warnings, 0 illegal `G+O` stretches, 0 illegal Medium `G+B` stretches, and 0 Easy chords**:

| Song Slug (`dur`) | Part | Easy | Medium | Hard | Expert | Chords (2n / 3n) | Exp HOPOs | Solos | Sustains |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `omega_gyongyhaju_lany` (`349.4s`) | Guitar | 551 (`1.58/s`) | 691 (`1.98/s`) | 1096 (`3.14/s`) | 1265 (`3.62/s`) | 389 / 8 | 100 | 3 | 181 |
| | Bass | 602 (`1.72/s`) | 749 (`2.14/s`) | 1470 (`4.21/s`) | 1733 (`4.96/s`) | — | 323 | 0 | 75 |
| `hiperkarma_lidocain` (`329.0s`) | Guitar | 537 (`1.63/s`) | 635 (`1.93/s`) | 974 (`2.96/s`) | 1021 (`3.10/s`) | 193 / 27 | 78 | 1 | 255 |
| | Bass | 452 (`1.37/s`) | 574 (`1.74/s`) | 995 (`3.02/s`) | 1064 (`3.23/s`) | — | 66 | 0 | 123 |
| `kispal_es_a_borz_husrago_hidvero` (`183.9s`) | Guitar | 249 (`1.35/s`) | 335 (`1.82/s`) | 630 (`3.43/s`) | 803 (`4.37/s`) | 211 / 0 | 106 | 2 | 6 |
| | Bass | 232 (`1.26/s`) | 290 (`1.58/s`) | 623 (`3.39/s`) | 851 (`4.63/s`) | — | 117 | 0 | 8 |
| `kistehen_jo_csavo_a_marko` (`306.5s`) | Guitar | 304 (`0.99/s`) | 382 (`1.25/s`) | 664 (`2.17/s`) | 800 (`2.61/s`) | 201 / 6 | 88 | 0 | 70 |
| | Bass | 245 (`0.80/s`) | 306 (`1.00/s`) | 631 (`2.06/s`) | 838 (`2.73/s`) | — | 128 | 0 | 7 |
| `30y_-_p_csi_t_nctan_r_u4gtxe6tmzs` (`298.0s`) | Guitar | 301 (`1.01/s`) | 383 (`1.29/s`) | 644 (`2.16/s`) | 762 (`2.56/s`) | 222 / 3 | 83 | 0 | 107 |
| | Bass | 216 (`0.72/s`) | 270 (`0.91/s`) | 519 (`1.74/s`) | 606 (`2.03/s`) | — | 52 | 0 | 24 |
| `kiscsillag_-_menetsz_l` (`158.1s`) | Guitar | 218 (`1.38/s`) | 271 (`1.71/s`) | 541 (`3.42/s`) | 644 (`4.07/s`) | 135 / 0 | 85 | 4 | 0 |
| | Bass | 221 (`1.40/s`) | 269 (`1.70/s`) | 550 (`3.48/s`) | 793 (`5.02/s`) | — | 94 | 0 | 18 |

---

## 5. Essential Commands (Windows PowerShell 5.1)

```powershell
# Launch Desktop Hardware Deck GUI (auto-upgrades stale port 7860 server if gui_server.py changed)
.\Launch_GHWT_Factory.bat

# Run full test suite 
.\.venv\Scripts\python.exe -m pytest -v

# Dry-run environment & CUDA verification
.\.venv\Scripts\python.exe run_pipeline.py --check

# Run full pipeline on one song (resumes from manifest; add --force to redo all stages)
.\.venv\Scripts\python.exe run_pipeline.py --song <slug>

# Fast re-chart ONLY Guitar/Bass/Drums + merge + REAPER (~10s, keeps stems & vocals)
.\.venv\Scripts\python.exe scripts\02_chart_instruments.py --song <slug>; .\.venv\Scripts\python.exe scripts\04_merge_and_validate.py --song <slug>; .\.venv\Scripts\python.exe scripts\05_build_reaper.py --song <slug>

# Check finished songs against their recordings and repair weak parts (add --song <slug> for one)
.\.venv\Scripts\python.exe run_pipeline.py --repair

# Validate a MIDI chart
.\.venv\Scripts\python.exe scripts\validate_midi.py ready_to_edit\<slug>\notes.mid

# Build playable game folders from a finished chart
.\.venv\Scripts\python.exe scripts\06_compile_ghwt.py --song <slug>
.\.venv\Scripts\python.exe scripts\07_export_clone_hero.py --song <slug>

# Export clean portable ZIP for a friend (no .venv, no personal songs)
.\Export_Shareable_Zip.bat
```

---

## 6. Ideas for Later

1. **Interactive Play / Quick-Edit Mode in `06 // GAME PREVIEW`:**
   - Add optional keyboard play-testing (`A/S/D/F/G` + `Space` strum, or `1-5` all-taps) directly on the 3D highway canvas so the user can *feel* Easy→Expert playability before opening REAPER.
   - Add bar-level click/drag note editing or region re-charting (AutoChart-style inpainting: "re-chart bars 24–32 with `CHORD STYLE = HIGH`").
2. **Neural Instrument Charting (`FretformerOnnxAdapter`):**
   - Wire open/exported Fretformer 3 or Basic-Pitch-compatible ONNX/PyTorch guitar & bass onset/pitch transcription weights into `FretformerOnnxAdapter` (`scripts/02_chart_instruments.py`) for even sharper polyphonic riff transcription on dense distorted rock mixes.
3. **Drums Gameplay Overhaul (`_chart_drums` in `scripts/02_chart_instruments.py`):**
   - Bring `PART DRUMS` up to the same gameplay tier as Guitar/Bass: smarter kick/snare/hi-hat/tom separation, repeating groove pattern consistency across verses/choruses, Pro Drums cymbal markers (`110/111/112`), drum fills, and refined Easy→Expert playability.
4. **Bass Open-Note (GHWT Purple Open Bar) & Sustain Polish:**
   - Add optional GHWT open-bass note (`Force Open` / lane marker) for low open-E/D chugs and verify sustain durations on fast punk/alt-rock songs (`kispal`, `kiscsillag`).
