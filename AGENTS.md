# GHWT_Factory — Workspace Agent Rules

Always follow these operational, hardware, and Guitar Hero World Tour: Definitive Edition (GHWT:DE) authoring constraints when working in this repository.

## 1. Hardware, Pascal (`sm_61`) & VRAM Discipline
- **GPU:** NVIDIA GeForce GTX 1070 (8 GB VRAM, Pascal `sm_61`).
- **PyTorch Pinning:** ALWAYS keep `torch==2.6.0+cu124`, `torchvision==0.21.0+cu124`, `torchaudio==2.6.0+cu124` (enforced via `constraints.txt`). Never upgrade to `cu128` or CUDA 13+ wheels, which drop Pascal `sm_61` kernel images.
- **WhisperX / CTranslate2 Precision:** ALWAYS use `compute_type="int8"` (fallback `"float32"`). **NEVER use `"float16"`** on GTX 1070 (Pascal lacks Tensor Cores).
- **Sequential VRAM Budget (< 6 GB peak):** Never run two GPU models concurrently. `run_pipeline.py` isolates every stage in its own child Python subprocess, and GPU scripts (`01_stems_and_tempo.py`, `03_chart_vocals.py`) MUST delete models and call `scripts.common.cleanup_gpu()` (`gc.collect()` + `torch.cuda.empty_cache()`).
- **Local Cache Storage:** Never let HuggingFace or PyTorch weights cache on `C:`. Always call `scripts.common.bootstrap_env()` (or load `.env`) so `HF_HOME`, `TORCH_HOME`, and `XDG_CACHE_HOME` resolve inside `./.cache/`.

## 2. GHWT / Rock Band MIDI Specification (`notes.mid`)
- **Format & Resolution:** Standard MIDI File Type 1, strictly **480 ticks per beat (`ticks_per_beat=480`)**.
- **Required Track Names:**
  - Track 0: `TEMPO` (`set_tempo` + `time_signature` meta-events)
  - `EVENTS` (`[music_start]`, `[section <name>]`, `[music_end]`, `[end]`)
  - `PART GUITAR`, `PART BASS`, `PART DRUMS`, `PART VOCALS`
- **Instrument Note Pitches:**
  - `PART GUITAR` & `PART BASS`:
    - Expert: `96` (G), `97` (R), `98` (Y), `99` (B), `100` (O) | Star Power: `116`
    - Hard: `84–88` | Medium: `72–75` (4 frets) | Easy: `60–62` (3 frets)
  - `PART DRUMS`:
    - Expert: `96` (Kick), `97` (Red/Snare), `98` (Yellow/Hi-Hat), `99` (Blue/Ride-Tom), `100` (Green/Crash-Tom) | Star Power: `116`
    - Hard: `84–88` | Medium: `72–76` | Easy: `60–64`
- **No Illegal Notes:** Zero overlapping notes on the same MIDI pitch within any track; zero zero-length/negative-length notes.

## 3. Multi-Language Vocal Authoring Rules (`PART VOCALS` — English & Hungarian)
- **Language:** Default `vocals.language` in `config.yaml` is `"auto"` (auto-detects English `en` vs Hungarian `hu` from `lyrics.txt` or directly from vocal audio via Whisper; overridable globally or per-song in `inbox/<slug>/meta.yaml` via `language: auto | en | hu`). Prefer forced alignment against `lyrics.txt` when present; fall back to Whisper ASR when absent.
- **Syllabification (`scripts/hu_syllabify.py` & `scripts/en_syllabify.py`):**
  - Dispatch via `syllabify_word(word, language)` so Hungarian songs use `syllabify_hungarian_word` (keeping digraphs `cs`, `dz`, `gy`, `ly`, `ny`, `sz`, `ty`, `zs` & trigraph `dzs` intact) and English songs use `syllabify_english_word` (handling vowel digraphs, silent `-e`/`-ed`/`-es`, syllabic `-le`, `-tion`/`-sion`, and contractions like `don't`/`didn't`/`gonna`).
  - Split multi-syllable words with trailing hyphens (`vi-`, `lág-`, `vé-`, `ge` / `beau-`, `ti-`, `ful`).
  - Preserve `#` talkie markers on spoken/shouted/whispered lines (`#` is always the final character: `vi-#`, `ge#` / `To-#`, `ge-#`, `ther#`).
  - Emit `+` pitch-slide notes when voiced F0 shifts `>= 2` semitones within a syllable (`>= 0.16s`).
- **GHWT Font Sanitizer:** When `vocals.sanitize_hungarian_fonts: true` in `config.yaml`, map `ő -> ö`, `ű -> ü`, `Ő -> Ö`, `Ű -> Ü` and smart/curly quotes (`’ -> '`, `“” -> "`) to GHWT-safe ASCII glyphs.
- **Range & Phrases:** Clamp vocal melody pitches strictly into MIDI `36–84`. `PART VOCALS` MUST be strictly monophonic. Wrap phrases in non-overlapping MIDI Note `105` whenever silence exceeds `1.5s`.

## 4. Pipeline, Crash Safety & Verification
- Every song maintains `work/<slug>/manifest.json` (`pending` | `running` | `done` | `failed`). Completed stages are skipped automatically unless `--force` is passed.
- **Pluggable Instrument Charting:** Never `pip install` GUI-only desktop tools (e.g. `dvar0/autochart`). Drop external `instruments.mid` in `inbox/<slug>/` or plug into `FretformerOnnxAdapter` in `scripts/02_chart_instruments.py`.
- **Test & Validation Commands:**
  - Run unit & integration tests: `.\.venv\Scripts\python.exe -m pytest -v`
  - Dry-run check: `.\.venv\Scripts\python.exe run_pipeline.py --check`
  - Validate MIDI: `.\.venv\Scripts\python.exe scripts\validate_midi.py ready_to_edit\<slug>\notes.mid`
