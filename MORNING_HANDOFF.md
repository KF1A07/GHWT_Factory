# GHWT_Factory — Morning Handoff

Your local-first **Guitar Hero World Tour: Definitive Edition (GHWT:DE)** charting pipeline is built, GPU-verified on your GTX 1070, and ready for real Hungarian alternative rock tracks.

---

## 1. Verified Environment & Installed Versions

- **Workspace Root:** `K:\PROJEKTEK\GUITAR_HERO`
- **Virtual Environment:** `K:\PROJEKTEK\GUITAR_HERO\.venv` (`Python 3.12.3`)
- **FFmpeg:** `9.0.2` on PATH
- **GPU & CUDA Verification:**
  - Device: **NVIDIA GeForce GTX 1070** (8 GB VRAM, Pascal `sm_61`, Driver 581.57)
  - `torch.cuda.is_available()`: **`True`**
  - `512x512` CUDA tensor matmul test on `cuda:0`: **PASS**
  - End-to-end GPU smoke test (`_smoke_test`):
    - Demucs `htdemucs_6s` ran on `cuda` in **20.4s** (detected `120.19 BPM` on a 120 BPM test track)
    - WhisperX Hungarian (`hu`) wav2vec2 forced alignment ran on `cuda` (`compute_type="int8"` safe for Pascal `sm_61`)
    - `scripts/validate_midi.py` passed with **0 fatal errors**
    - `pytest -v`: **22/22 unit & integration tests passed**

### Key Package Versions (Pinned via `constraints.txt`)
| Package | Version | Role |
| :--- | :--- | :--- |
| `torch` | `2.6.0+cu124` | Pascal `sm_61` CUDA runtime (pinned) |
| `torchvision` | `0.21.0+cu124` | PyTorch vision dependency (pinned) |
| `torchaudio` | `2.6.0+cu124` | Audio I/O & wav2vec2 alignment (pinned) |
| `demucs` | `4.1.0` | 6-stem separation (`htdemucs_6s` / `htdemucs_ft`) |
| `whisperx` | `3.4.5` | Hungarian forced alignment & ASR (`hu`) |
| `faster-whisper` / `ctranslate2` | `1.2.1` / `4.4.0` | `int8` inference backend (no `float16` on Pascal) |
| `transformers` / `onnxruntime` | `5.27.1` / `1.32.0` | Alignment models & future Fretformer ONNX hook |
| `librosa` / `soundfile` / `scipy` | `1.0.1` / `0.14.0` / `1.18.1` | Beat tracking, pYIN F0 pitch, DSP & WAV export |
| `mido` / `pretty_midi` | `1.3.3` / `0.2.11.post0` | 480 TPB GHWT/RB MIDI authoring & validation |
| `pydantic` / `PyYAML` / `mutagen` | `2.14.4` / `6.0.5` / `1.48.1` | Blueprint schema, config, audio tag reading |
| `pytest` | `9.2.0` | Test suite |

---

## 2. Storage, Fallbacks & First-Run Notes

- **Zero `C:` Drive Bloat:** `.env` and `scripts/common.py` route `HF_HOME`, `TORCH_HOME`, and `XDG_CACHE_HOME` into `K:\PROJEKTEK\GUITAR_HERO\.cache\`. About **2.46 GB** of weights (`htdemucs_6s` + Hungarian wav2vec2 aligner) are already downloaded and cached there.
- **First-Run Weight Downloads:**
  - Songs **with `lyrics.txt`**: Demucs `htdemucs_6s` and the Hungarian forced-alignment model are **already cached locally** — no extra multi-GB download needed.
  - Songs **without `lyrics.txt`** (ASR fallback): WhisperX `medium` (~1.5 GB) will download once into `./.cache/huggingface/` on your first lyrics-less run.
  - Optional: setting `HF_TOKEN` in `.env` speeds up HuggingFace Hub downloads and removes unauthenticated rate-limit notices.
- **`basic-pitch` Note:** `basic-pitch` requires `numpy<2` and fails to build on Python 3.12 (`pkgutil.ImpImporter` removed). Instead, vocal pitch extraction uses `librosa.pyin` (CPU, zero VRAM contention) and local instrument charting uses `librosa` onset + CQT chroma + `chords.txt` guidance.
- **External Instrument Charts / Autochart / Fretformer:**
  - If you pre-chart guitar/bass/drums externally (e.g. via Autochart or Moonscraper), simply drop `instruments.mid` into `inbox/<song_slug>/` — Stage 02 (`PrebuiltMidiAdapter`) will automatically import and normalize it instead of regenerating.
  - A ready-to-wire `FretformerOnnxAdapter` hook is defined in `scripts/02_chart_instruments.py` (`config.yaml` -> `instruments.backend: "fretformer_onnx"`).
- **Hungarian Font Sanitizer:** Enabled by default (`vocals.sanitize_hungarian_fonts: true` in `config.yaml`), mapping `ő -> ö`, `ű -> ü`, `Ő -> Ö`, `Ű -> Ü`. Toggle to `false` if your GHWT:DE theme uses a full Hungarian font table.

---

## 3. Your 3-Step Workflow for Your First Real Song

### Step 1 — Drop your song into `inbox/<song_slug>/`
Create a folder such as `inbox/kispál_és_a_borz_-_ha_az_életben/` (avoid spaces if convenient, e.g. `inbox/kispal_ha_az_eletben/`) and place inside:
- `audio.flac` (or `audio.wav` / `audio.mp3`) — **REQUIRED**
- `lyrics.txt` — *OPTIONAL* (plain Hungarian lyrics; prefix spoken/shouted lines with `#`)
- `chords.txt` — *OPTIONAL* (Ultimate Guitar / Gitártab chord sheet with `[Verse 1]`, `[Chorus]`, etc.)
- `meta.yaml` — *OPTIONAL* (`artist`, `title`, `year`, `genre`)
- `instruments.mid` — *OPTIONAL* (pre-generated Guitar/Bass/Drums chart to merge)

### Step 2 — Run the pipeline (CLI or Y2K Skeuomorphic Hardware Deck GUI)
- **Option A — Skeuomorphic Hardware Deck GUI (Recommended):**
  Double-click **`Launch_GHWT_Factory.bat`** (or run `.\.venv\Scripts\python.exe launch_gui.py`).
  It opens a standalone desktop hardware deck (`http://127.0.0.1:7860`) featuring:
  - **3 Y2K Hardware Skins:** `CHROME` (Winamp MMD3 brushed silver & cobalt), `OBSIDIAN` (matte black anodized & molten red), and `TENO OS` (bolted industrial steel & cyan/green CRT).
  - **Drag-and-Drop Audio Orb + Inbox Loader:** Drop `.flac`/`.wav`/`.mp3` directly onto the glowing CRT orb or use Tab `02 // INBOX LOADER` with live Hungarian syllabifier & `ő -> ö` preview.
  - **6-Stage Patchbay & Rotary Config Rack:** Live LED stage status, energized patch cables, and tactile rotary knobs wired directly to `config.yaml`.
  - **Live 6-Stem Web Audio Mixer & Clickable QA Review:** Audition separated `VOX`, `GTR`, `BASS`, `DRUM`, `OTHR`, and `MIX` stems with recessed vertical faders — click any `[MM:SS]` timestamp in Tab `03 // QA REVIEW` to seek and auto-solo that stem right at the flagged moment.
  - **One-Click `OPEN REAPER`** and **`OPEN FOLDER`** hardware buttons.
- **Option B — CLI / Antigravity Skill:**
  Run from the repo root (or invoke the Antigravity skill `/ghwt-song-runner`):
  ```powershell
  .\.venv\Scripts\python.exe run_pipeline.py
  ```
  *(Or target a single song: `.\.venv\Scripts\python.exe run_pipeline.py --song <song_slug>`.)*

Each stage runs in an isolated subprocess for GTX 1070 VRAM safety and saves progress in `work/<song_slug>/manifest.json`. If anything is interrupted, re-running the same command resumes automatically from the last unfinished stage.

### Step 3 — Open in REAPER, polish, and compile for GHWT:DE
Open `ready_to_edit\<song_slug>\<song_slug>.rpp` in **REAPER**:
1. Check `ready_to_edit\<song_slug>\review_notes.md` for any exact `MM:SS` timestamps flagged (BPM drift, low-confidence Hungarian vocal words, or pitch outliers).
2. All 6 normalized 44.1 kHz / 16-bit WAV stems (`stems/vocals.wav`, `guitar.wav`, `bass.wav`, `drums.wav`, `other.wav`, plus muted reference `song.wav`) and all MIDI tracks (`EVENTS`, `PART GUITAR`, `PART BASS`, `PART DRUMS`, `PART VOCALS`) are pre-loaded on the song's tempo map.
3. After polishing in REAPER, export `notes.mid`, re-verify with `.\.venv\Scripts\python.exe scripts\validate_midi.py ready_to_edit\<song_slug>\notes.mid` (or invoke `/ghwt-qa-reviewer`), and compile into GHWT:DE using **AddyMills' GH Toolkit**.
