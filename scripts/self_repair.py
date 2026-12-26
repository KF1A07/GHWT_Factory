"""Check a finished song against its own recording, try to repair what is weak, and check again.

    check -> build a few alternatives for each weak part -> measure them the same way -> keep only a
    part that really scores better -> merge -> check the finished file -> undo everything if any part got worse

Runs at the end of a conversion and on demand (`run_pipeline.py --repair`, or the song manager). It knows
nothing about individual songs: every alternative is a general setting, and `chart_quality.py`, which
shares no code with the charter, decides. The result is `work/<slug>/quality.json`.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mido
import yaml

from scripts.chart_quality import (
    INSTRUMENTS,
    SongEvidence,
    assess_instrument,
    assess_timing,
    assess_vocals,
    mmss_list,
)
from scripts.common import (
    CHART_VERSION,
    PROJECT_ROOT,
    QUALITY_FILE,
    SongBlueprint,
    TempoGrid,
    bootstrap_env,
    file_fingerprint,
    load_config,
    load_manifest,
    quality_state,
    resolve_paths,
    utc_now_iso,
)
from scripts.vocal_merge import merge_vocals

PARTS = ("timing", "guitar", "bass", "drums", "vocals")
# Points (of 100) an alternative must win by; measurements on unclear audio wobble more
MARGIN = {"high": 3, "low": 6, "none": 101}
# A finished part may not score lower than this below where it started
TOLERANCE = 2
WORKERS = 4
WORK_FILES = (
    "tempo.mid", "tempo_meta.json", "instruments_charted.mid", "guitar_source.json", "vocals.mid",
    "vocals_qa.json", "transcribed_lyrics.txt", "blueprint.json", "manifest.json", "qa_report.json", QUALITY_FILE,
)  # fmt: skip


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _track(midi_path: Path, name: str) -> Optional[mido.MidiTrack]:
    for track in mido.MidiFile(str(midi_path), charset="latin-1").tracks:
        if (track.name or "").strip().upper() == name:
            return track
    return None


def _score(result: Dict[str, Any]) -> float:
    return -1.0 if result.get("score") is None else float(result["score"])


def is_better(new: Dict[str, Any], old: Dict[str, Any], margin: Optional[int] = None) -> bool:
    """An alternative wins only on evidence, and by more than measuring noise."""
    if new.get("score") is None:
        return False
    if old.get("score") is None:
        return False
    if margin is None:
        margin = max(MARGIN[new["confidence"]], MARGIN[old["confidence"]])
    return new["score"] >= old["score"] + margin


def not_understood(vocals: Dict[str, Any]) -> bool:
    """True when so few lines are recognised that the language or the lyrics, not the timing, is the problem."""
    return vocals.get("lines_checked", 0) >= 10 and vocals["lines_right"] < 0.3 * vocals["lines_checked"]


# ---------------------------------------------------------------------------
# Jobs run in worker processes
# ---------------------------------------------------------------------------


def _limit_threads() -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"


def _tempo_job(stems: str, tempo_cfg: Dict[str, Any], ratio: float) -> Dict[str, Any]:
    import soundfile as sf

    stage = importlib.import_module("scripts.01_stems_and_tempo")
    song, sr = sf.read(str(Path(stems) / "song.wav"), dtype="float32", always_2d=True)
    drums_wav = Path(stems) / "drums.wav"
    drums = sf.read(str(drums_wav), dtype="float32", always_2d=True)[0] if drums_wav.is_file() else song
    return stage.detect_tempo_and_beats(
        song,
        drums,
        sr,
        min_bpm=float(tempo_cfg.get("min_bpm", 60.0)),
        max_bpm=float(tempo_cfg.get("max_bpm", 200.0)),
        drift_warn_percent=float(tempo_cfg.get("drift_warn_percent", 4.0)),
        tempo_ratio=ratio,
    )


def _chart_job(
    part: str, stems: str, tempo_meta: Dict[str, Any], blueprint_json: str, inst_cfg: Dict[str, Any], out: str
) -> Tuple[str, Optional[float]]:
    """Chart one instrument with the normal charter into its own small MIDI file."""
    stage = importlib.import_module("scripts.02_chart_instruments")
    charter = stage.LocalHeuristicCharter()
    blueprint = SongBlueprint.model_validate_json(blueprint_json)
    tpb = int(inst_cfg.get("ticks_per_beat", 480))
    grid = TempoGrid(tempo_meta, tpb=tpb)
    sub, star = int(inst_cfg.get("grid_subdivision", 16)), bool(inst_cfg.get("generate_star_power", True))
    if part == "drums":
        track = charter._chart_drums(Path(stems), grid, sub, star)
    else:
        make = charter._chart_guitar if part == "guitar" else charter._chart_bass
        track = make(Path(stems), grid, blueprint, sub, star, inst_cfg=inst_cfg)
    importlib.import_module("scripts.01_stems_and_tempo").write_tempo_midi(tempo_meta, Path(out), tpb=tpb)
    mid = mido.MidiFile(out)
    mid.tracks.append(track)
    mid.save(out)
    return out, getattr(charter, "synth_share", None)


# ---------------------------------------------------------------------------
# One song
# ---------------------------------------------------------------------------


class SongRepair:
    def __init__(self, slug: str, config_path: Optional[Path] = None, use_gpu: bool = True) -> None:
        self.slug = slug
        self.config_path = config_path
        self.cfg = load_config(config_path)
        self.paths = resolve_paths(self.cfg)
        self.work = self.paths["work"] / slug
        self.ready = self.paths["ready_to_edit"] / slug
        self.stems = self.ready / "stems"
        self.notes = self.ready / "notes.mid"
        self.tmp = self.work / ".repair"
        self.use_gpu = use_gpu
        self.blueprint = SongBlueprint.model_validate_json((self.work / "blueprint.json").read_text(encoding="utf-8"))
        self.tempo_meta = _read_json(self.work / "tempo_meta.json")
        self.evidence = SongEvidence(self.stems)
        self.inst_cfg = dict(self.cfg.get("instruments", {}))
        self.actions: List[Dict[str, Any]] = []
        self.word_checks: Dict[str, List[Dict[str, Any]]] = {}
        self._began = time.perf_counter()

    def _elapsed(self) -> str:
        return f"{time.perf_counter() - self._began:.0f}s"

    # -- checking ----------------------------------------------------------

    def check_words(self, midis: Sequence[Path]) -> None:
        """Listen to the vocals with Whisper once and judge the words of each file (GPU, own process)."""
        todo = [m for m in midis if str(m) not in self.word_checks]
        if not self.use_gpu or not todo:
            return
        self.tmp.mkdir(parents=True, exist_ok=True)
        out = self.tmp / "words.json"
        out.unlink(missing_ok=True)
        if self._script("vocal_words.py", "--midi", *map(str, todo), "--out", str(out)):
            self.word_checks.update(_read_json(out))
        else:
            print("  [CHECK] The word check could not run; vocals are judged on timing only.")

    def assess(self, midi: Path, words_from: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
        found = {"timing": assess_timing(self.tempo_meta, self.evidence)}
        for part in INSTRUMENTS:
            found[part] = assess_instrument(part, midi, self.evidence)
        found["vocals"] = assess_vocals(midi, self.stems, self.word_checks.get(str(words_from or midi)))
        return found

    def edited_by_hand(self) -> bool:
        """True when the finished chart is no longer what the pipeline wrote."""
        for name, source in [(p, "instruments_charted.mid") for p in INSTRUMENTS.values()] + [("PART VOCALS", "vocals.mid")]:
            made, final = _track(self.work / source, name), _track(self.notes, name)
            strip = lambda t: [str(m) for m in t or [] if m.type != "end_of_track"]  # noqa: E731
            if strip(made) != strip(final):
                return True
        rpp = self.ready / f"{self.slug}.rpp"
        built = load_manifest(self.paths["work"], self.slug).stages["05_build_reaper"].completed_at
        return bool(rpp.is_file() and built and rpp.stat().st_mtime > datetime.fromisoformat(built).timestamp() + 120)

    # -- alternatives ------------------------------------------------------

    def improve_timing(self, pool: ProcessPoolExecutor, now: Dict[str, Any]) -> bool:
        """Track the beats again if that can help. Returns True when `self.tempo_meta` was replaced."""
        old_tracker = int(self.tempo_meta.get("chart_version") or 0) < CHART_VERSION
        jobs = [1.0] if old_tracker else []
        # Hits that only fit thirds of the beat mean the beat clock runs at 2/3 of the real speed
        if now.get("triple_share", 0.0) >= 0.5:
            jobs.append(1.5)
        if now["verdict"] == "poor":
            jobs = [1.0, 1.5, 2.0 / 3.0]
        if not jobs:
            return False
        tempo_cfg = self.cfg.get("tempo", {})
        best, best_meta = now, None
        done = list(pool.map(_tempo_job, [str(self.stems)] * len(jobs), [tempo_cfg] * len(jobs), jobs))
        if len(done) == 1 and assess_timing(done[0], self.evidence).get("triple_share", 0.0) >= 0.5:
            done.append(_tempo_job(str(self.stems), tempo_cfg, 1.5))
        for meta in done:
            got = assess_timing(meta, self.evidence)
            if is_better(got, best):
                best, best_meta = got, meta
        if best_meta is None:
            return False
        for key in ("backend", "stem_durations"):
            if key in self.tempo_meta:
                best_meta[key] = self.tempo_meta[key]
        self._log("timing", now, best, f"tracked the beats again ({self.tempo_meta.get('global_bpm')} -> {best_meta['global_bpm']} BPM)")
        self.tempo_meta = best_meta
        return True

    def improve_instruments(
        self, pool: ProcessPoolExecutor, now: Dict[str, Dict[str, Any]], parts: Sequence[str], any_gain: bool
    ) -> Dict[str, Dict[str, Any]]:
        """Chart the weak instruments with a few general settings; returns the winners by part."""
        user = str(self._requested_source())
        levels = _read_json(self.work / "guitar_source.json")
        default = float(self.inst_cfg.get("note_density", 1.0))
        blueprint = self.blueprint.model_dump_json()

        def settings(**change: Any) -> Dict[str, Any]:
            return {**self.inst_cfg, **change}

        first: List[Tuple[str, Dict[str, Any]]] = []
        if "guitar" in parts:
            sources = [user] if user != "auto" else ["guitar", "mix"]
            if user == "auto" and float(levels.get("other_rms", 1.0)) >= 0.01:
                sources.append("synth_keys")
            first += [("guitar", settings(guitar_source=s)) for s in sources]
        if "bass" in parts:
            first.append(("bass", settings()))
        if "drums" in parts:
            first.append(("drums", settings()))
        tried = self._chart_all(pool, first, blueprint)
        # Only the note density the user has not chosen themself is open for change
        second = []
        if abs(default - 1.0) < 1e-6:
            for part in ("guitar", "bass"):
                mine = [t for t in tried if t["part"] == part]
                if mine:
                    top = max(mine, key=lambda t: _score(t["result"]))
                    second += [(part, {**top["settings"], "note_density": d}) for d in (0.7, 1.3)]
        tried += self._chart_all(pool, second, blueprint)

        winners: Dict[str, Dict[str, Any]] = {}
        for part in parts:
            mine = [t for t in tried if t["part"] == part]
            best: Optional[Dict[str, Any]] = None
            for t in mine:
                # Earlier entries are the plainer settings, so a later one must earn its place
                if t["result"].get("score") is not None and (best is None or is_better(t["result"], best["result"])):
                    best = t
            if best and is_better(best["result"], now[part], 0 if any_gain else None):
                chosen = best["settings"]
                what = f"charted again from {_SOURCES[chosen['guitar_source']]}" if part == "guitar" else "charted again"
                if float(chosen.get("note_density", 1.0)) != default:
                    what += ", fewer notes" if float(chosen["note_density"]) < default else ", more notes"
                self._log(part, now[part], best["result"], what)
                winners[part] = best
        return winners

    def _chart_all(self, pool: ProcessPoolExecutor, jobs: Sequence[Tuple[str, Dict[str, Any]]], blueprint: str) -> List[Dict[str, Any]]:
        running = []
        for part, conf in jobs:
            self._made = getattr(self, "_made", 0) + 1
            out = self.tmp / f"{part}_{self._made}.mid"
            running.append((part, conf, pool.submit(_chart_job, part, str(self.stems), self.tempo_meta, blueprint, conf, str(out))))
        done = []
        for part, conf, job in running:
            midi, share = job.result()
            done.append({"part": part, "settings": conf, "midi": Path(midi), "synth_share": share, "result": assess_instrument(part, Path(midi), self.evidence)})
        return done

    def improve_vocals(self, now: Dict[str, Any]) -> Optional[Path]:
        """Align the words again in up to three different passes and combine their best-supported lines.

        Returns a folder with better vocal files, or None.
        """
        qa = _read_json(self.work / "vocals_qa.json")
        made_by = int(qa.get("align_pass", 0)) if int(qa.get("chart_version") or 0) >= CHART_VERSION else None
        # The present vocals on the present beat map: the version to beat, and a source of good lines
        start = self.tmp / "vocals_now"
        start.mkdir()
        self._write_tempo(start)
        for name in ("vocals.mid", "vocals_qa.json", "transcribed_lyrics.txt"):
            if (self.work / name).is_file():
                shutil.copy2(self.work / name, start / name)
        importlib.import_module("scripts.01_stems_and_tempo").retime_vocals_to_tempo(start / "vocals.mid", start / "tempo.mid")
        note_count = self._vocal_notes(start / "vocals.mid")
        best, best_dir = now, start

        def _vocals_improved(got: Dict[str, Any], cur: Dict[str, Any]) -> bool:
            if is_better(got, cur, MARGIN["high"]):
                return True
            if (
                got.get("score") is not None
                and cur.get("score") is not None
                and got["score"] >= cur["score"]
                and got.get("verdict") == "good"
                and cur.get("verdict") != "good"
                and (got.get("off_lines", 0) + got.get("uncovered", 0)) < (cur.get("off_lines", 0) + cur.get("uncovered", 0))
            ):
                return True
            return False

        def consider(folder: Path, what: str) -> Dict[str, Any]:
            nonlocal best, best_dir
            midi = folder / "vocals.mid"
            self.check_words([midi])
            got = assess_vocals(midi, self.stems, self.word_checks.get(str(midi)))
            print(f"  [TRY ] vocals, {what}: {got['score']} (best so far {best['score']}) [{self._elapsed()}]", flush=True)
            # Leaving out the difficult lines must not count as an improvement
            if self._vocal_notes(midi) >= 0.85 * note_count and _vocals_improved(got, best):
                best, best_dir = got, folder
            return got

        fresh_passes = 0 if made_by is None else 1
        pass_order = [n for n in (0, 1, 2) if n != made_by]
        if made_by in (0, 1, 2) and best.get("off_lines", 0) >= 2:
            pass_order.append(made_by)
        for number in pass_order:
            if best["verdict"] == "good":
                break
            if fresh_passes and not_understood(best):
                print("  [STOP] Whisper hardly understands these words, so listening again will not help.")
                break
            folder = self._align(number)
            fresh_passes += 1
            if folder is None:
                break
            previous, previous_dir = best, best_dir
            got = consider(folder, f"listening pass {number + 1}")
            if best["verdict"] == "good" or not got["evidence"]["words"] or not best["evidence"]["words"]:
                continue
            other, other_got = (previous_dir, previous) if best_dir == folder else (folder, got)
            base = best_dir
            mixed = self.tmp / f"mixed_{number}"
            shutil.copytree(base, mixed)
            swaps = merge_vocals(base / "vocals.mid", best["evidence"], other / "vocals.mid", other_got["evidence"], mixed / "vocals.mid")
            if swaps:
                consider(mixed, f"best lines of both ({swaps} places changed)")
        if best_dir == start:
            return None
        self._refresh_vocal_report(best_dir, best)
        self._log("vocals", now, best, "aligned the words again")
        return best_dir

    def _align(self, number: int) -> Optional[Path]:
        """Run stage 03 in its own folder; None when Whisper could not be used."""
        root = self.tmp / f"align_{number}"
        folder = root / self.slug
        folder.mkdir(parents=True)
        shutil.copy2(self.work / "blueprint.json", folder / "blueprint.json")
        self._write_tempo(folder)
        cfg = json.loads(json.dumps(self.cfg))
        cfg["paths"] = {k: str(v) for k, v in self.paths.items()} | {"work": str(root)}
        cfg.setdefault("vocals", {}).update(align_pass=number, pitch_cache=str(self.tmp / "pitch.npz"))
        cfg_path = root / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        if not self._script("03_chart_vocals.py", config=cfg_path):
            return None
        whisper_ran = str(_read_json(folder / "vocals_qa.json").get("align_backend", "")).startswith("whisper")
        return folder if whisper_ran else None

    @staticmethod
    def _refresh_vocal_report(folder: Path, result: Dict[str, Any]) -> None:
        """Make vocals_qa.json and the transcript describe the vocals actually chosen."""
        qa, audit = _read_json(folder / "vocals_qa.json"), result["evidence"]["audit"]
        qa.update(audit=audit, sync_score=audit["overall_sync_score"], sync_verdict=audit["verdict"])
        qa["phrases"] = [{k: p[k] for k in ("start_sec", "end_sec", "timestamp_mmss", "text")} for p in audit["phrases"]]
        qa["phrase_count"] = audit["phrase_count"]
        from_audit = ("vocal_sync_off", "vocal_sync_drift", "progressive_vocal_drift", "uncovered_singing_span")
        qa["findings"] = [f for f in qa.get("findings", []) if f.get("code") not in from_audit] + audit["findings"]
        _write_json(folder / "vocals_qa.json", qa)
        (folder / "transcribed_lyrics.txt").write_text("\n".join(p["text"] for p in audit["phrases"]) + "\n", encoding="utf-8")

    # -- helpers -----------------------------------------------------------

    def _requested_source(self) -> str:
        norm = importlib.import_module("scripts.02_chart_instruments").normalize_guitar_source
        mine = norm(self.blueprint.meta.guitar_source)
        return mine if mine != "auto" else norm(self.inst_cfg.get("guitar_source", "auto"))

    @staticmethod
    def _vocal_notes(midi: Path) -> int:
        return sum(1 for m in _track(midi, "PART VOCALS") or [] if m.type == "note_on" and m.velocity > 0 and 36 <= m.note <= 84)

    def _write_tempo(self, folder: Path) -> None:
        tpb = int(self.inst_cfg.get("ticks_per_beat", 480))
        importlib.import_module("scripts.01_stems_and_tempo").write_tempo_midi(self.tempo_meta, folder / "tempo.mid", tpb=tpb)
        _write_json(folder / "tempo_meta.json", self.tempo_meta)

    def _script(self, name: str, *extra: str, config: Optional[Path] = None) -> bool:
        cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / name), "--song", self.slug, *extra]
        config = config or self.config_path
        if config is not None:
            cmd += ["--config", str(config.resolve())]
        sys.stdout.flush()
        return subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False).returncode == 0

    def _log(self, part: str, old: Dict[str, Any], new: Dict[str, Any], what: str) -> None:
        self.actions.append({"part": part, "what": what, "from": old.get("score"), "to": new.get("score")})
        print(f"  [FIX ] {part}: {what} ({old.get('score')} -> {new.get('score')}) [{self._elapsed()}]", flush=True)

    # -- changing the song --------------------------------------------------

    def _backup(self) -> Path:
        folder = self.work / f"backup_before_selfcheck_{datetime.now():%Y%m%d_%H%M%S}"
        folder.mkdir()
        for name in WORK_FILES:
            if (self.work / name).is_file():
                shutil.copy2(self.work / name, folder / name)
        (folder / "ready").mkdir()
        for name in ("notes.mid", "review_notes.md", "song.ini", f"{self.slug}.rpp"):
            if (self.ready / name).is_file():
                shutil.copy2(self.ready / name, folder / "ready" / name)
        return folder

    def _restore(self, folder: Path) -> None:
        for path in folder.iterdir():
            if path.is_file():
                shutil.copy2(path, self.work / path.name)
        for path in (folder / "ready").iterdir():
            shutil.copy2(path, self.ready / path.name)

    def recover(self) -> None:
        """Finish undoing a repair that was cut off (power loss, STOP JOB) while it was writing."""
        marker = self.work / "repair_unfinished.json"
        folder = Path(_read_json(marker).get("backup", "")) if marker.is_file() else None
        if folder is not None and folder.name and folder.is_dir():
            print(f"  [UNDO] An earlier repair of {self.slug} was interrupted; restoring its backup.")
            self._restore(folder)
        marker.unlink(missing_ok=True)

    def apply(
        self, retimed: Path, winners: Dict[str, Dict[str, Any]], vocals_dir: Optional[Path], new_grid: bool
    ) -> Path:
        backup = self._backup()
        _write_json(self.work / "repair_unfinished.json", {"backup": str(backup)})
        if new_grid:
            self._write_tempo(self.work)
        stage1 = importlib.import_module("scripts.01_stems_and_tempo")
        if winners or new_grid:
            mid = mido.MidiFile(str(retimed), charset="utf-8")
            mid.tracks[0] = mido.MidiFile(str(self.work / "tempo.mid")).tracks[0]
            for part, won in winners.items():
                name = INSTRUMENTS[part]
                at = next(i for i, t in enumerate(mid.tracks) if t.name.strip().upper() == name)
                mid.tracks[at] = _track(won["midi"], name)
            mid.save(str(self.work / "instruments_charted.mid"))
        if vocals_dir is not None:
            for name in ("vocals.mid", "vocals_qa.json", "transcribed_lyrics.txt"):
                shutil.copy2(vocals_dir / name, self.work / name)
        elif new_grid:
            stage1.retime_vocals_to_tempo(self.work / "vocals.mid", self.work / "tempo.mid")
        if "guitar" in winners:
            won = winners["guitar"]
            stage2 = importlib.import_module("scripts.02_chart_instruments")
            source, asked = won["settings"]["guitar_source"], self._requested_source()
            if asked == "auto":
                self.blueprint.meta.checked_guitar_source = source
                (self.work / "blueprint.json").write_text(self.blueprint.model_dump_json(indent=2), encoding="utf-8")
            _, _, levels = stage2.resolve_guitar_source(self.blueprint, self.stems, self.inst_cfg)
            share = {"guitar": 0.0, "synth_keys": 1.0}.get(source, won["synth_share"])
            stage2.write_guitar_source_info(self.work, levels, source, asked, share, recommended=source if asked == "auto" else None)
        return backup

    def finish(self, before: Dict[str, Any], after: Dict[str, Any], note: str = "") -> Dict[str, Any]:
        """Write the verdict the song manager shows."""
        report = {
            "version": CHART_VERSION,
            "checked_at": utc_now_iso(),
            "fingerprint": file_fingerprint(self.notes),
            "note": note,
            "actions": self.actions,
            "before": before,
            "parts": after,
        }
        for result in {id(r): r for r in (*before.values(), *after.values())}.values():
            result.pop("evidence", None)
        report["summary"] = describe(report, has_lyrics=bool(self.blueprint.lyric_lines))
        _write_json(self.work / QUALITY_FILE, report)
        return report

    def run(self, repair: bool = True, force: bool = False) -> Dict[str, Any]:
        self.recover()
        if self.tmp.is_dir():
            shutil.rmtree(self.tmp)
        self.tmp.mkdir(parents=True)
        try:
            return self._run(repair, force)
        finally:
            shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, repair: bool, force: bool) -> Dict[str, Any]:
        self.check_words([self.notes])
        before = self.assess(self.notes)
        print("  [CHECK] " + ", ".join(f"{p} {before[p]['score'] if before[p]['score'] is not None else '?'}" for p in PARTS) + f" [{self._elapsed()}]", flush=True)
        if not repair:
            return self.finish(before, before)
        if not force and self.edited_by_hand():
            return self.finish(before, before, "This chart was edited by hand, so it was checked but not changed. RE-CHART or --force overrides that.")

        imported = bool(self.blueprint.meta.has_instruments_midi)
        note = "The instruments come from your own MIDI file, so only the vocals may be changed." if imported else ""
        old_charter = int(_read_json(self.work / "guitar_source.json").get("chart_version") or 0) < CHART_VERSION
        winners: Dict[str, Dict[str, Any]] = {}
        new_grid = False
        now = dict(before)
        retimed = self.tmp / "instruments.mid"
        shutil.copy2(self.work / "instruments_charted.mid", retimed)
        weak_vocals = self.use_gpu and before["vocals"]["score"] is not None and before["vocals"]["verdict"] != "good"
        _limit_threads()
        # Charting needs only the CPU and aligning mostly the GPU, so the two run side by side
        with ProcessPoolExecutor(WORKERS, initializer=_limit_threads) as pool, ThreadPoolExecutor(1) as side:
            if not imported:
                new_grid = self.improve_timing(pool, before["timing"])
            vocals: Optional[Future] = side.submit(self.improve_vocals, before["vocals"]) if weak_vocals else None
            if not imported:
                if new_grid:
                    # The present notes on the new beat map keep their real times, so nothing can get worse
                    self._write_tempo(self.tmp)
                    importlib.import_module("scripts.01_stems_and_tempo").retime_vocals_to_tempo(retimed, self.tmp / "tempo.mid")
                    now.update({p: assess_instrument(p, retimed, self.evidence) for p in INSTRUMENTS})
                open_parts = [
                    p for p in INSTRUMENTS
                    if now[p]["score"] is not None and (new_grid or old_charter or force or now[p]["verdict"] != "good")
                ]
                if open_parts:
                    winners = self.improve_instruments(pool, now, open_parts, new_grid)
            vocals_dir = vocals.result() if vocals else None

        if not (new_grid or winners or vocals_dir):
            return self.finish(before, before, note)

        backup = self.apply(retimed, winners, vocals_dir, new_grid)
        ok = self._script("04_merge_and_validate.py") and self._script("05_build_reaper.py")
        words = vocals_dir / "vocals.mid" if vocals_dir else self.notes
        after = self.assess(self.notes, words_from=words) if ok else {}
        worse = [p for p in PARTS if ok and _score(after[p]) < _score(before[p]) - TOLERANCE]
        if not ok or worse:
            self._restore(backup)
            self.actions = []
            after, note = before, "A repair was tried but did not hold up in the final check, so the old chart was put back."
            print(f"  [UNDO] {note} ({', '.join(worse) or 'merging failed'})")
        (self.work / "repair_unfinished.json").unlink(missing_ok=True)
        return self.finish(before, after, note)


# ---------------------------------------------------------------------------
# Plain language
# ---------------------------------------------------------------------------

_SOURCES = {"guitar": "the guitar", "synth_keys": "the keyboards", "mix": "guitar and keyboards"}
_NAMES = {"timing": "Beat timing", "guitar": "Guitar", "bass": "Bass", "drums": "Drums", "vocals": "Vocals"}
_WHY_UNKNOWN = {
    "timing": "no steady drum hits to compare with",
    "guitar": "the sound has no clear note starts, for example soft synth pads",
    "bass": "the bass is too quiet in this recording",
    "drums": "the drums are too quiet in this recording",
    "vocals": "there is no separate vocal recording",
}


def describe(report: Dict[str, Any], has_lyrics: bool = True) -> Dict[str, List[str]]:
    """Turn the numbers into three short lists: what was checked, what was fixed, what is still doubtful."""
    checked, fixed, doubts = [], [], []
    for part in PARTS:
        got = report["parts"][part]
        name, spots = _NAMES[part], got.get("spots") or []
        where = f" Listen at {mmss_list(spots)}." if spots else ""
        if got["score"] is None:
            doubts.append(f"{name}: could not be checked, {_WHY_UNKNOWN[part]}.")
            continue
        checked.append(f"{name} {got['score']}/100")
        if got["verdict"] == "poor":
            doubts.append(f"{name}: does not follow the recording well.{where}")
        elif got["verdict"] == "fair":
            doubts.append(f"{name}: only partly follows the recording.{where}")
        elif part == "vocals" and spots:
            doubts.append(f"{name}: mostly fine, but some lines are doubtful.{where}")
        if got["confidence"] == "low" and part in ("timing", "guitar", "bass"):
            doubts.append(f"{name}: the score is uncertain because this recording gives few clear clues.")
    vocals = report["parts"]["vocals"]
    if vocals["score"] is not None and "lines_checked" not in vocals:
        doubts.append("Vocals: only the timing was checked, not whether the words are right.")
    elif not_understood(vocals):
        doubts.append(
            "Vocals: Whisper recognised hardly any of these words. Check the song's language setting and lyrics; "
            "until then the vocal score says little."
        )
    elif vocals.get("lines_checked"):
        unsure = vocals["lines_checked"] - vocals["lines_right"] - vocals["lines_wrong"]
        if unsure:
            doubts.append(f"Vocals: the words of {unsure} of {vocals['lines_checked']} lines could not be confirmed.")
    if not has_lyrics:
        doubts.append("Vocals: no lyrics file, so the words are what the computer heard.")
    for act in report["actions"]:
        fixed.append(f"{_NAMES[act['part']]}: {act['what']}, {act['from']} -> {act['to']}")
    return {"checked": checked, "fixed": fixed, "doubts": doubts}


def check_song(slug: str, config_path: Optional[Path] = None, repair: bool = True, use_gpu: bool = True, force: bool = False) -> Dict[str, Any]:
    bootstrap_env()
    paths = resolve_paths(load_config(config_path))
    if quality_state(paths, slug) == "none":
        raise FileNotFoundError(f"'{slug}' has no finished chart yet; convert it first.")
    began = time.perf_counter()
    print(f"[self_check] {slug}")
    report = SongRepair(slug, config_path, use_gpu).run(repair, force)
    for head, key in (("Checked", "checked"), ("Fixed", "fixed"), ("Still doubtful", "doubts")):
        for line in report["summary"][key]:
            print(f"  {head}: {line}")
    if report["note"]:
        print(f"  {report['note']}")
    print(f"[self_check] {slug} finished in {time.perf_counter() - began:.0f}s")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Check a finished song against its recording and repair weak parts")
    ap.add_argument("--song", required=True)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--check-only", action="store_true", help="Report, but change nothing")
    ap.add_argument("--force", action="store_true", help="Also repair charts that were edited by hand")
    ap.add_argument("--skip-gpu-models", action="store_true", help="Do not check or realign the words")
    args = ap.parse_args()
    check_song(args.song, args.config, not args.check_only, not args.skip_gpu_models, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
