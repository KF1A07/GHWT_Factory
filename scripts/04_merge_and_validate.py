"""Stage 04: Merge tempo, EVENTS, instruments, and vocals into GHWT/RB `notes.mid` and validate.

Outputs:
- `ready_to_edit/<slug>/notes.mid` (480 TPB, Track 0 TEMPO, EVENTS, PART GUITAR, PART BASS, PART DRUMS, PART VOCALS)
- `work/<slug>/qa_report.json`
- `ready_to_edit/<slug>/review_notes.md`
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mido

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import (
    SongBlueprint,
    TempoGrid,
    bootstrap_env,
    load_config,
    load_manifest,
    mark_stage_done,
    mark_stage_failed,
    mark_stage_running,
    resolve_paths,
)
from scripts.validate_midi import render_review_notes_md, validate_midi_file


def build_events_track(
    blueprint: SongBlueprint,
    grid: TempoGrid,
) -> mido.MidiTrack:
    """Build GHWT/RB `EVENTS` track with `[music_start]`, `[section ...]`, `[music_end]`, `[end]`."""
    duration = max(4.0, grid.duration_sec)
    end_tick = max(4 * grid.tpb, grid.sec_to_tick(duration))
    music_start_tick = min(grid.tpb, end_tick // 8)
    music_end_tick = max(music_start_tick + grid.tpb, end_tick - grid.tpb)

    events: List[Tuple[int, str]] = [(music_start_tick, "[music_start]")]

    sections = blueprint.sections or []
    if sections:
        usable_start = music_start_tick
        usable_span = max(grid.tpb, music_end_tick - usable_start)
        step = usable_span // max(1, len(sections))
        for idx, sec in enumerate(sections):
            # Quantize section markers cleanly to bar boundaries (4 * tpb)
            raw_tick = usable_start + idx * step
            bar = 4 * grid.tpb
            sec_tick = 0 if idx == 0 else max(bar, int(round(raw_tick / bar)) * bar)
            sec_tick = min(sec_tick, music_end_tick - 120)
            events.append((sec_tick, f"[section {sec.midi_name}]"))
    else:
        events.append((0, "[section verse_1]"))

    events.append((music_end_tick, "[music_end]"))
    events.append((end_tick, "[end]"))
    events.sort(key=lambda item: item[0])

    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name="EVENTS", time=0))
    last_tick = 0
    for abs_t, label in events:
        delta = max(0, abs_t - last_tick)
        track.append(mido.MetaMessage("text", text=label, time=delta))
        last_tick = abs_t
    track.append(mido.MetaMessage("end_of_track", time=0))
    return track


def _extract_track_by_name(mid: mido.MidiFile, target: str) -> Optional[mido.MidiTrack]:
    for tr in mid.tracks:
        for msg in tr:
            if msg.type == "track_name" and msg.name.strip().upper() == target.upper():
                return tr.copy()
    return None


def run_merge_and_validate(
    slug: str,
    config_path: Optional[Path] = None,
) -> Tuple[Path, Path, Path]:
    """Execute Stage 04 merge and validation for `slug`."""
    bootstrap_env()
    cfg = load_config(config_path)
    paths = resolve_paths(cfg)
    work_dir = paths["work"]
    song_work = work_dir / slug
    ready_dir = paths["ready_to_edit"] / slug
    ready_dir.mkdir(parents=True, exist_ok=True)

    bp_path = song_work / "blueprint.json"
    tmid_path = song_work / "tempo.mid"
    tmeta_path = song_work / "tempo_meta.json"
    imid_path = song_work / "instruments_charted.mid"
    vmid_path = song_work / "vocals.mid"
    vqa_path = song_work / "vocals_qa.json"

    for req in (bp_path, tmid_path, tmeta_path, imid_path, vmid_path):
        if not req.exists():
            raise FileNotFoundError(f"Missing prerequisite artifact: {req}")

    blueprint = SongBlueprint.model_validate_json(bp_path.read_text(encoding="utf-8"))
    tempo_meta = json.loads(tmeta_path.read_text(encoding="utf-8"))
    vocals_qa = json.loads(vqa_path.read_text(encoding="utf-8")) if vqa_path.exists() else {}

    manifest = load_manifest(work_dir, slug)
    mark_stage_running(work_dir, manifest, "04_merge_and_validate")

    try:
        tpb = int(cfg.get("validation", {}).get("ticks_per_beat", 480))
        grid = TempoGrid(tempo_meta, tpb=tpb)

        tempo_mid = mido.MidiFile(str(tmid_path), charset="utf-8")
        inst_mid = mido.MidiFile(str(imid_path), charset="utf-8")
        voc_mid = mido.MidiFile(str(vmid_path), charset="utf-8")

        merged = mido.MidiFile(type=1, ticks_per_beat=tpb, charset="utf-8")

        # Track 0: TEMPO
        merged.tracks.append(tempo_mid.tracks[0].copy())

        # Track 1: EVENTS
        merged.tracks.append(build_events_track(blueprint, grid))

        # Tracks 2-4: PART GUITAR, PART BASS, PART DRUMS
        for name in ("PART GUITAR", "PART BASS", "PART DRUMS"):
            tr = _extract_track_by_name(inst_mid, name)
            if tr is None:
                raise RuntimeError(f"Track '{name}' missing from {imid_path}")
            merged.tracks.append(tr)

        # Track 5: PART VOCALS
        vtr = _extract_track_by_name(voc_mid, "PART VOCALS")
        if vtr is None:
            raise RuntimeError(f"Track 'PART VOCALS' missing from {vmid_path}")
        merged.tracks.append(vtr)

        notes_mid_path = ready_dir / "notes.mid"
        merged.save(str(notes_mid_path))

        # Gather upstream QA findings (BPM drift + vocal alignment/pitch warnings)
        extra_findings: List[Dict[str, object]] = []
        for dw in tempo_meta.get("drift_warnings", []):
            extra_findings.append(
                {
                    "severity": "warning",
                    "code": "bpm_drift",
                    "timestamp_sec": dw.get("time_sec", 0.0),
                    "track": "TEMPO",
                    "message": (
                        f"Local BPM drifted to {dw.get('local_bpm')} "
                        f"({dw.get('drift_percent')}% from global {dw.get('global_bpm')} BPM)."
                    ),
                }
            )
        for vf in vocals_qa.get("findings", []):
            extra_findings.append(vf)

        sanitize = bool(cfg.get("vocals", {}).get("sanitize_hungarian_fonts", True))
        req_tracks = list(cfg.get("validation", {}).get("required_tracks", [])) or None
        qa_report = validate_midi_file(
            notes_mid_path,
            slug=slug,
            sanitize_hungarian_fonts=sanitize,
            required_tracks=req_tracks,
            extra_findings=extra_findings,
        )

        qa_json_path = song_work / "qa_report.json"
        qa_json_path.write_text(qa_report.model_dump_json(indent=2), encoding="utf-8")

        audit_meta = vocals_qa.get("audit") if isinstance(vocals_qa.get("audit"), dict) else {}
        review_md_path = ready_dir / "review_notes.md"
        review_md_path.write_text(
            render_review_notes_md(
                qa_report,
                extra_meta={
                    "global_bpm": tempo_meta.get("global_bpm"),
                    "duration_sec": tempo_meta.get("duration_sec"),
                    "align_backend": vocals_qa.get("align_backend"),
                    "vocal_sync_score": vocals_qa.get("sync_score", audit_meta.get("overall_sync_score")),
                    "vocal_sync_verdict": vocals_qa.get("sync_verdict", audit_meta.get("verdict")),
                    "vocal_early_mid_late": audit_meta.get("early_mid_late"),
                },
            ),
            encoding="utf-8",
        )

        if not qa_report.valid:
            err_summary = "; ".join(f.message for f in qa_report.findings if f.severity == "error")
            raise RuntimeError(f"MIDI validation failed with {qa_report.error_count} errors: {err_summary}")

        mark_stage_done(
            work_dir,
            manifest,
            "04_merge_and_validate",
            artifacts={
                "notes_mid": str(notes_mid_path.resolve()),
                "qa_report": str(qa_json_path.resolve()),
                "review_notes": str(review_md_path.resolve()),
            },
            notes=[
                f"Merged notes.mid validated: 0 errors, {qa_report.warning_count} warnings.",
            ],
        )
        return notes_mid_path, qa_json_path, review_md_path
    except Exception as exc:
        mark_stage_failed(work_dir, manifest, "04_merge_and_validate", str(exc))
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 04: Merge & Validate notes.mid")
    parser.add_argument("--song", required=True, help="Song slug")
    parser.add_argument("--config", type=Path, default=None, help="Optional config.yaml path")
    args = parser.parse_args()

    nmid, qa, rev = run_merge_and_validate(args.song, config_path=args.config)
    print(f"[04_merge_and_validate] notes.mid: {nmid} | QA: {qa} | Review: {rev}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
