"""Do the charted words fit the singing at that moment? Evidence that needs no repeated passages.

Reading back what Whisper hears and comparing text is unreliable on vocoded or shouted singing. This
asks an easier, relative question instead: given the audio under one charted line, does Whisper find
that line more likely than the song's *other* lines? Absolute scores may be terrible, yet the right
line still tends to win. Lines where nothing wins are reported as unsure, never as wrong.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import SongBlueprint, bootstrap_env, load_config, resolve_paths
from scripts.vocal_audit import _notes_to_words, extract_vocal_midi_events

MAX_CHUNK_SEC = 9.0
MAX_CHUNK_WORDS = 9
MIN_CHUNK_WORDS = 3
# Other lines each stretch of audio is compared with; more is slower, not clearly better
RIVALS = 11
# On real songs, correct lines had margins of about +1..+3.4 and swapped ones -4..-0.8 (also when vocoded)
WRONG_MARGIN = -1.5
RIGHT_MARGIN = 0.8

Chunk = Tuple[str, float, float]


def chunk_words(words: Sequence[Tuple[str, float, float]]) -> List[Chunk]:
    """Cut a charted word list into short lines `(text, start, end)` at pauses."""
    chunks: List[List[Tuple[str, float, float]]] = []
    for w in words:
        cur = chunks[-1] if chunks else None
        if cur is None or w[1] - cur[-1][2] > 0.7 or len(cur) >= MAX_CHUNK_WORDS or w[2] - cur[0][1] > MAX_CHUNK_SEC:
            chunks.append([w])
        else:
            cur.append(w)
    return [(" ".join(w[0] for w in c), c[0][1], c[-1][2]) for c in chunks if len(c) >= MIN_CHUNK_WORDS]


def _tokens(text: str) -> set:
    return set(re.sub(r"[^\w\s]", "", text.lower()).split())


def judge_lines(chunks: Sequence[Chunk], score: Callable[[Sequence[str], float, float], np.ndarray]) -> List[Dict[str, Any]]:
    """Classify each line as `right`, `wrong` or `unsure`.

    `score(texts, start, end)` returns the mean log-likelihood of every text for that stretch of audio.
    Each text's average over all stretches is subtracted first, so easy or common lines get no head start.
    """
    texts = list(dict.fromkeys(c[0] for c in chunks))
    if len(texts) < 4:
        return []
    row = {t: i for i, t in enumerate(texts)}
    table = np.full((len(texts), len(chunks)), np.nan)
    for j, (text, s, e) in enumerate(chunks):
        others = [i for i in range(len(texts)) if i != row[text]]
        step = max(1, len(others) // RIVALS)
        # Neighbours in the song (the likeliest mix-ups) plus an even spread over the rest
        near = [i for i in (row[text] - 2, row[text] - 1, row[text] + 1, row[text] + 2) if 0 <= i < len(texts)]
        pick = [row[text]] + list(dict.fromkeys(near + others[j % step :: step]))[:RIVALS]
        table[pick, j] = score([texts[i] for i in pick], s, e)
    for _ in range(12):
        table = table - np.nanmean(table, axis=1, keepdims=True)
        table = table - np.nanmean(table, axis=0, keepdims=True)
    spread = np.nanstd(table, axis=0) + 1e-6
    words = [_tokens(t) for t in texts]
    out: List[Dict[str, Any]] = []
    for j, (text, s, e) in enumerate(chunks):
        own = row[text]
        rivals = [i for i in np.flatnonzero(~np.isnan(table[:, j])) if len(words[i] & words[own]) < 0.4 * max(1, min(len(words[i]), len(words[own])))]
        if len(rivals) < 3:
            continue
        best = max(rivals, key=lambda i: table[i, j])
        out.append(
            {
                "text": text,
                "start_sec": s,
                "end_sec": e,
                "z": float(table[own, j] / spread[j]),
                "margin": float((table[own, j] - table[best, j]) / spread[j]),
                "rival": texts[best],
            }
        )
        # "la la la" fits anywhere people sing "la la la"
        vocalise = len(set(re.sub(r"[\W\d_]+", "", text.lower()))) <= 4
        margin, z = out[-1]["margin"], out[-1]["z"]
        out[-1]["verdict"] = (
            "unsure" if vocalise
            else "wrong" if margin <= WRONG_MARGIN and z <= 0.5
            else "right" if margin >= RIGHT_MARGIN
            else "unsure"
        )
    return out


def whisper_scorer(wm: Any, audio_16k: np.ndarray, language: str) -> Callable[[Sequence[str], float, float], np.ndarray]:
    """Mean per-token log-likelihood of each text, given the audio between two times."""
    import ctranslate2
    from faster_whisper.tokenizer import Tokenizer

    tok = Tokenizer(wm.hf_tokenizer, wm.model.is_multilingual, task="transcribe", language=language)
    frames = int(wm.feature_extractor.nb_max_frames)

    def score(texts: Sequence[str], start: float, end: float) -> np.ndarray:
        seg = audio_16k[max(0, int((start - 0.2) * 16000)) : int((end + 0.2) * 16000)]
        mel = wm.feature_extractor(seg)
        used = min(mel.shape[-1], frames)
        padded = np.zeros((1, mel.shape[0], frames), dtype=mel.dtype)
        padded[0, :, :used] = mel[:, :used]
        encoded = np.array(wm.model.encode(ctranslate2.StorageView.from_array(padded), to_cpu=True))
        tokens = [tok.encode(" " + re.sub(r"[,.;:!?\"()]+", "", t).strip()) for t in texts]
        out = np.zeros(len(texts))
        order = np.argsort([len(t) for t in tokens])
        for k in range(0, len(order), 8):
            batch = order[k : k + 8]
            enc = ctranslate2.StorageView.from_array(np.ascontiguousarray(np.repeat(encoded, len(batch), axis=0)))
            for i, res in zip(batch, wm.model.align(enc, tok.sot_sequence, [tokens[i] for i in batch], used, median_filter_width=7)):
                out[i] = float(np.mean(np.log(np.maximum(res.text_token_probs, 1e-6))))
        return out

    return score


def main() -> int:
    """Check one or more vocal charts of a song (GPU); writes `{midi path: [line verdicts]}` as JSON."""
    ap = argparse.ArgumentParser(description="Check that charted words fit the singing")
    ap.add_argument("--song", required=True)
    ap.add_argument("--midi", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    bootstrap_env()
    import soundfile as sf
    import torch

    cfg = load_config(args.config)
    paths = resolve_paths(cfg)
    voc = importlib.import_module("scripts.03_chart_vocals")
    y, sr = sf.read(str(paths["ready_to_edit"] / args.song / "stems" / "vocals.wav"), dtype="float32", always_2d=True)
    audio = voc._resample_to_16k(y.mean(axis=1), sr)
    blueprint = SongBlueprint.model_validate_json((paths["work"] / args.song / "blueprint.json").read_text(encoding="utf-8"))
    language = voc.resolve_song_vocal_language(blueprint, cfg, allow_auto=True)
    vcfg = cfg.get("vocals", {})
    wm, _ = voc._load_faster_whisper_model(
        str(vcfg.get("whisperx_model", "medium")),
        "cuda" if torch.cuda.is_available() else "cpu",
        str(vcfg.get("compute_type", "int8")),
        str(vcfg.get("compute_type_fallback", "float32")),
    )
    if language == "auto":
        times, rms, silence = voc.compute_vocal_envelope(y.mean(axis=1), sr, hop_sec=0.01)
        language, _ = voc.detect_sung_language(wm, audio, voc._detect_demucs_vocal_chunks(times, rms, silence, len(y) / sr))
    scorer = whisper_scorer(wm, audio, language)
    result = {}
    for midi in args.midi:
        notes, _ = extract_vocal_midi_events(midi)
        result[str(midi)] = judge_lines(chunk_words(_notes_to_words(notes)), scorer)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[vocal_words] checked {sum(len(v) for v in result.values())} lines ({language})")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wm.model.unload_model(to_cpu=False)
    voc._RETAINED_CT2_MODELS.append(wm)
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Skips the ctranslate2 destructor, which crashes on Pascal cards under Windows
    os._exit(rc)
