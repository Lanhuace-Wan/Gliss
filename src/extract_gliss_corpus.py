"""
Unified Multi-Corpus Feature & 64-Point Pitch Contour Extractor for `Gliss` (`PBIR-v1`).

Processes and unifies 3 complementary singing pitch sources into PyTorch phrase datasets:
1. `claudia_gold` (`corpus_id = 2`):
   Hand-tuned professional Mode2 `.ust` projects (`Claudia.ust`, `overeager.ust`, `Angel92`, `owl`,
   `Marenol`, `Noda`, `JANE DOE` train half), rendering their exact Mode2 cosine-spline anchors
   onto the canonical `M = 64` per-note relative pitch grid.
2. `opencpop` (`corpus_id = 1`):
   3,756 studio dry Mandarin pop phrases (`Opencpop/segments/transcriptions.txt` + `wavs/*.wav`),
   extracting Praat AC 5ms F0, PCHIP consonant-dip smoothing, and `M = 64` per-note relative pitch contours.
3. `gtsinger` (`corpus_id = 0`):
   Up to 28,628 singing phrases across all 9 languages (`Japanese`, `Chinese`, `English`, `Korean`,
   `Russian`, `Spanish`, `French`, `German`, `Italian`), mapped to the 6 universal articulatory
   categories (`0..5`) and `M = 64` per-note relative pitch contours.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from pbir import (
    CAT_TO_ID,
    CORPUS_TO_ID,
    GRID_POINTS,
    LANG_TO_ID,
    TECH_TO_ID,
    build_note_evaluation_grid_ms,
    classify_phoneme_list_to_cat_id,
    infer_tech_id_from_path,
    render_mode2_anchors_to_64grid_np,
)
from gliss_model import encode_interval_to_idx
from pitch_decomposer import (
    NoteSegment,
    extract_score_guided_f0,
    parse_gtsinger_json,
    smooth_and_interpolate_f0,
)
from ust_pitch_injector import (
    compute_pitch_intervals,
    extract_ust_note_features,
    parse_pby_values,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

NOTE_NAME_TO_SEMI = {
    "C": 0, "C#": 1, "Db": 1,
    "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "F": 5, "F#": 6, "Gb": 6,
    "G": 7, "G#": 8, "Ab": 8,
    "A": 9, "A#": 10, "Bb": 10,
    "B": 11,
}

OPENCPOP_INITIALS = {
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s", "y", "w",
}


def note_str_to_midi(note_str: str) -> int:
    """Converts Opencpop note strings like `G#4/Ab4`, `C4`, or `rest` to integer MIDI."""
    s = note_str.strip()
    if not s or s.lower() in ("rest", "sp", "ap", "none", "0"):
        return 0
    first_part = s.split("/")[0].strip()
    m = re.match(r"^([A-G][#b]?)(-?\d+)$", first_part)
    if not m:
        try:
            return int(float(first_part))
        except ValueError:
            return 0
    pitch_class = NOTE_NAME_TO_SEMI.get(m.group(1), 0)
    octave = int(m.group(2))
    return (octave + 1) * 12 + pitch_class


def sample_note_64grid_from_f0_track(
    times_s: np.ndarray,
    interp_midi: np.ndarray,
    start_s: float,
    end_s: float,
    note_midi: int,
    prev_voiced_dur_ms: float = 200.0,
) -> np.ndarray:
    """
    Samples the canonical `M = 64` relative pitch contour (in 0.1 semitones = 10 cents)
    for a note spanning `[start_s, end_s]` with score pitch `note_midi`.
    """
    dur_ms = max(60.0, (end_s - start_s) * 1000.0)
    tau_ms = build_note_evaluation_grid_ms(dur_ms, GRID_POINTS)
    query_s = np.clip(start_s + tau_ms / 1000.0, times_s[0], times_s[-1])
    f0_at_tau = np.interp(query_s, times_s, interp_midi)

    y_rel = (f0_at_tau - float(note_midi)) * 10.0  # in 0.1 semitone (PBY units)
    y_rel = np.clip(y_rel, -85.0, 85.0).astype(np.float32)

    # Calibrate steady vowel core [30%, 82%] if singer has a slight global key drift (<= 4.5 tenth-semis)
    core_vals = y_rel[22:54]
    if len(core_vals) >= 8:
        med = float(np.median(core_vals))
        iqr = float(np.percentile(core_vals, 75) - np.percentile(core_vals, 25))
        if abs(med) <= 4.8 and iqr <= 4.2:
            ramp = np.clip((tau_ms - 10.0) / max(40.0, 0.25 * dur_ms), 0.0, 1.0).astype(np.float32)
            y_rel = y_rel - med * ramp

    return y_rel


def pack_phrase_notes_to_record(
    phrase_id: str,
    midi_list: List[int],
    dur_ms_list: List[float],
    c_ratio_list: List[float],
    cat_id_list: List[int],
    d_prev_str_list: List[str],
    d_next_str_list: List[str],
    y_contours: List[np.ndarray],
    lang_id: int,
    corpus_id: int,
    tech_id: int,
    bpm: float = 120.0,
) -> Optional[Dict[str, Any]]:
    """Packs a sequence of notes into a compact tensor dictionary for `Gliss` training."""
    n = len(midi_list)
    if n < 3:
        return None

    voiced_flags = [
        (cat_id_list[i] not in (CAT_TO_ID["rest"], CAT_TO_ID["breath_exit"])) and (midi_list[i] > 0)
        for i in range(n)
    ]
    if sum(voiced_flags) < 2:
        return None

    d_prev_idx = [encode_interval_to_idx(s, is_next=False) for s in d_prev_str_list]
    d_next_idx = [encode_interval_to_idx(s, is_next=True) for s in d_next_str_list]

    d_prev_semi = []
    prev_voiced_mask = []
    for s in d_prev_str_list:
        if s in ("REST", "BREATH"):
            d_prev_semi.append(0.0)
            prev_voiced_mask.append(0.0)
        else:
            try:
                d_prev_semi.append(float(s))
                prev_voiced_mask.append(1.0)
            except ValueError:
                d_prev_semi.append(0.0)
                prev_voiced_mask.append(0.0)

    cont_feats = np.zeros((n, 4), dtype=np.float32)
    for i in range(n):
        cont_feats[i, 0] = math.log(max(30.0, float(dur_ms_list[i])) / 250.0)
        cont_feats[i, 1] = float(np.clip(c_ratio_list[i], 0.0, 0.65))
        cont_feats[i, 2] = float(bpm) / 120.0
        cont_feats[i, 3] = float(i) / max(1, n - 1)

    return {
        "phrase_id": phrase_id,
        "midi": np.array(midi_list, dtype=np.int16),
        "dur_ms": np.array(dur_ms_list, dtype=np.float32),
        "cat_id": np.array(cat_id_list, dtype=np.int8),
        "d_prev_idx": np.array(d_prev_idx, dtype=np.int16),
        "d_next_idx": np.array(d_next_idx, dtype=np.int16),
        "d_prev_semitones": np.array(d_prev_semi, dtype=np.float32),
        "prev_voiced_mask": np.array(prev_voiced_mask, dtype=np.float32),
        "voiced_mask": np.array(voiced_flags, dtype=np.bool_),
        "cont_feats": cont_feats,
        "y_contour": np.stack(y_contours, axis=0).astype(np.float32),  # (N, 64)
        "lang_id": int(lang_id),
        "corpus_id": int(corpus_id),
        "tech_id": int(tech_id),
    }


# ==============================================================================
# 1. Golden Hand-Tuned `.ust` Extractor (`corpus_id = 2: claudia_gold`)
# ==============================================================================
def extract_golden_ust_phrases(
    ust_paths: List[Path],
    window_size: int = 16,
    stride: int = 8,
) -> List[Dict[str, Any]]:
    """Extracts expressive Mode2 phrase windows from hand-tuned reference `.ust` files."""
    records: List[Dict[str, Any]] = []

    for ust_p in ust_paths:
        if not ust_p.exists():
            continue
        bpm, features = extract_ust_note_features(ust_p)
        # For JANE DOE_Utada / JANE_DOE_mainF, reserve the first 160 notes for blind evaluation, use remainder for training
        if ("Utada" in ust_p.name or "JANE_DOE_mainF" in ust_p.name) and len(features) > 200:
            features = features[160:]
        compute_pitch_intervals(features)

        n_total = len(features)
        for start in range(0, max(1, n_total - 4), stride):
            win = features[start : start + window_size]
            if len(win) < 4:
                continue

            # Filter out un-tuned flat blocks (require >= 65% of voiced notes in window to have multi-anchor PBY)
            voiced_notes = [nf for nf in win if nf.cat not in ("rest", "breath_exit")]
            if len(voiced_notes) < 3:
                continue
            expressive_cnt = sum(
                1 for nf in voiced_notes if nf.pby and len(parse_pby_values(nf.pby)) >= 2
            )
            if expressive_cnt / len(voiced_notes) < 0.65:
                continue

            midi_list, dur_list, c_ratio_list, cat_list = [], [], [], []
            dp_list, dn_list, y_list = [], [], []

            for nf in win:
                c_id = CAT_TO_ID.get(nf.cat, CAT_TO_ID["unvoiced_obst"])
                midi_list.append(nf.midi if c_id != CAT_TO_ID["rest"] else 0)
                dur_list.append(float(nf.dur_ms))
                c_ratio_list.append(0.18 if c_id in (4, 5) else 0.08)
                cat_list.append(c_id)
                dp_list.append(nf.d_prev)
                dn_list.append(nf.d_next)

                if c_id == CAT_TO_ID["rest"] or not nf.pbw:
                    y_list.append(np.zeros(GRID_POINTS, dtype=np.float32))
                else:
                    pbs_parts = (nf.pbs or "-45").split(";")
                    try:
                        pbs_x = float(pbs_parts[0])
                    except ValueError:
                        pbs_x = -45.0
                    if len(pbs_parts) > 1 and pbs_parts[1].strip():
                        try:
                            start_y = float(pbs_parts[1])
                        except ValueError:
                            start_y = 0.0
                    else:
                        try:
                            start_y = -10.0 * float(nf.d_prev)
                        except ValueError:
                            start_y = 0.0

                    pbw_vals = []
                    for tok in (nf.pbw or "80").split(","):
                        if tok.strip():
                            try:
                                pbw_vals.append(float(tok.strip()))
                            except ValueError:
                                pass
                    pby_vals = parse_pby_values(nf.pby)
                    y_grid = render_mode2_anchors_to_64grid_np(
                        pbs_x=pbs_x,
                        start_y=start_y,
                        pbw=pbw_vals,
                        pby=pby_vals,
                        dur_ms=float(nf.dur_ms),
                    )
                    y_list.append(y_grid)

            rec = pack_phrase_notes_to_record(
                phrase_id=f"gold_{ust_p.stem}_{start}",
                midi_list=midi_list,
                dur_ms_list=dur_list,
                c_ratio_list=c_ratio_list,
                cat_id_list=cat_list,
                d_prev_str_list=dp_list,
                d_next_str_list=dn_list,
                y_contours=y_list,
                lang_id=LANG_TO_ID["Japanese"],
                corpus_id=CORPUS_TO_ID["claudia_gold"],
                tech_id=TECH_TO_ID["claudia_expressive"],
                bpm=bpm,
            )
            if rec is not None:
                records.append(rec)

    return records


# ==============================================================================
# 2. Opencpop Single-Utterance Worker (`corpus_id = 1: opencpop`)
# ==============================================================================
def _process_single_opencpop_line(args: Tuple[str, str]) -> Optional[Dict[str, Any]]:
    line, wav_dir_str = args
    parts = line.strip().split("|")
    if len(parts) < 7:
        return None

    utt_id, _text, ph_seq_s, note_seq_s, note_dur_s, ph_dur_s, slur_s = parts[:7]
    wav_path = Path(wav_dir_str) / f"{utt_id}.wav"
    if not wav_path.exists() or wav_path.stat().st_size < 1024:
        return None

    phs = ph_seq_s.split()
    note_strs = note_seq_s.split()
    ph_durs = [float(x) for x in ph_dur_s.split()]
    slurs = [int(x) for x in slur_s.split()]
    if not (len(phs) == len(note_strs) == len(ph_durs) == len(slurs)):
        return None

    # Group phoneme tokens into syllable / melisma notes
    notes: List[NoteSegment] = []
    cur_t = 0.0
    i = 0
    n_tok = len(phs)
    idx = 0

    while i < n_tok:
        p = phs[i]
        m_val = note_str_to_midi(note_strs[i])
        dur = ph_durs[i]

        if p in ("SP", "AP", "pau", "sil") or m_val <= 0:
            if dur >= 0.025:
                notes.append(
                    NoteSegment(
                        idx=idx,
                        lyric="R",
                        ust_lyric="R",
                        ust_lyric_cv="R",
                        vowel="R",
                        phonemes=[p],
                        ph_starts=[cur_t],
                        ph_ends=[cur_t + dur],
                        midi=0,
                        start_s=cur_t,
                        end_s=cur_t + dur,
                        score_dur_s=dur,
                        tech_flags={},
                        is_rest=True,
                    )
                )
                idx += 1
            cur_t += dur
            i += 1
            continue

        # Voiced syllable: check if p is an initial followed by its final
        n_phs = [p]
        n_ps = [cur_t]
        n_pe = [cur_t + dur]
        end_t = cur_t + dur
        dom_midi = m_val

        if (
            p.lower() in OPENCPOP_INITIALS
            and (i + 1) < n_tok
            and slurs[i + 1] == 0
            and note_str_to_midi(note_strs[i + 1]) > 0
        ):
            i += 1
            p2 = phs[i]
            d2 = ph_durs[i]
            n_phs.append(p2)
            n_ps.append(end_t)
            n_pe.append(end_t + d2)
            end_t += d2
            dom_midi = note_str_to_midi(note_strs[i])

        # Absorb short slur grace-note (< 0.24s) into parent syllable so glissando stays in F0 contour
        while (i + 1) < n_tok and slurs[i + 1] == 1 and ph_durs[i + 1] < 0.24:
            i += 1
            psl = phs[i]
            dsl = ph_durs[i]
            n_phs.append(psl)
            n_ps.append(end_t)
            n_pe.append(end_t + dsl)
            end_t += dsl

        notes.append(
            NoteSegment(
                idx=idx,
                lyric="".join(n_phs),
                ust_lyric="".join(n_phs),
                ust_lyric_cv="".join(n_phs),
                vowel="a",
                phonemes=n_phs,
                ph_starts=n_ps,
                ph_ends=n_pe,
                midi=dom_midi,
                start_s=cur_t,
                end_s=end_t,
                score_dur_s=end_t - cur_t,
                tech_flags={},
                is_rest=False,
            )
        )
        idx += 1
        cur_t = end_t
        i += 1

    if len(notes) < 3:
        return None

    try:
        times_s, raw_midi_f0, _ = extract_score_guided_f0(wav_path, notes, frame_ms=5.0)
        interp_midi = smooth_and_interpolate_f0(times_s, raw_midi_f0, notes, frame_ms=5.0)
    except Exception:
        return None

    midi_list, dur_list, c_ratio_list, cat_list = [], [], [], []
    dp_list, dn_list, y_list = [], [], []
    n_notes = len(notes)

    for k, seg in enumerate(notes):
        dur_ms = max(40.0, (seg.end_s - seg.start_s) * 1000.0)
        if seg.is_rest or seg.midi <= 0:
            midi_list.append(0)
            dur_list.append(dur_ms)
            c_ratio_list.append(0.0)
            cat_list.append(CAT_TO_ID["rest"])
            dp_list.append("REST")
            dn_list.append("REST")
            y_list.append(np.zeros(GRID_POINTS, dtype=np.float32))
            continue

        cat_id = classify_phoneme_list_to_cat_id(seg.phonemes)
        c_dur = 0.0
        if len(seg.phonemes) >= 2 and seg.phonemes[0].lower() in OPENCPOP_INITIALS:
            c_dur = (seg.ph_ends[0] - seg.ph_starts[0]) * 1000.0

        if k == 0 or notes[k - 1].is_rest or notes[k - 1].midi <= 0:
            dp_s = "REST"
        else:
            dm = seg.midi - notes[k - 1].midi
            dp_s = f"+{dm}" if dm > 0 else f"{dm}"

        if k + 1 >= n_notes or notes[k + 1].is_rest or notes[k + 1].midi <= 0:
            dn_s = "REST"
        else:
            dm_n = notes[k + 1].midi - seg.midi
            dn_s = f"+{dm_n}" if dm_n > 0 else f"{dm_n}"

        y_grid = sample_note_64grid_from_f0_track(
            times_s=times_s,
            interp_midi=interp_midi,
            start_s=seg.start_s,
            end_s=seg.end_s,
            note_midi=seg.midi,
        )

        midi_list.append(int(seg.midi))
        dur_list.append(dur_ms)
        c_ratio_list.append(c_dur / dur_ms)
        cat_list.append(cat_id)
        dp_list.append(dp_s)
        dn_list.append(dn_s)
        y_list.append(y_grid)

    return pack_phrase_notes_to_record(
        phrase_id=f"opencpop_{utt_id}",
        midi_list=midi_list,
        dur_ms_list=dur_list,
        c_ratio_list=c_ratio_list,
        cat_id_list=cat_list,
        d_prev_str_list=dp_list,
        d_next_str_list=dn_list,
        y_contours=y_list,
        lang_id=LANG_TO_ID["Chinese"],
        corpus_id=CORPUS_TO_ID["opencpop"],
        tech_id=TECH_TO_ID["pop_natural"],
        bpm=120.0,
    )


# ==============================================================================
# 3. GTSinger 9-Language Single-Phrase Worker (`corpus_id = 0: gtsinger`)
# ==============================================================================
def _process_single_gtsinger_pair(args: Tuple[str, str]) -> Optional[Dict[str, Any]]:
    json_path_str, root_dir_str = args
    json_path = Path(json_path_str)
    wav_path = json_path.with_suffix(".wav")
    if not wav_path.exists() or wav_path.stat().st_size < 1024:
        return None

    rel_str = str(json_path.relative_to(Path(root_dir_str))).replace("\\", "/")
    top_lang = rel_str.split("/")[0]
    lang_id = LANG_TO_ID.get(top_lang, 0)
    tech_id = infer_tech_id_from_path(rel_str, corpus_name="gtsinger")
    lang_code = "ja" if top_lang == "Japanese" else "other"

    try:
        notes, meta = parse_gtsinger_json(json_path, lang=lang_code)
        if len(notes) < 3:
            return None
        times_s, raw_midi_f0, _ = extract_score_guided_f0(wav_path, notes, frame_ms=5.0)
        interp_midi = smooth_and_interpolate_f0(times_s, raw_midi_f0, notes, frame_ms=5.0)
    except Exception:
        return None

    midi_list, dur_list, c_ratio_list, cat_list = [], [], [], []
    dp_list, dn_list, y_list = [], [], []
    n_notes = len(notes)

    for k, seg in enumerate(notes):
        dur_ms = max(40.0, (seg.end_s - seg.start_s) * 1000.0)
        if seg.is_rest or seg.midi <= 0:
            midi_list.append(0)
            dur_list.append(dur_ms)
            c_ratio_list.append(0.0)
            cat_list.append(CAT_TO_ID["rest"])
            dp_list.append("REST")
            dn_list.append("REST")
            y_list.append(np.zeros(GRID_POINTS, dtype=np.float32))
            continue

        if seg.is_breath_release:
            cat_id = CAT_TO_ID["breath_exit"]
        else:
            cat_id = classify_phoneme_list_to_cat_id(seg.phonemes)

        c_dur = 0.0
        if len(seg.phonemes) >= 2 and len(seg.ph_starts) >= 1 and len(seg.ph_ends) >= 1:
            c_dur = (seg.ph_ends[0] - seg.ph_starts[0]) * 1000.0

        if k == 0 or notes[k - 1].is_rest or notes[k - 1].midi <= 0:
            dp_s = "REST"
        else:
            dm = seg.midi - notes[k - 1].midi
            dp_s = f"+{dm}" if dm > 0 else f"{dm}"

        if k + 1 >= n_notes or notes[k + 1].is_rest or notes[k + 1].midi <= 0:
            dn_s = "REST"
        elif notes[k + 1].is_breath_release:
            dn_s = "BREATH"
        else:
            dm_n = notes[k + 1].midi - seg.midi
            dn_s = f"+{dm_n}" if dm_n > 0 else f"{dm_n}"

        y_grid = sample_note_64grid_from_f0_track(
            times_s=times_s,
            interp_midi=interp_midi,
            start_s=seg.start_s,
            end_s=seg.end_s,
            note_midi=seg.midi,
        )

        midi_list.append(int(seg.midi))
        dur_list.append(dur_ms)
        c_ratio_list.append(c_dur / dur_ms)
        cat_list.append(cat_id)
        dp_list.append(dp_s)
        dn_list.append(dn_s)
        y_list.append(y_grid)

    bpm = float(meta.get("xml_bpm") or 120.0)
    return pack_phrase_notes_to_record(
        phrase_id=f"gts_{rel_str[:-5]}",
        midi_list=midi_list,
        dur_ms_list=dur_list,
        c_ratio_list=c_ratio_list,
        cat_id_list=cat_list,
        d_prev_str_list=dp_list,
        d_next_str_list=dn_list,
        y_contours=y_list,
        lang_id=lang_id,
        corpus_id=CORPUS_TO_ID["gtsinger"],
        tech_id=tech_id,
        bpm=bpm,
    )


def build_gliss_dataset(
    gtsinger_dir: Path,
    opencpop_dir: Path,
    gold_ust_dir: Path,
    out_dir: Path,
    workers: int = 8,
    max_gtsinger: int = 0,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract Golden Hand-Tuned USTs (`claudia_gold`)
    gold_candidates: List[Path] = []
    seen_resolved = set()
    for cand in [
        ROOT_DIR / "data" / "Claudia_20261030175059.ust",
        gold_ust_dir / "Claudia.ust",
        *sorted(gold_ust_dir.glob("*.ust")),
    ]:
        if cand.exists():
            rp = str(cand.resolve())
            if rp not in seen_resolved:
                seen_resolved.add(rp)
                gold_candidates.append(cand)
    gold_records = extract_golden_ust_phrases(gold_candidates)
    gold_pt = out_dir / "gliss_claudia_gold.pt"
    torch.save(gold_records, gold_pt)
    print(f"[1/3] Golden Hand-Tuned USTs 提取完成: {len(gold_records)} 个高表现力乐句窗 -> {gold_pt}", flush=True)

    # 2. Extract Opencpop (`opencpop`)
    oc_pt = out_dir / "gliss_opencpop.pt"
    trans_file = opencpop_dir / "Opencpop" / "segments" / "transcriptions.txt"
    wav_dir = opencpop_dir / "Opencpop" / "segments" / "wavs"
    if oc_pt.exists() and oc_pt.stat().st_size > 15_000_000:
        existing_oc = torch.load(oc_pt, weights_only=False)
        print(f"[2/3] Opencpop 缓存已存在 ({len(existing_oc)} 句 -> {oc_pt})，直接复用。", flush=True)
    elif trans_file.exists() and wav_dir.exists():
        opencpop_records: List[Dict[str, Any]] = []
        lines = [ln for ln in trans_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        tasks = [(ln, str(wav_dir)) for ln in lines]
        print(f"[2/3] 正在并行提取 Opencpop ({len(tasks)} 条标注, workers={workers})...", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_process_single_opencpop_line, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                if rec is not None:
                    opencpop_records.append(rec)
                if i % 500 == 0 or i == len(tasks):
                    print(
                        f"  -> Opencpop 进度: {i}/{len(tasks)} | 成功提取: {len(opencpop_records)} 句 "
                        f"({time.time() - t0:.1f}s)",
                        flush=True,
                    )
        torch.save(opencpop_records, oc_pt)
        print(f"      Opencpop 提取落盘: {len(opencpop_records)} 句 -> {oc_pt}", flush=True)
    else:
        print(f"[2/3] Opencpop wavs 目录尚未解压就绪 ({wav_dir})，跳过。", flush=True)

    # 3. Extract GTSinger 9-Language Corpus (`gtsinger`) — Incremental Resume Supported
    if gtsinger_dir.exists():
        gts_pt = out_dir / "gliss_gtsinger.pt"
        existing_gts: List[Dict[str, Any]] = []
        done_pids = set()
        if gts_pt.exists():
            try:
                existing_gts = torch.load(gts_pt, weights_only=False)
                done_pids = {str(r.get("phrase_id", "")) for r in existing_gts}
                print(f"[3/3] 发现已有 GTSinger 缓存: {len(existing_gts)} 句，开启增量提取...", flush=True)
            except Exception:
                existing_gts = []
                done_pids = set()

        json_files = sorted(
            p for p in gtsinger_dir.rglob("*.json")
            if not p.name.startswith("_")
            and "Paired_Speech" not in str(p)
            and p.with_suffix(".wav").exists()
        )
        if max_gtsinger > 0 and len(json_files) > max_gtsinger:
            json_files = json_files[:max_gtsinger]

        todo_files = []
        for p in json_files:
            rel_str = str(p.relative_to(gtsinger_dir)).replace("\\", "/")
            pid = f"gts_{rel_str[:-5]}"
            if pid not in done_pids:
                todo_files.append(p)

        print(
            f"[3/3] GTSinger 本地总计 {len(json_files)} 组 .wav+.json | "
            f"已缓存 {len(existing_gts)} 句 | 待增量提取 {len(todo_files)} 组 (workers={workers})...",
            flush=True,
        )
        gts_records: List[Dict[str, Any]] = list(existing_gts)
        if todo_files:
            t0 = time.time()
            tasks_gts = [(str(p), str(gtsinger_dir)) for p in todo_files]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_process_single_gtsinger_pair, t) for t in tasks_gts]
                for i, fut in enumerate(as_completed(futs), 1):
                    rec = fut.result()
                    if rec is not None:
                        gts_records.append(rec)
                    if i % 1000 == 0 or i == len(tasks_gts):
                        print(
                            f"  -> GTSinger 增量进度: {i}/{len(tasks_gts)} | 累计提取总句数: {len(gts_records)} 句 "
                            f"({time.time() - t0:.1f}s)",
                            flush=True,
                        )
                    if i % 5000 == 0:
                        torch.save(gts_records, gts_pt)
            torch.save(gts_records, gts_pt)
        print(f"      GTSinger 全量提取落盘: {len(gts_records)} 句 -> {gts_pt}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Unified Gliss Multi-Corpus Tensors (PBIR-v1)")
    parser.add_argument("--gtsinger-dir", type=str, default=str(ROOT_DIR / "data" / "gtsinger_corpus"))
    parser.add_argument("--opencpop-dir", type=str, default=str(ROOT_DIR / "data" / "opencpop_corpus"))
    parser.add_argument("--gold-ust-dir", type=str, default=str(ROOT_DIR / "data" / "ust_gold"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT_DIR / "data" / "gliss_cache"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-gtsinger", type=int, default=0)
    args = parser.parse_args()

    build_gliss_dataset(
        gtsinger_dir=Path(args.gtsinger_dir),
        opencpop_dir=Path(args.opencpop_dir),
        gold_ust_dir=Path(args.gold_ust_dir),
        out_dir=Path(args.out_dir),
        workers=args.workers,
        max_gtsinger=args.max_gtsinger,
    )


if __name__ == "__main__":
    main()
