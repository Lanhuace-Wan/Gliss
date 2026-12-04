"""
Gliss v5 Song-Level Inference, Frame-Space Neume×Gliss Confluence, Multi-Host Compiler,
and Tier-0 Objective Round-Trip Fidelity Suite (`infer_gliss_v5.py` · Phase 1A + Phase 3).

Fixes all inference & evaluation bottlenecks identified in the Claude Opus 5.5 (High) review:
1. Song-Wide Global Topology & Verse-to-Chorus Climax Modulation (eliminates 24-note window flattening).
2. Natural Breath-Phrase (`REST`) Chunking with Read-Only Halo Context (zero false `d_prev="REST"`,
   zero overlap vibrato phase-cancellation!).
3. Deterministic `torch.Generator(seed)` reproducibility across multi-seed MUSHRA & A/B evaluations.
4. Direct `10ms` Frame -> `PBIR-v1` + Dynamic-Knot Mode2 `.ust` + CVVC + `.ustx` + `.svp` compilation
   with Tier-0 Round-Trip Fidelity Metrics (Cross-Note Seam Jump P95, Mode2 Low/High-Band RMSE,
   Vibrato Rate/Amp/Onset distributions, and Vowel Arch Lift).
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from confluence_engine import (
    extract_neume_64grid_from_pbir_note,
    sanitize_floor_offset_residual_torch,
)
from gliss_model import (
    compute_note_neume_prosody_targets_torch,
    encode_interval_to_idx,
)
from gliss_v5_model import (
    FRAME_HOP_MS,
    GlissV5Model,
    build_frame_legato_carrier_np,
    compute_note_frame_lengths_np,
    frames_10ms_to_notes_64grid_np,
    load_gliss_v5_checkpoint,
    notes_64grid_to_10ms_frames_np,
)
from pbir import (
    CAT_TO_ID,
    CORPUS_TO_ID,
    GRID_POINTS,
    LANG_TO_ID,
    PBIR_VERSION,
    TECH_TO_ID,
    build_note_evaluation_grid_ms,
    contour_64grid_to_claudia_mode2,
    pbir_doc_to_ust,
    pbir_doc_to_zh_cvvc_ust,
    regularize_song_10ms_frames_np,
    regularize_vocal_pitch_contour_64,
    render_mode2_anchors_to_64grid_np,
    ust_to_pbir_doc,
)
from pbir_compilers import (
    USTX_PITD_STEP_TICKS,
    pbir_doc_to_pure_pitd_ustx,
    pbir_doc_to_svp,
    pbir_doc_to_ustx,
    pbir_doc_to_zh_cvvc_ustx,
)
from ust_pitch_injector import UstNoteFeature, parse_pby_values
from zh_phonology import (
    compute_song_prosodic_topology,
    extract_sequence_phonology_and_tones,
)

DEFAULT_V5_CORPUS_WEIGHTS: Dict[str, float] = {
    "gtsinger": 0.25,
    "opencpop": 0.05,
    "claudia_gold": 0.25,
    "sv_teacher": 0.25,
    "ace_teacher": 0.00,
    "m4singer": 0.12,
    "singstyle111": 0.08,
}


def prepare_song_global_arrays(
    pbir_doc: Dict[str, Any],
    lang: str,
    use_pinyin_tone_prior: bool = False,
) -> Dict[str, Any]:
    """
    Computes song-wide global arrays (`midi`, `dur_ms`, `cat_id`, `onset_id`, `rhyme_id`, `tone_id`,
    `d_prev_idx`, `d_next_idx`, `cont_feats (N, 8)`, `frame_lengths`, `song_median_midi`) across the
    ENTIRE song at once so window boundaries NEVER corrupt intervals or phrase positions!
    """
    notes = pbir_doc.get("notes", [])
    n = len(notes)
    bpm = float(pbir_doc.get("bpm", 120.0))
    _LANG_ALIAS = {"zh": "Chinese", "ja": "Japanese", "en": "English"}
    lang_key = _LANG_ALIAS.get(str(lang).strip(), str(lang).strip())
    lang_val = LANG_TO_ID.get(lang_key, LANG_TO_ID["Japanese"])
    if str(lang).strip().lower() in ("zh", "chinese"):
        assert lang_val == LANG_TO_ID["Chinese"], f"LANG_TO_ID['Chinese'] mismatch: {lang_val}"
    is_zh = (lang_val == LANG_TO_ID["Chinese"])

    midi = np.zeros(n, dtype=np.int64)
    dur_ms = np.zeros(n, dtype=np.float32)
    ticks = np.zeros(n, dtype=np.int64)
    cat_id = np.zeros(n, dtype=np.int64)
    lyrics: List[str] = []
    d_prev_idx = np.zeros(n, dtype=np.int64)
    d_next_idx = np.zeros(n, dtype=np.int64)
    d_prev_semi = np.zeros(n, dtype=np.float32)
    prev_voiced = np.zeros(n, dtype=np.float32)
    tech_id = np.zeros(n, dtype=np.int64)
    corpus_id = np.full(
        n,
        CORPUS_TO_ID["gtsinger"] if is_zh else CORPUS_TO_ID["claudia_gold"],
        dtype=np.int64,
    )

    # Ensure true global d_prev / d_next across the full song
    for i, item in enumerate(notes):
        c_str = str(item.get("cat", "unvoiced_obst"))
        c_val = CAT_TO_ID.get(c_str, CAT_TO_ID["unvoiced_obst"])
        lrc = str(item.get("lyric", "a"))
        if c_val == CAT_TO_ID["rest"] or lrc.strip().upper() == "R":
            c_val = CAT_TO_ID["rest"]
            m_val = 0
        else:
            m_val = int(item.get("midi", 60))
        d_val = float(max(30, int(item.get("dur_ms", 250))))
        t_val = int(max(15, int(item.get("length_ticks", 480))))

        midi[i] = m_val
        dur_ms[i] = d_val
        ticks[i] = t_val
        cat_id[i] = c_val
        lyrics.append(lrc)

    for i in range(n):
        if cat_id[i] == CAT_TO_ID["rest"]:
            dp_s, dn_s = "REST", "REST"
        else:
            if i == 0 or cat_id[i - 1] == CAT_TO_ID["rest"]:
                dp_s = "REST"
            elif cat_id[i - 1] == CAT_TO_ID["breath_exit"]:
                dp_s = "BREATH"
            else:
                dp_v = int(midi[i] - midi[i - 1])
                dp_s = f"+{dp_v}" if dp_v > 0 else f"{dp_v}"

            if i + 1 >= n or cat_id[i + 1] == CAT_TO_ID["rest"]:
                dn_s = "REST"
            elif cat_id[i + 1] == CAT_TO_ID["breath_exit"]:
                dn_s = "BREATH"
            else:
                dn_v = int(midi[i + 1] - midi[i])
                dn_s = f"+{dn_v}" if dn_v > 0 else f"{dn_v}"

        notes[i]["d_prev"] = dp_s
        notes[i]["d_next"] = dn_s
        d_prev_idx[i] = encode_interval_to_idx(dp_s, is_next=False)
        d_next_idx[i] = encode_interval_to_idx(dn_s, is_next=True)
        if dp_s not in ("REST", "BREATH"):
            d_prev_semi[i] = float(dp_s)
            prev_voiced[i] = 1.0

        if is_zh:
            # Keep phrase-consistent expressive `tech_id` matching training (`vibrato` on Chinese expressive ballads,
            # avoiding OOD per-note tech switching!)
            tech_id[i] = TECH_TO_ID["vibrato"]
        else:
            tech_id[i] = TECH_TO_ID["claudia_expressive"]

    # Use ground-truth Hanzi sidecar `hanzi_lyrics` if provided in `pbir_doc` (zero polyphone ambiguity!)
    hanzi_override = pbir_doc.get("hanzi_lyrics")
    eff_lyrics = hanzi_override if (isinstance(hanzi_override, list) and len(hanzi_override) == n) else lyrics

    phon = extract_sequence_phonology_and_tones(
        lyrics=eff_lyrics,
        cat_ids=cat_id,
        dur_ms_seq=dur_ms,
        lang_id=lang_val,
        use_pinyin_tone_prior=use_pinyin_tone_prior,
    )
    cont_feats = compute_song_prosodic_topology(
        midi_seq=midi,
        dur_ms_seq=dur_ms,
        cat_ids=cat_id,
        c_dur_ratios=phon["c_dur_ratio"],
        bpm=bpm,
        ticks_seq=ticks,
    )
    frame_lengths = compute_note_frame_lengths_np(dur_ms, hop_ms=FRAME_HOP_MS)
    voiced_midis = midi[(cat_id >= 2) & (midi > 0)]
    song_med_midi = float(np.median(voiced_midis)) if len(voiced_midis) > 0 else 60.0

    return {
        "n": n,
        "bpm": bpm,
        "lang_id": lang_val,
        "midi": midi,
        "dur_ms": dur_ms,
        "ticks": ticks,
        "cat_id": cat_id,
        "lyrics": lyrics,
        "onset_id": phon["onset_id"],
        "rhyme_id": phon["rhyme_id"],
        "tone_id": phon["tone_id"],
        "d_prev_idx": d_prev_idx,
        "d_next_idx": d_next_idx,
        "d_prev_semitones": d_prev_semi,
        "prev_voiced_mask": prev_voiced,
        "tech_id": tech_id,
        "corpus_id": corpus_id,
        "cont_feats": cont_feats,
        "frame_lengths": frame_lengths,
        "song_med_midi": song_med_midi,
    }


def partition_song_into_breath_chunks(
    cat_id: np.ndarray,
    frame_lengths: np.ndarray,
    max_notes: int = 22,
    max_frames: int = 580,
    halo_notes: int = 3,
    max_rest_frames: int = 60,
) -> List[Tuple[int, int, int, int]]:
    """
    Partitions all voiced singing notes in `[0 .. N)` along `REST` boundaries into natural breath-phrase
    chunks `(win_s, core_s, core_e, win_e)`:
      - Skips pure non-singing spans and hard-splits across long rests (`cat_id <= 1` with
        `frame_lengths > max_rest_frames`, e.g. 15s–48s instrumental interludes in `Main.ust` & `wisteria.ust`)
        so pure-REST frames NEVER enter `O(T^2)` FrameRoPEAttention (`Council P0`)!
      - `core_s .. core_e`: owned note span written into the output timeline (disjoint, covering 100% of voiced notes);
      - `win_s .. win_e`: expanded window including up to `halo_notes` read-only context on either side
        whenever a continuous breathless run must be split (never pulling in long rests > 30 frames).
    """
    n = len(cat_id)
    if n == 0:
        return []

    def _is_long_silence(idx: int) -> bool:
        return int(cat_id[idx]) <= 1 and int(frame_lengths[idx]) > max_rest_frames

    # 1. Split song into contiguous active segments separated by long silences (> 600ms)
    active_segments: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        if _is_long_silence(i):
            i += 1
            continue
        j = i
        while j < n and not _is_long_silence(j):
            j += 1
        # Trim leading/trailing non-singing notes from active segment
        while i < j and int(cat_id[i]) <= 1:
            i += 1
        while j > i and int(cat_id[j - 1]) <= 1:
            j -= 1
        if i < j:
            active_segments.append((i, j))
        i = j

    # 2. Within each active segment, group into breath units, split oversized runs, merge small adjacent units
    merged: List[Tuple[int, int]] = []
    for seg_s, seg_e in active_segments:
        units: List[Tuple[int, int]] = []
        cur_s = seg_s
        for k in range(seg_s, seg_e):
            if int(cat_id[k]) <= 1 and k > cur_s:
                units.append((cur_s, k + 1))
                cur_s = k + 1
        if cur_s < seg_e:
            units.append((cur_s, seg_e))

        refined: List[Tuple[int, int]] = []
        for us, ue in units:
            pos = us
            while pos < ue:
                end_p = pos
                f_acc = 0
                while end_p < ue and (end_p - pos) < max_notes and (f_acc + int(frame_lengths[end_p])) <= max_frames:
                    f_acc += int(frame_lengths[end_p])
                    end_p += 1
                if end_p == pos:
                    end_p = pos + 1
                if np.any(cat_id[pos:end_p] >= 2):
                    refined.append((pos, end_p))
                pos = end_p

        seg_merged: List[Tuple[int, int]] = []
        for us, ue in refined:
            if not seg_merged:
                seg_merged.append((us, ue))
                continue
            ps, pe = seg_merged[-1]
            # Only merge if contiguous inside the same active segment
            if pe == us:
                tot_n = ue - ps
                tot_f = int(np.sum(frame_lengths[ps:ue]))
                if tot_n <= max_notes and tot_f <= max_frames:
                    seg_merged[-1] = (ps, ue)
                    continue
            seg_merged.append((us, ue))
        merged.extend(seg_merged)

    chunks: List[Tuple[int, int, int, int]] = []
    for cs, ce in merged:
        if not np.any(cat_id[cs:ce] >= 2):
            continue
        # Expand read-only halo ONLY across short contiguous context (never pulling in >30-frame rests!)
        ws = cs
        max_left = halo_notes if (cs > 0 and int(cat_id[cs - 1]) >= 2) else 1
        while ws > max(0, cs - max_left):
            cand = ws - 1
            if int(cat_id[cand]) <= 1 and int(frame_lengths[cand]) > 30:
                break
            ws = cand

        we = ce
        max_right = halo_notes if (ce < n and int(cat_id[ce - 1]) >= 2) else 1
        while we < min(n, ce + max_right):
            cand = we
            if int(cat_id[cand]) <= 1 and int(frame_lengths[cand]) > 30:
                break
            we = cand + 1

        # Enforce training max_frames (<= 780) ceiling (`Opus P1-4`)
        while ws < cs and int(np.sum(frame_lengths[ws:we])) > 780:
            ws += 1
        while we > ce and int(np.sum(frame_lengths[ws:we])) > 780:
            we -= 1
        chunks.append((ws, cs, ce, we))
    return chunks


def extract_neume_prosody_and_frames_for_song(
    neume_doc: Dict[str, Any],
    song_arrays: Dict[str, Any],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts `(neume_prosody_np: (N, 8), neume_frame_res_np: (T_song,))` from an upstream `Neume` PBIR doc,
    cleaned with SV-calibrated `floor_offset(delta=1.70)` + `soft_knee(4.2, 6.0)` so out-of-tune Neume
    token plateaus never leak into `Gliss v5`!
    """
    n = song_arrays["n"]
    neume_notes = neume_doc.get("notes", [])
    y_neume_64 = np.zeros((n, GRID_POINTS), dtype=np.float32)
    for i in range(min(n, len(neume_notes))):
        if song_arrays["cat_id"][i] <= 1:
            continue
        yg, _, _ = extract_neume_64grid_from_pbir_note(neume_notes[i], prefer_contour_64=False)
        y_neume_64[i] = yg

    with torch.no_grad():
        y_t = torch.from_numpy(y_neume_64).unsqueeze(0).to(device)
        b_tmp = {
            "d_prev_semitones": torch.from_numpy(song_arrays["d_prev_semitones"]).unsqueeze(0).to(device),
            "prev_voiced_mask": torch.from_numpy(song_arrays["prev_voiced_mask"]).unsqueeze(0).to(device),
            "dur_ms": torch.from_numpy(song_arrays["dur_ms"]).unsqueeze(0).to(device),
            "cat_id": torch.from_numpy(song_arrays["cat_id"]).unsqueeze(0).to(device),
            "cont_feats": torch.from_numpy(song_arrays["cont_feats"][:, :4]).unsqueeze(0).to(device),
        }
        r_clean, y_base = sanitize_floor_offset_residual_torch(y_t, b_tmp, delta=1.70, mode="floor")
        y_clean_t = y_base + r_clean
        _, prosody_clean = compute_note_neume_prosody_targets_torch(
            y_contour=y_clean_t,
            d_prev_semitones=b_tmp["d_prev_semitones"],
            prev_voiced_mask=b_tmp["prev_voiced_mask"],
            dur_ms=b_tmp["dur_ms"],
            cat_id=b_tmp["cat_id"],
            cont_feats=b_tmp["cont_feats"],
            quantize_and_noise=False,
        )
        y_clean_np = y_clean_t.squeeze(0).cpu().numpy()
        prosody_np = prosody_clean.squeeze(0).cpu().numpy()

    frame_res_neume, _, _ = notes_64grid_to_10ms_frames_np(
        midi_seq=song_arrays["midi"],
        dur_ms_seq=song_arrays["dur_ms"],
        cat_ids=song_arrays["cat_id"],
        y_contours_64=y_clean_np,
        hop_ms=FRAME_HOP_MS,
    )
    return prosody_np, frame_res_neume


def build_score_prosody_intent_np(
    song_arrays: Dict[str, Any],
    tension: float = 1.0,
) -> np.ndarray:
    """
    Constructs an in-distribution 8D per-note prosodic & technique intent tensor `(N, 8)` directly
    from score & Mandarin/Japanese phonology topology when no upstream `Neume` track is supplied.
    Matches the exact channel definitions and ranges of `compute_note_neume_prosody_targets_torch`:
      `[word_start, word_end, prosodic_accent, emotion_tension, scoop_intent, slur_intent, arch_intent, vibrato_intent]`
    """
    n = int(song_arrays["n"])
    prosody = np.zeros((n, 8), dtype=np.float32)
    if n == 0:
        return prosody

    cat_id = song_arrays["cat_id"]
    dur_ms = song_arrays["dur_ms"]
    d_prev = song_arrays["d_prev_semitones"]
    prev_v = song_arrays["prev_voiced_mask"]
    tone_id = song_arrays["tone_id"]
    cont = song_arrays["cont_feats"]
    ten_c = float(np.clip(tension, 0.70, 1.40))

    for i in range(n):
        c_i = int(cat_id[i])
        if c_i <= 1:
            continue
        post_rest = 1.0 if prev_v[i] <= 0.5 else 0.0
        is_obst = 1.0 if c_i in (4, 5) else 0.0
        is_breath_next = 1.0 if (i + 1 >= n or int(cat_id[i + 1]) <= 1) else 0.0

        word_start = float(np.clip(post_rest + 0.65 * is_obst * (1.0 - post_rest), 0.0, 1.0))
        long_cad = float(np.clip(( float(dur_ms[i]) - 320.0 ) / 350.0, 0.0, 1.0))
        word_end = float(np.clip(is_breath_next + 0.55 * long_cad * (1.0 - is_breath_next), 0.0, 1.0))

        leap_mag = float(np.clip(abs(float(d_prev[i])) / 6.0, 0.0, 1.5)) * (1.0 - post_rest)
        pos_norm = float(np.clip(cont[i, 3], 0.0, 1.0)) if cont.shape[-1] >= 4 else 0.5
        phrase_arch = 0.25 * math.sin(math.pi * pos_norm)
        t_est = float(np.clip((0.82 + 0.24 * long_cad + 0.18 * leap_mag) * ten_c, 0.45, 1.65))

        prosodic_accent = float(np.clip(0.45 * leap_mag + 0.55 * t_est, 0.0, 2.0))
        emotion_tension = float(np.clip(0.75 * t_est + phrase_arch, 0.0, 2.0))

        t_id = int(tone_id[i])
        if post_rest > 0.5 or t_id in (2, 3, 6) or float(d_prev[i]) >= 2.0:
            scoop_intent = float(np.clip(0.68 * ten_c + 0.22 * leap_mag, 0.0, 1.65))
        else:
            scoop_intent = float(np.clip(0.30 * ten_c, 0.0, 1.20))

        if abs(float(d_prev[i])) >= 2.0 and post_rest < 0.5:
            slur_intent = float(np.clip(0.72 + 0.55 * leap_mag, 0.0, 1.85))
        else:
            slur_intent = 0.20

        if t_id == 4:
            arch_intent = float(np.clip(0.62 * ten_c, -1.0, 0.95))
        elif float(dur_ms[i]) >= 210.0:
            arch_intent = float(np.clip((0.46 - 0.18 * is_breath_next) * ten_c, -1.0, 0.88))
        else:
            arch_intent = 0.18

        if float(dur_ms[i]) >= 520.0:
            vib_intent = float(np.clip(1.28 * ten_c, 0.0, 1.85))
        elif float(dur_ms[i]) >= 390.0:
            vib_intent = float(np.clip(0.92 * ten_c, 0.0, 1.55))
        else:
            vib_intent = 0.04

        prosody[i] = [
            word_start,
            word_end,
            prosodic_accent,
            emotion_tension,
            scoop_intent,
            slur_intent,
            arch_intent,
            vib_intent,
        ]
    return prosody


def apply_zh_frame_ornaments_np(
    song_frame_res: np.ndarray,
    song_arrays: Dict[str, Any],
    note_f_starts: np.ndarray,
    notes_meta: Sequence[Dict[str, Any]],
    zh_ornament_boost: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Physical-millisecond (`10ms` frame) Mandarin `依字行腔` vocal ornament & tone-contour sculptor
    (`zh_ornament_boost == 0.0` returns `song_frame_res` untouched for 100% pure native Flow ablation!).
    Every window vanishes smoothly to `0` and zero-slope at `[f_s + 2 .. f_e - 2]`, preserving sub-cent
    `< 1c` inter-note seams while sculpting:
      1. Mandarin Tone-Aware SV Vowel Arch (`阳平扬升 / 上声抑扬 / 去声高起渐降 / 长音气息拱度`);
      2. Selective `挑音` (`+55ms` consonant-vowel crest flick on accented leaps/phrase starts);
      3. Selective `回音` (`+160ms` 120ms expressive mordent turn on medium-long lyrical notes);
      4. Selective `尾转音` (final `105ms` anticipatory grace turn into stepwise cadential transitions).
    """
    out_res = song_frame_res.copy()
    boost = float(np.clip(zh_ornament_boost, 0.0, 1.35))
    if boost <= 1e-3:
        return out_res

    rng = np.random.RandomState(int(seed) + 7919)
    n = int(song_arrays["n"])
    cat_id = song_arrays["cat_id"]
    dur_ms = song_arrays["dur_ms"]
    tone_id = song_arrays["tone_id"]
    d_prev = song_arrays["d_prev_semitones"]
    prev_v = song_arrays["prev_voiced_mask"]

    for i in range(n):
        if int(cat_id[i]) <= 1:
            continue
        f_s, f_e = int(note_f_starts[i]), int(note_f_starts[i + 1])
        L = f_e - f_s
        if L < 18:
            continue
        d_val = float(dur_ms[i])
        t_id = int(tone_id[i])
        t_ms = np.arange(L, dtype=np.float32) * float(FRAME_HOP_MS)
        seg = out_res[f_s:f_e]

        # 1. Tone-Aware SV Vowel Arch Deficit Support (keeps vowel body warm & buoyant, never dead-flat!)
        a_s = min(L - 4, max(3, int(round(45.0 / FRAME_HOP_MS))))
        a_e = min(L - 3, max(a_s + 4, int(round(min(d_val - 40.0, 340.0) / FRAME_HOP_MS))))
        if a_e > a_s + 3 and d_val >= 210.0:
            cur_peak = float(np.percentile(seg[a_s:a_e], 82))
            target_arch = 2.35 if t_id == 4 else (2.05 if t_id in (1, 2, 6) else 1.75)
            arch_def = max(0.0, target_arch - cur_peak) * min(1.0, 0.48 + 0.45 * boost)
            if arch_def > 0.12:
                u_a = np.linspace(0.0, 1.0, a_e - a_s, dtype=np.float32)
                if t_id == 4:
                    # Mandarin Tone 4 (`去声`): early bright crest (`u ~ 0.28`) tapering smoothly into body
                    w_a = np.sin(math.pi * (u_a ** 0.68)).astype(np.float32)
                elif t_id in (2, 6):
                    # Mandarin Tone 2 / Sandhi-2 (`阳平`): gentle dip then rising crest (`u ~ 0.68`)
                    w_a = (np.sin(math.pi * (u_a ** 1.35)) - 0.25 * np.sin(2.0 * math.pi * u_a)).astype(np.float32)
                elif t_id == 3:
                    # Mandarin Tone 3 (`上声`): subtle dip-and-rebound
                    w_a = (-0.38 * np.sin(math.pi * np.clip(u_a * 1.7, 0.0, 1.0)) + 0.72 * np.sin(math.pi * (u_a ** 1.5))).astype(np.float32)
                else:
                    w_a = (0.5 - 0.5 * np.cos(2.0 * math.pi * u_a)).astype(np.float32)
                seg[a_s:a_e] += arch_def * w_a

        # Parse `d_next` semitone step if next note is voiced
        dn_str = str(notes_meta[i].get("d_next", "REST"))
        next_voiced = dn_str not in ("REST", "BREATH")
        try:
            dn_semi = float(dn_str) if next_voiced else 0.0
        except ValueError:
            dn_semi = 0.0

        # 2. Selective `挑音` (Crisp Consonant-Vowel Flick at ~62ms on accented entries / leaps)
        is_accent_entry = (prev_v[i] <= 0.5 or abs(float(d_prev[i])) >= 2.0 or t_id == 4)
        p_flick = 0.36 * boost if is_accent_entry else 0.10 * boost
        if d_val >= 300.0 and L >= 28 and rng.rand() < p_flick:
            flick_amp = float(np.clip((1.35 + 0.95 * boost) * (0.85 + 0.30 * rng.rand()), 1.1, 2.55))
            w_f = np.exp(-0.5 * ((t_ms - 64.0) / 19.0) ** 2).astype(np.float32)
            w_f[:2] = 0.0
            w_f[-2:] = 0.0
            seg += flick_amp * w_f

        # 3. Selective `回音` (Expressive 120ms Mordent Turn at 115..235ms on medium-long lyrical notes)
        elif 430.0 <= d_val <= 880.0 and L >= 42 and rng.rand() < (0.42 * boost):
            m_s = int(round(105.0 / FRAME_HOP_MS))
            m_e = min(L - 6, int(round(230.0 / FRAME_HOP_MS)))
            if m_e - m_s >= 9:
                u_m = np.linspace(0.0, 1.0, m_e - m_s, dtype=np.float32)
                env_m = (0.5 - 0.5 * np.cos(2.0 * math.pi * u_m)).astype(np.float32)
                turn_amp = float(np.clip((1.55 + 0.95 * boost), 1.3, 2.65))
                seg[m_s:m_e] += turn_amp * env_m * np.sin(2.0 * math.pi * u_m).astype(np.float32)

        # 4. Selective `尾转音` (Anticipatory Cadential Grace Turn in final 110ms before stepwise move)
        if d_val >= 500.0 and L >= 48 and next_voiced and 1.0 <= abs(dn_semi) <= 4.0 and rng.rand() < (0.58 * boost):
            g_len = min(11, L // 4)
            g_s = L - 2 - g_len
            g_e = L - 2
            if g_e - g_s >= 7:
                u_g = np.linspace(0.0, 1.0, g_e - g_s, dtype=np.float32)
                dir_n = 1.0 if dn_semi > 0.0 else -1.0
                # Graceful reverse-dip then anticipatory lift (`回折尾转音`) vanishing smoothly at `L - 2`
                grace_wave = (-0.55 * np.sin(math.pi * np.clip(u_g * 1.8, 0.0, 1.0)) + 1.15 * np.sin(math.pi * (u_g ** 1.4))) * (
                    0.5 - 0.5 * np.cos(2.0 * math.pi * u_g)
                )
                grace_amp = float(np.clip(1.65 + 1.05 * boost, 1.4, 2.85))
                seg[g_s:g_e] += dir_n * grace_amp * grace_wave.astype(np.float32)

        out_res[f_s:f_e] = seg
    return out_res


def predict_song_with_gliss_v5(
    model: GlissV5Model,
    pbir_doc: Dict[str, Any],
    lang: str = "ja",
    neume_doc: Optional[Dict[str, Any]] = None,
    n_steps: int = 16,
    cfg_scale: float = 1.85,
    temperature: float = 1.00,
    tension: float = 1.0,
    style_temp: float = 0.85,
    t0_bridge: float = 0.0,
    vib_boost: float = 0.0,
    zh_ornament_boost: float = 0.0,
    use_score_prosody: bool = False,
    regularize_mode: str = "10ms_clean",
    corpus_weights: Optional[Dict[str, float]] = None,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Runs full-song `Gliss v5.3` inference (standalone OR optional `Neume × Gliss v5.3`) and returns
    an enriched `PBIR-v1` document with continuous `10ms` song-space single-pass regularization
    (`regularize_mode="10ms_clean"` -> `0.00c` cross-note seams, or `"none"` for raw ablation).
    """
    dev = device or next(model.parameters()).device
    out_doc = copy.deepcopy(pbir_doc)
    arr = prepare_song_global_arrays(out_doc, lang=lang, use_pinyin_tone_prior=False)
    n = arr["n"]
    if n == 0:
        return out_doc

    eff_weights = corpus_weights if corpus_weights is not None else DEFAULT_V5_CORPUS_WEIGHTS
    frame_lengths = arr["frame_lengths"]
    T_song = int(np.sum(frame_lengths))
    song_frame_base = build_frame_legato_carrier_np(arr["midi"], frame_lengths, arr["cat_id"], hop_ms=FRAME_HOP_MS)
    song_frame_res = np.zeros(T_song, dtype=np.float32)
    song_vib_amp = np.zeros(T_song, dtype=np.float32)

    neume_prosody_song: Optional[np.ndarray] = None
    neume_frame_res_song: Optional[np.ndarray] = None
    if neume_doc is not None:
        neume_prosody_song, neume_frame_res_song = extract_neume_prosody_and_frames_for_song(neume_doc, arr, dev)
    elif use_score_prosody:
        neume_prosody_song = build_score_prosody_intent_np(arr, tension=tension)

    note_f_starts = np.zeros(n + 1, dtype=np.int64)
    note_f_starts[1:] = np.cumsum(frame_lengths)

    chunks = partition_song_into_breath_chunks(arr["cat_id"], frame_lengths)
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))

    for ws, cs, ce, we in chunks:
        sub_len = frame_lengths[ws:we]
        f_ws, f_we = int(note_f_starts[ws]), int(note_f_starts[we])
        f_cs, f_ce = int(note_f_starts[cs]), int(note_f_starts[ce])

        # Compute song-level Verse-to-Chorus relative pitch climax lift for this phrase (`Opus P0-2`)
        v_midis = arr["midi"][cs:ce][(arr["cat_id"][cs:ce] >= 2) & (arr["midi"][cs:ce] > 0)]
        if len(v_midis) > 0:
            delta_pitch = float(np.mean(v_midis)) - arr["song_med_midi"]
            climax_mult = float(np.clip(1.0 + 0.032 * delta_pitch, 0.88, 1.22))
        else:
            climax_mult = 1.0
        eff_phrase_tension = float(tension) * climax_mult

        batch_chunk = {
            "midi": torch.from_numpy(arr["midi"][ws:we]).unsqueeze(0).to(dev),
            "dur_ms": torch.from_numpy(arr["dur_ms"][ws:we]).unsqueeze(0).to(dev),
            "cat_id": torch.from_numpy(arr["cat_id"][ws:we]).unsqueeze(0).to(dev),
            "onset_id": torch.from_numpy(arr["onset_id"][ws:we]).unsqueeze(0).to(dev),
            "rhyme_id": torch.from_numpy(arr["rhyme_id"][ws:we]).unsqueeze(0).to(dev),
            "tone_id": torch.from_numpy(arr["tone_id"][ws:we]).unsqueeze(0).to(dev),
            "d_prev_idx": torch.from_numpy(arr["d_prev_idx"][ws:we]).unsqueeze(0).to(dev),
            "d_next_idx": torch.from_numpy(arr["d_next_idx"][ws:we]).unsqueeze(0).to(dev),
            "lang_id": torch.full((1, we - ws), int(arr["lang_id"]), dtype=torch.long, device=dev),
            "corpus_id": torch.from_numpy(arr["corpus_id"][ws:we]).unsqueeze(0).to(dev),
            "tech_id": torch.from_numpy(arr["tech_id"][ws:we]).unsqueeze(0).to(dev),
            "cont_feats": torch.from_numpy(arr["cont_feats"][ws:we]).unsqueeze(0).to(dev),
            "valid_mask": torch.ones((1, we - ws), dtype=torch.bool, device=dev),
            "frame_lengths": torch.from_numpy(sub_len).unsqueeze(0).long().to(dev),
            "frame_base": torch.from_numpy(song_frame_base[f_ws:f_we]).unsqueeze(0).to(dev),
        }

        neume_p_chunk = None
        r_init_chunk = None
        eff_t0 = 0.0
        res_sc = float(getattr(model.cfg, "res_scale", 8.0))
        if neume_prosody_song is not None:
            neume_p_chunk = torch.from_numpy(neume_prosody_song[ws:we]).unsqueeze(0).to(dev)
        if neume_frame_res_song is not None and t0_bridge > 0.0:
            r_init_chunk = torch.from_numpy(neume_frame_res_song[f_ws:f_we] / res_sc).unsqueeze(0).to(dev)
            eff_t0 = float(t0_bridge)

        pred = model.sample_frames(
            batch=batch_chunk,
            n_steps=n_steps,
            cfg_scale=cfg_scale,
            temperature=temperature,
            tension=eff_phrase_tension,
            style_temp=style_temp,
            corpus_weights=eff_weights,
            neume_prosody=neume_p_chunk,
            r_init_norm=r_init_chunk,
            t_start=eff_t0,
            vib_boost=vib_boost,
            generator=gen,
        )
        res_w = pred["frame_res"].squeeze(0).cpu().numpy()
        vib_w = pred["pred_vib_amp"].squeeze(0).cpu().numpy()

        rel_s = f_cs - f_ws
        rel_e = f_ce - f_ws
        core_res = res_w[rel_s:rel_e].copy()

        # If split mid-phrase (no REST at `cs - 1`), apply a 3-frame (30ms) C^0 offset splice (DC only, never phase mix!)
        if cs > 0 and int(arr["cat_id"][cs - 1]) >= 2 and f_cs > 0 and len(core_res) >= 4:
            jump = song_frame_res[f_cs - 1] - core_res[0]
            if abs(jump) > 0.2:
                decay = np.linspace(1.0, 0.0, min(6, len(core_res)), dtype=np.float32)
                core_res[: len(decay)] += jump * decay

        song_frame_res[f_cs:f_ce] = core_res
        song_vib_amp[f_cs:f_ce] = vib_w[rel_s:rel_e]

    notes_out = out_doc.get("notes", [])
    if int(arr["lang_id"]) == LANG_TO_ID["Chinese"] and zh_ornament_boost > 1e-3:
        song_frame_res = apply_zh_frame_ornaments_np(
            song_frame_res=song_frame_res,
            song_arrays=arr,
            note_f_starts=note_f_starts,
            notes_meta=notes_out,
            zh_ornament_boost=zh_ornament_boost,
            seed=seed,
        )

    reg_m = str(regularize_mode or "10ms_clean").strip().lower()
    if reg_m == "10ms_clean":
        # Continuous 10ms song-space single-pass soft regularization BEFORE PBIR-64 slicing:
        # preserves exact `0.00c` voiced-to-voiced seams across every note boundary!
        song_frame_res = regularize_song_10ms_frames_np(
            song_frame_base=song_frame_base,
            song_frame_res=song_frame_res,
            frame_lengths=frame_lengths,
            cat_ids=arr["cat_id"],
            midi_seq=arr["midi"],
            hop_ms=FRAME_HOP_MS,
        )
    elif reg_m != "none":
        raise ValueError(f"Unsupported regularize_mode='{regularize_mode}'. Expected '10ms_clean' or 'none'.")
    song_frame_abs = song_frame_base + song_frame_res

    y_64_all, _ = frames_10ms_to_notes_64grid_np(
        frame_abs_tenth_semi=song_frame_abs,
        midi_seq=arr["midi"],
        dur_ms_seq=arr["dur_ms"],
        frame_lengths=frame_lengths,
        cat_ids=arr["cat_id"],
        hop_ms=FRAME_HOP_MS,
    )

    out_doc["track"] = "gliss-v5.3"
    out_doc["seed"] = int(seed)
    out_doc["tension"] = round(float(tension), 3)
    out_doc["regularize_mode"] = reg_m

    for i in range(n):
        item = notes_out[i]
        if int(arr["cat_id"][i]) <= 1:
            item["pitch_contour_64"] = None
            item["mode2_ir"] = None
            continue
        f_s, f_e = int(note_f_starts[i]), int(note_f_starts[i + 1])
        vib_amp_note = float(np.percentile(song_vib_amp[f_s:f_e], 80)) if f_e > f_s else 0.0
        vib_prob_est = float(np.clip((vib_amp_note - 1.2) / 2.8, 0.0, 1.0))

        nf = UstNoteFeature(
            idx=int(item["id"]),
            lyric=str(item.get("lyric", "a")),
            cat=str(item.get("cat", "cv")),
            midi=int(arr["midi"][i]),
            length_ticks=int(arr["ticks"][i]),
            dur_ms=int(round(float(arr["dur_ms"][i]))),
            d_prev=str(item.get("d_prev", "0")),
            d_next=str(item.get("d_next", "0")),
        )
        y_reg = np.asarray(y_64_all[i], dtype=np.float32)
        m2_ir = contour_64grid_to_claudia_mode2(
            y_grid=y_reg,
            nf=nf,
            pbs_x_pred=-40.0,
            vibrato_prob=vib_prob_est,
            already_regularized=True,
        )
        item["pitch_contour_64"] = [round(float(v), 3) for v in y_reg.tolist()]
        item["note_vibrato_prob"] = round(vib_prob_est, 4)
        item["note_tone_id"] = int(arr["tone_id"][i])
        item["spline_raw"] = {"pbs_x": -40.0}
        item["mode2_ir"] = m2_ir

    return out_doc


# ==============================================================================
# Tier-0 Objective Evaluation & Round-Trip Fidelity Suite (`Opus Tier-0`)
# ==============================================================================
def evaluate_v5_pbir_fidelity(pbir_doc: Dict[str, Any]) -> Dict[str, float]:
    """
    Computes Tier-0 objective metrics on a generated `PBIR-v1` document (`Opus P1-5 / Tier-0`):
      1. `seam_jump_p95_c`: 95th-percentile pitch discontinuity (cents) at inter-note `PBS` handoffs;
      2. `mode2_roundtrip_rmse_c`: Full-contour RMSE (cents) between `pitch_contour_64` and rendered `mode2_ir`;
      3. `mode2_vib_band_rmse_c`: High-pass (`>3.5 Hz`) vibrato band round-trip RMSE (cents);
      4. `sustained_vib_pct`: % of sustained notes (`dur >= 420ms`) carrying `>= 3` alternating extrema (`>= 12c`);
      5. `vib_amp_median_c` & `vib_rate_median_hz`: Median vibrato half-amplitude (cents) and rate (Hz);
      6. `vowel_arch_ge_20c_pct`: % of non-descending voiced notes reaching `>= +20c` active vowel arch.
    """
    notes = pbir_doc.get("notes", [])
    seam_jumps_c: List[float] = []
    rt_sq_errs: List[float] = []
    rt_vib_sq_errs: List[float] = []
    arch_flags: List[float] = []
    crests_c: List[float] = []
    body_clip_flags: List[float] = []
    postrest_mins_c: List[float] = []
    sus_med_abs_c_list: List[float] = []

    sustained_cnt = 0
    vib_cnt = 0
    vib_amps_c: List[float] = []
    vib_rates_hz: List[float] = []

    prev_voiced_item: Optional[Dict[str, Any]] = None
    for item in notes:
        cat = str(item.get("cat", "rest"))
        c64 = item.get("pitch_contour_64")
        m2 = item.get("mode2_ir")
        if cat in ("rest", "breath_exit") or not isinstance(c64, list) or len(c64) != GRID_POINTS:
            prev_voiced_item = None
            continue

        y_64 = np.asarray(c64, dtype=np.float32)
        dur_ms = float(max(60, int(item.get("dur_ms", 250))))
        midi = int(item.get("midi", 60))
        tau_ms = build_note_evaluation_grid_ms(dur_ms, GRID_POINTS)
        dp_s = str(item.get("d_prev", "0"))

        # Track body clipping (`<-82c` or `>+92c`), sustain pitch center, and post-rest onset plunge
        body_seg = y_64[18:54]
        body_clip_flags.extend(((body_seg <= -8.2) | (body_seg >= 9.2)).astype(np.float32).tolist())
        sus_med_abs_c_list.append(abs(float(np.median(y_64[26:52]))) * 10.0)
        if dp_s in ("REST", "BREATH") or prev_voiced_item is None:
            m_onset = (tau_ms >= 0.0) & (tau_ms <= min(160.0, 0.70 * dur_ms))
            if np.any(m_onset):
                postrest_mins_c.append(float(np.min(y_64[m_onset])) * 10.0)

        # 1. Cross-note seam jump at `tau = -40ms`
        if prev_voiced_item is not None and dp_s not in ("REST", "BREATH"):
            prev_y64 = np.asarray(prev_voiced_item["pitch_contour_64"], dtype=np.float32)
            prev_dur = float(max(60, int(prev_voiced_item.get("dur_ms", 250))))
            prev_midi = int(prev_voiced_item.get("midi", 60))
            prev_tau = build_note_evaluation_grid_ms(prev_dur, GRID_POINTS)
            f_prev_at_handoff = 10.0 * prev_midi + float(np.interp(prev_dur - 40.0, prev_tau, prev_y64))
            f_curr_at_handoff = 10.0 * midi + float(np.interp(-40.0, tau_ms, y_64))
            seam_jumps_c.append(abs(f_curr_at_handoff - f_prev_at_handoff) * 10.0)

        # 2. Mode2 round-trip RMSE on uniform `10ms` grid inside `[0ms .. dur_ms - 55ms]` (fixes 1.8-2.9x non-uniform bias!)
        if isinstance(m2, dict) and m2.get("PBS") is not None:
            pbs_s = str(m2.get("PBS") or "-40")
            parts = pbs_s.replace(",", ";").split(";")
            px = float(parts[0]) if parts[0].strip() else -40.0
            if len(parts) > 1 and parts[1].strip():
                sy = float(parts[1])
            else:
                sy = -10.0 * float(dp_s) if dp_s not in ("REST", "BREATH") else 0.0
            pbw_l = [float(x) for x in str(m2.get("PBW") or "60").split(",") if x.strip()]
            pby_l = parse_pby_values(m2.get("PBY"))
            y_m2 = render_mode2_anchors_to_64grid_np(px, sy, pbw_l, pby_l, dur_ms)
            t_hi = max(25.0, dur_ms - 55.0)
            t_ev = np.arange(0.0, t_hi + 1e-3, 10.0, dtype=np.float32)
            if len(t_ev) >= 3:
                u64 = np.interp(t_ev, tau_ms, y_64)
                um2 = np.interp(t_ev, tau_ms, y_m2)
                diff_c = (u64 - um2) * 10.0
                rt_sq_errs.extend((diff_c ** 2).tolist())
                if len(t_ev) >= 13:
                    w_hp = min(17, (len(t_ev) // 2) * 2 + 1)
                    pad = w_hp // 2
                    tr64 = np.convolve(np.pad(u64, (pad, pad), mode="edge"), np.ones(w_hp) / w_hp, mode="valid")[: len(u64)]
                    trm2 = np.convolve(np.pad(um2, (pad, pad), mode="edge"), np.ones(w_hp) / w_hp, mode="valid")[: len(um2)]
                    rt_vib_sq_errs.extend((((u64 - tr64) - (um2 - trm2)) * 10.0) ** 2)

        # 3. Vowel arch check & positive crest stats on non-descending notes
        try:
            dp_v = float(dp_s) if dp_s not in ("REST", "BREATH") else 0.0
        except ValueError:
            dp_v = 0.0
        if dp_v >= 0.0:
            c_peak = float(np.max(y_64[18:52])) * 10.0
            crests_c.append(c_peak)
            arch_flags.append(1.0 if c_peak >= 20.0 else 0.0)

        # 4. Sustained vibrato audit (`dur >= 420ms` on uniform 10ms sustain with strict alternating extrema!)
        if dur_ms >= 420.0:
            sustained_cnt += 1
            t_st = min(130.0, 0.25 * dur_ms)
            t_uni = np.arange(t_st, max(t_st + 40.0, dur_ms - 25.0), 10.0, dtype=np.float32)
            if len(t_uni) >= 24:
                y_uni_c = np.interp(t_uni, tau_ms, y_64) * 10.0
                win = min(17, (len(y_uni_c) // 2) * 2 + 1)
                pad = win // 2
                trend = np.convolve(np.pad(y_uni_c, (pad, pad), mode="edge"), np.ones(win) / win, mode="valid")[: len(y_uni_c)]
                osc = y_uni_c - trend
                # Strictly alternating local peaks (+1) and troughs (-1) with >= 12c swing!
                ext: List[Tuple[int, float, int]] = []
                for k in range(1, len(osc) - 1):
                    is_pk = (osc[k] > osc[k - 1] and osc[k] >= osc[k + 1])
                    is_tr = (osc[k] < osc[k - 1] and osc[k] <= osc[k + 1])
                    if not (is_pk or is_tr):
                        continue
                    sgn = 1 if is_pk else -1
                    val = float(osc[k])
                    if not ext:
                        ext.append((k, val, sgn))
                    elif ext[-1][2] == sgn:
                        # Keep stronger extremum of same polarity
                        if (sgn == 1 and val > ext[-1][1]) or (sgn == -1 and val < ext[-1][1]):
                            ext[-1] = (k, val, sgn)
                    elif abs(val - ext[-1][1]) >= 12.0:
                        ext.append((k, val, sgn))
                if len(ext) >= 4:
                    swings = [0.5 * abs(ext[m][1] - ext[m - 1][1]) for m in range(1, len(ext))]
                    med_amp = float(np.median(swings))
                    span_s = max(0.08, (ext[-1][0] - ext[0][0]) * 0.01)
                    half_cycles = len(ext) - 1
                    rate_hz = (half_cycles / 2.0) / span_s
                    if med_amp >= 8.0 and 4.0 <= rate_hz <= 8.0:
                        vib_cnt += 1
                        vib_amps_c.append(med_amp)
                        vib_rates_hz.append(rate_hz)

        prev_voiced_item = item

    postrest_lt65_pct = (
        round(100.0 * float(np.mean([1.0 if v < -65.0 else 0.0 for v in postrest_mins_c])), 1)
        if postrest_mins_c
        else 0.0
    )
    return {
        "seam_jump_p95_c": round(float(np.percentile(seam_jumps_c, 95)), 2) if seam_jumps_c else 0.0,
        "seam_jump_max_c": round(float(np.max(seam_jumps_c)), 2) if seam_jumps_c else 0.0,
        "mode2_roundtrip_rmse_c": round(math.sqrt(float(np.mean(rt_sq_errs))), 2) if rt_sq_errs else 0.0,
        "mode2_vib_band_rmse_c": round(math.sqrt(float(np.mean(rt_vib_sq_errs))), 2) if rt_vib_sq_errs else 0.0,
        "sustained_vib_pct": round(100.0 * vib_cnt / max(1, sustained_cnt), 1),
        "vib_amp_median_c": round(float(np.median(vib_amps_c)), 1) if vib_amps_c else 0.0,
        "vib_rate_median_hz": round(float(np.median(vib_rates_hz)), 2) if vib_rates_hz else 0.0,
        "vowel_arch_ge_20c_pct": round(100.0 * float(np.mean(arch_flags)), 1) if arch_flags else 0.0,
        "crest_p90_c": round(float(np.percentile(crests_c, 90)), 1) if crests_c else 0.0,
        "sus_med_abs_c": round(float(np.median(sus_med_abs_c_list)), 2) if sus_med_abs_c_list else 0.0,
        "postrest_lt65_pct": postrest_lt65_pct,
        "postrest_min_c": round(float(np.min(postrest_mins_c)), 1) if postrest_mins_c else 0.0,
        "body_clip_pct": round(100.0 * float(np.mean(body_clip_flags)), 2) if body_clip_flags else 0.0,
    }


def audit_on_disk_exports(
    ust_path: Optional[Path] = None,
    ustx_mode2_path: Optional[Path] = None,
    ustx_pitd_path: Optional[Path] = None,
    svp_path: Optional[Path] = None,
    is_zh_cvvc: bool = False,
) -> Dict[str, Any]:
    """
    True On-Disk Roundtrip Tier-0 Verification Gate (`Council P0`):
    Reads back the ACTUAL compiled `.ust`, `*_mode2.ustx`, `*_pure_pitd.ustx`, and `.svp` files
    from disk to guarantee zero Mode1 tag leaks, zero stripped CVVC `[VC]` PBY, zero invalid
    `jw/qw/xw` aliases, zero `snap_first: true` y0 overwrites, smooth 5-tick `pitd` steps,
    and clean linear-mode `.svp` without `breath_exit` notes or VCV prefixes.
    """
    report: Dict[str, Any] = {"ok": True, "errors": []}

    # 1. Audit .ust on disk
    if ust_path is not None and Path(ust_path).exists():
        raw_bytes = Path(ust_path).read_bytes()
        text = None
        for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis", "gb18030"):
            try:
                text = raw_bytes.decode(enc)
                break
            except Exception:
                continue
        if text is None:
            text = raw_bytes.decode("latin-1", errors="ignore")
        mode1_tags = 0
        invalid_cvvc_alias = 0
        vc_total = 0
        vc_single_seg = 0
        in_note = False
        cur_lrc = ""
        cur_pbw_segs = 0
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("[#"):
                if in_note and is_zh_cvvc and " " in cur_lrc and not cur_lrc.startswith("- "):
                    vc_total += 1
                    if cur_pbw_segs < 2:
                        vc_single_seg += 1
                in_note = s[2:-1].isdigit()
                cur_lrc = ""
                cur_pbw_segs = 0
                continue
            if not in_note:
                continue
            k, _, v = s.partition("=")
            kl = k.strip().lower()
            vs = v.strip()
            if kl in ("pbtype", "pitchbend", "pbstart"):
                mode1_tags += 1
            elif kl == "lyric":
                cur_lrc = vs
                if is_zh_cvvc and any(tok in vs.split() for tok in ("jw", "qw", "xw")):
                    invalid_cvvc_alias += 1
            elif kl == "pbw" and vs:
                cur_pbw_segs = len([x for x in vs.split(",") if x.strip()])
        if in_note and is_zh_cvvc and " " in cur_lrc and not cur_lrc.startswith("- "):
            vc_total += 1
            if cur_pbw_segs < 2:
                vc_single_seg += 1
        report["ust"] = {
            "mode1_tags": mode1_tags,
            "invalid_cvvc_alias": invalid_cvvc_alias,
            "vc_total": vc_total,
            "vc_single_seg": vc_single_seg,
        }
        if mode1_tags > 0:
            report["ok"] = False
            report["errors"].append(f"ust has {mode1_tags} legacy Mode1 tags")
        if invalid_cvvc_alias > 0:
            report["ok"] = False
            report["errors"].append(f"ust has {invalid_cvvc_alias} invalid jw/qw/xw CVVC aliases")
        if vc_single_seg > 0:
            report["ok"] = False
            report["errors"].append(f"ust has {vc_single_seg} single-segment VC notes (PBY would be stripped)")

    # Helper to load YAML cleanly (never silently pass .ustx audits when PyYAML is missing!)
    try:
        import yaml as _yaml  # type: ignore
    except Exception:
        _yaml = None
    if _yaml is None and (ustx_mode2_path is not None or ustx_pitd_path is not None):
        report["ok"] = False
        report["errors"].append("PyYAML is not installed; cannot verify exported .ustx files")

    # 2. Audit pure_mode2 .ustx on disk
    if ustx_mode2_path is not None and Path(ustx_mode2_path).exists() and _yaml is not None:
        doc = _yaml.safe_load(Path(ustx_mode2_path).read_text(encoding="utf-8"))
        vp = (doc.get("voice_parts") or [{}])[0]
        notes_u = vp.get("notes") or []
        curves_u = vp.get("curves") or []
        snap_overwrites = 0
        prev_end = -1
        prev_tone = None
        for nt in notes_u:
            pos = int(nt.get("position", 0))
            dur = int(nt.get("duration", 0))
            tone = int(nt.get("tone", 60))
            p = nt.get("pitch") or {}
            pts = p.get("data") or []
            sf = bool(p.get("snap_first", False))
            if sf and pts:
                y0 = float(pts[0].get("y", 0.0))
                if pos != prev_end or prev_tone is None:
                    if abs(y0) > 0.5:
                        snap_overwrites += 1
                else:
                    expected_snap_y = float(prev_tone - tone) * 10.0
                    if abs(y0 - expected_snap_y) > 0.5:
                        snap_overwrites += 1
            prev_end = pos + dur
            prev_tone = tone
        report["ustx_mode2"] = {
            "n_notes": len(notes_u),
            "n_curves": len(curves_u),
            "snap_overwrites": snap_overwrites,
        }
        if len(curves_u) != 0:
            report["ok"] = False
            report["errors"].append(f"ustx_mode2 must have 0 curves, got {len(curves_u)}")
        if snap_overwrites > 0:
            report["ok"] = False
            report["errors"].append(f"ustx_mode2 has {snap_overwrites} snap_first y0 overwrites")

    # 3. Audit pure_pitd .ustx on disk
    if ustx_pitd_path is not None and Path(ustx_pitd_path).exists() and _yaml is not None:
        doc = _yaml.safe_load(Path(ustx_pitd_path).read_text(encoding="utf-8"))
        vp = (doc.get("voice_parts") or [{}])[0]
        notes_u = vp.get("notes") or []
        curves_u = vp.get("curves") or []
        pitd_c = next((c for c in curves_u if c.get("abbr") == "pitd"), None)
        max_dpitd_5t = 0.0
        p99_dpitd_5t = 0.0
        breath_snapped = 0
        for nt in notes_u:
            lrc = str(nt.get("lyric", ""))
            if lrc.endswith(" R") and bool((nt.get("pitch") or {}).get("snap_first", False)):
                breath_snapped += 1
        if pitd_c and pitd_c.get("xs") and pitd_c.get("ys"):
            xs = np.asarray(pitd_c["xs"], dtype=np.int64)
            ys = np.asarray(pitd_c["ys"], dtype=np.float32)
            # Measure 5-tick step jumps on contiguous 5-tick samples
            dxs = np.diff(xs)
            dys = np.abs(np.diff(ys))
            m5 = (dxs == USTX_PITD_STEP_TICKS)
            if np.any(m5):
                max_dpitd_5t = float(np.max(dys[m5]))
                p99_dpitd_5t = float(np.percentile(dys[m5], 99))
        report["ustx_pitd"] = {
            "n_notes": len(notes_u),
            "has_pitd": pitd_c is not None,
            "max_dpitd_5tick_c": round(max_dpitd_5t, 1),
            "p99_dpitd_5tick_c": round(p99_dpitd_5t, 1),
            "breath_snapped": breath_snapped,
        }
        if pitd_c is None:
            report["ok"] = False
            report["errors"].append("ustx_pitd missing pitd curve")
        if breath_snapped > 0:
            report["ok"] = False
            report["errors"].append(f"ustx_pitd has {breath_snapped} snapped breath_exit notes")

    # 4. Audit .svp on disk
    if svp_path is not None and Path(svp_path).exists():
        svp = json.loads(Path(svp_path).read_text(encoding="utf-8"))
        tr = (svp.get("tracks") or [{}])[0]
        mg = tr.get("mainGroup") or {}
        pd = (mg.get("parameters") or {}).get("pitchDelta") or {}
        pts = pd.get("points") or []
        svp_notes = mg.get("notes") or []
        vcv_prefix_cnt = 0
        breath_cnt = 0
        for nt in svp_notes:
            lrc = str(nt.get("lyrics", ""))
            if lrc.startswith("- ") or (len(lrc.split()) >= 2 and lrc.split()[0].lower() in ("-", "a", "i", "u", "e", "o", "n")):
                vcv_prefix_cnt += 1
            if lrc.endswith(" R") or lrc.upper() == "R":
                breath_cnt += 1
        vals = [abs(float(pts[k])) for k in range(1, len(pts), 2)]
        phoneset = ((tr.get("mainRef") or {}).get("database") or {}).get("phoneset", "")
        report["svp"] = {
            "n_notes": len(svp_notes),
            "pitchDelta_mode": pd.get("mode"),
            "vcv_prefix_cnt": vcv_prefix_cnt,
            "breath_cnt": breath_cnt,
            "phoneset": phoneset,
            "max_abs_cents": round(max(vals), 1) if vals else 0.0,
        }
        if pd.get("mode") != "linear":
            report["ok"] = False
            report["errors"].append(f"svp pitchDelta mode='{pd.get('mode')}' (expected 'linear')")
        if vcv_prefix_cnt > 0:
            report["ok"] = False
            report["errors"].append(f"svp has {vcv_prefix_cnt} unstripped VCV lyrics")
        if breath_cnt > 0:
            report["ok"] = False
            report["errors"].append(f"svp has {breath_cnt} breath_exit/R singing notes")

    return report


def export_v5_zh_song_bundle(
    pbir_doc: Dict[str, Any],
    song_dir: Path,
    preset_prefix: str,
    song_tag: str,
    ustx_mode: str = "both",
) -> Dict[str, Path]:
    """
    Writes clean structured Chinese files (`cvvc_ust/`, `tieba_cvvc_ust/`, `openutau_ustx/`, `synthv_svp/`).
    `ustx_mode`: `"pure_mode2"`, `"pure_pitd"`, or `"both"` (writes selectable `*_mode2.ustx` AND `*_pure_pitd.ustx`).
    """
    for sub in ("cvvc_ust", "tieba_cvvc_ust", "openutau_ustx", "synthv_svp"):
        (song_dir / sub).mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    p_cvvc = song_dir / "cvvc_ust" / f"{preset_prefix}_{song_tag}_cvvc.ust"
    p_tieba = song_dir / "tieba_cvvc_ust" / f"{preset_prefix}_{song_tag}_tieba.ust"
    p_svp = song_dir / "synthv_svp" / f"{preset_prefix}_{song_tag}.svp"
    pbir_doc_to_zh_cvvc_ust(
        pbir_doc,
        p_cvvc,
        dialect="cvv_chinese",
        use_phrase_initial_prefix=True,
    )
    pbir_doc_to_zh_cvvc_ust(
        pbir_doc,
        p_tieba,
        dialect="tieba_cvvc",
        use_phrase_initial_prefix=False,
    )
    paths["cvvc_ust"] = p_cvvc
    paths["tieba_ust"] = p_tieba

    um = str(ustx_mode or "both").strip().lower()
    if um in ("pure_mode2", "both"):
        p_m2 = song_dir / "openutau_ustx" / f"{preset_prefix}_{song_tag}_cvvc_mode2.ustx"
        pbir_doc_to_zh_cvvc_ustx(
            pbir_doc,
            p_m2,
            dialect="cvv_chinese",
            use_phrase_initial_prefix=True,
            ustx_mode="pure_mode2",
        )
        paths["ustx_mode2"] = p_m2
    if um in ("pure_pitd", "both"):
        p_pd = song_dir / "openutau_ustx" / f"{preset_prefix}_{song_tag}_cvvc_pure_pitd.ustx"
        pbir_doc_to_zh_cvvc_ustx(
            pbir_doc,
            p_pd,
            dialect="cvv_chinese",
            use_phrase_initial_prefix=True,
            ustx_mode="pure_pitd",
        )
        paths["ustx_pitd"] = p_pd

    pbir_doc_to_svp(pbir_doc, p_svp)
    paths["svp"] = p_svp
    return paths


def export_v5_ja_song_bundle(
    pbir_doc: Dict[str, Any],
    template_ust: Path,
    out_dir: Path,
    out_stem: str,
    ustx_mode: str = "both",
) -> Dict[str, Path]:
    """
    Writes clean Japanese `.ust` + selectable `.ustx` (`*_mode2.ustx` and/or `*_pure_pitd.ustx`) + `.svp` bundle.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    p_ust = out_dir / f"{out_stem}.ust"
    p_svp = out_dir / f"{out_stem}.svp"
    pbir_doc_to_ust(pbir_doc, template_ust, p_ust)
    paths["ust"] = p_ust

    um = str(ustx_mode or "both").strip().lower()
    if um in ("pure_mode2", "both"):
        p_m2 = out_dir / f"{out_stem}_mode2.ustx"
        pbir_doc_to_ustx(pbir_doc, p_m2, ustx_mode="pure_mode2")
        paths["ustx_mode2"] = p_m2
    if um in ("pure_pitd", "both"):
        p_pd = out_dir / f"{out_stem}_pure_pitd.ustx"
        pbir_doc_to_ustx(pbir_doc, p_pd, ustx_mode="pure_pitd")
        paths["ustx_pitd"] = p_pd

    pbir_doc_to_svp(pbir_doc, p_svp)
    paths["svp"] = p_svp
    return paths
