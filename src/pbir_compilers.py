"""
Multi-Host Lossless Format Compilers for PBIR-v1 (`pbir_compilers.py`).

Compiles a pure, model-generated `PBIR-v1` intermediate representation dictionary (`pbir_doc`)
into:
  1. OpenUtau `.ustx` project file (`pbir_doc_to_ustx`):
     - Compiles discrete `mode2_ir` (`PBS`, `PBW`, `PBY`) into per-note OpenUtau `pitch` control
       points (`snap_first: true`, `data: [{x, y, shape: io}, ...]`).
     - Resamples the 64-point continuous relative pitch contour (`pitch_contour_64`, in `0.1 semitone`)
       onto OpenUtau's native `5 tick` step `pitd` curve (in `cents = 10 * v`), written to
       `curves: [{abbr: pitd, xs: [...], ys: [...]}]`.
  2. Synthesizer V Studio `.svp` project file (`pbir_doc_to_svp`):
     - Uses exact Synthesizer V Studio timing (`1 tick = 1,470,000 blicks` at 480 ticks/beat,
       `705,600,000 blicks/beat`).
     - Compiles the 64-point continuous pitch contour (`pitch_contour_64`, converted to `10 * v` cents)
       into `mainGroup.parameters.pitchDelta.points` (`[blick_0, cents_0, blick_1, cents_1, ...]`)
       with explicit `0.0` reset anchors across rest intervals, alongside `mainGroup.notes`.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pbir import (
    GRID_POINTS,
    PBIR_VERSION,
    build_note_evaluation_grid_ms,
    contour_64grid_to_claudia_mode2,
    expand_zh_pbir_to_cvvc_pbir,
    pbir_doc_to_zh_cvvc_ust,
    render_mode2_anchors_to_64grid_np,
)
from ust_pitch_injector import UstNoteFeature, normalize_zh_pinyin_lyric

TICKS_PER_BEAT: int = 480
BLICKS_PER_BEAT: int = 705_600_000
BLICKS_PER_TICK: int = BLICKS_PER_BEAT // TICKS_PER_BEAT  # 1,470,000 blicks/tick
USTX_PITD_STEP_TICKS: int = 5
NON_SINGING_CATS = ("rest", "breath_exit")
VALID_USTX_MODES = ("pure_mode2", "pure_pitd", "hybrid")


def _clean_svp_lyric(raw_lyric: str, is_zh: bool, is_pre_expanded_cvvc: bool) -> str:
    """Normalizes UTAU VCV / Mandarin Pinyin lyrics into clean Synthesizer V singing lyrics."""
    s = str(raw_lyric or "").strip()
    if not s:
        return "a"
    if s in ("-", "ー", "－"):
        return "-"
    if is_zh:
        if not is_pre_expanded_cvvc:
            return normalize_zh_pinyin_lyric(s)
        parts = s.split()
        if len(parts) >= 2 and parts[0] == "-":
            return parts[-1]
        return s
    # Japanese / general VCV prefix stripping (`"- な"` -> `"な"`, `"a か"` -> `"か"`, `"n だ"` -> `"だ"`)
    parts = s.split()
    if len(parts) >= 2 and parts[0].lower() in ("-", "a", "i", "u", "e", "o", "n", "r", "*"):
        s = parts[-1]
    elif s.startswith("- "):
        s = s[2:].strip()
    if s in ("-", "ー", "－"):
        return "-"
    return s or "a"


def _validate_pbir_doc(pbir_doc: Dict[str, Any]) -> None:
    ver = pbir_doc.get("pbir_version")
    if ver != PBIR_VERSION:
        raise ValueError(
            f"[PBIR Compiler Contract Error] Expected pbir_version='{PBIR_VERSION}', got '{ver}'"
        )


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-3:
        return str(int(round(val)))
    return f"{val:.1f}"


def _yaml_quote_lyric(lyric: str) -> str:
    if not lyric:
        return '""'
    # Quote strings starting with special YAML indicators (-, ?, :, etc.) or containing whitespace/quotes
    if (
        lyric[0] in "-?:,[]{}#&*!|>'\"%@`"
        or ":" in lyric
        or "#" in lyric
        or lyric.strip() != lyric
    ):
        escaped = lyric.replace("'", "''")
        return f"'{escaped}'"
    return lyric


def _parse_pbs_pbw_pby(
    mode2_ir: Dict[str, Any],
    d_prev: str,
) -> Tuple[float, float, List[float], List[float]]:
    """
    Parses Mode2 (`PBS`, `PBW`, `PBY`) strings into numeric `(pbs_x, start_y, pbw_list, pby_list)`.
    """
    pbs_str = str(mode2_ir.get("PBS") or "-40").strip()
    pbw_str = str(mode2_ir.get("PBW") or "").strip()
    pby_str = str(mode2_ir.get("PBY") or "").strip()

    pbs_parts = re.split(r"[;,]", pbs_str) if pbs_str else ["-40"]
    try:
        pbs_x = float(pbs_parts[0]) if pbs_parts[0].strip() else -40.0
    except ValueError:
        pbs_x = -40.0

    start_y: Optional[float] = None
    if len(pbs_parts) > 1 and pbs_parts[1].strip():
        try:
            start_y = float(pbs_parts[1])
        except ValueError:
            start_y = None

    if start_y is None:
        if d_prev not in ("REST", "BREATH"):
            try:
                start_y = -10.0 * float(int(d_prev))
            except ValueError:
                start_y = 0.0
        else:
            start_y = 0.0

    pbw_list: List[float] = []
    for tok in pbw_str.split(","):
        tok_s = tok.strip()
        if tok_s:
            try:
                pbw_list.append(float(tok_s))
            except ValueError:
                pbw_list.append(0.0)

    pby_list: List[float] = []
    if pby_str:
        for tok in pby_str.split(","):
            tok_s = tok.strip()
            if tok_s:
                try:
                    pby_list.append(float(tok_s))
                except ValueError:
                    pby_list.append(0.0)
            else:
                pby_list.append(0.0)

    return pbs_x, start_y, pbw_list, pby_list


def _resolve_note_mode2_and_contour64(
    item: Dict[str, Any],
    bpm: float,
    preserve_raw_contour: bool = False,
) -> Tuple[Dict[str, Optional[str]], np.ndarray]:
    """
    Ensures a voiced PBIR note has BOTH `mode2_ir` (`PBS`, `PBW`, `PBY`) and a 64-point
    continuous contour `y_grid` (in `0.1 semitone` units), deriving whichever is missing.
    """
    idx = int(item.get("id", 0))
    lyric = str(item.get("lyric", "a"))
    cat = str(item.get("cat", "vowel_glide"))
    midi = int(item.get("midi", 60))
    length_ticks = int(item.get("length_ticks", TICKS_PER_BEAT))
    default_dur_ms = int(round(length_ticks * (60000.0 / (max(1.0, bpm) * TICKS_PER_BEAT))))
    dur_ms = int(item.get("dur_ms", default_dur_ms))
    d_prev = str(item.get("d_prev", "0"))
    d_next = str(item.get("d_next", "0"))

    raw_contour = item.get("pitch_contour_64")
    raw_mode2 = item.get("mode2_ir")
    spline_raw = item.get("spline_raw") if isinstance(item.get("spline_raw"), dict) else {}

    has_contour = isinstance(raw_contour, list) and len(raw_contour) > 0
    has_mode2 = isinstance(raw_mode2, dict) and raw_mode2.get("PBS") is not None

    nf = UstNoteFeature(
        idx=idx,
        lyric=lyric,
        cat=cat,
        midi=midi,
        length_ticks=length_ticks,
        dur_ms=dur_ms,
        d_prev=d_prev,
        d_next=d_next,
    )
    pbs_x_pred = spline_raw.get("pbs_x") if isinstance(spline_raw, dict) else None
    vib_prob_val = item.get("note_vibrato_prob")
    if vib_prob_val is None and isinstance(spline_raw, dict):
        vib_prob_val = spline_raw.get("vibrato_prob")

    if has_contour:
        y_raw = np.asarray(raw_contour, dtype=np.float32)
        if has_mode2:
            mode2_ir: Dict[str, Optional[str]] = {
                "PBS": str(raw_mode2["PBS"]) if raw_mode2.get("PBS") is not None else None,
                "PBW": str(raw_mode2["PBW"]) if raw_mode2.get("PBW") is not None else None,
                "PBY": str(raw_mode2["PBY"]) if raw_mode2.get("PBY") is not None else None,
            }
        else:
            pbw_p = (
                np.asarray(spline_raw["pbw"], dtype=np.float32)
                if isinstance(spline_raw, dict) and "pbw" in spline_raw
                else None
            )
            pby_p = (
                np.asarray(spline_raw["pby"], dtype=np.float32)
                if isinstance(spline_raw, dict) and "pby" in spline_raw
                else None
            )
            mode2_ir = contour_64grid_to_claudia_mode2(
                y_grid=y_raw,
                nf=nf,
                pbs_x_pred=float(pbs_x_pred) if pbs_x_pred is not None else None,
                pbw_pred=pbw_p,
                pby_pred=pby_p,
                vibrato_prob=float(vib_prob_val) if vib_prob_val is not None else None,
                already_regularized=True,
            )
        if preserve_raw_contour:
            y_grid = y_raw
        elif mode2_ir.get("PBS") is not None:
            pbs_x, start_y, pbw_list, pby_list = _parse_pbs_pbw_pby(mode2_ir, d_prev)
            y_grid = render_mode2_anchors_to_64grid_np(
                pbs_x=pbs_x,
                start_y=start_y,
                pbw=pbw_list,
                pby=pby_list,
                dur_ms=float(dur_ms),
            )
        else:
            y_grid = np.zeros(GRID_POINTS, dtype=np.float32)
    elif has_mode2:
        mode2_ir = {
            "PBS": str(raw_mode2["PBS"]) if raw_mode2.get("PBS") is not None else None,
            "PBW": str(raw_mode2["PBW"]) if raw_mode2.get("PBW") is not None else None,
            "PBY": str(raw_mode2["PBY"]) if raw_mode2.get("PBY") is not None else None,
        }
        pbs_x, start_y, pbw_list, pby_list = _parse_pbs_pbw_pby(raw_mode2, d_prev)
        y_grid = render_mode2_anchors_to_64grid_np(
            pbs_x=pbs_x,
            start_y=start_y,
            pbw=pbw_list,
            pby=pby_list,
            dur_ms=float(dur_ms),
        )
    else:
        y_grid = np.zeros(GRID_POINTS, dtype=np.float32)
        mode2_ir = {"PBS": None, "PBW": None, "PBY": None}

    return mode2_ir, y_grid


def _mode2_ir_to_ustx_pitch_points(
    mode2_ir: Dict[str, Optional[str]],
    d_prev: str,
) -> List[Dict[str, Any]]:
    """
    Converts Mode2 (`PBS`, `PBW`, `PBY`) into OpenUtau `.ustx` `pitch.data` points:
    `[{x: ..., y: ..., shape: io}, ...]`.
    """
    if not mode2_ir or mode2_ir.get("PBS") is None:
        return [
            {"x": -40.0, "y": 0.0, "shape": "io"},
            {"x": 0.0, "y": 0.0, "shape": "io"},
        ]

    pbs_x, start_y, pbw_list, pby_list = _parse_pbs_pbw_pby(mode2_ir, d_prev)
    points: List[Dict[str, Any]] = [{"x": pbs_x, "y": start_y, "shape": "io"}]

    cur_x = pbs_x
    for k, w in enumerate(pbw_list):
        cur_x += w
        y_val = pby_list[k] if k < len(pby_list) else 0.0
        points.append({"x": cur_x, "y": y_val, "shape": "io"})

    if len(points) == 1:
        points.append({"x": max(0.0, cur_x + 40.0), "y": 0.0, "shape": "io"})
    elif abs(float(points[-1]["y"])) > 1e-4:
        points[-1]["y"] = 0.0

    return points


def pbir_doc_to_ustx(
    pbir_doc: Dict[str, Any],
    out_ustx_path: Path,
    ustx_mode: str = "pure_mode2",
) -> int:
    """
    Compiles a `PBIR-v1` document dictionary (`pbir_doc`) into an OpenUtau `.ustx` YAML project file.

    Supported `ustx_mode` options:
      - `"pure_mode2"` (default): Clean multi-knot Mode2 control points (`pitch.data`) ONLY,
        with `curves: []` (ZERO `pitd` overlay, zero Mode2-vs-`pitd` fighting, full manual editability)
        and accurate `snap_first` (`false` whenever `PBS` specifies explicit `;y0` or follows a rest/breath!).
      - `"pure_pitd"`: Delegates to `pbir_doc_to_pure_pitd_ustx` (Smooth Native Cosine Carrier +
        0.00c-lossless 5-tick continuous residual `pitd` curve).
      - `"hybrid"`: Mode2 control points + bounded interior residual `pitd` (`±80c`).
    """
    _validate_pbir_doc(pbir_doc)
    mode = str(ustx_mode or "pure_mode2").strip().lower()
    if mode not in VALID_USTX_MODES:
        raise ValueError(f"Unsupported ustx_mode='{ustx_mode}'. Expected one of {VALID_USTX_MODES}.")
    if mode == "pure_pitd":
        return pbir_doc_to_pure_pitd_ustx(pbir_doc, out_ustx_path)

    out_p = Path(out_ustx_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    bpm = float(pbir_doc.get("bpm", 120.0))
    source_name = Path(str(pbir_doc.get("source_name", out_p.stem))).stem
    lang_raw = str(pbir_doc.get("lang", "ja")).lower()
    is_zh = lang_raw in ("zh", "chinese") or source_name.upper().startswith("ZH_") or "_ZH_" in source_name.upper()
    is_pre_expanded_cvvc = bool(pbir_doc.get("cvvc_dialect"))
    notes_ir: List[Dict[str, Any]] = list(pbir_doc.get("notes", []))

    ticks_per_ms = (bpm * float(TICKS_PER_BEAT)) / 60000.0  # bpm / 125.0

    ustx_notes_yaml: List[str] = []
    pitd_tick_map: Dict[int, int] = {}
    voiced_count = 0
    cur_pos_ticks = 0
    prev_voiced_end_ticks: Optional[int] = None

    for item in notes_ir:
        length_ticks = max(1, int(item.get("length_ticks", TICKS_PER_BEAT)))
        pos_ticks = cur_pos_ticks
        cur_pos_ticks += length_ticks

        cat = str(item.get("cat", "rest"))
        if cat == "rest":
            prev_voiced_end_ticks = None
            if mode == "hybrid":
                start_5 = (pos_ticks // USTX_PITD_STEP_TICKS) * USTX_PITD_STEP_TICKS
                end_5 = ((pos_ticks + length_ticks) // USTX_PITD_STEP_TICKS) * USTX_PITD_STEP_TICKS
                pitd_tick_map.setdefault(start_5, 0)
                pitd_tick_map.setdefault(end_5, 0)
            continue

        if cat == "breath_exit":
            prev_voiced_end_ticks = None
            if not is_zh:
                # Preserve Japanese VCV breath-exit (`a R`, `i R`) as a flat, unsnapped breath note
                b_midi = int(item.get("midi", 60))
                b_lyric = str(item.get("lyric", "a R"))
                ustx_notes_yaml.extend([
                    f"  - position: {pos_ticks}",
                    f"    duration: {length_ticks}",
                    f"    tone: {b_midi}",
                    f"    lyric: {_yaml_quote_lyric(b_lyric)}",
                    "    pitch:",
                    "      data:",
                    "      - {x: 0, y: 0, shape: io}",
                    "      - {x: 20, y: 0, shape: io}",
                    "      snap_first: false",
                    "    vibrato: {length: 0, period: 175, depth: 25, in: 10, out: 10, shift: 0, drift: 0, vol_link: 0}",
                    "    tuning: 0",
                    "    phoneme_expressions: []",
                    "    phoneme_overrides: []",
                ])
            if mode == "hybrid":
                start_5 = (pos_ticks // USTX_PITD_STEP_TICKS) * USTX_PITD_STEP_TICKS
                end_5 = ((pos_ticks + length_ticks) // USTX_PITD_STEP_TICKS) * USTX_PITD_STEP_TICKS
                pitd_tick_map.setdefault(start_5, 0)
                pitd_tick_map.setdefault(end_5, 0)
            continue

        voiced_count += 1
        midi = int(item.get("midi", 60))
        lyric = str(item.get("lyric", "a"))
        if is_zh and not is_pre_expanded_cvvc:
            lyric = normalize_zh_pinyin_lyric(lyric)
        d_prev = str(item.get("d_prev", "0"))
        default_dur_ms = int(round(length_ticks / max(1e-6, ticks_per_ms)))
        dur_ms = max(20, int(item.get("dur_ms", default_dur_ms)))

        mode2_ir, y_grid = _resolve_note_mode2_and_contour64(item, bpm)
        pitch_points = _mode2_ir_to_ustx_pitch_points(mode2_ir, d_prev)

        # OpenUtau `snap_first: true` OVERWRITES `data[0].y` with `(prev_tone - curr_tone)*10` (or `0` after rest).
        # Only set `snap_first: true` when `PBS` has NO explicit `;y0` AND previous note is contiguous voiced!
        pbs_raw = str(mode2_ir.get("PBS") or "").strip()
        pbs_parts = re.split(r"[;,]", pbs_raw) if pbs_raw else []
        has_explicit_y0 = len(pbs_parts) > 1 and bool(pbs_parts[1].strip())
        prev_is_contig_voiced = (prev_voiced_end_ticks is not None) and (prev_voiced_end_ticks == pos_ticks)
        snap_first_flag = (not has_explicit_y0) and prev_is_contig_voiced and (d_prev not in ("REST", "BREATH"))
        prev_voiced_end_ticks = pos_ticks + length_ticks

        # Format note YAML block
        ustx_notes_yaml.append(f"  - position: {pos_ticks}")
        ustx_notes_yaml.append(f"    duration: {length_ticks}")
        ustx_notes_yaml.append(f"    tone: {midi}")
        ustx_notes_yaml.append(f"    lyric: {_yaml_quote_lyric(lyric)}")
        ustx_notes_yaml.append("    pitch:")
        ustx_notes_yaml.append("      data:")
        for pt in pitch_points:
            x_s = _fmt_num(float(pt["x"]))
            y_s = _fmt_num(float(pt["y"]))
            shape_s = str(pt.get("shape", "io"))
            ustx_notes_yaml.append(f"      - {{x: {x_s}, y: {y_s}, shape: {shape_s}}}")
        ustx_notes_yaml.append(f"      snap_first: {'true' if snap_first_flag else 'false'}")
        ustx_notes_yaml.append(
            "    vibrato: {length: 0, period: 175, depth: 25, in: 10, out: 10, shift: 0, drift: 0, vol_link: 0}"
        )
        ustx_notes_yaml.append("    tuning: 0")
        ustx_notes_yaml.append("    phoneme_expressions: []")
        ustx_notes_yaml.append("    phoneme_overrides: []")

        if mode == "hybrid":
            # Optional legacy hybrid residual pitd inside the note interior
            start_5 = (pos_ticks // USTX_PITD_STEP_TICKS) * USTX_PITD_STEP_TICKS
            end_5 = ((pos_ticks + length_ticks) // USTX_PITD_STEP_TICKS) * USTX_PITD_STEP_TICKS
            pitd_tick_map[start_5] = 0
            raw_c64 = item.get("pitch_contour_64")
            next_is_voiced = str(item.get("d_next", "REST")) not in ("REST", "BREATH")
            tail_cut_ms = min(58.0, 0.36 * float(dur_ms)) if next_is_voiced else 22.0
            if isinstance(raw_c64, list) and len(raw_c64) == GRID_POINTS and length_ticks >= 40:
                y_tgt = np.asarray(raw_c64, dtype=np.float32)
                tau_n = build_note_evaluation_grid_ms(float(dur_ms), GRID_POINTS)
                res_c_64 = (y_tgt - y_grid) * 10.0  # cents
                t_in_lo = start_5 + USTX_PITD_STEP_TICKS
                t_in_hi = end_5 - USTX_PITD_STEP_TICKS
                if t_in_hi > t_in_lo:
                    for tk in range(t_in_lo, t_in_hi + 1, USTX_PITD_STEP_TICKS):
                        tau_tk = (tk - pos_ticks) / max(1e-6, ticks_per_ms)
                        if tau_tk < 16.0 or tau_tk > float(dur_ms) - tail_cut_ms:
                            continue
                        w_edge = min(1.0, (tau_tk - 16.0) / 18.0, (float(dur_ms) - tail_cut_ms - tau_tk) / 20.0)
                        r_val = float(np.interp(tau_tk, tau_n, res_c_64)) * max(0.0, w_edge)
                        if abs(r_val) >= 2.0:
                            pitd_tick_map[tk] = int(round(float(np.clip(r_val, -80.0, 80.0))))
            pitd_tick_map[end_5] = 0

    sorted_ticks = sorted(pitd_tick_map.keys()) if mode == "hybrid" else []
    pitd_xs_str = ", ".join(str(t) for t in sorted_ticks)
    pitd_ys_str = ", ".join(str(pitd_tick_map[t]) for t in sorted_ticks)

    total_duration = max(cur_pos_ticks, TICKS_PER_BEAT * 4)
    bpm_str = _fmt_num(bpm)
    comment_str = (
        'comment: "Compiled from PBIR-v1 (Gliss v5.3 Pure Mode2 — Editable Control Points, Zero pitd)"'
        if mode == "pure_mode2"
        else 'comment: "Compiled from PBIR-v1 (Gliss v5.3 Hybrid Mode2 + Residual pitd)"'
    )

    src_q = _yaml_quote_lyric(source_name)
    header_lines = [
        f"name: {src_q}",
        comment_str,
        "output_dir: Vocal",
        "cache_dir: UCache",
        'ustx_version: "0.10"',
        f"bpm: {bpm_str}",
        "beat_per_bar: 4",
        "beat_unit: 4",
        "expressions:",
        "  dyn:",
        "    name: dynamics (curve)",
        "    abbr: dyn",
        "    type: Curve",
        "    min: -240",
        "    max: 120",
        "    default_value: 0",
        "    is_flag: false",
        '    flag: ""',
        "    skip_output_if_default: false",
        "  pitd:",
        "    name: pitch deviation (curve)",
        "    abbr: pitd",
        "    type: Curve",
        "    min: -1200",
        "    max: 1200",
        "    default_value: 0",
        "    is_flag: false",
        '    flag: ""',
        "    skip_output_if_default: false",
        "  clr:",
        "    name: voice color",
        "    abbr: clr",
        "    type: Options",
        "    min: 0",
        "    max: -1",
        "    default_value: 0",
        "    is_flag: false",
        "    options: []",
        "    skip_output_if_default: false",
        "  eng:",
        "    name: resampler engine",
        "    abbr: eng",
        "    type: Options",
        "    min: 0",
        "    max: 1",
        "    default_value: 0",
        "    is_flag: false",
        "    options:",
        '    - ""',
        "    - worldline",
        "    skip_output_if_default: false",
        "  vel:",
        "    name: velocity",
        "    abbr: vel",
        "    type: Numerical",
        "    min: 0",
        "    max: 200",
        "    default_value: 100",
        "    is_flag: false",
        '    flag: ""',
        "    skip_output_if_default: false",
        "  vol:",
        "    name: volume",
        "    abbr: vol",
        "    type: Numerical",
        "    min: 0",
        "    max: 200",
        "    default_value: 100",
        "    is_flag: false",
        '    flag: ""',
        "    skip_output_if_default: false",
        "  atk:",
        "    name: attack",
        "    abbr: atk",
        "    type: Numerical",
        "    min: 0",
        "    max: 200",
        "    default_value: 100",
        "    is_flag: false",
        '    flag: ""',
        "    skip_output_if_default: false",
        "  dec:",
        "    name: decay",
        "    abbr: dec",
        "    type: Numerical",
        "    min: 0",
        "    max: 100",
        "    default_value: 0",
        "    is_flag: false",
        '    flag: ""',
        "    skip_output_if_default: false",
        "  gen:",
        "    name: gender",
        "    abbr: gen",
        "    type: Numerical",
        "    min: -100",
        "    max: 100",
        "    default_value: 0",
        "    is_flag: true",
        "    flag: g",
        "    skip_output_if_default: false",
        "  bre:",
        "    name: breath",
        "    abbr: bre",
        "    type: Numerical",
        "    min: 0",
        "    max: 100",
        "    default_value: 0",
        "    is_flag: true",
        "    flag: B",
        "    skip_output_if_default: false",
        "exp_selectors:",
        "- dyn",
        "- pitd",
        "- clr",
        "- eng",
        "- vel",
        "- vol",
        "- atk",
        "- dec",
        "- gen",
        "- bre",
        "exp_primary: 0",
        "exp_secondary: 1",
        "key: 0",
        "time_signatures:",
        "- bar_position: 0",
        "  beat_per_bar: 4",
        "  beat_unit: 4",
        "tempos:",
        "- position: 0",
        f"  bpm: {bpm_str}",
        "tracks:",
        '- singer: ""',
        (
            "  phonemizer: OpenUtau.Plugin.Builtin.ChineseCVVCPhonemizer"
            if (is_zh and not is_pre_expanded_cvvc)
            else "  phonemizer: OpenUtau.Core.DefaultPhonemizer"
        ),
        "  renderer_settings:",
        "    renderer: CLASSIC",
        "  track_name: Track1",
        "  track_color: Blue",
        "  mute: false",
        "  solo: false",
        "  volume: 0",
        "  pan: 0",
        "  track_expressions: []",
        "  voice_color_names:",
        '  - ""',
        "voice_parts:",
        f"- duration: {total_duration}",
        f"  name: {src_q}",
        '  comment: ""',
        "  track_no: 0",
        "  position: 0",
    ]

    if ustx_notes_yaml:
        header_lines.append("  notes:")
        header_lines.extend(ustx_notes_yaml)
    else:
        header_lines.append("  notes: []")

    if sorted_ticks:
        header_lines.extend(
            [
                "  curves:",
                "  - abbr: pitd",
                f"    xs: [{pitd_xs_str}]",
                f"    ys: [{pitd_ys_str}]",
            ]
        )
    else:
        header_lines.append("  curves: []")

    header_lines.extend(
        [
            "  masked_curves: []",
            "wave_parts: []",
            "",
        ]
    )

    out_p.write_text("\n".join(header_lines), encoding="utf-8")
    return voiced_count


def pbir_doc_to_zh_cvvc_ustx(
    pbir_doc: Dict[str, Any],
    out_ustx_path: Path,
    dialect: str = "cvv_chinese",
    use_phrase_initial_prefix: bool = True,
    ustx_mode: str = "pure_mode2",
) -> int:
    """
    Expands a standard Chinese `PBIR-v1` document into pre-split Chinese CVVC notes
    (`[CV] + [VC transition]`) and compiles it into an OpenUtau `.ustx` file with
    `phonemizer: OpenUtau.Core.DefaultPhonemizer` so it plays out-of-the-box with
    any Chinese CVVC / CVVChinese voicebank without needing a phonemizer plugin.
    Supports selectable `ustx_mode`: `"pure_mode2"` (default), `"pure_pitd"`, or `"hybrid"`.
    """
    cvvc_doc = expand_zh_pbir_to_cvvc_pbir(
        pbir_doc=pbir_doc,
        dialect=dialect,
        use_phrase_initial_prefix=use_phrase_initial_prefix,
    )
    return pbir_doc_to_ustx(cvvc_doc, out_ustx_path, ustx_mode=ustx_mode)


def pbir_doc_to_pure_pitd_ustx(
    pbir_doc: Dict[str, Any],
    out_ustx_path: Path,
) -> int:
    """
    Compiles a `PBIR-v1` document directly into a 0.00c-lossless OpenUtau `.ustx` using
    **Smooth Native Carrier + Pure Residual `pitd`**:
      - Every contiguous voiced note uses OpenUtau's native 2-point `io` cosine portamento carrier
        `[{x: -w, y: 0, shape: io}, {x: +w, y: 0, shape: io}]` (`snap_first: true`,
        `w = min(40ms, 0.45*prev_dur, 0.45*curr_dur)`), so `Base_OpenUtau(t)` is C¹ continuous everywhere;
      - Non-singing notes (`cat in ("rest", "breath_exit")`) break singing phrases cleanly so
        breath-exit notes (`a R`) never corrupt phrase stitching;
      - All voiced notes' continuous contours are stitched into a single continuous absolute pitch curve
        `F_abs(t)` preserving exact `tau=0` and phrase-end `tau=dur_ms` endpoints, and
        `pitd[tk] = round(F_abs(tk) - Base_OpenUtau(tk))` is written every 5 ticks;
      - Because BOTH `Base_OpenUtau(t)` AND `pitd(t)` are 100% smooth across note boundaries (zero
        step cliffs in either curve!), OpenUtau renders `Base + pitd == F_abs` with ZERO 40ms-early
        tower and ZERO boundary needle dips!
    """
    _validate_pbir_doc(pbir_doc)
    out_p = Path(out_ustx_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    bpm = float(pbir_doc.get("bpm", 120.0))
    source_name = Path(str(pbir_doc.get("source_name", out_p.stem))).stem
    lang_raw = str(pbir_doc.get("lang", "ja")).lower()
    is_zh = lang_raw in ("zh", "chinese") or source_name.upper().startswith("ZH_") or "_ZH_" in source_name.upper()
    is_pre_cvvc = bool(pbir_doc.get("cvvc_dialect"))
    notes_ir: List[Dict[str, Any]] = list(pbir_doc.get("notes", []))
    ticks_per_ms = (bpm * float(TICKS_PER_BEAT)) / 60000.0

    spans: List[Dict[str, Any]] = []
    cur_pos = 0
    for item in notes_ir:
        lt = max(1, int(item.get("length_ticks", TICKS_PER_BEAT)))
        cat = str(item.get("cat", "rest"))
        midi = int(item.get("midi", 60))
        dur_ms = float(lt) / max(1e-6, ticks_per_ms)
        lyric = str(item.get("lyric", "a"))
        if is_zh and not is_pre_cvvc and cat not in NON_SINGING_CATS:
            lyric = normalize_zh_pinyin_lyric(lyric)
        spans.append({
            "pos": cur_pos,
            "len": lt,
            "end": cur_pos + lt,
            "cat": cat,
            "midi": midi,
            "dur_ms": dur_ms,
            "lyric": lyric,
            "c64": item.get("pitch_contour_64"),
        })
        cur_pos += lt

    # 1. Assign non-overlapping native cosine portamento widths `w_ms` to each contiguous voiced boundary
    ustx_notes_yaml: List[str] = []
    voiced_spans: List[Dict[str, Any]] = []
    voiced_count = 0

    for idx, sp in enumerate(spans):
        pos_ticks = int(sp["pos"])
        length_ticks = int(sp["len"])
        cat = str(sp["cat"])
        if cat == "rest":
            continue
        if cat == "breath_exit":
            if not is_zh:
                ustx_notes_yaml.extend([
                    f"  - position: {pos_ticks}",
                    f"    duration: {length_ticks}",
                    f"    tone: {sp['midi']}",
                    f"    lyric: {_yaml_quote_lyric(sp['lyric'])}",
                    "    pitch:",
                    "      data:",
                    "      - {x: 0, y: 0, shape: io}",
                    "      - {x: 20, y: 0, shape: io}",
                    "      snap_first: false",
                    "    vibrato: {length: 0, period: 175, depth: 25, in: 10, out: 10, shift: 0, drift: 0, vol_link: 0}",
                    "    tuning: 0",
                    "    phoneme_expressions: []",
                    "    phoneme_overrides: []",
                ])
            continue

        voiced_count += 1
        prev_sp = spans[idx - 1] if idx > 0 else None
        prev_voiced = (
            (prev_sp is not None)
            and (str(prev_sp["cat"]) not in NON_SINGING_CATS)
            and (int(prev_sp["end"]) == pos_ticks)
        )
        if prev_voiced:
            w_ms = round(min(40.0, 0.45 * float(prev_sp["dur_ms"]), 0.45 * float(sp["dur_ms"])), 1)
            w_ms = max(5.0, w_ms)
            x0_ms, x1_ms = -w_ms, w_ms
            snap_first = True
        else:
            w_ms = 0.0
            x0_ms = 0.0
            x1_ms = round(min(35.0, 0.40 * float(sp["dur_ms"])), 1)
            snap_first = False

        sp["prev_voiced"] = prev_voiced
        sp["prev_midi"] = int(prev_sp["midi"]) if prev_voiced else int(sp["midi"])
        sp["w_ms"] = w_ms
        sp["x0_ms"] = x0_ms
        sp["x1_ms"] = x1_ms
        sp["snap_first"] = snap_first
        voiced_spans.append(sp)

        ustx_notes_yaml.extend([
            f"  - position: {pos_ticks}",
            f"    duration: {length_ticks}",
            f"    tone: {sp['midi']}",
            f"    lyric: {_yaml_quote_lyric(sp['lyric'])}",
            "    pitch:",
            "      data:",
            f"      - {{x: {_fmt_num(x0_ms)}, y: 0, shape: io}}",
            f"      - {{x: {_fmt_num(x1_ms)}, y: 0, shape: io}}",
            f"      snap_first: {'true' if snap_first else 'false'}",
            "    vibrato: {length: 0, period: 175, depth: 25, in: 10, out: 10, shift: 0, drift: 0, vol_link: 0}",
            "    tuning: 0",
            "    phoneme_expressions: []",
            "    phoneme_overrides: []",
        ])

    # 2. Stitch continuous absolute pitch F_abs(tk) per continuous voiced phrase & subtract exact Base_OpenUtau(tk)
    pitd_tick_map: Dict[int, int] = {}
    for sp in spans:
        if str(sp["cat"]) in NON_SINGING_CATS:
            s5 = (int(sp["pos"]) // USTX_PITD_STEP_TICKS) * USTX_PITD_STEP_TICKS
            e5 = (int(sp["end"]) // USTX_PITD_STEP_TICKS) * USTX_PITD_STEP_TICKS
            pitd_tick_map.setdefault(s5, 0)
            pitd_tick_map.setdefault(e5, 0)

    # Group contiguous voiced spans into phrases
    phrases: List[List[Dict[str, Any]]] = []
    for sp in voiced_spans:
        if not phrases or not sp["prev_voiced"]:
            phrases.append([sp])
        else:
            phrases[-1].append(sp)

    for ph_idx, ph in enumerate(phrases):
        ph_start = int(ph[0]["pos"])
        ph_end = int(ph[-1]["end"])
        prev_ph_end = int(phrases[ph_idx - 1][-1]["end"]) if ph_idx > 0 else -1
        next_ph_start = int(phrases[ph_idx + 1][0]["pos"]) if (ph_idx + 1) < len(phrases) else (cur_pos + 100)
        abs_ts: List[float] = []
        abs_fs: List[float] = []
        for idx_in_ph, sp in enumerate(ph):
            pos_t = float(sp["pos"])
            dur_ms = float(sp["dur_ms"])
            base_c = float(sp["midi"]) * 100.0
            c64 = sp["c64"]
            is_last_in_ph = (idx_in_ph == len(ph) - 1)
            if isinstance(c64, list) and len(c64) == GRID_POINTS:
                y_c = np.asarray(c64, dtype=np.float32) * 10.0
                tau_n = build_note_evaluation_grid_ms(dur_ms, GRID_POINTS)
                # For contiguous notes (`idx_in_ph > 0`), include native `[-10ms .. 0ms]` pre-utterance
                # samples! Because the previous note's `tau_n` ends at `dur_prev - 10ms`, these exact
                # native samples bridge the final 10ms gap with ZERO flat-clamping and ZERO boundary cliff!
                if idx_in_ph > 0:
                    for tau_v, y_v in zip(tau_n, y_c):
                        if tau_v < -10.5 or tau_v >= 0.0:
                            continue
                        tk_f = pos_t + float(tau_v) * ticks_per_ms
                        if not abs_ts or tk_f > abs_ts[-1] + 0.25:
                            abs_ts.append(tk_f)
                            abs_fs.append(base_c + float(y_v))

                # Anchor exact note onset `tau = 0.0`
                f_onset = base_c + float(np.interp(0.0, tau_n, y_c))
                if not abs_ts or pos_t > abs_ts[-1] + 0.25:
                    abs_ts.append(pos_t)
                    abs_fs.append(f_onset)
                elif abs(pos_t - abs_ts[-1]) <= 0.25:
                    abs_fs[-1] = 0.5 * (abs_fs[-1] + f_onset)

                # Emit non-extrapolated interior samples up to `tau_n[-1]` (`dur_ms - 10ms` on non-last notes!)
                tau_hi = float(tau_n[-1]) if not is_last_in_ph else (dur_ms - 1.5)
                for tau_v, y_v in zip(tau_n, y_c):
                    if tau_v <= 0.5 or tau_v > tau_hi + 1e-3:
                        continue
                    tk_f = pos_t + float(tau_v) * ticks_per_ms
                    if tk_f > abs_ts[-1] + 0.25:
                        abs_ts.append(tk_f)
                        abs_fs.append(base_c + float(y_v))

                if is_last_in_ph:
                    end_t = float(sp["end"])
                    f_end = base_c + float(np.interp(dur_ms, tau_n, y_c))
                    if end_t > abs_ts[-1] + 0.25:
                        abs_ts.append(end_t)
                        abs_fs.append(f_end)
            else:
                if not abs_ts or pos_t > abs_ts[-1] + 0.25:
                    abs_ts.append(pos_t)
                    abs_fs.append(base_c)
                if is_last_in_ph:
                    end_t = float(sp["end"])
                    if end_t > abs_ts[-1] + 0.25:
                        abs_ts.append(end_t)
                        abs_fs.append(base_c)

        if not abs_ts:
            continue
        abs_ts_arr = np.asarray(abs_ts, dtype=np.float64)
        abs_fs_arr = np.asarray(abs_fs, dtype=np.float64)

        # Sample exact OpenUtau Base_OpenUtau(tk) and smooth residual pitd(tk) on 5-tick grid
        s5 = (ph_start // USTX_PITD_STEP_TICKS) * USTX_PITD_STEP_TICKS
        e5 = ((ph_end + USTX_PITD_STEP_TICKS - 1) // USTX_PITD_STEP_TICKS) * USTX_PITD_STEP_TICKS
        tk_grid = np.arange(s5, e5 + 1, USTX_PITD_STEP_TICKS, dtype=np.float64)

        # Piece-wise constant note tone first
        base_grid = np.full_like(tk_grid, float(ph[0]["midi"]) * 100.0)
        for sp in ph:
            msk = (tk_grid >= float(sp["pos"])) & (tk_grid <= float(sp["end"]))
            base_grid[msk] = float(sp["midi"]) * 100.0
        base_grid[tk_grid > float(ph[-1]["end"])] = float(ph[-1]["midi"]) * 100.0

        # Apply exact cosine `io` portamento carrier on every contiguous boundary
        for sp in ph:
            if sp["snap_first"] and float(sp["w_ms"]) > 0.0:
                w_tk = float(sp["w_ms"]) * ticks_per_ms
                t0 = float(sp["pos"]) - w_tk
                t1 = float(sp["pos"]) + w_tk
                msk = (tk_grid >= t0) & (tk_grid <= t1)
                if np.any(msk):
                    u = (tk_grid[msk] - t0) / max(1e-6, t1 - t0)
                    blend = 0.5 * (1.0 - np.cos(np.pi * u))
                    base_grid[msk] = float(sp["prev_midi"]) * 100.0 + (float(sp["midi"]) - float(sp["prev_midi"])) * 100.0 * blend

        f_abs_grid = np.interp(tk_grid, abs_ts_arr, abs_fs_arr)
        pitd_grid = np.clip(f_abs_grid - base_grid, -1150.0, 1150.0)
        for tk_v, pv in zip(tk_grid, pitd_grid):
            pitd_tick_map[int(round(tk_v))] = int(round(float(pv)))

        # Gently ramp inside adjacent silent/breath margins (strictly outside neighboring voiced phrases!)
        # so the pitd curve has zero 1-step vertical cliffs at phrase borders in OpenUtau UI.
        first_pv = int(round(float(pitd_grid[0])))
        if abs(first_pv) >= 20 and s5 >= 20:
            for k_step, frac in ((1, 0.72), (2, 0.38), (3, 0.12), (4, 0.0)):
                tk_pre = s5 - k_step * USTX_PITD_STEP_TICKS
                if tk_pre > prev_ph_end and tk_pre >= 0 and tk_pre not in pitd_tick_map:
                    pitd_tick_map[tk_pre] = int(round(first_pv * frac))
        last_pv = int(round(float(pitd_grid[-1])))
        if abs(last_pv) >= 20:
            for k_step, frac in ((1, 0.72), (2, 0.38), (3, 0.12), (4, 0.0)):
                tk_post = e5 + k_step * USTX_PITD_STEP_TICKS
                if tk_post < next_ph_start and tk_post <= cur_pos and tk_post not in pitd_tick_map:
                    pitd_tick_map[tk_post] = int(round(last_pv * frac))

    sorted_ticks = sorted(pitd_tick_map.keys())
    pitd_xs_str = ", ".join(str(t) for t in sorted_ticks)
    pitd_ys_str = ", ".join(str(pitd_tick_map[t]) for t in sorted_ticks)
    total_duration = max(cur_pos, TICKS_PER_BEAT * 4)
    bpm_str = _fmt_num(bpm)

    src_q = _yaml_quote_lyric(source_name)
    lines = [
        f"name: {src_q}",
        'comment: "Compiled from PBIR-v1 (Gliss v5.3 Pure pitd — Smooth Native Cosine Carrier + Continuous Residual pitd)"',
        "output_dir: Vocal",
        "cache_dir: UCache",
        'ustx_version: "0.10"',
        f"bpm: {bpm_str}",
        "beat_per_bar: 4",
        "beat_unit: 4",
        "expressions:",
        "  dyn:",
        "    name: dynamics (curve)",
        "    abbr: dyn",
        "    type: Curve",
        "    min: -240",
        "    max: 120",
        "    default_value: 0",
        "    is_flag: false",
        '    flag: ""',
        "    skip_output_if_default: false",
        "  pitd:",
        "    name: pitch deviation (curve)",
        "    abbr: pitd",
        "    type: Curve",
        "    min: -1200",
        "    max: 1200",
        "    default_value: 0",
        "    is_flag: false",
        '    flag: ""',
        "    skip_output_if_default: false",
        "  clr:",
        "    name: voice color",
        "    abbr: clr",
        "    type: Options",
        "    min: 0",
        "    max: -1",
        "    default_value: 0",
        "    is_flag: false",
        "    options: []",
        "    skip_output_if_default: false",
        "  eng:",
        "    name: resampler engine",
        "    abbr: eng",
        "    type: Options",
        "    min: 0",
        "    max: 1",
        "    default_value: 0",
        "    is_flag: false",
        "    options:",
        '    - ""',
        "    - worldline",
        "    skip_output_if_default: false",
        "  vel:",
        "    name: velocity",
        "    abbr: vel",
        "    type: Numerical",
        "    min: 0",
        "    max: 200",
        "    default_value: 100",
        "    is_flag: false",
        '    flag: ""',
        "    skip_output_if_default: false",
        "  vol:",
        "    name: volume",
        "    abbr: vol",
        "    type: Numerical",
        "    min: 0",
        "    max: 200",
        "    default_value: 100",
        "    is_flag: false",
        '    flag: ""',
        "    skip_output_if_default: false",
        "  atk:",
        "    name: attack",
        "    abbr: atk",
        "    type: Numerical",
        "    min: 0",
        "    max: 200",
        "    default_value: 100",
        "    is_flag: false",
        '    flag: ""',
        "    skip_output_if_default: false",
        "  dec:",
        "    name: decay",
        "    abbr: dec",
        "    type: Numerical",
        "    min: 0",
        "    max: 100",
        "    default_value: 0",
        "    is_flag: false",
        '    flag: ""',
        "    skip_output_if_default: false",
        "  gen:",
        "    name: gender",
        "    abbr: gen",
        "    type: Numerical",
        "    min: -100",
        "    max: 100",
        "    default_value: 0",
        "    is_flag: true",
        "    flag: g",
        "    skip_output_if_default: false",
        "  bre:",
        "    name: breath",
        "    abbr: bre",
        "    type: Numerical",
        "    min: 0",
        "    max: 100",
        "    default_value: 0",
        "    is_flag: true",
        "    flag: B",
        "    skip_output_if_default: false",
        "exp_selectors:",
        "- dyn",
        "- pitd",
        "- clr",
        "- eng",
        "- vel",
        "- vol",
        "- atk",
        "- dec",
        "- gen",
        "- bre",
        "exp_primary: 1",
        "exp_secondary: 0",
        "key: 0",
        "time_signatures:",
        "- bar_position: 0",
        "  beat_per_bar: 4",
        "  beat_unit: 4",
        "tempos:",
        "- position: 0",
        f"  bpm: {bpm_str}",
        "tracks:",
        '- singer: ""',
        (
            "  phonemizer: OpenUtau.Plugin.Builtin.ChineseCVVCPhonemizer"
            if (is_zh and not is_pre_cvvc)
            else "  phonemizer: OpenUtau.Core.DefaultPhonemizer"
        ),
        "  renderer_settings:",
        "    renderer: CLASSIC",
        f"  track_name: {src_q}",
        "  track_color: Blue",
        "  mute: false",
        "  solo: false",
        "  volume: 0",
        "  pan: 0",
        "  track_expressions: []",
        "  voice_color_names:",
        '  - ""',
        "voice_parts:",
        f"- duration: {total_duration}",
        f"  name: {src_q}",
        '  comment: ""',
        "  track_no: 0",
        "  position: 0",
    ]
    if ustx_notes_yaml:
        lines.append("  notes:")
        lines.extend(ustx_notes_yaml)
    else:
        lines.append("  notes: []")
    if sorted_ticks:
        lines.extend([
            "  curves:",
            "  - abbr: pitd",
            f"    xs: [{pitd_xs_str}]",
            f"    ys: [{pitd_ys_str}]",
        ])
    else:
        lines.append("  curves: []")
    lines.extend([
        "  masked_curves: []",
        "wave_parts: []",
    ])
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return voiced_count


_LANG_CODE_TO_SVP: Dict[str, str] = {
    "ja": "japanese",
    "japanese": "japanese",
    "zh": "mandarin",
    "chinese": "mandarin",
    "en": "english",
    "english": "english",
    "ko": "korean",
    "korean": "korean",
    "es": "spanish",
    "spanish": "spanish",
}


def pbir_doc_to_svp(pbir_doc: Dict[str, Any], out_svp_path: Path) -> int:
    """
    Compiles a `PBIR-v1` document dictionary (`pbir_doc`) into a Synthesizer V Studio `.svp` JSON project.

    - Validates `pbir_doc.get("pbir_version") == PBIR_VERSION`.
    - Uses exact blick conversion: `1 tick (480/beat) = 1,470,000 blicks` (`705,600,000 / 480`).
    - Converts each voiced note's 64-point continuous relative pitch contour `pitch_contour_64`
      (`10 * v` cents) into absolute blick timestamps in `mainGroup.parameters.pitchDelta.points`
      (flat array `[blick_0, cents_0, blick_1, cents_1, ...]`), resetting to `0.0` across rests.
    - Populates `mainGroup.notes` (`musicalType: "singing"`, `onset`, `duration`, `lyrics`, `pitch`).
    - Writes a valid UTF-8 `.svp` JSON file and returns the number of compiled voiced notes.
    """
    _validate_pbir_doc(pbir_doc)
    out_p = Path(out_svp_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    bpm = float(pbir_doc.get("bpm", 120.0))
    source_stem = Path(str(pbir_doc.get("source_name", out_p.stem))).stem
    lang_raw = str(pbir_doc.get("lang", "ja")).lower()
    is_zh = lang_raw in ("zh", "chinese") or source_stem.upper().startswith("ZH_") or "_ZH_" in source_stem.upper()
    is_pre_expanded_cvvc = bool(pbir_doc.get("cvvc_dialect"))
    svp_lang = "mandarin" if is_zh else _LANG_CODE_TO_SVP.get(lang_raw, "japanese")
    notes_ir: List[Dict[str, Any]] = list(pbir_doc.get("notes", []))

    ticks_per_ms = (bpm * float(TICKS_PER_BEAT)) / 60000.0  # bpm / 125.0
    blicks_per_ms = ticks_per_ms * float(BLICKS_PER_TICK)

    svp_notes: List[Dict[str, Any]] = []
    blick_to_cents: Dict[int, float] = {}
    voiced_count = 0
    cur_pos_ticks = 0

    for item in notes_ir:
        length_ticks = max(1, int(item.get("length_ticks", TICKS_PER_BEAT)))
        pos_ticks = cur_pos_ticks
        cur_pos_ticks += length_ticks

        onset_blicks = pos_ticks * BLICKS_PER_TICK
        duration_blicks = length_ticks * BLICKS_PER_TICK
        end_blicks = onset_blicks + duration_blicks

        cat = str(item.get("cat", "rest"))
        if cat in NON_SINGING_CATS:
            blick_to_cents[onset_blicks] = 0.0
            blick_to_cents[end_blicks] = 0.0
            continue

        voiced_count += 1
        midi = int(item.get("midi", 60))
        lyric = _clean_svp_lyric(str(item.get("lyric", "a")), is_zh=is_zh, is_pre_expanded_cvvc=is_pre_expanded_cvvc)
        default_dur_ms = int(round(length_ticks / max(1e-6, ticks_per_ms)))
        dur_ms = max(20, int(item.get("dur_ms", default_dur_ms)))

        _, y_grid = _resolve_note_mode2_and_contour64(item, bpm, preserve_raw_contour=True)
        tau_ms = build_note_evaluation_grid_ms(float(dur_ms), len(y_grid))

        # In Synthesizer V `.svp`, `pitchDelta` is relative to whichever note is active at `abs_blick`.
        # Emit dense piecewise-linear contour points from `onset_blicks + 1` to `end_blicks - 1`
        # with `"mode": "linear"` (eliminating 2-blick Catmull-Rom cubic overshoot cliffs at note leaps!)
        # and full `±1200c` headroom so octave leaps are never flat-topped.
        y_at_onset = round(float(np.clip(float(np.interp(0.0, tau_ms, y_grid)) * 10.0, -1200.0, 1200.0)), 2)
        y_at_end = round(float(np.clip(float(np.interp(float(dur_ms), tau_ms, y_grid)) * 10.0, -1200.0, 1200.0)), 2)
        blick_to_cents[onset_blicks + 1] = y_at_onset
        for tau_val, v_01semi in zip(tau_ms, y_grid):
            t_f = float(tau_val)
            if t_f < 2.0 or t_f > float(dur_ms) - 2.0:
                continue
            abs_blick = max(onset_blicks + 2, min(end_blicks - 2, onset_blicks + int(round(t_f * blicks_per_ms))))
            cents_val = round(float(np.clip(float(v_01semi) * 10.0, -1200.0, 1200.0)), 2)
            blick_to_cents[abs_blick] = cents_val
        blick_to_cents[max(onset_blicks + 2, end_blicks - 1)] = y_at_end

        svp_notes.append(
            {
                "musicalType": "singing",
                "onset": onset_blicks,
                "duration": duration_blicks,
                "lyrics": lyric,
                "phonemes": "",
                "accent": "",
                "pitch": midi,
                "detune": 0,
                "instantMode": false_bool(),
                "attributes": {
                    "tF0Offset": 0.0,
                    "tF0Left": 0.0,
                    "tF0Right": 0.0,
                    "dF0Left": 0.0,
                    "dF0Right": 0.0,
                    "dF0Vbr": 0.0,
                },
                "systemAttributes": {
                    "tF0Offset": 0.0,
                    "tF0Left": 0.0,
                    "tF0Right": 0.0,
                    "dF0Left": 0.0,
                    "dF0Right": 0.0,
                    "dF0Vbr": 0.0,
                },
                "pitchTakes": {
                    "activeTakeId": 0,
                    "takes": [{"id": 0, "expr": 0.0, "liked": False}],
                },
            }
        )

    flat_pitch_points: List[float] = []
    for b_pos in sorted(blick_to_cents.keys()):
        flat_pitch_points.append(b_pos)
        flat_pitch_points.append(blick_to_cents[b_pos])

    main_group_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"pbir-svp-{source_stem}"))
    svp_phoneset = "xsampa" if is_zh else "romaji"

    def _empty_param() -> Dict[str, Any]:
        return {"mode": "cubic", "points": []}

    svp_project: Dict[str, Any] = {
        "version": 153,
        "time": {
            "meter": [{"index": 0, "numerator": 4, "denominator": 4}],
            "tempo": [{"position": 0, "bpm": bpm}],
        },
        "library": [],
        "tracks": [
            {
                "name": "Track 1",
                "dispColor": "ff7db235",
                "dispOrder": 0,
                "renderEnabled": True,
                "mixer": {
                    "gainDecibel": 0.0,
                    "pan": 0.0,
                    "mute": False,
                    "solo": False,
                    "display": True,
                },
                "mainGroup": {
                    "name": "main",
                    "uuid": main_group_uuid,
                    "parameters": {
                        "pitchDelta": {
                            "mode": "linear",
                            "points": flat_pitch_points,
                        },
                        "vibratoEnv": _empty_param(),
                        "loudness": _empty_param(),
                        "tension": _empty_param(),
                        "breathiness": _empty_param(),
                        "voicing": _empty_param(),
                        "gender": _empty_param(),
                        "toneShift": _empty_param(),
                    },
                    "vocalModes": {},
                    "notes": svp_notes,
                },
                "mainRef": {
                    "groupID": main_group_uuid,
                    "blickOffset": 0,
                    "pitchOffset": 0,
                    "isInstrumental": False,
                    "database": {
                        "name": "",
                        "language": svp_lang,
                        "phoneset": svp_phoneset,
                        "languageOverride": "",
                        "phonesetOverride": "",
                        "backendType": "SVR2",
                        "version": "",
                    },
                    "dictionary": "",
                    "voice": {
                        "vocalModeInherited": True,
                        "vocalModePreset": "",
                        "vocalModeParams": {},
                    },
                    "pitchTakes": {
                        "activeTakeId": 0,
                        "takes": [{"id": 0, "expr": 0.0, "liked": False}],
                    },
                    "audio": {"filename": "", "duration": 0.0},
                    "systemPitchDelta": _empty_param(),
                },
                "groups": [],
            }
        ],
        "renderConfig": {
            "destination": "./",
            "filename": source_stem,
            "numChannels": 1,
            "aspirationFormat": "noAspiration",
            "bitDepth": 16,
            "sampleRate": 44100,
            "exportMixdown": True,
            "exportPitch": False,
        },
    }

    out_p.write_text(json.dumps(svp_project, ensure_ascii=False, indent=2), encoding="utf-8")
    return voiced_count


def false_bool() -> bool:
    return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile PBIR-v1 JSON into OpenUtau (.ustx) and/or Synthesizer V Studio (.svp) project files."
    )
    parser.add_argument(
        "--in-pbir",
        type=Path,
        required=True,
        help="Input PBIR-v1 JSON path (*.pbir.json)",
    )
    parser.add_argument(
        "--out-ustx",
        type=Path,
        default=None,
        help="Output OpenUtau .ustx path",
    )
    parser.add_argument(
        "--ustx-mode",
        type=str,
        default="pure_mode2",
        choices=list(VALID_USTX_MODES),
        help="OpenUtau .ustx pitch representation: pure_mode2 (editable Mode2 only), pure_pitd (lossless pitd), or hybrid",
    )
    parser.add_argument(
        "--out-svp",
        type=Path,
        default=None,
        help="Output Synthesizer V Studio .svp path",
    )
    args = parser.parse_args()

    pbir_doc: Dict[str, Any] = json.loads(args.in_pbir.read_text(encoding="utf-8"))
    _validate_pbir_doc(pbir_doc)

    if args.out_ustx is None and args.out_svp is None:
        raise ValueError("At least one of --out-ustx or --out-svp must be specified.")

    if args.out_ustx is not None:
        n_ustx = pbir_doc_to_ustx(pbir_doc, args.out_ustx, ustx_mode=args.ustx_mode)
        print(f"[PBIR -> USTX ({args.ustx_mode})] Compiled {n_ustx} voiced notes -> {args.out_ustx}")

    if args.out_svp is not None:
        n_svp = pbir_doc_to_svp(pbir_doc, args.out_svp)
        print(f"[PBIR -> SVP] Compiled {n_svp} voiced notes -> {args.out_svp}")


if __name__ == "__main__":
    main()
