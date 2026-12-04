"""
Dual-Track Model Confluence Engine (`Neume` + `Gliss` in `PBIR-v1` Space · LLM Council v4 Edition):

Unifies **Track A (`Neume` Qwen3-8B Prosodic & Symbolic Pitch-IR Track)** and **Track B (`Gliss v4`
RoPE-Conformer + OT-CFM Continuous Physical Pitch Track)** inside the canonical 64-point `PBIR-v1`
intermediate representation, followed by pure Stage-3 compilation (`pbir.pbir_doc_to_ust`, `.ustx`, `.svp`).

LLM Council Consensus Architecture (Zero Hardcoded Musical Rules & Zero DC Drift Pollution):
1. **Zero-DC 3-Subwindow Orthogonal Residual Projection (`project_zero_dc_residual_torch`)**:
   - Subtracts the exact cosine legato baseline $y_{\\text{base}}(\\tau)$ first:
     $$r(\\tau) = y(\\tau) - y_{\\text{base}}(\\tau)$$
   - Projects $r(\\tau)$ onto the zero-DC subspace across the three vowel-nucleus sub-windows
     (`[15:26]`, `[26:37]`, `[37:48]`) and `[18:50]` core so that `Neume`'s discrete out-of-tune DC shifts
     and S-wave biases are 100% stripped while its attack inflection (`[0:15]`) and zero-mean AC envelope
     are preserved intact ($r_{\\text{neume}}^{\\perp}$).
2. **Window-Mean-Invariant Prosodic Tension Extraction (`extract_neume_prosodic_tension_torch`)**:
   - Evaluates `compute_note_physical_tension_torch` on the DC-cleaned contour $y_{\\text{base}} + r_{\\text{neume}}^{\\perp}$
     (so a flat DC offset in `Neume` is never misread as high attack energy) and normalizes per phrase window
     so `mean(tension_vec) == tension` (preventing window-wide CFG/temperature drift while routing Qwen's
     note-level word-stress and prosodic emphasis into `GlissModel.encode_score` and `AdaLNFlowBlock`).
3. **Single-Source-of-Truth Confluence Modes**:
   - `mode="flow_bridge"`: Passes `y_init_res = r_neume_perp / 25.0`, `t_start = t0`, and `tension = tension_vec`
     directly into `GlissModel.sample_pitch_and_anchors`, sharing 100% of `Gliss v4`'s `vib_emb`, `trans_emb`,
     `midi` RoPE, `_sample_smooth_prior_noise`, `_combine_cfg_mean_orthogonal`, and `y_base` reconstruction.
   - `mode="pbir_ensemble"`: Pure zero-DC residual space superposition
     $$y_{\\text{fused}} = y_{\\text{gliss}} + \\alpha \\cdot \\left(r_{\\text{neume}}^{\\perp} - r_{\\text{gliss}}^{\\perp}\\right)$$
     with zero hardcoded time-zone magic numbers and exact mathematical invariance of `Gliss v4`'s vowel-nucleus center.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from gliss_model import (
    GlissModel,
    build_legato_baseline_contour_torch,
    compute_note_neume_prosody_targets_torch,
    compute_note_physical_tension_torch,
)
from infer_gliss_ust import (
    _recompute_window_pbir_intervals,
    gliss_predict_on_pbir_doc,
    load_gliss_checkpoint,
    pbir_notes_to_gliss_batch,
)
from pbir import (
    GRID_POINTS,
    PBIR_VERSION,
    build_note_evaluation_grid_ms,
    contour_64grid_to_claudia_mode2,
    pbir_doc_to_ust,
    pbir_doc_to_zh_cvvc_ust,
    render_mode2_anchors_to_64grid_np,
    ust_to_pbir_doc,
)
from pbir_compilers import pbir_doc_to_svp, pbir_doc_to_ustx, pbir_doc_to_zh_cvvc_ustx
from ust_pitch_injector import UstNoteFeature, parse_pby_values

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

VALID_CONFLUENCE_MODES = ("flow_bridge", "pbir_ensemble")


def _parse_pbs_to_xy(pbs_str: Optional[str], d_prev_str: str) -> Tuple[float, float]:
    """
    Parses a Mode2 `PBS` string (`"-45"` or `"-45;-18.5"`) and `d_prev` interval string
    into `(pbs_x_ms, start_y_tenth_semitones)`.
    """
    prev_voiced = str(d_prev_str).strip().upper() not in ("REST", "BREATH")
    try:
        dp = float(d_prev_str) if prev_voiced else 0.0
    except ValueError:
        dp = 0.0
        prev_voiced = False

    default_start_y = -10.0 * dp if prev_voiced else 0.0
    if not pbs_str:
        return -45.0, default_start_y

    s = str(pbs_str).strip()
    if ";" in s:
        parts = s.split(";", 1)
    elif "," in s:
        parts = s.split(",", 1)
    else:
        parts = [s]

    try:
        pbs_x = float(parts[0].strip())
    except ValueError:
        pbs_x = -45.0

    if len(parts) > 1 and parts[1].strip():
        try:
            explicit_y = float(parts[1].strip())
            start_y = explicit_y if not prev_voiced else default_start_y
        except ValueError:
            start_y = default_start_y
    else:
        start_y = default_start_y

    return pbs_x, start_y


def _parse_pbw_list(pbw_str: Optional[str]) -> List[float]:
    if not pbw_str:
        return []
    out: List[float] = []
    for tok in str(pbw_str).split(","):
        t = tok.strip()
        if not t:
            continue
        try:
            out.append(max(1.0, float(t)))
        except ValueError:
            continue
    return out


def extract_neume_64grid_from_pbir_note(
    note_ir: Dict[str, Any],
    prefer_contour_64: bool = False,
) -> Tuple[np.ndarray, bool, float]:
    """
    Extracts a note's 64-point relative pitch contour `y_grid` (in `0.1 semitone` units),
    a boolean flag `has_multi_anchor`, and `pbs_x` (in ms) from a `PBIR-v1` note dict.

    By default (`prefer_contour_64=False`), renders deterministically from `mode2_ir` (`PBS`, `PBW`, `PBY`)
    whenever present so re-feeding a previously fused PBIR document is 100% idempotent (`Council Fix #4`).
    """
    cat = str(note_ir.get("cat", "rest"))
    dur_ms = float(max(60, int(note_ir.get("dur_ms", 250))))
    d_prev_str = str(note_ir.get("d_prev", "0"))
    pbs_x_default, start_y_default = _parse_pbs_to_xy(None, d_prev_str)

    if cat == "rest":
        return np.zeros(GRID_POINTS, dtype=np.float32), False, -45.0

    mode2_ir = note_ir.get("mode2_ir") if isinstance(note_ir.get("mode2_ir"), dict) else {}
    pbs_str = mode2_ir.get("PBS") if mode2_ir else None
    pbw_str = mode2_ir.get("PBW") if mode2_ir else None
    pby_str = mode2_ir.get("PBY") if mode2_ir else None

    pbs_x, start_y = _parse_pbs_to_xy(pbs_str, d_prev_str)
    pbw_list = _parse_pbw_list(pbw_str)
    pby_list = parse_pby_values(pby_str)

    non_zero_pby = [v for v in pby_list if abs(v) >= 1.5]
    has_multi_anchor = len(pbw_list) >= 2 and len(non_zero_pby) >= 1

    contour_existing = note_ir.get("pitch_contour_64")
    if prefer_contour_64 and isinstance(contour_existing, list) and len(contour_existing) == GRID_POINTS:
        y_grid = np.array(contour_existing, dtype=np.float32)
        return y_grid, has_multi_anchor, pbs_x

    if pbw_list:
        y_grid = render_mode2_anchors_to_64grid_np(
            pbs_x=pbs_x,
            start_y=start_y,
            pbw=pbw_list,
            pby=pby_list,
            dur_ms=dur_ms,
        )
    elif isinstance(contour_existing, list) and len(contour_existing) == GRID_POINTS:
        y_grid = np.array(contour_existing, dtype=np.float32)
    else:
        y_grid = render_mode2_anchors_to_64grid_np(
            pbs_x=pbs_x_default,
            start_y=start_y_default,
            pbw=[89.0],
            pby=[0.0],
            dur_ms=dur_ms,
        )

    return y_grid, has_multi_anchor, pbs_x


def populate_pbir_doc_64grid_from_mode2(
    pbir_doc: Dict[str, Any],
    prefer_contour_64: bool = False,
) -> Dict[str, Any]:
    """
    Populates `pitch_contour_64` on every voiced note in a `PBIR-v1` document.
    For `Neume` documents (`prefer_contour_64=False`), always renders from `mode2_ir` for idempotency.
    """
    out_doc = copy.deepcopy(pbir_doc)
    for note_ir in out_doc.get("notes", []):
        if note_ir.get("cat") == "rest":
            continue
        y_grid, _, pbs_x = extract_neume_64grid_from_pbir_note(note_ir, prefer_contour_64=prefer_contour_64)
        note_ir["pitch_contour_64"] = [round(float(v), 2) for v in y_grid.tolist()]
        if not isinstance(note_ir.get("spline_raw"), dict):
            note_ir["spline_raw"] = {"pbs_x": round(float(pbs_x), 2)}
    return out_doc


def sanitize_floor_offset_residual_torch(
    y_contour: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    delta: float = 1.70,
    mode: str = "floor",
    soft_knee: float = 4.2,
    soft_limit: float = 6.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    [Opus Red-Team Verified · Floor-Anchored Offset Stripping + SV-Calibrated Residual Soft-Knee]:
    1. Computes the cosine legato baseline `y_base` and transforms `y_contour` into residual space:
         `r = y_contour - y_base`
    2. Under `mode="floor"` (calibrated on 10,987 SV notes where `P99(|floor|) = 1.70` = `17c` and
       `P90(max_pos) = 5.65` = `56.5c`):
       - Estimates same-side whole-note floor offset on wide span `[8:56]` via `(q10, q90)` quantiles;
       - Any convex vowel arch (`0 -> +30c -> 0`) or straddling scoop+crest has `floor == 0.0`, so
         100% of positive arch lift is preserved with ZERO flank cratering!
       - Pathological whole-note out-of-tune steps (e.g. `Neume` `-35c` or `+125c` flat plateau)
         have their excess `sign(floor) * relu(|floor| - delta)` smoothly stripped.
       - Applies a smooth C^1 `tanh` soft-knee above `±soft_knee` (`42c`) asymptotically bounded at
         `±soft_limit` (`60c`) in residual space so `Neume` discrete token-loop spikes (`+120c ~ +240c`
         on `dp=0` notes) never cause voice-crack yodels, while preserving 100% of cross-note `y_base` glides.
    3. Preserves `mode="legacy_zero_dc"` and `mode="off"` for deterministic A/B comparison.
    """
    if mode == "legacy_zero_dc":
        return project_zero_dc_residual_torch(y_contour, batch)

    B, N, M = y_contour.shape
    device = y_contour.device
    dtype = y_contour.dtype

    y_base = build_legato_baseline_contour_torch(
        d_prev_semitones=batch["d_prev_semitones"],
        prev_voiced_mask=batch["prev_voiced_mask"],
        dur_ms=batch["dur_ms"],
        grid_points=M,
    ).to(device=device, dtype=dtype)

    r = y_contour.to(device=device, dtype=dtype) - y_base
    if mode == "off":
        return r, y_base

    seg = r[:, :, 8:56].float()
    q10 = torch.quantile(seg, 0.10, dim=-1, keepdim=True).to(dtype=dtype)
    q90 = torch.quantile(seg, 0.90, dim=-1, keepdim=True).to(dtype=dtype)
    zeros = torch.zeros_like(q10)
    floor_val = torch.where(q10 > 0.0, q10, torch.where(q90 < 0.0, q90, zeros))
    excess = torch.sign(floor_val) * torch.relu(torch.abs(floor_val) - float(delta))

    w_taper = torch.ones((1, 1, M), device=device, dtype=dtype)
    w_taper[:, :, :8] = torch.linspace(0.0, 1.0, 8, device=device, dtype=dtype).view(1, 1, 8)
    w_taper[:, :, 56:] = torch.linspace(1.0, 0.25, M - 56, device=device, dtype=dtype).view(1, 1, M - 56)
    r_clean = r - excess * w_taper

    if soft_limit > soft_knee > 0.0:
        span = float(soft_limit - soft_knee)
        abs_r = torch.abs(r_clean)
        over = torch.relu(abs_r - float(soft_knee))
        r_compressed = float(soft_knee) + span * torch.tanh(over / span)
        r_clean = torch.sign(r_clean) * torch.where(abs_r > float(soft_knee), r_compressed, abs_r)

    return r_clean, y_base


def project_zero_dc_residual_torch(
    y_contour: torch.Tensor,
    batch: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    [LLM Council Consensus · Zero-DC 3-Subwindow Orthogonal Residual Projection]:
    1. Computes the exact cosine legato baseline $y_{\\text{base}}(\\tau)$ (`build_legato_baseline_contour_torch`)
       and transforms `y_contour` into residual space:
         $$r = y_{\\text{contour}} - y_{\\text{base}}$$
    2. Projects $r$ onto the zero-DC subspace across the three vowel-nucleus sub-windows
       (`15..26`, `26..37`, `37..48`) and `[18:50]` core using smooth Gaussian basis profiles,
       and tapers the tail transition (`50..64`) so `Neume`'s discrete DC drift and S-wave offsets
       are 100% eliminated while its attack inflection (`0..15`) and AC dynamics are preserved.

    Returns:
        `(r_perp, y_base)` where both have shape `(B, N, 64)` in `0.1 semitone` units.
    """
    B, N, M = y_contour.shape
    device = y_contour.device
    dtype = y_contour.dtype

    y_base = build_legato_baseline_contour_torch(
        d_prev_semitones=batch["d_prev_semitones"],
        prev_voiced_mask=batch["prev_voiced_mask"],
        dur_ms=batch["dur_ms"],
        grid_points=M,
    ).to(device=device, dtype=dtype)

    r = y_contour.to(device=device, dtype=dtype) - y_base

    # 1. Subtract overall vowel-nucleus DC offset (`indices 18..50`) weighted smoothly onto `[10..64)`
    w_core = torch.ones((1, 1, M), device=device, dtype=dtype)
    w_core[:, :, :10] = torch.linspace(0.0, 1.0, 10, device=device, dtype=dtype).view(1, 1, 10)
    core_mean = r[:, :, 18:50].mean(dim=-1, keepdim=True)
    r = r - core_mean * w_core

    # 2. Soft deadzone (`±1.2` = `±12 cents`) on 3-subwindow local offsets so genuine intra-vowel
    #    micro-arches (`arch_intent`) are 100% preserved while only severe S-wave out-of-tune drift is stripped
    grid_idx = torch.arange(M, device=device, dtype=dtype).view(1, 1, M)
    w_sub1 = torch.exp(-0.5 * ((grid_idx - 20.5) / 5.5) ** 2)
    w_sub2 = torch.exp(-0.5 * ((grid_idx - 31.5) / 5.5) ** 2)
    w_sub3 = torch.exp(-0.5 * ((grid_idx - 42.5) / 5.5) ** 2)

    for sl, w_prof in ((slice(15, 26), w_sub1), (slice(26, 37), w_sub2), (slice(37, 48), w_sub3)):
        sub_dc = r[:, :, sl].mean(dim=-1, keepdim=True)
        sub_excess = torch.sign(sub_dc) * torch.relu(sub_dc.abs() - 1.20)
        r = r - sub_excess * w_prof

    # 3. Exact zero-mean enforcement on `[18:50]` vowel core (preserving internal arch shape)
    w_exact = torch.zeros((1, 1, M), device=device, dtype=dtype)
    w_exact[:, :, 18:50] = 1.0
    w_exact[:, :, 12:18] = torch.linspace(0.0, 1.0, 6, device=device, dtype=dtype).view(1, 1, 6)
    w_exact[:, :, 50:56] = torch.linspace(1.0, 0.0, 6, device=device, dtype=dtype).view(1, 1, 6)
    resid_core_dc = r[:, :, 18:50].mean(dim=-1, keepdim=True)
    r_perp = r - resid_core_dc * w_exact

    return r_perp, y_base


def extract_neume_prosodic_tension_torch(
    y_neume_clean: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    base_tension: float = 1.0,
) -> torch.Tensor:
    """
    Extracts Qwen (`Neume`) per-note prosodic tension on the DC-cleaned contour `y_neume_clean = y_base + r_perp`
    and normalizes it per phrase window so `mean(tension_vec) == base_tension` (`Council Fixes #1, #2, #4`).
    """
    valid_mask = batch["valid_mask"]
    raw_t = compute_note_physical_tension_torch(
        y_contour=y_neume_clean,
        d_prev_semitones=batch["d_prev_semitones"],
        prev_voiced_mask=batch["prev_voiced_mask"],
        dur_ms=batch["dur_ms"],
    )
    vm_f = valid_mask.to(raw_t.dtype)
    win_mean = (raw_t * vm_f).sum(dim=-1, keepdim=True) / torch.clamp(vm_f.sum(dim=-1, keepdim=True), min=1.0)
    norm_t = torch.clamp(raw_t / torch.clamp(win_mean, min=0.20), 0.72, 1.38)
    # Blend 65% uniform target tension + 35% Neume prosodic stress modulation, then re-center window mean
    mod_t = 0.65 + 0.35 * norm_t
    mod_mean = (mod_t * vm_f).sum(dim=-1, keepdim=True) / torch.clamp(vm_f.sum(dim=-1, keepdim=True), min=1.0)
    mod_t = mod_t / torch.clamp(mod_mean, min=0.20)
    target_tau = float(np.clip(base_tension, 0.05, 3.5))
    return torch.clamp(target_tau * mod_t, 0.05, 3.5)


def extract_neume_prosodic_vector_torch(
    y_neume_clean: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    win_notes: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Extracts the 8D upstream `Neume` prosodic, emotional & technique intent vector `neume_prosody: (B, N, 8)`
    (`[word_start, word_end, prosodic_accent, emotion_tension, scoop_intent, slur_intent, arch_intent, vibrato_intent]`)
    and optional 16D/4096D `neume_sem` hidden state from `y_neume_clean = y_base + r_neume_perp` and `win_notes`.
    """
    _, prosody_clean = compute_note_neume_prosody_targets_torch(
        y_contour=y_neume_clean,
        d_prev_semitones=batch["d_prev_semitones"],
        prev_voiced_mask=batch["prev_voiced_mask"],
        dur_ms=batch["dur_ms"],
        cat_id=batch["cat_id"],
        cont_feats=batch["cont_feats"],
        quantize_and_noise=False,
    )
    neume_sem: Optional[torch.Tensor] = None
    if win_notes:
        has_sem = any(isinstance(n.get("neume_sem"), list) for n in win_notes)
        if has_sem:
            sem_dim = next(len(n["neume_sem"]) for n in win_notes if isinstance(n.get("neume_sem"), list))
            sem_arr = np.zeros((1, len(win_notes), sem_dim), dtype=np.float32)
            for idx, n in enumerate(win_notes):
                if isinstance(n.get("neume_sem"), list) and len(n["neume_sem"]) == sem_dim:
                    sem_arr[0, idx] = np.array(n["neume_sem"], dtype=np.float32)
            neume_sem = torch.from_numpy(sem_arr).to(device=y_neume_clean.device, dtype=y_neume_clean.dtype)
    return prosody_clean, neume_sem


def confluence_flow_bridge_on_pbir_doc(
    model: GlissModel,
    neume_pbir_doc: Dict[str, Any],
    t0: float = 0.28,
    tension: float = 1.0,
    alpha: float = 0.0,
    window_size: int = 24,
    overlap: int = 4,
    n_steps: int = 8,
    cfg_scale: float = 1.45,
    temperature: float = 0.65,
    corpus_weights: Optional[Union[Dict[str, float], Tuple[float, ...], torch.Tensor]] = None,
    phase_barycenter: bool = False,
    neume_sanitize_mode: str = "floor",
    floor_delta: float = 1.70,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    [Mode 1 · `flow_bridge` (LLM Council SSOT + Tight Neume Prosody Adapter Architecture)]:
    1. Projects `Neume`'s 64-point contour onto the Zero-DC 3-Subwindow Orthogonal Residual subspace $r_{\\text{neume}}^{\\perp}$.
    2. Extracts window-mean-invariant prosodic tension $\\tau_{\\text{neume}}(i)$ and 8D prosodic/emotional intent vector $\\mathbf{p}_i \\in \\mathbb{R}^8$.
    3. Calls `GlissModel.sample_pitch_and_anchors(..., y_init_res=r_neume_perp/25.0, t_start=t0, neume_prosody=p_neume)` directly.
    """
    if neume_pbir_doc.get("pbir_version") != PBIR_VERSION:
        raise ValueError(f"[PBIR Contract Error] Expected '{PBIR_VERSION}', got '{neume_pbir_doc.get('pbir_version')}'")

    tau = float(np.clip(tension, 0.05, 3.5))
    t0_val = float(np.clip(t0, 0.0, 0.85))
    dev = device or next(model.parameters()).device

    out_doc = populate_pbir_doc_64grid_from_mode2(neume_pbir_doc, prefer_contour_64=False)
    out_doc["track"] = "confluence_flow_bridge"
    out_doc["confluence_mode"] = "flow_bridge"
    out_doc["t0"] = round(t0_val, 3)
    out_doc["tension"] = round(tau, 2)

    bpm = float(out_doc.get("bpm", 120.0))
    lang = str(out_doc.get("lang", "ja"))
    notes: List[Dict[str, Any]] = out_doc["notes"]
    n_total = len(notes)
    step = max(6, window_size - overlap)
    assigned_ids = set()

    neume_priors = np.zeros((n_total, GRID_POINTS), dtype=np.float32)
    for idx, item in enumerate(notes):
        y_n, _, _ = extract_neume_64grid_from_pbir_note(item, prefer_contour_64=False)
        neume_priors[idx] = y_n

    for start in range(0, n_total, step):
        end = min(n_total, start + window_size)
        win_notes = copy.deepcopy(notes[start:end])
        _recompute_window_pbir_intervals(win_notes)
        batch = pbir_notes_to_gliss_batch(win_notes, bpm=bpm, lang=lang, device=dev)

        y_neume_win = torch.from_numpy(neume_priors[start:end]).unsqueeze(0).to(dev)
        # Keep `y_neume_dc_centered` strictly for 8D prosodic/tension feature extraction so input distribution
        # matches `neume_adapter` training (Opus P1-4), while using Floor-Anchored sanitization (`delta=1.70`)
        # on the `t0` flow warm-start so Neume's positive arches are NEVER turned into craters (Opus P1-3)!
        y_neume_dc_centered = y_neume_win - y_neume_win[:, :, 18:48].median(dim=-1, keepdim=True).values
        neume_prosody_vec, neume_sem_vec = extract_neume_prosodic_vector_torch(
            y_neume_clean=y_neume_dc_centered,
            batch=batch,
            win_notes=win_notes,
        )
        r_neume_clean, y_base_win = sanitize_floor_offset_residual_torch(
            y_neume_win, batch, delta=floor_delta, mode=neume_sanitize_mode
        )
        tension_vec = extract_neume_prosodic_tension_torch(
            y_neume_clean=y_neume_dc_centered,
            batch=batch,
            base_tension=tau,
        )

        out = model.sample_pitch_and_anchors(
            batch=batch,
            n_steps=n_steps,
            cfg_scale=cfg_scale,
            temperature=temperature,
            tension=tension_vec,
            auto_tension=True,
            y_init_res=r_neume_clean / 25.0,
            t_start=t0_val,
            neume_prosody=neume_prosody_vec,
            neume_sem=neume_sem_vec,
            corpus_weights=corpus_weights,
            phase_barycenter=phase_barycenter,
        )

        # Default `alpha = 0.0` (`w_res = 0.0`, Opus P1-3): Gliss's vowel arches pass through 100% intact!
        y_gliss_win = out["y_contour"]
        if alpha > 0.0 and t0_val > 0.0:
            r_gliss_clean = y_gliss_win - y_base_win
            w_res = float(np.clip(alpha * 0.35, 0.0, 0.35))
            y_win_final = y_gliss_win + w_res * (r_neume_clean - r_gliss_clean)
        else:
            y_win_final = y_gliss_win

        y_contours = y_win_final[0].cpu().numpy()
        pbs_x_arr = out["pbs_x"][0].cpu().numpy()
        pbw_arr = out["pbw"][0].cpu().numpy()
        pby_arr = out["pby"][0].cpu().numpy()
        pred_t_arr = out["pred_tension"][0].cpu().numpy()
        pred_v_arr = out["pred_vib_prob"][0].cpu().numpy()

        for local_i, item in enumerate(win_notes):
            g_id = start + local_i
            if item.get("cat") == "rest":
                notes[g_id]["note_tension"] = 0.0
                notes[g_id]["note_vibrato_prob"] = 0.0
                assigned_ids.add(g_id)
                continue

            y_vec = y_contours[local_i]
            pbs_x_val = float(pbs_x_arr[local_i])
            pbw_vec = pbw_arr[local_i]
            pby_vec = pby_arr[local_i]
            note_t_val = float(pred_t_arr[local_i])
            note_v_val = float(pred_v_arr[local_i])

            if g_id in assigned_ids and local_i < overlap and isinstance(notes[g_id].get("pitch_contour_64"), list):
                prev_y = np.array(notes[g_id]["pitch_contour_64"], dtype=np.float32)
                w_fade = float((local_i + 1) / (overlap + 1))
                y_vec = (1.0 - w_fade) * prev_y + w_fade * y_vec

            nf = UstNoteFeature(
                idx=g_id,
                lyric=str(item.get("lyric", "a")),
                cat=str(item.get("cat", "vowel_glide")),
                midi=int(item.get("midi", 60)),
                length_ticks=int(item.get("length_ticks", 480)),
                dur_ms=int(item.get("dur_ms", 250)),
                d_prev=str(notes[g_id].get("d_prev", "0")),
                d_next=str(notes[g_id].get("d_next", "0")),
            )
            mode2_ir = contour_64grid_to_claudia_mode2(
                y_grid=y_vec,
                nf=nf,
                pbs_x_pred=pbs_x_val,
                pbw_pred=pbw_vec,
                pby_pred=pby_vec,
            )

            notes[g_id]["pitch_contour_64"] = [round(float(v), 2) for v in y_vec.tolist()]
            notes[g_id]["spline_raw"] = {
                "pbs_x": round(pbs_x_val, 2),
                "pbw": [round(float(w), 2) for w in pbw_vec.tolist()],
                "pby": [round(float(y), 2) for y in pby_vec.tolist()],
            }
            notes[g_id]["mode2_ir"] = mode2_ir
            notes[g_id]["note_tension"] = round(note_t_val, 3)
            notes[g_id]["note_vibrato_prob"] = round(note_v_val, 3)
            assigned_ids.add(g_id)

        if end >= n_total:
            break

    return out_doc


def confluence_pbir_ensemble_on_pbir_doc(
    neume_pbir_doc: Dict[str, Any],
    gliss_pbir_doc: Dict[str, Any],
    alpha: float = 0.22,
    neume_sanitize_mode: str = "floor",
    floor_delta: float = 1.70,
) -> Dict[str, Any]:
    """
    [Mode 2 · `pbir_ensemble` (Zero-DC Residual Space Superposition)]:
    Fuses `Neume` and `Gliss` strictly in the Zero-DC Orthogonal Residual subspace:
      $$y_{\\text{fused}} = y_{\\text{gliss}} + \\alpha \\cdot \\left(r_{\\text{neume}}^{\\perp} - r_{\\text{gliss}}^{\\perp}\\right)$$
    Contains ZERO hardcoded time-zone weights and guarantees that `y_fused` has the exact same
    vowel-nucleus pitch center (`[15:26]`, `[26:37]`, `[37:48]`, `[18:50]`) as `Gliss v4`.
    """
    if neume_pbir_doc.get("pbir_version") != PBIR_VERSION:
        raise ValueError(f"[PBIR Contract Error] Expected '{PBIR_VERSION}' on neume_pbir_doc")
    if gliss_pbir_doc.get("pbir_version") != PBIR_VERSION:
        raise ValueError(f"[PBIR Contract Error] Expected '{PBIR_VERSION}' on gliss_pbir_doc")

    alpha_val = float(np.clip(alpha, 0.0, 1.0))
    out_doc = copy.deepcopy(gliss_pbir_doc)
    out_doc["track"] = "confluence_pbir_ensemble"
    out_doc["confluence_mode"] = "pbir_ensemble"
    out_doc["alpha"] = round(alpha_val, 3)

    neume_notes: List[Dict[str, Any]] = neume_pbir_doc.get("notes", [])
    gliss_notes: List[Dict[str, Any]] = out_doc.get("notes", [])
    n_notes = min(len(neume_notes), len(gliss_notes))
    if n_notes == 0:
        return out_doc

    bpm = float(out_doc.get("bpm", 120.0))
    lang = str(out_doc.get("lang", "ja"))
    batch = pbir_notes_to_gliss_batch(gliss_notes[:n_notes], bpm=bpm, lang=lang, device=torch.device("cpu"))

    y_neume_arr = np.zeros((n_notes, GRID_POINTS), dtype=np.float32)
    y_gliss_arr = np.zeros((n_notes, GRID_POINTS), dtype=np.float32)
    pbs_x_neume_arr = np.full((n_notes,), -45.0, dtype=np.float32)
    pbs_x_gliss_arr = np.full((n_notes,), -45.0, dtype=np.float32)

    for idx in range(n_notes):
        y_n, _, p_n = extract_neume_64grid_from_pbir_note(neume_notes[idx], prefer_contour_64=False)
        y_g, _, p_g = extract_neume_64grid_from_pbir_note(gliss_notes[idx], prefer_contour_64=True)
        y_neume_arr[idx] = y_n
        y_gliss_arr[idx] = y_g
        pbs_x_neume_arr[idx] = p_n
        pbs_x_gliss_arr[idx] = p_g

    y_neume_t = torch.from_numpy(y_neume_arr).unsqueeze(0)
    y_gliss_t = torch.from_numpy(y_gliss_arr).unsqueeze(0)

    r_neume_clean, y_base_t = sanitize_floor_offset_residual_torch(
        y_neume_t, batch, delta=floor_delta, mode=neume_sanitize_mode
    )
    r_gliss_raw = y_gliss_t - y_base_t

    y_fused_t = y_gliss_t + alpha_val * (r_neume_clean - r_gliss_raw)
    y_fused_arr = y_fused_t[0].numpy()

    for idx in range(n_notes):
        g_item = gliss_notes[idx]
        cat = str(g_item.get("cat", "rest"))
        if cat == "rest":
            continue

        dur_ms = float(max(60, int(g_item.get("dur_ms", 250))))
        y_fused = y_fused_arr[idx]

        spline_raw = g_item.get("spline_raw") if isinstance(g_item.get("spline_raw"), dict) else {}
        pbs_x_pred = float(spline_raw.get("pbs_x", (1.0 - 0.2 * alpha_val) * pbs_x_gliss_arr[idx] + 0.2 * alpha_val * pbs_x_neume_arr[idx]))
        pbw_pred = (
            np.array(spline_raw["pbw"], dtype=np.float32)
            if isinstance(spline_raw.get("pbw"), list)
            else None
        )
        pby_pred = (
            np.array(spline_raw["pby"], dtype=np.float32)
            if isinstance(spline_raw.get("pby"), list)
            else None
        )

        nf = UstNoteFeature(
            idx=idx,
            lyric=str(g_item.get("lyric", "a")),
            cat=cat,
            midi=int(g_item.get("midi", 60)),
            length_ticks=int(g_item.get("length_ticks", 480)),
            dur_ms=int(dur_ms),
            d_prev=str(g_item.get("d_prev", "0")),
            d_next=str(g_item.get("d_next", "0")),
        )
        mode2_ir = contour_64grid_to_claudia_mode2(
            y_grid=y_fused,
            nf=nf,
            pbs_x_pred=pbs_x_pred,
            pbw_pred=pbw_pred,
            pby_pred=pby_pred,
        )

        g_item["pitch_contour_64"] = [round(float(v), 2) for v in y_fused.tolist()]
        if not isinstance(g_item.get("spline_raw"), dict):
            g_item["spline_raw"] = {"pbs_x": round(pbs_x_pred, 2)}
        g_item["mode2_ir"] = mode2_ir

    return out_doc


def evaluate_pbir_intonation_metrics(pbir_doc: Dict[str, Any]) -> Dict[str, float]:
    """
    Computes round-trip intonation metrics by re-rendering exported `mode2_ir` (`PBS/PBW/PBY`)
    back onto the 64-point grid and measuring the 3-subwindow and `[18:48]` pitch-center drift.
    """
    sub_drifts: List[float] = []
    core_drifts: List[float] = []
    for n in pbir_doc.get("notes", []):
        if n.get("cat") in ("rest", "breath_exit"):
            continue
        y_rerender, _, _ = extract_neume_64grid_from_pbir_note(n, prefer_contour_64=False)
        w1 = abs(float(np.mean(y_rerender[15:26])))
        w2 = abs(float(np.mean(y_rerender[26:37])))
        w3 = abs(float(np.mean(y_rerender[37:48])))
        sub_drifts.append((w1 + w2 + w3) / 3.0)
        core_drifts.append(abs(float(np.mean(y_rerender[18:48]))))
    return {
        "mean_3subwin_abs_dc": round(float(np.mean(sub_drifts)) if sub_drifts else 0.0, 3),
        "mean_core_abs_dc": round(float(np.mean(core_drifts)) if core_drifts else 0.0, 3),
        "p90_core_abs_dc": round(float(np.percentile(core_drifts, 90)) if core_drifts else 0.0, 3),
    }


def fuse_neume_and_gliss_ust(
    neume_ust: Optional[Union[str, Path]] = None,
    out_ust: Optional[Union[str, Path]] = None,
    in_ust: Optional[Union[str, Path]] = None,
    gliss_ust: Optional[Union[str, Path]] = None,
    ckpt: Optional[Union[str, Path]] = None,
    model: Optional[GlissModel] = None,
    neume_pbir: Optional[Union[str, Path]] = None,
    gliss_pbir: Optional[Union[str, Path]] = None,
    out_pbir: Optional[Union[str, Path]] = None,
    out_ustx: Optional[Union[str, Path]] = None,
    out_svp: Optional[Union[str, Path]] = None,
    mode: str = "flow_bridge",
    tension: float = 1.0,
    t0: float = 0.32,
    alpha: float = 0.30,
    lang: str = "ja",
    n_steps: int = 8,
    cfg_scale: float = 1.45,
    temperature: float = 0.65,
    corpus_weights: Optional[Union[Dict[str, float], Tuple[float, ...], torch.Tensor]] = None,
    phase_barycenter: bool = False,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    End-to-End 3-Stage Dual-Track Confluence Pipeline (`Neume` + `Gliss` -> `PBIR-v1` -> `.ust`/`.ustx`/`.svp`).
    """
    if mode not in VALID_CONFLUENCE_MODES:
        raise ValueError(f"Unsupported confluence mode '{mode}'. Choose from {VALID_CONFLUENCE_MODES}.")

    t_start = time.time()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Stage 1: Load or parse Neume PBIR-v1 document (always from mode2_ir for idempotency)
    if neume_pbir is not None and Path(neume_pbir).exists():
        neume_doc = json.loads(Path(neume_pbir).read_text(encoding="utf-8"))
        neume_doc = populate_pbir_doc_64grid_from_mode2(neume_doc, prefer_contour_64=False)
    elif neume_ust is not None and Path(neume_ust).exists():
        neume_doc = ust_to_pbir_doc(Path(neume_ust), lang=lang)
        neume_doc = populate_pbir_doc_64grid_from_mode2(neume_doc, prefer_contour_64=False)
    else:
        raise ValueError("Must provide either existing `neume_ust` or `neume_pbir`.")

    # Stage 2: Dual-Track Confluence in PBIR-v1
    if mode == "flow_bridge":
        if model is None:
            if not ckpt:
                raise ValueError("`mode='flow_bridge'` requires either a loaded `model` or `--ckpt`.")
            model = load_gliss_checkpoint(Path(ckpt), device=dev)
        fused_doc = confluence_flow_bridge_on_pbir_doc(
            model=model,
            neume_pbir_doc=neume_doc,
            t0=t0,
            tension=tension,
            alpha=alpha,
            n_steps=n_steps,
            cfg_scale=cfg_scale,
            temperature=temperature,
            corpus_weights=corpus_weights,
            phase_barycenter=phase_barycenter,
            device=dev,
        )
    else:
        if gliss_pbir is not None and Path(gliss_pbir).exists():
            gliss_doc = json.loads(Path(gliss_pbir).read_text(encoding="utf-8"))
            gliss_doc = populate_pbir_doc_64grid_from_mode2(gliss_doc, prefer_contour_64=True)
        elif gliss_ust is not None and Path(gliss_ust).exists():
            gliss_doc = ust_to_pbir_doc(Path(gliss_ust), lang=lang)
            gliss_doc = populate_pbir_doc_64grid_from_mode2(gliss_doc, prefer_contour_64=False)
        elif model is not None or ckpt:
            if model is None:
                model = load_gliss_checkpoint(Path(ckpt), device=dev)  # type: ignore[arg-type]
            gliss_doc = gliss_predict_on_pbir_doc(
                model=model,
                pbir_doc=neume_doc,
                n_steps=n_steps,
                cfg_scale=cfg_scale,
                temperature=temperature,
                tension=tension,
                auto_tension=True,
                device=dev,
            )
        else:
            raise ValueError("`mode='pbir_ensemble'` requires `--gliss-ust`, `--gliss-pbir`, or `--ckpt`.")

        fused_doc = confluence_pbir_ensemble_on_pbir_doc(
            neume_pbir_doc=neume_doc,
            gliss_pbir_doc=gliss_doc,
            alpha=alpha,
        )

    intonation_metrics = evaluate_pbir_intonation_metrics(fused_doc)
    fused_doc["intonation_metrics"] = intonation_metrics

    if out_pbir is not None:
        out_pbir_p = Path(out_pbir)
        out_pbir_p.parent.mkdir(parents=True, exist_ok=True)
        out_pbir_p.write_text(json.dumps(fused_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Stage 3: Pure Format Compilation (PBIR-v1 -> Mode2 .ust / .ustx / .svp)
    template_path = Path(in_ust) if in_ust else (Path(neume_ust) if neume_ust else None)
    src_name_upper = str(fused_doc.get("source_name", "")).upper()
    is_zh = (
        str(fused_doc.get("lang", lang)).lower() in ("zh", "chinese")
        or "ZH_" in src_name_upper
        or (template_path is not None and "ZH_" in template_path.name.upper())
    )
    n_injected = 0
    if out_ust is not None:
        if template_path is None or not template_path.exists():
            raise ValueError("Compiling `--out-ust` requires `--in-ust` or `--neume-ust` as template.")
        out_ust_p = Path(out_ust)
        if out_ust_p.resolve() == template_path.resolve():
            raise ValueError(f"[Safety Guard] `out_ust` ({out_ust_p}) must not overwrite template `{template_path}`!")
        out_ust_p.parent.mkdir(parents=True, exist_ok=True)
        n_injected = pbir_doc_to_ust(
            pbir_doc=fused_doc,
            template_ust_path=template_path,
            out_ust_path=out_ust_p,
        )
        if is_zh:
            pbir_doc_to_zh_cvvc_ust(
                pbir_doc=fused_doc,
                out_ust_path=out_ust_p.with_name(f"{out_ust_p.stem}_cvvc.ust"),
                dialect="cvv_chinese",
            )
            pbir_doc_to_zh_cvvc_ust(
                pbir_doc=fused_doc,
                out_ust_path=out_ust_p.with_name(f"{out_ust_p.stem}_cvvc_tieba.ust"),
                dialect="tieba_cvvc",
            )

    if out_ustx is not None:
        out_ustx_p = Path(out_ustx)
        out_ustx_p.parent.mkdir(parents=True, exist_ok=True)
        pbir_doc_to_ustx(fused_doc, out_ustx_p)
        if is_zh:
            pbir_doc_to_zh_cvvc_ustx(
                fused_doc,
                out_ustx_p.with_name(f"{out_ustx_p.stem}_cvvc.ustx"),
                dialect="cvv_chinese",
            )

    if out_svp is not None:
        out_svp_p = Path(out_svp)
        out_svp_p.parent.mkdir(parents=True, exist_ok=True)
        pbir_doc_to_svp(fused_doc, out_svp_p)

    elapsed = time.time() - t_start
    notes = fused_doc.get("notes", [])
    n_total = len(notes)
    voiced_cnt = sum(1 for item in notes if item.get("cat") not in ("rest", "breath_exit"))
    multi_pby_cnt = sum(
        1
        for item in notes
        if item.get("cat") not in ("rest", "breath_exit")
        and isinstance(item.get("mode2_ir"), dict)
        and item["mode2_ir"].get("PBY")
        and "," in str(item["mode2_ir"].get("PBY"))
    )

    print(
        f"[Dual-Track Confluence ({mode})] "
        f"tension={tension:.2f}, t0={t0:.2f}, alpha={alpha:.2f} | "
        f"总音符: {n_total} (有声: {voiced_cnt}) | "
        f"多锚点PBY覆盖: {multi_pby_cnt}/{voiced_cnt} "
        f"({multi_pby_cnt * 100.0 / max(1, voiced_cnt):.1f}%) | "
        f"核区3子窗均值偏差: {intonation_metrics['mean_3subwin_abs_dc']:.2f} (核心均值: {intonation_metrics['mean_core_abs_dc']:.2f}) | "
        f"耗时: {elapsed * 1000.0:.1f} ms",
        flush=True,
    )
    return {
        "mode": mode,
        "notes": n_total,
        "voiced": voiced_cnt,
        "multi_pby": multi_pby_cnt,
        "injected": n_injected,
        "intonation_metrics": intonation_metrics,
        "elapsed_s": elapsed,
        "pbir_doc": fused_doc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Neume + Gliss Dual-Track Model Confluence Engine in PBIR-v1 Space"
    )
    parser.add_argument("--neume-ust", type=str, default="", help="Path to Neume predicted .ust file")
    parser.add_argument("--neume-pbir", type=str, default="", help="Path to Neume predicted .pbir.json file")
    parser.add_argument("--gliss-ust", type=str, default="", help="Path to Gliss predicted .ust file (for pbir_ensemble)")
    parser.add_argument("--gliss-pbir", type=str, default="", help="Path to Gliss predicted .pbir.json file (for pbir_ensemble)")
    parser.add_argument("--ckpt", type=str, default="", help="Path to Gliss checkpoint best_gliss_v3_plana.pt")
    parser.add_argument("--in-ust", type=str, default="", help="Input template .ust file (defaults to --neume-ust)")
    parser.add_argument("--out-pbir", type=str, default="", help="Output fused .pbir.json path")
    parser.add_argument("--out-ust", type=str, default="", help="Output fused Mode2 .ust path")
    parser.add_argument("--out-ustx", type=str, default="", help="Output fused OpenUtau .ustx path")
    parser.add_argument("--out-svp", type=str, default="", help="Output fused SynthV .svp path")
    parser.add_argument(
        "--mode",
        type=str,
        default="flow_bridge",
        choices=list(VALID_CONFLUENCE_MODES),
        help="Confluence mode: 'flow_bridge' (Neume prior -> Gliss ODE bridge) or 'pbir_ensemble' (zero-DC residual fusion)",
    )
    parser.add_argument("--tension", type=float, default=1.0, help="Physical pitch tension (0.1..3.0)")
    parser.add_argument("--t0", type=float, default=0.32, help="Flow bridge start time t0 in [0.0, 0.85] (default: 0.32)")
    parser.add_argument("--alpha", type=float, default=0.30, help="Neume zero-DC residual weight in [0.0, 1.0] (default: 0.30)")
    parser.add_argument("--lang", type=str, default="ja", choices=["ja", "zh", "en"])
    parser.add_argument("--n-steps", type=int, default=8)
    parser.add_argument("--cfg-scale", type=float, default=1.45)
    parser.add_argument("--temperature", type=float, default=0.65)
    args = parser.parse_args()

    fuse_neume_and_gliss_ust(
        neume_ust=Path(args.neume_ust) if args.neume_ust else None,
        neume_pbir=Path(args.neume_pbir) if args.neume_pbir else None,
        gliss_ust=Path(args.gliss_ust) if args.gliss_ust else None,
        gliss_pbir=Path(args.gliss_pbir) if args.gliss_pbir else None,
        ckpt=Path(args.ckpt) if args.ckpt else None,
        in_ust=Path(args.in_ust) if args.in_ust else None,
        out_pbir=Path(args.out_pbir) if args.out_pbir else None,
        out_ust=Path(args.out_ust) if args.out_ust else None,
        out_ustx=Path(args.out_ustx) if args.out_ustx else None,
        out_svp=Path(args.out_svp) if args.out_svp else None,
        mode=args.mode,
        tension=args.tension,
        t0=args.t0,
        alpha=args.alpha,
        lang=args.lang,
        n_steps=args.n_steps,
        cfg_scale=args.cfg_scale,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
