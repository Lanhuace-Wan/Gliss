"""
Strict 3-Stage Decoupled `PBIR-v1` Inference Pipeline for `Gliss` (`gliss-v0.1+conformer46m`):

1. Stage 1 · 工程前处理器 (`pbir.ust_to_pbir_doc`):
   Converts raw `.ust` project files into the project-agnostic `PBIR-v1` intermediate representation (`*.pbir.json`).
2. Stage 2 · 纯中间格式模型推理层 (`gliss_predict_on_pbir_doc`):
   `GlissModel` operates EXCLUSIVELY on `PBIR-v1` dictionaries (`notes: [{id, midi, dur_ms, cat, d_prev, d_next}]`)
   and outputs `PBIR-v1` pitch predictions (`pitch_contour_64`, `spline_raw`, `mode2_ir`) — zero `.ust` coupling!
3. Stage 3 · 工程后处理器 (`pbir.pbir_doc_to_ust`):
   Converts the predicted `PBIR-v1` intermediate representation into physical Mode2 `.ust` parameters
   (`PBS`, `PBW`, `PBY` with trailing comma `,`, zero `VBR=`, physical time clamping, and encoding preservation).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from gliss_model import GlissConfig, GlissModel, encode_interval_to_idx
from pbir import (
    CAT_TO_ID,
    CORPUS_TO_ID,
    LANG_TO_ID,
    PBIR_VERSION,
    TECH_TO_ID,
    contour_64grid_to_claudia_mode2,
    pbir_doc_to_ust,
    pbir_doc_to_zh_cvvc_ust,
    ust_to_pbir_doc,
)
from ust_pitch_injector import (
    UstNoteFeature,
    compute_pitch_intervals,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def load_gliss_checkpoint(ckpt_path: Path, device: torch.device) -> GlissModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    track = ckpt.get("track", "")
    pbir_ver = ckpt.get("pbir_version", "")
    if track != "gliss":
        raise ValueError(f"[PBIR Contract Error] Expected checkpoint track='gliss', got '{track}'")
    if pbir_ver != PBIR_VERSION:
        raise ValueError(f"[PBIR Contract Error] Expected pbir_version='{PBIR_VERSION}', got '{pbir_ver}'")

    cfg_dict = ckpt.get("config", {})
    cfg = GlissConfig(**cfg_dict)
    model = GlissModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    return model


def pbir_notes_to_gliss_batch(
    win_notes: List[Dict[str, Any]],
    bpm: float,
    lang: str,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Converts a window of `PBIR-v1` note dicts into a `GlissModel` input tensor batch."""
    n = len(win_notes)
    midi = torch.zeros((1, n), dtype=torch.long, device=device)
    dur_ms = torch.zeros((1, n), dtype=torch.float32, device=device)
    cat_id = torch.zeros((1, n), dtype=torch.long, device=device)
    d_prev_idx = torch.zeros((1, n), dtype=torch.long, device=device)
    d_next_idx = torch.zeros((1, n), dtype=torch.long, device=device)
    d_prev_semitones = torch.zeros((1, n), dtype=torch.float32, device=device)
    prev_voiced_mask = torch.zeros((1, n), dtype=torch.float32, device=device)
    valid_mask = torch.ones((1, n), dtype=torch.bool, device=device)
    cont_feats = torch.zeros((1, n, 4), dtype=torch.float32, device=device)

    lang_val = LANG_TO_ID.get(lang, LANG_TO_ID["Japanese"])
    lang_id = torch.full((1, n), lang_val, dtype=torch.long, device=device)
    is_zh_lang = (lang_val == LANG_TO_ID["Chinese"])
    corpus_id = torch.full(
        (1, n),
        CORPUS_TO_ID["gtsinger"] if is_zh_lang else CORPUS_TO_ID["claudia_gold"],
        dtype=torch.long,
        device=device,
    )
    tech_id = torch.full(
        (1, n),
        TECH_TO_ID["vibrato"] if is_zh_lang else TECH_TO_ID["claudia_expressive"],
        dtype=torch.long,
        device=device,
    )
    # Default Ratio-2-calibrated Tri-Source Studio Barycenter (`gtsinger=0.26, opencpop=0.20, claudia_gold=0.24, sv_teacher=0.28, ace_teacher=0.02`)
    corpus_weights = torch.tensor(
        [0.26, 0.20, 0.24, 0.28, 0.02, 0.0], dtype=torch.float32, device=device
    ).view(1, 1, 6).expand(1, n, 6).contiguous()

    for i, item in enumerate(win_notes):
        cat_str = str(item.get("cat", "unvoiced_obst"))
        c_id = CAT_TO_ID.get(cat_str, CAT_TO_ID["unvoiced_obst"])
        m_val = int(item.get("midi", 60)) if c_id != CAT_TO_ID["rest"] else 0
        d_ms = float(max(30, int(item.get("dur_ms", 250))))
        dp_s = str(item.get("d_prev", "0"))
        dn_s = str(item.get("d_next", "0"))

        midi[0, i] = m_val
        dur_ms[0, i] = d_ms
        cat_id[0, i] = c_id
        d_prev_idx[0, i] = encode_interval_to_idx(dp_s, is_next=False)
        d_next_idx[0, i] = encode_interval_to_idx(dn_s, is_next=True)

        if dp_s in ("REST", "BREATH"):
            d_prev_semitones[0, i] = 0.0
            prev_voiced_mask[0, i] = 0.0
        else:
            try:
                d_prev_semitones[0, i] = float(dp_s)
                prev_voiced_mask[0, i] = 1.0
            except ValueError:
                d_prev_semitones[0, i] = 0.0
                prev_voiced_mask[0, i] = 0.0

        # In-distribution Chinese GTSinger technique routing:
        # Sustained notes (`dur >= 380ms`) activate `vibrato` (`tech_id=2`); moving / leaping notes activate `glissando` (`tech_id=1`)!
        if is_zh_lang:
            abs_dp = abs(float(d_prev_semitones[0, i].item()))
            if d_ms >= 420.0 and abs_dp <= 2.0:
                tech_id[0, i] = TECH_TO_ID["vibrato"]
            elif abs_dp >= 2.0 or d_ms < 380.0:
                tech_id[0, i] = TECH_TO_ID["glissando"]
            else:
                tech_id[0, i] = TECH_TO_ID["vibrato"]

        cont_feats[0, i, 0] = math.log(max(30.0, d_ms) / 250.0)
        cont_feats[0, i, 1] = 0.18 if c_id in (4, 5) else 0.08
        cont_feats[0, i, 2] = float(bpm) / 120.0
        cont_feats[0, i, 3] = float(i) / max(1, n - 1)

    return {
        "midi": midi,
        "dur_ms": dur_ms,
        "cat_id": cat_id,
        "d_prev_idx": d_prev_idx,
        "d_next_idx": d_next_idx,
        "d_prev_semitones": d_prev_semitones,
        "prev_voiced_mask": prev_voiced_mask,
        "valid_mask": valid_mask,
        "cont_feats": cont_feats,
        "lang_id": lang_id,
        "corpus_id": corpus_id,
        "corpus_weights": corpus_weights,
        "tech_id": tech_id,
    }


def _recompute_window_pbir_intervals(win_notes: List[Dict[str, Any]]) -> None:
    """Recomputes `d_prev` and `d_next` within a PBIR note slice."""
    n = len(win_notes)
    for i, item in enumerate(win_notes):
        if item.get("cat") == "rest":
            item["d_prev"] = "REST"
            item["d_next"] = "REST"
            continue
        if i == 0 or win_notes[i - 1].get("cat") == "rest":
            item["d_prev"] = "REST"
        else:
            dp = int(item["midi"]) - int(win_notes[i - 1]["midi"])
            item["d_prev"] = f"+{dp}" if dp > 0 else f"{dp}"

        if i + 1 >= n or win_notes[i + 1].get("cat") == "rest":
            item["d_next"] = "REST"
        elif win_notes[i + 1].get("cat") == "breath_exit":
            item["d_next"] = "BREATH"
        else:
            dn = int(win_notes[i + 1]["midi"]) - int(item["midi"])
            item["d_next"] = f"+{dn}" if dn > 0 else f"{dn}"


def gliss_predict_on_pbir_doc(
    model: GlissModel,
    pbir_doc: Dict[str, Any],
    window_size: int = 24,
    overlap: int = 4,
    n_steps: int = 8,
    cfg_scale: float = 1.45,
    temperature: float = 0.65,
    tension: float = 1.0,
    auto_tension: bool = False,
    corpus_weights: Optional[Any] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    [Stage 2 · 纯中间格式模型推理层 Pure PBIR Model Inference with Native & Auto Tension]:
    Takes a `PBIR-v1` intermediate document (`pbir_doc`) and `tension` (plus `auto_tension`), runs `GlissModel`
    ODE sampling conditioned on `tension`, and returns the enriched `PBIR-v1` document containing per-note
    `note_tension`, `pitch_contour_64`, `spline_raw`, and `mode2_ir` — completely independent of `.ust` project files!
    """
    if pbir_doc.get("pbir_version") != PBIR_VERSION:
        raise ValueError(f"[PBIR Contract Error] Expected '{PBIR_VERSION}', got '{pbir_doc.get('pbir_version')}'")

    tau = float(np.clip(tension, 0.05, 3.5))
    dev = device or next(model.parameters()).device
    out_doc = copy.deepcopy(pbir_doc)
    out_doc["track"] = "gliss"
    out_doc["tension"] = round(tau, 2)
    out_doc["auto_tension"] = bool(auto_tension)
    out_doc["n_steps"] = int(n_steps)

    bpm = float(out_doc.get("bpm", 120.0))
    lang = str(out_doc.get("lang", "ja"))
    notes: List[Dict[str, Any]] = out_doc["notes"]
    if notes and notes[0].get("d_prev") is None:
        _recompute_window_pbir_intervals(notes)
    n_total = len(notes)
    step = max(6, window_size - overlap)
    assigned_ids = set()

    for start in range(0, n_total, step):
        end = min(n_total, start + window_size)
        win_notes = copy.deepcopy(notes[start:end])
        _recompute_window_pbir_intervals(win_notes)
        batch = pbir_notes_to_gliss_batch(win_notes, bpm=bpm, lang=lang, device=dev)

        out = model.sample_pitch_and_anchors(
            batch=batch,
            n_steps=n_steps,
            cfg_scale=cfg_scale,
            temperature=temperature,
            tension=tau,
            auto_tension=auto_tension,
            corpus_weights=corpus_weights,
        )
        y_contours = out["y_contour"][0].cpu().numpy()       # (N_win, 64)
        pbs_x_arr = out["pbs_x"][0].cpu().numpy()            # (N_win,)
        pbw_arr = out["pbw"][0].cpu().numpy()                # (N_win, K)
        pby_arr = out["pby"][0].cpu().numpy()                # (N_win, K-1)
        pred_t_arr = out["pred_tension"][0].cpu().numpy()    # (N_win,)
        pred_v_arr = (
            out["pred_vib_prob"][0].cpu().numpy()
            if "pred_vib_prob" in out
            else np.zeros_like(pred_t_arr)
        )
        pred_trans_probs = (
            out["pred_trans_probs"][0].cpu().numpy()
            if "pred_trans_probs" in out
            else np.zeros((len(win_notes), 5), dtype=np.float32)
        )
        pred_trans_params = (
            out["pred_trans_params"][0].cpu().numpy()
            if "pred_trans_params" in out
            else np.zeros((len(win_notes), 5), dtype=np.float32)
        )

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
            t_probs = pred_trans_probs[local_i]
            t_params = pred_trans_params[local_i]

            # Cross-fade overlapping window boundary notes to prevent boundary phase discontinuity
            if g_id in assigned_ids and local_i < overlap and isinstance(notes[g_id].get("pitch_contour_64"), list):
                prev_y = np.array(notes[g_id]["pitch_contour_64"], dtype=np.float32)
                alpha = float((local_i + 1) / (overlap + 1))
                y_vec = (1.0 - alpha) * prev_y + alpha * y_vec
                prev_t = float(notes[g_id].get("note_tension", note_t_val))
                note_t_val = (1.0 - alpha) * prev_t + alpha * note_t_val
                prev_v = float(notes[g_id].get("note_vibrato_prob", note_v_val))
                note_v_val = (1.0 - alpha) * prev_v + alpha * note_v_val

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
                vibrato_prob=note_v_val,
            )

            notes[g_id]["note_tension"] = round(note_t_val, 3)
            notes[g_id]["note_vibrato_prob"] = round(note_v_val, 3)
            notes[g_id]["note_transition_tech"] = {
                "overshoot_prob": round(float(t_probs[0]), 3),
                "prep_scoop_prob": round(float(t_probs[1]), 3),
                "two_stage_prob": round(float(t_probs[2]), 3),
                "micro_arch_prob": round(float(t_probs[3]), 3),
                "tail_release_prob": round(float(t_probs[4]), 3),
                "overshoot_amp": round(float(t_params[0]), 2),
                "prep_scoop_amp": round(float(t_params[1]), 2),
                "inflect_pos": round(float(t_params[2]), 2),
                "arch_amp": round(float(t_params[3]), 2),
                "tail_release": round(float(t_params[4]), 2),
            }
            notes[g_id]["pitch_contour_64"] = [round(float(v), 2) for v in y_vec.tolist()]
            notes[g_id]["spline_raw"] = {
                "pbs_x": round(pbs_x_val, 2),
                "pbw": [round(float(w), 2) for w in pbw_vec.tolist()],
                "pby": [round(float(y), 2) for y in pby_vec.tolist()],
            }
            notes[g_id]["mode2_ir"] = mode2_ir
            assigned_ids.add(g_id)

        if end >= n_total:
            break

    return out_doc


def infer_single_ust_with_gliss(
    model: GlissModel,
    in_ust: Path,
    out_ust: Path,
    lang: str = "ja",
    window_size: int = 24,
    overlap: int = 4,
    n_steps: int = 8,
    cfg_scale: float = 1.45,
    temperature: float = 0.65,
    tension: float = 1.0,
    auto_tension: bool = False,
    corpus_weights: Optional[Any] = None,
    device: Optional[torch.device] = None,
    out_pbir: Optional[Path] = None,
    out_ustx: Optional[Path] = None,
    out_svp: Optional[Path] = None,
) -> Dict[str, float]:
    """
    Executes the strict 3-stage pipeline:
      Stage 1 (`ust_to_pbir_doc`)
      -> Stage 2 (`gliss_predict_on_pbir_doc`: Model generates `pit` conditioned on `tension` / `auto_tension`)
      -> Stage 3 (`pbir_doc_to_ust` / `pbir_doc_to_ustx` / `pbir_doc_to_svp`: Pure format compilers from `PBIR-v1`).
    """
    t0 = time.time()
    # Stage 1: Pre-process .ust -> PBIR-v1 Intermediate Format
    pbir_in = ust_to_pbir_doc(in_ust, lang=lang)

    # Stage 2: Pure Model Inference on PBIR-v1 Intermediate Format (Model natively understands `tension`)
    pbir_pred = gliss_predict_on_pbir_doc(
        model=model,
        pbir_doc=pbir_in,
        window_size=window_size,
        overlap=overlap,
        n_steps=n_steps,
        cfg_scale=cfg_scale,
        temperature=temperature,
        tension=tension,
        auto_tension=auto_tension,
        corpus_weights=corpus_weights,
        device=device,
    )
    if out_pbir is not None:
        out_pbir.parent.mkdir(parents=True, exist_ok=True)
        out_pbir.write_text(json.dumps(pbir_pred, ensure_ascii=False, indent=2), encoding="utf-8")

    # Stage 3: Pure Post-processor (PBIR-v1 Intermediate Format -> Target Host Project Files)
    pbir_doc_to_ust(
        pbir_doc=pbir_pred,
        template_ust_path=in_ust,
        out_ust_path=out_ust,
    )
    is_zh = str(pbir_pred.get("lang", lang)).lower() in ("zh", "chinese") or "ZH_" in in_ust.name.upper()
    if is_zh:
        pbir_doc_to_zh_cvvc_ust(
            pbir_doc=pbir_pred,
            out_ust_path=out_ust.with_name(f"{out_ust.stem}_cvvc.ust"),
            dialect="cvv_chinese",
        )
        pbir_doc_to_zh_cvvc_ust(
            pbir_doc=pbir_pred,
            out_ust_path=out_ust.with_name(f"{out_ust.stem}_cvvc_tieba.ust"),
            dialect="tieba_cvvc",
        )
    if out_ustx is not None or out_svp is not None:
        from pbir_compilers import pbir_doc_to_svp, pbir_doc_to_ustx, pbir_doc_to_zh_cvvc_ustx
        if out_ustx is not None:
            pbir_doc_to_ustx(pbir_pred, out_ustx)
            if is_zh:
                pbir_doc_to_zh_cvvc_ustx(
                    pbir_pred,
                    out_ustx.with_name(f"{out_ustx.stem}_cvvc.ustx"),
                    dialect="cvv_chinese",
                )
        if out_svp is not None:
            pbir_doc_to_svp(pbir_pred, out_svp)

    elapsed = time.time() - t0
    notes = pbir_pred["notes"]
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
    t_label = f"auto*{tension:.2f}" if auto_tension else f"{tension:.2f}"
    print(
        f"[Gliss 3-Stage PBIR Pipeline] {in_ust.name} -> PBIR-v1(tension={t_label}, steps={n_steps}) -> {out_ust.name} | "
        f"总音符: {n_total} (有声: {voiced_cnt}) | "
        f"多锚点PBY覆盖: {multi_pby_cnt}/{voiced_cnt} "
        f"({multi_pby_cnt * 100.0 / max(1, voiced_cnt):.1f}%) | 耗时: {elapsed * 1000.0:.1f} ms",
        flush=True,
    )
    return {
        "notes": n_total,
        "voiced": voiced_cnt,
        "multi_pby": multi_pby_cnt,
        "elapsed_s": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gliss 3-Stage Decoupled PBIR-v1 Inference CLI")
    parser.add_argument("--ckpt", type=str, default="", help="Path to best_gliss.pt checkpoint (optional if --postprocess-only)")
    parser.add_argument("--in-ust", type=str, default="", help="[Stage 1 / 3] Input unparameterized .ust template file")
    parser.add_argument("--in-pbir", type=str, default="", help="[Stage 2 / 3] Input .pbir.json intermediate file")
    parser.add_argument("--out-pbir", type=str, default="", help="[Stage 2 Output] Output predicted .pbir.json file")
    parser.add_argument("--out-ust", type=str, default="", help="[Stage 3 Output] Output Mode2 .ust file")
    parser.add_argument("--out-ustx", type=str, default="", help="[Stage 3 Output] Output OpenUtau .ustx file")
    parser.add_argument("--out-svp", type=str, default="", help="[Stage 3 Output] Output Synthesizer V .svp file")
    parser.add_argument("--lang", type=str, default="ja", choices=["ja", "zh", "en"])
    parser.add_argument("--tension", type=float, default=1.0, help="[Stage 2 Model Input] Expressive pitch tension (0.1=gentle, 1.0=standard, 1.8+=extreme)")
    parser.add_argument("--auto-tension", action="store_true", help="[Direction 2] Enable phrase-level dynamic auto-tension curve prediction")
    parser.add_argument("--n-steps", type=int, default=8)
    parser.add_argument("--cfg-scale", type=float, default=1.45)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--postprocess-only", action="store_true", help="Run Stage 3 Pure Compiler only: convert --in-pbir + --in-ust -> --out-ust")
    args = parser.parse_args()

    if args.postprocess_only or (args.in_pbir and (args.out_ust or args.out_ustx or args.out_svp) and not args.ckpt):
        pbir_pred = json.loads(Path(args.in_pbir).read_text(encoding="utf-8"))
        is_zh = str(pbir_pred.get("lang", args.lang)).lower() in ("zh", "chinese") or "ZH_" in Path(args.in_pbir).name.upper()
        if args.out_ust and args.in_ust:
            out_ust_p = Path(args.out_ust)
            n_injected = pbir_doc_to_ust(
                pbir_doc=pbir_pred,
                template_ust_path=Path(args.in_ust),
                out_ust_path=out_ust_p,
            )
            if is_zh:
                pbir_doc_to_zh_cvvc_ust(pbir_pred, out_ust_p.with_name(f"{out_ust_p.stem}_cvvc.ust"), dialect="cvv_chinese")
                pbir_doc_to_zh_cvvc_ust(pbir_pred, out_ust_p.with_name(f"{out_ust_p.stem}_cvvc_tieba.ust"), dialect="tieba_cvvc")
            print(
                f"[Stage 3 Pure PBIR Compiler] {Path(args.in_pbir).name} -> {out_ust_p.name} | "
                f"injected_notes={n_injected}",
                flush=True,
            )
        if args.out_ustx or args.out_svp:
            from pbir_compilers import pbir_doc_to_svp, pbir_doc_to_ustx, pbir_doc_to_zh_cvvc_ustx
            if args.out_ustx:
                out_ustx_p = Path(args.out_ustx)
                pbir_doc_to_ustx(pbir_pred, out_ustx_p)
                if is_zh:
                    pbir_doc_to_zh_cvvc_ustx(pbir_pred, out_ustx_p.with_name(f"{out_ustx_p.stem}_cvvc.ustx"), dialect="cvv_chinese")
            if args.out_svp:
                pbir_doc_to_svp(pbir_pred, Path(args.out_svp))
        return

    if not args.ckpt:
        raise ValueError("--ckpt is required when running Stage 2 model inference.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_gliss_checkpoint(Path(args.ckpt), device=device)

    if args.in_pbir:
        # Pure Stage 2 (and optional Stage 3) mode
        pbir_in = json.loads(Path(args.in_pbir).read_text(encoding="utf-8"))
        pbir_pred = gliss_predict_on_pbir_doc(
            model=model,
            pbir_doc=pbir_in,
            n_steps=args.n_steps,
            cfg_scale=args.cfg_scale,
            temperature=args.temperature,
            tension=args.tension,
            auto_tension=args.auto_tension,
            device=device,
        )
        is_zh = str(pbir_pred.get("lang", args.lang)).lower() in ("zh", "chinese") or "ZH_" in Path(args.in_pbir).name.upper()
        if args.out_pbir:
            Path(args.out_pbir).write_text(json.dumps(pbir_pred, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.out_ust and args.in_ust:
            out_ust_p = Path(args.out_ust)
            pbir_doc_to_ust(pbir_pred, Path(args.in_ust), out_ust_p)
            if is_zh:
                pbir_doc_to_zh_cvvc_ust(pbir_pred, out_ust_p.with_name(f"{out_ust_p.stem}_cvvc.ust"), dialect="cvv_chinese")
                pbir_doc_to_zh_cvvc_ust(pbir_pred, out_ust_p.with_name(f"{out_ust_p.stem}_cvvc_tieba.ust"), dialect="tieba_cvvc")
        if args.out_ustx or args.out_svp:
            from pbir_compilers import pbir_doc_to_svp, pbir_doc_to_ustx, pbir_doc_to_zh_cvvc_ustx
            if args.out_ustx:
                out_ustx_p = Path(args.out_ustx)
                pbir_doc_to_ustx(pbir_pred, out_ustx_p)
                if is_zh:
                    pbir_doc_to_zh_cvvc_ustx(pbir_pred, out_ustx_p.with_name(f"{out_ustx_p.stem}_cvvc.ustx"), dialect="cvv_chinese")
            if args.out_svp:
                pbir_doc_to_svp(pbir_pred, Path(args.out_svp))
    elif args.in_ust and args.out_ust:
        infer_single_ust_with_gliss(
            model=model,
            in_ust=Path(args.in_ust),
            out_ust=Path(args.out_ust),
            lang=args.lang,
            n_steps=args.n_steps,
            cfg_scale=args.cfg_scale,
            temperature=args.temperature,
            tension=args.tension,
            auto_tension=args.auto_tension,
            device=device,
            out_pbir=Path(args.out_pbir) if args.out_pbir else None,
            out_ustx=Path(args.out_ustx) if args.out_ustx else None,
            out_svp=Path(args.out_svp) if args.out_svp else None,
        )
    else:
        raise ValueError("Please provide either (--in-pbir and --out-pbir) or (--in-ust and --out-ust).")


if __name__ == "__main__":
    main()
