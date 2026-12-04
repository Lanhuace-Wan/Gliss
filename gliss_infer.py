#!/usr/bin/env python3
"""
Gliss v5.3 One-Command Inference & Multi-Host Compiler CLI (`gliss_infer.py`).

Generates expressive singing pitch contours from a UTAU `.ust` file using a trained
`Gliss v5.3` (`gliss-v5.3-beta1-clean-10ms`) checkpoint and compiles them into:
  - UTAU Mode2 `.ust` (Mandarin CVVC + Tieba CVVC, or Japanese VCV/CV Mode2)
  - OpenUtau `.ustx` with selectable pitch representation:
      * `pure_mode2` — clean editable Mode2 control points ONLY (`curves: []`, zero `pitd`)
      * `pure_pitd`  — 0.00c-lossless Smooth Native Cosine Carrier + 5-tick residual `pitd`
      * `both`       — exports both `*_mode2.ustx` and `*_pure_pitd.ustx` (default)
  - Synthesizer V Studio `.svp` (linear-mode `pitchDelta`, clean lyrics)
  - Intermediate `PBIR-v1` JSON (`*.pbir.json`)

Examples:
  python gliss_infer.py --input song.ust --ckpt gliss_v0.1.0_alpha1_v53.pt --lang zh --ustx-mode both
  python gliss_infer.py --input song.ust --ckpt gliss_v0.1.0_alpha1_v53.pt --lang ja --ustx-mode pure_pitd
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gliss_v5_model import load_gliss_v5_checkpoint
from infer_gliss_v5 import (
    audit_on_disk_exports,
    evaluate_v5_pbir_fidelity,
    export_v5_ja_song_bundle,
    export_v5_zh_song_bundle,
    predict_song_with_gliss_v5,
)
from pbir import ust_to_pbir_doc


ZH_PRESETS: Dict[str, Tuple[float, float, float, float, Dict[str, float]]] = {
    "balanced": (
        1.00,  # tension
        0.95,  # temperature
        1.55,  # cfg_scale
        0.82,  # style_temp
        {"gtsinger": 0.24, "opencpop": 0.04, "claudia_gold": 0.28, "sv_teacher": 0.28, "m4singer": 0.08, "singstyle111": 0.08},
    ),
    "rich_ornament": (
        1.14,
        1.02,
        1.78,
        0.95,
        {"gtsinger": 0.28, "opencpop": 0.00, "claudia_gold": 0.32, "sv_teacher": 0.22, "m4singer": 0.10, "singstyle111": 0.08},
    ),
    "gentle_lyric": (
        0.84,
        0.86,
        1.35,
        0.65,
        {"gtsinger": 0.14, "opencpop": 0.10, "claudia_gold": 0.20, "sv_teacher": 0.42, "m4singer": 0.08, "singstyle111": 0.06},
    ),
}

JA_PRESETS: Dict[str, Tuple[float, float, float, float, Dict[str, float]]] = {
    "ratio1": (1.02, 0.98, 1.78, 0.85, {"gtsinger": 0.34, "claudia_gold": 0.24, "sv_teacher": 0.16, "m4singer": 0.14, "singstyle111": 0.12}),
    "ratio2": (1.02, 0.98, 1.78, 0.85, {"gtsinger": 0.24, "claudia_gold": 0.34, "sv_teacher": 0.24, "m4singer": 0.10, "singstyle111": 0.08}),
    "ratio3": (1.04, 0.98, 1.78, 0.85, {"gtsinger": 0.12, "claudia_gold": 0.62, "sv_teacher": 0.18, "singstyle111": 0.08}),
    "ratio4": (1.00, 0.98, 1.78, 0.85, {"gtsinger": 0.22, "claudia_gold": 0.18, "sv_teacher": 0.44, "m4singer": 0.08, "singstyle111": 0.08}),
    "ratio5": (1.00, 0.98, 1.78, 0.85, {"sv_teacher": 0.90, "claudia_gold": 0.10}),
}


def _detect_lang_from_pbir(pbir_doc: dict) -> str:
    kana_cnt = 0
    for item in pbir_doc.get("notes", []):
        lrc = str(item.get("lyric", ""))
        if any(0x3040 <= ord(c) <= 0x30FF for c in lrc):
            kana_cnt += 1
    return "ja" if kana_cnt >= 3 else "zh"


def _align_hanzi_file(pbir_doc: dict, hanzi_path: Path) -> List[str]:
    if not hanzi_path.is_file():
        raise FileNotFoundError(f"Hanzi sidecar file not found or not a file: {hanzi_path}")
    raw_bytes = hanzi_path.read_bytes()
    raw = None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            raw = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if raw is None:
        raise ValueError(f"Could not decode Hanzi sidecar file {hanzi_path} as UTF-8 or GB18030.")
    chars = [c for c in raw if 0x4E00 <= ord(c) <= 0x9FFF]
    notes = pbir_doc.get("notes", [])
    voiced_idx = [
        i
        for i, n in enumerate(notes)
        if str(n.get("cat", "")) not in ("rest", "breath_exit")
        and str(n.get("lyric", "")).strip().upper() != "R"
    ]
    if len(chars) != len(voiced_idx):
        raise ValueError(
            f"Hanzi character count ({len(chars)}) does not match voiced note count ({len(voiced_idx)})."
        )
    aligned = ["R"] * len(notes)
    for idx_n, ch in zip(voiced_idx, chars):
        aligned[idx_n] = ch
    return aligned


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gliss v5.3 Singing Pitch Inference & Multi-Host Compiler (.ust / .ustx / .svp)"
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input UTAU .ust file")
    parser.add_argument("--ckpt", "-c", type=Path, required=True, help="Path to Gliss v5.3 checkpoint (.pt)")
    parser.add_argument("--lang", "-l", type=str, default="auto", choices=["auto", "zh", "ja"], help="Song language")
    parser.add_argument("--out-dir", "-o", type=Path, default=Path("./gliss_out"), help="Output directory")
    parser.add_argument(
        "--ustx-mode",
        type=str,
        default="both",
        choices=["pure_mode2", "pure_pitd", "both"],
        help="OpenUtau .ustx mode: pure_mode2, pure_pitd, or both (default: both)",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help="Style preset (ZH: balanced|rich_ornament|gentle_lyric; JA: ratio1..ratio5)",
    )
    parser.add_argument("--hanzi", type=Path, default=None, help="Optional Hanzi lyrics .txt file for Mandarin tones")
    parser.add_argument(
        "--regularize",
        type=str,
        default="10ms_clean",
        choices=["10ms_clean", "none"],
        help="Continuous 10ms song-space regularization mode (default: 10ms_clean)",
    )
    parser.add_argument("--steps", type=int, default=16, help="ODE integration steps (default: 16)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--tension", type=float, default=None, help="Optional expressive tension override (0.6..1.4)")
    parser.add_argument("--cfg", type=float, default=None, help="Optional CFG scale override")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device (default: auto)",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Input UST not found or not a regular file: {args.input}")
    if not args.ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found or not a regular file: {args.ckpt}")
    if args.steps < 4 or args.steps > 128:
        raise ValueError(f"--steps must be in [4, 128], got {args.steps}")
    if args.tension is not None and (not math.isfinite(args.tension) or not (0.4 <= args.tension <= 1.8)):
        raise ValueError(f"--tension must be finite and in [0.4, 1.8], got {args.tension}")
    if args.cfg is not None and (not math.isfinite(args.cfg) or not (0.5 <= args.cfg <= 4.0)):
        raise ValueError(f"--cfg must be finite and in [0.5, 4.0], got {args.cfg}")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available in this PyTorch environment.")
    dev_str = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu")
    device = torch.device(dev_str)

    probe_doc = ust_to_pbir_doc(args.input, lang="ja" if args.lang == "ja" else "zh")
    lang = _detect_lang_from_pbir(probe_doc) if args.lang == "auto" else args.lang
    base_doc = ust_to_pbir_doc(args.input, lang=lang)
    n_voiced = sum(
        1
        for it in base_doc.get("notes", [])
        if str(it.get("cat", "")) not in ("rest", "breath_exit") and str(it.get("lyric", "")).strip().upper() != "R"
    )
    if n_voiced == 0:
        raise ValueError(f"Input UST contains 0 voiced singing notes: {args.input}")
    if args.hanzi is not None:
        if lang != "zh":
            raise ValueError("--hanzi sidecar is only supported for Mandarin Chinese (--lang zh).")
        base_doc["hanzi_lyrics"] = _align_hanzi_file(base_doc, args.hanzi)

    if lang == "zh":
        preset_name = args.preset or "balanced"
        if preset_name not in ZH_PRESETS:
            raise ValueError(f"Unknown ZH preset '{preset_name}'. Choose from {list(ZH_PRESETS)}")
        ten_v, temp_v, cfg_s, st_temp, c_weights = ZH_PRESETS[preset_name]
    else:
        preset_name = args.preset or "ratio2"
        if preset_name not in JA_PRESETS:
            raise ValueError(f"Unknown JA preset '{preset_name}'. Choose from {list(JA_PRESETS)}")
        ten_v, temp_v, cfg_s, st_temp, c_weights = JA_PRESETS[preset_name]

    if args.tension is not None:
        ten_v = float(args.tension)
    if args.cfg is not None:
        cfg_s = float(args.cfg)

    print(f"[Gliss] Loading checkpoint {args.ckpt.name} on {device}...", flush=True)
    model, meta = load_gliss_v5_checkpoint(args.ckpt, device=device, strict=True)
    model.eval()
    print(f"[Gliss] Loaded arch={meta.get('arch_version')} (epoch={meta.get('epoch')})", flush=True)

    print(
        f"[Gliss] Inferring {args.input.name} | lang={lang} | preset={preset_name} | "
        f"ustx_mode={args.ustx_mode} | regularize={args.regularize} | steps={args.steps} | seed={args.seed}",
        flush=True,
    )
    pred_doc = predict_song_with_gliss_v5(
        model=model,
        pbir_doc=base_doc,
        lang=lang,
        neume_doc=None,
        n_steps=int(args.steps),
        cfg_scale=cfg_s,
        temperature=temp_v,
        tension=ten_v,
        style_temp=st_temp,
        t0_bridge=0.0,
        vib_boost=0.0,
        zh_ornament_boost=0.0,
        use_score_prosody=False,
        regularize_mode=args.regularize,
        corpus_weights=c_weights,
        seed=int(args.seed),
        device=device,
    )

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem
    pbir_path = out_dir / f"{stem}_{preset_name}_gliss.pbir.json"
    pbir_path.write_text(json.dumps(pred_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    if lang == "zh":
        exp_paths = export_v5_zh_song_bundle(pred_doc, out_dir, preset_name, stem, ustx_mode=args.ustx_mode)
        disk_audit = audit_on_disk_exports(
            ust_path=exp_paths.get("cvvc_ust"),
            ustx_mode2_path=exp_paths.get("ustx_mode2"),
            ustx_pitd_path=exp_paths.get("ustx_pitd"),
            svp_path=exp_paths.get("svp"),
            is_zh_cvvc=True,
        )
    else:
        exp_paths = export_v5_ja_song_bundle(pred_doc, args.input, out_dir, f"{stem}_{preset_name}", ustx_mode=args.ustx_mode)
        disk_audit = audit_on_disk_exports(
            ust_path=exp_paths.get("ust"),
            ustx_mode2_path=exp_paths.get("ustx_mode2"),
            ustx_pitd_path=exp_paths.get("ustx_pitd"),
            svp_path=exp_paths.get("svp"),
            is_zh_cvvc=False,
        )

    metrics = evaluate_v5_pbir_fidelity(pred_doc)
    print(f"[Gliss] Tier-0 Fidelity: {json.dumps(metrics, ensure_ascii=False)}")
    print(f"[Gliss] On-Disk Audit:   ok={disk_audit['ok']} | {json.dumps(disk_audit, ensure_ascii=False)}")
    print(f"[Gliss] Exported PBIR:   {pbir_path}")
    for k, p in exp_paths.items():
        print(f"[Gliss] Exported {k:10s}: {p}")
    if not disk_audit.get("ok", False):
        print(f"[Gliss] ERROR: On-disk audit failed: {disk_audit.get('errors')}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
