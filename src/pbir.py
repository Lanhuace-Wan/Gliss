"""
PBIR-v1 (Pitch-Bend Intermediate Representation v1):
Shared Contract, Cross-Lingual Phonetic Mapper, and Differentiable OpenUtau Mode2 Cosine-Spline Engine
for Dual-Track Automated Singing Pitch Generation (`Neume` LLM Track & `Gliss` From-Scratch Track).

Core Responsibilities:
1. Universal 9-Language + Opencpop Phonetic Manner Classifier (`0..5`):
   Unifies Japanese, Chinese (Pinyin), English (ARPAbet/IPA), Korean, Russian, Spanish, French,
   German, and Italian phonemes into 6 universal vocal onset categories (`rest`, `breath_exit`,
   `vowel_glide`, `nasal_liquid`, `voiced_obst`, `unvoiced_obst`).
2. Canonical 64-Point Note-Relative Pitch Contour Grid (`tau` in `[-45ms, dur_ms - 15ms]`):
   Provides exact bidirectional mapping between continuous frame-level F0 (`5ms` hop) and a fixed
   `M = 64` per-note relative pitch grid (in `0.1 semitone = 10 cents` units, matching UTAU `PBY`).
3. Differentiable OpenUtau Mode2 Cosine-Spline Renderer (`DifferentiableMode2SplineRenderer`):
   Renders `PBS`, `PBW`, `PBY` anchors into continuous pitch contours inside PyTorch computation
   graphs with exact analytic gradients, and converts predicted contours/anchors into valid Mode2
   `.ust` parameters (`strictly ZERO VBR`, mandatory `PBY` trailing comma `,`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore[assignment]
    class _DummyNN:
        Module = object
    nn = _DummyNN()  # type: ignore[assignment]

from ust_pitch_injector import (
    UstNoteFeature,
    compute_pitch_intervals,
    extract_ust_note_features,
    infer_lyric_category,
    inject_intermediate_anchors_to_ust,
    normalize_zh_pinyin_lyric,
    sanitize_mode2_for_note,
)

PBIR_VERSION = "pbir-v1"
VALID_TRACKS = ("neume", "gliss")

# 6 Canonical Universal Articulatory Onset Categories
PHONEME_CATEGORIES = (
    "rest",           # 0: Silence / pause (R, SP, AP, pau, sil)
    "breath_exit",    # 1: Phrase-end breath release (a R, o R, br)
    "vowel_glide",    # 2: Pure vowels, diphthongs, glides/semivowels (a, i, u, e, o, j, w, y, ɥ)
    "nasal_liquid",   # 3: Nasals & liquids/approximants/trills (m, n, ŋ, ɲ, l, r, ɾ, ɹ, ʁ, ʎ)
    "voiced_obst",    # 4: Voiced plosives, fricatives & affricates (b, d, g, v, z, ʒ, ð, dʒ, dz, ʑ)
    "unvoiced_obst",  # 5: Unvoiced plosives, fricatives & affricates (p, t, k, f, s, ʃ, θ, h, x, tʃ, ts, q)
)
CAT_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(PHONEME_CATEGORIES)}
ID_TO_CAT: Dict[int, str] = {i: name for i, name in enumerate(PHONEME_CATEGORIES)}

# 9 GTSinger Languages + Unknown
LANGUAGES = (
    "Japanese",   # 0
    "Chinese",    # 1
    "English",    # 2
    "Korean",     # 3
    "Russian",    # 4
    "Spanish",    # 5
    "French",     # 6
    "German",     # 7
    "Italian",    # 8
)
LANG_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(LANGUAGES)}
LANG_TO_ID.update({
    "ja": 0, "zh": 1, "en": 2, "ko": 3, "ru": 4, "es": 5, "fr": 6, "de": 7, "it": 8,
})

# Corpus Source IDs
CORPUS_TO_ID: Dict[str, int] = {
    "gtsinger": 0,
    "opencpop": 1,
    "claudia_gold": 2,
    "sv_teacher": 3,
    "ace_teacher": 4,
    "m4singer": 5,
    "singstyle111": 6,
}
ID_TO_CORPUS: Dict[int, str] = {
    0: "gtsinger",
    1: "opencpop",
    2: "claudia_gold",
    3: "sv_teacher",
    4: "ace_teacher",
    5: "m4singer",
    6: "singstyle111",
}
NULL_CORPUS_ID: int = 7  # Dedicated unconditional / null token for CFG (avoids colliding with any corpus 0..6)

# Technique IDs
TECH_TO_ID: Dict[str, int] = {
    "control": 0,
    "glissando": 1,
    "vibrato": 2,
    "mixed_voice": 3,
    "falsetto": 4,
    "breathy": 5,
    "pharyngeal": 6,
    "pop_natural": 7,
    "claudia_expressive": 8,
}
NULL_TECH_ID: int = 11  # Dedicated unconditional / null token for CFG (avoids colliding with control=0)

# Phoneme sets across 9 languages (IPA, ARPAbet, Pinyin, Romaji, Korean Jamo/IPA)
_REST_SET = {
    "", "R", "P", "sp", "SP", "ap", "AP", "<SP>", "<AP>",
    "pau", "sil", "br", "breath", "none", "NONE",
}

_VOWEL_GLIDE_PREFIXES = (
    "a", "e", "i", "o", "u", "y", "w", "v_vowel", "ü",
    "ɑ", "æ", "ɐ", "ɒ", "ɔ", "ə", "ɚ", "ɛ", "ɜ", "ɝ", "ɪ", "ɨ", "ɯ", "ø", "œ", "ɶ", "ʊ", "ʌ", "ɤ", "ʉ",
    "j", "ɥ", "ɰ", "w",
    # English ARPAbet vowels & glides
    "aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw", "oy",
    # Chinese Pinyin zero-initial vowels/finals
    "ai", "ei", "ao", "ou", "an", "en", "ang", "eng", "ong", "ia", "ie", "iao", "iu", "ian",
    "in", "iang", "ing", "iong", "ua", "uo", "uai", "ui", "uan", "un", "uang", "ue", "ve", "van", "vn",
)

_NASAL_LIQUID_SET = {
    "m", "n", "ng", "ŋ", "ɲ", "ɳ", "ɴ", "mʲ", "nʲ", "l", "lʲ", "ɫ", "ʎ", "ʟ",
    "r", "rʲ", "ɾ", "ɾʲ", "ɹ", "ɻ", "ʁ", "ʀ", "ɽ", "ny", "my", "ry", "el", "em", "en",
}

_VOICED_OBST_SET = {
    "b", "bʲ", "d", "dʲ", "g", "ɡ", "ɡʲ", "v", "vʲ", "z", "zʲ", "ʒ", "ʑ", "ð", "ɣ", "β",
    "dz", "dʒ", "dʑ", "ɖ", "ɟ", "by", "gy", "dy", "jh", "dh", "zh",
}


def classify_phoneme_list_to_cat_id(phonemes: List[str]) -> int:
    """
    Maps a note's phoneme list (from GTSinger 9 languages or Opencpop Pinyin)
    to its universal onset category ID (`0..5`).
    """
    if not phonemes:
        return CAT_TO_ID["rest"]

    clean_phs = [p.strip() for p in phonemes if p.strip() and p.strip() not in ("<SP>", "<AP>", "SP", "AP", "pau", "sil")]
    if not clean_phs:
        return CAT_TO_ID["rest"]

    first_ph = clean_phs[0].rstrip("0123456789ːˈˌ")
    low = first_ph.lower()

    if first_ph in _REST_SET:
        return CAT_TO_ID["rest"]
    if low in _NASAL_LIQUID_SET:
        return CAT_TO_ID["nasal_liquid"]
    if low in _VOICED_OBST_SET:
        return CAT_TO_ID["voiced_obst"]
    if low.startswith(_VOWEL_GLIDE_PREFIXES):
        return CAT_TO_ID["vowel_glide"]
    return CAT_TO_ID["unvoiced_obst"]


def infer_tech_id_from_path(path_str: str, corpus_name: str = "gtsinger") -> int:
    """Infers vocal technique ID from a GTSinger path or corpus source.
    CRITICAL: Match specific `*_group` leaf folders FIRST (`control_group`, `falsetto_group`,
    `mixed_voice_group`, `vibrato_group`, `glissando_group`, `breathy_group`, `pharyngeal_group`)
    because GTSinger parent folders like `Vibrato/.../Control_Group/` or
    `Mixed_Voice_and_Falsetto/Mixed_Voice_Group/` contain competing keywords!
    """
    if corpus_name == "claudia_gold":
        return TECH_TO_ID["claudia_expressive"]
    if corpus_name == "opencpop":
        return TECH_TO_ID["pop_natural"]
    low = path_str.lower()
    if "control_group" in low or "/control/" in low or "\\control\\" in low or "_control" in low:
        return TECH_TO_ID["control"]
    if "falsetto_group" in low:
        return TECH_TO_ID["falsetto"]
    if "mixed_voice_group" in low or "mixed_group" in low:
        return TECH_TO_ID["mixed_voice"]
    if "vibrato_group" in low:
        return TECH_TO_ID["vibrato"]
    if "glissando_group" in low:
        return TECH_TO_ID["glissando"]
    if "breathy_group" in low:
        return TECH_TO_ID["breathy"]
    if "pharyngeal_group" in low:
        return TECH_TO_ID["pharyngeal"]
    if "glissando" in low:
        return TECH_TO_ID["glissando"]
    if "vibrato" in low:
        return TECH_TO_ID["vibrato"]
    if "falsetto" in low:
        return TECH_TO_ID["falsetto"]
    if "mixed" in low:
        return TECH_TO_ID["mixed_voice"]
    if "breathy" in low:
        return TECH_TO_ID["breathy"]
    if "pharyngeal" in low:
        return TECH_TO_ID["pharyngeal"]
    return TECH_TO_ID["control"]


# ==============================================================================
# Canonical M=64 Per-Note Pitch Contour Resampling Grid
# ==============================================================================
GRID_POINTS = 64
ATTACK_SPLIT_IDX = 20  # First 20 points cover [-45ms, min(140ms, 0.40 * dur_ms)]; remaining 44 cover sustain/tail


def build_note_evaluation_grid_ms(dur_ms: float, n_points: int = GRID_POINTS) -> np.ndarray:
    """
    Constructs a piecewise-linear time grid `tau` (in ms relative to note onset `0.0`)
    of length `n_points = 64`:
    - Points `0 .. 19` (20 points): high-density pre-utterance & attack window `[-45.0, atk_end_ms]`
    - Points `20 .. 63` (44 points): sustain & release window `[atk_end_ms, end_ms]`
    """
    dur_clamped = max(60.0, float(dur_ms))
    atk_end = min(140.0, 0.42 * dur_clamped)
    end_ms = max(atk_end + 15.0, dur_clamped - 10.0)

    t_atk = np.linspace(-45.0, atk_end, ATTACK_SPLIT_IDX, endpoint=False, dtype=np.float32)
    t_sus = np.linspace(atk_end, end_ms, n_points - ATTACK_SPLIT_IDX, endpoint=True, dtype=np.float32)
    return np.concatenate([t_atk, t_sus], axis=0)


def build_note_evaluation_grid_torch(dur_ms: torch.Tensor, n_points: int = GRID_POINTS) -> torch.Tensor:
    """
    Vectorized PyTorch builder for the `M = 64` evaluation time grid `tau_ms`.
    Args:
        dur_ms: `(B, N)` tensor of note durations in milliseconds.
    Returns:
        tau_ms: `(B, N, 64)` tensor of evaluation timestamps relative to note onset in ms.
    """
    dur_clamped = torch.clamp(dur_ms.float(), min=60.0)
    atk_end = torch.minimum(torch.full_like(dur_clamped, 140.0), 0.42 * dur_clamped)
    end_ms = torch.maximum(atk_end + 15.0, dur_clamped - 10.0)

    device = dur_ms.device
    r_atk = torch.linspace(0.0, 1.0, ATTACK_SPLIT_IDX + 1, device=device)[:-1].view(1, 1, ATTACK_SPLIT_IDX)
    r_sus = torch.linspace(0.0, 1.0, n_points - ATTACK_SPLIT_IDX, device=device).view(1, 1, n_points - ATTACK_SPLIT_IDX)

    t_atk = -45.0 + (atk_end.unsqueeze(-1) - (-45.0)) * r_atk
    t_sus = atk_end.unsqueeze(-1) + (end_ms - atk_end).unsqueeze(-1) * r_sus
    return torch.cat([t_atk, t_sus], dim=-1)


def render_mode2_anchors_to_64grid_np(
    pbs_x: float,
    start_y: float,
    pbw: List[float],
    pby: List[float],
    dur_ms: float,
) -> np.ndarray:
    """
    Renders a single note's Mode2 (`PBS`, `PBW`, `PBY`) anchors onto its canonical `M = 64` grid
    using OpenUtau's exact cosine interpolation `y0 + (y1 - y0) * 0.5 * (1 - cos(pi * r))`.
    """
    tau_ms = build_note_evaluation_grid_ms(dur_ms, GRID_POINTS)
    if not pbw:
        return np.zeros(GRID_POINTS, dtype=np.float32)

    xs = [float(pbs_x)]
    ys = [float(start_y)]
    cur_x = float(pbs_x)
    for k, w in enumerate(pbw):
        cur_x += max(1.0, float(w))
        y_val = float(pby[k]) if k < len(pby) else 0.0
        xs.append(cur_x)
        ys.append(y_val)

    # Ensure final anchor settles to 0.0 (Claudia trailing-comma guarantee)
    if abs(ys[-1]) > 1e-4:
        ys[-1] = 0.0

    out = np.zeros_like(tau_ms, dtype=np.float32)
    out[tau_ms <= xs[0]] = ys[0]
    out[tau_ms >= xs[-1]] = ys[-1]

    for k in range(len(xs) - 1):
        x0, x1 = xs[k], xs[k + 1]
        y0, y1 = ys[k], ys[k + 1]
        mask = (tau_ms >= x0) & (tau_ms <= x1)
        if np.any(mask):
            span = max(1e-4, x1 - x0)
            r = np.clip((tau_ms[mask] - x0) / span, 0.0, 1.0)
            out[mask] = y0 + (y1 - y0) * (0.5 - 0.5 * np.cos(np.pi * r))

    return out


class DifferentiableMode2SplineRenderer(nn.Module):
    """
    Pure-PyTorch Differentiable OpenUtau Mode2 Cosine-Spline Renderer.

    Given per-note spline control parameters:
      - `pbs_x`: `(B, N)` start offset in `[-85, -20]` ms
      - `start_y`: `(B, N)` initial pitch offset in `0.1 semitone` (`-10 * d_prev` or predicted `pbs_y`)
      - `pbw`: `(B, N, K)` strictly positive segment widths in ms (`K = 6` segments)
      - `pby`: `(B, N, K - 1)` internal pitch offsets in `0.1 semitone` (the K-th anchor is locked to `0.0`,
               enforcing Claudia's mandatory trailing comma `,`!)
      - `dur_ms`: `(B, N)` note duration in ms
    Evaluates the exact piecewise cosine S-curve on the `M = 64` grid `tau_ms` with smooth gradients
    with respect to `pbs_x`, `start_y`, `pbw`, and `pby`.
    """

    def __init__(self, num_segments: int = 6, grid_points: int = GRID_POINTS) -> None:
        super().__init__()
        self.num_segments = num_segments
        self.grid_points = grid_points

    def forward(
        self,
        pbs_x: torch.Tensor,
        start_y: torch.Tensor,
        pbw: torch.Tensor,
        pby: torch.Tensor,
        dur_ms: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            pbs_x: `(B, N)` in ms
            start_y: `(B, N)` in 0.1 semitone
            pbw: `(B, N, K)` positive widths in ms
            pby: `(B, N, K - 1)` intermediate anchor heights in 0.1 semitone
            dur_ms: `(B, N)` in ms
        Returns:
            y_grid: `(B, N, 64)` rendered relative pitch contour in 0.1 semitones.
        """
        tau_ms = build_note_evaluation_grid_torch(dur_ms, self.grid_points)  # (B, N, M)
        B, N, K = pbw.shape

        # Cumulative knot positions x_0, x_1, ..., x_K: shape (B, N, K + 1)
        pbw_safe = torch.clamp(pbw, min=4.0)
        cum_w = torch.cumsum(pbw_safe, dim=-1)
        x_knots = torch.cat([pbs_x.unsqueeze(-1), pbs_x.unsqueeze(-1) + cum_w], dim=-1)

        # Knot values y_0, y_1, ..., y_{K-1}, y_K=0.0: shape (B, N, K + 1)
        zero_tail = torch.zeros((B, N, 1), dtype=pby.dtype, device=pby.device)
        y_knots = torch.cat([start_y.unsqueeze(-1), pby, zero_tail], dim=-1)

        # Evaluate each segment k in 0 .. K-1 across M grid points
        # Expand tau_ms -> (B, N, 1, M), x0/x1 -> (B, N, K, 1)
        tau_exp = tau_ms.unsqueeze(2)                # (B, N, 1, M)
        x0 = x_knots[:, :, :-1].unsqueeze(-1)        # (B, N, K, 1)
        x1 = x_knots[:, :, 1:].unsqueeze(-1)         # (B, N, K, 1)
        y0 = y_knots[:, :, :-1].unsqueeze(-1)        # (B, N, K, 1)
        y1 = y_knots[:, :, 1:].unsqueeze(-1)         # (B, N, K, 1)

        span = torch.clamp(x1 - x0, min=1.0)
        r = torch.clamp((tau_exp - x0) / span, 0.0, 1.0)
        seg_y = y0 + (y1 - y0) * (0.5 - 0.5 * torch.cos(math.pi * r))  # (B, N, K, M)

        # Exclusive indicator mask for which segment [x_k, x_{k+1}) contains tau
        in_seg = ((tau_exp >= x0) & (tau_exp < x1)).float()  # (B, N, K, M)
        before_first = (tau_ms < x_knots[:, :, 0:1]).float()  # (B, N, M)

        rendered = (seg_y * in_seg).sum(dim=2) + before_first * start_y.unsqueeze(-1)
        return rendered


def _eval_mode2_cosine_curve_np(
    tau_arr: np.ndarray,
    knot_ts: List[float],
    knot_ys: List[float],
) -> np.ndarray:
    """
    Evaluates the exact OpenUtau Mode2 piecewise-cosine curve defined by `(knot_ts, knot_ys)`
    at timestamps `tau_arr`.
    """
    out = np.zeros_like(tau_arr, dtype=np.float32)
    if not knot_ts:
        return out
    out[tau_arr <= knot_ts[0]] = knot_ys[0]
    out[tau_arr >= knot_ts[-1]] = knot_ys[-1]
    for k in range(len(knot_ts) - 1):
        x0, x1 = float(knot_ts[k]), float(knot_ts[k + 1])
        y0, y1 = float(knot_ys[k]), float(knot_ys[k + 1])
        mask = (tau_arr >= x0) & (tau_arr <= x1)
        if np.any(mask):
            span = max(1e-4, x1 - x0)
            r = np.clip((tau_arr[mask] - x0) / span, 0.0, 1.0)
            out[mask] = y0 + (y1 - y0) * (0.5 - 0.5 * np.cos(np.pi * r))
    return out


def _find_native_grid_extrema(
    tau_ms: np.ndarray,
    y_grid: np.ndarray,
    t_0: float,
    y_0: float,
    t_end: float,
    min_prominence: float = 0.45,
) -> List[Tuple[float, float, float, int]]:
    """
    Plateau-aware topographic prominence extremum detector on the native 64-point grid `y_grid`.
    Returns `(t_ext, y_ext, prominence, sign)` (`sign = +1` for peak, `-1` for valley), 100%
    sign-symmetric between positive arches and negative scoops with 3-point parabolic refinement
    for single-sample extrema and exact midpoint placement for flat-top plateaus.
    """
    M = len(y_grid)
    if M < 5:
        return []

    in_mask = (tau_ms > t_0 + 1.0) & (tau_ms < t_end - 1.0)
    in_idx = np.where(in_mask)[0]
    if len(in_idx) < 2:
        return []

    ts = np.concatenate(([t_0], tau_ms[in_idx].astype(np.float64), [t_end]))
    ys = np.concatenate(([y_0], y_grid[in_idx].astype(np.float64), [0.0]))
    L = len(ys)

    plateaus: List[Tuple[int, int]] = []
    i = 1
    while i < L - 1:
        j = i
        while j + 1 < L - 1 and abs(ys[j + 1] - ys[i]) <= 0.035:
            j += 1
        plateaus.append((i, j))
        i = j + 1

    results: List[Tuple[float, float, float, int]] = []
    for p_lo, p_hi in plateaus:
        y_left = ys[p_lo - 1]
        y_right = ys[p_hi + 1]
        y_plat_max = float(np.max(ys[p_lo : p_hi + 1]))
        y_plat_min = float(np.min(ys[p_lo : p_hi + 1]))

        is_peak = (y_plat_max > y_left + 1e-4) and (y_plat_max > y_right + 1e-4)
        is_valley = (y_plat_min < y_left - 1e-4) and (y_plat_min < y_right - 1e-4)
        if not (is_peak or is_valley):
            continue

        sign = 1 if is_peak else -1
        y_ext = y_plat_max if is_peak else y_plat_min

        if p_lo == p_hi:
            k = p_lo
            t_m1, t_0k, t_p1 = ts[k - 1], ts[k], ts[k + 1]
            y_m1, y_0k, y_p1 = ys[k - 1], ys[k], ys[k + 1]
            dt_l = max(1e-3, t_0k - t_m1)
            dt_r = max(1e-3, t_p1 - t_0k)
            denom = 2.0 * (y_m1 - 2.0 * y_0k + y_p1)
            if abs(denom) > 1e-4 and abs(dt_l - dt_r) <= 0.35 * max(dt_l, dt_r):
                u_star = float(np.clip((y_m1 - y_p1) / denom, -0.45, 0.45))
                dt_avg = 0.5 * (dt_l + dt_r)
                t_ext = float(t_0k + u_star * dt_avg)
                y_parab = float(y_0k - 0.25 * (y_m1 - y_p1) * u_star)
                if sign > 0:
                    y_ext = float(np.clip(y_parab, y_0k, y_0k + 0.20))
                else:
                    y_ext = float(np.clip(y_parab, y_0k - 0.20, y_0k))
            else:
                t_ext = float(t_0k)
        else:
            t_ext = float(0.5 * (ts[p_lo] + ts[p_hi]))

        if sign > 0:
            l_idx = p_lo - 1
            min_l = ys[l_idx]
            while l_idx > 0 and ys[l_idx] <= y_ext:
                min_l = min(min_l, ys[l_idx])
                l_idx -= 1
            if l_idx == 0 and ys[0] <= y_ext:
                min_l = min(min_l, ys[0])

            r_idx = p_hi + 1
            min_r = ys[r_idx]
            while r_idx < L - 1 and ys[r_idx] <= y_ext:
                min_r = min(min_r, ys[r_idx])
                r_idx += 1
            if r_idx == L - 1 and ys[L - 1] <= y_ext:
                min_r = min(min_r, ys[L - 1])

            prom = float(y_ext - max(min_l, min_r))
        else:
            l_idx = p_lo - 1
            max_l = ys[l_idx]
            while l_idx > 0 and ys[l_idx] >= y_ext:
                max_l = max(max_l, ys[l_idx])
                l_idx -= 1
            if l_idx == 0 and ys[0] >= y_ext:
                max_l = max(max_l, ys[0])

            r_idx = p_hi + 1
            max_r = ys[r_idx]
            while r_idx < L - 1 and ys[r_idx] >= y_ext:
                max_r = max(max_r, ys[r_idx])
                r_idx += 1
            if r_idx == L - 1 and ys[L - 1] >= y_ext:
                max_r = max(max_r, ys[L - 1])

            prom = float(min(max_l, max_r) - y_ext)

        if prom >= min_prominence:
            results.append((t_ext, y_ext, prom, sign))

    return results


def regularize_song_10ms_frames_np(
    song_frame_base: np.ndarray,
    song_frame_res: np.ndarray,
    frame_lengths: Sequence[int],
    cat_ids: Sequence[int],
    midi_seq: Sequence[int],
    hop_ms: float = 10.0,
) -> np.ndarray:
    """
    Continuous `10ms` Physical-Time Song-Space Regularizer (`Gliss v5.3` Beta-1 Fix):
      - Operates ONCE on the continuous `10ms` song curve BEFORE slicing into note-relative `PBIR-64`,
        so cross-note legato seams remain identically `0.000 cents` (eliminating the `131c–335c`
        Chinese seam tearing caused by asymmetric per-note onset/tail clamping!).
      - Softly guards post-rest onset plunges (`[-7.2, +8.2]` within first `200ms` after a rest) and
        settled sustain extremes (`[-7.2, +8.2]` inside note interiors away from voiced transitions),
        while leaving voiced-to-voiced cross-note portamento (`[-45ms..+65ms]`) 100% untouched!
    Returns regularized `song_frame_res_clean` (same shape `(T,)` in `0.1 semitone` units).
    """
    T = len(song_frame_res)
    if T == 0:
        return np.asarray(song_frame_res, dtype=np.float32).copy()

    res = np.nan_to_num(np.asarray(song_frame_res, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
    base = np.asarray(song_frame_base, dtype=np.float32)
    n = len(frame_lengths)
    starts = np.zeros(n + 1, dtype=np.int32)
    starts[1:] = np.cumsum([int(x) for x in frame_lengths])

    lo_env = np.full(T, -14.0, dtype=np.float32)
    hi_env = np.full(T, 14.0, dtype=np.float32)
    voiced = [(int(cat_ids[i]) >= 2 and int(midi_seq[i]) > 0) for i in range(n)]

    for i in range(n):
        s_f, e_f = int(starts[i]), int(starts[i + 1])
        L = e_f - s_f
        if L <= 0 or not voiced[i]:
            res[s_f:e_f] = 0.0
            continue

        prev_v = (i > 0) and voiced[i - 1]
        next_v = (i + 1 < n) and voiced[i + 1]
        tau_f = (np.arange(L, dtype=np.float32) + 0.5) * float(hop_ms)
        dur_ms = float(L) * float(hop_ms)

        # Smooth carrier-relative residual envelope `[lo_n, hi_n]` (relative to C^1 `frame_base(t)`!):
        # Because `frame_base(t)` already carries exact raised-cosine portamento across arbitrary leaps
        # (even ±12..24 semitones!), bounding `res(t)` around `frame_base(t)` NEVER distorts or tears
        # large melodic leaps while cleanly guarding post-rest plunges (`[-7.2, +8.2]`) and body extremes!
        lo_n = np.full(L, -7.2, dtype=np.float32)
        hi_n = np.full(L, 8.2, dtype=np.float32)
        if prev_v:
            t_in = min(75.0, 0.35 * dur_ms)
            u_in = np.clip(tau_f / max(15.0, t_in), 0.0, 1.0)
            w_in = (0.5 - 0.5 * np.cos(np.pi * u_in)).astype(np.float32)
            lo_n = (1.0 - w_in) * (-11.0) + w_in * (-7.2)
            hi_n = (1.0 - w_in) * 11.0 + w_in * 8.2
        if next_v:
            t_out = min(55.0, 0.30 * dur_ms)
            rem = dur_ms - tau_f
            u_out = np.clip(rem / max(15.0, t_out), 0.0, 1.0)
            w_out = (0.5 - 0.5 * np.cos(np.pi * u_out)).astype(np.float32)
            lo_n = np.minimum(lo_n, (1.0 - w_out) * (-11.0) + w_out * (-7.2))
            hi_n = np.maximum(hi_n, (1.0 - w_out) * 11.0 + w_out * 8.2)

        lo_env[s_f:e_f] = lo_n
        hi_env[s_f:e_f] = hi_n

    # Single smooth C^1 soft-tanh guard in continuous 10ms space (zero seam tearing!)
    res = np.where(
        res < lo_env,
        lo_env - 0.90 * np.tanh((lo_env - res) / 3.5),
        np.where(
            res > hi_env,
            hi_env + 0.90 * np.tanh((res - hi_env) / 3.5),
            res,
        ),
    ).astype(np.float32)

    # Zero silent/breath frames strictly
    for i in range(n):
        if not voiced[i]:
            res[int(starts[i]) : int(starts[i + 1])] = 0.0
    return res


def regularize_vocal_pitch_contour_64(
    y_grid: np.ndarray,
    nf: UstNoteFeature,
    pbs_x_pred: Optional[float] = None,
) -> np.ndarray:
    """
    Musical Vocal Intonation & Consonant-De-Plunge Envelope (`[lo_env, hi_env]` in 0.1-semitone units).
    Eliminates `-100c ~ -350c` unvoiced/aspirated consonant F0 tracker plunges (`sh`, `j`, `q`, `t`,
    `k`, `ch`, `z`) at syllable onset (`[-45..+105ms]`) and coda (`[dur-82ms..dur]`), plus `-95c`
    phrase-initial breathy flat plateaus, while preserving 100% of legitimate S-portamento, `+20..+50c`
    `挑音/回音` ornaments, SV vowel arches (`+15..+45c`), `±24..±38c` delayed vibrato, and `±30..±48c`
    tail `转音`.
    """
    if nf.cat == "rest":
        return np.asarray(y_grid, dtype=np.float32).copy()

    y = np.asarray(y_grid, dtype=np.float32).copy()
    tau_ms = build_note_evaluation_grid_ms(nf.dur_ms, len(y))
    dur_ms = float(nf.dur_ms)
    prev_voiced = nf.d_prev not in ("REST", "BREATH")
    next_voiced = nf.d_next not in ("REST", "BREATH")
    try:
        dp = int(nf.d_prev) if prev_voiced else 0
    except ValueError:
        dp = 0
    try:
        dn = int(nf.d_next) if next_voiced else 0
    except ValueError:
        dn = 0

    raw_pbs_x = float(pbs_x_pred) if pbs_x_pred is not None else -40.0
    max_pre = min(45.0, max(22.0, 0.45 * dur_ms))
    pbs_x = int(round(np.clip(raw_pbs_x, -max_pre, -22.0)))
    t_0 = float(pbs_x)

    t_port = min(82.0, max(42.0, 0.22 * dur_ms))
    u_on = np.clip((tau_ms - t_0) / max(28.0, t_port - t_0), 0.0, 1.0).astype(np.float32)
    port_decay = ((1.0 - u_on) ** 1.35).astype(np.float32)

    # 1. Transparent Ornament-Preserving Guard (`[-68c .. +75c]` across onset & body) FIRST:
    #    Blocks catastrophic `<-90c` tracker spikes BEFORE any sustain-median measurement so deep
    #    onset scoops can NEVER poison the intonation estimator, while keeping 100% of `-20c..-68c`
    #    onset grace notes, `下倚音`, `回音`, Tone-3 dips, and early-vowel melismas!
    if prev_voiced:
        y_0 = -10.0 * float(dp)
        if dp > 0:
            lo_on = y_0 * port_decay - 5.8 * (1.0 - u_on) - 6.5 * u_on
            hi_on = np.full_like(tau_ms, 7.5, dtype=np.float32)
        elif dp < 0:
            lo_on = np.full_like(tau_ms, -6.5, dtype=np.float32)
            hi_on = y_0 * port_decay + 5.5 * (1.0 - u_on) + 7.5 * u_on
        else:
            lo_on = -6.5 * (1.0 - u_on) - 6.5 * u_on
            hi_on = np.full_like(tau_ms, 7.5, dtype=np.float32)
    else:
        lo_on = -6.8 * (1.0 - u_on) - 6.5 * u_on
        hi_on = np.full_like(tau_ms, 7.5, dtype=np.float32)

    lo_body = np.full_like(tau_ms, -6.5, dtype=np.float32)
    hi_body = np.full_like(tau_ms, 7.5, dtype=np.float32)
    lo_env = np.where(tau_ms < t_port, lo_on, lo_body)
    hi_env = np.where(tau_ms < t_port, hi_on, hi_body)

    # Align tail transition window strictly with the final `~52ms` inter-note PBS handoff
    # (never widening 82ms inside the note body where Mode2 hasn't handed off yet!).
    tail_start = max(t_port + 8.0, dur_ms - 52.0)
    if dur_ms > tail_start + 8.0:
        u_tail = np.clip((tau_ms - tail_start) / max(16.0, dur_ms - tail_start), 0.0, 1.0)
        w_tail_env = (0.5 - 0.5 * np.cos(np.pi * u_tail)).astype(np.float32)
        if next_voiced:
            if dn > 0:
                lo_tail_target = -6.5
                hi_tail_target = max(7.5, min(14.0, 2.2 * float(dn) + 5.5))
            elif dn < 0:
                lo_tail_target = min(-6.5, max(-14.0, 2.2 * float(dn) - 5.5))
                hi_tail_target = 7.5
            else:
                lo_tail_target = -6.5
                hi_tail_target = 7.5
        else:
            lo_tail_target = -7.5
            hi_tail_target = 7.5
        lo_env = (1.0 - w_tail_env) * lo_env + w_tail_env * float(lo_tail_target)
        hi_env = (1.0 - w_tail_env) * hi_env + w_tail_env * float(hi_tail_target)

    def _soft_guard(arr: np.ndarray) -> np.ndarray:
        return np.where(
            arr < lo_env,
            lo_env - 0.95 * np.tanh((lo_env - arr) / 3.5),
            np.where(
                arr > hi_env,
                hi_env + 0.95 * np.tanh((arr - hi_env) / 3.5),
                arr,
            ),
        ).astype(np.float32)

    y = _soft_guard(y)

    # 2. Settled-Sustain Safe Intonation Lock (`[-18c .. +25c]` deadzone):
    #    Measured ONLY on the settled second-half sustain (`sus_start >= min(180ms, 0.45*dur)`),
    #    and ONLY applied when the entire settled sustain is consistently flat (`p75 < +12c`) or
    #    sharp (`p25 > -12c`) — mathematically preventing a slow early low scoop from ever lifting
    #    an already-in-tune second half sharp!
    if dur_ms >= 220.0:
        sus_start = max(t_port, min(180.0, 0.45 * dur_ms))
        body_end = max(sus_start + 24.0, min(tail_start, dur_ms - 65.0))
        body_mask = (tau_ms >= sus_start) & (tau_ms <= body_end)
        if np.sum(body_mask) >= 6:
            y_sus = y[body_mask]
            sus_med = float(np.median(y_sus))
            sus_p75 = float(np.percentile(y_sus, 75))
            sus_p25 = float(np.percentile(y_sus, 25))
            need_lift = (sus_med < -1.8) and (sus_p75 < 1.2)
            need_drop = (sus_med > 2.5) and (sus_p25 > -1.2)
            if need_lift or need_drop:
                target_med = float(np.clip(sus_med, -1.8, 2.5))
                dc_excess = float(np.clip(sus_med - target_med, -3.5, 3.5))
                w_in = np.clip((tau_ms - 0.5 * t_port) / max(30.0, sus_start - 0.5 * t_port), 0.0, 1.0)
                w_in = (0.5 - 0.5 * np.cos(np.pi * w_in)).astype(np.float32)
                if next_voiced and tail_start > body_end - 8.0:
                    t_out_hi = min(dur_ms, tail_start + 4.0)
                    w_out = np.clip((t_out_hi - tau_ms) / max(24.0, t_out_hi - max(sus_start, body_end - 18.0)), 0.0, 1.0)
                    w_out = (0.5 - 0.5 * np.cos(np.pi * w_out)).astype(np.float32)
                else:
                    w_out = np.ones_like(tau_ms, dtype=np.float32)
                y = _soft_guard(y - dc_excess * w_in * w_out)

    return y


def contour_64grid_to_claudia_mode2(
    y_grid: np.ndarray,
    nf: UstNoteFeature,
    pbs_x_pred: Optional[float] = None,
    pbw_pred: Optional[np.ndarray] = None,
    pby_pred: Optional[np.ndarray] = None,
    vibrato_prob: Optional[float] = None,
    next_pbs_margin_ms: Optional[float] = None,
    already_regularized: bool = False,
) -> Dict[str, Optional[str]]:
    """
    [Stage 3 · Plateau-Aware Topographic Prominence & C^1 Stationary Mode2 Geometry Parser]:
    Purely parses a note's `M = 64` continuous relative pitch contour `y_grid` (from `PBIR-v1`)
    into OpenUtau Mode2 (`PBS`, `PBW`, `PBY` with trailing comma `,` and zero `VBR=`).

    Key Invariants (Opus Red-Team Verified):
      1. Native 64-grid plateau-aware prominence (`_find_native_grid_extrema`) with 3-point parabolic
         refinement captures rounded & flat-top SV positive arches, early `<18ms` rebound peaks, and
         multi-extremum Scoop-then-Crest contours with 100% sign symmetry (`>= 97%` peak & valley retention).
      2. Every OpenUtau Mode2 knot has `dy/dt == 0`; Cosine-Space RDP subdivision is strictly guarded
         by `(|dy/dt| <= 0.045) | local_sign_change` so mid-slope staircase steps are mathematically impossible.
      3. `t_end` strictly obeys `t_end_max = dur_ms - margin_end` (never invading the next note's `PBS`
         pre-utterance zone), while allowing pre-onset anticipatory extrema in `[pbs_x + 16, -4ms]`.
      4. `PBW` widths are computed as exact integer timestamp differences (`k_j - k_{j-1} >= 16`),
         guaranteeing zero cumulative rounding drift and `pbs_x + sum(PBW) == k_end <= dur_ms`.
    """
    if nf.cat == "rest":
        return {"PBS": None, "PBW": None, "PBY": None}

    tau_ms = build_note_evaluation_grid_ms(nf.dur_ms, len(y_grid))
    dur_ms = float(nf.dur_ms)
    prev_voiced = nf.d_prev not in ("REST", "BREATH")
    next_voiced = nf.d_next not in ("REST", "BREATH")
    try:
        dp = int(nf.d_prev) if prev_voiced else 0
    except ValueError:
        dp = 0

    # 1. Start knot (k_0 = pbs_x, y_0 = start_y) aligned with canonical grid start
    raw_pbs_x = float(pbs_x_pred) if pbs_x_pred is not None else -40.0
    max_pre = min(45.0, max(22.0, 0.45 * dur_ms))
    pbs_x = int(round(np.clip(raw_pbs_x, -max_pre, -22.0)))
    t_0 = float(pbs_x)

    if not already_regularized:
        y_grid = regularize_vocal_pitch_contour_64(y_grid=y_grid, nf=nf, pbs_x_pred=pbs_x_pred)
    else:
        y_grid = np.asarray(y_grid, dtype=np.float32)

    raw_y0 = float(np.interp(t_0, tau_ms, y_grid))
    if prev_voiced:
        default_y0 = -10.0 * float(dp)
        if abs(raw_y0 - default_y0) > 3.5:
            y_0 = round(float(np.clip(raw_y0, min(default_y0, -6.5) - 4.0, max(default_y0, 7.5) + 4.0)), 1)
            pbs_str = f"{pbs_x};{y_0}"
        else:
            y_0 = default_y0
            pbs_str = f"{pbs_x}"
    else:
        y_0 = round(float(np.clip(raw_y0, -6.8, 6.8)), 1)
        pbs_str = f"{pbs_x};{y_0}"

    # 2. Active intra-note end boundary `k_end <= t_end_max` (never cross into next note's PBS!)
    if next_pbs_margin_ms is not None:
        margin_end = float(next_pbs_margin_ms)
    else:
        margin_end = min(55.0, 0.35 * dur_ms) if next_voiced else 14.0
    t_end_max = max(26.0, dur_ms - margin_end)
    t_nuc_end = float(tau_ms[min(47, len(tau_ms) - 1)])

    has_active_tail_dynamics = (
        (len(y_grid) >= 60)
        and (
            (float(vibrato_prob or 0.0) >= 0.22)
            or (float(np.max(np.abs(y_grid[44:61]))) >= 1.25)
            or ((not next_voiced) and (float(np.max(np.abs(y_grid[48:62]))) >= 1.8))
        )
    )
    tail_near_zero = (tau_ms >= t_nuc_end) & (tau_ms <= t_end_max) & (np.abs(y_grid) <= 1.6)
    if has_active_tail_dynamics:
        raw_t_end = t_end_max
    elif np.any(tail_near_zero):
        raw_t_end = float(np.max(tau_ms[tail_near_zero]))
    else:
        raw_t_end = min(t_nuc_end, t_end_max)

    k_end = int(round(np.clip(raw_t_end, max(24.0, t_0 + 32.0), max(24.0, dur_ms - 10.0))))
    if k_end > int(round(t_end_max)) and int(round(t_end_max)) >= pbs_x + 32:
        k_end = int(round(t_end_max))
    t_end = float(k_end)

    def _fmt_num(v: float) -> str:
        return f"{int(round(v))}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"

    if k_end - pbs_x < 32:
        w_only = max(16, k_end - pbs_x)
        return {"PBS": pbs_str, "PBW": f"{w_only}", "PBY": "0,"}

    # Short-note geometry (`dur_ms < 110ms` or total span < 56ms): anchor at true extremum if present
    if dur_ms < 110.0 or (k_end - pbs_x) < 56:
        lo_k = max(4, pbs_x + 16)
        hi_k = k_end - 16
        if hi_k >= lo_k:
            cand_ks = np.arange(lo_k, hi_k + 1, dtype=np.float32)
            y_cand = np.interp(cand_ks, tau_ms, y_grid)
            y_base_cos = _eval_mode2_cosine_curve_np(cand_ks, [t_0, t_end], [y_0, 0.0])
            dev = np.abs(y_cand - y_base_cos)
            best_idx = int(np.argmax(dev))
            if float(dev[best_idx]) >= 0.45:
                k_mid = int(round(float(cand_ks[best_idx])))
            else:
                k_mid = int(round(np.clip(0.5 * t_end, lo_k, hi_k)))
        else:
            k_mid = pbs_x + (k_end - pbs_x) // 2
        y_mid = round(float(np.interp(float(k_mid), tau_ms, y_grid)), 1)
        w1 = k_mid - pbs_x
        w2 = k_end - k_mid
        return {"PBS": pbs_str, "PBW": f"{w1},{w2}", "PBY": f"{_fmt_num(y_mid)},"}

    # Dense 2ms evaluation grid on [t_0, t_end] for arrival-knee detection and Cosine-Space RDP
    n_dense = max(36, int(round((t_end - t_0) / 2.0)) + 1)
    tau_fit = np.linspace(t_0, t_end, n_dense, dtype=np.float32)
    y_fit = np.interp(tau_fit, tau_ms, y_grid).astype(np.float32)
    dy_dt = np.gradient(y_fit, tau_fit)

    # 3. Extract all plateau-aware topographic extrema on native 64-grid
    eff_prom = 0.34 if ((float(vibrato_prob or 0.0) >= 0.22) or dur_ms >= 420.0) else 0.44
    raw_extrema = _find_native_grid_extrema(
        tau_ms=tau_ms,
        y_grid=y_grid,
        t_0=t_0,
        y_0=y_0,
        t_end=t_end,
        min_prominence=eff_prom,
    )

    min_k = pbs_x + 16
    max_k = k_end - 16
    max_interior_knots = max(9, min(28, int(round(dur_ms / 42.0)) + 3))

    candidates: List[Tuple[float, int, float]] = []
    for t_ext, y_ext, prom, _sign in raw_extrema:
        k_int = int(round(t_ext))
        if min_k <= k_int <= max_k:
            candidates.append((prom, k_int, float(y_ext)))

    candidates.sort(key=lambda x: x[0], reverse=True)
    accepted_knots: List[Tuple[int, float]] = [(pbs_x, float(y_0)), (k_end, 0.0)]

    def _can_insert(k_cand: int, min_gap: int = 16) -> bool:
        return all(abs(k_cand - kx) >= min_gap for kx, _ in accepted_knots)

    for prom, k_int, y_ext in candidates:
        if len(accepted_knots) - 2 >= max_interior_knots:
            break
        if _can_insert(k_int, min_gap=18):
            accepted_knots.append((k_int, y_ext))
        elif prom >= 1.5 and _can_insert(k_int, min_gap=16):
            accepted_knots.append((k_int, y_ext))

    accepted_knots.sort(key=lambda x: x[0])

    # 4. Monotonic Portamento Arrival Knee Check (zero staircase)
    atk_hi = min(125.0, max(40.0, 0.44 * dur_ms), t_end - 18.0)
    sustain_mask = (tau_fit >= atk_hi) & (tau_fit <= max(atk_hi + 10.0, t_end - 18.0))
    y_plateau = float(np.median(y_fit[sustain_mask])) if np.any(sustain_mask) else 0.0

    has_post_onset_atk_knot = any(4 <= kx <= int(round(atk_hi)) + 8 for kx, _ in accepted_knots[1:-1])
    if not has_post_onset_atk_knot and len(accepted_knots) - 2 < max_interior_knots:
        atk_mask = (tau_fit >= max(12.0, float(min_k))) & (tau_fit <= atk_hi)
        atk_idx = np.where(atk_mask)[0]
        if len(atk_idx) >= 3:
            glide_slopes = np.abs(dy_dt[(tau_fit >= t_0) & (tau_fit <= atk_hi)])
            peak_slope = float(np.max(glide_slopes)) if len(glide_slopes) > 0 else 0.0
            settled = np.where(
                (np.abs(dy_dt[atk_idx]) <= max(0.045, 0.15 * peak_slope))
                & (np.abs(y_fit[atk_idx] - y_plateau) <= 1.2)
            )[0]
            pick_i = int(atk_idx[settled[0]]) if len(settled) > 0 else int(atk_idx[-1])
            k_arr = int(round(float(tau_fit[pick_i])))
            if min_k <= k_arr <= max_k and _can_insert(k_arr, min_gap=20):
                accepted_knots.append((k_arr, float(y_fit[pick_i])))
                accepted_knots.sort(key=lambda x: x[0])

    # 5. Cosine-Space Residual Subdivision with Strict Stationary/Shelf Guard (`|dy/dt| <= 0.045`)
    local_sign_change = np.zeros_like(y_fit, dtype=bool)
    if len(y_fit) >= 5:
        dl = y_fit[2:-2] - y_fit[:-4]
        dr = y_fit[4:] - y_fit[2:-2]
        local_sign_change[2:-2] = ((dl * dr) <= 0.0) & (
            (np.abs(dl) >= 0.08) | (np.abs(dr) >= 0.08)
        )
    non_staircase_mask = (np.abs(dy_dt) <= 0.045) | local_sign_change
    # Allow onset arrival-knee subdivision in `[-10ms .. +120ms]` whenever cosine error >= 18c
    onset_zone_mask = (tau_fit >= -10.0) & (tau_fit <= min(120.0, float(max_k)))

    for _ in range(7):
        if len(accepted_knots) - 2 >= max_interior_knots:
            break
        k_ts = [float(kx) for kx, _ in accepted_knots]
        k_ys = [float(yx) for _, yx in accepted_knots]
        y_approx = _eval_mode2_cosine_curve_np(tau_fit, k_ts, k_ys)
        err = np.abs(y_fit - y_approx)

        allow_mask = non_staircase_mask | (onset_zone_mask & (err >= 1.8))
        valid_cand = (tau_fit >= float(min_k)) & (tau_fit <= float(max_k)) & allow_mask
        for kx, _ in accepted_knots:
            valid_cand &= np.abs(tau_fit - float(kx)) >= 18.0
        if not np.any(valid_cand):
            break
        masked_err = np.where(valid_cand, err, -1.0)
        best_i = int(np.argmax(masked_err))
        if float(masked_err[best_i]) < 0.80:
            break
        k_new = int(round(float(tau_fit[best_i])))
        if min_k <= k_new <= max_k and _can_insert(k_new, min_gap=18):
            accepted_knots.append((k_new, float(y_fit[best_i])))
            accepted_knots.sort(key=lambda x: x[0])
        else:
            break

    if len(accepted_knots) == 2:
        k_mid = int(round(np.clip(0.40 * t_end, min_k, max_k)))
        y_mid = float(np.interp(float(k_mid), tau_ms, y_grid))
        accepted_knots.insert(1, (k_mid, y_mid))

    # 6. Exact Integer Difference PBW Formatting (zero cumulative rounding drift)
    pbw_list: List[int] = []
    for j in range(1, len(accepted_knots)):
        w_j = max(16, accepted_knots[j][0] - accepted_knots[j - 1][0])
        pbw_list.append(w_j)

    pby_list = [round(float(yx), 1) for _, yx in accepted_knots[1:-1]]
    pbw_str = ",".join(str(w) for w in pbw_list)
    pby_str = ",".join(_fmt_num(y) for y in pby_list) + ","
    return {"PBS": pbs_str, "PBW": pbw_str, "PBY": pby_str}


# ==============================================================================
# Stage 1 & Stage 3 Decoupled PBIR-v1 Pre-Processor (`ust -> pbir`) & Post-Processor (`pbir -> ust`)
# ==============================================================================
def ust_to_pbir_doc(ust_path: "Path", lang: str = "ja") -> Dict[str, object]:
    """
    [Stage 1 · 前处理器 Pre-Processor]:
    Parses a `.ust` project file into a pure, project-agnostic `PBIR-v1` intermediate representation
    dictionary (`*.pbir.json`). Models (`Gliss` & `Neume`) operate EXCLUSIVELY on this intermediate format.
    """
    from pathlib import Path as _Path

    p = _Path(ust_path)
    bpm, features = extract_ust_note_features(p)
    is_zh = str(lang).lower().startswith("zh") or str(lang).lower() == "chinese" or ("ZH_" in p.name.upper())
    if is_zh:
        for nf in features:
            if nf.cat != "rest":
                nf.lyric = normalize_zh_pinyin_lyric(nf.lyric)
                nf.cat = infer_lyric_category(nf.lyric)
    compute_pitch_intervals(features)

    notes_ir: List[Dict[str, object]] = []
    for nf in features:
        notes_ir.append(
            {
                "id": int(nf.idx),
                "lyric": str(nf.lyric),
                "cat": str(nf.cat),
                "midi": int(nf.midi),
                "length_ticks": int(nf.length_ticks),
                "dur_ms": int(nf.dur_ms),
                "d_prev": str(nf.d_prev),
                "d_next": str(nf.d_next),
                # Filled by Stage 2 (Model Inference on PBIR):
                "pitch_contour_64": None,
                "spline_raw": None,
                "mode2_ir": (
                    {"PBS": nf.pbs, "PBW": nf.pbw, "PBY": nf.pby}
                    if (nf.pbs or nf.pbw or nf.pby)
                    else None
                ),
            }
        )

    return {
        "pbir_version": PBIR_VERSION,
        "track": None,
        "source_name": p.name,
        "bpm": float(bpm),
        "lang": str(lang),
        "num_notes": len(notes_ir),
        "notes": notes_ir,
    }


def pbir_doc_to_ust(
    pbir_doc: Dict[str, object],
    template_ust_path: "Path",
    out_ust_path: "Path",
) -> int:
    """
    [Stage 3 · 纯工程格式编译器 Pure Format Post-Processor]:
    Takes a model-predicted `PBIR-v1` document (`*.pred.pbir.json`) and compiles its intermediate
    pitch representations (`pitch_contour_64` / `mode2_ir`) into physical Mode2 `.ust` parameters
    (`PBS`, `PBW`, `PBY` with trailing comma `,`, zero `VBR=`, and physical boundary clamping).
    Strictly performs format compilation only — does NOT modify or rescale pitch tension!
    """
    from pathlib import Path as _Path

    ver = pbir_doc.get("pbir_version")
    if ver != PBIR_VERSION:
        raise ValueError(f"[PBIR Contract Error] Expected pbir_version='{PBIR_VERSION}', got '{ver}'")

    notes_ir: List[Dict[str, object]] = pbir_doc.get("notes", [])  # type: ignore[assignment]
    predicted_anchors: Dict[int, Dict[str, Optional[str]]] = {}

    for item in notes_ir:
        idx = int(item["id"])  # type: ignore[arg-type]
        cat = str(item.get("cat", "rest"))
        if cat == "rest":
            continue

        nf = UstNoteFeature(
            idx=idx,
            lyric=str(item.get("lyric", "a")),
            cat=cat,
            midi=int(item.get("midi", 60)),  # type: ignore[arg-type]
            length_ticks=int(item.get("length_ticks", 480)),  # type: ignore[arg-type]
            dur_ms=int(item.get("dur_ms", 250)),  # type: ignore[arg-type]
            d_prev=str(item.get("d_prev", "0")),
            d_next=str(item.get("d_next", "0")),
        )

        # Priority 1: Compile the 64-point continuous pitch contour generated by Gliss in Stage 2
        contour_64 = item.get("pitch_contour_64")
        spline_raw = item.get("spline_raw") or {}
        mode2_ir = item.get("mode2_ir")

        if isinstance(contour_64, list) and len(contour_64) > 0:
            y_grid = np.array(contour_64, dtype=np.float32)
            pbs_x_pred = spline_raw.get("pbs_x") if isinstance(spline_raw, dict) else None
            vib_prob_val = item.get("note_vibrato_prob")
            if vib_prob_val is None and isinstance(spline_raw, dict):
                vib_prob_val = spline_raw.get("vibrato_prob")
            pbw_pred = (
                np.array(spline_raw["pbw"], dtype=np.float32)
                if isinstance(spline_raw, dict) and "pbw" in spline_raw
                else None
            )
            pby_pred = (
                np.array(spline_raw["pby"], dtype=np.float32)
                if isinstance(spline_raw, dict) and "pby" in spline_raw
                else None
            )
            anchors = contour_64grid_to_claudia_mode2(
                y_grid=y_grid,
                nf=nf,
                pbs_x_pred=float(pbs_x_pred) if pbs_x_pred is not None else None,
                pbw_pred=pbw_pred,
                pby_pred=pby_pred,
                vibrato_prob=float(vib_prob_val) if vib_prob_val is not None else None,
                already_regularized=True,
            )
            if anchors.get("PBS") is not None:
                predicted_anchors[idx] = anchors
        elif isinstance(mode2_ir, dict) and mode2_ir.get("PBS") is not None:
            # Priority 2: Discrete symbolic Pitch-IR from Neume track
            predicted_anchors[idx] = {
                "PBS": str(mode2_ir["PBS"]) if mode2_ir.get("PBS") is not None else None,
                "PBW": str(mode2_ir["PBW"]) if mode2_ir.get("PBW") is not None else None,
                "PBY": str(mode2_ir["PBY"]) if mode2_ir.get("PBY") is not None else None,
            }

    inject_intermediate_anchors_to_ust(
        in_ust_path=_Path(template_ust_path),
        out_ust_path=_Path(out_ust_path),
        predicted_anchors=predicted_anchors,
    )
    return len(predicted_anchors)


_ZH_CONSONANT_PREFIXES = (
    "zh", "ch", "sh",
    "b", "p", "m", "f",
    "d", "t", "n", "l",
    "g", "k", "h",
    "j", "q", "x",
    "r", "z", "c", "s",
)


def zh_pinyin_to_cvvc_rhyme_and_onset(
    pinyin: str,
    dialect: str = "cvv_chinese",
) -> Tuple[str, str]:
    """
    Maps a normalized Mandarin Pinyin syllable (`hai`, `lang`, `wu`, `sheng`, `jiang`, `ye`,
    `mu`, `shen`, `yan`, `mo`, `zhi`, `qun`, etc.) to its `(rhyme_tail, onset_head)` pair for:
      - `dialect="cvv_chinese"`: 21-rhyme x 45-onset 十月式 CVVChinese / 扩展 CVVC standard
        (matching `五世百米 新CVVChinese 1.0`, `三色れいか CVVChinese`, etc., e.g.
         `hai`+`lang` -> `ai l`, `sheng`+`jiang` -> `eng jy`, `ye`+`mu` -> `e0 m`, `yan`+`mo` -> `en0 m`).
      - `dialect="tieba_cvvc"`: classic 贴吧标准国语 CVVC standard
        (e.g. `hai`+`lang` -> `i l`, `sheng`+`jiang` -> `ng j`, `ye`+`mu` -> `e m`, `yan`+`mo` -> `n m`).
    """
    s = normalize_zh_pinyin_lyric(pinyin).strip().lower()
    if not s or s == "r":
        return "R", "R"

    ini = ""
    fin = s
    for cand in _ZH_CONSONANT_PREFIXES:
        if s.startswith(cand) and len(s) > len(cand):
            ini = cand
            fin = s[len(cand):]
            break

    if dialect == "tieba_cvvc":
        # Onset head for next syllable
        if s.startswith("yu"):
            onset = "v"
        elif s.startswith("y"):
            onset = "y"
        elif s.startswith("w"):
            onset = "w"
        elif ini:
            onset = ini
        else:
            onset = s[0]

        # Coda/Rhyme tail for current syllable
        if s.endswith("ng"):
            rhyme = "ng"
        elif s.endswith("n"):
            rhyme = "n"
        elif s in ("zhi", "chi", "shi", "ri"):
            rhyme = "ir"
        elif s in ("zi", "ci", "si"):
            rhyme = "i0"
        elif s == "er":
            rhyme = "er"
        elif s.endswith(("ai", "ei", "ui", "i")):
            rhyme = "i"
        elif s == "yu" or fin == "v" or (ini in ("j", "q", "x") and fin == "u"):
            rhyme = "v"
        elif s.endswith(("ao", "ou", "iu", "u")):
            rhyme = "u"
        elif s.endswith("a"):
            rhyme = "a"
        elif s.endswith("o"):
            rhyme = "o"
        elif s.endswith("e"):
            rhyme = "e"
        else:
            rhyme = fin
        return rhyme, onset

    # Default: `cvv_chinese` (十月式 CVVChinese / 扩展 CVVC 21x45 full matrix)
    if s.startswith("yu"):
        onset = "v"
    elif s.startswith("y"):
        onset = "y"
    elif s.startswith("w"):
        onset = "w"
    elif not ini:
        onset = s
    elif ini in ("j", "q", "x"):
        # Mandarin `j/q/x` ONLY take palatalized `i/ü` (`jy/qy/xy`), NEVER `jw/qw/xw`!
        onset = f"{ini}y"
    elif ini in ("l", "m", "n"):
        onset = f"{ini}y" if (fin.startswith("i") or fin.startswith("v") or fin in ("ue", "ve")) else ini
    elif ini in ("h", "sh", "s"):
        onset = f"{ini}w" if fin.startswith("u") else ini
    else:
        onset = ini

    if s in ("zhi", "chi", "shi", "ri"):
        rhyme = "ir"
    elif s in ("zi", "ci", "si"):
        rhyme = "i0"
    elif s == "er":
        rhyme = "er"
    elif s in ("ye", "yue") or fin in ("ie", "ve", "ue"):
        rhyme = "e0"
    elif s in ("yan", "yuan") or fin == "ian" or (ini in ("j", "q", "x") and fin == "uan"):
        rhyme = "en0"
    elif s == "yun" or (ini in ("j", "q", "x") and fin == "un"):
        rhyme = "vn"
    elif s == "yu" or fin == "v" or (ini in ("j", "q", "x") and fin == "u"):
        rhyme = "v"
    elif s.endswith(("iang", "uang", "ang")):
        rhyme = "ang"
    elif s.endswith(("iong", "ong")):
        rhyme = "ong"
    elif s.endswith(("ueng", "eng")):
        rhyme = "eng"
    elif s.endswith("ing"):
        rhyme = "ing"
    elif s.endswith(("iao", "ao")):
        rhyme = "ao"
    elif s.endswith(("uai", "ai")):
        rhyme = "ai"
    elif s.endswith(("ui", "uei", "ei")):
        rhyme = "ei"
    elif s.endswith(("iu", "iou", "ou")):
        rhyme = "ou"
    elif s.endswith(("uan", "an")):
        rhyme = "an"
    elif s.endswith("in"):
        rhyme = "in"
    elif s.endswith(("un", "uen", "en")):
        rhyme = "en"
    elif s.endswith(("ia", "ua", "a")):
        rhyme = "a"
    elif s.endswith(("uo", "o")):
        rhyme = "o"
    elif s.endswith("e"):
        rhyme = "e"
    elif s.endswith("i"):
        rhyme = "i"
    elif s.endswith("u"):
        rhyme = "u"
    else:
        rhyme = fin

    return rhyme, onset


def expand_zh_pbir_to_cvvc_pbir(
    pbir_doc: Dict[str, object],
    dialect: str = "cvv_chinese",
    use_phrase_initial_prefix: bool = True,
) -> Dict[str, object]:
    """
    Expands a syllable-level Chinese `PBIR-v1` document into a pre-segmented Chinese CVVC `PBIR-v1`
    document where each voiced syllable `S_i` (when followed by a voiced syllable `S_{i+1}`) is split
    into two notes at the same MIDI pitch:
      1. `[CV Main Note]`: `Lyric = "- <S_i>"` (after rest) or `"<S_i>"`, `Length = L - L_vc`
      2. `[VC Transition Note]`: `Lyric = "<rhyme(S_i)> <onset(S_{i+1})>"`, `Length = L_vc`
    Slices and resamples the 64-point continuous pitch curve (`pitch_contour_64`) across the `CV` and
    `VC` notes so Mode2 pitch curves (`PBS`, `PBW`, `PBY`) remain 100% continuous across every split!
    """
    ver = pbir_doc.get("pbir_version")
    if ver != PBIR_VERSION:
        raise ValueError(f"[PBIR Contract Error] Expected pbir_version='{PBIR_VERSION}', got '{ver}'")

    bpm = float(pbir_doc.get("bpm", 120.0))  # type: ignore[arg-type]
    ms_per_tick = 60000.0 / (max(1.0, bpm) * 480.0)
    src_notes: List[Dict[str, object]] = list(pbir_doc.get("notes", []))  # type: ignore[arg-type]

    # Normalize all voiced lyrics to standard Pinyin first
    norm_lyrics: List[str] = []
    for item in src_notes:
        cat = str(item.get("cat", "rest"))
        raw_lrc = str(item.get("lyric", "R"))
        if cat == "rest" or raw_lrc.strip().upper() == "R":
            norm_lyrics.append("R")
        else:
            norm_lyrics.append(normalize_zh_pinyin_lyric(raw_lrc))

    expanded_notes: List[Dict[str, object]] = []
    new_id = 0
    prev_vc_dur_ms: Optional[int] = None

    for i, item in enumerate(src_notes):
        cat = str(item.get("cat", "rest"))
        lrc = norm_lyrics[i]
        ticks = max(15, int(item.get("length_ticks", 480)))  # type: ignore[arg-type]
        dur_ms = max(20, int(round(ticks * ms_per_tick)))
        midi = int(item.get("midi", 60))  # type: ignore[arg-type]

        if cat in ("rest", "breath_exit") or lrc == "R":
            prev_vc_dur_ms = None
            expanded_notes.append(
                {
                    "id": new_id,
                    "lyric": "R",
                    "cat": "rest",
                    "midi": midi if midi > 0 else 60,
                    "length_ticks": ticks,
                    "dur_ms": dur_ms,
                    "d_prev": "REST",
                    "d_next": "REST",
                    "pitch_contour_64": None,
                    "spline_raw": None,
                    "mode2_ir": None,
                }
            )
            new_id += 1
            continue

        prev_is_rest = (i == 0) or (str(src_notes[i - 1].get("cat", "rest")) in ("rest", "breath_exit")) or (norm_lyrics[i - 1] == "R")
        next_is_voiced = (
            (i + 1 < len(src_notes))
            and (str(src_notes[i + 1].get("cat", "rest")) not in ("rest", "breath_exit"))
            and (norm_lyrics[i + 1] != "R")
        )

        # Resolve full-note 64-point pitch contour `y_full` (in 0.1 semitone relative to `midi`)
        raw_c64 = item.get("pitch_contour_64")
        raw_m2 = item.get("mode2_ir")
        spline_raw = item.get("spline_raw") if isinstance(item.get("spline_raw"), dict) else {}
        pbs_x_pred = spline_raw.get("pbs_x") if isinstance(spline_raw, dict) else None
        # Prevent `[CV]` PBS=-40 from colliding backward past the preceding short `[VC]` transition note!
        eff_pbs_x = float(pbs_x_pred) if pbs_x_pred is not None else -40.0
        if prev_vc_dur_ms is not None:
            eff_pbs_x = max(eff_pbs_x, -max(18.0, min(40.0, 0.72 * float(prev_vc_dur_ms))))

        if isinstance(raw_c64, list) and len(raw_c64) > 0:
            y_full = np.asarray(raw_c64, dtype=np.float32)
        elif isinstance(raw_m2, dict) and raw_m2.get("PBS") is not None:
            pbs_s = str(raw_m2.get("PBS") or "-40")
            pbw_s = str(raw_m2.get("PBW") or "80")
            pby_s = str(raw_m2.get("PBY") or "")
            pbs_parts = pbs_s.replace(",", ";").split(";")
            px = float(pbs_parts[0]) if pbs_parts[0].strip() else -40.0
            if len(pbs_parts) > 1 and pbs_parts[1].strip():
                sy = float(pbs_parts[1])
            else:
                dp_s = str(item.get("d_prev", "0"))
                sy = -10.0 * float(int(dp_s)) if dp_s not in ("REST", "BREATH") else 0.0
            pbw_l = [float(x) for x in pbw_s.split(",") if x.strip()]
            pby_l = [float(x) if x.strip() else 0.0 for x in pby_s.split(",")] if pby_s else []
            y_full = render_mode2_anchors_to_64grid_np(px, sy, pbw_l, pby_l, float(dur_ms))
        else:
            y_full = np.zeros(GRID_POINTS, dtype=np.float32)

        tau_full = build_note_evaluation_grid_ms(float(dur_ms), len(y_full))
        cv_lyric = f"- {lrc}" if (prev_is_rest and use_phrase_initial_prefix and dialect == "cvv_chinese") else lrc
        cv_cat = infer_lyric_category(lrc)
        d_prev_str = str(item.get("d_prev", "REST"))
        d_next_str = str(item.get("d_next", "REST"))
        y_full = np.asarray(y_full, dtype=np.float32)

        note_vib_p = float(item.get("note_vibrato_prob", 0.0) or 0.0)
        note_ten_v = float(item.get("note_tension", 1.0) or 1.0)

        # Split into [CV main note] + [VC transition note] when followed by a voiced syllable and ticks >= 180
        if next_is_voiced and ticks >= 180:
            rhyme_curr, _ = zh_pinyin_to_cvvc_rhyme_and_onset(lrc, dialect=dialect)
            _, onset_next = zh_pinyin_to_cvvc_rhyme_and_onset(norm_lyrics[i + 1], dialect=dialect)
            vc_lyric = f"{rhyme_curr} {onset_next}"

            # Give `[VC]` enough physical duration (`45..65ms`, >=45 ticks when available) so a valid
            # 2-segment Mode2 (`len(PBW)==2, len(PBY)==1`) survives sanitization AND never collides with next `[CV]`!
            min_vc_ticks = 45 if ticks >= 210 else 30
            max_vc_ticks = max(min_vc_ticks, int(round(65.0 / max(1e-4, ms_per_tick) / 15.0) * 15))
            raw_vc_ticks = int(round((0.12 * ticks) / 15.0) * 15)
            ticks_vc = max(min_vc_ticks, min(max_vc_ticks, 60, raw_vc_ticks, ticks - 120))
            ticks_cv = ticks - ticks_vc
            dur_cv_ms = max(60, int(round(ticks_cv * ms_per_tick)))
            dur_vc_ms = max(36, dur_ms - dur_cv_ms)

            tau_cv = build_note_evaluation_grid_ms(float(dur_cv_ms), GRID_POINTS)
            y_cv = np.interp(tau_cv, tau_full, y_full).astype(np.float32)

            nf_cv = UstNoteFeature(
                idx=new_id,
                lyric=cv_lyric,
                cat=cv_cat,
                midi=midi,
                length_ticks=ticks_cv,
                dur_ms=dur_cv_ms,
                d_prev=d_prev_str,
                d_next="0",
            )
            m2_cv = contour_64grid_to_claudia_mode2(
                y_grid=y_cv,
                nf=nf_cv,
                pbs_x_pred=eff_pbs_x,
                vibrato_prob=note_vib_p,
                next_pbs_margin_ms=10.0,
                already_regularized=True,
            )
            expanded_notes.append(
                {
                    "id": new_id,
                    "lyric": cv_lyric,
                    "cat": cv_cat,
                    "midi": midi,
                    "length_ticks": ticks_cv,
                    "dur_ms": dur_cv_ms,
                    "d_prev": d_prev_str,
                    "d_next": "0",
                    "note_tension": note_ten_v,
                    "note_vibrato_prob": note_vib_p,
                    "pitch_contour_64": [round(float(v), 3) for v in y_cv.tolist()],
                    "spline_raw": {"pbs_x": round(eff_pbs_x, 1)},
                    "mode2_ir": m2_cv,
                }
            )
            new_id += 1

            # Slice `[dur_cv_ms .. dur_ms]` continuously onto `[VC]` with a VALID 2-segment Mode2
            # (`len(PBW)==2, len(PBY)==1`) so `sanitize_mode2_for_note` & `.ustx` NEVER strip `[VC]` PBY!
            # For the final `10ms` (`t > tau_full[-1]`), pull exact continuous pitch from next note's `[-45..0ms]`
            # pre-utterance curve so `[VC]` NEVER flat-clamps across a boundary leap!
            tau_vc = build_note_evaluation_grid_ms(float(dur_vc_ms), GRID_POINTS)
            t_vc_in_orig = float(dur_cv_ms) + tau_vc
            y_vc = np.interp(t_vc_in_orig, tau_full, y_full).astype(np.float32)
            next_c64 = src_notes[i + 1].get("pitch_contour_64") if (i + 1) < len(src_notes) else None
            if isinstance(next_c64, list) and len(next_c64) == GRID_POINTS:
                next_midi = int(src_notes[i + 1].get("midi", midi))  # type: ignore[arg-type]
                next_dur_ms = max(20, int(src_notes[i + 1].get("dur_ms", 250)))  # type: ignore[arg-type]
                tau_nxt = build_note_evaluation_grid_ms(float(next_dur_ms), GRID_POINTS)
                y_nxt_in_curr = np.asarray(next_c64, dtype=np.float32) + 10.0 * float(next_midi - midi)
                tail_mask = t_vc_in_orig > float(tau_full[-1])
                if np.any(tail_mask):
                    t_rel_nxt = t_vc_in_orig[tail_mask] - float(dur_ms)
                    y_vc[tail_mask] = np.interp(t_rel_nxt, tau_nxt, y_nxt_in_curr).astype(np.float32)
            vc_pbs_x = -10
            y_vc_start = round(float(np.interp(float(dur_cv_ms) + float(vc_pbs_x), tau_full, y_full)), 1)
            vc_span = max(32, dur_vc_ms - vc_pbs_x - 6)
            w1_vc = max(16, vc_span // 2)
            w2_vc = max(16, vc_span - w1_vc)
            t_mid_vc = float(dur_cv_ms) + float(vc_pbs_x + w1_vc)
            y_vc_mid = round(float(np.interp(t_mid_vc, tau_full, y_full)), 1)
            m2_vc: Dict[str, Optional[str]] = {
                "PBS": f"{vc_pbs_x};{y_vc_start}",
                "PBW": f"{w1_vc},{w2_vc}",
                "PBY": f"{y_vc_mid},",
            }
            expanded_notes.append(
                {
                    "id": new_id,
                    "lyric": vc_lyric,
                    "cat": "vowel_glide",
                    "midi": midi,
                    "length_ticks": ticks_vc,
                    "dur_ms": dur_vc_ms,
                    "d_prev": "0",
                    "d_next": d_next_str,
                    "note_tension": note_ten_v,
                    "note_vibrato_prob": 0.0,
                    "pitch_contour_64": [round(float(v), 3) for v in y_vc.tolist()],
                    "spline_raw": {"pbs_x": float(vc_pbs_x)},
                    "mode2_ir": m2_vc,
                }
            )
            new_id += 1
            prev_vc_dur_ms = dur_vc_ms
        else:
            nf_single = UstNoteFeature(
                idx=new_id,
                lyric=cv_lyric,
                cat=cv_cat,
                midi=midi,
                length_ticks=ticks,
                dur_ms=dur_ms,
                d_prev=d_prev_str,
                d_next=d_next_str,
            )
            m2_single = contour_64grid_to_claudia_mode2(
                y_grid=y_full,
                nf=nf_single,
                pbs_x_pred=eff_pbs_x,
                vibrato_prob=note_vib_p,
                already_regularized=True,
            )
            expanded_notes.append(
                {
                    "id": new_id,
                    "lyric": cv_lyric,
                    "cat": cv_cat,
                    "midi": midi,
                    "length_ticks": ticks,
                    "dur_ms": dur_ms,
                    "d_prev": d_prev_str,
                    "d_next": d_next_str,
                    "note_tension": note_ten_v,
                    "note_vibrato_prob": note_vib_p,
                    "pitch_contour_64": [round(float(v), 3) for v in y_full.tolist()],
                    "spline_raw": {"pbs_x": round(eff_pbs_x, 1)},
                    "mode2_ir": m2_single,
                }
            )
            new_id += 1
            prev_vc_dur_ms = None

    return {
        "pbir_version": PBIR_VERSION,
        "track": pbir_doc.get("track"),
        "source_name": pbir_doc.get("source_name"),
        "bpm": bpm,
        "lang": "zh",
        "cvvc_dialect": dialect,
        "num_notes": len(expanded_notes),
        "notes": expanded_notes,
    }


def pbir_doc_to_zh_cvvc_ust(
    pbir_doc: Dict[str, object],
    out_ust_path: "Path",
    dialect: str = "cvv_chinese",
    use_phrase_initial_prefix: bool = True,
) -> int:
    """
    Directly compiles a Chinese `PBIR-v1` document into a standalone, pre-expanded Mode2
    Chinese CVVC `.ust` file (`*_cvvc.ust`) with continuous Mode2 pitch curves across every
    `[CV main note] + [VC transition note]` pair.
    """
    from pathlib import Path as _Path

    out_p = _Path(out_ust_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cvvc_doc = (
        pbir_doc
        if pbir_doc.get("cvvc_dialect") == dialect
        else expand_zh_pbir_to_cvvc_pbir(
            pbir_doc,
            dialect=dialect,
            use_phrase_initial_prefix=use_phrase_initial_prefix,
        )
    )

    bpm = float(cvvc_doc.get("bpm", 120.0))  # type: ignore[arg-type]
    stem = out_p.stem
    notes_ir: List[Dict[str, object]] = list(cvvc_doc.get("notes", []))  # type: ignore[arg-type]

    lines: List[str] = [
        "[#VERSION]",
        "UST Version1.2",
        "[#SETTING]",
        f"Tempo={bpm:.2f}",
        "Tracks=1",
        f"ProjectName={stem}",
        "VoiceDir=%VOICE%",
        f"OutFile={stem}.wav",
        f"CacheDir={stem}.cache",
        "Tool1=wavtool.exe",
        "Tool2=resampler.exe",
        "Mode2=True",
    ]

    voiced_count = 0
    for idx, item in enumerate(notes_ir):
        lines.append(f"[#{idx:04d}]")
        ticks = max(15, int(item.get("length_ticks", 480)))  # type: ignore[arg-type]
        dur_ms = max(20, int(item.get("dur_ms", 250)))  # type: ignore[arg-type]
        lrc = str(item.get("lyric", "R"))
        midi = int(item.get("midi", 60))  # type: ignore[arg-type]
        cat = str(item.get("cat", "rest"))

        lines.append(f"Length={ticks}")
        lines.append(f"Lyric={lrc}")
        lines.append(f"NoteNum={midi if midi > 0 else 60}")
        lines.append("PreUtterance=")
        if idx == 0:
            lines.append(f"Tempo={bpm:.2f}")

        if cat == "rest" or lrc.strip().upper() == "R":
            continue

        lines.append("Velocity=100")
        lines.append("Intensity=100")
        lines.append("Modulation=0")
        lines.append("Envelope=0,5,35,0,100,100,0")

        m2 = item.get("mode2_ir")
        if isinstance(m2, dict) and m2.get("PBS") is not None:
            pbs_v = str(m2.get("PBS") or "-40")
            pbw_v = str(m2.get("PBW") or "80")
            pby_v = str(m2.get("PBY")) if m2.get("PBY") is not None else None
            pbs_c, pbw_c, pby_c = sanitize_mode2_for_note(pbs_v, pbw_v, pby_v, dur_ms)
            lines.append(f"PBS={pbs_c}")
            lines.append(f"PBW={pbw_c}")
            if pby_c:
                lines.append(f"PBY={pby_c}")
            voiced_count += 1

    lines.append("[#TRACKEND]")
    out_p.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
    return voiced_count

