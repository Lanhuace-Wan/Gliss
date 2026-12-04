"""
Gliss (`gliss-v0.1+conformer30m`):
From-Scratch Bidirectional Conformer + Optimal-Transport Conditional Flow Matching (OT-CFM)
+ Differentiable OpenUtau Mode2 Cosine-Spline Pitch Generation Model.

Two-Stage Training & Inference Paradigm:
1. Stage B1 (Self-Supervised Pre-training — `forward_ssl_mpem`):
   Masked Pitch Envelope Modeling (MPEM) over 32,384 singing phrases (`GTSinger` 9 languages +
   `Opencpop` Mandarin pop). Masks 45% of voiced notes' 64-point pitch contours and reconstructs
   both contour values and first-order pitch velocity from surrounding melodic/phonetic context.
2. Stage B2 (Conditional Generative Supervised Learning — `forward_cfm_spline`):
   Jointly trains:
   - Optimal-Transport Conditional Flow Matching (`OT-CFM`) vector field $v_\\theta(y_t, t | H_{score})$
     with Classifier-Free Guidance (CFG) dropout on `tech_id / corpus_id`;
   - Differentiable OpenUtau Mode2 Cosine-Spline Head (`DifferentiableMode2SplineRenderer`) optimized
     with Contour L1 + First-Order Slope Velocity Loss + Phase-Invariant Vibrato Spectral Loss.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from pbir import (
    CORPUS_TO_ID,
    DifferentiableMode2SplineRenderer,
    GRID_POINTS,
    NULL_CORPUS_ID,
    NULL_TECH_ID,
    PBIR_VERSION,
    TECH_TO_ID,
    build_note_evaluation_grid_torch,
)


@dataclass
class GlissConfig:
    track: str = "gliss"
    pbir_version: str = PBIR_VERSION
    d_model: int = 384
    n_heads: int = 8
    n_encoder_layers: int = 8
    n_flow_layers: int = 4
    conv_kernel: int = 7
    ffn_mult: int = 4
    dropout: float = 0.10
    grid_points: int = GRID_POINTS
    num_spline_segments: int = 6
    sigma_min: float = 1e-4
    cfg_drop_prob: float = 0.15
    neume_prosody_dim: int = 8
    neume_sem_dim: int = 16
    neume_drop_prob: float = 0.25
    core_anchor_mode: str = "floor"
    floor_delta: float = 1.70
    cfg_mode: str = "floor_orthogonal"
    cfg_dc: float = 1.0
    train_core_deadzone_mode: str = "gt_conditional"


def encode_interval_to_idx(delta_str: str, is_next: bool = False) -> int:
    """
    Maps `d_prev` (`REST` or `-36..+36`) / `d_next` (`REST`, `BREATH`, or `-36..+36`)
    into a non-negative embedding index:
      0 = PAD
      1 = REST
      2 = BREATH
      3 .. 75 = semitone delta clamped to [-36, +36] shifted by +39
    """
    s = str(delta_str).strip().upper()
    if s == "REST":
        return 1
    if s == "BREATH":
        return 2
    try:
        v = int(round(float(s)))
    except ValueError:
        return 1
    v_clamped = max(-36, min(36, v))
    return v_clamped + 39


class SinusoidalTimeEmbedding(nn.Module):
    """Maps continuous flow time `t in [0, 1]` to a `d_model` sinusoidal + MLP embedding."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """`t`: `(B,)` float tensor in `[0, 1]` -> `(B, d_model)`."""
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, dtype=torch.float32, device=t.device) / max(1, half - 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb.to(t.dtype))


class SinusoidalNoteTensionEmbedding(nn.Module):
    """
    Maps per-note continuous physical pitch tension `tension in [0.0, 3.0]` (`(B, N)`)
    into a `d_model` sinusoidal + MLP embedding with zero-initialized output projections
    for seamless warm-start compatibility and native model-level tension conditioning.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.score_proj = nn.Linear(d_model, d_model)
        self.flow_proj = nn.Linear(d_model, d_model)
        nn.init.normal_(self.score_proj.weight, std=0.01)
        nn.init.zeros_(self.score_proj.bias)
        nn.init.normal_(self.flow_proj.weight, std=0.01)
        nn.init.zeros_(self.flow_proj.bias)

    def _embed_raw(self, tension: torch.Tensor) -> torch.Tensor:
        """`tension`: `(B, N)` float tensor -> `(B, N, d_model)`."""
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(1000.0) * torch.arange(0, half, dtype=torch.float32, device=tension.device) / max(1, half - 1)
        )
        args = tension.float().unsqueeze(-1) * freqs.view(1, 1, -1) * 100.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb.to(tension.dtype))

    def forward_score(self, tension: torch.Tensor) -> torch.Tensor:
        return self.score_proj(self._embed_raw(tension))

    def forward_flow(self, tension: torch.Tensor) -> torch.Tensor:
        return self.flow_proj(self._embed_raw(tension))


def build_legato_baseline_contour_torch(
    d_prev_semitones: torch.Tensor,
    prev_voiced_mask: torch.Tensor,
    dur_ms: torch.Tensor,
    grid_points: int = GRID_POINTS,
) -> torch.Tensor:
    """
    Constructs the zero-tension (`tension = 0`) neutral cosine legato carrier contour `y_base: (B, N, 64)`
    that smoothly transitions from `-10 * d_prev_semitones` (at `tau = -45ms`) to `0.0` (at `tau = +44ms`)
    for legato notes (`prev_voiced_mask == 1`), and stays flat `0.0` after rests (`prev_voiced_mask == 0`).
    """
    tau_ms = build_note_evaluation_grid_torch(dur_ms, grid_points)  # (B, N, M)
    ref_start_y = (-10.0 * d_prev_semitones.float()) * (prev_voiced_mask > 0.5).float()  # (B, N)
    r_base = torch.clamp((tau_ms - (-45.0)) / 89.0, 0.0, 1.0)
    y_base = ref_start_y.unsqueeze(-1) * (1.0 - (0.5 - 0.5 * torch.cos(math.pi * r_base)))
    return y_base


def compute_note_physical_tension_torch(
    y_contour: torch.Tensor,
    d_prev_semitones: torch.Tensor,
    prev_voiced_mask: torch.Tensor,
    dur_ms: torch.Tensor,
) -> torch.Tensor:
    """
    Self-supervised extraction of per-note physical pitch tension `T_note in [0.1, 3.0]` (`(B, N)`)
    directly from ground-truth 64-point pitch contours `y_contour` during training:
      1. `E_atk`: Peak attack excursion (`|y - y_base|`) in `tau[0..24]`
      2. `E_vel`: Mean first-order pitch velocity `|dy - dy_base|`
      3. `E_vib`: Sustain pitch oscillation STD in `tau[20..64]`
    """
    y_base = build_legato_baseline_contour_torch(
        d_prev_semitones=d_prev_semitones,
        prev_voiced_mask=prev_voiced_mask,
        dur_ms=dur_ms,
        grid_points=y_contour.shape[-1],
    )
    dev = y_contour - y_base
    e_atk = torch.amax(torch.abs(dev[:, :, :24]), dim=-1)
    dy_dev = dev[:, :, 1:] - dev[:, :, :-1]
    e_vel = torch.mean(torch.abs(dy_dev), dim=-1)
    e_vib = torch.std(dev[:, :, 20:], dim=-1, unbiased=False)

    t_raw = 0.032 * e_atk + 0.18 * e_vel + 0.065 * e_vib
    return torch.clamp(t_raw, min=0.10, max=3.00)


def compute_note_vibrato_targets_torch(
    y_contour: torch.Tensor,
    dur_ms: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Self-supervised extraction of per-note ground-truth vibrato targets directly from human singing
    64-point pitch contours `y_contour: (B, N, 64)` during training:
      - `vib_label`: `(B, N)` binary indicator (`1.0` if the human singer sang periodic vibrato in sustain, else `0.0`)
      - `onset_ratio_gt`: `(B, N)` normalized onset fraction in `[0.38, 0.72]` where vibrato oscillation begins
      - `rate_hz_gt`: `(B, N)` vibrato oscillation frequency in `[4.5, 7.5]` Hz
      - `amp_gt`: `(B, N)` vibrato peak amplitude in `[0.0, 22.0]` (0.1 semitone units)
    """
    B, N, M = y_contour.shape
    y_sus = y_contour[:, :, 24:]  # (B, N, 40) sustain region where natural delayed vibrato occurs
    S = y_sus.shape[-1]

    # Wide-window (17-point) moving-average detrending over `y_sus` (`S = 40`):
    # Removes slow portamento arches (so 1-cycle pitch bends are NEVER misclassified as vibrato)
    # while preserving multi-cycle 4.8~7.2 Hz vibrato on medium-long and long notes.
    y_trend = F.avg_pool1d(
        F.pad(y_sus.reshape(B * N, 1, S), (8, 8), mode="replicate"),
        kernel_size=17,
        stride=1,
    ).reshape(B, N, S)
    y_osc = y_sus - y_trend

    std_osc = torch.std(y_osc, dim=-1, unbiased=False)  # (B, N)
    ptp_osc = torch.amax(y_osc, dim=-1) - torch.amin(y_osc, dim=-1)  # (B, N)
    amp_gt = torch.clamp(torch.maximum(std_osc * 1.35, ptp_osc * 0.42), 0.0, 7.5)

    # Zero-crossings of detrended sustain contour
    signs = torch.sign(y_osc)
    zc = (torch.abs(signs[:, :, 1:] - signs[:, :, :-1]) > 1.0).float().sum(dim=-1)  # (B, N)

    # Sustain duration in seconds (~56% of note duration for grid[24..64])
    sus_sec = torch.clamp(0.56 * dur_ms.float() / 1000.0, min=0.06)
    rate_hz_gt = torch.clamp((zc / 2.0) / sus_sec, 4.8, 7.0)

    # Estimate delayed vibrato onset ratio from where |y_osc| first exceeds 40% of peak amplitude
    peak_osc = torch.amax(torch.abs(y_osc), dim=-1, keepdim=True).clamp(min=1.0)
    above_thresh = (torch.abs(y_osc) >= 0.40 * peak_osc).float()
    idx_grid = torch.linspace(0.42, 0.88, S, device=y_contour.device, dtype=y_contour.dtype).view(1, 1, S)
    first_idx = torch.where(above_thresh > 0.5, idx_grid, torch.full_like(idx_grid, 0.95)).amin(dim=-1)
    onset_ratio_gt = torch.clamp(first_idx, 0.42, 0.68)

    # Ground-truth note has genuine periodic vibrato in sustain iff:
    # at least 4 zero crossings (>= 2 complete vibrato cycles, never a 1-cycle wobble!),
    # oscillation STD >= 2.05 (or peak-to-trough >= 5.8 tenth-semitones), and natural vocal vibrato rate
    raw_rate = (zc / 2.0) / sus_sec
    is_vib = (
        ((std_osc >= 2.05) | (ptp_osc >= 5.8))
        & (zc >= 3.5)
        & (raw_rate >= 4.2)
        & (raw_rate <= 7.8)
    )

    return {
        "vib_label": is_vib.float(),
        "onset_ratio_gt": onset_ratio_gt,
        "rate_hz_gt": rate_hz_gt,
        "amp_gt": amp_gt,
    }


def compute_note_transition_targets_torch(
    y_contour: torch.Tensor,
    d_prev_semitones: torch.Tensor,
    prev_voiced_mask: torch.Tensor,
    dur_ms: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Self-supervised extraction of ground-truth vocal glissando & transition technique topology
    directly from human/SV/Claudia 64-point pitch contours `y_contour: (B, N, 64)` during training:
      1. `overshoot_label` / `overshoot_amp_gt`: Overshoot & Snap-Back (`gliss_flip` crossing target 0.0)
      2. `prep_scoop_label` / `prep_scoop_amp_gt`: Reverse Prep-Kick / Scoop-to-Peak before/at vowel onset
      3. `two_stage_label` / `inflect_pos_gt`: Two-Stage Inflected Portamento (high 2nd-order curvature shelf)
      4. `micro_arch_label` / `arch_amp_gt`: Zero-mean mid-note breath swell / S-arch in sustain
      5. `tail_release_label` / `tail_release_gt`: Phrase-end sigh release or anticipatory pre-glide at tail
    """
    B, N, M = y_contour.shape
    y_base = build_legato_baseline_contour_torch(
        d_prev_semitones=d_prev_semitones,
        prev_voiced_mask=prev_voiced_mask,
        dur_ms=dur_ms,
        grid_points=M,
    )
    # Remove slow sustain DC offset so transition topology is measured relative to true pitch center
    sus_dc = torch.median(y_contour[:, :, 22:54], dim=-1, keepdim=True).values
    y_c = y_contour - sus_dc
    dev = y_c - y_base

    # Direction of interval jump (+1 for upward jump or REST/unison, -1 for downward jump)
    dir_sign = torch.where(d_prev_semitones >= 0, torch.ones_like(d_prev_semitones), -torch.ones_like(d_prev_semitones)).float()
    dir_3d = dir_sign.unsqueeze(-1)
    has_jump = ( (torch.abs(d_prev_semitones) >= 2.0) & (prev_voiced_mask > 0.5) ).float()

    # 1. True Overshoot & Snap-Back (`grid[6..16]`, tau in [+8ms, +46ms]):
    #    Only label as true overshoot when pitch crosses 0.0 by >= 2.2 AND rapidly snaps back to [-1.1, +1.1]
    #    in grid[18..32] (prevents normal F0 jitter or sharp singing from being mislabeled as overshoot!)
    overshoot_region = dir_3d * y_c[:, :, 6:16]
    overshoot_peak = torch.clamp(overshoot_region.amax(dim=-1), 0.0, 5.0)
    post_settle_err = torch.abs(y_c[:, :, 18:32].mean(dim=-1))
    overshoot_label = ((overshoot_peak >= 2.2) & (post_settle_err <= 1.1)).float() * has_jump
    overshoot_amp_gt = torch.clamp(overshoot_peak * 0.72, 0.0, 3.4) * overshoot_label

    # 2. Reverse Prep-Scoop at Launch (`grid[1..8]`, tau in [-38ms, -4ms]):
    #    Pitch dips beyond the start note before gliding smoothly onto 0.0 without spiking sharp above 0.0
    prep_region = -dir_3d * dev[:, :, 1:8]
    prep_peak = torch.clamp(prep_region.amax(dim=-1), 0.0, 8.0)
    no_sharp_spike = ((dir_3d * y_c[:, :, 8:18]).amax(dim=-1) <= 1.4).float()
    prep_scoop_label = (prep_peak >= 2.2).float() * no_sharp_spike
    prep_scoop_amp_gt = torch.clamp(prep_peak * 0.75, 0.0, 5.5)

    # 3. Two-Stage Inflected Portamento (`grid[2..18]`):
    #    High second-order discrete curvature `|d2y|` on the approach side of 0.0 (fast-then-slow or slow-then-fast)
    d2y = y_c[:, :, 2:18] - 2.0 * y_c[:, :, 1:17] + y_c[:, :, 0:16]
    curv_pos = d2y.amax(dim=-1)
    curv_neg = (-d2y).amax(dim=-1)
    two_stage_label = ((curv_pos >= 1.8) & (curv_neg >= 1.8)).float() * no_sharp_spike
    peak_curv_idx = torch.argmax(torch.abs(d2y), dim=-1).float()  # 0..15
    inflect_pos_gt = torch.clamp(0.12 + 0.015 * peak_curv_idx, 0.12, 0.34)

    # 4. Sustain Flatness Target (zero mid-note upward drift; never reward slow upward pitch sliding!)
    micro_arch_label = torch.zeros_like(overshoot_label)
    arch_amp_gt = torch.zeros_like(overshoot_amp_gt)

    # 5. Phrase-End Downward Sigh Release (`grid[54..64]`):
    #    Only label genuine downward sigh releases at the end of a flat sustain (never upward tail drift!)
    sustain_flat = (torch.abs(y_c[:, :, 22:48].mean(dim=-1)) <= 1.5).float()
    tail_val = y_c[:, :, 56:].mean(dim=-1) - y_c[:, :, 28:48].mean(dim=-1)
    tail_release_label = (tail_val <= -1.6).float() * sustain_flat
    tail_release_gt = torch.clamp(tail_val * 0.85, -4.8, 0.0) * tail_release_label

    tech_labels = torch.stack(
        [overshoot_label, prep_scoop_label, two_stage_label, micro_arch_label, tail_release_label],
        dim=-1,
    )  # (B, N, 5)
    tech_params = torch.stack(
        [overshoot_amp_gt, prep_scoop_amp_gt, inflect_pos_gt, arch_amp_gt, tail_release_gt],
        dim=-1,
    )  # (B, N, 5)
    return {
        "tech_labels": tech_labels,
        "tech_params": tech_params,
    }


def compute_note_neume_prosody_targets_torch(
    y_contour: torch.Tensor,
    d_prev_semitones: torch.Tensor,
    prev_voiced_mask: torch.Tensor,
    dur_ms: torch.Tensor,
    cat_id: Optional[torch.Tensor] = None,
    cont_feats: Optional[torch.Tensor] = None,
    quantize_and_noise: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the 8-dimensional per-note prosodic, emotional & technique intent vector `p_i: (B, N, 8)`:
      0: `word_start_flag`   - Phrase onset / post-rest / obstruent-onset word boundary indicator in `[0, 1]`
      1: `word_end_flag`     - Pre-rest / cadential long-note boundary indicator in `[0, 1]`
      2: `prosodic_accent`   - Normalized melodic leap + attack prominence stress in `[0, 2]`
      3: `emotion_tension`   - Normalized phrase & note emotional intensity in `[0, 2]`
      4: `scoop_intent`      - Onset scoop / reverse prep-kick depth intent in `[0, 2]`
      5: `slur_intent`       - Legato portamento / two-stage inflected glide intent in `[0, 2]`
      6: `arch_intent`       - Overshoot flip / expressive micro-arch intent in `[-1, 1]`
      7: `vibrato_intent`    - Sustained vibrato & tail release intent in `[0, 2]`

    Anti-Leakage Bottleneck (`quantize_and_noise=True` during training):
      Applies 5-level coarse quantization (`round(x * 2.5) / 2.5`) + Gaussian perturbation (`sigma=0.30`)
      on the 6 acoustic-sensitive channels (`2..7`) to prevent OT-CFM from taking a Ground-Truth
      Identity Shortcut while preserving semantic-prosodic correlation with upstream `Neume` inputs.
      Returns `(prosody_cond, prosody_clean_target)`.
    """
    B, N, M = y_contour.shape
    device = y_contour.device
    dtype = y_contour.dtype

    # 1. Word / Phrase Boundary Flags from score & phonetic topology
    post_rest = (prev_voiced_mask <= 0.5).to(dtype)
    if cat_id is not None:
        is_obstruent = ((cat_id == 4) | (cat_id == 5)).to(dtype)
        is_breath_next = torch.zeros_like(post_rest)
        if N > 1:
            is_breath_next[:, :-1] = ((cat_id[:, 1:] == 0) | (cat_id[:, 1:] == 1)).to(dtype)
            is_breath_next[:, -1] = 1.0
    else:
        is_obstruent = torch.zeros_like(post_rest)
        is_breath_next = torch.zeros_like(post_rest)

    word_start = torch.clamp(post_rest + 0.65 * is_obstruent * (1.0 - post_rest), 0.0, 1.0)
    is_long_cadence = torch.clamp((dur_ms.to(dtype) - 320.0) / 350.0, 0.0, 1.0)
    word_end = torch.clamp(is_breath_next + 0.55 * is_long_cadence * (1.0 - is_breath_next), 0.0, 1.0)

    # 2. Physical tension, vibrato & transition targets
    t_phys = compute_note_physical_tension_torch(
        y_contour=y_contour,
        d_prev_semitones=d_prev_semitones,
        prev_voiced_mask=prev_voiced_mask,
        dur_ms=dur_ms,
    ).to(dtype)
    vib_t = compute_note_vibrato_targets_torch(y_contour=y_contour, dur_ms=dur_ms)
    trans_t = compute_note_transition_targets_torch(
        y_contour=y_contour,
        d_prev_semitones=d_prev_semitones,
        prev_voiced_mask=prev_voiced_mask,
        dur_ms=dur_ms,
    )

    leap_mag = torch.clamp(torch.abs(d_prev_semitones.to(dtype)) / 6.0, 0.0, 1.5) * (prev_voiced_mask > 0.5).to(dtype)
    prosodic_accent = torch.clamp(0.45 * leap_mag + 0.55 * t_phys, 0.0, 2.0)

    if cont_feats is not None and cont_feats.shape[-1] >= 4:
        pos_norm = torch.clamp(cont_feats[:, :, 3].to(dtype), 0.0, 1.0)
        phrase_arch = 0.25 * torch.sin(math.pi * pos_norm)
    else:
        phrase_arch = torch.zeros_like(t_phys)
    emotion_tension = torch.clamp(0.75 * t_phys + phrase_arch, 0.0, 2.0)

    scoop_amp = trans_t["tech_params"][:, :, 1].to(dtype)      # [0, 5.5]
    overshoot_amp = trans_t["tech_params"][:, :, 0].to(dtype)  # [0, 3.4]
    two_stage_lbl = trans_t["tech_labels"][:, :, 2].to(dtype)  # {0, 1}
    tail_rel = torch.abs(trans_t["tech_params"][:, :, 4].to(dtype))  # [0, 4.8]

    scoop_intent = torch.clamp(scoop_amp / 2.75, 0.0, 2.0)
    slur_intent = torch.clamp(0.75 * two_stage_lbl + 0.55 * leap_mag, 0.0, 2.0)
    arch_intent = torch.clamp((overshoot_amp / 1.8) - 0.35 * (tail_rel / 3.0), -1.0, 1.0)
    vibrato_intent = torch.clamp(
        0.85 * vib_t["vib_label"].to(dtype) + 0.22 * (vib_t["amp_gt"].to(dtype) / 3.0) + 0.25 * (tail_rel / 3.5),
        0.0,
        2.0,
    )

    prosody_clean = torch.stack(
        [
            word_start,
            word_end,
            prosodic_accent,
            emotion_tension,
            scoop_intent,
            slur_intent,
            arch_intent,
            vibrato_intent,
        ],
        dim=-1,
    )  # (B, N, 8)

    if not quantize_and_noise:
        return prosody_clean, prosody_clean

    # Opus P0 Anti-Leakage Bottleneck: 5-bucket coarse quantization + Gaussian noise on acoustic channels 2..7
    lexical_part = prosody_clean[:, :, :2]
    acoustic_part = prosody_clean[:, :, 2:]
    quantized = torch.round(acoustic_part * 2.5) / 2.5
    noisy = quantized + 0.30 * torch.randn(acoustic_part.shape, device=device, dtype=dtype)
    noisy_clamped = torch.cat(
        [
            torch.clamp(noisy[:, :, :4], 0.0, 2.0),
            torch.clamp(noisy[:, :, 4:5], -1.0, 1.0),
            torch.clamp(noisy[:, :, 5:], 0.0, 2.0),
        ],
        dim=-1,
    )
    prosody_cond = torch.cat([lexical_part, noisy_clamped], dim=-1)
    return prosody_cond, prosody_clean


class NeumeProsodyAdapter(nn.Module):
    """
    Dual-Channel `Neume (Qwen3-8B) -> Gliss` Prosodic & Semantic Conditioning Adapter:
      - Channel A (`prosody_mlp`): Encodes the 8D explicit prosody & emotion vector `p_i in R^8`
        (`[word_start, word_end, prosodic_accent, emotion_tension, scoop_intent, slur_intent, arch_intent, vibrato_intent]`).
      - Channel B (`sem_mlp` + `qwen_prefill_proj`): Encodes the 16D compact semantic residual `z_sem in R^16`
        (or projects 4096D single-pass `Qwen3-8B` prefill hidden states down to `R^16` with LayerNorm + Dropout(0.35)).
      - Autonomous Fallback Head (`score_to_prosody_head`): Predicts `(p_hat, z_sem_hat)` from `h_score`
        so `Gliss` operates seamlessly both standalone and tightly coupled with `Neume`.
    """

    def __init__(
        self,
        d_model: int,
        prosody_dim: int = 8,
        sem_dim: int = 16,
        qwen_hidden_dim: int = 4096,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.prosody_dim = prosody_dim
        self.sem_dim = sem_dim
        self.qwen_hidden_dim = qwen_hidden_dim

        self.qwen_prefill_proj = nn.Sequential(
            nn.LayerNorm(qwen_hidden_dim),
            nn.Linear(qwen_hidden_dim, sem_dim, bias=False),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.LayerNorm(sem_dim),
        )
        self.prosody_mlp = nn.Sequential(
            nn.Linear(prosody_dim, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.sem_mlp = nn.Sequential(
            nn.Linear(sem_dim, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.score_proj = nn.Linear(d_model, d_model)
        self.flow_proj = nn.Linear(d_model, d_model)
        nn.init.normal_(self.score_proj.weight, std=0.01)
        nn.init.zeros_(self.score_proj.bias)
        nn.init.normal_(self.flow_proj.weight, std=0.01)
        nn.init.zeros_(self.flow_proj.bias)

        self.score_to_prosody_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, prosody_dim + sem_dim),
        )
        nn.init.normal_(self.score_to_prosody_head[-1].weight, std=0.01)
        nn.init.zeros_(self.score_to_prosody_head[-1].bias)

    def normalize_sem_input(self, neume_sem: torch.Tensor) -> torch.Tensor:
        """Accepts either `(B, N, 16)` compact semantic residual or `(B, N, 4096)` Qwen3-8B prefill hidden states."""
        if neume_sem.shape[-1] == self.qwen_hidden_dim:
            return self.qwen_prefill_proj(neume_sem)
        if neume_sem.shape[-1] > self.sem_dim:
            return F.layer_norm(neume_sem[..., : self.sem_dim], (self.sem_dim,))
        if neume_sem.shape[-1] < self.sem_dim:
            pad = torch.zeros(
                (*neume_sem.shape[:-1], self.sem_dim - neume_sem.shape[-1]),
                device=neume_sem.device,
                dtype=neume_sem.dtype,
            )
            return torch.cat([neume_sem, pad], dim=-1)
        return neume_sem

    def predict_from_score(self, h_score: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predicts `(pred_prosody: (B, N, 8), pred_sem: (B, N, 16))` from score encoder state `h_score`."""
        raw = self.score_to_prosody_head(h_score)
        p_raw = raw[..., : self.prosody_dim]
        z_raw = raw[..., self.prosody_dim :]
        p_lex = torch.sigmoid(p_raw[..., :2])
        p_pos1 = 2.0 * torch.sigmoid(p_raw[..., 2:6])
        p_arch = torch.tanh(p_raw[..., 6:7])
        p_vib = 2.0 * torch.sigmoid(p_raw[..., 7:8])
        pred_prosody = torch.cat([p_lex, p_pos1, p_arch, p_vib], dim=-1)
        pred_sem = torch.tanh(z_raw)
        return pred_prosody, pred_sem

    def _combine_channels(
        self,
        neume_prosody: Optional[torch.Tensor] = None,
        neume_sem: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        h_total: Optional[torch.Tensor] = None
        if neume_prosody is not None:
            h_total = self.prosody_mlp(neume_prosody)
        if neume_sem is not None:
            sem_16 = self.normalize_sem_input(neume_sem)
            h_sem = self.sem_mlp(sem_16)
            h_total = h_sem if h_total is None else (h_total + 0.5 * h_sem)
        return h_total

    def forward_score(
        self,
        neume_prosody: Optional[torch.Tensor] = None,
        neume_sem: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        h = self._combine_channels(neume_prosody, neume_sem)
        return self.score_proj(h) if h is not None else None

    def forward_flow(
        self,
        neume_prosody: Optional[torch.Tensor] = None,
        neume_sem: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        h = self._combine_channels(neume_prosody, neume_sem)
        return self.flow_proj(h) if h is not None else None


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019 / LLaMA-3 style)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class SwiGLUFeedForward(nn.Module):
    """SwiGLU Gated Feed-Forward Network (`SiLU(W_gate x) * W_up x -> W_down`)."""

    def __init__(self, d_model: int, ffn_mult: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        # Keep parameter count comparable to standard 4x FFN via 2/3 scaling rounded to multiple of 32
        hidden = max(64, int((d_model * ffn_mult * 2) // 3))
        hidden = ((hidden + 31) // 32) * 32
        self.w_gate_up = nn.Linear(d_model, hidden * 2)
        self.drop1 = nn.Dropout(dropout)
        self.w_down = nn.Linear(hidden, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        h = F.silu(gate) * up
        h = self.drop1(h)
        return self.drop2(self.w_down(h))


class MusicalRoPERelativeAttention(nn.Module):
    """
    [Gliss v3 From-Scratch · Native Musical 2D-RoPE + Relative Pitch-Interval Self-Attention]:
    Combines:
      1. QK-Norm (`RMSNorm` on per-head Q and K) to prevent logit explosion on wide interval leaps & CFG;
      2. 2D Musical Rotary Position Embedding (RoPE) encoding note sequence index `i` (first half of head dim)
         and normalized pitch height `midi / 12.0` (second half of head dim);
      3. Relative Pitch-Interval Attention Bias `Delta_MIDI(i, j) = clamp(midi_i - midi_j, -24, +24)`
         with an explicit isolated `REST/PAD` bucket (`bucket = 0` whenever `midi_i <= 0` or `midi_j <= 0`)
         so `REST` tokens (`midi = 0`) never create fake -60 semitone intervals;
      4. Relative Note-Distance Bias `Delta_pos(i, j) = clamp(i - j, -16, +16)`.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # QK-Norm on per-head dimension via RMSNorm
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)

        # Bucket 0: REST/PAD pair; Buckets 1..49: Delta_MIDI in [-24, +24] shifted by +25
        self.rel_pitch_bias = nn.Embedding(50, n_heads)
        # Relative note distance Delta_pos in [-16, +16] shifted by +16 -> 0..32
        self.rel_pos_bias = nn.Embedding(33, n_heads)

        self.attn_drop = nn.Dropout(dropout)

        nn.init.normal_(self.rel_pitch_bias.weight, std=0.02)
        nn.init.normal_(self.rel_pos_bias.weight, std=0.02)

    @staticmethod
    def _apply_rotary_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Applies rotary embedding to the last dimension of `x: (B, H, N, D_part)`."""
        d_half = x.shape[-1] // 2
        x1 = x[..., :d_half]
        x2 = x[..., d_half : 2 * d_half]
        rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        if x.shape[-1] > 2 * d_half:
            rot = torch.cat([rot, x[..., 2 * d_half :]], dim=-1)
        return rot

    def _apply_2d_musical_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        midi: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Applies 2D Musical RoPE to `q, k: (B, H, N, d_head)`:
          - First half of `d_head`: rotated by note sequence position `pos_i = 0 .. N-1`
          - Second half of `d_head`: rotated by continuous octave/semitone coordinate `midi / 12.0`
        """
        B, H, N, Dh = q.shape
        d_part = (Dh // 2) // 2 * 2  # ensure even split
        if d_part < 4:
            return q, k

        device = q.device
        dtype = q.dtype
        quarter = d_part // 2

        inv_freq = torch.exp(
            -math.log(10000.0) * torch.arange(0, quarter, dtype=torch.float32, device=device) / max(1, quarter)
        )
        # 1. Sequence index RoPE (1, 1, N, quarter)
        pos = torch.arange(N, dtype=torch.float32, device=device).view(1, 1, N, 1)
        ang_pos = pos * inv_freq.view(1, 1, 1, quarter)
        cos_pos = torch.cos(ang_pos).to(dtype)
        sin_pos = torch.sin(ang_pos).to(dtype)

        q_pos = self._apply_rotary_half(q[..., :d_part], cos_pos, sin_pos)
        k_pos = self._apply_rotary_half(k[..., :d_part], cos_pos, sin_pos)

        # 2. Pitch coordinate RoPE (B, 1, N, quarter)
        if midi is not None:
            voiced = (midi > 0).float()
            midi_coord = (midi.float() * voiced / 12.0).view(B, 1, N, 1)
            ang_pitch = midi_coord * (inv_freq.view(1, 1, 1, quarter) * 6.0)
            cos_p = torch.cos(ang_pitch).to(dtype)
            sin_p = torch.sin(ang_pitch).to(dtype)
            q_pitch = self._apply_rotary_half(q[..., d_part : 2 * d_part], cos_p, sin_p)
            k_pitch = self._apply_rotary_half(k[..., d_part : 2 * d_part], cos_p, sin_p)
        else:
            q_pitch = q[..., d_part : 2 * d_part]
            k_pitch = k[..., d_part : 2 * d_part]

        if Dh > 2 * d_part:
            q_out = torch.cat([q_pos, q_pitch, q[..., 2 * d_part :]], dim=-1)
            k_out = torch.cat([k_pos, k_pitch, k[..., 2 * d_part :]], dim=-1)
        else:
            q_out = torch.cat([q_pos, q_pitch], dim=-1)
            k_out = torch.cat([k_pos, k_pitch], dim=-1)
        return q_out, k_out

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        midi: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: `(B, N, D)`
            valid_mask: `(B, N)` boolean (`True` = valid token)
            midi: `(B, N)` integer MIDI pitch (`0` = REST/PAD)
        """
        B, N, D = x.shape
        H = self.n_heads
        Dh = self.d_head

        q = self.q_norm(self.q_proj(x).view(B, N, H, Dh).transpose(1, 2))  # (B, H, N, Dh)
        k = self.k_norm(self.k_proj(x).view(B, N, H, Dh).transpose(1, 2))  # (B, H, N, Dh)
        v = self.v_proj(x).view(B, N, H, Dh).transpose(1, 2)              # (B, H, N, Dh)

        q, k = self._apply_2d_musical_rope(q, k, midi=midi)

        scale = 1.0 / math.sqrt(Dh)
        logits = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, N, N)

        # Relative note-distance bias: (N, N) -> (1, H, N, N)
        idx = torch.arange(N, device=x.device)
        rel_pos = torch.clamp(idx.unsqueeze(1) - idx.unsqueeze(0), -16, 16) + 16
        pos_bias = self.rel_pos_bias(rel_pos).permute(2, 0, 1).unsqueeze(0)  # (1, H, N, N)
        logits = logits + pos_bias

        # Relative pitch-interval bias with isolated REST/PAD bucket (bucket 0)
        if midi is not None:
            both_voiced = (midi.unsqueeze(2) > 0) & (midi.unsqueeze(1) > 0)  # (B, N, N)
            delta_midi = torch.clamp(midi.unsqueeze(2) - midi.unsqueeze(1), -24, 24) + 25
            pitch_bucket = torch.where(both_voiced, delta_midi, torch.zeros_like(delta_midi)).long()
            pitch_bias = self.rel_pitch_bias(pitch_bucket).permute(0, 3, 1, 2)  # (B, H, N, N)
            logits = logits + pitch_bias

        if valid_mask is not None:
            key_mask = (~valid_mask).view(B, 1, 1, N)
            logits = logits.masked_fill(key_mask, -1e4)

        attn = F.softmax(logits, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        return self.out_proj(out)


class ConformerConvModule(nn.Module):
    """Depthwise Separable 1D Convolution module capturing 3~7 note local legato/glissando physics."""

    def __init__(self, d_model: int, kernel_size: int = 7, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw_in = nn.Linear(d_model, d_model * 2)
        self.dw_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.act = nn.SiLU()
        self.pw_out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """`x`: `(B, N, D)`, `mask`: `(B, N)` boolean (`True` = valid note)."""
        h = self.norm(x)
        u, v = self.pw_in(h).chunk(2, dim=-1)
        h = u * torch.sigmoid(v)  # GLU gating
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(h.dtype)
        h = h.transpose(1, 2)
        h = self.dw_conv(h)
        h = h.transpose(1, 2)
        h = self.act(h)
        h = self.drop(self.pw_out(h))
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(h.dtype)
        return x + h


class ConformerBlock(nn.Module):
    """Macaron-style Bidirectional Conformer Block."""

    def __init__(self, d_model: int, n_heads: int, conv_kernel: int = 7, ffn_mult: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.ffn1_norm = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )

        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)

        self.conv_mod = ConformerConvModule(d_model, kernel_size=conv_kernel, dropout=dropout)

        self.ffn2_norm = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        midi: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: `(B, N, D)`
            valid_mask: `(B, N)` boolean tensor where `True` = valid token, `False` = padding.
            midi: `(B, N)` optional integer MIDI tensor.
        """
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))

        h = self.attn_norm(x)
        key_padding_mask = (~valid_mask) if valid_mask is not None else None
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.attn_drop(attn_out)

        x = self.conv_mod(x, valid_mask)
        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        x = self.final_norm(x)
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        return x


class AdaLNFlowBlock(nn.Module):
    """
    Flow-Matching Conformer Block modulated by flow time `t` and score context `H_score`
    via Adaptive LayerNorm-Zero (AdaLN-Zero).
    """

    def __init__(self, d_model: int, n_heads: int, conv_kernel: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.conv_mod = ConformerConvModule(d_model, kernel_size=conv_kernel, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        # AdaLN modulation producing (shift1, scale1, gate1, shift2, scale2, gate2)
        self.ada_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, d_model * 6),
        )
        nn.init.zeros_(self.ada_mod[-1].weight)
        nn.init.zeros_(self.ada_mod[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        midi: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: `(B, N, D)` noisy pitch latent sequence
            cond: `(B, N, D)` combined score context + flow time embedding
            valid_mask: `(B, N)` boolean (`True` = valid note)
            midi: `(B, N)` optional integer MIDI pitch
        """
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_mod(cond).chunk(6, dim=-1)

        h1 = self.norm1(x) * (1.0 + scale1) + shift1
        key_padding_mask = (~valid_mask) if valid_mask is not None else None
        attn_out, _ = self.attn(h1, h1, h1, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + gate1 * attn_out

        x = self.conv_mod(x, valid_mask)

        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        x = x + gate2 * self.ffn(h2)
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        return x


class IntraNoteCurveEncoder(nn.Module):
    """Encodes a note's 64-point pitch contour `(B, N, 64)` into a `d_model` representation."""

    def __init__(self, d_model: int, grid_points: int = GRID_POINTS) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),  # 64 -> 32
            nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=5, stride=2, padding=2),  # 32 -> 16
            nn.SiLU(),
            nn.Flatten(start_dim=1),
            nn.Linear(64 * (grid_points // 4), d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, y_grid: torch.Tensor) -> torch.Tensor:
        """`y_grid`: `(B, N, 64)` in 0.1 semitone units (normalized by /25.0 inside)."""
        B, N, M = y_grid.shape
        flat = (y_grid / 25.0).reshape(B * N, 1, M)
        out = self.net(flat)
        return out.reshape(B, N, -1)


class GlissModel(nn.Module):
    """
    Full `Gliss` (`gliss-v0.1+conformer30m`) Model supporting:
    - Stage B1 Self-Supervised Masked Pitch Envelope Modeling (`forward_ssl_mpem`)
    - Stage B2 Conditional Flow Matching + Differentiable Mode2 Spline Training (`forward_cfm_spline`)
    - Fast 6-Step ODE + CFG Expressive Inference (`sample_pitch_and_anchors`)
    """

    def __init__(self, cfg: Optional[GlissConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or GlissConfig()
        D = self.cfg.d_model

        # 1. Score & Phonetic Embeddings
        self.midi_emb = nn.Embedding(130, D)
        self.d_prev_emb = nn.Embedding(80, D)
        self.d_next_emb = nn.Embedding(80, D)
        self.cat_emb = nn.Embedding(8, D)
        self.lang_emb = nn.Embedding(12, D)
        self.corpus_emb = nn.Embedding(6, D)
        self.tech_emb = nn.Embedding(12, D)

        # Continuous feature projection: [log(dur_ms/250), c_dur_ratio, bpm/120, rel_pos]
        self.cont_proj = nn.Sequential(
            nn.Linear(4, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.in_norm = nn.LayerNorm(D)
        self.in_drop = nn.Dropout(self.cfg.dropout)

        # 2. 8-Layer Bidirectional Conformer Score Encoder
        self.encoder_layers = nn.ModuleList([
            ConformerBlock(
                d_model=D,
                n_heads=self.cfg.n_heads,
                conv_kernel=self.cfg.conv_kernel,
                ffn_mult=self.cfg.ffn_mult,
                dropout=self.cfg.dropout,
            )
            for _ in range(self.cfg.n_encoder_layers)
        ])

        # 3. Stage B1: Masked Pitch Envelope Modeling (MPEM) Components
        self.curve_enc = IntraNoteCurveEncoder(D, self.cfg.grid_points)
        self.mask_pitch_token = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.ssl_Context_blocks = nn.ModuleList([
            ConformerBlock(D, self.cfg.n_heads, conv_kernel=5, ffn_mult=2, dropout=self.cfg.dropout)
            for _ in range(2)
        ])
        self.ssl_out_head = nn.Sequential(
            nn.Linear(D, D),
            nn.SiLU(),
            nn.Linear(D, self.cfg.grid_points),
        )

        # 4. Stage B2: Optimal-Transport Conditional Flow Matching (OT-CFM) Decoder + Native Tension Conditioning
        self.time_emb = SinusoidalTimeEmbedding(D)
        self.tension_emb = SinusoidalNoteTensionEmbedding(D)
        self.noisy_curve_proj = nn.Sequential(
            nn.Linear(self.cfg.grid_points, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.flow_blocks = nn.ModuleList([
            AdaLNFlowBlock(D, self.cfg.n_heads, conv_kernel=5, dropout=self.cfg.dropout)
            for _ in range(self.cfg.n_flow_layers)
        ])
        self.flow_vel_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.SiLU(),
            nn.Linear(D, self.cfg.grid_points),
        )

        # 5. Stage B2: Differentiable OpenUtau Mode2 Cosine-Spline Head (`K = 6` segments)
        K = self.cfg.num_spline_segments
        self.spline_head = nn.Sequential(
            nn.Linear(D * 2, D),
            nn.SiLU(),
            nn.Linear(D, 2 + K + (K - 1)),  # pbs_x (1), start_y_res (1), pbw (K), pby (K-1)
        )
        self.spline_renderer = DifferentiableMode2SplineRenderer(
            num_segments=K,
            grid_points=self.cfg.grid_points,
        )

        # 6. Direction 2: Phrase-Level Auto-Tension Curve Predictor Head (`TensionPredictorHead`)
        self.tension_pred_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )
        nn.init.normal_(self.tension_pred_head[-1].weight, std=0.01)
        nn.init.zeros_(self.tension_pred_head[-1].bias)

        # 7. Learned Neural Vibrato Decision & Envelope Head (`VibratoDecisionHead`)
        #    Predicts per-note `(vib_logit, onset_raw, rate_raw, amp_raw)` purely from `h_score`
        self.vibrato_pred_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 4),
        )
        nn.init.normal_(self.vibrato_pred_head[-1].weight, std=0.01)
        nn.init.zeros_(self.vibrato_pred_head[-1].bias)
        with torch.no_grad():
            # Initialize prior vibrato log-odds to -0.85
            self.vibrato_pred_head[-1].bias[0] = -0.85

        self.vib_cond_proj = nn.Linear(4, D)
        nn.init.normal_(self.vib_cond_proj.weight, std=0.01)
        nn.init.zeros_(self.vib_cond_proj.bias)

        # 8. Learned Neural Vocal Transition & Glissando Technique Head (`TransitionTechniqueHead`)
        #    Autonomously predicts 5 transition technique probabilities & 5 kinematic parameters from `h_score`:
        #    [overshoot_flip, prep_scoop, two_stage_step, micro_arch, tail_release]
        self.transition_tech_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 10),
        )
        nn.init.normal_(self.transition_tech_head[-1].weight, std=0.01)
        nn.init.zeros_(self.transition_tech_head[-1].bias)
        self.transition_cond_proj = nn.Linear(10, D)
        nn.init.normal_(self.transition_cond_proj.weight, std=0.01)
        nn.init.zeros_(self.transition_cond_proj.bias)

        # 9. Dual-Channel Neume (Qwen3-8B) Prosodic, Emotional & Semantic Adapter (`NeumeProsodyAdapter`)
        self.neume_adapter = NeumeProsodyAdapter(
            d_model=D,
            prosody_dim=self.cfg.neume_prosody_dim,
            sem_dim=self.cfg.neume_sem_dim,
        )

    def resolve_corpus_embedding(
        self,
        corpus_id: torch.Tensor,
        corpus_weights: Optional[Union[Dict[str, float], Tuple[float, ...], torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Computes either discrete corpus embedding `self.corpus_emb(corpus_id)` (`(B, N, D)`)
        or a continuous convex barycenter combination over `[gtsinger, opencpop, claudia_gold, sv_teacher, ace_teacher]`
        when `corpus_weights` is provided (`sum_k alpha_k * e_k`), enabling < 0.5s inference-time ratio sweeps.
        """
        if corpus_weights is None:
            return self.corpus_emb(torch.clamp(corpus_id, 0, 5))

        B, N = corpus_id.shape
        device = corpus_id.device
        dtype = self.corpus_emb.weight.dtype
        if isinstance(corpus_weights, dict):
            w_list = [
                float(corpus_weights.get("gtsinger", corpus_weights.get("human_gts", 0.0))),
                float(corpus_weights.get("opencpop", corpus_weights.get("human", 0.0))),
                float(corpus_weights.get("claudia_gold", corpus_weights.get("claudia", 0.0))),
                float(corpus_weights.get("sv_teacher", corpus_weights.get("sv", 0.0))),
                float(corpus_weights.get("ace_teacher", corpus_weights.get("ace", 0.0))),
            ]
            w_t = torch.tensor(w_list, device=device, dtype=dtype)
        elif isinstance(corpus_weights, (tuple, list)):
            w_list = list(corpus_weights) + [0.0] * max(0, 5 - len(corpus_weights))
            w_t = torch.tensor(w_list[:5], device=device, dtype=dtype)
        else:
            w_t = corpus_weights.to(device=device, dtype=dtype)

        if w_t.dim() == 1:
            w_t = w_t[:5]
            w_sum = torch.clamp(w_t.sum(), min=1e-6)
            w_norm = (w_t / w_sum).view(1, 1, 5)
        elif w_t.dim() == 2:
            w_t = w_t[:, :5]
            w_sum = torch.clamp(w_t.sum(dim=-1, keepdim=True), min=1e-6)
            w_norm = (w_t / w_sum).unsqueeze(1)  # (B, 1, 5)
        else:
            w_t = w_t[..., :5]
            w_sum = torch.clamp(w_t.sum(dim=-1, keepdim=True), min=1e-6)
            w_norm = w_t / w_sum  # (B, N, 5)

        basis = self.corpus_emb.weight[:5]  # (5, D)
        emb = torch.matmul(w_norm, basis)   # (B or 1, N or 1, D)
        return emb.expand(B, N, -1)

    def predict_note_transition_tech(
        self,
        h_score: torch.Tensor,
        tension: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        [Model-Driven Neural Transition & Glissando Technique Decision Head]:
        Predicts per-note vocal transition technique activation probabilities and kinematic parameters
        directly from the Bidirectional Conformer's contextual representation `h_score: (B, N, D)`.
        Contains ZERO hardcoded `if/else` score rules.
        """
        raw = self.transition_tech_head(h_score)  # (B, N, 10)
        tech_logits = raw[:, :, :5]
        tech_probs = torch.sigmoid(tech_logits)

        tau_scale = torch.clamp(tension, 0.1, 3.0) if tension is not None else torch.ones_like(tech_logits[:, :, 0])
        tau_boost = tau_scale ** 0.75

        overshoot_amp = torch.clamp(F.softplus(raw[:, :, 5] + 1.15) * 4.4 * tau_boost, 0.0, 12.0)
        prep_scoop_amp = torch.clamp(F.softplus(raw[:, :, 6] + 1.15) * 4.8 * tau_boost, 0.0, 13.5)
        inflect_pos = 0.22 + 0.10 * torch.tanh(raw[:, :, 7])
        arch_amp = 4.6 * torch.tanh(raw[:, :, 8]) * tau_boost
        tail_release = 9.5 * torch.tanh(raw[:, :, 9]) * tau_boost

        tech_params = torch.stack(
            [overshoot_amp, prep_scoop_amp, inflect_pos, arch_amp, tail_release],
            dim=-1,
        )
        cond_vec = torch.cat(
            [
                tech_probs,
                torch.stack(
                    [
                        overshoot_amp / 8.0,
                        prep_scoop_amp / 8.0,
                        (inflect_pos - 0.22) * 5.0,
                        arch_amp / 4.0,
                        tail_release / 7.0,
                    ],
                    dim=-1,
                ),
            ],
            dim=-1,
        )
        trans_emb = self.transition_cond_proj(cond_vec)
        return {
            "tech_logits": tech_logits,
            "tech_probs": tech_probs,
            "tech_params": tech_params,
            "overshoot_amp": overshoot_amp,
            "prep_scoop_amp": prep_scoop_amp,
            "inflect_pos": inflect_pos,
            "arch_amp": arch_amp,
            "tail_release": tail_release,
            "trans_emb": trans_emb,
        }

    def predict_note_vibrato(
        self,
        h_score: torch.Tensor,
        tension: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        [Model-Driven Neural Vibrato Decision & Parameter Head]:
        Predicts whether each note should vibrate (`vib_prob`) and its continuous vibrato envelope
        (`onset_ratio`, `rate_hz`, `amp`) directly from the Bidirectional Conformer's `h_score: (B, N, D)`.
        Contains ZERO hardcoded duration or phrase-end rules.
        """
        raw = self.vibrato_pred_head(h_score)  # (B, N, 4)
        vib_logit = raw[:, :, 0]
        vib_prob = torch.sigmoid(vib_logit)
        onset_ratio = 0.54 + 0.18 * torch.tanh(raw[:, :, 1])
        rate_hz = 5.65 + 1.15 * torch.tanh(raw[:, :, 2])

        tau_scale = torch.clamp(tension, 0.1, 3.0) if tension is not None else torch.ones_like(vib_logit)
        amp = torch.clamp(F.softplus(raw[:, :, 3] + 1.2) * 3.6 * (tau_scale ** 0.80), 0.0, 20.0)

        cond_vec = torch.stack(
            [vib_prob, (onset_ratio - 0.54) * 4.0, (rate_hz - 5.65) / 1.5, amp / 10.0],
            dim=-1,
        )
        vib_emb = self.vib_cond_proj(cond_vec)
        return {
            "vib_logit": vib_logit,
            "vib_prob": vib_prob,
            "onset_ratio": onset_ratio,
            "rate_hz": rate_hz,
            "amp": amp,
            "vib_emb": vib_emb,
        }

    def predict_auto_tension_curve(
        self,
        h_score: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        [Direction 2 · Phrase-Level Auto-Tension Curve Predictor]:
        Predicts per-note dynamic tension `T_hat: (B, N)` in `[0.40, 1.85]` from musical phrase topology
        (relative pitch height above phrase mean, interval leap magnitude, note duration, phrase arch)
        plus the learned contextual residual from `self.tension_pred_head(h_score)`.
        """
        midi = batch["midi"].float()                            # (B, N)
        dur_ms = batch["dur_ms"].float()                        # (B, N)
        d_prev = batch["d_prev_semitones"].float()              # (B, N)
        cat_id = batch["cat_id"]                                # (B, N)
        valid_mask = batch["valid_mask"]                        # (B, N)
        voiced_mask = batch.get("voiced_mask", (cat_id != 0) & (cat_id != 6) & valid_mask).float()

        # 1. Pitch height relative to phrase mean voiced MIDI (high chorus notes -> higher tension)
        v_sum = torch.clamp(voiced_mask.sum(dim=-1, keepdim=True), min=1.0)
        mean_midi = (midi * voiced_mask).sum(dim=-1, keepdim=True) / v_sum
        rel_pitch = torch.clamp((midi - mean_midi) / 5.5, -0.8, 1.1)

        # 2. Interval jump excitement (large leaps >= 4 semitones trigger higher expressive tension)
        leap_boost = torch.clamp(torch.abs(d_prev) / 7.5, 0.0, 0.65) * batch["prev_voiced_mask"].float()

        # 3. Sustained note duration weight (long climax notes carry richer vibrato/tension)
        dur_boost = torch.clamp(torch.log(torch.clamp(dur_ms, min=50.0) / 260.0) * 0.25, -0.22, 0.38)

        # 4. Phrase arch envelope (builds toward phrase peak at 60%~75% of window)
        pos_norm = batch["cont_feats"][:, :, 3]
        arch_boost = 0.14 * torch.sin(math.pi * torch.clamp(pos_norm, 0.0, 1.0))

        # 5. Learned neural contextual prediction from Conformer score representation
        learned_delta = 0.45 * torch.tanh(self.tension_pred_head(h_score).squeeze(-1))

        t_curve = 0.92 + 0.30 * rel_pitch + 0.28 * leap_boost + dur_boost + arch_boost + learned_delta
        t_curve = torch.clamp(t_curve, 0.42, 1.85)
        return t_curve * voiced_mask + 1.0 * (1.0 - voiced_mask)

    def encode_score(
        self,
        midi: torch.Tensor,
        d_prev_idx: torch.Tensor,
        d_next_idx: torch.Tensor,
        cat_id: torch.Tensor,
        lang_id: torch.Tensor,
        corpus_id: torch.Tensor,
        tech_id: torch.Tensor,
        cont_feats: torch.Tensor,
        valid_mask: torch.Tensor,
        tension: Optional[torch.Tensor] = None,
        corpus_weights: Optional[Union[Dict[str, float], Tuple[float, ...], torch.Tensor]] = None,
        neume_prosody: Optional[torch.Tensor] = None,
        neume_sem: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encodes symbolic note, phonetic, continuous corpus barycenter & Neume prosodic features into `H_score: (B, N, D)`."""
        h = (
            self.midi_emb(torch.clamp(midi, 0, 129))
            + self.d_prev_emb(torch.clamp(d_prev_idx, 0, 79))
            + self.d_next_emb(torch.clamp(d_next_idx, 0, 79))
            + self.cat_emb(torch.clamp(cat_id, 0, 7))
            + self.lang_emb(torch.clamp(lang_id, 0, 11))
            + self.resolve_corpus_embedding(corpus_id, corpus_weights=corpus_weights)
            + self.tech_emb(torch.clamp(tech_id, 0, 11))
            + self.cont_proj(cont_feats)
        )
        if tension is not None:
            h = h + self.tension_emb.forward_score(tension)
        neume_score_emb = self.neume_adapter.forward_score(neume_prosody=neume_prosody, neume_sem=neume_sem)
        if neume_score_emb is not None:
            h = h + neume_score_emb
        h = self.in_drop(self.in_norm(h))
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).to(h.dtype)
        for blk in self.encoder_layers:
            h = blk(h, valid_mask, midi=midi)
        return h

    @staticmethod
    def _sample_smooth_prior_noise(
        shape: Tuple[int, int, int],
        device: torch.device,
        dtype: torch.dtype,
        scale: float = 0.28,
    ) -> torch.Tensor:
        """
        Samples temporally-correlated Gaussian curve noise `y_0` (`(B, N, M)`) with Zero-Mean Prior
        Projection on the vowel nucleus (`18..50`) so OT-CFM flow paths `y_t = (1 - t) y_0 + t y_1`
        inject pure shape diversity without adding random per-note DC pitch-center drift.
        """
        B, N, M = shape
        raw = torch.randn((B * N, 1, M), device=device, dtype=dtype)
        smooth = F.avg_pool1d(F.pad(raw, (2, 2), mode="replicate"), kernel_size=5, stride=1)
        out = (smooth.reshape(B, N, M) * 2.236068) * float(scale)
        out = out - out[:, :, 18:50].mean(dim=-1, keepdim=True)
        return out

    @staticmethod
    def _compute_floor_offset(
        x: torch.Tensor,
        start_idx: int = 8,
        end_idx: int = 56,
    ) -> torch.Tensor:
        """
        Same-side floor-anchored offset estimator on wide span `[start_idx:end_idx]` (Opus P1-1 / P1-3):
          - Returns `0.0` for any convex arch (`0 -> +30c -> 0`, `q10 <= 0 <= q90`) or straddling scoop+crest;
          - Returns the non-zero plateau base ONLY when the entire `[8:56]` contour stays strictly on one side of `0`.
        """
        seg = x[..., start_idx:end_idx].float()
        q10 = torch.quantile(seg, 0.10, dim=-1, keepdim=True).to(dtype=x.dtype)
        q90 = torch.quantile(seg, 0.90, dim=-1, keepdim=True).to(dtype=x.dtype)
        zeros = torch.zeros_like(q10)
        return torch.where(q10 > 0.0, q10, torch.where(q90 < 0.0, q90, zeros))

    @staticmethod
    def _combine_cfg_mean_orthogonal(
        v_c: torch.Tensor,
        v_u: torch.Tensor,
        eff_cfg: float,
        cfg_mode: str = "floor_orthogonal",
        cfg_dc: float = 1.0,
    ) -> torch.Tensor:
        """
        Floor-Orthogonal / Mean-Orthogonal Classifier-Free Guidance (Opus P1-2):
        - `floor_orthogonal` (default): separates whole-note flat DC shift `dv_dc = floor_offset(dv[8:56])`
          from expressive arch/inflection `dv_shape = dv - dv_dc`. Genuine SV convex arches (`dv_dc == 0`)
          receive full guidance without depressing note flanks, while flat DC shifts are held at `cfg_dc` (`1.0`).
        - `mean_orthogonal`: legacy `[18:50]` mean separation.
        - `standard`: standard CFG `v_u + eff_cfg * (v_c - v_u)`.
        """
        dv = v_c - v_u
        if cfg_mode == "standard":
            return v_u + eff_cfg * dv
        if cfg_mode == "mean_orthogonal":
            dv_dc = dv[:, :, 18:50].mean(dim=-1, keepdim=True)
        else:
            dv_dc = GlissModel._compute_floor_offset(dv, 8, 56)
        dv_shape = dv - dv_dc
        return v_c + (eff_cfg - 1.0) * dv_shape + (cfg_dc - 1.0) * dv_dc

    def predict_spline_params(
        self,
        h_score: torch.Tensor,
        y_contour: torch.Tensor,
        d_prev_semitones: torch.Tensor,
        prev_voiced_mask: torch.Tensor,
        dur_ms: torch.Tensor,
        tension: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        [Unconstrained Differentiable Mode2 Spline Head]:
        Directly predicts OpenUtau Mode2 control knots `(pbs_x, start_y, pbw[K], pby[K-1])`
        from `[h_score, h_curve]` via `self.spline_head` with ZERO hardcoded expert formulas,
        ZERO forced flat knots (`y_2=0`), and ZERO rule-based interval overrides.
        """
        h_curve = self.curve_enc(y_contour)
        raw = self.spline_head(torch.cat([h_score, h_curve], dim=-1))  # (B, N, 2 + K + K - 1)
        K = self.cfg.num_spline_segments

        pbs_x = -38.0 + 10.0 * torch.tanh(raw[:, :, 0])
        ref_prev_y = -10.0 * d_prev_semitones.float()
        tau_scale = (torch.clamp(tension, 0.1, 3.0) if tension is not None else torch.ones_like(pbs_x)).unsqueeze(-1)

        onset_y = 20.0 * torch.tanh(raw[:, :, 1]) * (tau_scale.squeeze(-1) ** 0.70)
        start_y = torch.where(prev_voiced_mask > 0.5, ref_prev_y, onset_y)

        # Unconstrained positive segment widths spanning the note's active window [pbs_x, dur_ms - 36ms]
        total_span = torch.clamp(dur_ms.float() - pbs_x - 36.0, min=54.0)
        w_props = F.softmax(raw[:, :, 2 : 2 + K], dim=-1)
        pbw = torch.clamp(w_props * total_span.unsqueeze(-1), min=8.0)

        # Cumulative interior knot timestamps t_knots: (B, N, K - 1)
        t_knots = pbs_x.unsqueeze(-1) + torch.cumsum(pbw, dim=-1)[:, :, :-1]
        r_knots = torch.clamp((t_knots - (-45.0)) / 89.0, 0.0, 1.0)
        y_base_knots = (
            (ref_prev_y * (prev_voiced_mask > 0.5).float()).unsqueeze(-1)
            * (1.0 - (0.5 - 0.5 * torch.cos(math.pi * r_knots)))
        )

        # Unconstrained neural knot pitch heights learned end-to-end from data
        pby_res = raw[:, :, 2 + K : 2 + 2 * K - 1] * 14.0 * (0.70 + 0.30 * tau_scale)
        pby = y_base_knots + pby_res

        y_spline = self.spline_renderer(pbs_x, start_y, pbw, pby, dur_ms)
        return pbs_x, start_y, pbw, pby, y_spline

    # ==========================================================================
    # Stage B1: Self-Supervised Masked Pitch Envelope Modeling (MPEM)
    # ==========================================================================
    def forward_ssl_mpem(
        self,
        batch: Dict[str, torch.Tensor],
        mask_ratio: float = 0.45,
    ) -> Dict[str, torch.Tensor]:
        """
        Masks `mask_ratio` (45%) of voiced notes' pitch contours and trains the encoder
        to reconstruct the masked contours + their first-order velocity from context.
        """
        valid_mask = batch["valid_mask"]       # (B, N) bool
        voiced_mask = batch["voiced_mask"]     # (B, N) bool (non-rest, non-breath)
        y_gt = batch["y_contour"]              # (B, N, 64) in 0.1 semitones

        h_score = self.encode_score(
            midi=batch["midi"],
            d_prev_idx=batch["d_prev_idx"],
            d_next_idx=batch["d_next_idx"],
            cat_id=batch["cat_id"],
            lang_id=batch["lang_id"],
            corpus_id=batch["corpus_id"],
            tech_id=batch["tech_id"],
            cont_feats=batch["cont_feats"],
            valid_mask=valid_mask,
        )

        h_pitch = self.curve_enc(y_gt)  # (B, N, D)

        # Randomly mask 45% of voiced notes
        rand_p = torch.rand(valid_mask.shape, device=valid_mask.device)
        ssl_mask = voiced_mask & (rand_p < mask_ratio)
        if not torch.any(ssl_mask):
            ssl_mask = voiced_mask

        mask_tok = self.mask_pitch_token.expand_as(h_pitch)
        h_in = h_score + torch.where(ssl_mask.unsqueeze(-1), mask_tok, h_pitch)

        for blk in self.ssl_Context_blocks:
            h_in = blk(h_in, valid_mask, midi=batch["midi"])

        y_pred = self.ssl_out_head(h_in) * 25.0  # (B, N, 64) in 0.1 semitones

        m_exp = ssl_mask.float().unsqueeze(-1)
        denom = torch.clamp(m_exp.sum() * self.cfg.grid_points, min=1.0)

        loss_val = (F.smooth_l1_loss(y_pred, y_gt, reduction="none", beta=2.0) * m_exp).sum() / denom
        dy_pred = y_pred[:, :, 1:] - y_pred[:, :, :-1]
        dy_gt = y_gt[:, :, 1:] - y_gt[:, :, :-1]
        loss_vel = (torch.abs(dy_pred - dy_gt) * m_exp).sum() / denom

        total_loss = loss_val + 1.5 * loss_vel
        return {
            "loss": total_loss,
            "loss_val": loss_val.detach(),
            "loss_vel": loss_vel.detach(),
        }

    # ==========================================================================
    # Stage B2: Pure End-to-End OT-CFM + Differentiable OpenUtau Mode2 Spline Loss
    # ==========================================================================
    def forward_flow_velocity(
        self,
        y_t: torch.Tensor,
        t: torch.Tensor,
        h_score: torch.Tensor,
        valid_mask: torch.Tensor,
        tension: Optional[torch.Tensor] = None,
        vib_emb: Optional[torch.Tensor] = None,
        trans_emb: Optional[torch.Tensor] = None,
        neume_flow_emb: Optional[torch.Tensor] = None,
        midi: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predicts the OT-CFM velocity vector field `v_theta(y_t, t | H_score, tension, vib_emb, trans_emb, neume_flow_emb)` in scaled units."""
        h_y = self.noisy_curve_proj(y_t)
        t_emb = self.time_emb(t).unsqueeze(1)  # (B, 1, D)
        cond = h_score + t_emb
        if tension is not None:
            cond = cond + self.tension_emb.forward_flow(tension)
        if vib_emb is not None:
            cond = cond + vib_emb
        if trans_emb is not None:
            cond = cond + trans_emb
        if neume_flow_emb is not None:
            cond = cond + neume_flow_emb
        h = h_y + h_score
        for blk in self.flow_blocks:
            h = blk(h, cond, valid_mask, midi=midi)
        return self.flow_vel_head(h)

    @staticmethod
    def _build_phase_barycenter_mask(
        M: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Constructs a smooth cosine intra-note phase gate `g_core(tau) in [0, 1]` of shape `(1, 1, M)`:
          - In the vowel nucleus `16..48`, `g_core` smoothly rises to `0.80` (favoring Studio Intonation Experts `SV/ACE`);
          - In the onset/release transition zones `0..14` and `50..64`, `g_core` drops to `0.15` (favoring `Claudia/Human` Expressive Experts).
        """
        idx = torch.arange(M, device=device, dtype=dtype)
        rise = 0.5 * (1.0 - torch.cos(math.pi * torch.clamp((idx - 8.0) / 10.0, 0.0, 1.0)))
        fall = 0.5 * (1.0 + torch.cos(math.pi * torch.clamp((idx - 46.0) / 10.0, 0.0, 1.0)))
        window = rise * fall
        return (0.15 + 0.65 * window).view(1, 1, M)

    def forward_cfm_spline(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Pure End-to-End Generative Training Objective (Zero Artificial Clamping Penalties):
        1. `loss_cfm`: Optimal-Transport Conditional Flow Matching velocity MSE + direct contour L1;
        2. `loss_spline`: Unconstrained Differentiable Mode2 Cosine-Spline L1 contour error;
        3. `loss_vel`: Physical time-step normalized first-order pitch slope error `||dy / dtau_ms||_1`;
        4. `loss_curv`: Full-note second-order inflection curvature loss `||d2y||_1`;
        5. `loss_fft`: Multi-band phase-invariant spectral magnitude loss (full contour + sustain);
        6. `loss_tension`, `loss_vib`, `loss_trans`, `loss_prosody`: Auxiliary conditioning head supervision
           with Anti-Leakage Quantization/Noise Bottleneck + Dirichlet Continuous Corpus Barycenter Mixing.
        """
        valid_mask = batch["valid_mask"]
        voiced_mask = batch["voiced_mask"]
        y_gt = batch["y_contour"]  # (B, N, 64) in 0.1 semitones
        B, N, M = y_gt.shape

        if "tension" in batch:
            tension_gt = batch["tension"].clone()
        else:
            tension_gt = compute_note_physical_tension_torch(
                y_contour=y_gt,
                d_prev_semitones=batch["d_prev_semitones"],
                prev_voiced_mask=batch["prev_voiced_mask"],
                dur_ms=batch["dur_ms"],
            )

        vib_gt = compute_note_vibrato_targets_torch(y_contour=y_gt, dur_ms=batch["dur_ms"])
        trans_gt = compute_note_transition_targets_torch(
            y_contour=y_gt,
            d_prev_semitones=batch["d_prev_semitones"],
            prev_voiced_mask=batch["prev_voiced_mask"],
            dur_ms=batch["dur_ms"],
        )

        prosody_noisy, prosody_clean = compute_note_neume_prosody_targets_torch(
            y_contour=y_gt,
            d_prev_semitones=batch["d_prev_semitones"],
            prev_voiced_mask=batch["prev_voiced_mask"],
            dur_ms=batch["dur_ms"],
            cat_id=batch["cat_id"],
            cont_feats=batch["cont_feats"],
            quantize_and_noise=self.training,
        )
        neume_prosody_in = batch["neume_prosody"].clone() if "neume_prosody" in batch else prosody_noisy
        neume_sem_in = batch.get("neume_sem", None)

        tech_id = batch["tech_id"].clone()
        corpus_id = batch["corpus_id"].clone()
        tension_cond = tension_gt.clone()
        corpus_weights_train: Optional[torch.Tensor] = None

        if self.training:
            # 1. Classifier-Free Guidance Dropout (`cfg_drop_prob = 0.15`)
            if self.cfg.cfg_drop_prob > 0:
                drop_mask = torch.rand((B, 1), device=y_gt.device) < self.cfg.cfg_drop_prob
                tech_id = torch.where(drop_mask, torch.full_like(tech_id, NULL_TECH_ID), tech_id)
                corpus_id = torch.where(drop_mask, torch.full_like(corpus_id, NULL_CORPUS_ID), corpus_id)
                tension_cond = torch.where(drop_mask, torch.zeros_like(tension_cond), tension_cond)

            # 2. Structural Modality Dropout (`neume_drop_prob = 0.25`) on upstream Neume conditioning
            neume_drop = (torch.rand((B, 1, 1), device=y_gt.device) < self.cfg.neume_drop_prob).to(y_gt.dtype)
            neume_prosody_in = neume_prosody_in * (1.0 - neume_drop)
            if neume_sem_in is not None:
                neume_sem_in = neume_sem_in * (1.0 - neume_drop)

            # 3. Dirichlet Convex Corpus Barycenter Conditioning (30% of training batches)
            if torch.rand((), device=y_gt.device).item() < 0.30:
                valid_c = torch.clamp(batch["corpus_id"][:, 0], 0, 4)
                one_hot_c = F.one_hot(valid_c, num_classes=5).to(y_gt.dtype)
                dirichlet_noise = -torch.log(torch.clamp(torch.rand((B, 5), device=y_gt.device, dtype=y_gt.dtype), min=1e-5))
                dirichlet_w = dirichlet_noise / torch.clamp(dirichlet_noise.sum(dim=-1, keepdim=True), min=1e-5)
                corpus_weights_train = 0.70 * one_hot_c + 0.30 * dirichlet_w

        h_score = self.encode_score(
            midi=batch["midi"],
            d_prev_idx=batch["d_prev_idx"],
            d_next_idx=batch["d_next_idx"],
            cat_id=batch["cat_id"],
            lang_id=batch["lang_id"],
            corpus_id=corpus_id,
            tech_id=tech_id,
            cont_feats=batch["cont_feats"],
            valid_mask=valid_mask,
            tension=tension_cond,
            corpus_weights=corpus_weights_train,
            neume_prosody=neume_prosody_in,
            neume_sem=neume_sem_in,
        )

        pred_prosody_score, pred_sem_score = self.neume_adapter.predict_from_score(h_score)
        if self.training:
            # Teacher-Forcing Annealing: 50% probability to feed score-predicted prosody into Flow Decoder
            tf_mask = (torch.rand((B, 1, 1), device=y_gt.device) < 0.50).to(y_gt.dtype)
            flow_prosody_cond = tf_mask * neume_prosody_in + (1.0 - tf_mask) * pred_prosody_score.detach()
        else:
            flow_prosody_cond = neume_prosody_in

        neume_flow_emb = self.neume_adapter.forward_flow(
            neume_prosody=flow_prosody_cond,
            neume_sem=neume_sem_in if neume_sem_in is not None else pred_sem_score.detach(),
        )

        vib_pred = self.predict_note_vibrato(h_score, tension=tension_gt)
        trans_pred = self.predict_note_transition_tech(h_score, tension=tension_gt)

        y_base = build_legato_baseline_contour_torch(
            d_prev_semitones=batch["d_prev_semitones"],
            prev_voiced_mask=batch["prev_voiced_mask"],
            dur_ms=batch["dur_ms"],
            grid_points=M,
        )
        y1 = (y_gt - y_base) / 25.0
        y0 = self._sample_smooth_prior_noise(y1.shape, y1.device, y1.dtype, scale=0.28)
        t = torch.rand((B,), device=y_gt.device, dtype=y_gt.dtype)
        t_view = t.view(B, 1, 1)

        sigma_min = self.cfg.sigma_min
        y_t = (1.0 - (1.0 - sigma_min) * t_view) * y0 + t_view * y1
        target_v = y1 - (1.0 - sigma_min) * y0

        pred_v = self.forward_flow_velocity(
            y_t,
            t,
            h_score,
            valid_mask,
            tension=tension_cond,
            vib_emb=vib_pred["vib_emb"],
            trans_emb=trans_pred["trans_emb"],
            neume_flow_emb=neume_flow_emb,
            midi=batch["midi"],
        )

        v_mask = voiced_mask.float().unsqueeze(-1)
        # Unbiased uniform note weighting across the full dataset (1.0x on all voiced notes)
        v_mask_w = v_mask
        denom = torch.clamp(v_mask_w.sum() * M, min=1.0)
        loss_v_mse = (((pred_v - target_v) ** 2) * v_mask_w).sum() / denom

        # Clean contour estimate from flow prediction across all t
        y1_hat_flow = y_base + (y_t + (1.0 - t_view) * pred_v) * 25.0
        loss_flow_l1 = (F.smooth_l1_loss(y1_hat_flow, y_gt, reduction="none", beta=1.5) * v_mask_w).sum() / denom
        loss_cfm = loss_v_mse + 0.45 * loss_flow_l1

        y_in_spline = torch.where(
            t_view > 0.4,
            y1_hat_flow.detach(),
            y_gt + 1.0 * torch.randn_like(y_gt),
        )

        _, _, _, _, y_spline = self.predict_spline_params(
            h_score=h_score + trans_pred["trans_emb"],
            y_contour=y_in_spline,
            d_prev_semitones=batch["d_prev_semitones"],
            prev_voiced_mask=batch["prev_voiced_mask"],
            dur_ms=batch["dur_ms"],
            tension=tension_gt,
        )

        loss_spline = (F.smooth_l1_loss(y_spline, y_gt, reduction="none", beta=1.5) * v_mask_w).sum() / denom

        # First-Order Slope (Velocity) & Full-Contour Second-Order Curvature Loss
        tau_ms_grid = build_note_evaluation_grid_torch(batch["dur_ms"].float(), M)
        dtau_ms = torch.clamp(tau_ms_grid[:, :, 1:] - tau_ms_grid[:, :, :-1], min=5.0, max=40.0)
        vel_scale = (10.0 / dtau_ms).to(y_gt.dtype)

        dy_spline = (y_spline[:, :, 1:] - y_spline[:, :, :-1]) * vel_scale
        dy_gt = (y_gt[:, :, 1:] - y_gt[:, :, :-1]) * vel_scale
        dy_flow = (y1_hat_flow[:, :, 1:] - y1_hat_flow[:, :, :-1]) * vel_scale
        loss_vel = (
            (torch.abs(dy_flow - dy_gt) * v_mask_w).sum() / denom
            + 0.6 * (torch.abs(dy_spline - dy_gt) * v_mask_w).sum() / denom
        )

        d2y_spline = dy_spline[:, :, 1:] - dy_spline[:, :, :-1]
        d2y_gt = dy_gt[:, :, 1:] - dy_gt[:, :, :-1]
        d2y_flow = dy_flow[:, :, 1:] - dy_flow[:, :, :-1]
        loss_curv = (
            (torch.abs(d2y_flow - d2y_gt) * v_mask_w).sum() / denom
            + 0.6 * (torch.abs(d2y_spline - d2y_gt) * v_mask_w).sum() / denom
        )

        # Multi-band Phase-Invariant Spectral Loss (full 64-point contour + sustain region)
        with torch.amp.autocast(device_type=y_gt.device.type, enabled=False):
            full_flow = (y1_hat_flow * v_mask).float()
            full_spline = (y_spline * v_mask).float()
            full_gt = (y_gt * v_mask).float()
            fft_full_flow = torch.abs(torch.fft.rfft(full_flow, dim=-1))
            fft_full_spline = torch.abs(torch.fft.rfft(full_spline, dim=-1))
            fft_full_gt = torch.abs(torch.fft.rfft(full_gt, dim=-1))

            sus_flow = (y1_hat_flow[:, :, 18:] * v_mask).float()
            sus_gt = (y_gt[:, :, 18:] * v_mask).float()
            fft_sus_flow = torch.abs(torch.fft.rfft(sus_flow, dim=-1))
            fft_sus_gt = torch.abs(torch.fft.rfft(sus_gt, dim=-1))

            loss_fft = 0.04 * (
                F.l1_loss(fft_full_flow, fft_full_gt)
                + F.l1_loss(fft_sus_flow, fft_sus_gt)
                + 0.5 * F.l1_loss(fft_full_spline, fft_full_gt)
            )

        v_note_mask = voiced_mask.float()
        note_denom = torch.clamp(v_note_mask.sum(), min=1.0)

        pred_tension = self.predict_auto_tension_curve(h_score, batch)
        loss_tension = (
            F.smooth_l1_loss(pred_tension, tension_gt, reduction="none", beta=0.20) * v_note_mask
        ).sum() / note_denom

        loss_prosody = (
            F.smooth_l1_loss(pred_prosody_score, prosody_clean, reduction="none", beta=0.20)
            * v_note_mask.unsqueeze(-1)
        ).sum() / torch.clamp(note_denom * self.cfg.neume_prosody_dim, min=1.0)

        vib_label = vib_gt["vib_label"]
        pos_w = torch.where(vib_label > 0.5, torch.full_like(vib_label, 6.0), torch.ones_like(vib_label))
        bce_vib = F.binary_cross_entropy_with_logits(vib_pred["vib_logit"], vib_label, reduction="none")
        loss_vib_cls = (bce_vib * pos_w * v_note_mask).sum() / note_denom
        pos_vib_mask = v_note_mask * vib_label
        pos_denom = torch.clamp(pos_vib_mask.sum(), min=1.0)
        loss_vib_reg = (
            (
                F.smooth_l1_loss(vib_pred["onset_ratio"], vib_gt["onset_ratio_gt"], reduction="none", beta=0.05) * 4.0
                + F.smooth_l1_loss(vib_pred["rate_hz"], vib_gt["rate_hz_gt"], reduction="none", beta=0.30) * 0.5
                + F.smooth_l1_loss(vib_pred["amp"], vib_gt["amp_gt"], reduction="none", beta=1.0) * 0.15
            )
            * pos_vib_mask
        ).sum() / pos_denom
        loss_vib = loss_vib_cls + 0.5 * loss_vib_reg

        trans_denom = torch.clamp(v_note_mask.sum() * 5.0, min=1.0)
        bce_trans = F.binary_cross_entropy_with_logits(
            trans_pred["tech_logits"], trans_gt["tech_labels"], reduction="none"
        )
        loss_trans_cls = (bce_trans * v_note_mask.unsqueeze(-1)).sum() / trans_denom
        loss_trans_reg = (
            F.smooth_l1_loss(trans_pred["tech_params"], trans_gt["tech_params"], reduction="none", beta=0.40)
            * v_note_mask.unsqueeze(-1)
        ).sum() / trans_denom
        loss_trans = loss_trans_cls + 0.5 * loss_trans_reg

        zero_t = torch.zeros((), device=y_gt.device, dtype=y_gt.dtype)

        # Expressiveness-Preserving Intonation Anchor Loss (`loss_center`):
        # Instead of punishing `15:26` (scoop/overshoot region) and `37:48` (arch/tail-release region) toward hard 0.0
        # (which terrified the model into drawing timid flat lines!), we supervise sub-windows against `y_gt`'s
        # actual expressive contour and only apply a ±0.85 (±8.5 cents) deadzone on the narrow mid-vowel core `24:42`.
        w1_flow = y1_hat_flow[:, :, 15:26].mean(dim=-1)
        w2_flow = y1_hat_flow[:, :, 26:37].mean(dim=-1)
        w3_flow = y1_hat_flow[:, :, 37:48].mean(dim=-1)
        w1_gt = y_gt[:, :, 15:26].mean(dim=-1)
        w2_gt = y_gt[:, :, 26:37].mean(dim=-1)
        w3_gt = y_gt[:, :, 37:48].mean(dim=-1)
        subwin_loss_flow = (
            F.smooth_l1_loss(w1_flow, w1_gt, reduction="none", beta=0.6)
            + F.smooth_l1_loss(w2_flow, w2_gt, reduction="none", beta=0.5)
            + F.smooth_l1_loss(w3_flow, w3_gt, reduction="none", beta=0.6)
        ) / 3.0

        mid_core_flow = y1_hat_flow[:, :, 24:42].mean(dim=-1)
        mid_core_sp = y_spline[:, :, 24:42].mean(dim=-1)
        mid_core_gt = y_gt[:, :, 24:42].mean(dim=-1)

        core_align_flow = F.smooth_l1_loss(mid_core_flow, mid_core_gt, reduction="none", beta=0.5)
        core_align_sp = F.smooth_l1_loss(mid_core_sp, mid_core_gt, reduction="none", beta=0.5)

        dz_mode = getattr(self.cfg, "train_core_deadzone_mode", "gt_conditional")
        if dz_mode == "legacy_zero":
            deadzone_core_flow = F.relu(torch.abs(mid_core_flow) - 0.85)
            deadzone_core_sp = F.relu(torch.abs(mid_core_sp) - 0.85)
        elif dz_mode == "off":
            deadzone_core_flow = torch.zeros_like(mid_core_flow)
            deadzone_core_sp = torch.zeros_like(mid_core_sp)
        else:
            # `gt_conditional` (Opus P1-9): constrain toward ±0.85 ONLY when GT itself is flat (`|mid_core_gt| <= 0.85`);
            # when GT carries a positive SV arch (`mid_core_gt > 0.85`), zero penalty toward 0.0!
            gt_is_flat = (torch.abs(mid_core_gt) <= 0.85).to(dtype=y_gt.dtype)
            deadzone_core_flow = F.relu(torch.abs(mid_core_flow) - 0.85) * gt_is_flat
            deadzone_core_sp = F.relu(torch.abs(mid_core_sp) - 0.85) * gt_is_flat

        loss_center = (
            (
                0.5 * subwin_loss_flow
                + 0.35 * core_align_flow
                + 0.20 * core_align_sp
                + 0.55 * deadzone_core_flow
                + 0.30 * deadzone_core_sp
            )
            * v_note_mask
        ).sum() / note_denom

        total_loss = (
            1.0 * loss_cfm
            + 0.45 * loss_spline
            + 0.55 * loss_vel
            + 0.45 * loss_curv
            + 0.25 * loss_center
            + 0.40 * loss_fft
            + 0.15 * loss_tension
            + 0.15 * loss_prosody
            + 0.25 * loss_vib
            + 0.25 * loss_trans
        )
        return {
            "loss": total_loss,
            "loss_cfm": loss_cfm.detach(),
            "loss_spline": loss_spline.detach(),
            "loss_vel": loss_vel.detach(),
            "loss_curv": loss_curv.detach(),
            "loss_center": loss_center.detach(),
            "loss_fft": loss_fft.detach(),
            "loss_tension": loss_tension.detach(),
            "loss_prosody": loss_prosody.detach(),
            "loss_vib": loss_vib.detach(),
            "loss_trans": loss_trans.detach(),
            "loss_router": zero_t,
            "loss_consist": zero_t,
            "router_probs": torch.full((4,), 0.25, device=y_gt.device, dtype=y_gt.dtype),
        }

    @torch.no_grad()
    def sample_pitch_and_anchors(
        self,
        batch: Dict[str, torch.Tensor],
        n_steps: int = 8,
        cfg_scale: float = 1.45,
        temperature: float = 0.65,
        tension: Union[float, torch.Tensor] = 1.0,
        auto_tension: bool = False,
        y_init_res: Optional[torch.Tensor] = None,
        t_start: float = 0.0,
        neume_prosody: Optional[torch.Tensor] = None,
        neume_sem: Optional[torch.Tensor] = None,
        corpus_weights: Optional[Union[Dict[str, float], Tuple[float, ...], torch.Tensor]] = None,
        phase_barycenter: bool = False,
        core_anchor_mode: Optional[str] = None,
        cfg_mode: Optional[str] = None,
        cfg_dc: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        [Stage 2 · 100% Pure Unconstrained Neural Pitch Contour & Spline Generation]:
        Integrates the trained OT-CFM vector field `v_theta(y_t, t | H_score)` via Midpoint ODE solver
        with Classifier-Free Guidance (CFG), optional upstream `Neume` 8D prosodic/emotional & 16D semantic
        conditioning (`neume_prosody`, `neume_sem`), and optional Continuous Corpus Barycenter /
        Intra-Note Phase-Gated Velocity Mixing (`corpus_weights`, `phase_barycenter`).
        """
        valid_mask = batch["valid_mask"]
        B, N = valid_mask.shape
        M = self.cfg.grid_points
        device = valid_mask.device
        dtype = batch["cont_feats"].dtype
        midi = batch["midi"]

        if neume_prosody is None and "neume_prosody" in batch:
            neume_prosody = batch["neume_prosody"].to(device=device, dtype=dtype)
        elif neume_prosody is not None:
            neume_prosody = neume_prosody.to(device=device, dtype=dtype)

        if neume_sem is None and "neume_sem" in batch:
            neume_sem = batch["neume_sem"].to(device=device, dtype=dtype)
        elif neume_sem is not None:
            neume_sem = neume_sem.to(device=device, dtype=dtype)

        if isinstance(tension, (int, float)):
            tau_val = float(max(0.05, min(3.5, float(tension))))
            tension_cond = torch.full((B, N), tau_val, device=device, dtype=dtype)
            if neume_prosody is not None and neume_prosody.shape[-1] >= 4:
                neume_emotion_scale = torch.clamp(0.92 + 0.16 * neume_prosody[..., 3], 0.80, 1.25)
                tension_cond = torch.clamp(tension_cond * neume_emotion_scale, 0.05, 2.5)
            if auto_tension:
                boot_prosody = (
                    neume_prosody
                    if neume_prosody is not None
                    else torch.zeros((B, N, self.neume_adapter.prosody_dim), device=device, dtype=dtype)
                )
                h_base = self.encode_score(
                    midi=midi,
                    d_prev_idx=batch["d_prev_idx"],
                    d_next_idx=batch["d_next_idx"],
                    cat_id=batch["cat_id"],
                    lang_id=batch["lang_id"],
                    corpus_id=batch["corpus_id"],
                    tech_id=batch["tech_id"],
                    cont_feats=batch["cont_feats"],
                    valid_mask=valid_mask,
                    tension=tension_cond,
                    corpus_weights=corpus_weights,
                    neume_prosody=boot_prosody,
                    neume_sem=neume_sem,
                )
                auto_t_curve = self.predict_auto_tension_curve(h_base, batch)
                vm_f = (valid_mask & (batch["cat_id"] > 1)).to(dtype)
                denom_v = torch.clamp(vm_f.sum(dim=-1, keepdim=True), min=1.0)
                win_t_mean = (auto_t_curve * vm_f).sum(dim=-1, keepdim=True) / denom_v
                rel_t = torch.clamp(auto_t_curve / torch.clamp(win_t_mean, min=0.25), 0.78, 1.32)
                mod_t = 0.65 + 0.35 * rel_t
                mod_t_mean = (mod_t * vm_f).sum(dim=-1, keepdim=True) / denom_v
                tension_cond = torch.clamp(tension_cond * (mod_t / torch.clamp(mod_t_mean, min=0.50)), 0.05, 2.5)
        else:
            # Per-note tension vector already computed upstream (e.g. from Neume in confluence_engine)
            tension_cond = torch.clamp(tension.to(device=device, dtype=dtype), 0.05, 2.5)
            tau_val = float(tension_cond.mean().item())

        tension_null = torch.zeros((B, N), device=device, dtype=dtype)

        # Standalone Score-to-Prosody Self-Prediction:
        # During training (`forward_cfm_spline`), `neume_adapter.predict_from_score(h_score)` was trained
        # with 50% teacher-forcing annealing + 25% zero-prosody modality dropout so standalone `Gliss`
        # predicts its own 8D prosody (`p_arch`, vibrato, phrase stress) and 16D semantic residual.
        if neume_prosody is None:
            zero_prosody = torch.zeros((B, N, self.neume_adapter.prosody_dim), device=device, dtype=dtype)
            h_boot = self.encode_score(
                midi=midi,
                d_prev_idx=batch["d_prev_idx"],
                d_next_idx=batch["d_next_idx"],
                cat_id=batch["cat_id"],
                lang_id=batch["lang_id"],
                corpus_id=batch["corpus_id"],
                tech_id=batch["tech_id"],
                cont_feats=batch["cont_feats"],
                valid_mask=valid_mask,
                tension=tension_cond,
                corpus_weights=corpus_weights,
                neume_prosody=zero_prosody,
                neume_sem=neume_sem,
            )
            pred_prosody_boot, pred_sem_boot = self.neume_adapter.predict_from_score(h_boot)
            neume_prosody = pred_prosody_boot
            if neume_sem is None:
                neume_sem = pred_sem_boot

        h_cond = self.encode_score(
            midi=midi,
            d_prev_idx=batch["d_prev_idx"],
            d_next_idx=batch["d_next_idx"],
            cat_id=batch["cat_id"],
            lang_id=batch["lang_id"],
            corpus_id=batch["corpus_id"],
            tech_id=batch["tech_id"],
            cont_feats=batch["cont_feats"],
            valid_mask=valid_mask,
            tension=tension_cond,
            corpus_weights=corpus_weights,
            neume_prosody=neume_prosody,
            neume_sem=neume_sem,
        )
        if neume_sem is None:
            _, neume_sem = self.neume_adapter.predict_from_score(h_cond)

        vib_pred_cond = self.predict_note_vibrato(h_cond, tension=tension_cond)
        trans_pred_cond = self.predict_note_transition_tech(h_cond, tension=tension_cond)
        neume_flow_cond = self.neume_adapter.forward_flow(neume_prosody=neume_prosody, neume_sem=neume_sem)

        # Optional Intra-Note Phase-Gated Barycenter Expert (`h_studio` locked to SV/ACE Teacher in vowel core)
        h_studio: Optional[torch.Tensor] = None
        vib_pred_studio: Optional[Dict[str, torch.Tensor]] = None
        trans_pred_studio: Optional[Dict[str, torch.Tensor]] = None
        phase_gate: Optional[torch.Tensor] = None
        if phase_barycenter:
            studio_weights = {"gtsinger": 0.0, "opencpop": 0.0, "claudia_gold": 0.15, "sv_teacher": 0.65, "ace_teacher": 0.20}
            h_studio = self.encode_score(
                midi=midi,
                d_prev_idx=batch["d_prev_idx"],
                d_next_idx=batch["d_next_idx"],
                cat_id=batch["cat_id"],
                lang_id=batch["lang_id"],
                corpus_id=batch["corpus_id"],
                tech_id=batch["tech_id"],
                cont_feats=batch["cont_feats"],
                valid_mask=valid_mask,
                tension=tension_cond,
                corpus_weights=studio_weights,
                neume_prosody=neume_prosody,
                neume_sem=neume_sem,
            )
            vib_pred_studio = self.predict_note_vibrato(h_studio, tension=tension_cond)
            trans_pred_studio = self.predict_note_transition_tech(h_studio, tension=tension_cond)
            phase_gate = self._build_phase_barycenter_mask(M, device=device, dtype=dtype)

        h_uncond = self.encode_score(
            midi=midi,
            d_prev_idx=batch["d_prev_idx"],
            d_next_idx=batch["d_next_idx"],
            cat_id=batch["cat_id"],
            lang_id=batch["lang_id"],
            corpus_id=torch.full_like(batch["corpus_id"], NULL_CORPUS_ID),
            tech_id=torch.full_like(batch["tech_id"], NULL_TECH_ID),
            cont_feats=batch["cont_feats"],
            valid_mask=valid_mask,
            tension=tension_null,
        )
        vib_pred_uncond = self.predict_note_vibrato(h_uncond, tension=tension_null)
        trans_pred_uncond = self.predict_note_transition_tech(h_uncond, tension=tension_null)

        eff_cfg = float(cfg_scale * (0.65 + 0.35 * tau_val))
        eff_temp = float(temperature * (0.75 + 0.25 * min(2.0, tau_val)))

        eps = self._sample_smooth_prior_noise((B, N, M), device=device, dtype=dtype, scale=0.28 * eff_temp)
        t0_val = float(max(0.0, min(0.92, float(t_start)))) if y_init_res is not None and t_start > 0.0 else 0.0
        if y_init_res is not None and t0_val > 0.0:
            c0 = 1.0 - (1.0 - self.cfg.sigma_min) * t0_val
            y = c0 * eps + t0_val * y_init_res.to(device=device, dtype=dtype)
        else:
            y = eps

        steps_ode = max(1, int(n_steps))
        dt = (1.0 - t0_val) / steps_ode

        eff_cfg_mode = cfg_mode or getattr(self.cfg, "cfg_mode", "floor_orthogonal")
        eff_cfg_dc = float(cfg_dc if cfg_dc is not None else getattr(self.cfg, "cfg_dc", 1.0))

        def _eval_guided_velocity(y_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
            v_c = self.forward_flow_velocity(
                y_in, t_in, h_cond, valid_mask, tension=tension_cond,
                vib_emb=vib_pred_cond["vib_emb"], trans_emb=trans_pred_cond["trans_emb"],
                neume_flow_emb=neume_flow_cond, midi=midi,
            )
            if phase_barycenter and h_studio is not None and vib_pred_studio is not None and trans_pred_studio is not None and phase_gate is not None:
                v_st = self.forward_flow_velocity(
                    y_in, t_in, h_studio, valid_mask, tension=tension_cond,
                    vib_emb=vib_pred_studio["vib_emb"], trans_emb=trans_pred_studio["trans_emb"],
                    neume_flow_emb=neume_flow_cond, midi=midi,
                )
                v_c = (1.0 - phase_gate) * v_c + phase_gate * v_st
            if abs(eff_cfg - 1.0) > 1e-4 or abs(eff_cfg_dc - 1.0) > 1e-4:
                v_u = self.forward_flow_velocity(
                    y_in, t_in, h_uncond, valid_mask, tension=tension_null,
                    vib_emb=vib_pred_uncond["vib_emb"], trans_emb=trans_pred_uncond["trans_emb"],
                    neume_flow_emb=None, midi=midi,
                )
                return self._combine_cfg_mean_orthogonal(
                    v_c, v_u, eff_cfg, cfg_mode=eff_cfg_mode, cfg_dc=eff_cfg_dc
                )
            return v_c

        if steps_ode <= 1:
            t_eval = max(0.20, t0_val + 0.5 * dt)
            t_cur = torch.full((B,), t_eval, device=device, dtype=dtype)
            v = _eval_guided_velocity(y, t_cur)
            y = y + (1.0 - t0_val) * v
        else:
            for step in range(steps_ode):
                t_cur = torch.full((B,), t0_val + step * dt, device=device, dtype=dtype)
                v = _eval_guided_velocity(y, t_cur)
                y_mid = y + 0.5 * dt * v
                t_mid = torch.full((B,), t0_val + (step + 0.5) * dt, device=device, dtype=dtype)
                v_mid = _eval_guided_velocity(y_mid, t_mid)
                y = y + dt * v_mid

        y_base = build_legato_baseline_contour_torch(
            d_prev_semitones=batch["d_prev_semitones"],
            prev_voiced_mask=batch["prev_voiced_mask"],
            dur_ms=batch["dur_ms"],
            grid_points=M,
        )
        # Smooth the learned flow residual with a 3-point zero-phase kernel [0.20, 0.60, 0.20]
        # to eliminate ODE discretization jitter while preserving 100% of vibrato & inflection curves
        res_flow = (y * 25.0).reshape(B * N, 1, M)
        w3 = torch.tensor([[[0.20, 0.60, 0.20]]], device=device, dtype=dtype)
        res_smooth = F.conv1d(F.pad(res_flow, (1, 1), mode="replicate"), w3).reshape(B, N, M)

        # Floor-Anchored AC/DC Separation (Opus P1-1 & P2-6):
        # Removes forced `[24:42]` mid-vowel zero-mean clamping so natural SV positive convex arches
        # (`0 -> +30c -> 0`, where `dc_floor == 0.0`) pass through 100% unattenuated and without sunken flanks,
        # while scaling AC inflections per-note by `clamp(tension_cond ** 0.50, 0.65, 1.45)` and capping only
        # whole-note flat DC offsets at `±floor_delta` (`1.70` = `17c` SV P99).
        eff_anchor_mode = core_anchor_mode or getattr(self.cfg, "core_anchor_mode", "floor")
        per_note_tau_scale = torch.clamp(tension_cond ** 0.50, 0.65, 1.45).unsqueeze(-1)
        if eff_anchor_mode == "legacy_median":
            core_anchor = res_smooth[:, :, 24:42].median(dim=-1, keepdim=True).values
            res_inflect = res_smooth - core_anchor
            res_natural = torch.clamp(core_anchor, -0.65, 0.65) + res_inflect * per_note_tau_scale
        elif eff_anchor_mode == "off":
            res_natural = res_smooth * per_note_tau_scale
        else:
            dc_floor = self._compute_floor_offset(res_smooth, 8, 56)
            res_ac = res_smooth - dc_floor
            delta_lim = float(getattr(self.cfg, "floor_delta", 1.70))
            res_natural = torch.clamp(dc_floor, -delta_lim, delta_lim) + res_ac * per_note_tau_scale
        y_flow = y_base + res_natural

        pbs_x, start_y, pbw, pby, y_spline = self.predict_spline_params(
            h_score=h_cond + trans_pred_cond["trans_emb"],
            y_contour=y_flow,
            d_prev_semitones=batch["d_prev_semitones"],
            prev_voiced_mask=batch["prev_voiced_mask"],
            dur_ms=batch["dur_ms"],
            tension=tension_cond,
        )

        # --------------------------------------------------------------------------------------
        # Deficit-Regulated Neural Vibrato & Vocal Pitch-Turn (`转音`) Ornament Renderer:
        # Phase-unaligned CFM ODE (`y_flow`) naturally averages out periodic vibrato (`E[sin]=0`)
        # and smooths localized 35ms `挑音/舀音/二段折转/尾转音` flicks when running standalone
        # without a phase-locked Neume warm-start (`t0_val == 0`). By measuring what `y_flow`
        # already rendered and synthesizing ONLY the missing deficit (`relu(target - existing)`),
        # Confluence tracks (`Ratio2`) never double-count while standalone tracks blossom with
        # authentic, non-exaggerated delayed vibrato (`±22c~±38c`) and Chinese `转音` ornaments!
        # --------------------------------------------------------------------------------------
        dur_ms_f = batch["dur_ms"].float()
        tau_ms = build_note_evaluation_grid_torch(dur_ms_f, M)
        voiced_note_f = (valid_mask & (batch["cat_id"] > 1)).to(dtype)

        # Pre-rest / phrase-end indicator from `cat_id`
        is_pre_rest = torch.zeros_like(dur_ms_f, dtype=dtype)
        if N > 1:
            is_pre_rest[:, :-1] = ((batch["cat_id"][:, 1:] == 0) | (batch["cat_id"][:, 1:] == 1)).to(dtype)
            is_pre_rest[:, -1] = 1.0
        else:
            is_pre_rest[:, :] = 1.0

        # 1. Delayed Progressive Vocal Vibrato (`先直后颤`, 5.1~6.2 Hz)
        onset_ratio_eff = torch.clamp(vib_pred_cond["onset_ratio"] - 0.04, 0.38, 0.60)
        onset_ms = onset_ratio_eff.unsqueeze(-1) * dur_ms_f.unsqueeze(-1)
        end_ms = (dur_ms_f - 22.0).unsqueeze(-1)
        span_ms = torch.clamp(end_ms - onset_ms, min=1.0)
        u_vib = torch.clamp((tau_ms - onset_ms) / span_ms, 0.0, 1.0)
        in_vib_win = ((tau_ms >= onset_ms) & (tau_ms <= end_ms) & (dur_ms_f.unsqueeze(-1) >= 340.0)).to(dtype)
        env_vib = (torch.sin(math.pi * (u_vib ** 0.82)).clamp(min=0.0) ** 0.85) * in_vib_win

        vib_prob_eff = vib_pred_cond["vib_prob"]
        if neume_prosody is not None and neume_prosody.shape[-1] >= 8:
            vib_prob_eff = torch.clamp(0.72 * vib_prob_eff + 0.28 * (neume_prosody[..., 7] / 2.0), 0.0, 1.0)
        # Long sustained & phrase-cadence notes naturally invite delayed vocal vibrato
        sustain_len_bonus = torch.clamp((dur_ms_f - 390.0) / 460.0, 0.0, 0.38) + 0.16 * is_pre_rest * (dur_ms_f >= 360.0).to(dtype)
        vib_prob_musical = torch.clamp(vib_prob_eff + sustain_len_bonus * torch.clamp(tension_cond, 0.6, 1.35), 0.0, 1.0)
        vib_gate = torch.clamp((vib_prob_musical - 0.21) / 0.25, 0.0, 1.0).unsqueeze(-1)

        # Measure existing sustain oscillation already present in `y_flow` so Confluence never double-counts
        y_sus_chk = y_flow[:, :, 24:58]
        S_chk = y_sus_chk.shape[-1]
        y_sus_tr = F.avg_pool1d(
            F.pad(y_sus_chk.reshape(B * N, 1, S_chk), (7, 7), mode="replicate"),
            kernel_size=15,
            stride=1,
        ).reshape(B, N, S_chk)
        existing_vib_amp = (torch.std(y_sus_chk - y_sus_tr, dim=-1, unbiased=False) * 1.35).unsqueeze(-1)

        tau_vib_scale = torch.clamp(tension_cond ** 0.55, 0.75, 1.30).unsqueeze(-1)
        target_vib_amp = torch.clamp((0.88 * vib_pred_cond["amp"].unsqueeze(-1) + 0.75) * tau_vib_scale, 0.0, 3.8)
        deficit_vib_amp = F.relu(target_vib_amp - 0.85 * existing_vib_amp)

        rate_hz_eff = torch.clamp(vib_pred_cond["rate_hz"], 5.0, 6.3).unsqueeze(-1)
        phase = 2.0 * math.pi * rate_hz_eff * torch.clamp(tau_ms - onset_ms, min=0.0) / 1000.0
        y_vib = vib_gate * deficit_vib_amp * env_vib * torch.sin(phase) * voiced_note_f.unsqueeze(-1)

        # 2. Neural Vocal Pitch-Turn (`转音技巧`) Deficit Renderer (`挑音 / 二段折转 / 预备舀音 / 字尾滑转`)
        #    Applies cleanly when standalone (`t0_val == 0`) or attenuated `(1 - t0_val)` in flow_bridge
        standalone_w = float(max(0.0, 1.0 - 2.5 * t0_val))
        y_ornament = torch.zeros_like(y_flow)
        if standalone_w > 0.02:
            t_probs = trans_pred_cond["tech_probs"]    # [overshoot, prep_scoop, two_stage, micro_arch, tail_release]
            t_params = trans_pred_cond["tech_params"]  # [overshoot_amp, prep_scoop_amp, inflect_pos, arch_amp, tail_release]
            dp_st = batch["d_prev_semitones"].to(dtype)
            prev_v = (batch["prev_voiced_mask"] > 0.5).to(dtype)
            abs_dp = torch.abs(dp_st) * prev_v
            dir_dp = torch.where(dp_st >= 0, torch.ones_like(dp_st), -torch.ones_like(dp_st))
            tau_orn_scale = torch.clamp(tension_cond ** 0.60, 0.70, 1.32)

            # (a) `挑音 & 回音` (Audible-Vowel Grace-Note Flick & Mordent Turn at `[+28ms .. +112ms]`):
            #     Placed cleanly inside the audible vowel (`+28ms..+112ms`, 100% clear of pre-utterance consonants!)
            #     - On descending `-1..-5` steps (`深深`, `淹没`, `人群中`): graceful upper-neighbor `挑音` (`+24c..+35c`);
            #     - On ascending `+1..+6` steps or accented notes (`海浪`, `夜幕`, `因为`): nimble `回音` (`+26c -> -10c` mordent turn)!
            is_desc_step = ((dp_st <= -1.0) & (dp_st >= -5.0) & (prev_v > 0.5) & (dur_ms_f >= 240.0)).to(dtype)
            is_asc_step = ((dp_st >= 1.0) & (dp_st <= 7.0) & (prev_v > 0.5) & (dur_ms_f >= 250.0)).to(dtype)
            accent_sc = (
                torch.clamp(neume_prosody[..., 2] / 1.5, 0.0, 1.0)
                if (neume_prosody is not None and neume_prosody.shape[-1] >= 3)
                else torch.full_like(dur_ms_f, 0.65)
            )
            flick_trig = torch.clamp(
                t_probs[..., 0] * 1.15
                + 0.65 * is_desc_step * (0.45 + 0.55 * accent_sc)
                + 0.50 * is_asc_step * (0.35 + 0.65 * t_probs[..., 2]),
                0.0,
                1.0,
            )
            flick_gate = torch.clamp((flick_trig - 0.25) / 0.32, 0.0, 1.0)
            existing_pos_early = torch.clamp(y_flow[:, :, 8:20].amax(dim=-1), min=0.0)
            target_flick_amp = torch.clamp((2.1 + 1.1 * accent_sc) * tau_orn_scale, 0.0, 3.4)
            deficit_flick = F.relu(target_flick_amp - 0.72 * existing_pos_early) * flick_gate

            u_flick = (tau_ms - 28.0) / 76.0
            in_flick = ((u_flick > 0.0) & (u_flick < 1.0)).to(dtype)
            u_fc = torch.clamp(u_flick, 0.0, 1.0)
            # Raised cosine flick + gentle mordent rebound (`回音` ripple) on longer notes (`>=380ms`)
            mordent_w = (dur_ms_f >= 380.0).to(dtype).unsqueeze(-1) * 0.28 * torch.sin(2.0 * math.pi * u_fc)
            w_flick = (0.5 * (1.0 - torch.cos(2.0 * math.pi * u_fc)) + mordent_w) * in_flick
            y_ornament = y_ornament + deficit_flick.unsqueeze(-1) * w_flick

            # (b) `起音轻舀 & 二段折转滑音` (Phrase-Initial/Unison Vocal Scoop & In-Corridor Two-Stage S-Portamento):
            #     Scoop applies ONLY on phrase-initial (`prev_v == 0`) or unison (`abs_dp == 0`) notes so inter-note
            #     steps NEVER dip below the starting pitch `y_0` (zero V-hiccups on consonants!).
            is_init_or_unison = ((prev_v < 0.5) | (abs_dp < 0.5)).to(dtype)
            existing_init_dip = torch.clamp(-y_flow[:, :, 1:12].amin(dim=-1), min=0.0)
            scoop_prob = t_probs[..., 1]
            two_st_prob = t_probs[..., 2]
            scoop_gate = torch.clamp((scoop_prob - 0.45) / 0.32, 0.0, 1.0) * is_init_or_unison * (dur_ms_f >= 260.0).to(dtype)
            target_scoop_amp = torch.clamp(t_params[..., 1] * 0.40 * tau_orn_scale, 0.0, 2.2)
            deficit_scoop = F.relu(target_scoop_amp - 0.85 * existing_init_dip) * scoop_gate
            u_scoop = (tau_ms - (-24.0)) / 48.0
            w_scoop = 0.5 * (1.0 - torch.cos(2.0 * math.pi * torch.clamp(u_scoop, 0.0, 1.0))) * ((u_scoop > 0.0) & (u_scoop < 1.0)).to(dtype)
            y_ornament = y_ornament - deficit_scoop.unsqueeze(-1) * w_scoop

            # In-corridor Two-Stage S-Portamento shelf (`[0ms .. +68ms]`, stays strictly inside `[y_0, 0.0]`!)
            ts_gate = torch.clamp((two_st_prob - 0.38) / 0.32, 0.0, 1.0) * (abs_dp >= 2.0).to(dtype) * (dur_ms_f >= 260.0).to(dtype)
            ts_amp = torch.clamp((1.1 + 0.22 * abs_dp) * tau_orn_scale, 0.0, 2.1) * ts_gate
            u_ts = (tau_ms - (-12.0)) / 72.0
            w_ts = torch.sin(2.0 * math.pi * torch.clamp(u_ts, 0.0, 1.0)) * (0.5 - 0.5 * torch.cos(2.0 * math.pi * torch.clamp(u_ts, 0.0, 1.0))) * ((u_ts > 0.0) & (u_ts < 1.0)).to(dtype)
            y_ornament = y_ornament + (dir_dp * ts_amp).unsqueeze(-1) * w_ts

            # (c) `字尾先现滑转与轻叹收尾` (Anticipatory Melisma Tail-Turn & Phrase-End Sigh at `[dur-125ms .. dur-22ms]`):
            dn_dir = torch.zeros_like(dur_ms_f, dtype=dtype)
            has_next_step = torch.zeros_like(dur_ms_f, dtype=dtype)
            if N > 1:
                next_v = (valid_mask[:, 1:] & (batch["cat_id"][:, 1:] > 1)).to(dtype)
                raw_dn = (batch["midi"][:, 1:].to(dtype) - batch["midi"][:, :-1].to(dtype)) * next_v
                dn_dir[:, :-1] = torch.sign(raw_dn)
                has_next_step[:, :-1] = ((torch.abs(raw_dn) >= 1.0) & (torch.abs(raw_dn) <= 6.0) & (next_v > 0.5)).to(dtype)

            tail_p = t_probs[..., 4]
            tail_val_pred = t_params[..., 4]  # negative `[-4.8, 0]`
            tail_start = (dur_ms_f - 126.0).unsqueeze(-1)
            tail_span = torch.full_like(tail_start, 98.0)
            u_tail = (tau_ms - tail_start) / tail_span
            w_tail = 0.5 * (1.0 - torch.cos(2.0 * math.pi * torch.clamp(u_tail, 0.0, 1.0))) * ((u_tail > 0.0) & (u_tail < 1.0)).to(dtype)

            existing_tail_neg = torch.clamp(-y_flow[:, :, 50:61].amin(dim=-1), min=0.0)
            sigh_gate = torch.clamp((tail_p - 0.36) / 0.34, 0.0, 1.0) * (dur_ms_f >= 380.0).to(dtype)
            target_sigh = torch.clamp(-tail_val_pred * 0.58 * tau_orn_scale, 0.0, 2.8)
            sigh_amp = -F.relu(target_sigh - 0.80 * existing_tail_neg) * sigh_gate * is_pre_rest

            existing_tail_dir = torch.clamp((dn_dir.unsqueeze(-1) * y_flow[:, :, 50:60]).amax(dim=-1), min=0.0)
            antic_gate = has_next_step * (dur_ms_f >= 360.0).to(dtype) * torch.clamp(0.32 + 0.68 * tail_p, 0.0, 1.0)
            target_antic = torch.clamp(2.1 * tau_orn_scale, 0.0, 2.5)
            antic_amp = dn_dir * F.relu(target_antic - 0.80 * existing_tail_dir) * antic_gate

            y_ornament = y_ornament + (sigh_amp + antic_amp).unsqueeze(-1) * w_tail
            y_ornament = y_ornament * standalone_w * voiced_note_f.unsqueeze(-1)

        y_contour = y_flow + y_vib + y_ornament

        return {
            "y_contour": y_contour,
            "y_flow": y_flow,
            "y_spline": y_spline,
            "pbs_x": pbs_x,
            "start_y": start_y,
            "pbw": pbw,
            "pby": pby,
            "pred_tension": tension_cond,
            "pred_vib_prob": vib_prob_eff,
            "pred_trans_probs": trans_pred_cond["tech_probs"],
            "pred_trans_params": trans_pred_cond["tech_params"],
        }
