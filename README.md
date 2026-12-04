# Gliss (`v0.1.0-alpha.1` · `Gliss v5.3` Architecture)

> **[Alpha Pre-Release Notice]**
> `v0.1.0-alpha.1` is the first public Alpha pre-release of **Gliss** (powered by the `gliss-v5.3-beta1-clean-10ms` neural pitch engine). Core model quality and multi-host compilers have passed full on-disk Tier-0 verification across 26 Chinese/Japanese benchmarks, while CLI flags, preset names, and project layout may still evolve before `v1.0`.

**Gliss** is a neural singing pitch-contour generator based on **2D Musical RoPE Conformer + 10ms Physical-Frame Conv-DiT Flow Matching (OT-CFM) + 16D Phrase Style VAE**. Given a plain UTAU `.ust` score, it generates expressive, in-tune singing pitch curves (onset scoops, vowel arches, portamento glissandos, and physical-millisecond vibrato) and compiles them through a unified intermediate representation (**PBIR-v1**) into:

- **UTAU Mode2 (`.ust`)** — Mandarin CVVC (`cvv_chinese` & `tieba_cvvc`) and Japanese VCV/CV Mode2 (legacy Mode1 tags stripped cleanly)
- **OpenUtau (`.ustx`)** — **Selectable dual pitch modes**:
  - `pure_mode2` *(editable)*: Clean multi-knot Mode2 control points ONLY (`curves: []`, zero `pitd`, accurate `snap_first` with zero `;y0` overwrites)
  - `pure_pitd` *(lossless)*: Smooth Native Cosine Carrier (`[-w, +w]`, `shape: io`) + continuous 5-tick residual `pitd` curve (`0.00c` lossless reconstruction, zero 40ms-early jumps or boundary dips)
- **Synthesizer V Studio (`.svp`)** — Linear-mode `pitchDelta` (`±1200c`), VCV prefix stripping (`"- な" → "な"`), breath-exit filtering, and `phoneset` metadata

---

## Architecture Overview (`Gliss v5.3`)

```text
Input .ust
  └─> Phonology & Prosody Engine (`src/zh_phonology.py`)
        • Mandarin Tone 1..4 + Neutral + Contextual Tone-3 / 一·不 Sandhi
        • Cross-lingual Onset (32) / Rhyme (40) + Japanese Kana/Loanword/ー parser
        • Song-wide Metric Beat-Phase & Breath-Phrase Topology
  └─> GlissV5Model (`src/gliss_v5_model.py`, 31.13M params)
        • 6-Layer 2D Musical-RoPE Conformer Note Encoder
        • 16D Variational Phrase Style Latent `z_style` (Free-Bits KL)
        • Voiced-Only Soft-Boundary Length Regulator -> 10ms (100 Hz) physical timeline
        • 6-Layer Tri-Scale Conv-DiT (50ms / 170ms / 330ms) OT-CFM Flow Decoder
        • 4-Way REST Isolation (cosine carrier, voiced-only boundary_smooth,
          NaN-safe voiced-key FrameRoPEAttention + dw_vib_long masking, per-step ODE masking)
  └─> Continuous 10ms Song-Space Soft Regularizer (`src/pbir.py`)
        • Carrier-relative single-pass guard -> sub-3c cross-note seams
  └─> PBIR-v1 Multi-Host Compilers (`src/pbir.py`, `src/pbir_compilers.py`)
        • .ust (Mode2 / ZH CVVC) | .ustx (`pure_mode2` / `pure_pitd`) | .svp (linear)
```

---

## Installation

```bash
git clone https://github.com/Lanhuace-Wan/Gliss.git
cd Gliss
pip install -r requirements.txt
```

Download the pre-trained `Gliss v5.3` checkpoint (`gliss_v0.1.0_alpha1_v53.pt`, ~119 MB) from the [GitHub Releases](https://github.com/Lanhuace-Wan/Gliss/releases/tag/v0.1.0-alpha.1) page.

---

## Quickstart (`gliss_infer.py`)

### 1. Mandarin Chinese `.ust` (exports CVVC `.ust`, Tieba `.ust`, selectable `.ustx`, `.svp`, `.pbir.json`)

```bash
# Export BOTH pure_mode2 and pure_pitd .ustx files (default)
python gliss_infer.py \
  --input your_zh_song.ust \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang zh \
  --preset balanced \
  --ustx-mode both \
  --out-dir ./gliss_out/zh_song

# Optional: supply Hanzi lyrics (.txt) for exact Mandarin tone & sandhi conditioning
python gliss_infer.py \
  --input your_zh_song.ust \
  --hanzi your_zh_lyrics.txt \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang zh \
  --ustx-mode pure_mode2
```

### 2. Japanese VCV/CV `.ust`

```bash
# Export pure Mode2 editable .ustx
python gliss_infer.py \
  --input your_ja_song.ust \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang ja \
  --preset ratio2 \
  --ustx-mode pure_mode2 \
  --out-dir ./gliss_out/ja_song

# Or export 0.00c-lossless pure pitd .ustx
python gliss_infer.py \
  --input your_ja_song.ust \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang ja \
  --preset ratio2 \
  --ustx-mode pure_pitd \
  --out-dir ./gliss_out/ja_song
```

### 3. Recompile an Existing `PBIR-v1` File Directly

```bash
python src/pbir_compilers.py --in-pbir song.pbir.json --out-ustx song_mode2.ustx --ustx-mode pure_mode2
python src/pbir_compilers.py --in-pbir song.pbir.json --out-ustx song_pitd.ustx --ustx-mode pure_pitd
python src/pbir_compilers.py --in-pbir song.pbir.json --out-svp song.svp
```

### OpenUtau `.ustx` Mode Guide

| `--ustx-mode` | Output File | Representation | Best For |
|---|---|---|---|
| `pure_mode2` | `*_mode2.ustx` | Clean Mode2 control points ONLY (`curves: []`) | Manual pitch editing & fine-tuning in OpenUtau |
| `pure_pitd` | `*_pure_pitd.ustx` | Smooth native cosine carrier + 5-tick residual `pitd` | Exact `0.00c` lossless playback of neural contours |
| `both` *(default)* | Both files | Generates both side by side | A/B comparison in OpenUtau |

### Available Style Presets

- **Chinese (`--lang zh`)**: `balanced` *(default)*, `rich_ornament`, `gentle_lyric`
- **Japanese (`--lang ja`)**: `ratio1` (human-dominant), `ratio2` *(default, balanced tri-source)*, `ratio3` (studio Mode2 craft), `ratio4` (SV-human hybrid), `ratio5` (SV neural vibrato)

---

## Tier-0 Verification Metrics (`Gliss v5.3` · Ep 5 Best EMA)

- **Validation**: `val_composite_score = 0.17931`, `val_loss = 0.32937`, standalone ODE sustain intonation median error **`1.4c`**, onset ornament rate **`65.6%`**, body plunge `<-70c` **`4.4%`**.
- **On-Disk Roundtrip Audit**: **26 / 26 PASS** across Chinese & Japanese full-song benchmarks (`0` legacy Mode1 tags, `0` invalid `jw/qw/xw` CVVC aliases, `0` stripped `[VC]` PBY, `0` OpenUtau `snap_first` `;y0` overwrites, `0` snapped `breath_exit` notes, `100%` linear-mode `.svp` with stripped VCV prefixes).

| Benchmark Track (Representative Preset) | Seam Jump P95 | Mode2 rtRMSE | Native Vibrato | Sustain Center | `pure_pitd` P99 5-tick Step | On-Disk Audit |
|---|---:|---:|---:|---:|---:|:---:|
| Chinese Ballad A (`1_balanced`) | `1.62c` | `6.62c` | `67.9%` | `4.99c` | `28.0c` | PASS |
| Chinese Glissando B (`1_balanced`) | `2.53c` | `6.98c` | `84.4%` | `3.09c` | `33.0c` | PASS |
| Chinese Toneless Pinyin Long (`1_balanced`) | `2.44c` | `7.85c` | `87.9%` | `4.24c` | `43.0c` | PASS |
| Japanese Pop A (`ratio2`) | `0.46c` | `6.51c` | `37.0%` | `1.92c` | `27.0c` | PASS |
| Japanese Low-Range VCV Long (`ratio2`, 31 breath exits, 48s rest) | `7.91c` | `6.98c` | `25.0%` | `2.49c` | `36.0c` | PASS |

---

## Repository Structure

```text
Gliss/
├── gliss_infer.py               # One-command CLI for .ust -> .ust / .ustx / .svp / .pbir.json
├── requirements.txt             # Core Python dependencies
├── LICENSE                      # MIT License
└── src/
    ├── gliss_v5_model.py        # Gliss v5.3 10ms Conv-DiT Flow Matching + Style VAE architecture
    ├── infer_gliss_v5.py        # Breath-phrase chunking, song-level inference & on-disk Tier-0 audit
    ├── pbir.py                  # PBIR-v1 IR, 10ms song-space regularizer, Mode2 & ZH CVVC compiler
    ├── pbir_compilers.py        # OpenUtau .ustx (pure_mode2 / pure_pitd) & SynthV .svp compilers
    ├── zh_phonology.py          # Mandarin tone/sandhi & Japanese Kana/Romaji onset/rhyme engine
    ├── ust_pitch_injector.py    # UTAU Mode2 serializer & sanitizer
    ├── train_gliss_v5_1_bold.py # Gliss v5.3 training pipeline (set GLISS_WORK_ROOT env var)
    ├── gliss_model.py           # Shared musical interval encoding & prosody target helpers
    ├── confluence_engine.py     # Optional upstream prosody confluence utilities
    ├── infer_gliss_ust.py       # Legacy contour utilities used by confluence_engine
    ├── extract_gliss_corpus.py  # Corpus feature extractor
    └── pitch_decomposer.py      # Acoustic F0 & dataset parser utilities
```

---

## License

Released under the [MIT License](LICENSE). Third-party vocal corpora and song `.ust` test scores are not redistributed in this repository.
