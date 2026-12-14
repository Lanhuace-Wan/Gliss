# Gliss (`v0.1.0-alpha.1`)

**English** | [简体中文](README_ZH.md)

> **Alpha Pre-Release Notice**
> `v0.1.0-alpha.1` is the first public Alpha release of **Gliss**. CLI flags, style presets, and repository layout may still evolve before `v1.0`.

**Gliss** is an open-source AI model dedicated purely to generating expressive **singing pitch curves**.

Give it a plain, unparameterized score (`.ust`), and Gliss generates natural onset scoops, smooth note transitions, and physical-time vibrato for both Chinese and Japanese vocals.

### Design Philosophy

- **Pitch-Only Core Model**: The model focuses exclusively on predicting clean 100 Hz singing pitch contours from notes — it is not tied to any specific synthesizer, voicebank, or editor.
- **Host-Agnostic Intermediate Format (`PBIR`)**: Inference outputs a universal intermediate representation (`*.pbir.json`) that can be reused and converted to any singing synthesis host.
- **Modular Host Exporters**: Ships with built-in export modules for **UTAU (`.ust`)**, **OpenUtau (`.ustx`)**, and **Synthesizer V (`.svp`)**. You can easily write your own converter module on top of `PBIR` to support any other host.

---

## Pipeline Overview

```text
Plain Score (.ust)
  │
  ▼
Gliss Pitch Model (Chinese tone/sandhi & Japanese phonology + style control)
  │  Generates pure 100 Hz singing pitch curves
  ▼
Universal Intermediate Format: PBIR-v1 (*.pbir.json)   ← Host-agnostic
  │
  ├─▶ UTAU Exporter        → .ust (Mandarin CVVC / Tieba CVVC / Japanese Mode2)
  ├─▶ OpenUtau Exporter    → .ustx (pure_mode2 editable knots / pure_pitd lossless curves)
  ├─▶ SynthV Exporter      → .svp (linear pitchDelta, clean VCV-stripped lyrics)
  └─▶ Custom Exporter      → Write your own adapter for any other vocal host
```

---

## Installation

```bash
git clone https://github.com/Lanhuace-Wan/Gliss.git
cd Gliss
pip install -r requirements.txt
```

Download the pre-trained checkpoint (`gliss_v0.1.0_alpha1_v53.pt`, ~119 MB) from [GitHub Releases (`v0.1.0-alpha.1`)](https://github.com/Lanhuace-Wan/Gliss/releases/tag/v0.1.0-alpha.1).

---

## Quickstart (`gliss_infer.py`)

### 1. Mandarin Chinese `.ust` (exports CVVC `.ust`, `.ustx`, `.svp`, `.pbir.json`)

```bash
# Export BOTH pure_mode2 and pure_pitd .ustx files (default)
python gliss_infer.py \
  --input your_zh_song.ust \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang zh \
  --preset balanced \
  --ustx-mode both \
  --out-dir ./gliss_out/zh_song

# Optional: pass Hanzi lyrics (.txt) for Mandarin tones & sandhi conditioning
python gliss_infer.py \
  --input your_zh_song.ust \
  --hanzi your_zh_lyrics.txt \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang zh \
  --preset gentle_lyric \
  --ustx-mode pure_mode2
```

### 2. Japanese VCV/CV `.ust`

```bash
# Export editable Mode2 control points (.ustx)
python gliss_infer.py \
  --input your_ja_song.ust \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang ja \
  --preset ratio2 \
  --ustx-mode pure_mode2 \
  --out-dir ./gliss_out/ja_song

# Or export lossless continuous pitd curves (.ustx)
python gliss_infer.py \
  --input your_ja_song.ust \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang ja \
  --preset ratio2 \
  --ustx-mode pure_pitd \
  --out-dir ./gliss_out/ja_song
```

### 3. Re-export Directly from `PBIR-v1` (No Re-Inference Needed)

```bash
python src/pbir_compilers.py --in-pbir song.pbir.json --out-ustx song_mode2.ustx --ustx-mode pure_mode2
python src/pbir_compilers.py --in-pbir song.pbir.json --out-ustx song_pitd.ustx --ustx-mode pure_pitd
python src/pbir_compilers.py --in-pbir song.pbir.json --out-svp song.svp
```

---

## OpenUtau `.ustx` Modes

| `--ustx-mode` | Output File | Pitch Representation | Best For |
| --- | --- | --- | --- |
| `pure_mode2` | `*_mode2.ustx` | Clean Mode2 control points only (`curves: []`) | Manual pitch editing & fine-tuning in OpenUtau |
| `pure_pitd` | `*_pure_pitd.ustx` | Smooth native cosine carrier + 5-tick `pitd` curve | Lossless playback of raw neural vibrato & ornaments |
| `both` *(default)* | Both files | Generates both side by side | Quick A/B auditioning in OpenUtau |

---

## Style Presets & Expressiveness Controls

- **Chinese (`--lang zh`)**: `balanced` *(default)*, `gentle_lyric` *(softer ballad phrasing)*, `rich_ornament` *(more expressive flourishes)*
- **Japanese (`--lang ja`)**: `ratio1` (human-dominant), `ratio2` *(default, balanced)*, `ratio3` (Mode2 craft style), `ratio4` (hybrid), `ratio5` (smooth neural vibrato)
- **Quick overrides**:
  - `--tension <0.4..1.8>`: Lower for softer lyrical singing, higher for bolder expression
  - `--cfg <0.5..4.0>`: Style guidance strength
  - `--seed <int>`: Change seed to sample alternative vocal phrasing

---

## Writing Custom Host Exporters

Each inference run emits a self-contained `*.pbir.json` containing song `bpm`, per-note `midi` / duration / lyrics, normalized 64-point relative pitch contours (`pitch_contour_64`), and smoothed control points (`mode2_ir`).

To integrate Gliss with any other singing synthesis software, read `*.pbir.json` and translate the pitch representation into your target project format. See [src/pbir_compilers.py](src/pbir_compilers.py) and [src/pbir.py](src/pbir.py) for reference implementations.

---

## Repository Structure

```text
Gliss/
├── gliss_infer.py               # One-command CLI for inference and multi-host export
├── requirements.txt             # Core Python dependencies
├── LICENSE                      # MIT License
└── src/
    ├── gliss_v5_model.py        # 10ms physical-frame flow-matching pitch model + style VAE
    ├── infer_gliss_v5.py        # Breath-phrase chunking and song-level inference
    ├── pbir.py                  # Universal PBIR-v1 format, regularizer, and UTAU/CVVC exporter
    ├── pbir_compilers.py        # OpenUtau (.ustx) and SynthV (.svp) exporters
    ├── zh_phonology.py          # Chinese tone/sandhi & Japanese phonology parser
    ├── ust_pitch_injector.py    # UTAU Mode2 serializer
    └── train_gliss_v5_1_bold.py # Training entrypoint (configure via GLISS_WORK_ROOT)
```

---

## License

Released under the [MIT License](LICENSE). Third-party vocal corpora and song `.ust` test scores are not redistributed in this repository.
