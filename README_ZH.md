# Gliss (`v0.1.0-alpha.1`)

[English](README.md) | **简体中文**

> **Alpha 预览版说明**
> `v0.1.0-alpha.1` 是 Gliss 的首个公开 Alpha 测试版本，命令行参数、预设名称和项目结构在 `v1.0` 前仍可能继续调整。

**Gliss** 是一个专注于自动生成歌声「**音高曲线**」的开源 AI 调教模型。

只要给它一份没有画过音高的干音符工程（`.ust`），它就能为中、日文歌曲自动生成自然连贯的起音滑音、乐句起伏和颤音。

### 核心设计思路

- **只生成音高，不绑定引擎**：模型本身不耦合任何声码器、音源格式或特定编辑器，只专注于把纯音符变成好听的 100Hz 连续音高曲线。
- **跨宿主通用的中间格式（`PBIR`）**：模型先输出一份与编辑器无关的通用音高中间文件（`*.pbir.json`），一次推理即可反复导出给不同宿主使用。
- **所有宿主转换均模块化**：内置 **UTAU（`.ust`）**、**OpenUtau（`.ustx`）** 和 **Synthesizer V（`.svp`）** 导出模块；开发者也可以直接读取 `PBIR`，自行编写转换模块对接任意其他歌声合成宿主。

---

## 工作流程

```text
干音符工程 (.ust)
  │
  ▼
Gliss 音高生成模型（支持中文四声 / 日文音系 + 风格控制）
  │  只输出纯粹的 100Hz 连续音高曲线
  ▼
通用中间格式 PBIR-v1 (*.pbir.json)   ← 与编辑器无关，通用任意宿主
  │
  ├─▶ UTAU 导出模块        → .ust（中文 CVVC / 贴吧 CVVC / 日文 Mode2）
  ├─▶ OpenUtau 导出模块    → .ustx（可选 pure_mode2 可编辑锚点 / pure_pitd 无损曲线）
  ├─▶ SynthV 导出模块      → .svp（线性音高曲线，自动清理日文 VCV 前缀）
  └─▶ 自定义转换模块       → 自行编写脚本，对接任意其他宿主
```

---

## 安装与下载权重

```bash
git clone https://github.com/Lanhuace-Wan/Gliss.git
cd Gliss
pip install -r requirements.txt
```

前往 [GitHub Releases (`v0.1.0-alpha.1`)](https://github.com/Lanhuace-Wan/Gliss/releases/tag/v0.1.0-alpha.1) 下载预训练权重文件 `gliss_v0.1.0_alpha1_v53.pt`（约 119 MB）。

---

## 快速上手 (`gliss_infer.py`)

### 1. 中文歌曲（导出 CVVC `.ust`、OpenUtau `.ustx`、SynthV `.svp` 与 `.pbir.json`）

```bash
# 默认同时导出 pure_mode2 和 pure_pitd 两种 OpenUtau 工程
python gliss_infer.py \
  --input your_zh_song.ust \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang zh \
  --preset balanced \
  --ustx-mode both \
  --out-dir ./gliss_out/zh_song

# 可选：提供纯汉字歌词 .txt，让模型结合中文四声与变调生成更贴合语气的音高
python gliss_infer.py \
  --input your_zh_song.ust \
  --hanzi your_zh_lyrics.txt \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang zh \
  --preset gentle_lyric \
  --ustx-mode pure_mode2
```

### 2. 日文歌曲（VCV / CV `.ust`）

```bash
# 导出纯 Mode2 控制点 .ustx（方便在 OpenUtau 里手拖微调）
python gliss_infer.py \
  --input your_ja_song.ust \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang ja \
  --preset ratio2 \
  --ustx-mode pure_mode2 \
  --out-dir ./gliss_out/ja_song

# 或导出纯 pitd 无损连续曲线 .ustx（原味直出）
python gliss_infer.py \
  --input your_ja_song.ust \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang ja \
  --preset ratio2 \
  --ustx-mode pure_pitd \
  --out-dir ./gliss_out/ja_song
```

### 3. 从通用中间格式 `PBIR` 直接转换到各宿主

已生成 `.pbir.json` 后无需重新跑模型，可直接调用各宿主导出模块重新编译：

```bash
python src/pbir_compilers.py --in-pbir song.pbir.json --out-ustx song_mode2.ustx --ustx-mode pure_mode2
python src/pbir_compilers.py --in-pbir song.pbir.json --out-ustx song_pitd.ustx --ustx-mode pure_pitd
python src/pbir_compilers.py --in-pbir song.pbir.json --out-svp song.svp
```

---

## OpenUtau 双模式怎么选？

| `--ustx-mode` | 输出文件 | 音高形式 | 适用场景 |
| --- | --- | --- | --- |
| `pure_mode2` | `*_mode2.ustx` | 仅写入洁净的 Mode2 控制点（不叠加 `pitd`） | 希望导入 OpenUtau 后直接手拖节点二次精修 |
| `pure_pitd` | `*_pure_pitd.ustx` | 平滑载波 + 连续 5-tick `pitd` 曲线 | 希望无损保留模型原生颤音与细腻转音、原味直出 |
| `both` *(默认)* | 同时输出两份 | 两种格式各出一份 | 导入 OpenUtau 对比试听、按需选用 |

---

## 风格预设与微调参数

- **中文预设（`--lang zh`）**：
  - `balanced` *(默认)*：通用均衡表现力
  - `gentle_lyric`：柔和抒情，起伏克制，适合抒情慢歌
  - `rich_ornament`：更丰富的滑音与装饰音
- **日文预设（`--lang ja`）**：
  - `ratio1`（偏真人唱腔）、`ratio2` *(默认，均衡风格)*、`ratio3`（偏精细 Mode2 手工感）、`ratio4`（混合表现力）、`ratio5`（偏平滑神经颤音）
- **常用微调项**：
  - `--tension <0.4~1.8>`：控制唱腔张力（数值越低越柔和抒情，越高起伏越鲜明）
  - `--cfg <0.5~4.0>`：控制风格引导强度
  - `--seed <整数>`：固定随机种子，更换种子可抽不同唱法

---

## 自行编写新宿主转换模块

模型推理结果会保存为结构清晰的 `*.pbir.json`（包含曲速 `bpm`、逐音符 `midi` / 时长 / 歌词、64 点归一化相对音高曲线 `pitch_contour_64` 以及平滑控制点 `mode2_ir`）。

如果你希望把 Gliss 接入其他编辑器或引擎，只需读取 `*.pbir.json` 并按目标工程格式映射音高曲线即可，内置实现可参考 [src/pbir_compilers.py](src/pbir_compilers.py) 与 [src/pbir.py](src/pbir.py)。

---

## 目录结构

```text
Gliss/
├── gliss_infer.py               # 一键命令行推理与多宿主导出入口
├── requirements.txt             # Python 依赖清单
├── LICENSE                      # MIT 开源协议
└── src/
    ├── gliss_v5_model.py        # 10ms 物理帧流匹配音高模型与风格编码器
    ├── infer_gliss_v5.py        # 乐句切分与全曲推理主流程
    ├── pbir.py                  # 通用中间格式 PBIR-v1、平滑规整与 UTAU/CVVC 导出模块
    ├── pbir_compilers.py        # OpenUtau (.ustx) 与 SynthV (.svp) 导出模块
    ├── zh_phonology.py          # 中日音系、声调与变调解析模块
    ├── ust_pitch_injector.py    # UTAU Mode2 序列化工具
    └── train_gliss_v5_1_bold.py # 训练入口脚本（通过 GLISS_WORK_ROOT 指定工作目录）
```

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。仓库不包含第三方歌声训练语料与歌曲 `.ust` 测试工程文件。
