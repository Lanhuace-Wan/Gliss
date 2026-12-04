"""
Bidirectional Converter & Post-Processor between Unparameterized .ust,
Claudia-Style Pitch Intermediate Representation (Pitch-IR), and Parameterized .ust.

Shared by both:
1. SFT Dataset Builder (`sft_dataset_builder.py`) — zero train/inference prompt skew;
2. LLM Inference & Post-Processing (`infer_ust_llm.py`) — physical boundary clamping,
   Claudia trailing-comma enforcement, and strict zero-VBR guarantee.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple, Optional


JA_VOWEL_KANA = set("あいうえおやゆよわゐゑをんアイウエオヤユヨワヰヱヲンー")
JA_NASAL_LIQUID_KANA = set("まみむめもなにぬねのらりるれろマミムメモナニヌネノラリルレロ")
JA_VOICED_OBST_KANA = set("がぎぐげござじずぜぞだぢづでどばびぶべぼガギグゲゴザジズゼゾダヂヅデドバビブベボゔヴ")


@dataclass
class UstNoteFeature:
    """Normalized per-note feature & target container for SFT and inference."""
    idx: int
    lyric: str
    cat: str                 # rest | breath_exit | vowel_glide | nasal_liquid | voiced_obst | unvoiced_obst
    midi: int
    length_ticks: int
    dur_ms: int
    d_prev: str              # e.g. "REST", "0", "+2", "-5"
    d_next: str              # e.g. "REST", "BREATH", "0", "+3", "-2"
    # Ground-truth or predicted Mode2 parameters (None if unparameterized)
    archetype: str = "portamento"
    pbs: Optional[str] = None
    pbw: Optional[str] = None
    pby: Optional[str] = None


def read_ust_text(ust_path: Path) -> Tuple[str, str]:
    raw = ust_path.read_bytes()
    for enc in ("utf-8", "cp932", "gbk"):
        try:
            text = raw.decode(enc)
            return text, enc
        except UnicodeDecodeError:
            continue
    # Mixed-encoding fallback (e.g. GBK paths in [#SETTING] + Shift-JIS cp932 Japanese kana in Lyric=):
    # decode line-by-line trying utf-8 -> cp932 -> gbk so Lyric= lines never turn into GBK mojibake!
    decoded_lines: List[str] = []
    for raw_ln in raw.splitlines(keepends=True):
        for enc in ("utf-8", "cp932", "gbk"):
            try:
                decoded_lines.append(raw_ln.decode(enc))
                break
            except UnicodeDecodeError:
                continue
        else:
            decoded_lines.append(raw_ln.decode("cp932", errors="replace"))
    return "".join(decoded_lines), "cp932"


def parse_ust_blocks(text: str) -> List[Tuple[str, List[str]]]:
    blocks: List[Tuple[str, List[str]]] = []
    curr_header = ""
    curr_lines: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("[#") and line.endswith("]"):
            if curr_header or curr_lines:
                blocks.append((curr_header, curr_lines))
            curr_header = line
            curr_lines = []
        else:
            curr_lines.append(raw_line)
    if curr_header or curr_lines:
        blocks.append((curr_header, curr_lines))
    return blocks


def is_pure_rest_lyric(lyric: str) -> bool:
    s = lyric.strip().lstrip("?!")
    return bool(re.match(r"^(R|P|SP|AP|pau|sil|息|br)([A-G][#b]?\d[A-Z]?)?$", s, re.IGNORECASE)) or s == ""


def is_breath_exit_lyric(lyric: str) -> bool:
    """Matches `<prev_vowel> R` breath release notes (including `a RA3`, `n R3`, `e H2`, `fu R_S`)."""
    s = lyric.strip().lstrip("?!")
    return bool(
        re.match(
            r"^([-aiueonAIUEON]|fu)\s+(R|H|息|br)(\d|[A-G][#b]?\d[A-Z]?|_[A-Z])?$",
            s,
        )
    )


def strip_multipitch_suffix(lyric: str) -> str:
    """
    Strips voicebank-specific multipitch & expression suffixes (`A3`, `A3D`, `C4P`, `F#3`,
    `_S`, `_W`, `囁`, `↑`, `↓`, `強`, `弱`, leading `?`) while preserving VCV prefixes (`- か`, `a ぼ`, `e R`).
    """
    s = lyric.strip().lstrip("?!")
    if not s:
        return "R"
    # Normalize breath release variants (`n R3`, `e H2`, `fu R_S`, `a RA3`) -> `<v> R`
    m_br = re.match(
        r"^([-aiueonAIUEON]|fu)\s+(?:R|H|息|br)(?:\d|[A-G][#b]?\d[A-Z]?|_[A-Z])?$",
        s,
    )
    if m_br:
        v_pre = "u" if m_br.group(1) == "fu" else m_br.group(1).lower()
        return f"{v_pre} R"

    # Strip trailing voicebank pitch tags (e.g. `A3D`, `C4P`, `F#3`, `B2`)
    s = re.sub(r"([A-G][#b]?\d[A-Za-z]?)$", "", s)
    # Strip trailing expression markers (`_S`, `_W`, `囁`, `↑`, `↓`, `強`, `弱`)
    s = re.sub(r"(_[A-Za-z0-9]+|[囁↑↓強弱裏]+)$", "", s)
    return s.strip() or "R"


def strip_vcv_prefix(lyric: str) -> str:
    """Converts `- かA3` -> `か`, `a ぼF4` -> `ぼ`, and `a RA3` -> `a R`."""
    s = strip_multipitch_suffix(lyric.strip())
    if is_breath_exit_lyric(s) or is_pure_rest_lyric(s):
        return s
    parts = s.split()
    if len(parts) >= 2 and re.match(r"^[-aiueonAIUEON]$", parts[0]):
        return parts[-1]
    return s


_ZH_ZERO_INITIAL_MAP: Dict[str, str] = {
    "i": "yi",
    "ia": "ya",
    "ie": "ye",
    "iao": "yao",
    "iou": "you",
    "iu": "you",
    "ian": "yan",
    "in": "yin",
    "iang": "yang",
    "ing": "ying",
    "iong": "yong",
    "u": "wu",
    "ua": "wa",
    "uo": "wo",
    "uai": "wai",
    "uei": "wei",
    "ui": "wei",
    "uan": "wan",
    "uen": "wen",
    "un": "wen",
    "uang": "wang",
    "ueng": "weng",
    "v": "yu",
    "ü": "yu",
    "ve": "yue",
    "üe": "yue",
    "ue": "yue",
    "van": "yuan",
    "üan": "yuan",
    "vn": "yun",
    "ün": "yun",
}

_ZH_INITIALS = (
    "zh", "ch", "sh",
    "b", "p", "m", "f",
    "d", "t", "n", "l",
    "g", "k", "h",
    "j", "q", "x",
    "r", "z", "c", "s",
    "y", "w",
)


def normalize_zh_pinyin_lyric(lyric: str) -> str:
    """
    Normalizes raw Opencpop/GTSinger Mandarin phoneme finals (`u -> wu`, `ie -> ye`,
    `ian -> yan`, `i -> yi`, `in -> yin`, `uei -> wei`, `qvn -> qun`, `liou -> liu`, etc.)
    into 100% Standard Hanyu Pinyin so UTAU/OpenUtau Chinese CVVC and CVV phonemizers
    can auto-parse every syllable without failure.
    """
    s = strip_multipitch_suffix(lyric.strip())
    if is_pure_rest_lyric(s):
        return "R"
    if is_breath_exit_lyric(s):
        return s

    # Preserve pre-expanded CVVC / CVV multi-token or tail tokens (`- hai`, `ai l`, `_ai`)
    if " " in s or s.startswith("_"):
        return s

    low = s.lower()
    if low in _ZH_ZERO_INITIAL_MAP:
        return _ZH_ZERO_INITIAL_MAP[low]

    for ini in _ZH_INITIALS:
        if low.startswith(ini) and len(low) > len(ini):
            fin = low[len(ini):]
            if fin == "iou":
                fin = "iu"
            elif fin == "uei":
                fin = "ui"
            elif fin == "uen":
                fin = "un"
            elif ini in ("j", "q", "x", "y"):
                if fin in ("v", "ü"):
                    fin = "u"
                elif fin in ("ve", "üe"):
                    fin = "ue"
                elif fin in ("van", "üan"):
                    fin = "uan"
                elif fin in ("vn", "ün"):
                    fin = "un"
            elif ini in ("n", "l"):
                if fin == "ü":
                    fin = "v"
                elif fin == "üe":
                    fin = "ve"
            return ini + fin

    return low


def infer_lyric_category(lyric: str) -> str:
    """
    Infers the acoustic onset category from a Japanese VCV/CV or Chinese Pinyin lyric.
    This gives the LLM direct phonetic prior for PreUtterance (`PBS`) and scoop/overshoot shape.
    """
    s = lyric.strip()
    if is_pure_rest_lyric(s):
        return "rest"
    if is_breath_exit_lyric(s):
        return "breath_exit"

    core = strip_vcv_prefix(s)
    if not core:
        return "rest"

    first_ch = core[0]
    if first_ch in JA_VOWEL_KANA or core in ("+", "-"):
        return "vowel_glide"
    if first_ch in JA_NASAL_LIQUID_KANA:
        return "nasal_liquid"
    if first_ch in JA_VOICED_OBST_KANA:
        return "voiced_obst"
    if ord(first_ch) > 127:
        return "unvoiced_obst"

    # Romaji / Pinyin classification
    low = core.lower()
    if low[0] in ("a", "e", "i", "o", "u", "v", "y", "w"):
        return "vowel_glide"
    if low[0] in ("m", "n", "l", "r"):
        return "nasal_liquid"
    if low.startswith(("zh", "ch", "sh", "ts")):
        return "voiced_obst" if low.startswith("zh") else "unvoiced_obst"
    if low[0] in ("b", "d", "g", "z", "j"):
        return "voiced_obst"
    return "unvoiced_obst"


def _fmt(v: float) -> str:
    return f"{int(round(v))}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"


def parse_pby_values(pby_str: Optional[str]) -> List[float]:
    if not pby_str:
        return []
    vals: List[float] = []
    for tok in pby_str.split(","):
        t = tok.strip()
        if not t:
            vals.append(0.0)
        else:
            try:
                vals.append(float(t))
            except ValueError:
                vals.append(0.0)
    return vals


def classify_mode2_archetype(
    lyric: str,
    pbs_str: Optional[str],
    pbw_str: Optional[str],
    pby_str: Optional[str],
) -> str:
    """Classifies a Mode2 note's `PBS/PBW/PBY` into Claudia's canonical pitch archetypes."""
    if is_pure_rest_lyric(lyric):
        return "rest"
    if is_breath_exit_lyric(lyric):
        return "breath_exit"
    if not pbw_str:
        return "portamento"

    pbw_parts = [p.strip() for p in pbw_str.split(",") if p.strip()]
    if not pby_str or not pby_str.strip(",").strip():
        return "portamento"

    raw_tokens = [t.strip() for t in pby_str.split(",")]
    Explicit_nums: List[float] = []
    for t in raw_tokens:
        if t:
            try:
                Explicit_nums.append(float(t))
            except ValueError:
                pass

    if not Explicit_nums or all(abs(y) < 0.5 for y in Explicit_nums):
        return "portamento"

    if len(pbw_parts) == 2 and len(Explicit_nums) == 1:
        return "early_glide"

    # Check alternating vibrato (4+ non-zero alternating extrema)
    non_zero = [y for y in Explicit_nums if abs(y) >= 1.5]
    if len(pbw_parts) >= 5 and len(non_zero) >= 3:
        sign_flips = sum(
            1 for k in range(len(non_zero) - 1) if non_zero[k] * non_zero[k + 1] < 0
        )
        if sign_flips >= 2:
            return "vibrato"

    if len(pbw_parts) == 3 and len(Explicit_nums) == 2:
        y1, y2 = Explicit_nums[0], Explicit_nums[1]
        if y1 > 0 and y2 > 0:
            return "twin_overshoot"
        if y1 < 0 and y2 < 0:
            return "twin_scoop"
        return "gliss_flip"

    if len(Explicit_nums) >= 2 and Explicit_nums[0] * Explicit_nums[-1] < 0:
        return "gliss_flip"

    return "arch_curve"


def compute_pitch_intervals(notes: List[UstNoteFeature]) -> None:
    """Populates `d_prev` and `d_next` semitone intervals in-place for a sequence of notes."""
    n = len(notes)
    for i, nf in enumerate(notes):
        if nf.cat == "rest":
            nf.d_prev = "REST"
            nf.d_next = "REST"
            continue

        # Previous context
        if i == 0 or notes[i - 1].cat == "rest":
            nf.d_prev = "REST"
        else:
            diff_p = nf.midi - notes[i - 1].midi
            nf.d_prev = f"+{diff_p}" if diff_p > 0 else f"{diff_p}"

        # Next context
        if i + 1 >= n or notes[i + 1].cat == "rest":
            nf.d_next = "REST"
        elif notes[i + 1].cat == "breath_exit":
            nf.d_next = "BREATH"
        else:
            diff_n = notes[i + 1].midi - nf.midi
            nf.d_next = f"+{diff_n}" if diff_n > 0 else f"{diff_n}"


def _is_chinese_ust_path(ust_path: Path) -> bool:
    name_up = ust_path.name.upper()
    return ("ZH_" in name_up) or ("DAYU" in name_up) or ("CHUANQI" in name_up)


def extract_ust_note_features(ust_path: Path) -> Tuple[float, List[UstNoteFeature]]:
    """Extracts BPM and per-note features + existing Mode2 anchors from any `.ust` file."""
    text, _ = read_ust_text(ust_path)
    blocks = parse_ust_blocks(text)
    is_zh = _is_chinese_ust_path(ust_path)

    bpm = 120.0
    for hdr, lines in blocks:
        if hdr == "[#SETTING]":
            for ln in lines:
                if ln.startswith("Tempo="):
                    try:
                        bpm = float(ln.split("=", 1)[1].strip())
                    except ValueError:
                        pass

    features: List[UstNoteFeature] = []
    note_idx = 0
    for hdr, lines in blocks:
        if not re.match(r"^\[#\d+\]$", hdr):
            continue
        kv: Dict[str, str] = {}
        for ln in lines:
            if "=" in ln:
                k, v = ln.split("=", 1)
                kv[k.strip()] = v.strip()

        ticks = int(float(kv.get("Length", "480")))
        lyric = strip_multipitch_suffix(kv.get("Lyric", "R").strip())
        if is_zh:
            lyric = normalize_zh_pinyin_lyric(lyric)
        midi = int(float(kv.get("NoteNum", "60")))
        cat = infer_lyric_category(lyric)
        if cat == "rest":
            midi = 0
        dur_ms = max(20, round(ticks / 480.0 * (60.0 / max(20.0, bpm)) * 1000.0))

        pbs_raw = kv.get("PBS")
        pbw_raw = kv.get("PBW")
        pby_raw = kv.get("PBY")
        vbr_raw = kv.get("VBR")

        # Normalize PBS to Claudia style (strip `;0` when y0 == 0)
        pbs_norm: Optional[str] = None
        if pbs_raw:
            if ";" in pbs_raw:
                px_s, py_s = pbs_raw.split(";", 1)
                try:
                    px_f = float(px_s)
                    py_f = float(py_s)
                    pbs_norm = _fmt(px_f) if abs(py_f) < 0.05 else f"{_fmt(px_f)};{_fmt(py_f)}"
                except ValueError:
                    pbs_norm = pbs_raw
            else:
                try:
                    pbs_norm = _fmt(float(pbs_raw))
                except ValueError:
                    pbs_norm = pbs_raw

        # Normalize PBY to ensure trailing comma when len(pby_nums) == len(pbw) - 1
        pby_norm: Optional[str] = None
        if pby_raw and pbw_raw:
            pbw_cnt = len([p for p in pbw_raw.split(",") if p.strip()])
            raw_parts = [p.strip() for p in pby_raw.split(",")]
            while raw_parts and raw_parts[-1] == "":
                raw_parts.pop()
            valid_floats: List[float] = []
            for x in raw_parts:
                if x:
                    try:
                        valid_floats.append(float(x))
                    except ValueError:
                        pass
            if raw_parts and any(abs(v) >= 0.05 for v in valid_floats):
                if len(raw_parts) < pbw_cnt:
                    pby_norm = ",".join(raw_parts) + ","
                elif len(raw_parts) == pbw_cnt and valid_floats and abs(valid_floats[-1]) < 0.05:
                    pby_norm = ",".join(raw_parts[:-1]) + ","
                else:
                    pby_norm = ",".join(raw_parts)

        if cat not in ("rest", "breath_exit") and (not pbs_norm or not pbw_raw):
            pbs_norm = pbs_norm or "-40"
            pbw_raw = pbw_raw or "80"

        # If a long sustained note had VBR in the source human .ust, convert VBR into
        # Claudia-style alternating PBW/PBY anchors so zero VBR is needed!
        if cat not in ("rest", "breath_exit") and vbr_raw and dur_ms >= 500 and pbw_raw:
            try:
                v_parts = [float(x) for x in vbr_raw.split(",")[:3] if x.strip()]
                if len(v_parts) == 3:
                    v_len_pct, v_period_ms, v_depth_c = v_parts
                    if 30.0 <= v_len_pct <= 100.0 and 115.0 <= v_period_ms <= 260.0 and v_depth_c >= 18.0:
                        curr_pbw = [max(12.0, float(w)) for w in pbw_raw.split(",") if w.strip()]
                        if sum(curr_pbw) <= dur_ms * 0.48:
                            curr_pby: List[float] = []
                            if pby_norm:
                                for tok in pby_norm.rstrip(",").split(","):
                                    if tok.strip():
                                        curr_pby.append(float(tok.strip()))
                            while len(curr_pby) < len(curr_pbw):
                                curr_pby.append(0.0)
                            half_w = max(55.0, min(105.0, round(v_period_ms * 0.5)))
                            amp = round(min(13.5, max(5.5, v_depth_c * 0.25)), 1)
                            rem_ms = max(0.0, dur_ms * 0.88 - sum(curr_pbw))
                            n_half = min(6, int(rem_ms // half_w))
                            if n_half >= 3:
                                for k_v in range(n_half):
                                    curr_pbw.append(half_w)
                                    sign = 1.0 if (k_v % 2 == 0) else -1.0
                                    env = 0.75 if (k_v == 0 or k_v == n_half - 1) else 1.0
                                    curr_pby.append(round(sign * amp * env, 1))
                                curr_pbw.append(half_w)
                                pbw_raw = ",".join(_fmt(w) for w in curr_pbw)
                                pby_norm = ",".join(_fmt(y) for y in curr_pby) + ","
            except Exception:
                pass

        if cat not in ("rest", "breath_exit") and pbs_norm and pbw_raw:
            pbs_norm, pbw_raw, pby_norm = sanitize_mode2_for_note(
                pbs_norm, pbw_raw, pby_norm, dur_ms
            )

        arch = classify_mode2_archetype(lyric, pbs_norm, pbw_raw, pby_norm)

        features.append(
            UstNoteFeature(
                idx=note_idx,
                lyric=lyric,
                cat=cat,
                midi=midi,
                length_ticks=ticks,
                dur_ms=dur_ms,
                d_prev="REST",
                d_next="REST",
                archetype=arch,
                pbs=pbs_norm,
                pbw=pbw_raw,
                pby=pby_norm,
            )
        )
        note_idx += 1

    compute_pitch_intervals(features)
    return bpm, features


SYSTEM_PROMPT = (
    "You are an expert UTAU/OpenUtau Mode2 pitch tuning model trained on human singing (GTSinger) "
    "and professional human-tuned UST projects (Claudia style). "
    "Given the musical tempo, style tags, and an unparameterized note sequence, predict natural "
    "sparse Mode2 pitch anchors (`type`, `PBS`, `PBW`, `PBY`) for each note. "
    "Rules: Never output VBR; use trailing comma `,` in PBY so the vowel core settles cleanly to 0; "
    "keep rests as `PBS:- | PBW:- | PBY:-`."
)


def format_window_prompt(
    notes: List[UstNoteFeature],
    bpm: float,
    lang: str = "ja",
    style: str = "claudia_utau",
    tech: str = "natural",
) -> str:
    """Formats a sequence of UstNoteFeature items into the LLM User Prompt."""
    lines = [
        f"BPM: {bpm:.1f} | Lang: {lang} | Style: {style} | Tech: {tech}",
        "Notes:",
    ]
    for nf in notes:
        lines.append(
            f"- id:{nf.idx} | lrc:{nf.lyric} | cat:{nf.cat} | midi:{nf.midi} "
            f"| dur:{nf.dur_ms}ms | d_prev:{nf.d_prev} | d_next:{nf.d_next}"
        )
    return "\n".join(lines)


def format_window_completion(notes: List[UstNoteFeature]) -> str:
    """Formats a sequence of UstNoteFeature items into the target Assistant Completion."""
    lines = ["Pitch_IR:"]
    for nf in notes:
        if nf.cat == "rest":
            lines.append(f"- id:{nf.idx} | type:rest | PBS:- | PBW:- | PBY:-")
        elif not nf.pbs or not nf.pbw:
            lines.append(f"- id:{nf.idx} | type:{nf.archetype} | PBS:- | PBW:- | PBY:-")
        else:
            pby_disp = nf.pby if nf.pby else "-"
            lines.append(
                f"- id:{nf.idx} | type:{nf.archetype} | PBS:{nf.pbs} | PBW:{nf.pbw} | PBY:{pby_disp}"
            )
    return "\n".join(lines)


def ust_to_intermediate_prompt(
    ust_path: Path,
    style: str = "claudia_utau",
    tech: str = "natural",
    lang: str = "ja",
) -> str:
    """Converts an unparameterized .ust file into the Intermediate Format input prompt."""
    bpm, features = extract_ust_note_features(ust_path)
    return format_window_prompt(features, bpm=bpm, lang=lang, style=style, tech=tech)


def parse_intermediate_anchors(llm_text: str) -> Dict[int, Dict[str, Optional[str]]]:
    """
    Parses Claudia-style Intermediate Format lines:
      - id:1 | type:twin_overshoot | PBS:-45 | PBW:32,69,37 | PBY:30.8,29.4,
    or coordinate lines:
      - id:1 | anchors:[(-45,20) (-13,30.8) (56,29.4) (93,0)]
    into .ust Mode2 fields: `PBS`, `PBW`, `PBY` (Claudia trailing-comma convention, zero VBR).
    """
    parsed: Dict[int, Dict[str, Optional[str]]] = {}
    direct_re = re.compile(
        r"id\s*:\s*(\d+).*?PBS\s*:\s*([^\s|]+)\s*\|\s*PBW\s*:\s*([^\s|]+)\s*\|\s*PBY\s*:\s*([^\s|]*)"
    )
    anchor_re = re.compile(r"id\s*:\s*(\d+).*?(?:anchors|pts)\s*:\s*\[([^\]]+)\]")
    pt_re = re.compile(r"\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)")

    for line in llm_text.splitlines():
        md = direct_re.search(line)
        if md:
            nid = int(md.group(1))
            pbs_val = md.group(2).strip()
            pbw_val = md.group(3).strip()
            pby_val = md.group(4).strip()
            if pbs_val == "-" or pbw_val == "-":
                continue
            if pby_val in ("-", "None", ""):
                pby_val = None
            parsed[nid] = {
                "PBS": pbs_val,
                "PBW": pbw_val,
                "PBY": pby_val,
            }
            continue

        ma = anchor_re.search(line)
        if not ma:
            continue
        nid = int(ma.group(1))
        pts_str = ma.group(2)
        pts = [(float(px), float(py)) for px, py in pt_re.findall(pts_str)]
        if len(pts) < 2:
            continue

        cleaned = [pts[0]]
        for px, py in pts[1:]:
            if px < cleaned[-1][0] + 14.0:
                px = cleaned[-1][0] + 14.0
            cleaned.append((px, py))

        pbs = _fmt(cleaned[0][0])
        pbw_list = [_fmt(cleaned[j][0] - cleaned[j - 1][0]) for j in range(1, len(cleaned))]
        pby_vals = [cleaned[j][1] for j in range(1, len(cleaned))]

        if len(pby_vals) == 1 and abs(pby_vals[0]) < 0.05:
            pby_str = None
        elif abs(pby_vals[-1]) < 0.05:
            pby_str = ",".join(_fmt(y) for y in pby_vals[:-1]) + ","
        else:
            pby_str = ",".join(_fmt(y) for y in pby_vals)

        parsed[nid] = {
            "PBS": pbs,
            "PBW": ",".join(pbw_list),
            "PBY": pby_str,
        }
    return parsed


def sanitize_mode2_for_note(
    pbs_str: str,
    pbw_str: str,
    pby_str: Optional[str],
    dur_ms: int,
) -> Tuple[str, str, Optional[str]]:
    """
    Physical boundary sanitizer for LLM-predicted Mode2 parameters:
    1. Clamps `PBS` start offset to `[-120, 0]` ms;
    2. Ensures every `PBW` interval is `>= 12` ms and total span `pbs_x + sum(PBW) <= dur_ms + 35` ms;
    3. Enforces Claudia's trailing-comma convention (`len(pby_nums) == len(pbw) - 1`).
    """
    # Parse PBS
    pbs_y_suffix = ""
    if ";" in pbs_str:
        px_s, py_s = pbs_str.split(";", 1)
        try:
            pbs_x = float(px_s)
            py_f = float(py_s)
            if abs(py_f) >= 0.05:
                pbs_y_suffix = f";{_fmt(py_f)}"
        except ValueError:
            pbs_x = -45.0
    else:
        try:
            pbs_x = float(pbs_str)
        except ValueError:
            pbs_x = -45.0

    pbs_x = max(-120.0, min(0.0, pbs_x))
    pbs_clean = f"{_fmt(pbs_x)}{pbs_y_suffix}"

    # Parse PBW
    pbw_vals: List[float] = []
    for tok in pbw_str.split(","):
        t = tok.strip()
        if t:
            try:
                pbw_vals.append(max(12.0, float(t)))
            except ValueError:
                pass
    if not pbw_vals:
        pbw_vals = [min(89.0, max(30.0, dur_ms * 0.6))]

    max_span = max(45.0, float(dur_ms) - pbs_x + 25.0)
    total_w = sum(pbw_vals)
    if total_w > max_span and total_w > 0:
        scale = max_span / total_w
        pbw_vals = [max(12.0, round(w * scale)) for w in pbw_vals]

    pbw_clean = ",".join(_fmt(w) for w in pbw_vals)

    # Parse & align PBY
    if not pby_str or pby_str.strip() in ("-", ""):
        return pbs_clean, pbw_clean, None

    raw_pby = [t.strip() for t in pby_str.split(",")]
    while raw_pby and raw_pby[-1] == "":
        raw_pby.pop()

    pby_nums: List[float] = []
    for t in raw_pby:
        try:
            y_val = max(-120.0, min(120.0, float(t)))
            pby_nums.append(y_val)
        except ValueError:
            pby_nums.append(0.0)

    if not pby_nums or len(pbw_vals) <= 1:
        return pbs_clean, pbw_clean, None

    target_pby_len = len(pbw_vals) - 1
    if len(pby_nums) > target_pby_len:
        pby_nums = pby_nums[:target_pby_len]
    elif len(pby_nums) < target_pby_len:
        pby_nums.extend([0.0] * (target_pby_len - len(pby_nums)))

    if all(abs(y) < 0.05 for y in pby_nums):
        return pbs_clean, pbw_clean, None

    pby_clean = ",".join(_fmt(y) for y in pby_nums) + ","
    return pbs_clean, pbw_clean, pby_clean


def inject_intermediate_anchors_to_ust(
    ust_path: Optional[Path] = None,
    llm_output_text: Optional[str] = None,
    out_ust_path: Optional[Path] = None,
    sanitize: bool = True,
    *,
    in_ust_path: Optional[Path] = None,
    predicted_anchors: Optional[Dict[int, Dict[str, Optional[str]]]] = None,
    normalize_zh_lyrics: Optional[bool] = None,
) -> int:
    """
    Writes Claudia-style Mode2 pitch anchors (`PBS`, `PBW`, `PBY`) into `.ust` and strips any `VBR`.
    For Chinese `.ust` files, also normalizes raw Opencpop/GTSinger phoneme finals into standard
    Hanyu Pinyin (`u -> wu`, `ie -> ye`, `ian -> yan`, `i -> yi`, etc.) and sanitizes corrupted
    Shift-JIS header bytes so OpenUtau/UTAU CVVC & CVV phonemizers parse the file cleanly.
    """
    src_ust = in_ust_path if in_ust_path is not None else ust_path
    if src_ust is None or out_ust_path is None:
        raise ValueError("ust_path/in_ust_path and out_ust_path are required")
    is_zh = (
        bool(normalize_zh_lyrics)
        if normalize_zh_lyrics is not None
        else (_is_chinese_ust_path(src_ust) or _is_chinese_ust_path(out_ust_path))
    )
    # Use latin1 1-to-1 lossless byte pass-through when injecting ASCII Mode2 tags (PBS/PBW/PBY)
    # so non-ASCII bytes in Japanese Lyric=, ProjectName=, VoiceDir=, Tool1= are preserved bit-for-bit!
    text = src_ust.read_bytes().decode("latin1")
    enc = "utf-8" if is_zh else "latin1"
    blocks = parse_ust_blocks(text)
    pitch_map = (
        predicted_anchors
        if predicted_anchors is not None
        else parse_intermediate_anchors(llm_output_text or "")
    )

    bpm = 120.0
    for hdr, lines in blocks:
        if hdr == "[#SETTING]":
            for ln in lines:
                if ln.startswith("Tempo="):
                    try:
                        bpm = float(ln.split("=", 1)[1].strip())
                    except ValueError:
                        pass

    out_lines: List[str] = []
    note_idx = 0
    updated_count = 0

    for hdr, lines in blocks:
        if hdr:
            out_lines.append(hdr)
        if not re.match(r"^\[#\d+\]$", hdr):
            if hdr == "[#SETTING]" and is_zh:
                clean_setting: List[str] = []
                stem_name = out_ust_path.stem
                for ln in lines:
                    s_ln = ln.strip()
                    if s_ln.startswith("VoiceDir="):
                        clean_setting.append("VoiceDir=%VOICE%")
                    elif s_ln.startswith("ProjectName="):
                        clean_setting.append(f"ProjectName={stem_name}")
                    elif s_ln.startswith("OutFile="):
                        clean_setting.append(f"OutFile={stem_name}.wav")
                    elif s_ln.startswith("CacheDir="):
                        clean_setting.append(f"CacheDir={stem_name}.cache")
                    else:
                        # Strip any accidental non-ASCII mojibake in setting lines
                        clean_setting.append(s_ln.encode("ascii", errors="ignore").decode("ascii"))
                out_lines.extend(clean_setting)
            else:
                out_lines.extend(lines)
            continue

        ticks = 480
        raw_lyric_val = "R"
        for ln in lines:
            s_ln = ln.strip()
            if s_ln.startswith("Length="):
                try:
                    ticks = int(float(s_ln.split("=", 1)[1].strip()))
                except ValueError:
                    pass
            elif s_ln.startswith("Lyric="):
                raw_lyric_val = s_ln.split("=", 1)[1].strip()
        dur_ms = max(20, round(ticks / 480.0 * (60.0 / max(20.0, bpm)) * 1000.0))

        kept: List[str] = []
        for ln in lines:
            s_ln = ln.strip()
            if any(
                s_ln.startswith(k + "=")
                for k in ("PBS", "PBW", "PBY", "PBM", "VBR", "PBType", "PitchBend", "PBStart")
            ):
                continue
            if is_zh and s_ln.startswith("Lyric="):
                norm_lrc = normalize_zh_pinyin_lyric(raw_lyric_val)
                kept.append(f"Lyric={norm_lrc}")
            else:
                kept.append(ln)

        is_rest_note = is_pure_rest_lyric(raw_lyric_val)
        if (note_idx in pitch_map) and (not is_rest_note):
            p_info = pitch_map[note_idx]
            pbs_v = p_info.get("PBS") or "-45"
            pbw_v = p_info.get("PBW") or "89"
            pby_v = p_info.get("PBY")
            if sanitize:
                pbs_v, pbw_v, pby_v = sanitize_mode2_for_note(pbs_v, pbw_v, pby_v, dur_ms)
            kept.append(f"PBS={pbs_v}")
            kept.append(f"PBW={pbw_v}")
            if pby_v:
                kept.append(f"PBY={pby_v}")
            updated_count += 1
        else:
            out_lines.extend(kept)
            note_idx += 1
            continue

        out_lines.extend(kept)
        note_idx += 1

    final_str = "\r\n".join(out_lines) + "\r\n"
    out_ust_path.write_bytes(final_str.encode(enc, errors="replace"))
    return updated_count


def extract_ustx_note_features(ustx_path: Path) -> List[Tuple[str, float, List[UstNoteFeature]]]:
    """
    Reverse-extracts OpenUtau `.ustx` (YAML) projects into `(part_name, bpm, List[UstNoteFeature])`.
    Supports both:
    1. OpenUtau `pitch.data` control points (`[{x, y, shape}, ...]`);
    2. Freehand `pitd` pitch deviation curves (`curves: [{abbr: pitd, xs: [...], ys: [...]}]`),
       automatically converting them into Claudia-style Mode2 (`PBS`, `PBW`, `PBY`) anchors!
    """
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to parse .ustx files (pip install pyyaml)") from exc

    data = yaml.safe_load(ustx_path.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(data, dict):
        return []

    bpm = float(data.get("bpm", 120.0))
    tempos = data.get("tempos") or []
    if tempos and isinstance(tempos, list) and isinstance(tempos[0], dict):
        bpm = float(tempos[0].get("bpm", bpm))

    ms_per_tick = (60.0 / bpm) * 1000.0 / 480.0
    voice_parts = data.get("voice_parts") or []
    results: List[Tuple[str, float, List[UstNoteFeature]]] = []

    for p_idx, part in enumerate(voice_parts):
        if not isinstance(part, dict):
            continue
        raw_notes = part.get("notes") or []
        if len(raw_notes) < 4:
            continue

        part_name = str(part.get("name") or f"part{p_idx}").replace(" ", "_")

        # Parse optional freehand `pitd` curve (xs in ticks relative to part, ys in cents)
        pitd_map: Dict[int, float] = {}
        for c in part.get("curves") or []:
            if isinstance(c, dict) and c.get("abbr") == "pitd":
                xs = c.get("xs") or []
                ys = c.get("ys") or []
                for tx, cy in zip(xs, ys):
                    pitd_map[int(tx)] = float(cy)

        features: List[UstNoteFeature] = []
        note_idx = 0

        # Insert leading rest if part starts after tick 0
        first_pos = int(raw_notes[0].get("position", 0))
        if first_pos > 0:
            r_ticks = min(960, first_pos)
            features.append(
                UstNoteFeature(
                    idx=note_idx,
                    lyric="R",
                    cat="rest",
                    midi=0,
                    length_ticks=r_ticks,
                    dur_ms=max(40, round(r_ticks * ms_per_tick)),
                    d_prev="REST",
                    d_next="REST",
                    archetype="rest",
                )
            )
            note_idx += 1

        for i, rn in enumerate(raw_notes):
            pos = int(rn.get("position", 0))
            dur_ticks = max(15, int(rn.get("duration", 240)))
            dur_ms = max(25, round(dur_ticks * ms_per_tick))
            tone = int(rn.get("tone", 60))
            lyric = str(rn.get("lyric", "あ")).strip()

            # Check gap from previous note -> insert explicit rest `R`
            if i > 0:
                prev_end = int(raw_notes[i - 1].get("position", 0)) + int(
                    raw_notes[i - 1].get("duration", 240)
                )
                gap_ticks = pos - prev_end
                if gap_ticks >= 60:
                    features.append(
                        UstNoteFeature(
                            idx=note_idx,
                            lyric="R",
                            cat="rest",
                            midi=0,
                            length_ticks=gap_ticks,
                            dur_ms=max(30, round(gap_ticks * ms_per_tick)),
                            d_prev="REST",
                            d_next="REST",
                            archetype="rest",
                        )
                    )
                    note_idx += 1

            cat = infer_lyric_category(lyric)
            if cat == "rest":
                features.append(
                    UstNoteFeature(
                        idx=note_idx,
                        lyric="R",
                        cat="rest",
                        midi=0,
                        length_ticks=dur_ticks,
                        dur_ms=dur_ms,
                        d_prev="REST",
                        d_next="REST",
                        archetype="rest",
                    )
                )
                note_idx += 1
                continue

            pitch_obj = rn.get("pitch") or {}
            pts = pitch_obj.get("data") or []
            pbs_norm = "-45"
            pbw_norm = "89"
            pby_norm: Optional[str] = None

            if len(pts) >= 2:
                xs_ms = [float(p.get("x", 0.0)) for p in pts]
                ys_tenth = [float(p.get("y", 0.0)) for p in pts]

                # If freehand `pitd` curve exists on this note and control points are flat, sample `pitd`
                has_custom_pts = len(pts) > 2 or any(abs(y) >= 0.5 for y in ys_tenth[1:])
                if not has_custom_pts and pitd_map:
                    # Sample pitd curve inside [-45ms, min(dur_ms, 600ms)]
                    sample_ticks = range(pos - 30, pos + dur_ticks, 15)
                    sampled_xy: List[Tuple[float, float]] = []
                    for st in sample_ticks:
                        nearest_t = round(st / 5.0) * 5
                        val_cents = pitd_map.get(nearest_t, 0.0)
                        rel_ms = (st - pos) * ms_per_tick
                        sampled_xy.append((rel_ms, val_cents / 10.0))
                    if sampled_xy and max(abs(v) for _, v in sampled_xy) >= 2.0:
                        # Extract attack peak/scoop in [-40ms, +110ms]
                        atk_pts = [(xm, ym) for xm, ym in sampled_xy if -45.0 <= xm <= 115.0]
                        if atk_pts:
                            peak_x, peak_y = max(atk_pts, key=lambda kv: abs(kv[1]))
                            if abs(peak_y) >= 3.5:
                                w1 = max(20.0, round(peak_x - (-45.0)))
                                w2 = 32.0
                                w3 = 38.0
                                pbs_norm = "-45"
                                pbw_norm = f"{_fmt(w1)},{_fmt(w2)},{_fmt(w3)}"
                                pby_norm = f"{_fmt(peak_y)},{_fmt(peak_y * 0.88)},"

                if has_custom_pts:
                    x0, y0 = xs_ms[0], ys_tenth[0]
                    pbs_norm = _fmt(x0) if abs(y0) < 0.5 else f"{_fmt(x0)};{_fmt(y0)}"
                    pbw_list = [max(12.0, xs_ms[k] - xs_ms[k - 1]) for k in range(1, len(xs_ms))]
                    pbw_norm = ",".join(_fmt(w) for w in pbw_list)
                    pby_vals = ys_tenth[1:]
                    if len(pby_vals) == 1 and abs(pby_vals[0]) < 0.5:
                        pby_norm = None
                    elif abs(pby_vals[-1]) < 0.5:
                        pby_norm = ",".join(_fmt(y) for y in pby_vals[:-1]) + ","
                    else:
                        pby_norm = ",".join(_fmt(y) for y in pby_vals) + ","

            pbs_clean, pbw_clean, pby_clean = sanitize_mode2_for_note(
                pbs_norm, pbw_norm, pby_norm, dur_ms
            )
            arch = classify_mode2_archetype(lyric, pbs_clean, pbw_clean, pby_clean)

            features.append(
                UstNoteFeature(
                    idx=note_idx,
                    lyric=lyric,
                    cat=cat,
                    midi=tone,
                    length_ticks=dur_ticks,
                    dur_ms=dur_ms,
                    d_prev="REST",
                    d_next="REST",
                    archetype=arch,
                    pbs=pbs_clean,
                    pbw=pbw_clean,
                    pby=pby_clean,
                )
            )
            note_idx += 1

        compute_pitch_intervals(features)
        results.append((part_name, bpm, features))

    return results

