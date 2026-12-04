"""
Claudia-Style Pitch Intermediate Representation (Pitch-IR) Extractor & Converter.

Learned directly from the user's golden reference `Claudia lyric.ust` (`UST Version1.2`, `Mode2=True`,
`VoiceDir=%VOICE%紅鏡緋色edge`):
1. Mora-Accurate Note Segmentation & VCV Lyric Splicing:
   - In Japanese (`lang="ja"`), segments words strictly by phoneme moras (`CV`, `V`, `N`), supporting
     IPA long vowels (`aː`, `eː`, `oː`, `ɯː`, `iː`) so multi-mora words (`最 -> さ, い`, `幕 -> ま, く`,
     `フレーバー -> ふ, れ, ば`) never collapse or drop syllables.
   - Absorbs GTSinger's short glissando ornament sub-notes (`< 260ms`) into the parent mora note so
     glissandos/flips are expressed as rich `PBS/PBW/PBY` pitch curves instead of chopping syllables!
   - Formats Japanese lyrics in authentic VCV (`- か`, `a ぼ`, `o そ`, `o い`) plus phrase-end breath
     release notes (`o R`, `i R`, `u R`, `a R`, `e R`) matching `Claudia lyric.ust`.
2. Claudia-Style Mode2 Pitch Anchor Grammar (Strictly ZERO `VBR`):
   - Focuses expressive anchors on the PreUtterance & Attack Window `[-85ms, +110ms]` using
     `Claudia lyric.ust`'s signature **Twin-Shelf (`PBW=w1,w2,w3`, `PBY=y1,y2,`)** geometry so vocal
     flips, scoops, and overshoots sound crisp and vivid in UTAU resamplers, then locks the vowel core
     cleanly to `0` (trailing comma `,` in `PBY`).
   - Preserves intra-note glissandos and draws natural tail vibrato on long sustained notes (`>= 500ms`)
     directly via Mode2 cosine peak/trough anchors without enabling mechanical `VBR`.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
try:
    import parselmouth  # type: ignore
except ImportError:
    parselmouth = None  # type: ignore[assignment]
try:
    import soundfile as sf  # type: ignore
except ImportError:
    sf = None  # type: ignore[assignment]
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt, find_peaks


UNVOICED_PHONEMES = {
    "<AP>", "<SP>", "AP", "SP", "sil", "pau", "br",
    "p", "t", "k", "f", "s", "sh", "x", "q", "c", "ch", "z", "zh", "h",
    "ts", "hy", "ky", "py", "ty", "sy", "cl", "Q", "ɕ", "tɕ", "ɸ", "ç", "ʔ",
    "b", "d", "g", "ɡ", "j", "dʑ", "dz",
}

JA_VOWEL_BASE = {
    "a": "a", "aː": "a",
    "i": "i", "iː": "i",
    "u": "u", "uː": "u", "ɯ": "u", "ɯː": "u",
    "e": "e", "eː": "e",
    "o": "o", "oː": "o",
}

JA_VOWEL_HIRA = {
    "a": "あ", "i": "い", "u": "う", "e": "え", "o": "お", "n": "ん",
}

JA_CV_HIRA = {
    ("k", "a"): "か", ("k", "i"): "き", ("k", "u"): "く", ("k", "e"): "け", ("k", "o"): "こ",
    ("ky", "a"): "きゃ", ("ky", "u"): "きゅ", ("ky", "o"): "きょ",
    ("g", "a"): "が", ("g", "i"): "ぎ", ("g", "u"): "ぐ", ("g", "e"): "げ", ("g", "o"): "ご",
    ("ɡ", "a"): "が", ("ɡ", "i"): "ぎ", ("ɡ", "u"): "ぐ", ("ɡ", "e"): "げ", ("ɡ", "o"): "ご",
    ("gy", "a"): "ぎゃ", ("gy", "u"): "ぎゅ", ("gy", "o"): "ぎょ",
    ("s", "a"): "さ", ("s", "i"): "し", ("s", "u"): "す", ("s", "e"): "せ", ("s", "o"): "そ",
    ("sh", "a"): "しゃ", ("sh", "i"): "し", ("sh", "u"): "しゅ", ("sh", "e"): "しぇ", ("sh", "o"): "しょ",
    ("ɕ", "a"): "しゃ", ("ɕ", "i"): "し", ("ɕ", "u"): "しゅ", ("ɕ", "e"): "しぇ", ("ɕ", "o"): "しょ",
    ("z", "a"): "ざ", ("z", "i"): "じ", ("z", "u"): "ず", ("z", "e"): "ぜ", ("z", "o"): "ぞ",
    ("dz", "a"): "ざ", ("dz", "i"): "じ", ("dz", "u"): "ず", ("dz", "e"): "ぜ", ("dz", "o"): "ぞ",
    ("ʑ", "a"): "じゃ", ("ʑ", "i"): "じ", ("ʑ", "u"): "じゅ", ("ʑ", "e"): "じぇ", ("ʑ", "o"): "じょ",
    ("dʑ", "a"): "じゃ", ("dʑ", "i"): "じ", ("dʑ", "u"): "じゅ", ("dʑ", "e"): "じぇ", ("dʑ", "o"): "じょ",
    ("j", "a"): "や", ("j", "i"): "い", ("j", "u"): "ゆ", ("j", "e"): "いぇ", ("j", "o"): "よ",
    ("t", "a"): "た", ("t", "i"): "ち", ("t", "u"): "つ", ("t", "e"): "て", ("t", "o"): "と",
    ("ty", "a"): "ちゃ", ("ty", "u"): "ちゅ", ("ty", "o"): "ちょ",
    ("ch", "a"): "ちゃ", ("ch", "i"): "ち", ("ch", "u"): "ちゅ", ("ch", "e"): "ちぇ", ("ch", "o"): "ちょ",
    ("tɕ", "a"): "ちゃ", ("tɕ", "i"): "ち", ("tɕ", "u"): "ちゅ", ("tɕ", "e"): "ちぇ", ("tɕ", "o"): "ちょ",
    ("ts", "a"): "つぁ", ("ts", "i"): "つぃ", ("ts", "u"): "つ", ("ts", "e"): "つぇ", ("ts", "o"): "つぉ",
    ("d", "a"): "だ", ("d", "i"): "ぢ", ("d", "u"): "づ", ("d", "e"): "で", ("d", "o"): "ど",
    ("n", "a"): "な", ("n", "i"): "に", ("n", "u"): "ぬ", ("n", "e"): "ね", ("n", "o"): "の",
    ("ɲ", "a"): "にゃ", ("ɲ", "i"): "に", ("ɲ", "u"): "にゅ", ("ɲ", "o"): "にょ",
    ("ny", "a"): "にゃ", ("ny", "u"): "にゅ", ("ny", "o"): "にょ",
    ("h", "a"): "は", ("h", "i"): "ひ", ("h", "u"): "ふ", ("h", "e"): "へ", ("h", "o"): "ほ",
    ("ç", "a"): "ひゃ", ("ç", "i"): "ひ", ("ç", "u"): "ひゅ", ("ç", "o"): "ひょ",
    ("hy", "a"): "ひゃ", ("hy", "u"): "ひゅ", ("hy", "o"): "ひょ",
    ("f", "a"): "ふぁ", ("f", "i"): "ふぃ", ("f", "u"): "ふ", ("f", "e"): "ふぇ", ("f", "o"): "ふぉ",
    ("ɸ", "a"): "ふぁ", ("ɸ", "i"): "ふぃ", ("ɸ", "u"): "ふ", ("ɸ", "e"): "ふぇ", ("ɸ", "o"): "ふぉ",
    ("b", "a"): "ば", ("b", "i"): "び", ("b", "u"): "ぶ", ("b", "e"): "べ", ("b", "o"): "ぼ",
    ("by", "a"): "びゃ", ("by", "u"): "びゅ", ("by", "o"): "びょ",
    ("p", "a"): "ぱ", ("p", "i"): "ぴ", ("p", "u"): "ぷ", ("p", "e"): "ぺ", ("p", "o"): "ぽ",
    ("py", "a"): "ぴゃ", ("py", "u"): "ぴゅ", ("py", "o"): "ぴょ",
    ("m", "a"): "ま", ("m", "i"): "み", ("m", "u"): "む", ("m", "e"): "め", ("m", "o"): "も",
    ("my", "a"): "みゃ", ("my", "u"): "みゅ", ("my", "o"): "みょ",
    ("y", "a"): "や", ("y", "u"): "ゆ", ("y", "o"): "よ",
    ("j_glide", "a"): "や", ("j_glide", "u"): "ゆ", ("j_glide", "o"): "よ",
    ("r", "a"): "ら", ("r", "i"): "り", ("r", "u"): "る", ("r", "e"): "れ", ("r", "o"): "ろ",
    ("ɾ", "a"): "ら", ("ɾ", "i"): "り", ("ɾ", "u"): "る", ("ɾ", "e"): "れ", ("ɾ", "o"): "ろ",
    ("ry", "a"): "りゃ", ("ry", "u"): "りゅ", ("ry", "o"): "りょ",
    ("w", "a"): "わ", ("w", "i"): "うぃ", ("w", "e"): "うぇ", ("w", "o"): "を",
    ("v", "a"): "ヴぁ", ("v", "i"): "ヴぃ", ("v", "u"): "ヴ", ("v", "e"): "ヴぇ", ("v", "o"): "ヴぉ",
}

KANA_TO_VOWEL: Dict[str, str] = {}
for (_c, _v), _kana in JA_CV_HIRA.items():
    KANA_TO_VOWEL[_kana] = _v
for _v, _kana in JA_VOWEL_HIRA.items():
    KANA_TO_VOWEL[_kana] = _v


def get_kana_vowel(kana: str) -> str:
    """Returns the trailing vowel ('a','i','u','e','o','n') of a Hiragana mora for VCV chaining."""
    kana = kana.strip()
    if not kana:
        return "a"
    if kana in KANA_TO_VOWEL:
        return KANA_TO_VOWEL[kana]
    last_ch = kana[-1]
    small_map = {"ゃ": "a", "ゅ": "u", "ょ": "o", "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o"}
    if last_ch in small_map:
        return small_map[last_ch]
    for k, v in KANA_TO_VOWEL.items():
        if len(k) == 1 and k == last_ch:
            return v
    return "a"


@dataclass
class MoraSpan:
    """Single Japanese mora with its exact phoneme time span and trailing vowel."""
    kana: str
    vowel: str
    start_s: float
    end_s: float
    phs: List[str]
    ph_starts: List[float]
    ph_ends: List[float]


def segment_ja_phonemes_to_moras(
    phs: List[str],
    ph_starts: List[float],
    ph_ends: List[float],
    w_start: float,
    w_end: float,
) -> List[MoraSpan]:
    """Segments a Japanese word's phoneme sequence into timed Hiragana moras."""
    moras: List[MoraSpan] = []
    i = 0
    n = len(phs)
    pending_cl_start: Optional[float] = None
    pending_cl_phs: List[str] = []
    pending_cl_s: List[float] = []
    pending_cl_e: List[float] = []

    while i < n:
        p = phs[i]
        ps = ph_starts[i] if i < len(ph_starts) else w_start
        pe = ph_ends[i] if i < len(ph_ends) else w_end

        if p in ("<AP>", "<SP>", "AP", "SP", "sil", "pau"):
            i += 1
            continue

        if p in ("cl", "Q", "ʔ"):
            if pending_cl_start is None:
                pending_cl_start = ps
            pending_cl_phs.append(p)
            pending_cl_s.append(ps)
            pending_cl_e.append(pe)
            i += 1
            continue

        if p in ("N", "ɴ", "ŋ"):
            s_val = pending_cl_start if pending_cl_start is not None else ps
            moras.append(
                MoraSpan(
                    kana="ん",
                    vowel="n",
                    start_s=s_val,
                    end_s=pe,
                    phs=pending_cl_phs + [p],
                    ph_starts=pending_cl_s + [ps],
                    ph_ends=pending_cl_e + [pe],
                )
            )
            pending_cl_start, pending_cl_phs, pending_cl_s, pending_cl_e = None, [], [], []
            i += 1
            continue

        v_base = JA_VOWEL_BASE.get(p)
        if v_base is not None:
            s_val = pending_cl_start if pending_cl_start is not None else ps
            kana = JA_VOWEL_HIRA[v_base]
            moras.append(
                MoraSpan(
                    kana=kana,
                    vowel=v_base,
                    start_s=s_val,
                    end_s=pe,
                    phs=pending_cl_phs + [p],
                    ph_starts=pending_cl_s + [ps],
                    ph_ends=pending_cl_e + [pe],
                )
            )
            pending_cl_start, pending_cl_phs, pending_cl_s, pending_cl_e = None, [], [], []
            i += 1
            continue

        # Consonant + next Vowel
        if i + 1 < n and phs[i + 1] in JA_VOWEL_BASE:
            v_raw = phs[i + 1]
            v_next = JA_VOWEL_BASE[v_raw]
            pe_next = ph_ends[i + 1] if (i + 1) < len(ph_ends) else w_end
            ps_next = ph_starts[i + 1] if (i + 1) < len(ph_starts) else pe
            c_clean = p.rstrip("ː")
            kana = JA_CV_HIRA.get((c_clean, v_next))
            if kana is None and c_clean == "j":
                kana = JA_CV_HIRA.get(("j_glide", v_next), "や")
            if kana is None:
                kana = JA_VOWEL_HIRA[v_next]
            s_val = pending_cl_start if pending_cl_start is not None else ps
            moras.append(
                MoraSpan(
                    kana=kana,
                    vowel=v_next,
                    start_s=s_val,
                    end_s=pe_next,
                    phs=pending_cl_phs + [p, v_raw],
                    ph_starts=pending_cl_s + [ps, ps_next],
                    ph_ends=pending_cl_e + [pe, pe_next],
                )
            )
            pending_cl_start, pending_cl_phs, pending_cl_s, pending_cl_e = None, [], [], []
            i += 2
            continue

        i += 1

    if not moras:
        moras.append(
            MoraSpan(
                kana="あ",
                vowel="a",
                start_s=w_start,
                end_s=w_end,
                phs=phs,
                ph_starts=ph_starts,
                ph_ends=ph_ends,
            )
        )
    else:
        moras[0].start_s = w_start
        moras[-1].end_s = w_end
    return moras


@dataclass
class Mode2Point:
    """Single pitch anchor point in the Intermediate Format (and UTAU Mode2)."""
    x_ms: float          # Time offset relative to note onset in ms
    y_tenth_semi: float  # Pitch offset relative to note MIDI in 0.1 semitones (10 cents)
    shape: str = ""      # "" (cosine S-curve), "s" (linear), "r" (ease-out), "j" (ease-in)


@dataclass
class NoteSegment:
    """Normalized musical note in the Intermediate Format & UTAU Mode2."""
    idx: int
    lyric: str
    ust_lyric: str          # VCV lyric forJA (e.g. "- さ", "a い", "o R") or Pinyin for ZH
    ust_lyric_cv: str       # Plain CV lyric (e.g. "さ", "い", "R")
    vowel: str              # Trailing vowel ('a','i','u','e','o','n') for VCV chaining
    phonemes: List[str]
    ph_starts: List[float]
    ph_ends: List[float]
    midi: int
    start_s: float
    end_s: float
    score_dur_s: float
    tech_flags: Dict[str, int]
    is_rest: bool = False
    is_breath_release: bool = False  # True for "<vowel> R" phrase-end release notes
    velocity: int = 100
    pbs_x: Optional[float] = -45.0
    pbs_y: Optional[float] = None    # None means omit `;y` in `PBS=-45` (Claudia style!)
    pbw: List[float] = None
    pby: Optional[List[float]] = None  # None means omit `PBY=` line; trailing 0 rendered as trailing comma `,`
    pbm: Optional[List[str]] = None
    points: List[Mode2Point] = None  # Full explicit points (including start & final 0) for curve reconstruction
    archetype: str = "portamento"    # "portamento" | "early_glide" | "twin_scoop" | "twin_overshoot" | "double_turn" | "multi_expressive"
    vibrato: None = None             # Strictly None (VBR never used)

    @property
    def dur_s(self) -> float:
        return max(0.02, self.end_s - self.start_s)

    @property
    def dur_ms(self) -> float:
        return self.dur_s * 1000.0


def extract_musicxml_tempo(json_path: Path) -> Optional[float]:
    """Reads the exact score BPM `<sound tempo='...'/>` from the companion `0000.musicxml` if present."""
    xml_path = json_path.with_suffix(".musicxml")
    if not xml_path.exists():
        return None
    try:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
        for snd in root.iter("sound"):
            t_val = snd.attrib.get("tempo")
            if t_val is not None:
                return float(t_val)
        for pm in root.iter("per-minute"):
            if pm.text:
                return float(pm.text.strip())
    except Exception:
        pass
    return None


def _dominant_midi_in_span(
    span_start: float,
    span_end: float,
    n_pitches: List[int],
    n_starts: List[float],
    n_ends: List[float],
    fallback_midi: int = 60,
) -> int:
    """
    Finds the structural target MIDI pitch for a mora span `[span_start, span_end]`.
    Prefers the sub-note covering the second half (vowel steady state) of the mora so
    onset glissando grace-notes (like 59->55 on 'コ' or 57->53 on 'ス') do not hijack `NoteNum`!
    """
    core_start = span_start + 0.30 * (span_end - span_start)
    best_midi = fallback_midi
    best_overlap = -1.0

    for p, s, e in zip(n_pitches, n_starts, n_ends):
        if p <= 0:
            continue
        ov = max(0.0, min(span_end, e) - max(core_start, s))
        if ov > best_overlap:
            best_overlap = ov
            best_midi = p

    if best_overlap <= 0.005:
        for p, s, e in zip(n_pitches, n_starts, n_ends):
            if p <= 0:
                continue
            ov = max(0.0, min(span_end, e) - max(span_start, s))
            if ov > best_overlap:
                best_overlap = ov
                best_midi = p

    return best_midi


def parse_gtsinger_json(json_path: Path, lang: str = "auto") -> Tuple[List[NoteSegment], Dict[str, Any]]:
    """
    Parses GTSinger JSON into a clean, mora-aligned `NoteSegment` sequence.
    Fixes:
    1. Multi-mora Japanese words (`最`, `幕`, `フレーバー`) are split cleanly by mora boundaries.
    2. Mislabeled voiced `<SP>` blocks (where `note > 0` inside a word like `ステ <SP> ジ`) are
       merged into the preceding voiced note instead of cutting the word with a Rest.
    3. Short glissando ornament sub-notes (`< 280ms`) stay inside their parent mora note so their
       pitch movement becomes an expressive `Claudia`-style `PBS/PBW/PBY` curve!
    4. Applies authentic `Claudia lyric.ust` VCV lyrics (`- か`, `a ぼ`, `o R`) for Japanese.
    """
    raw_words = json.loads(json_path.read_text(encoding="utf-8"))
    if lang == "auto":
        path_str = str(json_path).lower()
        lang = "ja" if ("japanese" in path_str or "ja-" in path_str) else "zh"

    xml_bpm = extract_musicxml_tempo(json_path)
    meta_style: Dict[str, Any] = {
        "singing_method": "pop",
        "pace": "moderate",
        "range": "medium",
        "emotion": "neutral",
        "lang": lang,
        "xml_bpm": xml_bpm,
    }

    notes: List[NoteSegment] = []
    idx = 0
    last_voiced_midi = 60

    for w_idx, w in enumerate(raw_words):
        if w_idx == 0:
            for k in ("singing_method", "pace", "range", "emotion"):
                if k in w:
                    meta_style[k] = str(w[k])

        word_str = str(w.get("word", "")).strip()
        n_pitches = [int(p) for p in w.get("note", [0])]
        n_starts = [float(x) for x in w.get("note_start", [w.get("start_time", 0.0)])]
        n_ends = [float(x) for x in w.get("note_end", [w.get("end_time", 0.0)])]
        n_durs = [float(x) for x in w.get("note_dur", [n_ends[0] - n_starts[0]])]

        phs = [str(p) for p in w.get("ph", [])]
        ph_starts = [float(x) for x in w.get("ph_start", [])]
        ph_ends = [float(x) for x in w.get("ph_end", [])]

        def _has_flag(key: str) -> int:
            vals = w.get(key, [])
            return 1 if any(str(v) != "0" for v in vals) else 0

        tech_flags = {
            "mix": _has_flag("mix"),
            "falsetto": _has_flag("falsetto"),
            "breathy": _has_flag("breathy"),
            "pharyngeal": _has_flag("pharyngeal"),
            "glissando": _has_flag("glissando"),
            "vibrato": _has_flag("vibrato"),
        }

        s_t = float(w.get("start_time", n_starts[0] if n_starts else 0.0))
        e_t = float(w.get("end_time", n_ends[-1] if n_ends else s_t))
        total_score_dur = float(sum(n_durs)) if n_durs else (e_t - s_t)

        # Check for mislabeled voiced `<SP>` (e.g. Heartful Song word 7 `<SP>` with note=[58] inside "ステージ")
        if word_str in ("<SP>", "SP") and len(n_pitches) == 1 and n_pitches[0] > 0 and notes and not notes[-1].is_rest:
            notes[-1].end_s = e_t
            notes[-1].score_dur_s += max(0.02, total_score_dur)
            continue

        is_word_rest = (
            word_str in ("<AP>", "<SP>", "", "R")
            or len(n_pitches) == 0
            or all(p <= 0 for p in n_pitches)
        )

        if is_word_rest:
            if e_t - s_t > 0.020:
                if notes and notes[-1].is_rest:
                    notes[-1].end_s = e_t
                    notes[-1].score_dur_s += max(0.02, total_score_dur)
                else:
                    notes.append(
                        NoteSegment(
                            idx=idx,
                            lyric="R",
                            ust_lyric="R",
                            ust_lyric_cv="R",
                            vowel="R",
                            phonemes=phs,
                            ph_starts=ph_starts,
                            ph_ends=ph_ends,
                            midi=last_voiced_midi,
                            start_s=s_t,
                            end_s=e_t,
                            score_dur_s=max(0.02, total_score_dur),
                            tech_flags={k: 0 for k in tech_flags},
                            is_rest=True,
                        )
                    )
                    idx += 1
            continue

        # Look ahead at next word's first voiced MIDI to filter out <115ms tail bleed
        next_word_midi: Optional[int] = None
        if w_idx + 1 < len(raw_words):
            nw_pitches = [int(p) for p in raw_words[w_idx + 1].get("note", [0]) if int(p) > 0]
            if nw_pitches:
                next_word_midi = nw_pitches[0]

        cleaned_pitches, cleaned_starts, cleaned_ends, cleaned_durs = [], [], [], []
        for p, ns, ne, nd in zip(n_pitches, n_starts, n_ends, n_durs):
            if p <= 0 or (ne - ns) <= 0.005:
                continue
            cleaned_pitches.append(p)
            cleaned_starts.append(ns)
            cleaned_ends.append(ne)
            cleaned_durs.append(nd)

        if not cleaned_pitches:
            continue

        # Strip <115ms boundary bleed from previous or next word
        if (
            len(cleaned_pitches) > 1
            and (cleaned_ends[0] - cleaned_starts[0]) < 0.115
            and cleaned_pitches[0] == last_voiced_midi
        ):
            cleaned_starts[1] = cleaned_starts[0]
            cleaned_durs[1] += cleaned_durs[0]
            cleaned_pitches.pop(0)
            cleaned_starts.pop(0)
            cleaned_ends.pop(0)
            cleaned_durs.pop(0)

        if (
            len(cleaned_pitches) > 1
            and (cleaned_ends[-1] - cleaned_starts[-1]) < 0.115
            and (next_word_midi is None or cleaned_pitches[-1] == next_word_midi)
        ):
            cleaned_ends[-2] = cleaned_ends[-1]
            cleaned_durs[-2] += cleaned_durs[-1]
            cleaned_pitches.pop(-1)
            cleaned_starts.pop(-1)
            cleaned_ends.pop(-1)
            cleaned_durs.pop(-1)

        if lang == "ja":
            mora_spans = segment_ja_phonemes_to_moras(phs, ph_starts, ph_ends, s_t, e_t)
            total_w_dur = max(0.05, e_t - s_t)

            for m_i, m_span in enumerate(mora_spans):
                m_dur = max(0.04, m_span.end_s - m_span.start_s)
                m_score_dur = max(0.04, total_score_dur * (m_dur / total_w_dur))

                # Check if this single mora has a genuine 2-note structural split
                # (ONLY if mora is >= 700ms AND has 2 distinct sub-notes each >= 330ms inside it,
                #  like the phrase-ending "し -> い" 57 -> 53 at the end of First Love!)
                overlapping_subs = []
                for p, ns, ne, nd in zip(cleaned_pitches, cleaned_starts, cleaned_ends, cleaned_durs):
                    ov_s = max(m_span.start_s, ns)
                    ov_e = min(m_span.end_s, ne)
                    if ov_e - ov_s >= 0.33:
                        if overlapping_subs and overlapping_subs[-1]["midi"] == p:
                            overlapping_subs[-1]["end"] = ov_e
                        else:
                            overlapping_subs.append({"midi": p, "start": ov_s, "end": ov_e})

                if len(mora_spans) == 1 and len(overlapping_subs) >= 2 and (m_span.end_s - m_span.start_s) >= 0.72:
                    # Genuine long two-note melisma on a single mora (e.g. phrase-end "し (57) -> い (53)")
                    overlapping_subs[0]["start"] = m_span.start_s
                    overlapping_subs[-1]["end"] = m_span.end_s
                    for sub_k, sub_item in enumerate(overlapping_subs):
                        sub_dur = max(0.05, sub_item["end"] - sub_item["start"])
                        sub_score = max(0.05, m_score_dur * (sub_dur / m_dur))
                        cv_kana = m_span.kana if sub_k == 0 else JA_VOWEL_HIRA.get(m_span.vowel, "あ")
                        notes.append(
                            NoteSegment(
                                idx=idx,
                                lyric=word_str if sub_k == 0 else cv_kana,
                                ust_lyric=cv_kana,
                                ust_lyric_cv=cv_kana if sub_k == 0 else "+",
                                vowel=m_span.vowel,
                                phonemes=m_span.phs if sub_k == 0 else [m_span.phs[-1]],
                                ph_starts=m_span.ph_starts if sub_k == 0 else [sub_item["start"]],
                                ph_ends=m_span.ph_ends if sub_k == 0 else [sub_item["end"]],
                                midi=sub_item["midi"],
                                start_s=sub_item["start"],
                                end_s=sub_item["end"],
                                score_dur_s=sub_score,
                                tech_flags=tech_flags.copy(),
                                is_rest=False,
                            )
                        )
                        last_voiced_midi = sub_item["midi"]
                        idx += 1
                else:
                    # 1 Mora = 1 Clean Note! Any glissando/scoop sub-note is kept inside the F0 curve!
                    dom_midi = _dominant_midi_in_span(
                        m_span.start_s, m_span.end_s, cleaned_pitches, cleaned_starts, cleaned_ends, last_voiced_midi
                    )
                    notes.append(
                        NoteSegment(
                            idx=idx,
                            lyric=word_str if len(mora_spans) == 1 else f"{word_str}[{m_span.kana}]",
                            ust_lyric=m_span.kana,
                            ust_lyric_cv=m_span.kana,
                            vowel=m_span.vowel,
                            phonemes=m_span.phs,
                            ph_starts=m_span.ph_starts,
                            ph_ends=m_span.ph_ends,
                            midi=dom_midi,
                            start_s=m_span.start_s,
                            end_s=m_span.end_s,
                            score_dur_s=m_score_dur,
                            tech_flags=tech_flags.copy(),
                            is_rest=False,
                        )
                    )
                    last_voiced_midi = dom_midi
                    idx += 1
        else:
            # Chinese: 1 Character = 1 Syllable Note (unless non-glissando melisma >= 320ms per note)
            pinyin_str = "".join([p for p in phs if p not in ("<AP>", "<SP>")])
            u_lrc = pinyin_str if pinyin_str else word_str
            dom_midi = _dominant_midi_in_span(
                s_t, e_t, cleaned_pitches, cleaned_starts, cleaned_ends, last_voiced_midi
            )
            notes.append(
                NoteSegment(
                    idx=idx,
                    lyric=word_str,
                    ust_lyric=u_lrc,
                    ust_lyric_cv=u_lrc,
                    vowel="a",
                    phonemes=phs,
                    ph_starts=ph_starts,
                    ph_ends=ph_ends,
                    midi=dom_midi,
                    start_s=s_t,
                    end_s=e_t,
                    score_dur_s=max(0.04, total_score_dur),
                    tech_flags=tech_flags.copy(),
                    is_rest=False,
                )
            )
            last_voiced_midi = dom_midi
            idx += 1

    # Post-pass for Japanese:
    # 1. Insert Claudia-style `<prev_vowel> R` breath release notes at phrase endings (when Rest >= 220ms)
    # 2. Format `ust_lyric` into authentic VCV (`- か`, `a ぼ`, `o そ`, `o R`) matching `Claudia lyric.ust`!
    if lang == "ja":
        expanded_notes: List[NoteSegment] = []
        for i, n in enumerate(notes):
            if n.is_rest and i > 0 and not notes[i - 1].is_rest and n.dur_s >= 0.22:
                prev_v = notes[i - 1].vowel
                prev_m = notes[i - 1].midi
                rel_dur = min(0.16, 0.45 * n.dur_s)
                rel_score = min(0.16, 0.45 * n.score_dur_s)
                rel_note = NoteSegment(
                    idx=0,
                    lyric=f"{prev_v} R",
                    ust_lyric=f"{prev_v} R",
                    ust_lyric_cv="R",
                    vowel="R",
                    phonemes=["R"],
                    ph_starts=[n.start_s],
                    ph_ends=[n.start_s + rel_dur],
                    midi=prev_m,
                    start_s=n.start_s,
                    end_s=n.start_s + rel_dur,
                    score_dur_s=rel_score,
                    tech_flags={k: 0 for k in n.tech_flags},
                    is_rest=False,
                    is_breath_release=True,
                    pbs_x=None,
                    pbs_y=None,
                    pbw=[],
                    pby=None,
                )
                expanded_notes.append(rel_note)
                n.start_s += rel_dur
                n.score_dur_s = max(0.04, n.score_dur_s - rel_score)
            expanded_notes.append(n)
        notes = expanded_notes

        prev_vowel = "R"
        for new_idx, n in enumerate(notes):
            n.idx = new_idx
            if n.is_rest:
                n.ust_lyric = "R"
                prev_vowel = "R"
            elif n.is_breath_release:
                prev_vowel = "R"
            else:
                prefix = "-" if prev_vowel == "R" else prev_vowel
                n.ust_lyric = f"{prefix} {n.ust_lyric_cv if n.ust_lyric_cv != '+' else JA_VOWEL_HIRA.get(n.vowel, 'あ')}"
                prev_vowel = n.vowel

    return notes, meta_style


def extract_score_guided_f0(
    wav_path: Path,
    notes: List[NoteSegment],
    frame_ms: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts F0 at `frame_ms` resolution using Praat AC, guided by the musical score range."""
    audio, sr = sf.read(str(wav_path), dtype="float64")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    voiced_midis = [n.midi for n in notes if not n.is_rest and not n.is_breath_release and n.midi > 0]
    min_midi = max(36, min(voiced_midis) - 9) if voiced_midis else 45
    max_midi = min(96, max(voiced_midis) + 9) if voiced_midis else 84
    f0_floor = 440.0 * (2.0 ** ((min_midi - 69.0) / 12.0))
    f0_ceil = 440.0 * (2.0 ** ((max_midi - 69.0) / 12.0))

    dur_s = len(audio) / float(sr)
    dt = frame_ms / 1000.0
    times_s = np.arange(0.0, dur_s, dt)
    T = len(times_s)

    snd = parselmouth.Sound(audio, sampling_frequency=sr)
    pitch_obj = snd.to_pitch_ac(
        time_step=dt,
        pitch_floor=f0_floor,
        pitch_ceiling=f0_ceil,
        very_accurate=True,
        voicing_threshold=0.45,
        octave_cost=0.01,
        octave_jump_cost=0.35,
        voiced_unvoiced_cost=0.14,
    )
    f0_hz = np.array([pitch_obj.get_value_at_time(float(t)) for t in times_s], dtype=np.float64)
    f0_hz = np.nan_to_num(f0_hz, nan=0.0)

    raw_midi_f0 = np.zeros(T, dtype=np.float64)
    valid = f0_hz > f0_floor * 0.9
    raw_midi_f0[valid] = 69.0 + 12.0 * np.log2(f0_hz[valid] / 440.0)

    # Calibrate any mis-annotated GTSinger NoteNum against the steady vowel core F0,
    # AND split any long mora (>= 0.72s) that sings a true 2-plateau melisma (>= 2.5 semitones apart,
    # like First Love 'a い' 60 -> 52 or 'e ば' 53 -> 57) into Mora + Vowel Continuation (`i い`, `a あ`)!
    split_notes: List[NoteSegment] = []
    for n in notes:
        if n.is_rest or n.is_breath_release or n.midi <= 0:
            split_notes.append(n)
            continue
        i0 = max(0, int(round(n.start_s / dt)))
        i1 = min(T, int(round(n.end_s / dt)))
        local_ref = float(n.midi)
        seg = raw_midi_f0[i0:i1]
        bad = (seg > 0) & (np.abs(seg - local_ref) > 10.5)
        seg[bad] = 0.0
        raw_midi_f0[i0:i1] = seg

        # Check if a long note (>= 0.72s) has two distinct steady pitch plateaus (>= 2.5 semitones apart)
        did_split = False
        if n.dur_s >= 0.72:
            v_indices = np.where(seg > 0)[0]
            if len(v_indices) >= 24:
                # Scan candidate split points between 32% and 72% of the note duration
                best_gap = 0.0
                best_rel_k = -1
                best_m1, best_m2 = n.midi, n.midi
                for frac in (0.38, 0.45, 0.52, 0.60, 0.68):
                    k_split = int(round(frac * (i1 - i0)))
                    s1 = seg[:k_split][seg[:k_split] > 0]
                    s2 = seg[k_split:][seg[k_split:] > 0]
                    if len(s1) >= 8 and len(s2) >= 8:
                        med1 = float(np.median(s1))
                        med2 = float(np.median(s2))
                        iqr1 = float(np.percentile(s1, 75) - np.percentile(s1, 25))
                        iqr2 = float(np.percentile(s2, 75) - np.percentile(s2, 25))
                        if abs(med1 - med2) >= 2.5 and iqr1 <= 2.2 and iqr2 <= 2.2:
                            if abs(med1 - med2) > best_gap:
                                best_gap = abs(med1 - med2)
                                best_rel_k = k_split
                                best_m1 = int(round(med1))
                                best_m2 = int(round(med2))

                if best_rel_k > 0 and best_m1 != best_m2:
                    t_split = round(n.start_s + best_rel_k * dt, 3)
                    if (t_split - n.start_s) >= 0.26 and (n.end_s - t_split) >= 0.26:
                        r1 = (t_split - n.start_s) / n.dur_s
                        s_dur1 = max(0.05, n.score_dur_s * r1)
                        s_dur2 = max(0.05, n.score_dur_s * (1.0 - r1))
                        cont_kana = JA_VOWEL_HIRA.get(n.vowel, "あ")
                        cont_vcv = f"{n.vowel} {cont_kana}" if " " in n.ust_lyric else "+"

                        n1 = NoteSegment(
                            idx=n.idx,
                            lyric=n.lyric,
                            ust_lyric=n.ust_lyric,
                            ust_lyric_cv=n.ust_lyric_cv,
                            vowel=n.vowel,
                            phonemes=n.phonemes,
                            ph_starts=n.ph_starts,
                            ph_ends=[min(pe, t_split) for pe in n.ph_ends],
                            midi=best_m1,
                            start_s=n.start_s,
                            end_s=t_split,
                            score_dur_s=s_dur1,
                            tech_flags=n.tech_flags.copy(),
                            is_rest=False,
                        )
                        n2 = NoteSegment(
                            idx=n.idx + 1,
                            lyric=cont_kana,
                            ust_lyric=cont_vcv,
                            ust_lyric_cv="+",
                            vowel=n.vowel,
                            phonemes=[n.phonemes[-1]] if n.phonemes else ["a"],
                            ph_starts=[t_split],
                            ph_ends=[n.end_s],
                            midi=best_m2,
                            start_s=t_split,
                            end_s=n.end_s,
                            score_dur_s=s_dur2,
                            tech_flags=n.tech_flags.copy(),
                            is_rest=False,
                        )
                        split_notes.extend([n1, n2])
                        did_split = True

        if did_split:
            continue

        # Check steady-state vowel core [30%, 85%] of the note
        c0 = max(i0, int(round((n.start_s + 0.30 * n.dur_s) / dt)))
        c1 = min(i1, int(round((n.start_s + 0.88 * n.dur_s) / dt)))
        core_seg = raw_midi_f0[c0:c1]
        core_valid = core_seg[core_seg > 0]
        if len(core_valid) >= 5:
            med_midi = float(np.median(core_valid))
            iqr_midi = float(np.percentile(core_valid, 75) - np.percentile(core_valid, 25))
            if abs(med_midi - float(n.midi)) >= 0.85 and iqr_midi <= 5.0:
                n.midi = int(round(med_midi))
        split_notes.append(n)

    notes.clear()
    for idx_new, item_n in enumerate(split_notes):
        item_n.idx = idx_new
        notes.append(item_n)

    # Sync breath-release notes' MIDI to their preceding voiced note
    for i, n in enumerate(notes):
        if n.is_breath_release and i > 0:
            n.midi = notes[i - 1].midi

    score_midi_track = np.zeros(T, dtype=np.float64)
    for n in notes:
        if n.is_rest or n.is_breath_release or n.midi <= 0:
            continue
        i0 = max(0, int(round(n.start_s / dt)))
        i1 = min(T, int(round(n.end_s / dt)))
        score_midi_track[i0:i1] = float(n.midi)

    return times_s, raw_midi_f0, score_midi_track


def smooth_and_interpolate_f0(
    times_s: np.ndarray,
    raw_midi_f0: np.ndarray,
    notes: List[NoteSegment],
    frame_ms: float = 5.0,
) -> np.ndarray:
    """Masks unvoiced consonants + 18ms consonant dips and applies PCHIP interpolation."""
    dt = frame_ms / 1000.0
    T = len(times_s)
    clean_midi = raw_midi_f0.copy()

    dip_pad_s = 0.018
    for n in notes:
        if n.is_rest or n.is_breath_release:
            i0 = max(0, int(round(n.start_s / dt)))
            i1 = min(T, int(round(n.end_s / dt)))
            clean_midi[i0:i1] = 0.0
            continue
        for ph, ps, pe in zip(n.phonemes, n.ph_starts, n.ph_ends):
            if ph in UNVOICED_PHONEMES:
                m0 = max(0, int(round((ps - 0.005) / dt)))
                m1 = min(T, int(round((pe + dip_pad_s) / dt)))
                clean_midi[m0:m1] = 0.0

    voiced = clean_midi > 0
    diff = np.abs(np.diff(clean_midi, prepend=clean_midi[0]))
    clean_midi[voiced & (diff > 0.85)] = 0.0

    voiced = clean_midi > 0
    for shift in (-2, -1, 1, 2):
        rolled = np.roll(voiced, shift)
        clean_midi[voiced & (~rolled)] = 0.0

    for n in notes:
        if n.is_rest or n.is_breath_release or n.midi <= 0:
            continue
        i0 = max(0, int(round(n.start_s / dt)))
        i1 = min(T, int(round(n.end_s / dt)))
        seg = clean_midi[i0:i1]
        if np.sum(seg > 0) < 3:
            raw_seg = raw_midi_f0[i0:i1]
            raw_valid = raw_seg[raw_seg > 0]
            fallback_val = float(np.median(raw_valid)) if len(raw_valid) >= 3 else float(n.midi)
            mid_idx = (i0 + i1) // 2
            clean_midi[max(i0, mid_idx - 2):min(i1, mid_idx + 3)] = fallback_val

    valid_idx = np.where(clean_midi > 0)[0]
    if len(valid_idx) >= 4:
        valid_vals = median_filter(clean_midi[valid_idx], size=3)
        pchip = PchipInterpolator(times_s[valid_idx], valid_vals, extrapolate=True)
        interp_midi = pchip(times_s)
        interp_midi[:valid_idx[0]] = valid_vals[0]
        interp_midi[valid_idx[-1] + 1:] = valid_vals[-1]
    else:
        interp_midi = np.zeros_like(times_s)

    return interp_midi


def openutau_interpolate_shape(x0: float, x1: float, y0: float, y1: float, x: np.ndarray, shape: str) -> np.ndarray:
    """Exact replica of UTAU / OpenUtau's `MusicMath.InterpolateShape` for Mode2 curves."""
    if x1 - x0 < 1e-6:
        return np.full_like(x, y1, dtype=np.float64)
    r = np.clip((x - x0) / (x1 - x0), 0.0, 1.0)
    if shape == "s":
        return y0 + (y1 - y0) * r
    elif shape == "r":
        return y0 + (y1 - y0) * np.sin(0.5 * math.pi * r)
    elif shape == "j":
        return y0 + (y1 - y0) * (1.0 - np.cos(0.5 * math.pi * r))
    else:
        return y0 + (y1 - y0) * (0.5 - 0.5 * np.cos(math.pi * r))


def decompose_notes_to_mode2(
    times_s: np.ndarray,
    interp_midi: np.ndarray,
    notes: List[NoteSegment],
    frame_ms: float = 5.0,
    rdp_epsilon_tenth_semi: float = 0.80,
    max_points_per_note: int = 8,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Claudia-Style Mode2 Pitch Anchor Extractor (Strictly ZERO `VBR`).

    Directly implements the 5 Mode2 anchor archetypes from `Claudia lyric.ust`:
    1. `portamento` (`PBS=-45`, `PBW=89`, `PBY=None`):
       Clean S-curve transition when no special attack flip/scoop or intra-note turn occurs.
    2. `early_glide` (`PBS=-85;20`, `PBW=55`, `PBY=None`):
       Early consonantal pitch transition that locks onto `0` right before vowel onset.
    3. `twin_overshoot` / `twin_scoop` (`PBS=-45` or `-68`, `PBW=w1,w2,w3`, `PBY=y1,y2,`):
       3-segment Twin-Shelf inflection across `[-68ms, +95ms]` for attack flips, scoops,
       glissando grace-notes (`57->53` on 'す', `59->55` on 'こ'), and same-pitch re-articulations,
       terminating with a trailing comma `,` (`y3 = 0`) so the vowel core locks rock-solid in tune!
    4. `double_turn` (`PBS=-45`, `PBW=w1,w2,w3,w4,w5`, `PBY=y1,y2,y3,y4,`):
       5-segment S-turn when the note has both an attack scoop and an overshoot (or flip + dip).
    5. `multi_expressive` (Sustained Vibrato / Long Glissando without `VBR`):
       Appends organic peak/trough cosine anchors (`PBW=75~95ms`) on long sustained notes (`>= 480ms`)
       where the singer performs real vibrato or a multi-semitone melisma, always ending cleanly on `0` (`,`).
    """
    dt = frame_ms / 1000.0
    fs = 1000.0 / frame_ms

    # 8.5 Hz low-pass preserves fast 40ms vocal flips AND 5~7 Hz natural vibrato waves!
    sos_lp = butter(4, 8.5 / (0.5 * fs), btype="low", output="sos")
    trend_midi = sosfiltfilt(sos_lp, interp_midi).copy()

    # Band-pass 4.2 ~ 8.0 Hz strictly centered vibrato component (for alternating peak/trough vibrato anchors)
    sos_bp = butter(3, [4.2 / (0.5 * fs), 8.0 / (0.5 * fs)], btype="bandpass", output="sos")
    vib_midi = sosfiltfilt(sos_bp, interp_midi).copy()

    n_count = len(notes)

    for i, n in enumerate(notes):
        if n.is_rest:
            continue

        if n.is_breath_release:
            # Just like Claudia lyric.ust (`0106: o R`, `0138: u R`, `0285: o R`):
            # Check if the human singer did an audible release pitch flip at the end of the previous note
            k_rel = max(0, min(len(times_s) - 1, int(round(n.start_s / dt))))
            rel_y = (trend_midi[k_rel] - float(n.midi)) * 10.0
            if abs(rel_y) >= 12.0:
                flip_y = round(float(np.clip(rel_y * 1.2, -35.0, 35.0)), 1)
                n.pbs_x = -25.0
                n.pbs_y = None
                n.pbw = [50.0, 0.0]
                n.pby = [flip_y]
                n.points = [
                    Mode2Point(-25.0, 0.0, ""),
                    Mode2Point(25.0, flip_y, ""),
                    Mode2Point(25.0, 0.0, ""),
                ]
                n.archetype = "release_flip"
            else:
                n.pbs_x = None
                n.pbs_y = None
                n.pbw = []
                n.pby = None
                n.points = []
                n.archetype = "release_clean"
            n.velocity = 100
            n.vibrato = None
            continue

        prev_voiced = (
            i > 0
            and (not notes[i - 1].is_rest)
            and (not notes[i - 1].is_breath_release)
            and (abs(n.start_s - notes[i - 1].end_s) < 0.030)
        )
        dm = (n.midi - notes[i - 1].midi) if prev_voiced else 0
        prev_y = float(-dm * 10.0) if prev_voiced else 0.0

        # Velocity in Claudia lyric.ust: fast consonant transitions use 140, lyrical glides use 40~60
        c_dur_ms = 0.0
        for ph, ps, pe in zip(n.phonemes, n.ph_starts, n.ph_ends):
            if ph not in JA_VOWEL_BASE and ph not in ("N", "ɴ", "ŋ"):
                c_dur_ms += (pe - ps) * 1000.0
        n.velocity = 40 if c_dur_ms >= 95.0 else (60 if c_dur_ms >= 65.0 else 140)

        # Extract relative pitch curve y(t) in [-85ms, dur_ms - 15ms]
        pre_win_ms = min(85.0, 0.45 * notes[i - 1].dur_ms) if prev_voiced else 40.0
        t_win_start = max(0.0, n.start_s - pre_win_ms / 1000.0)
        t_win_end = max(n.start_s + 0.04, n.end_s - 0.015)

        idx0 = max(0, int(round(t_win_start / dt)))
        idx1 = min(len(times_s) - 1, int(round(t_win_end / dt)))

        x_ms_seq = (times_s[idx0 : idx1 + 1] - n.start_s) * 1000.0
        y_seq = (trend_midi[idx0 : idx1 + 1] - float(n.midi)) * 10.0

        # Calibrate steady-state vowel core offset (so sustained vowel sits rock-solid on 0.0)
        core_mask = (x_ms_seq >= max(75.0, 0.32 * n.dur_ms)) & (x_ms_seq <= 0.82 * n.dur_ms)
        if np.sum(core_mask) >= 5:
            core_vals = y_seq[core_mask]
            med_off = float(np.median(core_vals))
            iqr_off = float(np.percentile(core_vals, 75) - np.percentile(core_vals, 25))
            if abs(med_off) <= 5.5 and iqr_off <= 4.5:
                taper = np.clip((x_ms_seq - 15.0) / max(45.0, 0.25 * n.dur_ms), 0.0, 1.0)
                y_seq = y_seq - med_off * taper

        # -------------------------------------------------------------------------
        # PART 1: Analyze Attack Window [-45ms, min(210ms, max(150ms, c_dur_ms + 75ms))]
        # -------------------------------------------------------------------------
        atk_end_ms = min(210.0, min(0.58 * n.dur_ms, max(150.0, c_dur_ms + 75.0)))
        atk_mask = (x_ms_seq >= -45.0) & (x_ms_seq <= atk_end_ms)
        x_atk = x_ms_seq[atk_mask]
        y_atk = y_seq[atk_mask]

        pbs_x: Optional[float] = -45.0
        pbs_y: Optional[float] = None
        pbw_list: List[float] = []
        pby_list: List[float] = []
        pts_list: List[Mode2Point] = []
        atk_settle_ms = 44.0

        if len(x_atk) >= 4:
            # Reference baseline transition from prev_y (at -45ms) to 0.0 (at +44ms)
            ref_atk = openutau_interpolate_shape(-45.0, 44.0, prev_y, 0.0, x_atk, "")
            dev_atk = y_atk - ref_atk

            # Find where the human F0 deviates most from the baseline portamento
            k_dev_pos = int(np.argmax(dev_atk))
            k_dev_neg = int(np.argmin(dev_atk))
            dev_pos = float(dev_atk[k_dev_pos])
            dev_neg = float(dev_atk[k_dev_neg])
            x_dev_pos = float(x_atk[k_dev_pos])
            y_at_pos = float(y_atk[k_dev_pos])
            x_dev_neg = float(x_atk[k_dev_neg])
            y_at_neg = float(y_atk[k_dev_neg])

            # Also check actual absolute peak/trough in [-25ms, atk_end_ms]
            post_mask = x_atk >= -25.0
            x_post = x_atk[post_mask] if np.sum(post_mask) >= 2 else x_atk
            y_post = y_atk[post_mask] if np.sum(post_mask) >= 2 else y_atk
            k_pmax = int(np.argmax(y_post))
            k_pmin = int(np.argmin(y_post))
            y_max = float(y_post[k_pmax])
            x_max = float(x_post[k_pmax])
            y_min = float(y_post[k_pmin])
            x_min = float(x_post[k_pmin])

            # True Attack Flip/Overshoot: singer is significantly ABOVE the baseline portamento (>= +6.5)
            # AND the actual pitch offset at that point is positive (>= +5.5)
            has_strong_flip = (dev_pos >= 6.5 and y_at_pos >= 5.5) or (y_max >= max(prev_y + 5.0, 8.0))

            # True Attack Scoop/Undershoot: singer is significantly BELOW the baseline portamento (<= -6.5)
            # AND the actual pitch offset at that point is negative (<= -5.5)
            has_strong_scoop = (dev_neg <= -6.5 and y_at_neg <= -5.5) or (y_min <= min(prev_y - 5.0, -8.0))

            if has_strong_flip and has_strong_scoop and n.dur_ms >= 260.0 and abs(x_dev_pos - x_dev_neg) >= 30.0:
                # Archetype 4: Double Twin-Shelf S-Turn (like Claudia #0296 and #0302!)
                n.archetype = "double_turn"
                pbs_x = -48.0 if prev_voiced else -55.0
                pbs_y = None if prev_voiced else round(float(y_atk[0]), 1)
                start_y = prev_y if prev_voiced else (pbs_y or 0.0)

                if x_dev_pos < x_dev_neg:
                    y1 = round(float(np.clip(y_at_pos * 1.22, 12.0, 58.0)), 1)
                    y2 = round(y1 * 0.89, 1)
                    y3 = round(float(np.clip(y_at_neg * 1.22, -42.0, -10.0)), 1)
                    y4 = round(y3 * 0.88, 1)
                else:
                    y1 = round(float(np.clip(y_at_neg * 1.22, -45.0, -10.0)), 1)
                    y2 = round(y1 * 0.88, 1)
                    y3 = round(float(np.clip(y_at_pos * 1.22, 10.0, 45.0)), 1)
                    y4 = round(y3 * 0.89, 1)

                w1, w2, w3, w4, w5 = 28.0, 36.0, 16.0, 42.0, 45.0
                pbw_list = [w1, w2, w3, w4, w5]
                pby_list = [y1, y2, y3, y4]
                atk_settle_ms = pbs_x + sum(pbw_list)

                x_cur = pbs_x
                pts_list = [Mode2Point(x_cur, start_y, "")]
                for w_val, y_val in zip(pbw_list, pby_list + [0.0]):
                    x_cur = round(x_cur + w_val, 1)
                    pts_list.append(Mode2Point(x_cur, y_val, ""))

            elif has_strong_flip:
                # Archetype 3A: 3-Segment Twin-Shelf Attack Overshoot / Flip (like Claudia #0097, #0113, #0132, #0136)
                n.archetype = "twin_overshoot"
                pbs_x = -45.0 if abs(dm) <= 4 else -64.0
                pbs_y = None if prev_voiced else round(float(y_atk[0]), 1)
                start_y = prev_y if prev_voiced else (pbs_y or 0.0)

                peak_y = max(y_at_pos, y_max)
                peak_x = x_dev_pos if y_at_pos >= y_max - 2.0 else x_max
                boost = 1.12 if peak_y >= 28.0 else 1.28
                y1 = round(float(np.clip(max(peak_y * boost, 14.5), 14.5, 68.0)), 1)
                y2 = round(y1 * 0.89, 1)

                # Place the twin-shelf `[x1, x2]` right across `peak_x`!
                x2_target = float(np.clip(peak_x + 18.0, 15.0, min(185.0, 0.48 * n.dur_ms)))
                w2 = round(float(np.clip(0.13 * n.dur_ms, 24.0, 56.0)), 1)
                x1_target = max(pbs_x + 24.0, x2_target - w2)
                w1 = round(x1_target - pbs_x, 1)
                w2 = round(max(22.0, x2_target - x1_target), 1)
                w3 = round(float(np.clip(0.14 * n.dur_ms, 28.0, 54.0)), 1)

                pbw_list = [w1, w2, w3]
                pby_list = [y1, y2]
                atk_settle_ms = pbs_x + w1 + w2 + w3
                pts_list = [
                    Mode2Point(pbs_x, start_y, ""),
                    Mode2Point(round(pbs_x + w1, 1), y1, ""),
                    Mode2Point(round(pbs_x + w1 + w2, 1), y2, ""),
                    Mode2Point(round(atk_settle_ms, 1), 0.0, ""),
                ]

            elif has_strong_scoop:
                # Archetype 3B: 3-Segment Twin-Shelf Attack Scoop (like Claudia #0123, #0171, #0229, #0239, #0279)
                n.archetype = "twin_scoop"
                pbs_x = -64.0 if abs(dm) >= 5 else -45.0
                pbs_y = None if prev_voiced else round(float(np.clip(y_at_neg * 1.15, -55.0, -14.0)), 1)
                start_y = prev_y if prev_voiced else (pbs_y or 0.0)

                trough_y = min(y_at_neg, y_min) if dm <= 0 else y_at_neg
                trough_x = x_dev_neg
                boost = 1.10 if abs(trough_y) >= 25.0 else 1.25
                y1 = round(float(np.clip(min(trough_y * boost, -14.2), -62.0, -14.2)), 1)
                y2 = round(y1 * 0.86, 1)

                x2_target = float(np.clip(trough_x + 18.0, 15.0, min(175.0, 0.46 * n.dur_ms)))
                w2 = round(float(np.clip(0.12 * n.dur_ms, 24.0, 52.0)), 1)
                x1_target = max(pbs_x + 24.0, x2_target - w2)
                w1 = round(x1_target - pbs_x, 1)
                w2 = round(max(22.0, x2_target - x1_target), 1)
                w3 = round(float(np.clip(0.14 * n.dur_ms, 28.0, 54.0)), 1)

                pbw_list = [w1, w2, w3]
                pby_list = [y1, y2]
                atk_settle_ms = pbs_x + w1 + w2 + w3
                pts_list = [
                    Mode2Point(pbs_x, start_y, ""),
                    Mode2Point(round(pbs_x + w1, 1), y1, ""),
                    Mode2Point(round(pbs_x + w1 + w2, 1), y2, ""),
                    Mode2Point(round(atk_settle_ms, 1), 0.0, ""),
                ]

            else:
                # Check if it's an Early Consonantal Glide (like Claudia #0101, #0124, #0146: PBS=-81;20, PBW=47)
                pre_zero_mask = (x_ms_seq >= -35.0) & (x_ms_seq <= 5.0)
                if prev_voiced and dm != 0 and np.sum(pre_zero_mask) >= 3 and np.mean(np.abs(y_seq[pre_zero_mask])) <= 3.8:
                    n.archetype = "early_glide"
                    pbs_x = -82.0
                    pbs_y = prev_y
                    w1 = 52.0
                    pbw_list = [w1]
                    pby_list = []
                    atk_settle_ms = pbs_x + w1
                    pts_list = [
                        Mode2Point(pbs_x, prev_y, ""),
                        Mode2Point(round(atk_settle_ms, 1), 0.0, ""),
                    ]
                else:
                    # Archetype 1: Clean Standard Portamento (like Claudia #0096, #0103, #0109: PBS=-45, PBW=89)
                    n.archetype = "portamento"
                    if not prev_voiced:
                        pbs_x = -40.0
                        pbs_y = None
                        pbw_list = [80.0]
                        pby_list = []
                        atk_settle_ms = 40.0
                        pts_list = [Mode2Point(-40.0, 0.0, ""), Mode2Point(40.0, 0.0, "")]
                    else:
                        pbs_x = -45.0 if dm != 0 else -40.0
                        pbs_y = None
                        w1 = 89.0 if dm != 0 else 80.0
                        pbw_list = [w1]
                        pby_list = []
                        atk_settle_ms = pbs_x + w1
                        pts_list = [
                            Mode2Point(pbs_x, prev_y, ""),
                            Mode2Point(round(atk_settle_ms, 1), 0.0, ""),
                        ]
        else:
            n.archetype = "portamento"
            pbs_x = -43.0
            pbs_y = None
            pbw_list = [84.0]
            pby_list = []
            atk_settle_ms = 41.0
            pts_list = [
                Mode2Point(-43.0, prev_y if prev_voiced else 0.0, ""),
                Mode2Point(41.0, 0.0, ""),
            ]

        # -------------------------------------------------------------------------
        # PART 2: Sustained Note Body & Tail [atk_settle_ms + 30ms, dur_ms - 55ms]
        # Separates:
        #   (A) Major intra-note glissando/melisma turns (|y_body| >= 13.5 tenth-semitones)
        #   (B) Strictly centered alternating peak-trough vibrato waves (4.2~8.0 Hz band-pass)
        # -------------------------------------------------------------------------
        body_start_ms = max(atk_settle_ms + 30.0, 110.0)
        body_end_ms = n.dur_ms - 55.0

        if n.dur_ms >= 420.0 and body_end_ms > body_start_ms + 80.0:
            body_mask = (x_ms_seq >= body_start_ms) & (x_ms_seq <= body_end_ms)
            x_body = x_ms_seq[body_mask]
            y_body = y_seq[body_mask]
            vib_seq = vib_midi[idx0 : idx1 + 1] * 10.0
            v_body = vib_seq[body_mask]

            if len(x_body) >= 12:
                max_abs_body = float(np.max(np.abs(y_body)))
                min_dist_frames = max(7, int(round(72.0 / frame_ms)))

                # Check centered natural vibrato wave first on sustained notes (>= 500ms)
                alt_ev = []
                if n.dur_ms >= 500.0:
                    v_peaks, _ = find_peaks(v_body, distance=min_dist_frames, prominence=1.3)
                    v_troughs, _ = find_peaks(-v_body, distance=min_dist_frames, prominence=1.3)
                    raw_ev = sorted(
                        [(int(k), 1, float(v_body[k])) for k in v_peaks if v_body[k] >= 1.4]
                        + [(int(k), -1, float(v_body[k])) for k in v_troughs if v_body[k] <= -1.4],
                        key=lambda item: item[0],
                    )
                    for item in raw_ev:
                        if not alt_ev or alt_ev[-1][1] != item[1]:
                            alt_ev.append(item)
                        elif abs(item[2]) > abs(alt_ev[-1][2]):
                            alt_ev[-1] = item

                if len(alt_ev) >= 3:
                    # Centered Natural Vibrato Wave (strictly alternating +peak / -trough around 0.0!)
                    last_x = pts_list[-1].x_ms
                    added_vib = 0
                    for k_idx, _sign, v_val in alt_ev[:8]:
                        ex_x = round(float(x_body[k_idx]), 1)
                        ex_y = round(float(np.clip(v_val * 1.45, -14.5, 14.5)), 1)
                        w_step = round(ex_x - last_x, 1)
                        if w_step < 55.0:
                            continue
                        if len(pby_list) == len(pbw_list) - 1:
                            pby_list.append(0.0)
                        pbw_list.append(w_step)
                        pby_list.append(ex_y)
                        pts_list.append(Mode2Point(ex_x, ex_y, ""))
                        last_x = ex_x
                        added_vib += 1

                    if added_vib > 0:
                        n.archetype = "multi_expressive"
                        settle_x = round(min(n.dur_ms - 25.0, last_x + 60.0), 1)
                        w_final = round(max(30.0, settle_x - last_x), 1)
                        pbw_list.append(w_final)
                        pts_list.append(Mode2Point(round(last_x + w_final, 1), 0.0, ""))

                elif max_abs_body >= 13.5:
                    # Major intra-note glissando or ornamental turn inside the note body
                    peaks, _ = find_peaks(y_body, distance=min_dist_frames, prominence=3.5)
                    troughs, _ = find_peaks(-y_body, distance=min_dist_frames, prominence=3.5)
                    extrema_idx = sorted(list(peaks) + list(troughs))
                    sig_extrema = [k for k in extrema_idx if abs(float(y_body[k])) >= 9.0]

                    if len(sig_extrema) >= 1:
                        last_x = pts_list[-1].x_ms
                        added_body = 0
                        for k in sig_extrema[:5]:
                            ex_x = round(float(x_body[k]), 1)
                            ex_y = round(float(np.clip(y_body[k] * 1.12, -75.0, 75.0)), 1)
                            w_step = round(ex_x - last_x, 1)
                            if w_step < 32.0:
                                continue
                            if len(pby_list) == len(pbw_list) - 1:
                                pby_list.append(0.0)
                            pbw_list.append(w_step)
                            pby_list.append(ex_y)
                            pts_list.append(Mode2Point(ex_x, ex_y, ""))
                            last_x = ex_x
                            added_body += 1

                        if added_body > 0:
                            n.archetype = "multi_expressive"
                            settle_x = round(min(n.dur_ms - 25.0, last_x + 55.0), 1)
                            w_final = round(max(28.0, settle_x - last_x), 1)
                            pbw_list.append(w_final)
                            pts_list.append(Mode2Point(round(last_x + w_final, 1), 0.0, ""))

        n.pbs_x = pbs_x
        n.pbs_y = pbs_y
        n.pbw = pbw_list
        n.pby = pby_list if len(pby_list) > 0 else None
        n.pbm = None  # Claudia lyric.ust omits PBM so all segments use native cosine S-curve!
        n.points = pts_list
        n.vibrato = None

    # Reconstruct continuous MIDI pitch curve for visualization & metrics
    recon_midi = np.zeros_like(times_s)
    for n in notes:
        if n.is_rest or n.midi <= 0:
            continue
        i0 = max(0, int(round(n.start_s / dt)))
        i1 = min(len(times_s), int(round(n.end_s / dt)))
        recon_midi[i0:i1] = float(n.midi)

    for i, n in enumerate(notes):
        if n.is_rest or n.midi <= 0 or not n.points or len(n.points) < 2:
            continue
        prev_is_legato = (
            i > 0
            and (not notes[i - 1].is_rest)
            and (abs(n.start_s - notes[i - 1].end_s) < 0.030)
        )
        pts = list(n.points)
        if pts[-1].x_ms < n.dur_ms:
            pts.append(Mode2Point(x_ms=n.dur_ms, y_tenth_semi=pts[-1].y_tenth_semi, shape=""))

        for j in range(len(pts) - 1):
            p0, p1 = pts[j], pts[j + 1]
            t0_s = n.start_s + p0.x_ms / 1000.0
            t1_s = n.start_s + p1.x_ms / 1000.0
            k0 = max(0, int(round(t0_s / dt)))
            k1 = min(len(times_s), int(round(t1_s / dt)))
            if k1 <= k0:
                continue
            t_slice = times_s[k0:k1]
            t_rel_ms = (t_slice - n.start_s) * 1000.0
            pitch_semi = float(n.midi) + openutau_interpolate_shape(
                p0.x_ms, p1.x_ms, p0.y_tenth_semi, p1.y_tenth_semi, t_rel_ms, p0.shape
            ) / 10.0

            i0_note = max(0, int(round(n.start_s / dt)))
            for idx_k in range(k0, k1):
                if idx_k < i0_note:
                    if prev_is_legato:
                        base_semi = float(notes[i - 1].midi)
                        recon_midi[idx_k] += (pitch_semi[idx_k - k0] - base_semi)
                else:
                    base_semi = float(n.midi)
                    recon_midi[idx_k] += (pitch_semi[idx_k - k0] - base_semi)

    voiced_mask = np.zeros(len(times_s), dtype=bool)
    for n in notes:
        if not n.is_rest and not n.is_breath_release and n.midi > 0:
            i0 = max(0, int(round(n.start_s / dt)))
            i1 = min(len(times_s), int(round(n.end_s / dt)))
            voiced_mask[i0:i1] = True

    if np.sum(voiced_mask) > 10:
        err_cents = (recon_midi[voiced_mask] - trend_midi[voiced_mask]) * 100.0
        rmse = float(np.sqrt(np.mean(err_cents ** 2)))
        corr = float(np.corrcoef(recon_midi[voiced_mask], trend_midi[voiced_mask])[0, 1])
    else:
        rmse, corr = 0.0, 1.0

    voiced_notes = [n for n in notes if not n.is_rest and not n.is_breath_release and n.points]
    avg_pts = float(np.mean([len(n.points) for n in voiced_notes])) if voiced_notes else 0.0
    expressive_count = len([n for n in voiced_notes if n.pby is not None])

    metrics = {
        "trend_rmse_cents": round(rmse, 2),
        "full_rmse_cents": round(rmse, 2),
        "trend_pearson_r": round(corr, 4),
        "avg_sparse_points_per_note": round(avg_pts, 2),
        "num_voiced_notes": len(voiced_notes),
        "num_expressive_pby_notes": expressive_count,
        "num_vibrato_notes": 0,  # VBR strictly disabled!
    }

    return trend_midi, recon_midi, metrics
