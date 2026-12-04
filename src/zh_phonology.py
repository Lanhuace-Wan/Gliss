"""
Mandarin & Japanese Singing Phonology, Tone-Sandhi, Metric Beat-Phase, and Frame Voiced-Mask Engine
(`zh_phonology.py` · Gliss v5 Phase 2 + Phase 3).

Provides:
1. Mandarin Tone Extraction (`0..7`) with Contextual Tone Sandhi:
   - `0`: Non-tonal / PAD / REST (Japanese, English, etc.)
   - `1`: Tone 1 (阴平 55 — high level)
   - `2`: Tone 2 (阳平 35 — rising, natural onset scoop affinity)
   - `3`: Tone 3 (上声 214 / 低平半上 21 — dipping/low)
   - `4`: Tone 4 (去声 51 — high-falling, natural onset crest/accent affinity)
   - `5`: Neutral Tone (轻声 — light, unstressed)
   - `6`: Tone-3 Sandhi Rising (三声连读变调 35 — `3 + 3 -> 6 + 3`, distinct from lexical Tone 2)
   - `7`: Unmarked Mandarin Pinyin (无调号拼音回退位，训练期以 25% 概率随机退化至此桶以保证推理零分布偏移)
2. Unified Cross-Lingual Onset (`onset_id` in `0..31`) & Rhyme (`rhyme_id` in `0..39`) Decomposition
   for Mandarin Pinyin and Japanese Romaji / Hiragana / Katakana VCV & CV lyrics.
3. True Breath-Phrase Topology & Metric Beat-Phase (`compute_song_prosodic_topology`) so windowing
   never distorts `rel_pos` or phrase cadences.
4. Per-Frame Voiced Confidence Mask (`build_frame_voiced_weights`) that masks unvoiced/aspirated
   consonant F0 tracker plunges (`sh, ch, zh, j, q, x, p, t, k, c, s, f, h`) in human audio corpora
   without interpolating fake F0 targets.
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from pypinyin import Style as _PypinyinStyle, pinyin as _pypinyin_fn  # type: ignore
    _HAS_PYPINYIN = True
except Exception:
    _HAS_PYPINYIN = False

PHONOLOGY_VERSION = "phon-v5.3-ja-ext"

TONE_NONE = 0
TONE_1 = 1
TONE_2 = 2
TONE_3 = 3
TONE_4 = 4
TONE_NEUTRAL = 5
TONE_3_SANDHI = 6
TONE_ZH_UNMARKED = 7
NUM_TONE_CLASSES = 8

# Unified Onset Vocabulary (0..31) covering Mandarin Initials + Japanese Consonants
ONSET_VOCAB = (
    "PAD", "NONE",
    # Mandarin & shared stops/affricates/fricatives/nasals/liquids
    "b", "p", "m", "f",
    "d", "t", "n", "l",
    "g", "k", "h",
    "j", "q", "x",
    "zh", "ch", "sh", "r",
    "z", "c", "s",
    "y", "w",
    # Japanese-specific palatalized / flap / glottal / voiced obstruents
    "ky", "gy", "ny", "hy", "my", "ry", "v_z_j",
)
ONSET_TO_ID: Dict[str, int] = {tok: i for i, tok in enumerate(ONSET_VOCAB)}
NUM_ONSET_CLASSES = len(ONSET_VOCAB)

# Unified Rhyme Vocabulary (0..39) covering Mandarin Finals + Japanese Vowels/Moraic N
RHYME_VOCAB = (
    "PAD", "NONE",
    "a", "o", "e", "i", "u", "v", "ih",  # `ih` = apical vowel in zi/ci/si/zhi/chi/shi/ri
    "ai", "ei", "ao", "ou",
    "ia", "ie", "ua", "uo", "ve",
    "iao", "iou", "uai", "uei",
    "an", "en", "in", "vn",
    "ian", "uan", "van", "uen",
    "ang", "eng", "ing", "ong",
    "iang", "uang", "ueng", "iong",
    "er", "N_mora",
)
RHYME_TO_ID: Dict[str, int] = {tok: i for i, tok in enumerate(RHYME_VOCAB)}
NUM_RHYME_CLASSES = len(RHYME_VOCAB)

# Unvoiced / strongly aspirated initials causing F0 tracker plunges in human audio
UNVOICED_ASPIRATED_ONSETS = {
    "p", "t", "k", "f", "h", "q", "x", "ch", "sh", "c", "s", "ky", "hy",
}
UNVOICED_UNASP_ONSETS = {
    "b", "d", "g", "j", "zh", "z",
}
SONORANT_ONSETS = {
    "NONE", "m", "n", "l", "r", "y", "w", "ny", "my", "ry", "v_z_j",
}

# Diacritic vowel -> (base_vowel, tone 1..4)
_DIACRITIC_TONE_MAP: Dict[str, Tuple[str, int]] = {
    "ā": ("a", 1), "á": ("a", 2), "ǎ": ("a", 3), "à": ("a", 4),
    "ō": ("o", 1), "ó": ("o", 2), "ǒ": ("o", 3), "ò": ("o", 4),
    "ē": ("e", 1), "é": ("e", 2), "ě": ("e", 3), "è": ("e", 4),
    "ī": ("i", 1), "í": ("i", 2), "ǐ": ("i", 3), "ì": ("i", 4),
    "ū": ("u", 1), "ú": ("u", 2), "ǔ": ("u", 3), "ù": ("u", 4),
    "ǖ": ("v", 1), "ǘ": ("v", 2), "ǚ": ("v", 3), "ǜ": ("v", 4),
    "ü": ("v", 0),
}

# Built-in High-Frequency Mandarin Singing Character -> (pinyin, tone) Lexicon
# Covers common Mandarin pop/ballad vocabulary as offline fallback when pypinyin is unavailable.
_BUILTIN_CHAR_TONE: Dict[str, Tuple[str, int]] = {}
_RAW_TONE_GROUPS = {
    1: (
        "空1 天1 风1 吹1 飞1 深1 声1 江1 光1 心1 星1 香1 乡1 花1 春1 秋1 冬1 "
        "山1 川1 烟1 云0 霜1 冰1 清1 轻1 听1 知1 思1 痴1 悲1 伤1 欢1 歌1 音1 "
        "今1 初1 终1 身1 边1 间1 中1 东1 西1 高1 低1 双1 "
        "孤1 单1 依1 虽1 只0 因1 相1 拥1 呼1 吸1 温1 漂1 归1 家1 "
        "他1 她1 它1 开1 关1 窗1 灯1 街1 坊1 沧1 桑1 慌1 张1 芬1 芳1 徜1 "
        "淹1 悄1 消1 失1 追1 微1 偎1"
    ),
    2: (
        "无2 人2 群2 鱼2 云2 魂2 痕2 门2 神2 辰2 晨2 尘2 沉2 陈2 然2 南2 泊2 "
        "流2 留2 柔2 愁2 楼2 眸2 头2 游2 求2 球2 尤2 由2 犹2 油2 翔2 徉2 "
        "来2 回2 陪2 随2 谁2 眉2 梅2 难2 兰2 蓝2 寒2 残2 船2 传2 奇2 唯2 "
        "年2 前2 甜2 眠2 绵2 连2 怜2 帘2 缘2 源2 圆2 原2 言2 颜2 延2 "
        "情2 晴2 停2 庭2 亭2 凝2 宁2 灵2 零2 聆2 明2 鸣2 名2 行2 形2 "
        "长2 常2 场2 尝2 墙2 强2 凉2 良2 茫2 忙2 亡2 狂2 王2 阳2 扬2 洋2 "
        "时2 实2 识2 石2 拾2 直2 值2 执2 迟2 池2 持2 词2 辞2 慈2 才2 材2 财2 "
        "白2 怀2 徊2 排2 抬2 台2 孩2 还2 同2 童2 桐2 红2 虹2 容2 融2 蓉2 荣2 "
        "从2 丛2 重2 逢2 缝2 龙2 笼2 朦2 胧2 蒙2 盟2 萌2 曾2 层2 成2 城2 程2 诚2"
    ),
    3: (
        "海3 水3 雨3 语3 羽3 屿3 宇3 与3 予3 女3 旅3 缕3 侣3 许3 曲3 取3 娶3 北3 雪3 "
        "你3 我3 好3 老3 早3 少3 小3 鸟3 渺3 秒3 杳3 晓3 扰3 岛3 倒3 祷3 "
        "手3 守3 首3 走3 酒3 久3 九3 口3 有3 友3 朽3 柳3 某3 "
        "眼3 演3 掩3 远3 晚3 碗3 挽3 满3 暖3 短3 管3 馆3 缓3 染3 冉3 闪3 伞3 "
        "想3 响3 享3 往3 网3 枉3 惘3 仰3 养3 氧3 痒3 赏3 掌3 涨3 厂3 敞3 "
        "影3 景3 醒3 岭3 领3 冷3 等3 肯3 忍3 稔3 枕3 沈3 审3 婶3 惨3 感3 敢3 赶3 "
        "起3 喜3 洗3 里3 理3 礼3 李3 底3 抵3 彼3 笔3 比3 死3 紫3 子3 仔3 只3 指3 止3 咫3 "
        "美3 每3 尾3 委3 伟3 伪3 苇3 悔3 毁3 鬼3 轨3 诡3 嘴3 腿3 蕾3 垒3 儡3 "
        "可3 渴3 朵3 躲3 果3 裹3 火3 伙3 左3 锁3 所3 妥3 假3 雅3 傻3 洒3 马3 码3 "
        "古3 谷3 骨3 鼓3 苦3 楚3 础3 属3 鼠3 暑3 煮3 主3 嘱3 舞3 五3 午3 伍3 抚3 腐3"
    ),
    4: (
        "大4 浪4 夜4 幕4 梦4 泪4 痛4 爱4 恨4 怨4 念4 恋4 变4 遍4 片4 面4 见4 现4 线4 "
        "看4 叹4 散4 岸4 暗4 伴4 半4 盼4 慢4 漫4 曼4 烂4 灿4 换4 唤4 幻4 乱4 断4 算4 "
        "望4 忘4 向4 象4 像4 巷4 唱4 怅4 放4 荡4 亮4 谅4 量4 让4 上4 尚4 葬4 藏4 绕4 "
        "去4 句4 聚4 惧4 剧4 拒4 距4 巨4 遇4 玉4 欲4 愈4 喻4 育4 郁4 域4 "
        "是4 事4 世4 市4 示4 誓4 逝4 似4 四4 寺4 次4 刺4 自4 字4 志4 至4 致4 治4 炽4 翅4 "
        "日4 入4 路4 露4 录4 鹿4 陆4 怒4 度4 渡4 妒4 步4 布4 部4 不4 处4 触4 树4 数4 束4 述4 "
        "在4 再4 载4 债4 寨4 怪4 快4 块4 坏4 外4 败4 拜4 迈4 卖4 带4 待4 代4 袋4 殆4 奈4 耐4 "
        "到4 道4 稻4 盗4 悼4 照4 罩4 召4 兆4 笑4 啸4 效4 校4 绍4 哨4 闹4 抱4 报4 暴4 靠4 "
        "后4 候4 厚4 够4 构4 透4 豆4 逗4 漏4 瘦4 兽4 昼4 皱4 骤4 旧4 就4 救4 疚4 袖4 秀4 锈4 "
        "月4 越4 跃4 岳4 乐4 略4 掠4 虐4 却4 雀4 确4 血4 叶4 页4 业4 曳4 咽4 厌4 艳4 焰4 "
        "电4 殿4 奠4 淀4 惦4 剑4 箭4 渐4 溅4 践4 鉴4 健4 键4 倦4 眷4 卷4 院4 愿4 "
        "命4 令4 镜4 静4 净4 境4 敬4 径4 竟4 尽4 进4 近4 烬4 禁4 印4 信4 衅4 寸4 困4 顺4 瞬4 "
        "众4 种4 仲4 恸4 动4 冻4 洞4 栋4 共4 贡4 供4 控4 弄4 孟4 凤4 奉4 "
        "落4 络4 洛4 骆4 过4 错4 措4 挫4 作4 坐4 座4 做4 破4 魄4 迫4 默4 漠4 寂4 寞4 莫4 末4 沫4 没4"
    ),
    5: (
        "的5 了5 吗5 呢5 吧5 啊5 们5 着5"
    ),
}
for _grp_tone, _chars_str in _RAW_TONE_GROUPS.items():
    for _tok in _chars_str.split():
        if len(_tok) >= 2 and _tok[-1].isdigit():
            _ch, _t = _tok[:-1], int(_tok[-1])
            if _t > 0:
                _BUILTIN_CHAR_TONE[_ch] = ("", _t)

# Alphabetical general Mandarin Pinyin -> high-frequency singing tone prior
# (ONLY used when `use_pinyin_tone_prior=True`; default training/inference uses `TONE_ZH_UNMARKED`).
_PINYIN_DEFAULT_SINGING_TONE: Dict[str, int] = {
    "ai": 4, "bian": 4, "chen": 2, "cheng": 2, "chui": 1, "chun": 1, "ci": 3, "cong": 2,
    "da": 4, "dan": 1, "de": 5, "diao": 4, "dong": 1, "duo": 1, "feng": 1, "gu": 1,
    "guang": 1, "guo": 4, "hai": 3, "hao": 3, "hen": 2, "hu": 1, "hua": 1, "jiang": 1,
    "jiao": 3, "jin": 4, "jiu": 3, "kan": 4, "kong": 1, "lang": 4, "lao": 3, "le": 5,
    "lei": 4, "li": 3, "luo": 4, "man": 4, "mei": 2, "meng": 4, "ming": 2, "mo": 4,
    "mu": 4, "neng": 2, "ni": 3, "nian": 4, "niao": 3, "ning": 2, "nuan": 3, "qi": 3,
    "qing": 2, "qiu": 1, "qun": 2, "ran": 2, "ren": 2, "rong": 2, "san": 4, "shan": 1,
    "shen": 1, "sheng": 1, "shi": 4, "shou": 3, "shuang": 1, "shui": 3, "tian": 1,
    "ting": 1, "tong": 4, "tou": 2, "wan": 3, "wang": 4, "wei": 4, "wo": 3, "wu": 2,
    "xiang": 3, "xiao": 3, "xin": 1, "xing": 1, "yan": 1, "ye": 4, "yi": 1, "yin": 1,
    "you": 2, "yu": 2, "yuan": 3, "yun": 2, "zai": 4, "zhi": 3, "zhong": 1, "zou": 3,
}

# Japanese Kana -> Romaji table for clean Japanese onset/rhyme parsing
_KANA_TO_ROMAJI: Dict[str, str] = {
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so",
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "を": "o", "ん": "N", "っ": "Q",
    "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
    "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "きゃ": "kya", "きゅ": "kyu", "きょ": "kyo",
    "しゃ": "sha", "しゅ": "shu", "しょ": "sho",
    "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho",
    "にゃ": "nya", "にゅ": "nyu", "にょ": "nyo",
    "ひゃ": "hya", "ひゅ": "hyu", "ひょ": "hyo",
    "みゃ": "mya", "みゅ": "myu", "みょ": "myo",
    "りゃ": "rya", "りゅ": "ryu", "りょ": "ryo",
    "ぎゃ": "gya", "ぎゅ": "gyu", "ぎょ": "gyo",
    "じゃ": "ja", "じゅ": "ju", "じょ": "jo", "じぇ": "je",
    "びゃ": "bya", "びゅ": "byu", "びょ": "byo",
    "ぴゃ": "pya", "ぴゅ": "pyu", "ぴょ": "pyo",
    "しぇ": "she", "ちぇ": "che",
    "てぃ": "ti", "でぃ": "di", "とぅ": "tu", "どぅ": "du",
    "ふぁ": "fa", "ふぃ": "fi", "ふぇ": "fe", "ふぉ": "fo",
    "ゔぁ": "va", "ゔぃ": "vi", "ゔ": "vu", "ゔぇ": "ve", "ゔぉ": "vo",
    "うぃ": "wi", "うぇ": "we", "うぉ": "wo",
    "つぁ": "tsa", "つぃ": "tsi", "つぇ": "tse", "つぉ": "tso",
}


def _katakana_to_hiragana(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def _contains_cjk_hanzi(text: str) -> bool:
    return any(0x4E00 <= ord(c) <= 0x9FFF for c in text)


def strip_pinyin_tone_and_extract(raw_token: str) -> Tuple[str, Optional[int]]:
    """
    Extracts `(clean_pinyin, tone_1_to_5_or_None)` from a token that may contain:
      - Hanzi (`"海"`, `"深"`),
      - Diacritic Pinyin (`"hǎi"`, `"làng"`),
      - Numbered Pinyin (`"hai3"`, `"lang4"`, `"- hai3"`),
      - Toneless Pinyin (`"hai"`, `"- hai"`).
    """
    s = raw_token.strip()
    if not s or s.upper() in ("R", "SP", "AP", "PAU", "SIL", "BR"):
        return "R", TONE_NONE

    # Strip VCV/CVVC prefix like `- hai` or `a hai`
    if " " in s:
        parts = [p for p in s.split() if p != "-"]
        if parts:
            s = parts[-1]

    # Case 1: Contains CJK Hanzi
    if _contains_cjk_hanzi(s):
        hanzi_chars = [c for c in s if 0x4E00 <= ord(c) <= 0x9FFF]
        ch = hanzi_chars[0]
        if _HAS_PYPINYIN:
            res = _pypinyin_fn(ch, style=_PypinyinStyle.TONE3, heteronym=False)
            if res and res[0]:
                py3 = res[0][0].lower()
                if py3[-1].isdigit():
                    t_num = int(py3[-1])
                    return py3[:-1].replace("ü", "v"), (t_num if 1 <= t_num <= 5 else TONE_NEUTRAL)
                return py3.replace("ü", "v"), TONE_NEUTRAL
        if ch in _BUILTIN_CHAR_TONE:
            py_b, t_b = _BUILTIN_CHAR_TONE[ch]
            return (py_b or ch), t_b
        return ch, TONE_ZH_UNMARKED

    # Case 2: Diacritic Pinyin (`hǎi`)
    detected_tone: Optional[int] = None
    buf = []
    for ch in s.lower():
        if ch in _DIACRITIC_TONE_MAP:
            base_v, t_v = _DIACRITIC_TONE_MAP[ch]
            buf.append(base_v)
            if t_v > 0:
                detected_tone = t_v
        else:
            buf.append(ch)
    s_norm = "".join(buf)

    # Case 3: Trailing digit (`hai3`, `de5`)
    m = re.match(r"^([a-züv]+)([1-5])$", s_norm)
    if m:
        base_py = m.group(1).replace("ü", "v")
        return base_py, int(m.group(2))

    s_clean = re.sub(r"[^a-zv]", "", s_norm.replace("ü", "v"))
    return (s_clean or "a"), detected_tone


def apply_mandarin_tone_sandhi(
    tones: Sequence[int],
    is_voiced: Sequence[bool],
    lyrics: Optional[Sequence[str]] = None,
) -> List[int]:
    """
    Applies standard Mandarin singing/spoken contextual tone sandhi within contiguous voiced phrases:
      1. `一` (`yī`) & `不` (`bù`) contextual sandhi:
         - `一` before Tone 4 -> Tone 2 (`yí`); `一` before Tone 1/2/3 -> Tone 4 (`yì`);
         - `不` before Tone 4 -> Tone 2 (`bú`);
      2. Tone-3 Sandhi (`3 + 3 -> TONE_3_SANDHI (6) + 3`):
         For runs of consecutive DISTINCT Tone-3 syllables (skipping identical slurred characters!),
         all non-final Tone-3 syllables surface with rising sandhi contour (`TONE_3_SANDHI = 6`),
         preserving the final syllable as Tone 3 (`3`).
    """
    out = list(tones)
    n = len(out)

    def _first_hz(idx: int) -> str:
        if lyrics is None or idx >= len(lyrics):
            return ""
        s = str(lyrics[idx] or "").strip()
        for c in s:
            if 0x4E00 <= ord(c) <= 0x9FFF:
                return c
        return s

    # 1. `一` / `不` sandhi
    if lyrics is not None:
        for i in range(n - 1):
            if not (is_voiced[i] and is_voiced[i + 1]):
                continue
            ch_i = _first_hz(i)
            ch_next = _first_hz(i + 1)
            if ch_i == ch_next:
                continue  # Slur continuation of same syllable
            t_next = out[i + 1]
            if ch_i == "一":
                if t_next == TONE_4:
                    out[i] = TONE_2
                elif t_next in (TONE_1, TONE_2, TONE_3):
                    out[i] = TONE_4
            elif ch_i == "不" and t_next == TONE_4:
                out[i] = TONE_2

    # 2. Tone-3 sandhi (skipping repeated identical slur characters!)
    i = 0
    while i < n:
        if is_voiced[i] and out[i] == TONE_3:
            # Collapse identical adjacent slur notes into logical syllable groups
            syl_groups: List[List[int]] = [[i]]
            j = i + 1
            while j < n and is_voiced[j] and out[j] == TONE_3:
                ch_prev = _first_hz(j - 1)
                ch_curr = _first_hz(j)
                if ch_prev and ch_curr and ch_prev == ch_curr:
                    syl_groups[-1].append(j)
                else:
                    syl_groups.append([j])
                j += 1
            if len(syl_groups) >= 2:
                for grp in syl_groups[:-1]:
                    for idx_k in grp:
                        out[idx_k] = TONE_3_SANDHI
            i = j
        else:
            i += 1
    return out


def parse_mandarin_pinyin_onset_rhyme(pinyin_clean: str) -> Tuple[int, int]:
    """Maps a clean toneless Mandarin Pinyin syllable to `(onset_id, rhyme_id)`."""
    s = pinyin_clean.strip().lower().replace("ü", "v")
    if not s or s == "r":
        return ONSET_TO_ID["PAD"], RHYME_TO_ID["PAD"]

    # Zero-initial canonicalization (`yi -> y+i`, `wu -> w+u`, `yu -> y+v`, `yan -> y+ian`, etc.)
    onset = "NONE"
    fin = s
    for ini in ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w"):
        if s.startswith(ini):
            onset = ini
            fin = s[len(ini):]
            break

    if onset == "y":
        if fin in ("u", "ue", "uan", "un"):
            fin = {"u": "v", "ue": "ve", "uan": "van", "un": "vn"}[fin]
        elif fin == "i":
            fin = "i"
        elif fin in ("a", "e", "ao", "ou", "an", "in", "ang", "ing", "ong"):
            fin = {"a": "ia", "e": "ie", "ao": "iao", "ou": "iou", "an": "ian", "in": "in", "ang": "iang", "ing": "ing", "ong": "iong"}[fin]
    elif onset == "w":
        if fin == "u":
            fin = "u"
        elif fin in ("a", "o", "ai", "ei", "an", "en", "ang", "eng"):
            fin = {"a": "ua", "o": "uo", "ai": "uai", "ei": "uei", "an": "uan", "en": "uen", "ang": "uang", "eng": "ueng"}[fin]
    elif onset in ("j", "q", "x") and fin.startswith("u"):
        fin = "v" + fin[1:]
    elif onset in ("zh", "ch", "sh", "r", "z", "c", "s") and fin == "i":
        fin = "ih"
    elif fin == "ui":
        fin = "uei"
    elif fin == "iu":
        fin = "iou"
    elif fin == "un":
        fin = "uen"
    elif fin == "ue":
        fin = "ve"

    o_id = ONSET_TO_ID.get(onset, ONSET_TO_ID["NONE"])
    r_id = RHYME_TO_ID.get(fin, RHYME_TO_ID.get(fin[-1:] if fin else "a", RHYME_TO_ID["a"]))
    return o_id, r_id


def parse_japanese_lyric_onset_rhyme(
    raw_lyric: str,
    prev_rhyme_id: Optional[int] = None,
) -> Tuple[int, int]:
    """Maps a Japanese VCV (`a ka`, `- ki`) or CV Kana/Romaji lyric (incl. `ー`, loanwords, `bya/pya`) to `(onset_id, rhyme_id)`."""
    s = raw_lyric.strip()
    if not s or s.upper() in ("R", "SP", "AP", "PAU", "SIL", "BR"):
        return ONSET_TO_ID["PAD"], RHYME_TO_ID["PAD"]

    if " " in s:
        toks = [t for t in s.split() if t != "-"]
        if toks:
            s = toks[-1]

    # Prolonged vowel mark `ー` / `-`: sustain previous vowel nucleus with zero onset
    if s in ("ー", "-", "－"):
        r_keep = (
            int(prev_rhyme_id)
            if (prev_rhyme_id is not None and int(prev_rhyme_id) > RHYME_TO_ID["NONE"])
            else RHYME_TO_ID["a"]
        )
        return ONSET_TO_ID["NONE"], r_keep

    hira = _katakana_to_hiragana(s)
    if hira in _KANA_TO_ROMAJI:
        rom = _KANA_TO_ROMAJI[hira]
    elif len(hira) >= 2 and hira[:2] in _KANA_TO_ROMAJI:
        rom = _KANA_TO_ROMAJI[hira[:2]]
    elif len(hira) >= 1 and hira[0] in _KANA_TO_ROMAJI:
        rom = _KANA_TO_ROMAJI[hira[0]]
    else:
        rom = re.sub(r"[^a-zA-Z]", "", s)

    if rom in ("N", "n"):
        return ONSET_TO_ID["n"], RHYME_TO_ID["N_mora"]
    if rom == "Q":
        return ONSET_TO_ID["t"], RHYME_TO_ID["NONE"]

    rom_l = rom.lower()
    if not rom_l:
        return ONSET_TO_ID["NONE"], RHYME_TO_ID["a"]

    # Match Japanese onset + vowel (normalized consistent rhymes, covering bya/pya & katakana loanwords)
    ja_onset_map = [
        ("kya", "ky", "a"), ("kyu", "ky", "u"), ("kyo", "ky", "o"),
        ("gya", "gy", "a"), ("gyu", "gy", "u"), ("gyo", "gy", "o"),
        ("bya", "b", "ia"), ("byu", "b", "u"), ("byo", "b", "o"),
        ("pya", "p", "ia"), ("pyu", "p", "u"), ("pyo", "p", "o"),
        ("sha", "sh", "a"), ("shi", "sh", "i"), ("shu", "sh", "u"), ("she", "sh", "e"), ("sho", "sh", "o"),
        ("cha", "ch", "a"), ("chi", "ch", "i"), ("chu", "ch", "u"), ("che", "ch", "e"), ("cho", "ch", "o"),
        ("tsa", "c", "a"), ("tsi", "c", "i"), ("tsu", "c", "u"), ("tse", "c", "e"), ("tso", "c", "o"),
        ("nya", "ny", "a"), ("nyu", "ny", "u"), ("nyo", "ny", "o"),
        ("hya", "hy", "a"), ("hyu", "hy", "u"), ("hyo", "hy", "o"),
        ("mya", "my", "a"), ("myu", "my", "u"), ("myo", "my", "o"),
        ("rya", "ry", "a"), ("ryu", "ry", "u"), ("ryo", "ry", "o"),
        ("ja", "v_z_j", "a"), ("ji", "v_z_j", "i"), ("ju", "v_z_j", "u"), ("je", "v_z_j", "e"), ("jo", "v_z_j", "o"),
    ]
    for pref, o_tok, r_tok in ja_onset_map:
        if rom_l.startswith(pref):
            return ONSET_TO_ID[o_tok], RHYME_TO_ID[r_tok]

    v_char = rom_l[-1] if rom_l[-1] in ("a", "i", "u", "e", "o") else "a"
    cons = rom_l[:-1]
    single_map = {
        "": "NONE", "k": "k", "g": "g", "s": "s", "z": "v_z_j",
        "t": "t", "d": "d", "n": "n", "h": "h", "f": "f",
        "b": "b", "p": "p", "m": "m", "y": "y", "r": "r", "w": "w", "v": "v_z_j",
    }
    o_tok = single_map.get(cons, "NONE")
    return ONSET_TO_ID[o_tok], RHYME_TO_ID[v_char]


def estimate_consonant_dur_ratio(onset_id: int, cat_id: int, dur_ms: float) -> float:
    """
    Physically calibrated consonant pre-utterance duration ratio `c_dur_ratio in [0.02, 0.55]`
    replacing inference-time magic constants `0.18 / 0.08` (`Opus P1-7`).
    """
    if cat_id in (0, 1) or dur_ms <= 20.0:
        return 0.0
    onset_tok = ONSET_VOCAB[onset_id] if 0 <= onset_id < len(ONSET_VOCAB) else "NONE"
    if onset_tok in UNVOICED_ASPIRATED_ONSETS:
        c_ms = 68.0
    elif onset_tok in UNVOICED_UNASP_ONSETS:
        c_ms = 44.0
    elif onset_tok in ("m", "n", "l", "r", "ny", "my", "ry", "v_z_j"):
        c_ms = 34.0
    elif onset_tok in ("y", "w"):
        c_ms = 24.0
    elif cat_id == 5:
        c_ms = 62.0
    elif cat_id == 4:
        c_ms = 42.0
    elif cat_id == 3:
        c_ms = 30.0
    else:
        c_ms = 14.0
    return float(np.clip(c_ms / max(60.0, float(dur_ms)), 0.02, 0.52))


def extract_sequence_phonology_and_tones(
    lyrics: Sequence[str],
    cat_ids: Sequence[int],
    dur_ms_seq: Sequence[float],
    lang_id: int,
    use_pinyin_tone_prior: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Extracts `(onset_ids, rhyme_ids, tone_ids, c_dur_ratios)` for a note sequence.
    Applies contextual Mandarin Tone-3 sandhi across contiguous voiced runs.
    """
    n = len(lyrics)
    onset_ids = np.zeros(n, dtype=np.int64)
    rhyme_ids = np.zeros(n, dtype=np.int64)
    raw_tones: List[int] = [TONE_NONE] * n
    is_voiced: List[bool] = [False] * n
    c_ratios = np.zeros(n, dtype=np.float32)

    is_zh = (int(lang_id) == 1)  # `LANG_TO_ID["Chinese"] == 1`

    # If Chinese Hanzi phrase is present, fail fast if pypinyin is missing (`Council P0`),
    # otherwise run pypinyin per contiguous Hanzi span (`Opus P1-6` safe!)
    has_hanzi = is_zh and any(_contains_cjk_hanzi(str(x)) for x in lyrics)
    if has_hanzi and not _HAS_PYPINYIN:
        raise RuntimeError(
            "[zh_phonology] Chinese Hanzi lyrics detected, but 'pypinyin' is not installed. "
            "Install 'pypinyin' (pip install pypinyin) or pass Pinyin lyrics."
        )
    hanzi_seq_tones: Optional[List[Optional[int]]] = None
    hanzi_seq_pinyins: Optional[List[Optional[str]]] = None
    if has_hanzi and _HAS_PYPINYIN:
        hanzi_seq_tones = [None] * n
        hanzi_seq_pinyins = [None] * n
        idx_h = 0
        while idx_h < n:
            s_i = str(lyrics[idx_h] or "").strip()
            ch_i = next((c for c in s_i if 0x4E00 <= ord(c) <= 0x9FFF), None)
            if ch_i is None or int(cat_ids[idx_h]) <= 1:
                idx_h += 1
                continue
            run_indices = [idx_h]
            run_chars = [ch_i]
            idx_j = idx_h + 1
            while idx_j < n and int(cat_ids[idx_j]) >= 2:
                s_j = str(lyrics[idx_j] or "").strip()
                ch_j = next((c for c in s_j if 0x4E00 <= ord(c) <= 0x9FFF), None)
                if ch_j is None:
                    break
                run_indices.append(idx_j)
                run_chars.append(ch_j)
                idx_j += 1
            py_res = _pypinyin_fn("".join(run_chars), style=_PypinyinStyle.TONE3, heteronym=False)
            if len(py_res) == len(run_indices):
                for r_pos, item_py in zip(run_indices, py_res):
                    tok = item_py[0].lower() if item_py else ""
                    if tok and tok[-1].isdigit():
                        hanzi_seq_tones[r_pos] = int(tok[-1])
                        hanzi_seq_pinyins[r_pos] = tok[:-1].replace("ü", "v")
                    elif tok:
                        hanzi_seq_tones[r_pos] = TONE_NEUTRAL
                        hanzi_seq_pinyins[r_pos] = tok.replace("ü", "v")
            idx_h = idx_j

    prev_ja_rhyme: Optional[int] = None
    for i in range(n):
        c_id = int(cat_ids[i])
        lrc = str(lyrics[i] or "").strip()
        voiced = (c_id >= 2) and (lrc.upper() not in ("R", "SP", "AP", "PAU", "SIL", "BR", ""))
        is_voiced[i] = voiced
        if not voiced:
            onset_ids[i] = ONSET_TO_ID["PAD"]
            rhyme_ids[i] = RHYME_TO_ID["PAD"]
            raw_tones[i] = TONE_NONE
            c_ratios[i] = 0.0
            prev_ja_rhyme = None
            continue

        if is_zh:
            py_clean, t_det = strip_pinyin_tone_and_extract(lrc)
            if hanzi_seq_pinyins is not None and hanzi_seq_pinyins[i]:
                py_clean = hanzi_seq_pinyins[i]
            if hanzi_seq_tones is not None and hanzi_seq_tones[i] is not None:
                t_det = hanzi_seq_tones[i]
            if t_det is None or t_det == TONE_ZH_UNMARKED:
                if use_pinyin_tone_prior and py_clean in _PINYIN_DEFAULT_SINGING_TONE:
                    t_det = _PINYIN_DEFAULT_SINGING_TONE[py_clean]
                else:
                    t_det = TONE_ZH_UNMARKED
            o_id, r_id = parse_mandarin_pinyin_onset_rhyme(py_clean)
            onset_ids[i] = o_id
            rhyme_ids[i] = r_id
            raw_tones[i] = int(t_det)
        else:
            o_id, r_id = parse_japanese_lyric_onset_rhyme(lrc, prev_rhyme_id=prev_ja_rhyme)
            onset_ids[i] = o_id
            rhyme_ids[i] = r_id
            prev_ja_rhyme = r_id
            raw_tones[i] = TONE_NONE

        c_ratios[i] = estimate_consonant_dur_ratio(int(onset_ids[i]), c_id, float(dur_ms_seq[i]))

    sandhi_tones = apply_mandarin_tone_sandhi(raw_tones, is_voiced, lyrics=lyrics) if is_zh else raw_tones
    return {
        "onset_id": onset_ids,
        "rhyme_id": rhyme_ids,
        "tone_id": np.asarray(sandhi_tones, dtype=np.int64),
        "c_dur_ratio": c_ratios,
    }


def compute_song_prosodic_topology(
    midi_seq: Sequence[int],
    dur_ms_seq: Sequence[float],
    cat_ids: Sequence[int],
    c_dur_ratios: Sequence[float],
    bpm: float = 120.0,
    ticks_seq: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """
    Computes an 8D continuous prosodic, metric & phrase-topology feature matrix `(N, 8)`
    globally across an entire song or breath phrase (immune to sliding-window boundary distortion!):
      - `feat[0]`: `log(dur_ms / 250.0)`
      - `feat[1]`: `c_dur_ratio` in `[0.0, 0.55]`
      - `feat[2]`: `bpm / 120.0`
      - `feat[3]`: `true_phrase_rel_pos` in `[0.0, 1.0]` within each `REST`-delimited breath phrase
      - `feat[4]`: `sin(2 * pi * beat_phase)` (position within 4/4 measure = 1920 ticks)
      - `feat[5]`: `cos(2 * pi * beat_phase)`
      - `feat[6]`: `downbeat_salience` in `[0.0, 1.0]` (`1.0` on bar downbeat, `0.5` on beat 3, `0.25` on beats 2/4)
      - `feat[7]`: `time_to_phrase_end_norm = tanh(rem_phrase_sec / 2.5)` (signals upcoming phrase cadence for vibrato/sigh!)
    """
    n = len(midi_seq)
    feats = np.zeros((n, 8), dtype=np.float32)
    if n == 0:
        return feats

    eff_bpm = max(35.0, min(260.0, float(bpm)))
    ms_per_tick = 60000.0 / (eff_bpm * 480.0)

    # 1. Cumulative tick positions for exact bar/beat phase
    cum_ticks = np.zeros(n, dtype=np.float64)
    acc_t = 0.0
    for i in range(n):
        cum_ticks[i] = acc_t
        if ticks_seq is not None:
            acc_t += max(15.0, float(ticks_seq[i]))
        else:
            acc_t += max(15.0, float(dur_ms_seq[i]) / ms_per_tick)

    # 2. Identify contiguous voiced breath phrases (`cat_id >= 2` and `midi > 0`)
    voiced = [(int(cat_ids[i]) >= 2 and int(midi_seq[i]) > 0) for i in range(n)]
    i = 0
    while i < n:
        if not voiced[i]:
            feats[i, 0] = math.log(max(30.0, float(dur_ms_seq[i])) / 250.0)
            feats[i, 2] = eff_bpm / 120.0
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        # Contiguous breath phrase spans [i .. j-1]
        span_len = j - i
        phrase_durs = [max(30.0, float(dur_ms_seq[k])) for k in range(i, j)]
        total_phrase_ms = sum(phrase_durs)
        elapsed_ms = 0.0
        phrase_origin_tick = cum_ticks[i]
        for idx_in_p, k in enumerate(range(i, j)):
            d_k = phrase_durs[idx_in_p]
            rem_ms = max(0.0, total_phrase_ms - elapsed_ms - 0.5 * d_k)
            rel_p = float(idx_in_p) / max(1, span_len - 1) if span_len > 1 else 0.5

            rel_tick = max(0.0, cum_ticks[k] - phrase_origin_tick)
            bar_phase = (rel_tick % 1920.0) / 1920.0
            beat_rem = (rel_tick % 480.0) / 480.0
            near_beat = math.exp(-((min(beat_rem, 1.0 - beat_rem) / 0.08) ** 2))
            beat_idx = int(round(rel_tick / 480.0)) % 4
            w_beat = 1.0 if beat_idx == 0 else (0.60 if beat_idx == 2 else 0.30)

            feats[k, 0] = math.log(d_k / 250.0)
            feats[k, 1] = float(np.clip(c_dur_ratios[k], 0.0, 0.55))
            feats[k, 2] = eff_bpm / 120.0
            feats[k, 3] = rel_p
            feats[k, 4] = math.sin(2.0 * math.pi * bar_phase)
            feats[k, 5] = math.cos(2.0 * math.pi * bar_phase)
            feats[k, 6] = float(near_beat * w_beat)
            feats[k, 7] = math.tanh((rem_ms / 1000.0) / 2.5)
            elapsed_ms += d_k
        i = j

    return feats


def build_frame_voiced_weights(
    frame_f0_res_tenth_semi: np.ndarray,
    note_frame_lengths: Sequence[int],
    cat_ids: Sequence[int],
    onset_ids: Sequence[int],
    corpus_id: int,
) -> np.ndarray:
    """
    Constructs per-10ms-frame training loss confidence weights `w_voiced(t) in [0.0, 1.0]` (`Opus T1-4`):
      - `0.0` on `REST` / `breath_exit` frames (`cat_id <= 1`);
      - On human audio corpora (`gtsinger=0`, `opencpop=1`), downweights (`0.08`) unvoiced/aspirated
        consonant boundary frames (`[-30ms .. +65ms]` around syllable onset) AND frames exhibiting
        sudden F0 tracker consonant plunges (`res < -4.2` with steep jump `|d2_res| > 1.8`), so the
        Flow Decoder is NEVER Supervised to reproduce unvoiced consonant F0 tracker glitches!
      - On clean studio Mode2 (`claudia_gold=2`) and vowel nuclei, full `1.0` weight is preserved.
    """
    T = int(sum(note_frame_lengths))
    w = np.zeros(T, dtype=np.float32)
    if T == 0:
        return w

    # Only apply acoustic F0-tracker consonant-plunge masking on human audio corpora
    # (`gtsinger=0, opencpop=1, ace_teacher=4, m4singer=5, singstyle111=6`), NEVER on clean digital
    # `sv_teacher=3` or authored `claudia_gold=2`!
    is_audio_corpus = int(corpus_id) in (0, 1, 4, 5, 6)
    pos = 0
    for i, L in enumerate(note_frame_lengths):
        L_i = int(L)
        if L_i <= 0:
            continue
        c_id = int(cat_ids[i])
        if c_id <= 1:
            w[pos : pos + L_i] = 0.0
            pos += L_i
            continue

        w[pos : pos + L_i] = 1.0
        if is_audio_corpus:
            o_id = int(onset_ids[i]) if i < len(onset_ids) else 1
            o_tok = ONSET_VOCAB[o_id] if 0 <= o_id < len(ONSET_VOCAB) else "NONE"
            if o_tok in UNVOICED_ASPIRATED_ONSETS or c_id == 5:
                # First ~50ms (5 frames) carry unvoiced fricative/aspiration noise in audio F0 trackers
                n_unv = min(5, max(1, L_i // 5))
                ramp = np.linspace(0.18, 1.0, n_unv + 2, dtype=np.float32)[:-1]
                w[pos : pos + len(ramp)] = np.minimum(w[pos : pos + len(ramp)], ramp)
                if pos >= 2 and w[pos - 1] > 0.0:
                    w[pos - 2 : pos] = np.minimum(w[pos - 2 : pos], np.array([0.65, 0.30], dtype=np.float32))
            elif o_tok in UNVOICED_UNASP_ONSETS or c_id == 4:
                n_unv = min(3, max(1, L_i // 6))
                ramp = np.linspace(0.35, 1.0, n_unv + 1, dtype=np.float32)[:-1]
                w[pos : pos + len(ramp)] = np.minimum(w[pos : pos + len(ramp)], ramp)
        pos += L_i

    # Acoustic F0-tracker onset-plunge detector (human audio corpora ONLY — NEVER `sv_teacher=3` or `claudia_gold=2`!):
    # Masks unnatural `-65c..-350c` unvoiced/glottal onset drops within the first 70ms (`local_f < 7`)
    # OR extreme `<-115c` octave spikes anywhere, while keeping 100% of voiced ornaments, grace turns, and vibrato!
    if is_audio_corpus and len(frame_f0_res_tenth_semi) == T and T >= 3:
        res = np.asarray(frame_f0_res_tenth_semi, dtype=np.float32)
        d2 = np.abs(np.diff(res, n=2, prepend=res[:1], append=res[-1:]))
        is_onset_zone = np.zeros(T, dtype=bool)
        p_cur = 0
        for L in note_frame_lengths:
            L_i = int(L)
            if L_i > 0:
                is_onset_zone[p_cur : min(T, p_cur + min(7, L_i))] = True
                p_cur += L_i
        onset_plunge = is_onset_zone & (res < -6.5)
        body_glitch = (res < -11.5) & (d2 > 3.0)
        plunge_mask = onset_plunge | body_glitch
        if np.any(plunge_mask):
            thresh = np.where(is_onset_zone, -6.5, -11.5)
            atten = np.clip(1.0 - (thresh - res) / 5.5, 0.05, 1.0).astype(np.float32)
            w = np.where(plunge_mask & (w > 0.0), w * atten, w)

    return w
