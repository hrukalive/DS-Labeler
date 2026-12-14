# -*- coding: utf-8 -*-
"""
翻新工程 csv 读写：`transcriptions.csv` ↔ SentenceData。

只读源 CSV 和音频，工程文件与缓存保存在 CSV 同目录下的 `refurbish/`。

  - 输入：一个数据目录（自动探测 `wavs/` 或 `wav/` 或根下 *.wav + `transcriptions.csv`）
  - word_num 和 ph_num 分别描述词与音符组所辖的音素数，两者的分界可以不同。
  - 音符直接取 csv 的 note_seq / note_dur / note_slur。
"""
from __future__ import annotations

import csv
import math
import pathlib
import re

from core.edit import group_intervals
from core.export import CSV_FIELDS, valid_clip_name, write_csv
from core.notes import NOTE_NAMES

_NOTE_RE = re.compile(r"^([A-Ga-g])(#|b)?(-?\d+)([+-]\d+)?$")


def parse_note_token(tok: str) -> tuple[float | None, bool]:
    """`C4` / `A#3+30` / `rest` → (midi 浮点, 是否休止)。"""
    tok = (tok or "").strip()
    if not tok or tok.lower() == "rest":
        return 0.0, True
    m = _NOTE_RE.match(tok)
    if not m:
        return None, False
    letter, acc, octv, cents = m.groups()
    pitch = NOTE_NAMES.index(letter.upper()) + {"#": 1, "b": -1, None: 0}[acc]
    try:
        midi = float(12 * (int(octv) + 1) + pitch)
    except (ValueError, OverflowError):
        return None, False
    if cents:
        midi += float(cents) / 100.0
    return midi, False


def make_classifier(main_lang: str = "zh"):
    """按主语言建分类器（四个语言都读内置词典，与工程分类器同源）。

    持有工程时优先用 `Project.make_classifier()`（可带自定义 symbols/systems）；
    这个入口供**不持有工程**的场合（单独校验 / 导出脚本）使用。
    """
    from core.paths import lang_dict
    from core.phonemes import LANGS, LanguageTable, PhonemeClassifier
    tables = {}
    for lang in LANGS:
        t = LanguageTable(lang)
        t.load_from_files(*lang_dict(lang))     # assets/dictionaries/<lang>/
        tables[lang] = t
    return PhonemeClassifier(main_lang=main_lang, tables=tables)


def detect_source(root: pathlib.Path) -> tuple[pathlib.Path | None, pathlib.Path | None]:
    """接受源 CSV、数据目录或其上一级，CSV 和音频必须来自同一个数据目录。"""
    root = pathlib.Path(root)
    if root.is_file():
        if root.name.lower() != "transcriptions.csv":
            return None, None
        candidates = (root,)
    else:
        candidates = (root / "transcriptions.csv", root / "raw" / "transcriptions.csv")
    for csv_path in candidates:
        if not csv_path.is_file():
            continue
        base = csv_path.parent
        for wd in (base / "wavs", base / "wav", base):
            if wd.is_dir() and any(wav.is_file() for wav in wd.glob("*.wav")):
                return csv_path, wd
    return None, None


def _named_rows(f):
    seen = set()
    for ri, row in enumerate(csv.DictReader(f), 1):
        name = (row.get("name") or "").strip() or f"row{ri}"
        if not valid_clip_name(name) or name.casefold() in seen:
            raise ValueError(f"CSV 第 {ri} 条：无效或重复的句名 {name!r}")
        seen.add(name.casefold())
        yield name, row


def read_csv_rows(csv_path: pathlib.Path) -> dict[str, dict]:
    """按原顺序索引源行，编辑时再解析成各自独立的 SentenceData。"""
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        return dict(_named_rows(f))


def read_csv_names(csv_path: pathlib.Path) -> list[str]:
    return list(read_csv_rows(csv_path))


def _durations(row, name, field, size):
    try:
        values = [float(x) for x in (row.get(field) or "").split()]
    except ValueError as exc:
        raise ValueError(f"{name}: {field} 含有无效时长") from exc
    if len(values) != size or any(not math.isfinite(d) or d <= 0 for d in values):
        raise ValueError(f"{name}: {field} 需要 {size} 个有限正数")
    return values


def _counts(row, name, field, phone_count):
    try:
        counts = [int(x) for x in (row.get(field) or "").split()]
    except ValueError as exc:
        raise ValueError(f"{name}: {field} 必须为正整数序列") from exc
    if counts and (min(counts) <= 0 or sum(counts) != phone_count):
        raise ValueError(f"{name}: {field} 必须为正整数，且总和等于音素数 {phone_count}")
    return counts


def read_csv_items(csv_path: pathlib.Path, *, excluded=()) -> list:
    """读旧数据集 csv → SentenceData 列表（phones 由 ph_seq/ph_dur 累积推区间）。

    note_seq 支持音分（`A#3+30`）与 `rest`；note_slur 缺失时按 0 处理。
    """
    return [parse_csv_row(name, row) for name, row in read_csv_rows(csv_path).items()
            if name not in excluded]


def parse_csv_row(name: str, row: dict):
    from core.notes import Note
    from core.sentence import SentenceData

    ph = (row.get("ph_seq") or "").split()
    durs = _durations(row, name, "ph_dur", len(ph))
    phones, t = [], 0.0
    for m, d in zip(ph, durs):
        phones.append((t, t + d, m))
        t += d
    ph_num = _counts(row, name, "ph_num", len(ph))
    word_num = _counts(row, name, "word_num", len(ph))
    word_seq = (row.get("word_seq") or "").split()
    if len(word_seq) != len(word_num):
        raise ValueError(f"{name}: word_seq 与 word_num 长度不一致")
    words = group_intervals(phones, word_num, word_seq)
    nseq = (row.get("note_seq") or "").split()
    ndur = _durations(row, name, "note_dur", len(nseq))
    nslur = (row.get("note_slur") or "").split()
    if nslur and (len(nslur) != len(nseq) or set(nslur) - {"0", "1"}):
        raise ValueError(f"{name}: note_slur 需要 {len(nseq)} 个 0 或 1")
    notes, t = [], 0.0
    for i, (tok, d) in enumerate(zip(nseq, ndur)):
        midi, rest = parse_note_token(tok)
        if midi is None:                      # 无法解析 → 当休止，保证时间轴完整
            midi, rest = 0.0, True
        slur = nslur[i] == "1" if nslur else False
        notes.append(Note(t, t + d, midi, slur=slur, rest=rest))
        t += d
    return SentenceData(name=name, phones=phones, notes=notes, words=words, ph_num=ph_num)
