# -*- coding: utf-8 -*-
"""
导出数据集、CSV 和单句 .ds。三种格式共用编辑后的音素、音符及分组。
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import re

import soundfile as sf

from core.edit import word_phone_groups
from core.notes import Note
from core.paths import lang_dict
from core.phonemes import PhonemeClassifier
from core.recording import cache_matches
from core.sentence import SentenceData
from engine.onnx_util import resample

SAMPLE_RATE = 44100  # 固定 44.1k mono（与 build_dataset 输出一致）
CSV_FIELDS = ["name", "ph_seq", "ph_dur", "ph_num", "note_seq", "note_dur", "note_slur",
              "word_seq", "word_num"]

# 词边界↔音符边界的容差（与 convert_ds.py 的 --tolerance 默认值一致）
WORD_NOTE_TOL = 0.005


def valid_clip_name(name: str) -> bool:
    """句名直接拼入 wav / json / TextGrid / ds 的文件名，不能包含路径。"""
    return (bool(name.strip()) and name not in (".", "..")
            and not re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            and not pathlib.PureWindowsPath(name).is_reserved())


class ExportValidationError(Exception):
    """导出前校验失败：会把问题按句名汇总，**拒写文件**，绝不产出不合规 CSV。"""

    def __init__(self, problems: dict[str, list[str]]):
        self.problems = problems
        super().__init__("导出数据未通过下游规则校验")


def validate_transcription(ph_seq: list[str], ph_dur: list[float], ph_num: list[int],
                           note_seq: list[str], note_dur: list[float],
                           note_slur: list[str],
                           tol: float = WORD_NOTE_TOL) -> tuple[list[str], list[str]]:
    """按下游 convert_ds.py 的真实规则校验一行，返回 `(硬错误, 警告)`。

    **硬错误** = convert_ds.py 的 assert，命中即下游直接崩（必须拒写）：
      E1 len(ph_dur) == sum(ph_num)                      （convert_ds.py:150）
      E2 len(note_seq) == len(note_dur)（== len(note_slur)）（convert_ds.py:151/81）
      E3 |Σph_dur − Σnote_dur| ≤ tol（默认 0.005）        （convert_ds.py:154）

    **警告** = 仅当 CSV **不写** note_slur 时下游才会要求的对齐条件。
    本工具总是写出 note_slur（convert_ds.py:159-160 会直接采用该列、不再走匹配），
    故这些不阻断导出，但出现时说明「词-音符」对应关系可疑，需人工确认：
      W1 len(ph_num) > len(note_dur)  —— 有词没有起始音符
      W2 词边界没落在音符边界上（±tol）—— 词与音符的时间切分错位
    """
    errs: list[str] = []
    warns: list[str] = []
    if len(ph_seq) != len(ph_dur) or sum(ph_num) != len(ph_seq):
        errs.append(f"音素数不匹配：音素 {len(ph_seq)} / 时长 {len(ph_dur)} / "
                    f"Σph_num {sum(ph_num)}（len(ph_dur) 必须等于 Σph_num）")
    if any(n <= 0 for n in ph_num):
        errs.append("ph_num 必须为正整数")
    if not note_dur:
        errs.append("缺少音符，请先运行 GAME")
    if any(not math.isfinite(d) or d <= 0 for d in ph_dur + note_dur):
        errs.append("音素和音符时长必须为有限正数")
    if not (len(note_seq) == len(note_dur) == len(note_slur)):
        errs.append(f"音符三列长度不一致：seq {len(note_seq)} / dur {len(note_dur)} / "
                    f"slur {len(note_slur)}")
    if ph_dur and note_dur:
        _dd = sum(ph_dur) - sum(note_dur)
        if abs(_dd) > tol:
            errs.append(f"总时长不一致：音素 {sum(ph_dur):.4f}s vs 音符 {sum(note_dur):.4f}s"
                        f"（差 {_dd:+.4f}s，容差 {tol:.3f}s）")
    if len(ph_num) > len(note_dur):
        warns.append(f"词数 {len(ph_num)} 多于音符数 {len(note_dur)}：有词没有起始音符"
                     "（拆音素后需在 MIDI 上补对应音符）")
    word_pos, idx = [], 0
    for w in ph_num:
        if idx + w > len(ph_dur):       # E1 已失败时不再继续推算
            break
        word_pos.append((word_pos[-1] if word_pos else 0.0) + sum(ph_dur[idx:idx + w]))
        idx += w
    note_pos, nacc = [], 0.0
    for d in note_dur:
        nacc += d
        note_pos.append(nacc)
    if note_pos and word_pos:
        misses = [w for w in word_pos if min(abs(w - n) for n in note_pos) > tol]
        if misses:
            warns.append(f"{len(misses)} 个词边界没有对齐的音符边界"
                         f"（首个在 {misses[0]:.3f}s，容差 {tol:.3f}s）")
    return errs, warns


def notes_to_columns(notes: list[Note]) -> tuple[list[str], list[str], list[str]]:
    """音符列表 → note_seq / note_dur / note_slur 三列。

    与 GAME 的 UpdateDiffSingerTranscriptionsCallback 格式一致：
      - note_seq：休止记 `rest`，其余为带音分的音名（如 `A#3+30`）
      - note_dur：整毫秒保留 3 位小数，编辑后不足毫秒的部分保留到微秒，避免累计漂移
      - note_slur：`0` / `1`
    """
    seq, dur, slur = [], [], []
    for n in sorted(notes, key=lambda x: (x.start, x.end)):
        seq.append(n.note_name())
        seconds = round(n.dur, 6)
        dur.append(f"{seconds:.3f}" if seconds == round(seconds, 3) else str(seconds))
        slur.append("1" if n.slur else "0")
    return seq, dur, slur


def _write_wav(src: pathlib.Path, dst: pathlib.Path, samplerate: int) -> None:
    data, sr = sf.read(str(src), dtype="float32", always_2d=True)
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    mono = resample(mono, sr, samplerate)
    sf.write(str(dst), mono, samplerate)


def _transcription_rows(items, classifier, warnings_out, word_sizes_by_name=None):
    """先逐句校验最终写出的字段，再写文件。旧工程缺失 ph_num 时才按词典推算。"""
    rows = []
    problems: dict[str, list[str]] = {}
    for it in items:
        if not valid_clip_name(it.name):
            problems[it.name] = ["句名不能用作文件名"]
            continue
        ph_seq = [m for _, _, m in it.phones]
        ph_dur = [e - s for s, e, _ in it.phones]
        if not ph_seq:
            problems[it.name] = ["缺少音素"]
            continue
        groups = word_phone_groups(it.phones, it.words)
        word_num, word_seq = [], []
        for (_, _, mark), indices in zip(it.words, groups):
            if not indices and not mark.strip():  # TextGrid 的空白间隔不占音素
                continue
            word_num.append(len(indices))
            word_seq.append("_".join(mark.split()) or "_".join(ph_seq[i] for i in indices))
        if 0 in word_num:
            problems[it.name] = ["words 层中存在未包含音素的词"]
            continue
        ph_num = it.ph_num or classifier.compute_ph_num(
            ph_seq, word_num or (word_sizes_by_name or {}).get(it.name))
        n_seq, n_dur, n_slur = notes_to_columns(it.notes)
        row = {
            "name": it.name,
            "ph_seq": " ".join(ph_seq),
            "ph_dur": " ".join(str(round(d, 6)) for d in ph_dur),   # 与 build_dataset 逐字符一致
            "ph_num": " ".join(str(x) for x in ph_num),
            "note_seq": " ".join(n_seq),
            "note_dur": " ".join(n_dur),
            "note_slur": " ".join(n_slur),
            "word_seq": " ".join(word_seq),
            "word_num": " ".join(map(str, word_num)),
        }
        # 直接校验**将要写出的那一行**（parse 回来），与下游读到的值完全一致
        _errs, _warns = validate_transcription(
            row["ph_seq"].split(), [float(x) for x in row["ph_dur"].split()],
            [int(x) for x in row["ph_num"].split()], row["note_seq"].split(),
            [float(x) for x in row["note_dur"].split()], row["note_slur"].split())
        if _errs:
            problems[it.name] = _errs
        if _warns and warnings_out is not None:
            warnings_out[it.name] = _warns
        rows.append(row)
    if problems:
        raise ExportValidationError(problems)      # 先校验，再落盘
    return rows


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_csv(out_path: pathlib.Path, items: list, classifier,
              warnings_out: dict | None = None) -> pathlib.Path:
    """校验并导出选中的句子。"""
    return _write_rows(pathlib.Path(out_path), _transcription_rows(items, classifier, warnings_out))


def export_ds(out_dir: str | pathlib.Path, items: list[SentenceData],
              classifier: PhonemeClassifier, warnings_out: dict | None = None,
              f0_dir: pathlib.Path | None = None, *, filename: str | None = None,
              wav_dir: pathlib.Path | None = None) -> pathlib.Path:
    """每句一个 .ds。只有按原句名和 WAV 版本验证通过的 F0 才写入。"""
    out_dir = pathlib.Path(out_dir)
    if filename is not None and (len(items) != 1 or not valid_clip_name(filename)
                                 or not filename.lower().endswith(".ds")):
        raise ValueError("单句导出需要一个有效的 .ds 文件名")
    rows = _transcription_rows(items, classifier, warnings_out)
    targets = {}
    for row in rows:
        name = row.pop("name")
        path = out_dir / (filename or f"{name}.ds")
        if path.is_symlink() or path in targets:
            raise ExportValidationError({name: ["无效或重复的 .ds 文件名"]})
        slurs = row["note_slur"].split()
        if slurs[0] != "0" or slurs.count("0") != len(row["ph_num"].split()):
            raise ExportValidationError({name: [
                "每个 ph_num 分组需由一个非连音音符开始，请修正连音或重新运行 GAME"]})
        segment = {"offset": 0.0, "text": row["ph_seq"], **row}
        if (f0_dir is not None and wav_dir is not None
                and cache_matches(cache := f0_dir / f"{name}.npz", wav_dir / f"{name}.wav")):
            from engine.f0 import load_f0
            f0, _, hop = load_f0(cache)
            segment["f0_seq"] = " ".join(f"{hz:.1f}" for hz in f0)
            segment["f0_timestep"] = f"{hop:g}"
        targets[path] = segment
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, segment in targets.items():
        path.write_text(json.dumps([segment], ensure_ascii=False, indent=2), encoding="utf8")
    return out_dir


def export_dataset(out_dir: str | pathlib.Path,
                   items: list[SentenceData],
                   classifier: PhonemeClassifier,
                   wav_src_dir: str | pathlib.Path,
                   write_wavs: bool = True,
                   samplerate: int = SAMPLE_RATE,
                   word_sizes_by_name: dict[str, list[int]] | None = None,
                   warnings_out: dict[str, list[str]] | None = None) -> pathlib.Path:
    """导出数据集，返回 transcriptions.csv 路径。"""
    out_dir = pathlib.Path(out_dir)
    wav_src_dir = pathlib.Path(wav_src_dir)
    rows = _transcription_rows(items, classifier, warnings_out, word_sizes_by_name)

    wavs_dir = out_dir / "wavs"
    csv_path = out_dir / "transcriptions.csv"
    if write_wavs:
        wavs_dir.mkdir(parents=True, exist_ok=True)
        for it in items:
            src = wav_src_dir / f"{it.name}.wav"
            if src.exists():
                _write_wav(src, wavs_dir / f"{it.name}.wav", samplerate)
    return _write_rows(csv_path, rows)


def unknown_report(items: list[SentenceData],
                   classifier: PhonemeClassifier) -> list[str]:
    """收集未命中元辅表的音素（导出前提示）。"""
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        for _, _, m in it.phones:
            if classifier.classify(m) in ("unknown", "bad_lang") and m not in seen:
                seen.add(m)
                out.append(m)
    return out


__all__ = [
    "export_dataset", "export_ds", "write_csv", "valid_clip_name", "notes_to_columns", "unknown_report",
    "SAMPLE_RATE", "lang_dict",
]
