# -*- coding: utf-8 -*-
"""
每句工作数据：`.dsl/<句名>.json`。

内容 = 音素工作副本（来自 TextGrid，编辑不回写源 TG 除非手动"覆盖导出"）
     + 音符（首次由 GAME 生成，之后为用户编辑结果）
     + words / texts 两层（可人工编辑：拖边界 + 改名；首打开从源 TG 播种）。

words 层名的自动更新基线 `words_ref` 也随句落盘（见 core.edit.sync_word_marks）。

首打开：从 TextGrid 播种 phones（+ words/texts）+ 跑 GAME 得 notes → 保存；
再次打开：直接读取，秒载。
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

from core.notes import Note
from core.storage import read_json, write_json

FORMAT_VERSION = 3      # v3 保存音符组各自覆盖的音素数，旧版从源数据补齐


@dataclass
class SentenceData:
    name: str
    phones: list[tuple[float, float, str]] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    # words / texts 层：[(start, end, mark)]，与 phones 同时间轴，可人工编辑
    words: list[tuple[float, float, str]] = field(default_factory=list)
    texts: list[tuple[float, float, str]] = field(default_factory=list)
    # 每个 word「上次同步时的音素原名列表」——word 名自动更新的基线（长度随 words）
    words_ref: list[list[str]] = field(default_factory=list)
    ph_num: list[int] = field(default_factory=list)
    game_required: bool = False  # 分组已变更，重跑 GAME 后才能继续编辑音符

    def to_dict(self) -> dict:
        return {
            "version": FORMAT_VERSION,
            "name": self.name,
            "phones": [[round(s, 6), round(e, 6), m] for s, e, m in self.phones],
            "notes": [n.to_dict() for n in self.notes],
            "words": [[round(s, 6), round(e, 6), m] for s, e, m in self.words],
            "texts": [[round(s, 6), round(e, 6), m] for s, e, m in self.texts],
            "words_ref": [[str(x) for x in g] for g in self.words_ref],
            "ph_num": list(self.ph_num),
            "game_required": self.game_required,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SentenceData":
        phones = [(float(s), float(e), str(m)) for s, e, m in d.get("phones", [])]
        notes = [Note.from_dict(nd) for nd in d.get("notes", [])]
        words = [(float(s), float(e), str(m)) for s, e, m in d.get("words", [])]
        texts = [(float(s), float(e), str(m)) for s, e, m in d.get("texts", [])]
        words_ref = [[str(x) for x in g] for g in d.get("words_ref", [])]
        ph_num = [int(x) for x in d.get("ph_num", [])]
        if ph_num and (min(ph_num) < 1 or sum(ph_num) != len(phones)):
            ph_num = []  # 保留已有编辑，重新补齐分组
        return cls(name=d.get("name", ""), phones=phones, notes=notes,
                   words=words, texts=texts, words_ref=words_ref, ph_num=ph_num,
                   game_required=bool(d.get("game_required", False)))

    @classmethod
    def _validate(cls, data, name):
        if not isinstance(data.get("phones"), list):
            raise ValueError("缺少音素列表")
        for key in ("notes", "words", "texts", "words_ref", "ph_num"):
            if not isinstance(data.get(key, []), list):
                raise ValueError(f"{key} 需要列表")
        if name and data.get("name") and data["name"] != name:
            raise ValueError(f"工作文件与句名不匹配，预期为 {name}")
        sd = cls.from_dict(data)
        if not sd.name:
            sd.name = name
        return sd

    def save(self, path: str | pathlib.Path) -> None:
        write_json(path, self.to_dict(), indent=1,
                   validate=lambda d: self._validate(d, self.name))

    @classmethod
    def load(cls, path: str | pathlib.Path, name: str = "") -> "SentenceData":
        return read_json(path, validate=lambda data: cls._validate(data, name))
