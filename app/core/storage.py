"""工程和句子共用的 JSON 写入、备份和显式恢复。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

# 推理的版本检查和写入必须与人工保存互斥。
WRITE_LOCK = RLock()
_INVALID_DATA = (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError)


def _invalid_number(value):
    raise ValueError(f"无效数值 {value}")


def _decode(raw, validate):
    data = json.loads(raw.decode("utf-8-sig"), parse_constant=_invalid_number)
    if not isinstance(data, dict):
        raise ValueError("需要 JSON 对象")
    if validate:
        parsed = validate(data)
        if parsed is not None:
            return parsed
    return data


def _write_temp(path, raw, suffix=".tmp"):
    file = NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=suffix, delete=False)
    tmp = Path(file.name)
    try:
        with file:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def replace_bytes(path, raw):
    tmp = _write_temp(path, raw)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class DamagedFile(ValueError):
    """读取失败时由界面决定是否恢复，后台任务不能自行覆盖。"""

    def __init__(self, path, cause, validate):
        super().__init__(f"无法读取 {path}\n{cause}")
        self.path = path
        self.backup = path.with_name(path.name + ".bak")
        self.validate = validate

    def can_restore(self):
        try:
            _decode(self.backup.read_bytes(), self.validate)
        except (OSError, *_INVALID_DATA):
            return False
        return True

    def restore(self):
        with WRITE_LOCK:
            raw = self.backup.read_bytes()
            _decode(raw, self.validate)
            try:
                damaged = self.path.read_bytes()
            except FileNotFoundError:
                damaged = None
            if damaged is not None:
                # 对话框打开期间可能已被其他操作修复。
                try:
                    _decode(damaged, self.validate)
                except _INVALID_DATA:
                    _write_temp(self.path, damaged, ".damaged")
                else:
                    return
            replace_bytes(self.path, raw)


def read_json(path, *, optional=False, validate=None):
    path = Path(path)
    try:
        return _decode(path.read_bytes(), validate)
    except FileNotFoundError as exc:
        if path.with_name(path.name + ".bak").exists():
            raise DamagedFile(path, exc, validate) from exc
        if not optional:
            raise
    except (OSError, *_INVALID_DATA) as exc:
        raise DamagedFile(path, exc, validate) from exc
    return None


def write_json(path, data, *, indent=2, validate=None):
    path = Path(path)
    if validate:
        validate(data)
    raw = json.dumps(data, ensure_ascii=False, indent=indent, allow_nan=False).encode("utf8")
    with WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            old = path.read_bytes()
        except FileNotFoundError as exc:
            if path.with_name(path.name + ".bak").exists():
                raise DamagedFile(path, exc, validate) from exc
        else:
            if old == raw:
                return
            try:
                _decode(old, validate)
            except _INVALID_DATA as exc:
                raise DamagedFile(path, exc, validate) from exc
            replace_bytes(path.with_name(path.name + ".bak"), old)
        replace_bytes(path, raw)
