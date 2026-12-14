"""F0 与口型缓存只属于提取时的那一版 WAV。"""
from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile
import zlib

import numpy as np

from core.storage import replace_bytes


def file_version(path: Path) -> str:
    info = path.stat()
    return f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}"


def save_cache(path, version, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = BytesIO()
    np.savez_compressed(raw, version=version, **arrays)
    replace_bytes(path, raw.getvalue())


@lru_cache(maxsize=4096)
def _cached_version(path, stamp, kind):
    # 同一工作目录在打开、筛选和入队时会被反复查询，每一版 NPZ 只解压一次。
    with np.load(path) as data:
        if "version" not in data:
            return ""
        version = str(data["version"])
        values = data[kind]
        step = float(data["hop" if kind == "f0" else "fps"])
        if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
                or not np.isfinite(step) or step <= 0):
            return ""
        if kind == "f0" and data["uv"].shape != values.shape:
            return ""
        return version


def cache_matches(path: Path, wav_path: Path, *, kind="f0") -> bool:
    try:
        version = _cached_version(path, file_version(path), kind)
        return bool(version) and version == file_version(wav_path)
    except (OSError, ValueError, TypeError, KeyError, EOFError, OverflowError,
            RuntimeError, BadZipFile, zlib.error):
        return False
