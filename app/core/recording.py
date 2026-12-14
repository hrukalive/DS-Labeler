"""F0、口型和频谱缓存只属于提取时的那一版 WAV。"""
from __future__ import annotations

import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile
import zlib

import numpy as np

from core.spectrogram import SpecData, _mel_rows, pick_n_fft
from core.storage import replace_bytes

_CACHE_ERRORS = (OSError, ValueError, TypeError, KeyError, EOFError, OverflowError,
                 RuntimeError, BadZipFile, zlib.error)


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
    except _CACHE_ERRORS:
        return False


def _spectrum_key(version, sr, options):
    # 首项是频谱格式版本。配色和缩放只影响显示，不参与像素计算。
    return json.dumps([1, version, sr, options], sort_keys=True)


def save_spectrum_cache(path: Path, version: str, spec: SpecData, options: dict) -> None:
    """频谱比 F0 大得多，采用快速压缩，仍可用 np.load 直接读取。"""
    raw = BytesIO()
    key = _spectrum_key(version, spec.sr, options)
    with ZipFile(raw, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for name, value in (("key.npy", key), ("data.npy", spec.data)):
            with archive.open(name, "w") as member:
                np.save(member, value, allow_pickle=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_bytes(path, raw.getvalue())


def read_spectrum_cache(path: Path, version: str, sr: int, sample_count: int,
                        options: dict) -> SpecData | None:
    if not version or sample_count <= 0:
        return None
    try:
        with Path(path).open("rb") as source, np.load(source, allow_pickle=False) as cache:
            if str(cache["key"]) != _spectrum_key(version, sr, options):
                return None
            data = cache["data"]
        hop = options["hop"]
        fmax = options["max_freq"]
        fft = options.get("n_fft") or pick_n_fft(sr)
        rows = len(_mel_rows(min(fmax, sr / 2), options["mel_res"]))
        frames = 1 + (sample_count - fft % 2) // hop
        if not isinstance(data, np.ndarray) or data.dtype != np.uint8 or data.shape != (rows, frames):
            return None
        return SpecData(data, fps=sr / hop, sr=sr, hop=hop, n_rows=rows, fmax=fmax,
                        n_fft=fft, window=options["window"], scale=options["scale"])
    except _CACHE_ERRORS:
        return None
