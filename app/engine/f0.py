# -*- coding: utf-8 -*-
"""
RMVPE F0 提取（ONNX，支持 RVC 的 mel 输入和内置前后处理的波形输入）。

- 输入：任意采样率 mono float32；内部重采样到 16kHz
- 输出：f0（Hz，未发声帧为 0）+ uv（bool，**True = 未发声**，与 RMVPE 参考一致），
  帧长固定 0.01s；绘制/判声请用 f0 > 0
- 缓存：`.dsl/f0/<句名>.npz`（f0/uv/hop），打开工程秒载不重跑
"""
from __future__ import annotations

import pathlib
from functools import cache

import numpy as np

from core.spectrogram import magnitude_spectrum
from engine.onnx_util import make_session, resample

RMVPE_SR = 16000          # RMVPE 要求 16k
RMVPE_HOP = 0.01          # 帧长 10ms
RMVPE_THRESHOLD = 0.03    # 与 rmvpe 参考实现一致


@cache
def _mel_filters() -> np.ndarray:
    """RVC 使用 128 个 HTK mel 三角滤波器，按 Slaney 方式做面积归一化。"""
    # HTK mel 等间距等价于频率加 700 Hz 后等比取点。
    edges = np.geomspace(30 + 700, 8000 + 700, 130) - 700
    bins = np.fft.rfftfreq(1024, 1 / RMVPE_SR)
    slopes = (bins - edges[:-1, None]) / np.diff(edges)[:, None]
    weights = np.maximum(0, np.minimum(slopes[:-1], 1 - slopes[1:])).astype(np.float32)
    weights *= (2 / (edges[2:] - edges[:-2]))[:, None]
    return weights


def _decode_salience(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RVC 每帧输出 360 个音高分数。仅在峰值左右各 4 格内做加权平均。"""
    voiced = scores.max(axis=1) > RMVPE_THRESHOLD
    f0 = np.zeros(len(scores), dtype=np.float32)
    rows = np.flatnonzero(voiced)[:, None]
    peaks = scores.argmax(axis=1)[voiced, None]
    bins = peaks + np.arange(-4, 5)
    weights = np.pad(scores, ((0, 0), (4, 4)))[rows, bins + 4]
    mean_bin = (bins * weights).sum(axis=1) / weights.sum(axis=1)
    # 第 0 格为 31.7 Hz，每格 20 音分，即每八度 60 格。
    f0[voiced] = 31.7 * 2 ** (mean_bin / 60)
    return f0, ~voiced


class F0Extractor:
    """RMVPE ONNX 包装（懒加载，进程内复用）。"""

    def __init__(self, model_path: str | pathlib.Path, prefer_gpu: bool = True):
        self.model_path = str(model_path)
        self.prefer_gpu = prefer_gpu
        self._session = None

    def _ensure(self):
        if self._session is None:
            self._session = make_session(self.model_path, self.prefer_gpu)

    def extract(self, samples: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
        """返回 (f0[Hz], uv[bool])，帧长 0.01s。"""
        self._ensure()
        x = resample(samples, sr, RMVPE_SR)
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if (len(inputs) == len(outputs) == 1 and len(inputs[0].shape) == 3
                and inputs[0].shape[1] == 128):
            return self._extract_rvc(x, inputs[0].name, outputs[0].name)
        if {i.name for i in inputs} != {"waveform", "threshold"}:
            raise ValueError(f"不支持的 RMVPE 输入: {[(i.name, i.shape) for i in inputs]}")
        waveform = x[None, :].astype(np.float32)
        threshold = np.array(RMVPE_THRESHOLD, dtype=np.float32)
        f0, uv = self._session.run(
            ["f0", "uv"], {"waveform": waveform, "threshold": threshold})
        return f0[0].astype(np.float32), uv[0].astype(bool)

    def _extract_rvc(self, x: np.ndarray, input_name: str,
                     output_name: str) -> tuple[np.ndarray, np.ndarray]:
        """RVC 的 ONNX 只包含网络，输入是固定参数的 log-mel 幅度谱。"""
        # 模型用周期 Hann 窗，帧中心在 0、160、320… 采样点。
        mag = magnitude_spectrum(x, np.hanning(1025)[:-1], round(RMVPE_SR * RMVPE_HOP), "reflect")
        mel = _mel_filters() @ mag
        log_mel = np.log(np.maximum(mel, 1e-5))
        # 网络按 32 帧对齐，仅保留原始时间轴上的帧。
        frames = log_mel.shape[1]
        padded = np.pad(log_mel, ((0, 0), (0, -frames % 32)))
        scores, = self._session.run([output_name], {input_name: padded[None, :]})
        if scores.shape != (1, padded.shape[1], 360):
            raise ValueError(f"不支持的 RMVPE 输出维度: {scores.shape}")
        return _decode_salience(scores[0, :frames])


# ---- 缓存读写 -------------------------------------------------------------
def save_f0(path: str | pathlib.Path, f0: np.ndarray, uv: np.ndarray,
            hop: float = RMVPE_HOP) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, f0=f0.astype(np.float32), uv=uv.astype(bool),
                        hop=np.float32(hop))


def load_f0(path: str | pathlib.Path) -> tuple[np.ndarray, np.ndarray, float]:
    with np.load(str(path)) as z:
        return (z["f0"].astype(np.float32), z["uv"].astype(bool), float(z["hop"]))
