# -*- coding: utf-8 -*-
"""
后台加载、频谱缓存和推理线程。逐句生成 F0（RMVPE）+ GAME 音符，结果落盘并回传主线程。

- 队列式：可随时 enqueue（支持插队，优先处理当前选中的句子）
- 标准工程：`<根>/.dsl/<句名>.json`（音素 + 音符）、`<根>/.dsl/f0/<句名>.npz`（F0）
- 翻新工程：默认使用 csv 音符，只算 F0 → 缓存落数据集的
  `refurbish/cache/<工程名>/f0/<句名>.npz`
- 手动重跑 GAME 时使用编辑快照，不读写缓存，由主线程决定是否采纳结果
"""
from __future__ import annotations

import collections
import copy
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import numpy as np
import soundfile as sf
from PySide6.QtCore import QThread, Signal

from core.curve import FPS as CURVE_FPS, MouthCurveExtractor, load_curve, save_curve
from core.edit import (EditModel, seed_csv_groups, sync_word_marks, word_phone_counts,
                       word_phone_groups)
from core.paths import GAME_MODEL_DIR, MOUTH_MODEL, RMVPE_MODEL
from core.recording import cache_matches, file_version, read_spectrum_cache, save_spectrum_cache
from core.sentence import SentenceData
from core.spectrogram import spec_from_audio
from core.storage import WRITE_LOCK, DamagedFile
from core.textgrid_io import parse_textgrid, tier_items
from engine.f0 import F0Extractor, load_f0, save_f0
from engine.game import GameNoteAligner
from engine.onnx_util import last_provider


def read_work(project, name):
    try:
        return SentenceData.load(project.sentence_work_file(name), name)
    except FileNotFoundError:
        return None


def inference_ready(project, name: str) -> bool:
    """分组已手动修改的句子必须由用户重跑 GAME，不进入自动补音符队列。"""
    if not cache_matches(project.f0_dir / f"{name}.npz", project.wav_file(name)):
        return False
    if project.is_refurbish:
        return True
    try:
        sd = read_work(project, name)
    except DamagedFile:
        return False
    return sd is not None and (bool(sd.notes) or sd.game_required)


class Recording:
    """绑定本次推理的工程与原始音频版本，排队的 Qt 回调也需再次确认。"""

    def __init__(self, project, name):
        self.project = project
        self.path = project.wav_file(name)
        try:
            self.version = file_version(self.path)
        except OSError:
            self.version = ""

    def current(self) -> bool:
        try:
            return self.version == file_version(self.path)
        except OSError:
            return False

    def verify(self):
        if not self.current():
            raise OSError(f"录音已替换或不可用，未采用推理结果：{self.path}")


def sentence_data(project, name, classifier, data):
    """切句与批量导出共用一套数据，旧工作文件只补齐缺失的层。"""
    if project.is_refurbish:
        if data is None or not data.ph_num or not data.words:
            source = project.source_sentence(name)
            if data is None:
                data = source
            elif source is not None:
                seed_csv_groups(data, source)
        if data is None:
            raise ValueError(f"transcriptions.csv 中找不到 {name}")
    elif data is None or not data.words or len(data.words_ref) != len(data.words):
        tg = parse_textgrid(project.tg_dir / f"{name}.TextGrid", name)
        phones = tier_items(tg.phones)
        data = data or SentenceData(name, phones=phones)
        data.words = data.words or tier_items(tg.words)
        data.texts = data.texts or tier_items(tg.texts)
        data.words_ref = [[phones[i][2] for i in g]
                          for g in word_phone_groups(phones, data.words)]
        sync_word_marks(EditModel(data))
    if data.name != name:
        raise ValueError(f"工作文件与句名不匹配：{name}")
    if not data.ph_num:
        data.ph_num = classifier.compute_ph_num(
            [m for _, _, m in data.phones], word_phone_counts(data.phones, data.words))
    return data


def read_wav(path) -> tuple[np.ndarray, int]:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    return np.ascontiguousarray(x, dtype=np.float32), int(sr)


def read_f0(project, name):
    path = project.f0_dir / f"{name}.npz"
    if cache_matches(path, project.wav_file(name)):
        f0, _uv, hop = load_f0(path)
        return f0, hop
    return None, 0.01


def read_curve(project, name):
    path = project.curve_dir / f"{name}.npz"
    if cache_matches(path, project.wav_file(name), kind="curve"):
        return load_curve(path)
    return None, CURVE_FPS


class SentenceLoader(QThread):
    """只读入选中句的数据，耗时的频谱计算独立排队。"""

    def __init__(self, project, name, classifier, curve_visible):
        super().__init__()
        self.project, self.name = project, name
        self.classifier, self.curve_visible = classifier, curve_visible
        self.error = None
        self.f0 = None, 0.01
        self.curve = None, CURVE_FPS
        self.warnings = []

    def run(self):
        p, name = self.project, self.name
        try:
            self.recording = recording = Recording(p, name)
            self.data = sentence_data(p, name, self.classifier, read_work(p, name))
            self.samples, self.sr = read_wav(recording.path)
            try:
                self.f0 = read_f0(p, name)
            except Exception as e:
                self.warnings.append(f"F0 缓存损坏 {name}: {e}")
            if self.curve_visible:
                try:
                    self.curve = read_curve(p, name)
                except Exception as e:
                    self.warnings.append(f"口型缓存损坏 {name}: {e}")
            recording.verify()
        except Exception as e:
            self.error = e


class SpectrumWorker(QThread):
    sig_ready = Signal(object)

    def __init__(self, project, name, settings, *, recording=None, samples=None, sr=None):
        super().__init__()
        self.project, self.name = project, name
        self.recording = recording
        self.samples, self.sr = samples, sr
        self.options = dict(hop=int(settings.spec_hop), window=settings.spec_window,
                            max_freq=float(settings.spec_max_freq), mel_res=float(settings.spec_mel_res),
                            scale=settings.spec_scale, db_min=float(settings.spec_db_min),
                            db_max=float(settings.spec_db_max))
        self.spec = self.error = None

    def run(self):
        try:
            path = self.project.spectrum_dir / f"{self.name}.npz"
            rec = self.recording or Recording(self.project, self.name)
            if self.samples is None:  # 空闲时预先计算列表中的下一句
                self.samples, self.sr = read_wav(rec.path)
            self.spec = read_spectrum_cache(path, rec.version, self.sr, len(self.samples), self.options)
            missing = self.spec is None
            if missing:
                self.spec = spec_from_audio(self.samples, self.sr, **self.options)
            rec.verify()
            self.sig_ready.emit(self)
            if missing:
                save_spectrum_cache(path, rec.version, self.spec, self.options)
        except Exception as e:
            self.error = e


class _ProjectWorker(QThread):
    sig_progress = Signal(str, int, int, object)  # 当前句名, 已完成, 总数, 所属工程
    sig_failed = Signal(str, str, object)     # 句名, 错误, Recording

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self._queue: collections.deque[str | tuple[SentenceData, Recording]] = collections.deque()
        self._lock = Lock()
        self._stop = False
        # run 已退出循环、线程尚未结束时插入的任务也要执行。
        self.finished.connect(self._start_pending)

    # ---- 队列管理（主线程调用） ---------------------------------======
    def enqueue(self, names, front: bool = False, skip_cached: bool = True) -> int:
        if skip_cached:
            names = [n for n in names if not self._is_cached(n)]
        names = [n for n in names if n]
        if not names:
            return 0
        with self._lock:
            if front:
                for n in reversed(names):
                    if n in self._queue:
                        self._queue.remove(n)
                    self._queue.appendleft(n)
            else:
                queued = {n for n in self._queue if isinstance(n, str)}
                self._queue.extend(n for n in dict.fromkeys(names) if n not in queued)
            self._stop = False
        self._start_pending()
        return len(names)

    def _jobs(self):
        # 与 set_project 互斥，避免旧队列中的句名配上后打开的工程。
        while True:
            with self._lock:
                if self._stop or not self._queue:
                    return
                job, project = self._queue.popleft(), self.project
            if isinstance(job, str):
                yield job, Recording(project, job)
            else:
                yield job

    def _start_pending(self) -> None:
        if self._queue and not self._stop and not self.isRunning():
            self.start()

    def stop(self) -> None:
        with self._lock:
            self._stop = True
            self._queue.clear()

    def set_project(self, project) -> None:
        with self._lock:
            if self.project is not project:
                self._queue.clear()
                self.project = project

    def busy(self) -> bool:
        return self.isRunning()


class InferenceWorker(_ProjectWorker):
    sig_sentence = Signal(str, object, object)  # 句名, SentenceData, Recording
    sig_game = Signal(object, object, object)   # 输入快照, 重跑后的音符, Recording
    sig_provider = Signal(str)                 # 实际使用的推理设备
    sig_idle = Signal(int, object)             # 队列处理完毕，失败句数, 所属工程

    def __init__(self, project, parent=None):
        super().__init__(project, parent)
        self._extractor: F0Extractor | None = None
        self._aligner: GameNoteAligner | None = None
        self._classifier = None
        self._classifier_project = None
        self._pool: ThreadPoolExecutor | None = None    # F0 侧线程（与 GAME 并行）
        self._announced = False
        self._warmed = False

    def rerun_game(self, data: SentenceData) -> None:
        # 手动重跑使用点击时的音素及录音，排队期间也可能换文件。
        snapshot = (copy.deepcopy(data), Recording(self.project, data.name))
        with self._lock:
            self._queue.appendleft(snapshot)
            self._stop = False
        self._start_pending()

    def warmup(self) -> None:
        """预建会话 + 跑一次哑推理（打开工程后调用）。

        ONNX 首次运行要「建会话 + DML 图编译」，一次性约 3s（RMVPE 1s、
        GAME 2s）。把它挪到打开工程后的空闲时间，第一句就不会额外卡住。
        """
        if self.isRunning() or self._warmed:
            return                      # 一个 worker 只预热一次（切排序/刷新列表会重复调）
        self._warmed = True
        self._stop = False
        self.start()

    def _is_cached(self, name: str) -> bool:
        return inference_ready(self.project, name)

    # ---- 线程主体 -----------------------------------------------------
    def run(self) -> None:
        batch_project = self.project
        done = 0
        failed = 0
        self._warmed = True
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dsl-f0")
        try:
            if not self._queue:
                self._warmup()
            for job, context in self._jobs():
                project = context.project
                if project is not batch_project:
                    batch_project = project
                    done = failed = 0
                if isinstance(job, SentenceData):
                    try:
                        context.verify()
                        audio, sr = self._read_wav(context.path)
                        notes, _ = self._game_notes(audio, sr, job, project)
                        context.verify()
                        if self.project is project and not self._stop:
                            self.sig_game.emit(job, notes, context)
                    except Exception as e:
                        if self.project is project and not self._stop:
                            self.sig_failed.emit(job.name, f"GAME: {e}", context)
                    continue
                name = job
                try:
                    sd = self._process(name, context)
                    context.verify()
                    if not project.is_refurbish and not sd.notes and not sd.game_required:
                        # 推理期间人工保存过新边界，下一次使用最新工作文件。
                        with self._lock:
                            if self.project is project and not self._stop and name not in self._queue:
                                self._queue.appendleft(name)
                        continue
                    if self.project is project and not self._stop:
                        self.sig_sentence.emit(name, sd, context)
                except Exception as e:  # 单句失败不拖垮整批
                    if self.project is project and not self._stop:
                        failed += 1
                        self.sig_failed.emit(name, f"{type(e).__name__}: {e}", context)
                if self.project is not project or self._stop:
                    continue
                done += 1
                self.sig_progress.emit(name, done, done + len(self._queue), project)
        finally:
            self._pool.shutdown(wait=True)
            self._pool = None
        if done and batch_project is self.project and not self._stop:
            self.sig_idle.emit(failed, batch_project)

    def _warmup(self) -> None:
        """预建会话 + 哑推理。`_stop`（用户关窗）时立刻放弃，别拖着进程退出。"""
        if self._stop:
            return
        try:
            self._ensure_models()
            if self._stop:
                return
            silence = np.zeros(16000, dtype=np.float32)
            self._extractor.extract(silence, 16000)
            if self.project.is_refurbish:
                return                     # 翻新工程不跑 GAME → 无需预热对齐器
            self._aligner.align(
                np.zeros(88200, dtype=np.float32), 44100,
                [(0.0, 0.5, "SP"), (0.5, 1.0, "zh/a")], [2],
                uv_vocab=None, lang=self.project.main_lang)
        except Exception:
            pass                       # 哑推理失败无所谓，真推理时再报

    # ---- 单句处理 -----------------------------------------------------
    def _process(self, name: str, context: Recording | None = None) -> SentenceData:
        context = context or Recording(self.project, name)
        proj = context.project
        wav_path = context.path
        work_path = proj.sentence_work_file(name)
        f0_path = proj.f0_dir / f"{name}.npz"

        sd = read_work(proj, name)
        need_f0 = not cache_matches(f0_path, wav_path)
        if proj.is_refurbish:
            # 翻新：音符直接取自 csv（不做 GAME 推理），只需补 F0
            if sd is None:
                sd = proj.source_sentence(name) or SentenceData(name=name, phones=[], notes=[])
            if need_f0:
                audio, sr = self._read_wav(wav_path)
                self._ensure_models()
                self._f0_to_cache(audio, sr, f0_path, context)
            return sd

        need_notes = sd is None or (not sd.notes and not sd.game_required)
        if not need_notes and not need_f0:
            return sd

        before = sd.to_dict() if sd is not None else None
        audio, sr = self._read_wav(wav_path)
        if sd is None:
            tg = parse_textgrid(proj.tg_dir / f"{name}.TextGrid")
            sd = SentenceData(name, phones=tier_items(tg.phones),
                              words=tier_items(tg.words), texts=tier_items(tg.texts))
        self._ensure_models()          # 会话提前建好（避免两线程同时懒加载）

        # F0 与 GAME **并行**：F0 走 CPU、GAME 走 GPU，互不抢资源，
        # 单句墙钟从 (1.0 + 1.1)s 降到 ≈ max(1.0, 1.1)s。
        fut = None
        if need_f0:
            if self._pool is not None:
                fut = self._pool.submit(self._f0_to_cache, audio, sr, f0_path, context)
            else:                      # 非 run() 上下文（测试）→ 同步兜底
                self._f0_to_cache(audio, sr, f0_path, context)
        try:
            if need_notes:
                sd.notes, sd.ph_num = self._game_notes(audio, sr, sd, proj)
                sd.game_required = False
                # 用同一把写锁检查内容并保存，粗粒度时间戳不能区分连续两次保存。
                with WRITE_LOCK:
                    if self.project is proj and not self._stop:
                        current = read_work(proj, name)
                        if current is not None and current.to_dict() != before:
                            return current
                        if current is None and before is not None:
                            raise FileNotFoundError(work_path)
                        context.verify()
                        proj.save_sentence(sd)
        finally:
            # GAME 失败时也等 F0 落盘，让主窗口在收到失败通知时能加载曲线。
            if fut is not None:
                fut.result()
        return sd

    def _f0_to_cache(self, audio: np.ndarray, sr: int, f0_path, context) -> None:
        f0, uv = self._extractor.extract(audio, sr)
        context.verify()
        save_f0(f0_path, f0, uv, version=context.version)

    _read_wav = staticmethod(read_wav)

    def _ensure_models(self, game_only: bool = False) -> None:
        if not game_only and self._extractor is None:
            # RMVPE 走 **CPU**：9s 音频 CPU 0.23s / DML 0.88s
            # （rmvpe.onnx 362MB，DML 把算子切来切去 + GPU↔CPU 拷贝，反而慢 4 倍）。
            # GAME 仍是 GPU 快（8 步 segmenter：DML 127ms/步 vs CPU 247ms/步）。
            self._extractor = F0Extractor(RMVPE_MODEL, prefer_gpu=False)
        if (game_only or not self.project.is_refurbish) and self._aligner is None:
            self._aligner = GameNoteAligner(GAME_MODEL_DIR, prefer_gpu=True)

    def _game_notes(self, audio: np.ndarray, sr: int, sd: SentenceData, project):
        ph_num = sd.ph_num
        if not ph_num:
            if self._classifier_project is not project:
                self._classifier = project.make_classifier()
                self._classifier_project = project
            ph_num = self._classifier.compute_ph_num(
                [m for _, _, m in sd.phones], word_phone_counts(sd.phones, sd.words))
        if not ph_num or min(ph_num) <= 0 or sum(ph_num) != len(sd.phones):
            raise ValueError("ph_num 与音素数不匹配")
        self._ensure_models(game_only=True)
        notes = self._aligner.align(
            audio, sr, sd.phones, ph_num,
            uv_vocab=set(project.uv_vocab),
            lang=project.main_lang,
        )
        if not notes:
            raise ValueError("GAME 未生成音符")
        if not self._announced:
            self.sig_provider.emit(last_provider())
            self._announced = True
        return notes, ph_num


class MouthCurveWorker(_ProjectWorker):
    """后台计算**口型曲线**（R3MOE）：逐句推理 → 落缓存 `<curve_dir>/<句名>.npz` → 回传主线程。

    与 InferenceWorker 分开的原因：口型是**独立可关的面板**，默认不开；开了才建会话/算缓存，
    彼此不互相牵制（「批量预处理」不该顺带算出没人看的口型）。两个入口共用同一个线程：
      · 切句时缺缓存且面板可见 → enqueue([当前句], front=True)
      · 菜单「计算所有文件口型」    → enqueue(全部句名)
    已有缓存默认跳过；权重缺失时直接报一次失败并清空队列（不逐句刷屏）。

    走 **CPU**：小模型（约 40MB）+ 双层 BiLSTM，CPU 足够；也避免和 GAME 抢 DML 显存。
    """

    sig_curve = Signal(str, object, float, object)  # 句名, np.ndarray, fps, Recording
    sig_idle = Signal(object)                  # 队列处理完毕, 所属工程

    def _is_cached(self, name: str) -> bool:
        p = self.project
        return cache_matches(p.curve_dir / f"{name}.npz", p.wav_file(name), kind="curve")

    # ---- 线程主体 -----------------------------------------------------
    def run(self) -> None:
        batch_project = self.project
        done = 0
        extractor = MouthCurveExtractor(MOUTH_MODEL)
        if not extractor.available():
            # 权重缺失（用户未自备）：报一次就好，别逐句刷错
            with self._lock:
                name = self._queue[0] if self._queue else ""
                project = self.project
                self._queue.clear()
            self.sig_failed.emit(name, f"缺少口型模型权重: {MOUTH_MODEL}", Recording(project, name))
            self.sig_idle.emit(project)
            return
        for name, context in self._jobs():
            if context.project is not batch_project:
                batch_project = context.project
                done = 0
            try:
                curve = self._process(name, extractor, context)
                if context.project is self.project and not self._stop:
                    self.sig_curve.emit(name, curve, CURVE_FPS, context)
            except Exception as e:              # 单句失败不拖垮整批
                if context.project is self.project and not self._stop:
                    self.sig_failed.emit(name, f"{type(e).__name__}: {e}", context)
            if context.project is not self.project or self._stop:
                continue
            done += 1
            self.sig_progress.emit(name, done, done + len(self._queue), batch_project)
        if done and batch_project is self.project and not self._stop:
            self.sig_idle.emit(batch_project)

    def _process(self, name: str, extractor: MouthCurveExtractor,
                 context: Recording | None = None) -> np.ndarray:
        context = context or Recording(self.project, name)
        path = context.project.curve_dir / f"{name}.npz"
        x, sr = read_wav(context.path)
        curve = extractor.extract(x, sr)
        context.verify()
        save_curve(path, curve, CURVE_FPS, version=context.version)
        return curve
