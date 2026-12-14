# -*- coding: utf-8 -*-
"""
DS-Labeler 入口
DiffSinger 数据集标注工具 —— TG 音素标记 + 音高（MIDI/音符）标记一体化软件

GAME 推理使用 ONNX 模型 + onnxruntime-directml（GPU），无需 PyTorch。
"""
import os
import sys

# ---- 环境引导 -------------------------------------------------------------
# 内嵌 Python 是嵌入式分发：存在 python312._pth 时 PYTHONPATH 被忽略，
# 因此 DS-Labeler 自带的 site-packages（后续补装的依赖）必须在入口手动注入。
if "__compiled__" not in globals():
    _APP_DIR = os.path.dirname(os.path.abspath(__file__))
    if _APP_DIR not in sys.path:
        sys.path.insert(0, _APP_DIR)
    _SP_DIR = os.path.join(os.path.dirname(_APP_DIR), "site-packages")
    if os.path.isdir(_SP_DIR) and _SP_DIR not in sys.path:
        sys.path.insert(0, _SP_DIR)

from core.paths import ROOT

# ---- 关键导入顺序（务必保持）---------------------------------------------
# onnxruntime 必须先于旧版 Qt 绑定导入：旧版 Qt 绑定会加载旧版 VC 运行时 DLL，与
# onnxruntime_pybind11_state 冲突；若在其后导入会报「DLL 初始化例程失败」。
# RMVPE/GAME 推理都依赖 onnxruntime-directml，须先于 Qt 绑定导入。
try:
    import onnxruntime  # noqa: F401
except Exception as _e:  # 缺 onnxruntime 时不阻塞 UI 启动，推理入口再提示
    print(f"[warn] onnxruntime 不可用，推理功能将不可用：{_e}")


def _install_excepthook() -> None:
    """未捕获异常（含 Qt 槽函数内）写进 .dsl/run.log，避免静默崩溃丢数据。"""
    import traceback

    def _hook(etype, value, tb):
        text = "".join(traceback.format_exception(etype, value, tb))
        traceback.print_exc()
        try:
            import datetime
            log = ROOT / ".dsl" / "run.log"
            os.makedirs(os.path.dirname(log), exist_ok=True)
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(log, "a", encoding="utf8") as f:
                f.write(f"[{ts}] [crash]\n{text}\n")
        except Exception:
            pass
        sys.__excepthook__(etype, value, tb)

    sys.excepthook = _hook


def main() -> int:
    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow
    from ui.theme import apply_theme

    app = QApplication(sys.argv)
    app.setApplicationName("DS-Labeler")
    app.setOrganizationName("DS-Labeler")
    apply_theme(app)

    if sys.argv[1:] == ["--self-test"]:
        _self_test()
        return 0
    win = MainWindow()
    win.show()
    if len(sys.argv) == 2 and os.path.exists(sys.argv[1]):
        win._open_project_at(sys.argv[1])

    return app.exec()


def _self_test() -> None:
    """用临时数据集检查发布包的工程读写、内置词典和三个外置模型。"""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import numpy as np
    import soundfile as sf
    from core.curve import MouthCurveExtractor
    from core.paths import GAME_MODEL_DIR, MOUTH_MODEL, RMVPE_MODEL
    from core.phonemes import PhonemeClassifier
    from core.project import KIND_REFURBISH, Project, find_refurbish_project
    from core.recording import read_spectrum_cache
    from core.sentence import SentenceData
    from core.spectrogram import spec_from_audio
    from engine.f0 import F0Extractor
    from engine.game import GameNoteAligner
    from engine.onnx_util import last_provider
    from ui.worker import SentenceLoader, SpectrumWorker

    sr = 22050
    tone = (0.2 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
    tables = PhonemeClassifier().tables
    assert tables["en"].liquids and all(t.vowels and t.consonants for t in tables.values())
    assert spec_from_audio(tone, sr).n_frames > 0
    f0, _ = F0Extractor(RMVPE_MODEL, prefer_gpu=False).extract(tone, sr)
    assert abs(np.median(f0) - 220) < 2
    notes = GameNoteAligner(GAME_MODEL_DIR).align(tone, sr, [(0, 1, "zh/a")], [1])
    assert notes and abs(notes[-1].end - 1) < 0.02
    report = f"RMVPE {np.median(f0):.2f} Hz\nGAME {last_provider()}\n"
    if MOUTH_MODEL.is_file():
        curve = MouthCurveExtractor(MOUTH_MODEL).extract(tone, sr)
        assert len(curve) >= 50 and np.isfinite(curve).all()
        report += f"R3MOE {len(curve)} frames\n"
    with TemporaryDirectory() as tmp:
        dataset = Path(tmp) / "voice" / "raw"
        (dataset / "wavs").mkdir(parents=True)
        sf.write(dataset / "wavs" / "tone.wav", tone, sr)
        csv = dataset / "transcriptions.csv"
        csv.write_text("name,ph_seq,ph_dur\ntone,a,1\n", encoding="utf8")
        project = Project.create(csv, csv.name, kind=KIND_REFURBISH)
        assert project.project_file.parent == dataset / "refurbish"
        data = project.source_sentence("tone")
        data.phones = [(0, 1, "changed")]
        project.save_sentence(data)
        project.excluded.add("tone")
        project.save_progress()
        loader = SentenceLoader(project, "tone", project.make_classifier(), False)
        loader.start()
        loader.wait()
        assert loader.error is None and loader.data.phones == data.phones
        spectrum = SpectrumWorker(project, "tone", project.settings, recording=loader.recording,
                                  samples=loader.samples, sr=loader.sr)
        spectrum.start()
        spectrum.wait()
        assert spectrum.error is None
        cached = read_spectrum_cache(project.spectrum_dir / "tone.npz", loader.recording.version,
                                     loader.sr, len(loader.samples), spectrum.options)
        assert cached is not None and np.array_equal(cached.data, spectrum.spec.data)
        report += "Background sentence load and spectrum cache OK\n"
        moved = dataset.parent.rename(Path(tmp) / "moved")
        reopened = find_refurbish_project(moved)
        assert reopened.dataset_dir == moved / "raw" and "tone" in reopened.excluded
        assert SentenceData.load(reopened.sentence_work_file("tone")).phones == data.phones
        report += "Dataset move and reopen OK\n"
    log = ROOT / ".dsl" / "self-test.log"
    log.parent.mkdir(exist_ok=True)
    log.write_text(report, encoding="utf8")


if __name__ == "__main__":
    _install_excepthook()
    sys.exit(main())
