"""Pitch cache delivery to the active piano roll."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import numpy as np
import onnxruntime  # noqa: F401 - must load before Qt on Windows
from PySide6.QtWidgets import QApplication

from core.edit import EditModel
from core.export import export_ds
from core.notes import Note
from core.project import KIND_REFURBISH, Project
from core.recording import cache_matches, file_version
from core.sentence import SentenceData
from engine.f0 import save_f0
from ui.main_window import MainWindow
from ui.worker import InferenceWorker, MouthCurveWorker, Recording


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_refurbish_pitch_arrives_without_overwriting_edited_notes(self):
        with TemporaryDirectory() as tmp:
            project = Project(root=Path(tmp), kind=KIND_REFURBISH)
            project.wav_file("test").touch()
            source = SentenceData("test", [(0, 1, "a")], [Note(0, 1, 55)])
            source.save(project.sentence_work_file("test"))
            with patch("ui.main_window.load_app_settings", return_value=(project.settings, {})):
                window = MainWindow()
            self.addCleanup(window.deleteLater)
            window.project = project
            window._current = "test"
            window.editor = EditModel(source)
            window.editor.notes[0].midi = 57
            window.editor.dirty = True
            window.view.set_model(window.editor)
            worker = InferenceWorker(project)
            with (
                patch.object(worker, "_read_wav", return_value=(np.zeros(16000), 16000)),
                patch("ui.worker.F0Extractor") as extractor,
            ):
                extractor.return_value.extract.return_value = (np.full(101, 220.), np.zeros(101, bool))
                data = worker._process("test")
            window._on_sentence_ready("test", data)
            self.assertEqual(window.view._split_midi_pair(0, 0.5, 1), (57, 57))
            self.assertEqual(window.editor.notes[0].midi, 57)
            self.assertTrue(window.editor.dirty)

    def test_game_failure_keeps_pitch_and_reports_failed_batch(self):
        with TemporaryDirectory() as tmp:
            project = Project(root=Path(tmp))
            project.wav_dir.mkdir()
            project.wav_file("test").touch()
            SentenceData("test", [(0, 1, "a")]).save(project.sentence_work_file("test"))
            with patch("ui.main_window.load_app_settings", return_value=(project.settings, {})):
                window = MainWindow()
            self.addCleanup(window.deleteLater)
            window.project = project
            window._current = "test"
            worker = InferenceWorker(project)
            worker.sig_failed.connect(window._on_infer_failed)
            worker.sig_progress.connect(window._on_infer_progress)
            worker.sig_idle.connect(window._on_infer_idle)
            worker._queue.append("test")
            with (
                patch.object(worker, "_warmup"),
                patch.object(worker, "_read_wav", return_value=(np.zeros(16000), 16000)),
                patch.object(worker, "_game_notes", side_effect=FileNotFoundError("GAME")),
                patch("ui.worker.F0Extractor") as extractor,
            ):
                extractor.return_value.extract.return_value = (np.full(101, 220.), np.zeros(101, bool))
                worker.run()
            self.assertTrue((project.f0_dir / "test.npz").is_file())
            self.assertIsNotNone(window.view._f0)
            self.assertEqual(window.view._f0[0], 220)
            self.assertIn("失败", window.statusBar().currentMessage())

    def test_mouth_job_and_queued_callback_stay_with_the_original_project(self):
        with TemporaryDirectory() as tmp:
            a, b = [Project(Path(tmp) / n) for n in ("a", "b")]
            for p in (a, b):
                p.wav_dir.mkdir(parents=True)
                p.wav_file("test").touch()
            worker = MouthCurveWorker(a)
            extractor = Mock()
            context = Recording(a, "test")

            def switch(*args):
                worker.set_project(b)
                return np.ones(10)

            extractor.extract.side_effect = switch
            with patch("ui.worker.sf.read", return_value=(np.zeros((10, 1)), 44100)):
                curve = worker._process("test", extractor)
            cache = a.curve_dir / "test.npz"
            self.assertTrue(cache_matches(cache, a.wav_file("test"), kind="curve"))
            self.assertFalse((b.curve_dir / "test.npz").exists())
            with patch("ui.main_window.load_app_settings", return_value=(b.settings, {})):
                window = MainWindow()
            self.addCleanup(window.deleteLater)
            window._current = "test"
            window.project = b
            with patch.object(window, "_set_curve") as apply:
                window._on_curve_ready("test", curve, 50., context)
                window.project = a
                a.wav_file("test").write_bytes(b"replaced")
                window._on_curve_ready("test", curve, 50., context)
                apply.assert_not_called()
            self.assertFalse(cache_matches(cache, a.wav_file("test"), kind="curve"))

    def test_old_corrupt_or_replaced_pitch_is_not_reused_or_exported(self):
        with TemporaryDirectory() as tmp:
            p = Project(Path(tmp), kind=KIND_REFURBISH)
            wav = p.wav_file("test")
            wav.write_bytes(b"first")
            item = SentenceData("test", [(0, 1, "a")], [Note(0, 1, 55)], ph_num=[1])
            worker = InferenceWorker(p)
            path = p.f0_dir / "test.npz"

            def check(expected):
                self.assertEqual(worker._is_cached("test"), expected)
                out = export_ds(p.root, [item], None, f0_dir=p.f0_dir, wav_dir=p.wav_dir)
                row, = json.loads((out / "test.ds").read_text(encoding="utf8"))
                self.assertEqual("f0_seq" in row, expected)

            save_f0(path, np.ones(1), np.zeros(1))
            check(False)
            save_f0(path, np.ones(1), np.zeros(1), version=file_version(wav))
            check(True)
            # Same size and same mtime, but a new file in the same location.
            replacement = p.root / "replacement.wav"
            replacement.write_bytes(b"other")
            stamp = wav.stat().st_mtime_ns
            os.utime(replacement, ns=(stamp, stamp))
            replacement.replace(wav)
            check(False)
            path.write_bytes(b"broken")
            check(False)

    def test_late_game_signals_cannot_touch_another_project_or_recording(self):
        with TemporaryDirectory() as tmp:
            a, b = [Project(Path(tmp) / n) for n in ("a", "b")]
            for p in (a, b):
                p.wav_dir.mkdir(parents=True)
                p.wav_file("test").touch()
            with patch("ui.main_window.load_app_settings", return_value=(b.settings, {})):
                window = MainWindow()
            self.addCleanup(window.deleteLater)
            window._current = "test"
            window.project = b
            snapshot = SentenceData("test", [(0, 1, "a")], ph_num=[1])
            window.editor = EditModel(snapshot)
            window._game_pending.add("test")
            worker = InferenceWorker(a)
            worker.sig_game.connect(window._on_game_ready)
            worker.sig_failed.connect(window._on_infer_failed)
            worker.sig_progress.connect(window._on_infer_progress)
            worker.sig_idle.connect(window._on_infer_idle)
            result = [Note(0, 1, 65)]
            old = Recording(a, "test")
            before = window.statusBar().currentMessage()
            worker.sig_game.emit(snapshot, result, old)
            worker.sig_failed.emit("test", "GAME: late failure", old)
            worker.sig_progress.emit("test", 1, 1, a)
            worker.sig_idle.emit(1, a)
            self.assertEqual(window.statusBar().currentMessage(), before)
            self.assertFalse((b.work_dir / "run.log").exists())
            self.assertEqual(window.editor.notes, [])
            self.assertIn("test", window._game_pending)
            current = Recording(b, "test")
            b.wav_file("test").write_bytes(b"other recording")
            worker.sig_game.emit(snapshot, result, current)
            self.assertEqual(window.editor.notes, [])
            self.assertNotIn("test", window._game_pending)

    def test_wav_changed_mid_extraction_cannot_publish_pitch(self):
        with TemporaryDirectory() as tmp:
            p = Project(Path(tmp), kind=KIND_REFURBISH)
            p.wav_file("test").touch()
            worker = InferenceWorker(p)
            worker._extractor = Mock()

            def replace(*args):
                p.wav_file("test").write_bytes(b"new")
                return np.ones(1), np.zeros(1)

            worker._extractor.extract.side_effect = replace
            with (patch.object(worker, "_read_wav", return_value=(np.zeros(1), 16000)),
                  self.assertRaisesRegex(OSError, "test.wav")):
                worker._process("test")
            self.assertFalse((p.f0_dir / "test.npz").exists())
