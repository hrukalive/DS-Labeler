"""Pitch cache delivery to the active piano roll."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import numpy as np
import onnxruntime  # noqa: F401 - must load before Qt on Windows
from PySide6.QtWidgets import QApplication

from core.edit import EditModel
from core.notes import Note
from core.project import KIND_REFURBISH, Project
from core.sentence import SentenceData
from ui.main_window import MainWindow
from ui.worker import InferenceWorker


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_refurbish_pitch_arrives_without_overwriting_edited_notes(self):
        with TemporaryDirectory() as tmp, patch("core.project.REFURBISH_DIR", Path(tmp)):
            project = Project(root=Path(tmp), kind=KIND_REFURBISH)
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
