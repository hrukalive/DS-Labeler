"""Count work during real offscreen drags without relying on machine-specific timings."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import numpy as np
import onnxruntime  # noqa: F401 - load before Qt on Windows
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from core.edit import EditModel
from core.notes import Note
from core.project import ProjectSettings
from core.sentence import SentenceData
from ui.main_window import MainWindow
from ui.views import GUTTER, SpectroRollView, ViewState


class DragPerformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.model = EditModel(SentenceData(
            "test", [(i, i + 1, m) for i, m in enumerate("abcd")],
            [Note(0, 2, 60), Note(2, 4, 65)],
            words=[(0, 2, "甲"), (2, 4, "乙")], ph_num=[2, 2]))

    def test_word_drag_updates_only_on_snap_and_refreshes_panels_on_release(self):
        with (patch("ui.main_window.load_app_settings", return_value=(ProjectSettings(), {})),
              patch.object(MainWindow, "_load_recent", return_value=[]),
              patch("ui.main_window.AudioEngine")):
            w = MainWindow()
        self.addCleanup(w.deleteLater)
        w.editor = self.model
        w.state.set_duration(4)
        bar = w.tier_bar
        bar.resize(GUTTER + 400, bar.height())
        bar.set_model(self.model)
        w._update_tier_bar()
        with (patch.object(w, "_refresh_views") as refresh,
              patch.object(w, "_update_tier_bar", wraps=w._update_tier_bar) as update):
            QTest.mousePress(bar, Qt.LeftButton, pos=QPoint(GUTTER + 200, 10))
            for x in (198, 175, 125, 117, 101):
                QTest.mouseMove(bar, QPoint(GUTTER + x, 10))
            update.assert_called_once()
            self.assertEqual(bar.rows[0].items[1][0], 1)
            refresh.assert_not_called()
            QTest.mouseRelease(bar, Qt.LeftButton, pos=QPoint(GUTTER + 101, 10))
            refresh.assert_called()
        self.assertEqual(self.model.words[1][0], 1)
        self.model.undo()
        self.assertEqual(self.model.words[1][0], 2)

    def test_roll_reuses_geometry_until_data_or_projection_changes(self):
        roll = SpectroRollView(ViewState(4), layers=("notes",))
        self.addCleanup(roll.deleteLater)
        roll.resize(GUTTER + 400, 540)
        roll.set_model(self.model)
        samples = np.tile([-.5, .5], 2000)
        roll.set_audio(samples, 1000)
        roll.set_f0(np.array([220, 240, 0, 260, 280]), hop=.5)
        with (patch.object(roll, "_wave_path", wraps=roll._wave_path) as wave,
              patch.object(roll, "_build_f0_lines", wraps=roll._build_f0_lines) as pitch):
            roll.grab()
            self.assertEqual(len(roll._f0_lines), 2)
            QTest.mousePress(roll, Qt.LeftButton, pos=QPoint(GUTTER + 100, 30))
            QTest.mouseMove(roll, QPoint(GUTTER + 120, 30))
            self.assertEqual(self.model.phones[1][0], 1.2)
            roll.grab()
            QTest.mouseRelease(roll, Qt.LeftButton, pos=QPoint(GUTTER + 120, 30))
            self.assertEqual((wave.call_count, pitch.call_count), (2, 1))
            self.model.notes[0].end = self.model.notes[1].start = 2.1
            roll.grab()
            self.assertEqual((wave.call_count, pitch.call_count), (4, 1))
            roll.state.span = 3
            roll.grab()
            self.assertEqual((wave.call_count, pitch.call_count), (6, 2))
            roll.set_pitch_view(row_h=22)
            roll.grab()
            self.assertEqual((wave.call_count, pitch.call_count), (8, 3))
            roll.set_audio(samples[::-1], 1000)
            roll.set_f0(np.array([330, 350]), hop=.1)
            roll.grab()
            self.assertEqual((wave.call_count, pitch.call_count), (10, 4))
            self.assertEqual(len(roll._f0_lines), 1)
