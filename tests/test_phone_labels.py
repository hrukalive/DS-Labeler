"""Offscreen interaction tests for panel and piano-roll waveform labels."""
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
from core.sentence import SentenceData
from ui.views import CurveCanvas, GUTTER, SpectroRollView, ViewState, WaveformView


class PhoneLabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        state = ViewState(2)
        self.model = EditModel(SentenceData("test", [(0, 1, "AP"), (1, 2, "zh/sh")], []))
        self.canvases = (WaveformView(state), CurveCanvas(state), SpectroRollView(state, layers=("spec",)))
        self.roll = SpectroRollView(state, layers=("notes",))
        self.edits, self.seeks = [], []
        for view in (*self.canvases, self.roll):
            self.addCleanup(view.deleteLater)
            view.resize(GUTTER + 400, 200)
            view.set_model(self.model)
            view.sig_edit_phone.connect(self.edits.append)
            view.sig_seek.connect(self.seeks.append)

    def test_waveform_draws_names_with_and_without_audio(self):
        wave = self.canvases[0]
        with patch.object(wave, "_draw_phone_names", wraps=wave._draw_phone_names) as draw:
            for samples in (None, np.zeros(2000, dtype=np.float32)):
                wave.set_audio(samples, 1000)
                draw.reset_mock()
                wave.grab()
                draw.assert_called_once()
                self.assertEqual(draw.call_args.args[1], self.model.phones)

    def test_click_label_edits_and_only_blank_space_seeks(self):
        for view in (*self.canvases, self.roll):
            self.edits.clear()
            self.seeks.clear()
            QTest.mouseClick(view, Qt.LeftButton, pos=QPoint(GUTTER + 205, 8))
            self.assertEqual(self.edits, [1])
            self.assertEqual(self.seeks, [])
            QTest.mouseClick(view, Qt.LeftButton, pos=QPoint(GUTTER + 300, 8))
            QTest.mouseClick(view, Qt.LeftButton, pos=QPoint(GUTTER + 210, 40))
            self.assertEqual(self.edits, [1])
            self.assertEqual(self.seeks, [1.5, 1.05])

    def test_roll_waveform_labels_edit_but_blank_space_and_note_body_seek(self):
        roll = self.roll
        self.model.notes = [Note(0, 2, 60)]
        self.model.data.ph_num = [2]
        roll.set_audio(np.zeros(2000, dtype=np.float32), 1000)
        roll.grab()
        _, _, top, height = roll._wave_band_rect(self.model.notes)
        y = round(top + height / 2)
        for x in (100, 300):
            QTest.mouseClick(roll, Qt.LeftButton, pos=QPoint(GUTTER + x, y))
        self.assertEqual(self.edits, [0, 1])
        self.assertEqual(self.seeks, [])
        QTest.mouseClick(roll, Qt.LeftButton, pos=QPoint(GUTTER + 250, y))
        QTest.mouseClick(roll, Qt.LeftButton, pos=QPoint(GUTTER + 300, round(roll.midi_to_y(60))))
        self.assertEqual(self.edits, [0, 1])
        self.assertEqual(self.seeks, [1.25, 1.5])
        self.assertEqual(roll.state.sel_note, 0)

    def test_clipped_spectrum_label_does_not_open_a_second_dialog(self):
        spec = self.canvases[-1]
        spec.state.t0, spec.state.span = 1.25, .75
        with patch("ui.views.QInputDialog.getText") as prompt:
            QTest.mouseDClick(spec, Qt.LeftButton, pos=QPoint(GUTTER + 8, 8))
            prompt.assert_not_called()
        self.assertEqual(self.edits, [1])
        self.assertEqual(self.seeks, [])

    def test_only_modifier_split_requests_inline_editor(self):
        wave, curve, spec = self.canvases
        start = QPoint(GUTTER + 203, 8)
        end = QPoint(GUTTER + 240, 8)
        QTest.mousePress(wave, Qt.LeftButton, pos=start)
        QTest.mouseMove(wave, end)
        QTest.mouseRelease(wave, Qt.LeftButton, pos=end)
        self.assertEqual(self.model.phones[1][0], 1.2)
        self.assertEqual(self.edits, [])
        with patch("ui.views.QInputDialog.getText") as prompt:
            QTest.mouseClick(curve, Qt.LeftButton, Qt.ControlModifier, QPoint(GUTTER + 250, 8))
            prompt.assert_not_called()
        self.assertEqual(self.model.phones[1], (1.2, 1.25, "zh/sh"))
        previews = []
        spec.sig_play_phoneme.connect(lambda s, e: previews.append((s, e)))
        QTest.mouseClick(spec, Qt.RightButton, pos=QPoint(GUTTER + 255, 8))
        self.assertEqual(previews, [(1.25, 2)])
        self.assertEqual(self.edits, [1])
        self.assertEqual(self.seeks, [])
