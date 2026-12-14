"""Keyboard navigation in the piano roll, with the editor's real focus chain."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import onnxruntime  # noqa: F401 - load before Qt on Windows
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from core.edit import EditModel
from core.notes import Note
from core.project import ProjectSettings
from core.sentence import SentenceData
from ui.main_window import MainWindow


class NoteNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        with (patch("ui.main_window.load_app_settings", return_value=(ProjectSettings(), {})),
              patch.object(MainWindow, "_load_recent", return_value=[]),
              patch("ui.main_window.AudioEngine")):
            self.win = w = MainWindow()
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.hide)
        w.audio.playing = False
        w.audio.current_pos.return_value = -1
        w.state.set_duration(8)
        w.state.span = 2
        w.editor = EditModel(SentenceData("test", [(0, 1, "a"), (1, 2, "b")], [
            Note(0, 1, 60), Note(1, 2, 61, slur=True), Note(2, 5, 0, rest=True),
            Note(5, 6, 78), Note(6, 8, 0, rest=True)]))
        self.views = (w.view, w.spec_view, w.wave, w.curve)
        for view in (*self.views, w.tier_bar):
            view.set_model(w.editor)
        w._update_tier_bar()
        self.seeks = []
        w.view.sig_seek.connect(self.seeks.append)
        w.show()
        w.view.setFocus()
        self.app.processEvents()
        pos = QPoint(round(w.view.t_to_x(.5)), round(w.view.midi_to_y(60)))
        QTest.mouseClick(w.view, Qt.LeftButton, pos=pos)
        self.assertEqual(w.state.sel_note, 0)
        self.seeks.clear()

    def test_tab_includes_slurs_skips_rests_and_shows_destination(self):
        w = self.win
        shifted = []
        w.view.sig_viewport.connect(lambda: shifted.append(w.state.t0))
        for mods, i in ((Qt.NoModifier, 1), (Qt.NoModifier, 3), (Qt.ShiftModifier, 1)):
            QTest.keyClick(self.app.focusWidget(), Qt.Key_Tab, mods)
            note = w.editor.notes[i]
            self.assertEqual(w.state.sel_note, i)
            self.assertEqual(w.state.play_start, note.start)
            self.assertTrue(all(v._play_pos == note.start for v in self.views))
            self.assertLessEqual(w.state.t0, note.start)
            self.assertGreaterEqual(w.state.t0 + w.state.span, note.end)
            self.assertTrue(w.view.hasFocus())
        self.assertEqual(self.seeks, [1, 5, 1])
        self.assertEqual(len(shifted), 2)
        self.assertFalse(w.editor.dirty)

    def test_both_ends_keep_focus_and_selection(self):
        w = self.win
        for i, key in ((0, Qt.Key_Backtab), (3, Qt.Key_Tab)):
            w.state.sel_note = i
            QTest.keyClick(w.view, key)
            self.assertEqual(w.state.sel_note, i)
            self.assertTrue(w.view.hasFocus())
        self.assertEqual(self.seeks, [])

    def test_tab_during_playback_pauses_at_next_note(self):
        w = self.win
        w.audio.playing = True
        QTest.keyClick(w.view, Qt.Key_Tab)
        w.audio.stop.assert_called_once()
        w.audio.play_range.assert_not_called()
        self.assertEqual(w.state.play_start, 1)
        self.assertEqual(w.state.sel_note, 1)
        w.audio.playing = False
        QTest.keyClick(w.view, Qt.Key_Space)
        w.audio.play_range.assert_called_once_with(1, 2)

    def test_tab_in_phone_field_still_edits_phones(self):
        w = self.win
        w.tier_bar._start_inline(w.tier_bar.rows[-1], 0)
        QTest.keyClick(self.app.focusWidget(), Qt.Key_Tab)
        self.assertEqual(w.tier_bar._inline.selectedText(), "b")
        self.assertTrue(w.tier_bar._inline.hasFocus())
        self.assertEqual(self.seeks, [])
