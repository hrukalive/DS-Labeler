"""Exercise pitch tracking with a deterministic Qt animation clock."""
import os
from pathlib import Path
import sys
import unittest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import onnxruntime  # noqa: F401 - load before Qt on Windows
from PySide6.QtWidgets import QApplication

from core.edit import EditModel
from core.notes import Note
from core.sentence import SentenceData
from ui.views import SpectroRollView, ViewState


class PitchFollowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.roll = roll = SpectroRollView(ViewState(5), layers=("notes",))
        self.addCleanup(roll.deleteLater)
        roll.resize(800, 300)
        roll.set_model(EditModel(SentenceData("test", [], [
            Note(0, 1, 60), Note(1, 2, 64), Note(2, 3, 48.5, slur=True),
            Note(3, 4, 0, rest=True), Note(4, 5, 60)])))
        self.scroll = roll._pitch_scroll
        self.addCleanup(self.scroll.stop)

    def test_visible_note_without_margin_scrolls_then_follows_downward_jump(self):
        r, animation = self.roll, self.scroll
        r.set_play_pos(.8)
        self.assertEqual(animation.state(), animation.State.Stopped)
        r.set_play_pos(1)
        self.assertEqual(r.pitch_center, 60)
        animation.setCurrentTime(60)
        self.assertTrue(60 < r.pitch_center < 61.5)
        r.set_play_pos(1.1)
        self.assertEqual(animation.currentTime(), 60)
        animation.setCurrentTime(animation.duration())
        self.assertAlmostEqual(r.midi_to_y(64), 2.5 * r.KEY_H)
        r.set_play_pos(2)
        animation.setCurrentTime(animation.duration())
        self.assertAlmostEqual(r.midi_to_y(48.5), r.height() - 2.5 * r.KEY_H)
        self.assertFalse(r.model.dirty)

    def test_rest_and_empty_time_cancel_scroll(self):
        r, animation = self.roll, self.scroll
        for t in (3, 5):
            r.set_play_pos(2)
            animation.setCurrentTime(30)
            center = r.pitch_center
            r.set_play_pos(t)
            self.assertEqual(animation.state(), animation.State.Stopped)
            self.assertEqual(r.pitch_center, center)

    def test_drag_and_game_lock_suspend_follow_until_rechecked(self):
        r, animation = self.roll, self.scroll
        r._start_pan(10, 10)
        r.set_play_pos(2)
        self.assertEqual(animation.state(), animation.State.Stopped)
        r._end_pan()
        r.setEnabled(False)
        r.set_play_pos(2.1)
        self.assertEqual(animation.state(), animation.State.Stopped)
        r.setEnabled(True)
        r.follow_pitch()
        self.assertEqual(animation.state(), animation.State.Running)
        r.set_model(None)
        self.assertEqual(animation.state(), animation.State.Stopped)

    def test_short_panel_centers_current_note(self):
        r, animation = self.roll, self.scroll
        r.resize(800, 180)
        r.set_pitch_view(row_h=56)
        r.set_play_pos(2.5)
        animation.setCurrentTime(animation.duration())
        self.assertAlmostEqual(r.pitch_center, 48.5)
