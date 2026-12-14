"""Offscreen playback tests using real mouse events and no audio device."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import numpy as np
import onnxruntime  # noqa: F401 - must load before Qt on Windows
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QToolButton

from core.edit import EditModel
from core.notes import Note
from core.project import ProjectSettings
from core.sentence import SentenceData
from core.spectrogram import SpecData
from ui.main_window import MainWindow
from ui.views import GUTTER


class PlaybackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        with (
            patch("ui.main_window.load_app_settings", return_value=(ProjectSettings(), {})),
            patch.object(MainWindow, "_load_recent", return_value=[]),
            patch("ui.main_window.AudioEngine"),
        ):
            self.win = w = MainWindow()
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.hide)
        w.audio.playing = False
        w.audio.current_pos.return_value = -1.0
        w.audio.duration = 10.0
        w.state.set_duration(10)
        w.state.t0, w.state.span = 2.0, 4.0
        w.editor = EditModel(SentenceData("test", [(3, 4, "a")], [Note(3, 4, 60)]))
        self.views = (w.view, w.spec_view, w.wave, w.curve)
        for view in self.views:
            view.resize(GUTTER + 400, 240)
            view.set_model(w.editor)
        w.tier_bar.resize(GUTTER + 400, w.tier_bar.height())
        w.tier_bar.set_model(w.editor)
        w._update_tier_bar()

    def test_click_sets_shared_playhead_independent_of_hover(self):
        w = self.win
        w.view.setFixedWidth(GUTTER + 400)
        w.show()
        self.app.processEvents()  # Activate the window-level Space shortcut.
        QTest.mouseClick(w.view, Qt.LeftButton, pos=QPoint(GUTTER + 150, 20))
        w.audio.play_range.assert_not_called()
        for view in self.views:
            self.assertAlmostEqual(view._play_pos, 3.5)
        QTest.mouseMove(w.view, QPoint(GUTTER + 150, 20))
        QTest.mouseMove(w.view, QPoint(GUTTER + 300, 20))
        self.assertAlmostEqual(w.wave.cursor_t(), 5.0)
        QTest.keyClick(w.view, Qt.Key_Space)
        w.audio.play_range.assert_called_once_with(3.5, 6.0)

    def test_note_click_seeks_but_pitch_drag_only_edits(self):
        w = self.win
        y = round(w.view.midi_to_y(60))
        QTest.mouseClick(w.view, Qt.LeftButton, pos=QPoint(GUTTER + 150, y))
        self.assertEqual(w.state.sel_note, 0)
        self.assertFalse(w.editor.dirty)
        start = QPoint(GUTTER + 125, y)
        end = start - QPoint(0, w.view.KEY_H)
        QTest.mousePress(w.view, Qt.LeftButton, pos=start)
        QTest.mouseMove(w.view, end)
        QTest.mouseRelease(w.view, Qt.LeftButton, pos=end)
        self.assertTrue(w.editor.dirty)
        self.assertAlmostEqual(w.view._play_pos, 3.5)
        w._toggle_play()
        w.audio.play_range.assert_called_once_with(3.5, 6.0)

    def test_midi_double_click_splits_notes_and_plays_only_on_blank_space(self):
        w = self.win
        w.show()
        self.app.processEvents()
        original = w.editor.data.to_dict()
        y = round(w.view.midi_to_y(60))
        pos = QPoint(round(w.view.t_to_x(3.5)), y)
        QTest.mouseMove(w.view, pos)
        self.assertEqual(w.view.cursor().shape(), Qt.CrossCursor)
        QTest.mouseDClick(w.view, Qt.LeftButton, pos=pos)
        self.assertEqual([(n.end, n.slur) for n in w.editor.notes], [(w.view.x_to_t(pos.x()), False), (4, True)])
        self.assertEqual(w.view.cursor().shape(), Qt.SizeHorCursor)
        QTest.mouseDClick(w.view, Qt.LeftButton, pos=pos)
        self.assertEqual(len(w.editor.notes), 2)
        w.audio.play_range.assert_not_called()
        w._undo()
        x = round(w.view.t_to_x(3.75))
        QTest.mouseDClick(w.view, Qt.LeftButton, pos=QPoint(x, 20))
        w.audio.play_range.assert_called_once_with(w.view.x_to_t(x), 6.0)
        self.assertTrue(all(v._play_pos == w.view.x_to_t(x) for v in self.views))
        self.assertEqual(w.editor.data.to_dict(), original)

    def test_draggable_phone_boundaries_change_hover_cursor_on_all_panels(self):
        w = self.win
        w.app_settings.wave_panel = w.app_settings.curve_panel = True
        w._apply_panes()
        w.show()
        self.app.processEvents()
        for panel in (*self.views, w.tier_bar):
            with self.subTest(panel=panel):
                y = panel.height() - 10 if panel is w.tier_bar else 30
                x = round(w.tier_bar._x(4))
                QTest.mouseMove(panel, QPoint(x, y))
                self.assertEqual(panel.cursor().shape(), Qt.SizeHorCursor)
                QTest.mouseMove(panel, QPoint(x + 10, y))
                self.assertEqual(panel.cursor().shape(), Qt.ArrowCursor)

    def test_wheel_scrolls_time_unless_shift_on_piano(self):
        w = self.win
        anchor = QPointF(200, 30)
        center = w.view.pitch_center
        for panel in (*self.views, w.tier_bar):
            w.state.t0 = 2
            panel.wheelEvent(QWheelEvent(anchor, anchor, QPoint(), QPoint(0, -120),
                                         Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False))
            self.assertAlmostEqual(w.state.t0, 2.6)
            self.assertEqual(w.view.pitch_center, center)
        w.view.wheelEvent(QWheelEvent(anchor, anchor, QPoint(), QPoint(0, -120),
                                      Qt.NoButton, Qt.ShiftModifier, Qt.NoScrollPhase, False))
        self.assertAlmostEqual(w.state.t0, 2.6)
        self.assertLess(w.view.pitch_center, center)

    def test_alt_wheel_adjusts_and_resets_each_panel_independently(self):
        w = self.win
        wave, spec = w.wave, w.spec_view
        w.app_settings.wave_panel = True
        w._apply_panes()
        w.show()
        self.app.processEvents()
        samples = np.tile([-.5, .5], 10000)
        samples[0] = 1.0
        wave.set_audio(samples, 2000)
        spec.set_spec(SpecData(np.full((2, 10), 100, np.uint8), fps=1, sr=2000))
        spec.set_cmap("gray")

        def scroll(panel, delta):
            pos = QPointF(200, 30)
            panel.wheelEvent(QWheelEvent(pos, pos, QPoint(), QPoint(0, delta),
                                         Qt.NoButton, Qt.AltModifier, Qt.NoScrollPhase, False))
            self.app.processEvents()

        def pixel(panel):
            image = panel.grab().toImage()
            return image.pixelColor(image.width() * 3 // 4, image.height() // 4).blue()

        baseline = pixel(wave), pixel(spec)
        scroll(wave, 120)
        self.assertGreater(pixel(wave), baseline[0])
        self.assertEqual(pixel(spec), baseline[1])
        scroll(wave, -120)
        self.assertTrue(wave.findChild(QToolButton).isHidden())
        self.assertEqual(pixel(wave), baseline[0])
        scroll(wave, -120)
        scroll(spec, -120)
        self.assertLess(pixel(spec), baseline[1])
        scroll(spec, 240)
        self.assertGreater(pixel(spec), baseline[1])
        for panel, original in zip((wave, spec), baseline):
            button = panel.findChild(QToolButton)
            self.assertEqual(button.text(), "还原")
            self.assertTrue(button.isVisible())
            self.assertEqual(panel.rect().bottomRight() - button.geometry().bottomRight(), QPoint(8, 8))
            QTest.mouseClick(button, Qt.LeftButton)
            self.assertTrue(button.isHidden())
            self.assertEqual(pixel(panel), original)
        self.assertEqual((w.state.t0, w.state.span), (2, 4))
        self.assertFalse(w.editor.dirty)
        row = w.view.KEY_H
        scroll(w.view, 120)
        self.assertGreater(w.view.KEY_H, row)

    def test_clicking_phone_labels_opens_same_tier_box(self):
        w = self.win
        w.app_settings.wave_panel = w.app_settings.curve_panel = True
        w._apply_panes()
        w.show()
        self.app.processEvents()
        for panel in self.views:
            QTest.mouseClick(panel, Qt.LeftButton, pos=QPoint(round(panel.t_to_x(3)) + 4, 8))
            field = w.tier_bar._inline
            self.assertTrue(field.hasFocus())
            self.assertEqual(field.selectedText(), "a")
            self.assertEqual(field.x(), round(w.tier_bar._x(3)))
            QTest.keyClick(field, Qt.Key_Escape)
        self.assertIsNone(w.state.play_start)

    def test_double_click_plays_once_then_click_pauses_and_moves_playhead(self):
        w = self.win
        w.editor.data.ph_num = [1]
        w._update_tier_bar()
        for panel in (*self.views, w.tier_bar):
            with self.subTest(panel=panel):
                w.audio.reset_mock()
                w.audio.playing = False
                y = panel.height() // 2 if panel is w.tier_bar else 30
                pos = QPoint(GUTTER + 150, y)
                with patch("ui.views.QInputDialog.getText") as prompt:
                    QTest.mouseClick(panel, Qt.LeftButton, pos=pos)
                    QTest.mouseDClick(panel, Qt.LeftButton, pos=pos)
                    QTest.mouseRelease(panel, Qt.LeftButton, pos=pos)
                    prompt.assert_not_called()
                w.audio.play_range.assert_called_once_with(3.5, 6.0)
                w.audio.stop.assert_not_called()
                w.audio.playing = True
                QTest.mouseClick(panel, Qt.LeftButton, pos=QPoint(GUTTER + 230, y))
                w.audio.stop.assert_called_once()
                w.audio.play_range.assert_called_once_with(3.5, 6.0)
                self.assertEqual(w.state.play_start, 4.3)
                self.assertTrue(all(v._play_pos == 4.3 for v in self.views))
                w.audio.playing = False
                w._toggle_play()
                w.audio.play_range.assert_called_with(4.3, 6.0)

    def test_double_click_while_playing_restarts_at_clicked_time(self):
        w = self.win
        w.audio.playing = True
        pos = QPoint(GUTTER + 150, 20)
        QTest.mouseClick(w.curve, Qt.LeftButton, pos=pos)
        QTest.mouseDClick(w.curve, Qt.LeftButton, pos=pos)
        QTest.mouseRelease(w.curve, Qt.LeftButton, pos=pos)
        w.audio.stop.assert_called_once()
        w.audio.play_range.assert_called_once_with(3.5, 6.0)

    def test_note_menu_can_still_split_and_merge_at_the_click(self):
        w = self.win
        pos = QPoint(GUTTER + 125, round(w.view.midi_to_y(60)))
        for which, ends in [("split", [3.25, 4]), ("merge", [4])]:
            menu = w.view._build_note_menu(0, 3.25)
            action = next(a for a in menu.actions() if a.data() == which and a.isEnabled())
            with patch.object(w.view, "_build_note_menu") as build:
                build.return_value.exec.return_value = action
                QTest.mouseClick(w.view, Qt.RightButton, pos=pos)
            self.assertEqual([n.end for n in w.editor.notes], ends)
        w.audio.play_range.assert_not_called()

    def test_tier_click_survives_background_model_refresh_and_stop(self):
        w = self.win
        w.tier_bar.setFixedWidth(GUTTER + 400)
        w.show()
        w.search_edit.setFocus()
        self.app.processEvents()
        QTest.mouseClick(w.tier_bar, Qt.LeftButton, pos=QPoint(GUTTER + 175, w.tier_bar.height() - 10))
        self.assertEqual(w.state.sel_phone, 0)
        w.view.set_model(w.editor)
        self.assertAlmostEqual(w.view._play_pos, 3.75)
        QTest.keyClick(self.app.focusWidget(), Qt.Key_Space)
        w.audio.play_range.assert_called_once_with(3.75, 6.0)
        w.audio.playing = True
        w.audio.current_pos.return_value = 4.5
        w._refresh_play_pos()
        self.assertAlmostEqual(w.view._play_pos, 4.5)
        w._toggle_play()
        self.assertAlmostEqual(w.view._play_pos, 3.75)

    def test_drag_across_empty_space_does_not_set_playback_start(self):
        w = self.win
        QTest.mousePress(w.wave, Qt.LeftButton, pos=QPoint(GUTTER + 250, 20))
        QTest.mouseRelease(w.wave, Qt.LeftButton, pos=QPoint(GUTTER + 350, 20))
        w._toggle_play()
        w.audio.play_range.assert_called_once_with(2.0, 6.0)

    def test_clicking_phone_tier_keeps_edit_shortcuts(self):
        w = self.win
        w.show()
        w.view.setFocus()
        self.app.processEvents()
        pos = QPoint(GUTTER + round((w.tier_bar.width() - GUTTER) * 0.375),
                     w.tier_bar.height() - 10)
        QTest.mouseClick(w.tier_bar, Qt.LeftButton, pos=pos)
        QTest.keyClick(self.app.focusWidget(), Qt.Key_D, Qt.ControlModifier)
        self.assertEqual(len(w.editor.phones), 2)

    def test_click_before_first_phone_pauses_then_space_resumes_at_click(self):
        w = self.win
        w.audio.playing = True
        QTest.mouseClick(w.wave, Qt.LeftButton, pos=QPoint(GUTTER + 50, 20))
        w.audio.stop.assert_called_once()
        w.audio.play_range.assert_not_called()
        w.audio.playing = False
        w._toggle_play()
        w.audio.play_range.assert_called_once_with(2.5, 6.0)

    def test_right_click_still_previews_only_the_phoneme(self):
        w = self.win
        QTest.mouseClick(w.spec_view, Qt.RightButton, pos=QPoint(GUTTER + 150, 20))
        w.audio.play_range.assert_called_once_with(3.0, 4.0)

    def test_piano_keys_and_middle_button_do_not_seek(self):
        w = self.win
        QTest.mouseClick(w.view, Qt.LeftButton, pos=QPoint(20, 50))
        w.audio.start_tone.assert_called_once()
        w.audio.stop_tone.assert_called_once()
        QTest.mouseClick(w.view, Qt.MiddleButton, pos=QPoint(GUTTER + 150, 20))
        w._toggle_play()
        w.audio.play_range.assert_called_once_with(2.0, 6.0)

    def test_offscreen_click_and_sentence_change_use_viewport_start(self):
        w = self.win
        QTest.mouseClick(w.curve, Qt.LeftButton, pos=QPoint(GUTTER + 150, 20))
        self.assertAlmostEqual(w.view._play_pos, 3.5)
        w.state.scroll(3.0)
        w._toggle_play()
        w.audio.play_range.assert_called_once_with(5.0, 9.0)
        w.audio.play_range.reset_mock()
        QTest.mouseClick(w.spec_view, Qt.LeftButton, pos=QPoint(GUTTER + 150, 20))
        self.assertAlmostEqual(w.wave._play_pos, 6.5)
        w.state.set_duration(8.0)
        w._toggle_play()
        w.audio.play_range.assert_called_once_with(0.0, 8.0)
