"""Exercise tier edits with real Qt events and no audio device."""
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
from PySide6.QtWidgets import QApplication, QMenu

from core.edit import EditModel, word_split_points
from core.notes import Note
from core.sentence import SentenceData
from ui.views import GUTTER, TierBar, ViewState, WaveformView


class TierBarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.model = EditModel(SentenceData(
            "test", [(i, i + 1, m) for i, m in enumerate("abcd")],
            [Note(0, .5, 60), Note(.5, 2, 62, slur=True), Note(2, 4, 64)],
            words=[(0, 2, "甲"), (2, 4, "乙")], ph_num=[2, 2]))
        self.bar = bar = TierBar(ViewState(4))
        self.addCleanup(bar.deleteLater)
        self.addCleanup(bar.hide)
        bar.resize(GUTTER + 400, bar.height())
        bar.set_model(self.model)
        bar.set_phones(self.model.phones)
        bar.set_tier("words", [0, 2], [2, 4], ["甲", "乙"])
        bar.set_tier("ph_num", [0, 2], [2, 4], ["2", "2"])
        self.seeks = []
        bar.sig_seek.connect(self.seeks.append)
        self.phone_y = bar.height() - 10
        self.ph_num_y = bar.height() // 2

    def test_split_left_on_tier_and_right_on_waveform(self):
        wave = WaveformView(self.bar.state)
        self.addCleanup(wave.deleteLater)
        wave.resize(self.bar.width(), 80)
        wave.set_model(self.model)
        wave.sig_seek.connect(self.seeks.append)
        wave.sig_edit_phone.connect(self.bar.edit_phone)
        self.bar.show()
        self.app.processEvents()
        field = self.bar._inline
        with patch("ui.views.QInputDialog.getText") as prompt:
            QTest.mouseClick(self.bar, Qt.LeftButton, Qt.ControlModifier,
                             QPoint(GUTTER + 25, self.phone_y))
            self.assertEqual(self.bar.state.sel_phone, 0)
            self.assertTrue(field.hasFocus())
            self.assertEqual(field.selectedText(), "a")
            QTest.keyClicks(field, "x")
            QTest.keyClick(field, Qt.Key_Return)
            QTest.mouseClick(wave, Qt.LeftButton, Qt.AltModifier, QPoint(GUTTER + 75, 40))
            self.assertTrue(field.hasFocus())
            self.assertEqual(field.selectedText(), "a")
            self.assertEqual(field.x(), GUTTER + 75)
            QTest.keyClicks(field, "x")
            QTest.keyClick(field, Qt.Key_Return)
            prompt.assert_not_called()
        self.assertEqual(self.bar.state.sel_phone, 2)
        self.assertEqual(self.model.phones[:3], [(0, .25, "x"), (.25, .75, "a"), (.75, 1, "x")])
        self.assertEqual(self.model.data.ph_num, [4, 2])
        self.assertEqual(self.seeks, [])

    def test_cancel_or_invalid_input_keeps_split_and_original_label(self):
        pos = QPoint(GUTTER + 25, self.phone_y)
        for key in (Qt.Key_Escape, Qt.Key_Return):
            QTest.mouseClick(self.bar, Qt.LeftButton, Qt.ControlModifier, pos)
            self.bar._inline.setText("a b")
            QTest.keyClick(self.bar._inline, key)
            self.assertEqual(self.model.phones[:2], [(0, .25, "a"), (.25, 1, "a")])
            self.model.undo()
            self.assertEqual(len(self.model.phones), 4)
        self.assertEqual(self.seeks, [])

    def test_pause_menu_at_click_changes_or_splits_both_pause_labels(self):
        for mark, other in (("SP", "AP"), ("AP", "SP")):
            self.model.phones[0] = (0, 1, mark)
            self.model.words = [(0, 1, mark), (1, 2, "乙"), (2, 4, "丙")]
            self.bar.set_phones(self.model.phones)
            original = self.model.data.to_dict()
            for choice in (other, "SP | AP", "AP | SP"):
                menu = QMenu()
                self.addCleanup(menu.deleteLater)
                def choose(_):
                    actions = {a.text(): a for a in menu.actions() if not a.isSeparator()}
                    self.assertEqual(list(actions), [other, "SP | AP", "AP | SP", "删除"])
                    return actions[choice]
                with patch("ui.views.QMenu", return_value=menu), patch.object(menu, "exec", choose):
                    QTest.mouseClick(self.bar, Qt.RightButton, pos=QPoint(GUTTER + 35, self.phone_y))
                expected = ([(0, 1, other)] if choice == other else
                            [(0, .35, choice[:2]), (.35, 1, choice[-2:])])
                self.assertEqual(self.model.phones[:len(expected)], expected)
                self.assertEqual(self.model.words[:len(expected)], expected)
                self.assertEqual(self.model.data.ph_num, [2, 2] if choice == other else [1, 2, 2])
                self.model.undo()
                self.assertEqual(self.model.data.to_dict(), original)
        self.assertEqual(self.seeks, [])

    def test_ph_num_is_a_count_not_a_renameable_label(self):
        with patch("ui.views.QInputDialog.getText") as prompt:
            QTest.mouseDClick(self.bar, Qt.LeftButton,
                              pos=QPoint(GUTTER + 25, self.ph_num_y))
            prompt.assert_not_called()
            self.assertTrue(self.bar._inline.isHidden())

    def test_phone_context_menu_only_deletes_clicked_phone_and_is_undoable(self):
        with patch("ui.views.QMenu") as menu:
            menu.return_value.exec.return_value = menu.return_value.addAction.return_value
            QTest.mouseClick(self.bar, Qt.RightButton, pos=QPoint(GUTTER + 120, self.phone_y))
            menu.return_value.addAction.assert_called_once_with("删除")
        self.assertEqual([p[2] for p in self.model.phones], list("acd"))
        self.assertEqual(self.model.data.ph_num, [1, 2])
        self.assertTrue(self.model.data.game_required)
        self.assertEqual(self.seeks, [])
        self.model.undo()
        self.assertFalse(self.model.data.game_required)
        self.assertEqual([p[2] for p in self.model.phones], list("abcd"))

    def test_word_context_menu_merges_interval_without_changing_phones_or_notes(self):
        original = self.model.data.to_dict()
        for x, remaining in [(100, "乙"), (300, "甲")]:
            with patch("ui.views.QMenu") as menu:
                menu.return_value.exec.return_value = menu.return_value.addAction.return_value
                QTest.mouseClick(self.bar, Qt.RightButton, pos=QPoint(GUTTER + x, 10))
                menu.return_value.addAction.assert_called_once_with("删除")
            self.assertEqual(self.model.data.to_dict(), {**original, "words": [[0, 4, remaining]]})
            self.assertEqual((self.bar.state.sel_tier, self.bar.state.sel_tier_idx), ("words", 0))
            self.assertEqual(self.seeks, [])
            self.model.undo()
            self.assertEqual(self.model.data.to_dict(), original)

    def test_word_context_menu_cancel_and_only_word_do_not_change_data(self):
        with patch("ui.views.QMenu") as menu:
            menu.return_value.exec.return_value = None
            QTest.mouseClick(self.bar, Qt.RightButton, pos=QPoint(GUTTER + 100, 10))
            self.assertEqual(len(self.model.words), 2)
            self.model.words = [(0, 4, "甲")]
            self.bar.set_tier("words", [0], [4], ["甲"])
            QTest.mouseClick(self.bar, Qt.RightButton, pos=QPoint(GUTTER + 100, 10))
            menu.return_value.addAction.return_value.setEnabled.assert_called_with(False)
            self.assertFalse(self.model.dirty)

    def test_drag_word_and_ph_num_independently_snaps_and_undoes(self):
        for y, x, mods in [(10, 126, Qt.NoModifier), (self.ph_num_y, 270, Qt.ControlModifier)]:
            QTest.mousePress(self.bar, Qt.LeftButton, mods, QPoint(GUTTER + 200, y))
            end = QPoint(GUTTER + x, y)
            QTest.mouseMove(self.bar, end)
            QTest.mouseRelease(self.bar, Qt.LeftButton, mods, end)
        self.assertEqual(self.model.words, [(0, 1, "甲"), (1, 4, "乙")])
        self.assertEqual(self.model.data.ph_num, [3, 1])
        self.assertEqual([(n.start, n.end) for n in self.model.notes], [(0, .5), (.5, 3), (3, 4)])
        self.assertEqual(self.seeks, [])
        self.model.undo()
        self.assertEqual(self.model.data.ph_num, [2, 2])
        self.model.undo()
        self.assertEqual(self.model.words, [(0, 2, "甲"), (2, 4, "乙")])

    def test_returning_drag_over_slur_restores_original_timing(self):
        self.model.notes[0].end = self.model.notes[1].start = 1.6
        finished = []
        self.bar.sig_drag_finished.connect(
            lambda: finished.append((self.bar._drag, list(self.model.data.ph_num))))
        start = QPoint(GUTTER + 200, self.ph_num_y)
        QTest.mousePress(self.bar, Qt.LeftButton, Qt.ControlModifier, start)
        QTest.mouseMove(self.bar, start - QPoint(100, 0))
        self.assertEqual(self.model.data.ph_num, [1, 3])
        QTest.mouseMove(self.bar, start)
        self.assertEqual(finished, [])
        QTest.mouseRelease(self.bar, Qt.LeftButton, Qt.ControlModifier, start)
        self.assertEqual(finished, [(None, [2, 2])])
        self.assertEqual(self.model.notes[1].start, 1.6)
        self.assertFalse(self.model.dirty)
        self.assertEqual(self.seeks, [])

    def test_drag_finished_after_commit_and_edit_notification(self):
        wave = WaveformView(self.bar.state)
        self.addCleanup(wave.deleteLater)
        wave.resize(self.bar.width(), 80)
        wave.set_model(self.model)
        events = []
        wave.sig_changed.connect(lambda: events.append("edited"))
        wave.sig_drag_finished.connect(
            lambda: events.append((wave._drag, self.model.dirty, self.model.phones[2][0])))
        start, end = QPoint(GUTTER + 200, 40), QPoint(GUTTER + 225, 40)
        QTest.mousePress(wave, Qt.LeftButton, pos=start)
        QTest.mouseMove(wave, end)
        self.assertEqual(events, [])
        QTest.mouseRelease(wave, Qt.LeftButton, pos=end)
        self.assertEqual(events, ["edited", (None, True, 2.25)])
        self.model.undo()
        self.assertEqual(self.model.phones[2][0], 2)

    def test_double_click_cancels_uncommitted_preview_before_drag_finished(self):
        finished = []
        self.bar.sig_drag_finished.connect(lambda: finished.append(list(self.model.data.ph_num)))
        start = QPoint(GUTTER + 200, self.ph_num_y)
        QTest.mousePress(self.bar, Qt.LeftButton, pos=start)
        QTest.mouseMove(self.bar, start + QPoint(90, 0))
        self.assertEqual(self.model.data.ph_num, [2, 1, 1])
        QTest.mouseDClick(self.bar, Qt.LeftButton, pos=start)
        QTest.mouseRelease(self.bar, Qt.LeftButton, pos=start)
        self.assertEqual(finished, [[2, 2]])
        self.assertFalse(self.model.dirty)

    def test_plain_drag_inserts_one_group_even_after_multiple_moves(self):
        start = QPoint(GUTTER + 200, self.ph_num_y)
        end = start + QPoint(90, 0)
        QTest.mousePress(self.bar, Qt.LeftButton, pos=start)
        QTest.mouseMove(self.bar, start - QPoint(70, 0))
        QTest.mouseMove(self.bar, end)
        QTest.mouseRelease(self.bar, Qt.LeftButton, pos=end)
        self.assertEqual(self.model.data.ph_num, [2, 1, 1])
        self.assertEqual([n.start for n in self.model.notes if not n.slur], [0, 2, 3])
        self.assertEqual(self.seeks, [])
        self.model.undo()
        self.assertEqual(self.model.data.ph_num, [2, 2])
        self.assertEqual(len(self.model.notes), 3)

    def test_phone_tier_drag_updates_shared_word_and_note_edges(self):
        start = QPoint(GUTTER + 200, self.phone_y)
        end = start + QPoint(25, 0)
        QTest.mousePress(self.bar, Qt.LeftButton, pos=start)
        QTest.mouseMove(self.bar, end)
        QTest.mouseRelease(self.bar, Qt.LeftButton, pos=end)
        self.assertEqual(self.model.phones[1:3], [(1, 2.25, "b"), (2.25, 3, "c")])
        self.assertEqual(self.model.words, [(0, 2.25, "甲"), (2.25, 4, "乙")])
        self.assertEqual(self.model.notes[-1].start, 2.25)
        self.assertEqual(self.model.data.ph_num, [2, 2])
        self.assertEqual(self.seeks, [])
        self.model.undo()
        self.assertEqual(self.model.phones[2][0], 2)

    def test_word_modifier_clicks_snap_to_internal_phone_split(self):
        self.bar.show()
        self.app.processEvents()
        self.assertEqual(list(word_split_points(self.model)), [(0, 1), (1, 3)])
        for mods, names in [(Qt.ControlModifier, ["新", "甲"]), (Qt.AltModifier, ["甲", "新"])]:
            with patch("ui.views.QInputDialog.getText") as prompt:
                QTest.mouseClick(self.bar, Qt.LeftButton, mods, QPoint(GUTTER + 100, 10))
                prompt.assert_not_called()
            self.assertEqual(list(word_split_points(self.model)), [(2, 3)])
            self.assertEqual(self.bar.state.sel_tier_idx, names.index("新"))
            field = self.bar._inline
            self.assertTrue(field.hasFocus())
            self.assertEqual(field.selectedText(), "甲")
            field.setText("新")
            QTest.keyClick(field, Qt.Key_Return)
            self.assertEqual(self.model.words, [(0, 1, names[0]), (1, 2, names[1]), (2, 4, "乙")])
            self.assertEqual(self.model.data.ph_num, [2, 2])
            self.model.undo()
            self.model.undo()
        self.assertEqual(self.seeks, [])

    def test_first_word_boundary_in_legacy_blank_tier(self):
        self.model.words = []
        self.bar.set_tier("words", [], [], [])
        self.assertEqual(list(word_split_points(self.model)), [(0, 1), (0, 2), (0, 3)])
        QTest.mouseClick(self.bar, Qt.LeftButton, Qt.AltModifier, QPoint(GUTTER + 194, 10))
        self.assertEqual(self.bar._inline.selectedText(), "c d")
        self.assertEqual(self.model.words, [(0, 2, "a b"), (2, 4, "c d")])
        QTest.keyClick(self.bar._inline, Qt.Key_Escape)
        self.model.undo()
        self.assertEqual(self.model.words, [])

    def test_inline_phone_tab_and_escape(self):
        bar = self.bar
        bar.show()
        self.app.processEvents()
        QTest.mouseDClick(bar, Qt.LeftButton, pos=QPoint(GUTTER + 20, self.phone_y))
        field = bar._inline
        self.assertTrue(field.hasFocus())
        self.assertEqual(field.selectedText(), "a")
        self.assertEqual(field.x(), GUTTER)
        QTest.keyClicks(field, "sh")
        QTest.keyClick(field, Qt.Key_Tab)
        self.assertEqual(self.model.phones[0][2], "sh")
        self.assertEqual(field.x(), GUTTER + 100)
        self.assertEqual(field.selectedText(), "b")
        QTest.keyClick(field, Qt.Key_Tab, Qt.ShiftModifier)
        self.assertEqual(field.selectedText(), "sh")
        QTest.keyClick(field, Qt.Key_Tab)
        QTest.keyClicks(field, "x")
        QTest.keyClick(field, Qt.Key_Escape)
        self.assertFalse(field.isVisible())
        self.assertEqual(self.model.phones[1][2], "b")
        self.model.undo()
        self.assertEqual(self.model.phones[0][2], "a")

    def test_inline_words_tab_scrolls_to_next_and_enter_commits(self):
        bar = self.bar
        bar.state.span = 2
        bar.show()
        self.app.processEvents()
        QTest.mouseDClick(bar, Qt.LeftButton, pos=QPoint(GUTTER + 100, 10))
        field = bar._inline
        self.assertEqual(field.selectedText(), "甲")
        field.setText("深")
        QTest.keyClick(field, Qt.Key_Tab)
        self.assertEqual(bar.state.t0, 2)
        self.assertEqual(field.selectedText(), "乙")
        field.setText("色")
        QTest.keyClick(field, Qt.Key_Return)
        self.assertFalse(field.isVisible())
        self.assertEqual(self.model.words, [(0, 2, "深"), (2, 4, "色")])
