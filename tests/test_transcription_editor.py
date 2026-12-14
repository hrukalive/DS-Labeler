"""CSV project menu actions, legacy edits and async GAME results."""
import copy
import csv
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
import onnxruntime  # noqa: F401 - load before Qt on Windows
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QTreeWidgetItem

from core import edit
from core.notes import Note
from core.project import KIND_REFURBISH, Project
from core.recording import file_version
from core.sentence import SentenceData
from core.textgrid_io import parse_textgrid
from engine.f0 import save_f0
from ui.main_window import MainWindow


class TranscriptionEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        home = patch("core.project.APP_SETTINGS_FILE", self.root / "settings.json")
        home.start()
        self.addCleanup(home.stop)
        p = Project(self.root, kind=KIND_REFURBISH, csv_rel="transcriptions.csv")
        p.csv_file.write_text(
            "name,ph_seq,ph_dur,ph_num,note_seq,note_dur,note_slur,word_seq,word_num\n"
            "first,AP sh en,0.2 0.2 0.6,2 1,rest C4,0.4 0.6,0 0,AP 深,1 2\n"
            "second,SP,1,1,rest,1,0,SP,1\n", encoding="utf8")
        SentenceData("second", [(0, 1, "AP")], [Note(0, 1, 0, rest=True)]).save(
            p.sentence_work_file("second"))
        with (patch("ui.main_window.load_app_settings", return_value=(p.settings, {})),
              patch("ui.main_window.AudioEngine"), patch.object(MainWindow, "_load_recent", return_value=[])):
            self.win = w = MainWindow()
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.hide)
        self.addCleanup(w._autosave_timer.stop)
        w.project = p
        w._classifier = p.make_classifier()
        w._sentences = p.list_sentences()
        w._apply_kind()
        w._current = "first"
        w.editor = edit.EditModel(w._sentence_data(w._current))
        w.tier_bar.set_model(w.editor)
        w._update_tier_bar()

    def test_project_menu_and_two_csv_selections_use_live_and_saved_data(self):
        w = self.win
        menu = w.menuBar().actions()[0].menu()
        self.assertEqual([a.text() for a in menu.actions() if "导出" in a.text()], [
            "导出 CSV…", "导出音高训练 CSV…", "导出当前句 TextGrid…", "导出当前句 .ds 文件…",
            "批量导出 TextGrid…", "批量导出 .ds 文件…",
        ])
        source = w.project.csv_file.read_bytes()
        w.project.excluded.add("first")
        w.project.pitch_excluded.add("second")
        w.tier_bar.edit_phone(1)
        w.tier_bar._inline.setText("s")
        with (patch("ui.main_window.QFileDialog.getSaveFileName",
                    side_effect=lambda parent, title, path, kind: (path, "")),
              patch("ui.main_window.QMessageBox.information") as success,
              patch("ui.main_window.QMessageBox.critical") as error):
            w.a_export_csv.trigger()
            w.a_pitch_csv.trigger()
            error.assert_not_called()
            self.assertEqual(success.call_count, 2)
        for filename, name, phones, words in (
            ("transcriptions-export.csv", "second", "AP", "SP"),
            ("transcriptions-pitch.csv", "first", "AP s en", "AP 深"),
        ):
            with (self.root / filename).open(encoding="utf8", newline="") as file:
                row, = csv.DictReader(file)
            self.assertEqual((row["name"], row["ph_seq"], row["word_seq"]), (name, phones, words))
        self.assertEqual(w.project.csv_file.read_bytes(), source)
        self.assertEqual([d.name for d in w._export_items()], ["first", "second"])

    def test_empty_csv_selection_does_not_overwrite_and_excluded_bad_row_is_skipped(self):
        w = self.win
        w.project.excluded.update(w._sentences)
        with (patch("ui.main_window.QFileDialog.getSaveFileName") as save,
              patch("ui.main_window.QMessageBox.information") as info):
            w.a_export_csv.trigger()
            save.assert_not_called()
            info.assert_called_once()
        w.project.excluded.remove("first")
        csv_file = w.project.csv_file
        csv_file.write_text(csv_file.read_text(encoding="utf8").replace("second,SP,1,", "second,SP,x,"),
                            encoding="utf8")
        self.assertEqual([d.name for d in w._export_items(w.project.excluded)], ["first"])

    def test_standard_project_allows_both_csv_and_save_as_textgrid(self):
        w = self.win
        w.project = Project(self.root)
        w._sentences = ["first"]
        w._apply_kind()
        w._update_tier_bar()
        w.editor.data.texts = [(0, 1, "深")]
        with (patch("ui.main_window.QFileDialog.getSaveFileName",
                    side_effect=lambda parent, title, path, kind: (path, "")),
              patch("ui.main_window.QMessageBox.information") as success,
              patch("ui.main_window.QMessageBox.critical") as error):
            for action in (w.a_export_csv, w.a_pitch_csv, w.a_tg):
                self.assertTrue(action.isEnabled())
                action.trigger()
            error.assert_not_called()
            self.assertEqual(success.call_count, 3)
        self.assertEqual(parse_textgrid(self.root / "first.TextGrid").texts.marks, ["深"])
        self.assertFalse(w.project.tg_dir.exists())

    def test_new_phone_keeps_input_focus_when_piano_locks(self):
        w = self.win
        w.state.set_duration(1)
        w.show()
        self.app.processEvents()
        bar = w.tier_bar
        QTest.mouseClick(bar, Qt.LeftButton, Qt.AltModifier, QPoint(round(bar._x(.7)), bar.height() - 12))
        self.app.processEvents()
        self.assertFalse(w.view.isEnabled())
        self.assertTrue(bar._inline.hasFocus())
        self.assertEqual(bar._inline.selectedText(), "en")
        self.assertEqual(w.state.sel_phone, 3)
        QTest.keyClicks(bar._inline, "eng")
        QTest.keyClick(bar._inline, Qt.Key_Return)
        self.assertEqual([p[2] for p in w.editor.phones], ["AP", "sh", "en", "eng"])

    def test_current_and_bulk_exports_use_the_same_working_tiers(self):
        w = self.win
        self.assertEqual([r.name for r in w.tier_bar.rows], ["words", "ph_num", "phones"])
        self.assertTrue(edit.split_phone(w.editor, 1, .3, "x", left=True))
        w._on_edited()
        self.assertEqual(w.tier_bar.rows[0].items[1][2], "深")
        self.assertEqual(w.tier_bar.rows[1].items[0][2], "3")
        current = self.root / "current.TextGrid"
        with (patch("ui.main_window.QFileDialog.getExistingDirectory", return_value=str(self.root)),
              patch("ui.main_window.QFileDialog.getSaveFileName", return_value=(str(current), "")),
              patch("ui.main_window.QMessageBox.information") as success,
              patch("ui.main_window.QMessageBox.critical") as error):
            for action in (w.a_tg, w.a_export_tg, w.a_ds):
                self.assertTrue(action.isEnabled())
                action.trigger()
            error.assert_not_called()
            self.assertEqual(success.call_count, 3)
        self.assertEqual(current.read_bytes(), (self.root / "first.TextGrid").read_bytes())
        self.assertEqual(parse_textgrid(current).words.marks, ["AP", "深"])
        segment, = json.loads((self.root / "first.ds").read_text(encoding="utf8"))
        self.assertEqual((segment["word_num"], segment["ph_num"]), ("1 3", "3 1"))
        self.assertEqual(segment["ph_seq"], "AP x sh en")
        other, = json.loads((self.root / "second.ds").read_text(encoding="utf8"))
        self.assertEqual((other["word_seq"], other["ph_seq"]), ("SP", "AP"))
        self.assertEqual(w._sentence_data("first").ph_num, [3, 1])

    def test_current_ds_uses_live_edits_and_original_pitch_cache_only(self):
        w = self.win
        self.assertTrue(w.a_current_ds.isEnabled())
        wav = w.project.wav_file("first")
        wav.touch()
        save_f0(w.project.f0_dir / "first.npz", np.array([0, 235.4]), np.array([True, False]),
                version=file_version(wav))
        w.tier_bar._start_inline(w.tier_bar.rows[-1], 1)
        w.tier_bar._inline.setText("s")
        path = self.root / "renamed.ds"
        with (patch("ui.main_window.QFileDialog.getSaveFileName", return_value=(str(path), "")) as save,
              patch.object(w, "_export_items") as bulk,
              patch("ui.main_window.QMessageBox.information") as success,
              patch("ui.main_window.QMessageBox.critical") as error):
            w.a_current_ds.trigger()
            error.assert_not_called()
            bulk.assert_not_called()
            success.assert_called_once()
            self.assertEqual(Path(save.call_args.args[2]).name, "first.ds")
        self.assertEqual(list(self.root.glob("*.ds")), [path])
        segment, = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual((segment["ph_seq"], segment["word_seq"]), ("AP s en", "AP 深"))
        self.assertEqual(segment["f0_seq"], "0.0 235.4")
        self.assertEqual(w.editor.name, "first")

    def test_current_ds_bad_grouping_preserves_existing_file(self):
        w = self.win
        w.editor.data.ph_num = [3]
        path = self.root / "current.ds"
        path.write_text("original", encoding="utf8")
        with (patch("ui.main_window.QFileDialog.getSaveFileName", return_value=(str(path), "")),
              patch("ui.main_window.QMessageBox.critical") as error):
            w.a_current_ds.trigger()
            error.assert_called_once()
            self.assertIn("ph_num", error.call_args.args[2])
        self.assertEqual(path.read_text(encoding="utf8"), "original")

    def test_autosave_waits_for_drag_to_finish(self):
        w = self.win
        w.audio.playing = False
        w.state.set_duration(1)
        bar = w.tier_bar
        bar.resize(800, bar.height())
        edit.rename_phone(w.editor, 1, "s")
        w._on_edited()
        start = QPoint(round(bar._x(.4)), bar.height() // 2)
        QTest.mousePress(bar, Qt.LeftButton, pos=start)
        QTest.mouseMove(bar, QPoint(round(bar._x(.2)), start.y()))
        self.assertEqual(w.editor.data.ph_num, [1, 1, 1])
        path = w.project.sentence_work_file("first")
        w._autosave_timer.timeout.emit()
        self.assertIsNone(w._save_worker)
        self.assertFalse(path.exists())
        QTest.mouseMove(bar, start)
        QTest.mouseRelease(bar, Qt.LeftButton, pos=start)
        self.assertIsNotNone(w._save_worker)
        w._wait_for_autosave()
        saved = SentenceData.load(path)
        self.assertEqual(saved.ph_num, [2, 1])
        self.assertEqual(saved.phones[1][2], "s")

    def test_game_button_stays_in_lower_right_of_roll(self):
        w = self.win
        w.show()
        for width in (1150, 1450):
            w.resize(width, 850)
            self.app.processEvents()
            self.assertTrue(w.game_btn.isVisible())
            self.assertIs(w.game_btn.parent(), w.roll_panel)
            margin = w.view.geometry().bottomRight() - w.game_btn.geometry().bottomRight()
            self.assertEqual((margin.x(), margin.y()), (8, 8))

    def test_zero_group_locks_until_game_and_persists_across_reload_and_undo(self):
        w = self.win
        w.worker = Mock()
        w.state.set_duration(1)
        w.show()
        self.app.processEvents()
        bar = w.tier_bar
        start = QPoint(round(bar._x(.4)), bar.height() // 2)
        end = QPoint(bar.width() - 1, start.y())
        QTest.mousePress(bar, Qt.LeftButton, pos=start)
        QTest.mouseMove(bar, end)
        QTest.mouseRelease(bar, Qt.LeftButton, pos=end)
        self.assertEqual(w.editor.data.ph_num, [3])
        self.assertFalse(w.view.isEnabled())
        self.assertTrue(w.game_btn.isEnabled())
        self.assertTrue(w.game_message.isVisible())
        self.assertIs(w.roll_panel.childAt(w.game_btn.geometry().center()), w.game_btn)
        w._save_current()
        self.assertTrue(w._sentence_data("first").game_required)
        w._undo()
        self.assertTrue(w.view.isEnabled())
        w._redo()
        self.assertFalse(w.view.isEnabled())
        w.game_btn.click()
        self.assertFalse(w.game_btn.isEnabled())
        w._on_infer_failed("first", "GAME: failed")
        self.assertTrue(w.game_btn.isEnabled())
        self.assertFalse(w.view.isEnabled())
        w.game_btn.click()
        w._on_game_ready(copy.deepcopy(w.editor.data), copy.deepcopy(w.editor.notes))
        self.assertTrue(w.view.isEnabled())
        self.assertFalse(w.game_message.isVisible())
        w._save_current()
        self.assertFalse(w._sentence_data("first").game_required)
        w._undo()
        self.assertFalse(w.view.isEnabled())

    def test_game_busy_disables_only_roll_and_recovers_from_stale_or_failed_result(self):
        w = self.win
        w.worker = Mock()
        w.game_btn.click()
        self.assertFalse(w.view.isEnabled())
        self.assertFalse(w.game_btn.isEnabled())
        self.assertTrue(w.tier_bar.isEnabled())
        old = copy.deepcopy(w.editor.data)
        edit.rename_phone(w.editor, 1, "s")
        w._on_game_ready(old, [Note(0, 1, 70)])
        self.assertTrue(w.view.isEnabled())
        self.assertEqual(len(w.editor.notes), 2)
        w.game_btn.click()
        w._on_infer_failed("first", "GAME: failed")
        self.assertTrue(w.view.isEnabled())
        self.assertTrue(w.game_btn.isEnabled())

    def test_navigation_uses_displayed_order(self):
        w = self.win
        self.assertFalse(w.prev_btn.isEnabled() or w.next_btn.isEnabled())
        for name in ("second", "first"):
            item = QTreeWidgetItem()
            item.setData(0, Qt.UserRole, name)
            w.list.addTopLevelItem(item)
        with patch.object(w, "_load_sentence", side_effect=lambda name: setattr(w, "_current", name)), \
                patch.object(w.project, "save"):
            w.list.setCurrentItem(w.list.topLevelItem(1))
            self.assertFalse(w.next_btn.isEnabled())
            w.prev_btn.click()
            self.assertEqual(w._current, "second")
            self.assertFalse(w.prev_btn.isEnabled())
            w.next_btn.click()
            self.assertEqual(w._current, "first")

    def test_first_game_locks_piano_but_f0_only_does_not(self):
        w = self.win
        w.worker = Mock()
        w.worker.enqueue.return_value = 1
        with patch.object(w, "_is_ready", return_value=False):
            w._batch_infer()
            self.assertTrue(w.view.isEnabled())
            w.project = Project(self.root)
            notes = w.editor.notes
            w.editor.notes = []
            w._batch_infer()
            self.assertFalse(w.view.isEnabled())
            self.assertFalse(w.game_btn.isEnabled())
            data = copy.deepcopy(w.editor.data)
            data.notes = notes
            w._on_sentence_ready("first", data)
            self.assertTrue(w.view.isEnabled())
            self.assertTrue(w.game_btn.isEnabled())
            self.assertEqual(w.editor.notes, notes)

    def test_game_undo_preserves_boundary_and_rejects_late_results(self):
        w = self.win
        w.worker = Mock()
        edit.mut_set_boundary(w.editor, 2, .5)
        w.tier_bar._start_inline(w.tier_bar.rows[-1], 1)
        w.tier_bar._inline.setText("s")
        w.game_btn.click()
        self.assertEqual(w.editor.phones[1][2], "s")
        w.worker.rerun_game.assert_called_once_with(w.editor.data)
        original = copy.deepcopy(w.editor.data)
        notes = [Note(0, .5, 0, rest=True), Note(.5, 1, 63)]
        w._on_game_ready(original, notes)
        self.assertEqual(w.editor.notes[1].midi, 63)
        w._undo()
        self.assertEqual(w.editor.data.to_dict(), original.to_dict())
        edit.rename_phone(w.editor, 0, "SP")
        w._on_game_ready(original, notes)
        self.assertEqual(w.editor.notes[1].midi, 60)
        self.assertEqual(w.editor.phones[0][2], "SP")
