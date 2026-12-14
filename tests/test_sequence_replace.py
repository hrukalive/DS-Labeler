"""Batch replacements use whole phones and preserve the editing session."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import onnxruntime  # noqa: F401 - load before Qt on Windows
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QComboBox, QDialog, QDialogButtonBox, QLineEdit

from core.edit import EditModel
from core.project import KIND_REFURBISH, Project
from core.textgrid_io import write_edited_textgrid
from ui.main_window import MainWindow


class SequenceReplaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = Project(Path(tmp.name))
        p.tg_dir.mkdir()
        for name in ("one", "two"):
            phones = [(i, i + 1, m) for i, m in enumerate("a a a aa a a".split())]
            write_edited_textgrid(p.tg_dir / f"{name}.TextGrid", phones, [(0, 6, "原词")])
        with (patch("ui.main_window.load_app_settings", return_value=(p.settings, {})),
              patch("ui.main_window.AudioEngine"), patch.object(MainWindow, "_load_recent", return_value=[])):
            self.win = w = MainWindow()
        self.addCleanup(w.deleteLater)
        self.addCleanup(w._autosave_timer.stop)
        w.project = p
        w._classifier = p.make_classifier()
        w._sentences = ["one", "two"]
        w._current = "one"
        w.editor = EditModel(w._sentence_data(w._current))
        w.tier_bar.set_model(w.editor)

    def replace(self, old="a a", new="b c", whole=False):
        execute = QDialog.exec

        def fill(dialog):
            find, target = dialog.findChildren(QLineEdit)
            ok = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)
            find.setText(old)
            self.assertFalse(ok.isEnabled())
            target.setText(old + " x")
            self.assertFalse(ok.isEnabled())
            target.setText(new)
            self.assertTrue(ok.isEnabled())
            scope = dialog.findChild(QComboBox)
            self.assertFalse(scope.currentData())
            scope.setCurrentIndex(int(whole))
            QTimer.singleShot(0, ok.click)
            return execute(dialog)

        with patch.object(QDialog, "exec", fill), patch("ui.main_window.QMessageBox.critical") as error:
            self.win._batch_replace()
        return error

    def test_current_non_overlapping_exact_tokens_and_undo(self):
        w = self.win
        before = w.editor.data.to_dict()
        self.replace(" a   a ").assert_not_called()
        self.assertEqual(w.editor.words, [(0, 6, "b c a aa b c")])
        self.assertEqual(w.editor.data.ph_num, before["ph_num"])
        self.assertEqual([p[:2] for p in w.editor.phones], [(i, i + 1) for i in range(6)])
        self.assertFalse(w.project.sentence_work_file("two").exists())
        w._undo()
        self.assertEqual(w.editor.data.to_dict(), before)
        w._redo()
        self.assertEqual(w.editor.words, [(0, 6, "b c a aa b c")])

    def test_project_includes_live_changes_and_unopened_textgrid(self):
        w = self.win
        w.editor.phones[0] = (0, 1, "live")
        w.editor.dirty = True
        w._phone_lists = {"one": ["a"], "two": ["a"]}
        with patch.object(w.project, "save_progress", wraps=w.project.save_progress) as save:
            self.replace(whole=True).assert_not_called()
        self.assertEqual(save.call_count, 2)  # 原有待保存编辑，然后批量结果只写一次
        self.assertEqual(set(json.loads(w.project.sidecar_file.read_bytes())["edited_sentences"]), {"one", "two"})
        self.assertEqual(w._sentence_data("one").words, [(0, 6, "live b c aa b c")])
        self.assertEqual(w._sentence_data("two").words, [(0, 6, "b c a aa b c")])
        self.assertEqual(w.project.edited, {"one", "two"})
        self.assertFalse(w._phone_lists)
        w._undo()
        self.assertEqual(w.editor.phones[0][2], "live")

    def test_damaged_work_file_stops_project_replacement_before_writes(self):
        w = self.win
        path = w.project.sentence_work_file("two")
        path.parent.mkdir(exist_ok=True)
        path.write_text("{", encoding="utf8")
        self.replace(whole=True).assert_called_once()
        self.assertEqual(path.read_text(encoding="utf8"), "{")
        self.assertFalse(w.project.sentence_work_file("one").exists())
        self.assertFalse(w.editor.stack.can_undo())

    def test_write_failure_keeps_saved_and_live_data(self):
        w = self.win
        path = w.project.sentence_work_file("one")
        w.editor.data.save(path)
        before = path.read_bytes()
        with patch.object(Path, "replace", side_effect=PermissionError("只读")):
            self.replace().assert_called_once()
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(w.editor.words, [(0, 6, "原词")])
        self.assertFalse(w.editor.stack.can_undo())

    def test_csv_keeps_lyrics_grouping_and_source(self):
        w = self.win
        w.project = p = Project(w.project.root, kind=KIND_REFURBISH, csv_rel="transcriptions.csv")
        source = ("name,ph_seq,ph_dur,ph_num,note_seq,note_dur,note_slur,word_seq,word_num\n"
                  "one,sh en,0.2 0.8,2,C4,1,0,深,2\n"
                  "two,sh en,0.3 0.7,2,G4,1,0,身,2\n")
        p.csv_file.write_text(source, encoding="utf8")
        w.editor = EditModel(w._sentence_data("one"))
        w.tier_bar.set_model(w.editor)
        self.replace("sh", "s", whole=True).assert_not_called()
        data = w._sentence_data("two")
        self.assertEqual(data.phones, [(0, .3, "s"), (.3, 1, "en")])
        self.assertEqual(data.words, [(0, 1, "身")])
        self.assertEqual(data.ph_num, [2])
        self.assertEqual(w.editor.words, [(0, 1, "深")])
        self.assertEqual(p.csv_file.read_text(encoding="utf8"), source)
