"""Per-sentence CSV choices in both project formats and the sentence list."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import onnxruntime  # noqa: F401 - load before Qt on Windows
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from core.project import KIND_REFURBISH, KIND_STANDARD, Project
from ui.main_window import MainWindow


class SentenceFlagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        paths = patch("core.project.APP_SETTINGS_FILE", self.root / "settings.json")
        paths.start()
        self.addCleanup(paths.stop)

    def test_project_defaults_and_round_trip(self):
        for kind in (KIND_STANDARD, KIND_REFURBISH):
            with self.subTest(kind=kind):
                p = Project(self.root, kind=kind, csv_rel="transcriptions.csv", wav_rel="wavs")
                p.save()
                old = json.loads(p.sidecar_file.read_text(encoding="utf8"))
                del old["excluded"], old["pitch_excluded"]
                p.sidecar_file.write_text(json.dumps(old), encoding="utf8")
                p = Project.load(p.project_file)
                self.assertFalse(p.excluded or p.pitch_excluded)
                p.excluded.add("first")
                p.pitch_excluded.add("second")
                p.save()
                loaded = Project.load(p.project_file)
                self.assertEqual(loaded.excluded, {"first"})
                self.assertEqual(loaded.pitch_excluded, {"second"})

    def test_checkboxes_target_clicked_sentence_and_survive_list_rebuilds(self):
        p = Project(self.root, kind=KIND_REFURBISH, csv_rel="transcriptions.csv", wav_rel="wavs")
        p.csv_file.write_text("name\nfirst\nsecond\n", encoding="utf8")
        with patch("ui.main_window.AudioEngine"), patch.object(MainWindow, "_load_recent", return_value=[]):
            w = MainWindow()
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.hide)
        w.project = p
        w._diagnosis = {}
        w._phone_lists = {"first": ["a"], "second": ["b"]}
        w._bind_worker = Mock()
        w._load_sentence = lambda name: setattr(w, "_current", name)
        w._reload_sentence_list()
        w.show()
        self.app.processEvents()
        tree = w.list
        self.assertEqual([tree.headerItem().text(c) for c in range(tree.columnCount())
                          if not tree.isColumnHidden(c)], ["名称", "采用", "用于音高"])
        header = tree.header()
        for col in (1, 2):
            title_width = header.fontMetrics().horizontalAdvance(tree.headerItem().text(col))
            self.assertLessEqual(title_width, tree.columnWidth(col))
            self.assertLessEqual(tree.columnWidth(col), title_width + 10)
        adopt_width = tree.columnWidth(1)
        second = w._list_item_named("second")
        self.assertEqual(second.checkState(1), Qt.Checked)
        self.assertEqual(second.checkState(2), Qt.Checked)

        def click_center(col):
            rect = tree.visualRect(tree.indexFromItem(second, col))
            QTest.mouseClick(tree.viewport(), Qt.LeftButton, pos=rect.center())

        click_center(1)
        self.assertEqual(second.checkState(2), Qt.Unchecked)
        self.assertEqual(p.excluded, {"second"})
        self.assertEqual(p.pitch_excluded, {"second"})
        click_center(2)
        self.assertEqual(p.excluded, {"second"})
        self.assertFalse(p.pitch_excluded)
        w._on_header_clicked(1)
        self.app.processEvents()
        self.assertGreater(tree.columnWidth(1), adopt_width)
        self.assertEqual(tree.topLevelItem(0).data(0, Qt.UserRole), "second")
        w._set_column_visible("confidence", True)
        self.assertLess(header.visualIndex(3), header.visualIndex(1))
        self.assertEqual(header.visualIndex(2), header.count() - 1)
        w.search_edit.setText("a")
        w._run_search()
        self.assertEqual(tree.topLevelItemCount(), 1)
        w.search_edit.clear()
        second = w._list_item_named("second")
        self.assertEqual(second.checkState(1), Qt.Unchecked)
        self.assertEqual(second.checkState(2), Qt.Checked)
        second.setCheckState(2, Qt.Unchecked)
        second.setCheckState(1, Qt.Checked)
        self.assertTrue(w._autosave_timer.isActive())
        w._autosave_timer.timeout.emit()
        w._wait_for_autosave()
        loaded = Project.load(p.project_file)
        self.assertFalse(loaded.excluded or loaded.edited)
        self.assertEqual(loaded.pitch_excluded, {"second"})
