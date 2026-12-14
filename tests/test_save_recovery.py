"""Regression tests using only temporary source data and simulated I/O failures."""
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
import soundfile as sf
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from core.edit import rename_phone
from core.project import Project
from core.sentence import SentenceData
from core.storage import DamagedFile, read_json, write_json
from ui.main_window import MainWindow
from ui.worker import Recording


class StorageTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "one.json"
        self.backup = self.path.with_suffix(".json.bak")

    def test_interruption_before_replace_keeps_valid_work_and_cleans_temp(self):
        write_json(self.path, {"count": 1})
        replace = Path.replace

        def disconnect(tmp, destination):
            if destination == self.path:
                raise OSError("network drive disconnected")
            return replace(tmp, destination)

        with patch.object(Path, "replace", disconnect), self.assertRaises(OSError):
            write_json(self.path, {"count": 2})
        self.assertEqual(read_json(self.path), {"count": 1})
        self.assertEqual(read_json(self.backup), {"count": 1})
        with patch("core.storage.os.fsync", side_effect=OSError("disk full")), self.assertRaises(OSError):
            write_json(self.path, {"count": 3})
        self.assertEqual(read_json(self.path), {"count": 1})
        self.assertFalse(list(self.path.parent.glob("*.tmp")))

    def test_corrupt_annotation_is_preserved_and_only_valid_backup_is_offered(self):
        for mark in ("a", "b", "c", "c"):
            SentenceData("one", [(0, 1, mark)]).save(self.path)
        self.assertEqual(SentenceData.load(self.backup).phones[0][-1], "b")
        self.path.write_bytes(b"{")
        with self.assertRaises(DamagedFile) as error:
            SentenceData("one", [(0, 1, "d")]).save(self.path)
        self.assertTrue(error.exception.can_restore())
        self.assertEqual(self.path.read_bytes(), b"{")
        error.exception.restore()
        self.assertEqual(SentenceData.load(self.path).phones[0][-1], "b")
        self.assertEqual(next(self.path.parent.glob("*.damaged")).read_bytes(), b"{")
        self.path.write_bytes(b"{}")
        self.backup.write_bytes(b'{"name":"another","phones":[]}')
        with self.assertRaises(DamagedFile) as error:
            SentenceData.load(self.path, "one")
        self.assertFalse(error.exception.can_restore())
        self.assertEqual(self.path.read_bytes(), b"{}")

    def test_except_for_absent_files_read_errors_never_create_defaults(self):
        self.assertIsNone(read_json(self.path, optional=True))
        with patch.object(Path, "read_bytes", side_effect=PermissionError("denied")):
            with self.assertRaises(DamagedFile) as error:
                read_json(self.path, optional=True)
            self.assertEqual(error.exception.path, self.path)
            self.assertFalse(error.exception.can_restore())
        write_json(self.backup, {"saved": True})
        with self.assertRaises(DamagedFile) as error:
            read_json(self.path, optional=True)
        error.exception.restore()
        self.assertEqual(read_json(self.path), {"saved": True})


class SaveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.csv = self.dataset("voice/raw")
        for mock in (patch("core.project.APP_SETTINGS_FILE", self.root / "app_settings.json"),
                     patch("ui.main_window.AudioEngine"),
                     patch.object(MainWindow, "_push_recent"),
                     patch.object(MainWindow, "_load_recent", return_value=[]),
                     patch.object(MainWindow, "_compute_spec", return_value=None),
                     patch.object(MainWindow, "_bind_worker"),
                     patch("ui.main_window.QInputDialog.getItem", return_value=("zh", True))):
            mock.start()
            self.addCleanup(mock.stop)
        self.win = w = MainWindow()
        self.addCleanup(w.deleteLater)
        self.addCleanup(w._timer.stop)
        self.addCleanup(w._autosave_timer.stop)
        w._open_project_at(str(self.csv))
        self.assertEqual(w._current, "one")
        self.project = w.project
        self.path = self.project.sentence_work_file("one")

    def dataset(self, name):
        folder = self.root / name
        (folder / "wavs").mkdir(parents=True)
        source = folder / "transcriptions.csv"
        source.write_text("name,ph_seq,ph_dur,ph_num,note_seq,note_dur,note_slur,word_seq,word_num\n"
                          "one,a b c,0.2 0.2 0.6,2 1,C4 D4,0.4 0.6,0 0,X Y,2 1\n"
                          "two,x,1,1,C4,1,0,Z,1\n", encoding="utf8")
        for clip in ("one", "two"):
            sf.write(folder / "wavs" / f"{clip}.wav", np.zeros(16000), 16000)
        return source

    def edit(self, phone="live"):
        self.assertTrue(rename_phone(self.win.editor, 0, phone))
        self.win._on_edited()

    def test_open_dialog_folder_raw_parent_and_six_export_defaults(self):
        w = self.win
        self.edit()
        for folder in (self.csv.parent, self.csv.parent.parent):
            w._open_project_at(str(folder))
            self.assertEqual(w.project.project_file, self.project.project_file)
            self.assertEqual(w.editor.phones[0][2], "live")
        for source in (self.csv, self.dataset("direct")):
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(source), "")) as dialog:
                w._open_project()
                self.assertIn("transcriptions.csv", dialog.call_args.args[3])
            self.assertEqual(w.project.project_file.parent, source.parent / "refurbish")
            self.assertTrue((w.project.work_dir / "run.log").exists())
            with (patch.object(QFileDialog, "getSaveFileName", return_value=("", "")) as save,
                  patch.object(QFileDialog, "getExistingDirectory", return_value="") as batch):
                for action in (w.a_export_csv, w.a_pitch_csv, w.a_tg, w.a_current_ds, w.a_export_tg, w.a_ds):
                    action.trigger()
            self.assertEqual([Path(c.args[2]) for c in save.call_args_list],
                             [source.parent / f for f in ("transcriptions-export.csv",
                              "transcriptions-pitch.csv", "one.TextGrid", "one.ds")])
            self.assertEqual([Path(c.args[2]) for c in batch.call_args_list], [source.parent] * 2)

    def test_save_failure_cancels_navigation_project_switch_and_close(self):
        w = self.win
        self.edit()
        editor = w.editor
        other = self.dataset("other")
        with (patch.object(SentenceData, "save", side_effect=PermissionError("denied")),
              patch.object(QMessageBox, "warning", return_value=QMessageBox.Cancel) as warn):
            self.assertFalse(w._save_project())
            self.assertNotIn("已保存工程", w.statusBar().currentMessage())
            self.assertIn(str(self.path), warn.call_args.args[2])
            w._step_sentence(1)
            self.assertIs(w.list.currentItem(), w._list_item_named("one"))
            w._open_project_at(str(other))
            self.assertIs(w.project, self.project)
            ev = QCloseEvent()
            w.closeEvent(ev)
            self.assertFalse(ev.isAccepted())
            self.assertTrue(warn.call_args.args[3] & QMessageBox.Discard)
            self.assertIs(w.editor, editor)
            self.assertTrue(editor.dirty)
            self.assertNotIn("one", self.project.edited)
            w.audio.close.assert_not_called()
        self.assertTrue(w._save_project())
        self.assertFalse(editor.dirty)
        self.assertIn("one", Project.load(self.project.project_file).edited)

    def test_retry_and_explicit_discard_are_distinct(self):
        w = self.win
        self.edit()
        save = w.editor.data.save
        with (patch.object(w.editor.data, "save") as write,
              patch.object(QMessageBox, "warning", return_value=QMessageBox.Retry)):
            def retry(path):
                if write.call_count == 1:
                    raise OSError("offline")
                save(path)
            write.side_effect = retry
            self.assertTrue(w._save_project())
            self.assertEqual(write.call_count, 2)
        self.edit("discarded")
        with (patch.object(SentenceData, "save", side_effect=PermissionError("denied")),
              patch.object(QMessageBox, "warning", return_value=QMessageBox.Discard)):
            w._step_sentence(1)
        self.assertEqual(w._current, "two")
        self.assertEqual(SentenceData.load(self.path).phones[0][2], "live")
        self.assertEqual(Project.load(self.project.project_file).last_sentence, "two")

    def test_edit_during_playback_caps_delay_retries_and_saves_progress(self):
        w = self.win
        w.audio.playing = True
        with patch("ui.main_window.monotonic", side_effect=[10, 11.9]):
            self.edit()
            self.assertEqual(w._autosave_timer.interval(), 400)
            self.edit("latest")
            self.assertLessEqual(w._autosave_timer.interval(), 100)
        with patch.object(SentenceData, "save", side_effect=OSError("offline")):
            w._autosave_timer.timeout.emit()
        self.assertTrue(w.editor.dirty and w._autosave_timer.isActive())
        self.assertIn("失败", w._save_warning.text())
        self.assertIn(str(self.path), w._save_warning.toolTip())
        w._autosave_timer.timeout.emit()
        self.assertFalse(w.editor.dirty or w._autosave_timer.isActive())
        self.assertFalse(w._save_warning.text())
        self.assertEqual(SentenceData.load(self.path).phones[0][2], "latest")
        loaded = Project.load(self.project.project_file)
        self.assertEqual((loaded.edited, loaded.last_sentence), ({"one"}, "one"))

    def test_progress_write_failure_retries_without_rewriting_sentence(self):
        w = self.win
        self.edit()
        with patch.object(self.project, "save_progress", side_effect=OSError("disk full")):
            self.assertFalse(w._save_current(automatic=True))
            self.assertTrue(self.path.is_file())
            self.assertTrue(w._progress_dirty and w._autosave_timer.isActive())
            self.assertNotIn("one", Project.load(self.project.project_file).edited)
        with patch.object(SentenceData, "save") as write:
            w._autosave_timer.timeout.emit()
            write.assert_not_called()
        self.assertIn("one", Project.load(self.project.project_file).edited)

    def test_flag_write_failure_has_visible_retry_and_survives_reopen(self):
        w = self.win
        with patch.object(self.project, "save_progress", side_effect=PermissionError("denied")):
            w._list_item_named("two").setCheckState(1, Qt.Unchecked)
        self.assertTrue(w._save_warning.text())
        self.assertTrue(w._autosave_timer.isActive())
        w._autosave_timer.timeout.emit()
        loaded = Project.load(self.project.project_file)
        self.assertEqual(loaded.excluded, {"two"})
        self.assertEqual(loaded.pitch_excluded, {"two"})

    def test_unreadable_sentence_keeps_previous_editor_and_last_position(self):
        w = self.win
        path = self.project.sentence_work_file("two")
        path.write_bytes(b"invalid")
        with patch.object(QMessageBox, "warning") as warning:
            w._step_sentence(1)
            self.assertIn(str(path), warning.call_args.args[2])
        self.assertEqual(w.editor.name, "one")
        self.assertEqual(Project.load(self.project.project_file).last_sentence, "one")
        self.assertEqual(path.read_bytes(), b"invalid")

    def test_open_damaged_other_project_requires_confirmation_before_recovery(self):
        w = self.win
        other = self.dataset("other")
        p = Project.create(other, "other", kind=self.project.kind)
        p.excluded.add("one")
        p.save_progress()
        p.last_sentence = "two"
        p.save_progress()
        p.project_file.write_bytes(b"broken")
        with (patch.object(QMessageBox, "question", return_value=QMessageBox.Cancel),
              patch.object(QMessageBox, "critical") as failed):
            w._open_project_at(str(other))
            self.assertIs(w.project, self.project)
            self.assertIn(str(p.project_file), failed.call_args.args[2])
            self.assertEqual(p.project_file.read_bytes(), b"broken")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            w._open_project_at(str(other))
        self.assertEqual(w.project.excluded, {"one"})
        self.assertEqual(w.project.project_file, p.project_file)
        self.assertEqual(next(p.project_file.parent.glob("*.damaged")).read_bytes(), b"broken")

    def test_disconnected_directory_is_not_recreated_during_retry(self):
        w = self.win
        self.edit()
        moved = self.csv.parent.rename(self.root / "offline")
        self.assertFalse(w._save_current(automatic=True))
        self.assertFalse(self.csv.parent.exists())
        self.assertTrue(w.editor.dirty)
        moved.rename(self.csv.parent)
        self.assertTrue(w._save_current(automatic=True))
        self.assertEqual(SentenceData.load(self.path).phones[0][-1], "live")

    def test_full_project_failure_blocks_close_after_sentence_was_saved(self):
        w = self.win
        self.edit()
        with (patch.object(self.project, "save", side_effect=PermissionError("read-only")),
              patch.object(QMessageBox, "warning", return_value=QMessageBox.Cancel) as warning):
            ev = QCloseEvent()
            w.closeEvent(ev)
            self.assertFalse(ev.isAccepted())
            self.assertTrue(w._project_dirty and w._autosave_timer.isActive())
            self.assertIn(str(self.project.project_file), warning.call_args.args[2])
            self.assertTrue(self.path.is_file())
        self.assertTrue(w._save_project())
        self.assertEqual(Project.load(self.project.project_file).edited, {"one"})

    def test_ctrl_s_during_drag_waits_even_if_drag_is_cancelled(self):
        w = self.win
        bar = w.tier_bar
        bar.resize(800, bar.height())
        self.edit()
        start = QPoint(round(bar._x(.4)), bar.height() // 2)
        end = QPoint(round(bar._x(.2)), start.y())
        for point, expected in ((start, [2, 1]), (end, [1, 1, 1])):
            QTest.mousePress(bar, Qt.LeftButton, pos=start)
            QTest.mouseMove(bar, end)
            self.assertEqual(w.editor.data.ph_num, [1, 1, 1])
            self.assertFalse(w._save_project())
            if self.path.exists():
                self.assertEqual(SentenceData.load(self.path).ph_num, [2, 1])
            QTest.mouseMove(bar, point)
            QTest.mouseRelease(bar, Qt.LeftButton, pos=point)
            self.assertEqual(SentenceData.load(self.path).ph_num, expected)
            self.assertFalse(w.editor.dirty)

    def test_search_during_delay_and_after_source_change(self):
        w = self.win
        self.assertEqual(w._sentence_phones("two"), ["x"])
        self.edit()
        w.search_edit.setText("live")
        w._run_search()
        self.assertEqual(w.list.topLevelItemCount(), 1)
        self.assertTrue(w.editor.dirty)
        self.assertNotIn("one", w._phone_lists)
        w._save_current(automatic=True)
        self.assertNotIn("one", w._phone_lists)
        self.csv.write_text(self.csv.read_text(encoding="utf8").replace("two,x,", "two,xyz,"), encoding="utf8")
        w._run_search()
        self.assertEqual(w._sentence_phones("two"), ["xyz"])
        self.assertEqual(w._parse_search("] live"), (("live",),))

    def test_damaged_work_recovery_requires_consent(self):
        self.edit()
        self.win._save_current()
        self.edit("latest")
        self.win._save_current()
        self.path.write_bytes(b"{")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Cancel):
            with self.assertRaises(DamagedFile):
                self.win._read_work("one")
        self.assertEqual(self.path.read_bytes(), b"{")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            self.assertEqual(self.win._read_work("one").phones[0][2], "live")
        self.assertEqual(next(self.path.parent.glob("*.damaged")).read_bytes(), b"{")

    def test_queued_callbacks_ignore_another_project_or_replaced_wav(self):
        w = self.win
        old = Recording(self.project, "one")
        w._game_pending.add("one")
        with patch.object(w, "_set_curve") as show:
            w.project = Project(self.root)
            w._on_curve_ready("one", np.ones(2), 50, old)
            w._on_infer_failed("one", "GAME: old", old)
            self.assertIn("one", w._game_pending)
            w.project = self.project
            old.path.write_bytes(b"different WAV")
            w._on_curve_ready("one", np.ones(2), 50, old)
            show.assert_not_called()
            w._on_game_ready(w.editor.data, [], old)
            self.assertEqual(len(w.editor.notes), 2)
            self.assertNotIn("one", w._game_pending)

    def test_initial_game_requeues_after_save_unless_grouping_requires_manual_run(self):
        w = self.win
        w.project = Project(self.root)
        w.worker = Mock()
        w.editor.notes = []
        self.edit()
        self.assertTrue(w._save_current())
        w.worker.enqueue.assert_called_once_with(["one"], front=True, skip_cached=False)
        w.worker.enqueue.reset_mock()
        w.editor.data.game_required = True
        self.edit("again")
        self.assertTrue(w._save_current())
        w.worker.enqueue.assert_not_called()

    def test_cancelled_drag_still_applies_initial_notes(self):
        w = self.win
        w.project = Project(self.root)
        result = SentenceData.from_dict(w.editor.data.to_dict())
        w.editor.notes = []
        w._initial_game = True
        w.view._drag = {"kind": "boundary"}
        w._on_sentence_ready("one", result)
        self.assertFalse(w.editor.notes)
        w.view._drag = None
        w.view.sig_drag_finished.emit()
        self.assertEqual(w.editor.notes, result.notes)
        self.assertFalse(w._initial_game)
