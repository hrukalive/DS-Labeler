"""GAME should respect the edited phone groups without replacing newer edits."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import numpy as np
import onnxruntime  # noqa: F401 - must load before Qt on Windows

from core.notes import Note
from core.project import KIND_REFURBISH, Project
from core.recording import file_version
from core.sentence import SentenceData
from core.storage import WRITE_LOCK, DamagedFile
from core.textgrid_io import write_praat_textgrid
from engine.f0 import save_f0
from ui.worker import InferenceWorker


class GameRerunTests(unittest.TestCase):
    def test_rerun_uses_snapshot_and_leaves_cached_data_alone(self):
        with TemporaryDirectory() as tmp:
            project = Project(root=Path(tmp), kind=KIND_REFURBISH, wav_rel="wavs")
            project.wav_dir.mkdir()
            project.wav_file("demo").touch()
            work = project.sentence_work_file("demo")
            SentenceData("demo", [(0, 1, "a")], [Note(0, 1, 55)]).save(work)
            saved = work.read_bytes()
            project.f0_dir.mkdir()
            pitch = project.f0_dir / "demo.npz"
            pitch.write_bytes(b"cached")
            data = SentenceData("demo", [(0, .4, "a"), (.4, 1, "b")],
                                [Note(0, 1, 60)], ph_num=[1, 1])
            worker = InferenceWorker(project)
            results, failures = [], []
            worker.sig_game.connect(lambda sd, notes: results.append((sd, notes)))
            worker.sig_failed.connect(lambda _, error: failures.append(error))
            with (
                patch.object(worker, "start"),
                patch.object(worker, "_read_wav", return_value=([], 44100)) as read,
                patch("ui.worker.GameNoteAligner") as game,
                patch("ui.worker.F0Extractor") as f0,
            ):
                worker.rerun_game(data)
                data.phones[0] = (0, .4, "changed")
                data.ph_num[:] = [2]
                data.notes[0].midi = 65
                game.return_value.align.return_value = [Note(0, .4, 61), Note(.4, 1, 63)]
                worker.run()
                self.assertEqual(failures, [])
                (snapshot, notes), = results
                self.assertEqual(snapshot.notes[0].midi, 60)
                self.assertEqual([n.midi for n in notes], [61, 63])
                read.assert_called_once_with(project.wav_file("demo"))
                self.assertEqual(game.return_value.align.call_args.args[2:],
                                 ([(0, .4, "a"), (.4, 1, "b")], [1, 1]))
                game.return_value.align.return_value = []
                worker.rerun_game(data)
                worker.run()
                self.assertEqual(len(results), 1)
                self.assertIn("GAME", failures[0])
                worker.rerun_game(data)
                project.wav_file("demo").write_bytes(b"new recording")
                worker.run()
                self.assertIn("demo.wav", failures[-1])
                self.assertEqual(read.call_count, 2)
                f0.assert_not_called()
            self.assertEqual(work.read_bytes(), saved)
            self.assertEqual(pitch.read_bytes(), b"cached")

    def test_automatic_game_preserves_tiers_and_skips_stale_save(self):
        with TemporaryDirectory() as tmp:
            project = Project(root=Path(tmp))
            project.tg_dir.mkdir()
            project.wav_dir.mkdir()
            project.f0_dir.mkdir(parents=True)
            phones = [(0, .2, "m"), (.2, .6, "a"), (.6, 1, "SP")]
            words = [(0, .6, "妈"), (.6, 1, "SP")]
            texts = [(0, 1, "妈")]
            worker = InferenceWorker(project)
            with (
                patch.object(worker, "_read_wav", return_value=([], 44100)),
                patch.object(project, "make_classifier") as classifier,
                patch("ui.worker.GameNoteAligner") as game,
                patch("ui.worker.F0Extractor"),
            ):
                classifier.return_value.compute_ph_num.return_value = [2, 1]
                for name in ("demo", "edited"):
                    project.wav_file(name).touch()
                    save_f0(project.f0_dir / f"{name}.npz", np.ones(1), np.zeros(1),
                            version=file_version(project.wav_file(name)))
                    work = project.sentence_work_file(name)
                    write_praat_textgrid(project.tg_dir / f"{name}.TextGrid", 1, [
                        ("texts", texts), ("words", words), ("phones", phones)])

                    def align(*args, **kwargs):
                        if name == "edited":
                            SentenceData(name, [(0, 1, "new")]).save(work)
                        return [Note(0, .6, 60), Note(.6, 1, 0, rest=True)]

                    game.return_value.align.side_effect = align
                    worker._process(name)
                    classifier.return_value.compute_ph_num.assert_called_with(
                        ["m", "a", "SP"], [2, 1])
                    saved = SentenceData.load(work)
                    if name == "edited":
                        self.assertEqual(saved.phones, [(0, 1, "new")])
                    else:
                        self.assertEqual((saved.words, saved.texts, saved.ph_num),
                                         (words, texts, [2, 1]))


class InitialGameTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = self.project = Project(root=Path(tmp.name))
        p.wav_dir.mkdir()
        p.wav_file("test").touch()
        save_f0(p.f0_dir / "test.npz", np.ones(1), np.zeros(1),
                version=file_version(p.wav_file("test")))
        self.path = p.sentence_work_file("test")
        self.sd = SentenceData("test", [(0, 1, "a")], ph_num=[1])
        self.sd.save(self.path)
        self.worker = InferenceWorker(p)

    def test_damaged_work_never_falls_back_to_textgrid(self):
        self.path.write_text("{")
        with self.assertRaisesRegex(DamagedFile, "test.json"):
            self.worker._process("test")
        self.assertEqual(self.path.read_text(), "{")

    def test_missing_notes_requeue_newest_edit_except_manual_regrouping(self):
        worker = self.worker
        self.assertFalse(worker._is_cached("test"))
        seen = []

        def align(audio, sr, sd, project):
            seen.append(sd.phones[0][-1])
            if len(seen) == 1:
                self.sd.phones = [(0, 1, "new")]
                self.sd.save(self.path)
            return [Note(0, 1, 60 + len(seen))], [1]

        with (patch.object(worker, "start"), patch.object(worker, "_ensure_models"),
              patch.object(worker, "_read_wav", return_value=([], 44100)),
              patch.object(worker, "_game_notes", side_effect=align)):
            self.assertEqual(worker.enqueue(["test"]), 1)
            worker.run()
            self.assertEqual(seen, ["a", "new"])
            self.assertTrue(worker._is_cached("test"))
            self.assertEqual(SentenceData.load(self.path).notes[0].midi, 62)
            self.sd.game_required = True
            self.sd.save(self.path)
            self.assertEqual(worker.enqueue(["test"]), 0)
            self.assertTrue(worker._process("test").game_required)
            self.assertEqual(seen, ["a", "new"])

    def test_manual_save_between_worker_check_and_write_wins(self):
        manual = SentenceData("test", [(0, 1, "manual")], [Note(0, 1, 64)], ph_num=[1])
        attempted = Event()
        held = []
        save = SentenceData.save

        def write_manual():
            acquired = WRITE_LOCK.acquire(blocking=False)
            held.append(not acquired)
            if acquired:
                WRITE_LOCK.release()
            attempted.set()
            save(manual, self.path)

        thread = Thread(target=write_manual)

        def pause_worker(sd, path):
            thread.start()
            self.assertTrue(attempted.wait(3))
            save(sd, path)

        with (patch.object(self.worker, "_ensure_models"),
              patch.object(self.worker, "_read_wav", return_value=([], 44100)),
              patch.object(self.worker, "_game_notes", return_value=([Note(0, 1, 60)], [1])),
              patch.object(SentenceData, "save", pause_worker)):
            self.worker._process("test")
        thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(held, [True])
        self.assertEqual(SentenceData.load(self.path).to_dict(), manual.to_dict())
