"""Temporary local datasets only. Exercise every supported path to the same CSV."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from core.csv_io import detect_source, read_csv_rows
from core.project import (KIND_REFURBISH, KIND_STANDARD, Project, detect_kind, find_refurbish_project,
                          load_app_settings, save_app_settings)
from core.sentence import SentenceData
from core.storage import DamagedFile


class DatasetLayoutTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = self.root / "app" / "app_settings.json"
        settings = patch("core.project.APP_SETTINGS_FILE", self.settings)
        settings.start()
        self.addCleanup(settings.stop)

    def dataset(self, folder):
        path = self.root / folder
        (path / "wavs").mkdir(parents=True)
        (path / "wavs" / "one.wav").write_bytes(b"source audio")
        csv_file = path / "transcriptions.csv"
        csv_file.write_text("name,ph_seq,ph_dur\none,a,1\ntwo,b,1\n", encoding="utf8")
        return csv_file

    def test_csv_folder_another_installation_and_moved_folder_reuse_work(self):
        csv_file = self.dataset("zh")
        folder = csv_file.parent
        before = csv_file.read_bytes()
        project = Project.create(csv_file, csv_file.name, kind=KIND_REFURBISH)
        self.assertEqual(project.dataset_dir, folder)
        self.assertEqual(project.project_file, folder / "refurbish/zh.refurbish.json")
        self.assertEqual(project.work_dir, folder / "refurbish/cache/zh")
        self.assertEqual(project.f0_dir, project.work_dir / "f0")
        self.assertEqual(project.curve_dir, project.work_dir / "curve")
        self.assertEqual(json.loads(project.project_file.read_bytes())["data_root"], "..")
        self.assertFalse(self.settings.exists())
        save_app_settings(project.settings)
        self.assertTrue(self.settings.is_file())
        data = project.source_sentence("one")
        data.phones[0] = (0, 1, "changed")
        data.save(project.sentence_work_file("one"))
        project.excluded.add("one")
        project.pitch_excluded.add("two")
        project.edited.add("one")
        project.last_sentence = "two"
        project.save_progress()
        self.assertEqual(csv_file.read_bytes(), before)
        self.assertEqual(project.wav_file("one").read_bytes(), b"source audio")
        with patch("core.project.APP_SETTINGS_FILE", self.root / "dist/app_settings.json"):
            for source in (csv_file, folder):
                self.assertEqual(find_refurbish_project(source).project_file, project.project_file)
            moved = folder.rename(self.root / "moved")
            reopened = find_refurbish_project(moved)
            self.assertEqual(reopened.dataset_dir, moved)
            self.assertEqual((reopened.excluded, reopened.pitch_excluded), ({"one"}, {"two"}))
            self.assertEqual((reopened.edited, reopened.last_sentence), ({"one"}, "two"))
            self.assertEqual(SentenceData.load(reopened.sentence_work_file("one")), data)

    def test_loose_parent_wav_is_not_paired_with_nested_csv(self):
        source = self.dataset("voice/raw")
        parent = source.parent.parent
        (parent / "stray.wav").touch()
        project = Project.create(parent, parent.name, kind=KIND_REFURBISH)
        self.assertEqual(project.project_file.parent, source.parent / "refurbish")
        for target in (parent, source.parent, source):
            self.assertEqual(detect_kind(target), KIND_REFURBISH)
            self.assertEqual(detect_source(target), (source, source.parent / "wavs"))
            self.assertEqual(find_refurbish_project(target).project_file, project.project_file)
        self.assertEqual(detect_source(parent / "stray.wav"), (None, None))
        self.assertFalse((parent / "refurbish").exists())

    def test_same_name_datasets_have_independent_caches(self):
        a, b = (Project.create(self.dataset(f"{v}/zh"), "zh", kind=KIND_REFURBISH)
                for v in ("a", "b"))
        self.assertNotEqual(a.work_dir, b.work_dir)
        a.source_sentence("one").save(a.sentence_work_file("one"))
        self.assertFalse(b.sentence_work_file("one").exists())
        marker = b.work_dir / ".owner"
        marker.write_bytes((a.work_dir / ".owner").read_bytes())
        with self.assertRaisesRegex(ValueError, "owner"):
            find_refurbish_project(b.root)
        marker.write_bytes(b"{")
        with self.assertRaises(DamagedFile):
            Project.load(b.project_file)
        marker.unlink()
        with self.assertRaisesRegex(ValueError, "cache"):
            Project.load(b.project_file)

    def test_creation_never_overwrites_an_unrelated_project(self):
        source = self.dataset("zh")
        elsewhere = self.dataset("other")
        file = source.parent / "refurbish/zh.refurbish.json"
        file.parent.mkdir()
        data = json.dumps({"name": "zh", "data_root": str(elsewhere.parent),
                           "csv_rel": elsewhere.name, "wav_rel": "wavs", "cache_id": "other"})
        file.write_text(data, encoding="utf8")
        with self.assertRaisesRegex(ValueError, "zh.refurbish.json"):
            Project.create(source, "zh", kind=KIND_REFURBISH)
        self.assertEqual(file.read_text(encoding="utf8"), data)
        self.assertFalse((file.parent / "cache").exists())

    def test_renaming_an_owned_project_keeps_its_cache_and_new_filename(self):
        source = self.dataset("zh")
        project = Project.create(source, "zh", kind=KIND_REFURBISH)
        project.excluded.add("one")
        project.save_progress()
        renamed = project.project_file.rename(project.project_file.with_name("new.refurbish.json"))
        reopened = find_refurbish_project(source)
        self.assertEqual(reopened.project_file, renamed)
        self.assertEqual(reopened.work_dir, project.work_dir)
        reopened.pitch_excluded.add("two")
        reopened.save()
        self.assertFalse(project.project_file.exists())
        self.assertEqual(Project.load(renamed).pitch_excluded, {"two"})

    def test_orphan_cache_or_unreadable_project_blocks_creation(self):
        source = self.dataset("zh")
        folder = source.parent / "refurbish"
        file = folder / "zh.refurbish.json"
        orphan = folder / "cache/zh/one.json"
        orphan.parent.mkdir(parents=True)
        orphan.write_bytes(b"orphan")
        with self.assertRaisesRegex(ValueError, "cache"):
            Project.create(source, "zh", kind=KIND_REFURBISH)
        self.assertFalse(file.exists())
        self.assertEqual(orphan.read_bytes(), b"orphan")
        for invalid in (b"{", b"{}", b'{"name":"../other","data_root":".."}'):
            file.write_bytes(invalid)
            with self.assertRaises(DamagedFile) as error:
                Project.create(source, "zh", kind=KIND_REFURBISH)
            self.assertEqual(error.exception.path, file)
            self.assertEqual(file.read_bytes(), invalid)

    def test_explicit_legacy_copy_keeps_its_file_and_local_cache(self):
        source = self.dataset("voice/raw")
        folder = self.root / "old-install/refurbish"
        folder.mkdir(parents=True)
        original = folder / "voice.refurbish.json"
        original.write_bytes(b"other project")
        copy = folder / "restored.refurbish.json"
        copy.write_text(json.dumps({"name": "voice", "data_root": str(source.parent.parent),
                                    "csv_rel": "raw/transcriptions.csv", "wav_rel": "raw/wavs"}))
        project = Project.load(copy)
        self.assertEqual(project.dataset_dir, source.parent)
        self.assertEqual(project.project_file, copy)
        self.assertEqual(project.work_dir, folder / "cache/voice")
        project.last_sentence = "one"
        project.save()
        self.assertEqual(Project.load(copy).last_sentence, "one")
        self.assertEqual(original.read_bytes(), b"other project")
        self.assertFalse((source.parent / "refurbish").exists())

    def test_recover_project_and_standard_sidecar_without_overwriting_bad_file(self):
        folder = self.root / "standard"
        (folder / "wav").mkdir(parents=True)
        (folder / "TextGrid").mkdir()
        self.assertEqual(detect_kind(folder), KIND_STANDARD)
        for project in (Project.create(folder, "voice"),
                        Project.create(self.dataset("zh"), "zh", kind=KIND_REFURBISH)):
            project.excluded.add("one")
            project.save_progress()
            project.pitch_excluded.add("two")
            project.save_progress()
            path = project.sidecar_file
            bad = b'{"excluded":"one"}'
            path.write_bytes(bad)
            with self.assertRaises(DamagedFile) as error:
                Project.load(project.project_file)
            self.assertEqual(error.exception.path, path)
            self.assertTrue(error.exception.can_restore())
            self.assertEqual(path.read_bytes(), bad)
            error.exception.restore()
            self.assertEqual(Project.load(project.project_file).excluded, {"one"})
            self.assertIn(bad, [p.read_bytes() for p in path.parent.glob("*.damaged")])

    def test_project_reads_csv_once_per_version_and_keeps_edits_separate(self):
        source = self.dataset("zh")
        project = Project.create(source, "zh", kind=KIND_REFURBISH)
        with patch("core.csv_io.read_csv_rows", wraps=read_csv_rows) as reads:
            for name in project.list_sentences():
                project.source_sentence(name).phones.clear()
            self.assertTrue(project.source_sentence("one").phones)
            self.assertEqual(reads.call_count, 1)
            source.write_text("name,ph_seq,ph_dur\nnew,abc,1\n", encoding="utf8")
            self.assertIsNone(project.source_sentence("one"))
            self.assertEqual(project.source_sentence("new").phones[0][2], "abc")
            self.assertEqual(reads.call_count, 2)

    def test_preferences_are_recoverable_and_independent_of_project_writes(self):
        prefs, _ = load_app_settings(strict=True)
        prefs.wave_h = 40
        save_app_settings(prefs)
        prefs.wave_h = 100
        save_app_settings(prefs)
        self.settings.write_bytes(b'{"settings":5}')
        project = Project.create(self.dataset("zh"), "zh", kind=KIND_REFURBISH)
        project.save()
        self.assertTrue(project.project_file.is_file())
        with self.assertRaises(DamagedFile) as error:
            load_app_settings(strict=True)
        with self.assertRaises(DamagedFile):
            save_app_settings(prefs)
        self.assertEqual(self.settings.read_bytes(), b'{"settings":5}')
        error.exception.restore()
        self.assertEqual(load_app_settings(strict=True)[0].wave_h, 40)

    def test_project_backup_without_primary_file_is_offered_before_creation(self):
        folder = self.root / "standard"
        (folder / "wav").mkdir(parents=True)
        (folder / "TextGrid").mkdir()
        for project in (Project.create(folder, "voice"),
                        Project.create(self.dataset("zh"), "zh", kind=KIND_REFURBISH)):
            path = project.project_file
            path.rename(path.with_name(path.name + ".bak"))
            with self.assertRaises(DamagedFile) as error:
                Project.create(project.root, project.name, kind=project.kind)
            self.assertFalse(path.exists())
            self.assertTrue(error.exception.can_restore())
            error.exception.restore()
            self.assertEqual(Project.load(path).name, project.name)
