"""Editable word and note-group tiers across the three export formats."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from core.csv_io import parse_note_token, read_csv_items, read_csv_names, write_csv
from core.export import ExportValidationError, export_dataset, export_ds
from core.notes import Note
from core.recording import file_version
from core.sentence import SentenceData
from core.textgrid_io import parse_textgrid, tier_items, write_edited_textgrid
from engine.f0 import save_f0


SOURCE = (
    "name,ph_seq,ph_dur,ph_num,note_seq,note_dur,note_slur,word_seq,word_num\n"
    "歌,SP k ai l e,.125 .125 .25 .125 .375,2 2 1,rest C4+10 D4-5 E4+32,"
    ".25 .125 .25 .375,0 0 1 0,SP 开 了,1 2 2\n"
)


class TranscriptionIOTests(unittest.TestCase):
    def test_note_names_and_accidentals(self):
        for token, exported in [("Bb3+30", "A#3+30"), ("Cb4", "B3+0"), ("C-1", "C-1+0"),
                                ("F#5-5", "F#5-5"), ("rest", "rest")]:
            midi, rest = parse_note_token(token)
            self.assertEqual(Note(0, 1, midi, rest=rest).note_name(), exported)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "transcriptions.csv"
        self.path.write_text(SOURCE, encoding="utf-8-sig")

    def test_csv_dataset_and_ds_share_edited_groups_and_slurs(self):
        item, = read_csv_items(self.path)
        self.assertEqual(item.words, [(0, .125, "SP"), (.125, .5, "开"), (.5, 1, "了")])
        self.assertEqual(item.ph_num, [2, 2, 1])
        item.words[1:] = [(.125, .625, "开"), (.625, 1, "了")]
        fixed = write_csv(self.root / "fixed.csv", [item], None)
        dataset = export_dataset(self.root / "raw", [item], None, self.root, write_wavs=False)
        self.assertEqual(fixed.read_bytes(), dataset.read_bytes())
        with fixed.open(encoding="utf8") as f:
            row, = csv.DictReader(f)
        self.assertEqual(row["word_num"], "1 3 1")
        self.assertEqual(row["word_seq"], "SP 开 了")
        self.assertEqual(row["ph_num"], "2 2 1")
        self.assertEqual(row["note_slur"], "0 0 1 0")
        self.assertEqual(read_csv_items(fixed)[0].words, item.words)

        wav = self.root / "歌.wav"
        wav.touch()
        save_f0(self.root / "歌.npz", np.array([0, 220.1]), np.array([True, False]),
                version=file_version(wav))
        out = export_ds(self.root / "ds", [item], None, f0_dir=self.root, wav_dir=self.root)
        segment, = json.loads((out / "歌.ds").read_text(encoding="utf8"))
        row.pop("name")
        self.assertEqual(segment, {"offset": 0., "text": row["ph_seq"], **row,
                                   "f0_seq": "0.0 220.1", "f0_timestep": "0.01"})

    def test_two_tier_textgrid_and_standard_writeback(self):
        item, = read_csv_items(self.path)
        tg = self.root / "歌.TextGrid"
        write_edited_textgrid(tg, item.phones, item.words, include_texts=False)
        data = parse_textgrid(tg)
        self.assertEqual(tier_items(data.words), item.words)
        self.assertEqual(tier_items(data.phones), item.phones)
        self.assertEqual(tg.read_text(encoding="utf8").count('class = "IntervalTier"'), 2)
        write_edited_textgrid(tg, item.phones, item.words, [(0, 1, 'a"b')])
        self.assertEqual(parse_textgrid(tg).texts.marks, ['a"b'])

    def test_legacy_and_invalid_csv(self):
        self.path.write_text("name,ph_seq,ph_dur,ph_num,note_seq,note_dur\n"
                             "clip,SP,1,1,rest,1\n", encoding="utf8")
        item, = read_csv_items(self.path)
        self.assertEqual((item.words, item.ph_num), ([], [1]))
        for old, bad in [("1 2 2", "1 0 4"), ("2 2 1", "2 2"), ("SP 开 了", "开 了"),
                         (".125", "0"), (".375", "-1"), ("0 0 1 0", "0 0"), (" D4-5", "")]:
            self.path.write_text(SOURCE.replace(old, bad), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "歌"):
                read_csv_items(self.path)
        self.path.write_text(SOURCE.replace("歌", "../escape"), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "escape"):
            read_csv_names(self.path)
        with self.assertRaisesRegex(ValueError, "escape"):
            read_csv_items(self.path)

    def test_standard_textgrid_gap_and_multi_phone_word(self):
        item, = read_csv_items(self.path)
        item.words = [(0, .125, "SP"), (.125, .5, "k ai"),
                      (.5, .625, ""), (.625, 1.125, "了")]
        item.phones[3] = (.625, .75, "l")
        item.phones[4] = (.75, 1.125, "e")
        path = export_dataset(self.root / "raw", [item], None, self.root, write_wavs=False)
        with path.open(encoding="utf8") as f:
            row, = csv.DictReader(f)
        self.assertEqual((row["word_seq"], row["word_num"]), ("SP k_ai 了", "1 2 2"))

    def test_invalid_ds_stops_batch_before_writing(self):
        first, = read_csv_items(self.path)
        bad, = read_csv_items(self.path)
        out = self.root / "out"
        bad.name = "../escape"
        with self.assertRaises(ExportValidationError):
            export_ds(out, [first, bad], None)
        bad.name, bad.ph_num = "bad", [1]
        with self.assertRaises(ExportValidationError):
            export_ds(out, [first, bad], None)
        bad.ph_num = [3, 2]
        with self.assertRaises(ExportValidationError) as error:
            export_ds(out, [first, bad], None)
        self.assertIn("GAME", error.exception.problems["bad"][0])
        self.assertFalse(out.exists())

    def test_submillisecond_edits_do_not_accumulate_rounding_error(self):
        notes = [Note(i * .0104, (i + 1) * .0104, 60, slur=i > 0) for i in range(50)]
        item = SentenceData("clip", [(0, .52, "a")], notes, ph_num=[1])
        out = export_ds(self.root / "ds", [item], None)
        segment, = json.loads((out / "clip.ds").read_text(encoding="utf8"))
        self.assertAlmostEqual(sum(map(float, segment["note_dur"].split())), .52)
        notes[0].slur, notes[1].slur = True, False
        with self.assertRaises(ExportValidationError):
            export_ds(out, [item], None)
