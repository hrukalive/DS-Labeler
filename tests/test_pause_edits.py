"""SP/AP edits keep lyric and note boundaries independent."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from core import edit
from core.notes import Note
from core.sentence import SentenceData


class PauseEditTests(unittest.TestCase):
    def setUp(self):
        self.md = edit.EditModel(SentenceData(
            "song", [(0, 1, "ai"), (1, 2, "SP"), (2, 3, "sh"), (3, 4, "en")],
            [Note(0, 1, 61), Note(1, 3, 0, rest=True), Note(3, 3.6, 60),
             Note(3.6, 4, 62, slur=True)],
            words=[(0, 1, "爱"), (1, 2, "SP"), (2, 4, "深")],
            words_ref=[["ai"], ["SP"], ["sh", "en"]], ph_num=[1, 2, 1]))

    def test_swap_both_ways_keeps_notes_and_groups(self):
        md = self.md
        initial = md.data.to_dict()
        for mark in ("AP", "SP"):
            self.assertTrue(edit.edit_pause(md, 1, mark))
            self.assertEqual(md.phones[1], (1, 2, mark))
            self.assertEqual(md.words[1], md.phones[1])
            self.assertFalse(edit.sync_word_marks(md))
            self.assertFalse(md.data.game_required)
        self.assertEqual(md.data.to_dict(), initial)

    def test_split_keeps_following_consonant_and_is_one_undo(self):
        md = self.md
        initial = md.data.to_dict()
        for left, right in (("AP", "SP"), ("SP", "AP")):
            self.assertTrue(edit.edit_pause(md, 1, left, right, position=1.25))
            pauses = [(1, 1.25, left), (1.25, 2, right)]
            self.assertEqual(md.phones, [(0, 1, "ai"), *pauses, (2, 3, "sh"), (3, 4, "en")])
            self.assertEqual(md.words, [(0, 1, "爱"), *pauses, (2, 4, "深")])
            self.assertFalse(edit.sync_word_marks(md))
            self.assertEqual(md.data.ph_num, [1, 1, 2, 1])
            self.assertTrue(md.data.game_required)
            self.assertEqual([n.start for n in md.notes if not n.slur], [0, 1, 1.25, 3])
            self.assertEqual(edit.note_labels(md, None), ["ai", "R", "R", "en", "-"])
            changed = md.data.to_dict()
            md.undo()
            self.assertEqual(md.data.to_dict(), initial)
            self.assertFalse(md.stack.can_undo())
            md.redo()
            self.assertEqual(md.data.to_dict(), changed)
            md.undo()

    def test_split_ap_reuses_slur_and_preserves_shared_lyric(self):
        md = self.md
        md.phones[1] = (1, 2, "AP")
        md.words[1:] = [(1, 4, "深")]
        md.notes[1:2] = [Note(1, 1.5, 0, rest=True), Note(1.5, 3, 0, slur=True, rest=True)]
        self.assertTrue(edit.edit_pause(md, 1, "SP", "AP", position=1.5))
        self.assertEqual(md.words, [(0, 1, "爱"), (1, 1.5, "SP"), (1.5, 2, "AP"), (2, 4, "深")])
        self.assertFalse(edit.sync_word_marks(md))
        self.assertEqual([n.slur for n in md.notes], [False, False, False, False, True])

    def test_pause_in_middle_of_word_and_group(self):
        md = self.md
        md.words = [(0, 4, "ai SP sh en")]
        md.data.ph_num = [4]
        md.notes = [Note(0, 4, 60)]
        self.assertTrue(edit.edit_pause(md, 1, "AP", "SP", position=1.25))
        self.assertEqual(md.data.ph_num, [2, 3])
        self.assertEqual(md.words, [(0, 1, "ai"), (1, 1.25, "AP"), (1.25, 2, "SP"), (2, 4, "sh en")])
        self.assertFalse(edit.sync_word_marks(md))

    def test_missing_tiers_can_be_split_before_game(self):
        md = edit.EditModel(SentenceData("old", [(0, 1, "AP"), (1, 2, "a")]))
        self.assertTrue(edit.edit_pause(md, 0, "AP", "SP", position=.4))
        self.assertEqual(md.words, md.phones)
        self.assertEqual(md.data.ph_num, [1, 1, 1])
        self.assertTrue(md.data.game_required)
        self.assertEqual(md.notes, [])

    def test_unaligned_note_cannot_leave_a_partial_edit(self):
        md = self.md
        md.notes[0].end = md.notes[1].start = 1.6
        md.data.ph_num = []
        initial = md.data.to_dict()
        self.assertFalse(edit.edit_pause(md, 1, "SP", "AP", position=1.5))
        self.assertFalse(md.stack.can_undo())
        self.assertEqual(md.data.to_dict(), initial)

    def test_invalid_operations_do_not_change_data_or_history(self):
        md = self.md
        initial = md.data.to_dict()
        for i, a, b, t in [(-1, "SP", None, None), (0, "AP", None, None),
                           (1, "SP", None, None), (1, "a", None, None),
                           (1, "AP", "AP", 1.4), (1, "AP", "SP", None),
                           (1, "SP", "AP", 1.005), (1, "SP", "AP", 1.995)]:
            self.assertFalse(edit.edit_pause(md, i, a, b, position=t))
        self.assertFalse(md.stack.can_undo())
        self.assertEqual(md.data.to_dict(), initial)
