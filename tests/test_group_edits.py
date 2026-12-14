"""Keep lyric groups and note groups independent on the same phone timeline."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from core import edit
from core.notes import Note
from core.sentence import SentenceData


class GroupEditTests(unittest.TestCase):
    def setUp(self):
        self.md = edit.EditModel(SentenceData(
            "song", [(i, i + 1, m) for i, m in enumerate(["AP", "sh", "en", "s", "e"])],
            [Note(0, 2, 0, rest=True), Note(2, 3.5, 60), Note(3.5, 4, 62, slur=True),
             Note(4, 5, 61)],
            words=[(0, 1, "AP"), (1, 3, "深"), (3, 5, "色")], ph_num=[2, 2, 1]))

    def assert_aligned(self):
        md = self.md
        groups = edit.group_intervals(md.phones, md.data.ph_num)
        self.assertEqual([s for s, _, _ in groups], [n.start for n in md.notes if not n.slur])
        self.assertEqual(md.notes[-1].end, md.phones[-1][1])
        self.assertEqual(sum(md.data.ph_num), len(md.phones))
        self.assertTrue(all(n.dur > 0 for n in md.notes))
        self.assertTrue(all(a.end == b.start for a, b in zip(md.notes, md.notes[1:])))
        for intervals in [groups, md.words]:
            self.assertEqual(intervals[0][0], 0)
            self.assertEqual(intervals[-1][1], 5)
            self.assertTrue(all(a[1] == b[0] for a, b in zip(intervals, intervals[1:])))
            self.assertTrue(all(s < e for s, e, _ in intervals))

    def test_legacy_work_retains_edit_on_csv_upgrade(self):
        source = self.md.data
        saved = source.to_dict()
        saved.update(version=2, words=[])
        saved.pop("ph_num")
        saved["phones"][1][1] = saved["phones"][2][0] = 1.75
        saved["phones"][1][2] = "x"
        saved["notes"][1]["midi"] = 65
        data = SentenceData.from_dict(saved)
        edit.seed_csv_groups(data, source)
        self.assertEqual(data.words, source.words)
        self.assertEqual(data.ph_num, [2, 2, 1])
        self.assertEqual(data.phones[1], (1, 1.75, "x"))
        self.assertEqual(data.notes[1].midi, 65)
        data.ph_num = []
        data.words = []
        data.phones[:1] = [(0, .5, "SP"), (.5, 1, "AP")]
        edit.seed_csv_groups(data, source)
        self.assertEqual(data.words, source.words)
        self.assertEqual(data.ph_num, [3, 2, 1])

    def test_split_regroup_undo_and_reload(self):
        md = self.md
        self.assertEqual(edit.note_labels(md, None), ["R", "en s", "-", "e"])
        self.assertTrue(edit.split_phone(md, 2, 2.4, "i", left=True))
        self.assertEqual(md.data.ph_num, [2, 3, 1])
        before = md.snapshot()
        self.assertEqual(edit.mut_move_tier_time(md, "words", 3, 2.34), 2.4)
        self.assertEqual(edit.mut_move_tier_time(md, "ph_num", 4, 2.34), 2.4)
        md.commit_snapshot("move", before)
        self.assertEqual(md.data.ph_num, [2, 1, 3])
        self.assertEqual(edit.word_phone_counts(md.phones, md.words), [1, 2, 3])
        self.assertEqual([n.slur for n in md.notes], [False, False, True, False])
        self.assert_aligned()
        restored = SentenceData.from_dict(md.data.to_dict())
        self.assertEqual(restored.ph_num, [2, 1, 3])
        self.assertEqual(restored.words, [(0, 1, "AP"), (1, 2.4, "深"), (2.4, 5, "色")])
        md.undo()
        md.undo()
        self.assertEqual(md.data.ph_num, [2, 2, 1])
        self.assertEqual(md.notes[2].start, 3.5)
        md.redo()
        md.redo()
        self.assert_aligned()

    def test_word_edges_stay_fixed_and_groups_do_not_cross(self):
        md = self.md
        self.assertIsNone(edit.mut_move_tier_time(md, "words", 0, 1))
        self.assertIsNone(edit.mut_move_tier_time(md, "words", 5, 3))
        self.assertEqual(edit.mut_move_tier_time(md, "ph_num", 2, 9), 4)
        self.assertEqual(edit.mut_move_tier_time(md, "words", 1, 9), 2)
        self.assertEqual(md.data.ph_num, [4, 1])
        self.assertEqual(edit.word_phone_counts(md.phones, md.words), [2, 1, 2])
        self.assert_aligned()

    def test_drag_to_zero_deletes_group_and_its_slurs_and_undo_restores_it(self):
        md = self.md
        original = md.data.to_dict()
        for insert in (True, False):
            for start, end, counts, pitches in [
                (2, 4, [4, 1], [0, 61]), (4, 2, [2, 3], [0, 61]),
                (0, 2, [4, 1], [60, 62, 61]), (2, 0, [4, 1], [60, 62, 61]),
                (4, 5, [2, 3], [0, 60, 62]), (5, 4, [2, 3], [0, 60, 62]),
            ]:
                with self.subTest(insert=insert, start=start, end=end):
                    before = md.snapshot()
                    t = (edit.mut_insert_ph_num(md, start, end) if insert else
                         edit.mut_move_tier_time(md, "ph_num", start, end))
                    self.assertEqual(t, end)
                    self.assertEqual(md.data.ph_num, counts)
                    self.assertEqual([n.midi for n in md.notes], pitches)
                    self.assertEqual(md.phones, before[0])
                    self.assertEqual(md.words, before[2])
                    self.assert_aligned()
                    self.assertTrue(md.commit_snapshot("remove", before))
                    md.undo()
                    self.assertEqual(md.data.to_dict(), original)

    def test_collapse_without_notes_keeps_last_group_and_all_phones(self):
        md = self.md
        md.notes = []
        edit.mut_insert_ph_num(md, 4, 5)
        self.assertEqual(md.data.ph_num, [2, 3])
        edit.mut_move_tier_time(md, "ph_num", 2, 0)
        self.assertEqual(md.data.ph_num, [5])
        edit.mut_move_tier_time(md, "ph_num", 0, 5)
        self.assertEqual(md.data.ph_num, [5])

    def test_piano_edge_drag_does_not_delete_note_groups(self):
        self.assertTrue(edit.mut_move_note_edge(self.md, 1, "start", 4))
        self.assertEqual(self.md.data.ph_num, [3, 1, 1])
        self.assertEqual(len(self.md.notes), 4)
        self.assert_aligned()

    def test_note_operations_keep_slurs_and_groups_in_sync(self):
        md = self.md
        self.assertTrue(edit.set_note_slur(md, 2, False))
        self.assertEqual(md.data.ph_num, [2, 1, 1, 1])
        self.assert_aligned()
        self.assertTrue(edit.toggle_slur(md, 2))
        self.assertEqual(md.data.ph_num, [2, 2, 1])
        self.assertTrue(edit.mut_move_note_edge(md, 1, "start", 1.05))
        self.assertEqual(md.data.ph_num, [1, 3, 1])
        edit.mut_set_boundary(md, 1, 1.2)
        self.assertEqual(md.words[0][1], 1.2)
        self.assert_aligned()
        self.assertTrue(edit.merge_notes(md, 2))
        self.assertEqual(md.data.ph_num, [1, 4])
        self.assert_aligned()
        self.assertTrue(edit.delete_note(md, 0))
        self.assert_aligned()

    def test_duplicate_and_delete_phones_at_every_position(self):
        for i in range(5):
            with self.subTest(i=i):
                self.assertTrue(edit.duplicate_phone(self.md, i))
                self.assert_aligned()
                self.md.undo()
                self.assertTrue(edit.remove_phone(self.md, i))
                self.assert_aligned()
                self.md.undo()

    def test_short_slur_cannot_be_dragged_to_zero_duration(self):
        md = self.md
        edit.split_note(md, 1, 2.01)
        edit.split_note(md, 1, 2.005)
        self.assertFalse(edit.mut_move_note_edge(md, 1, "end", 2.5))
        self.assert_aligned()

    def test_insert_group_on_either_side_preserves_neighbors_and_slurs(self):
        md = self.md
        original = md.data.to_dict()
        before = md.snapshot()
        self.assertEqual(edit.mut_insert_ph_num(md, 2, 2.8), 3)
        self.assertEqual(md.data.ph_num, [2, 1, 1, 1])
        self.assertEqual([n.midi for n in md.notes], [0, 60, 60, 62, 61])
        self.assertTrue(md.notes[3].slur)
        self.assert_aligned()
        md.commit_snapshot("insert", before)
        md.undo()
        self.assertEqual(md.data.to_dict(), original)
        self.assertEqual(edit.mut_insert_ph_num(md, 2, .9), 1)
        self.assertEqual(md.data.ph_num, [1, 1, 2, 1])
        self.assertTrue(md.notes[0].rest and md.notes[1].rest)
        self.assert_aligned()

    def test_insert_group_reuses_existing_slur_and_ignores_tiny_drag(self):
        md = self.md
        md.notes[1].end = md.notes[2].start = 3
        self.assertEqual(edit.mut_insert_ph_num(md, 4, 2.9), 3)
        self.assertEqual(len(md.notes), 4)
        self.assertFalse(md.notes[2].slur)
        self.assertEqual(md.notes[2].midi, 62)
        self.assert_aligned()
        original = md.data.to_dict()
        self.assertEqual(edit.mut_insert_ph_num(md, 2, 2.01), 2)
        self.assertEqual(md.data.to_dict(), original)

    def test_first_and_last_edges_insert_into_single_group(self):
        md = self.md
        md.data.ph_num = [5]
        md.notes = [Note(0, 5, 60)]
        for edge in (0, 5):
            self.assertIsNone(edit.mut_move_tier_time(md, "ph_num", edge, 2))
            self.assertEqual(edit.mut_insert_ph_num(md, edge, edge + .01), edge)
        self.assertEqual(md.data.ph_num, [5])
        self.assertEqual(edit.mut_insert_ph_num(md, 0, 1.7), 2)
        self.assertEqual(md.data.ph_num, [2, 3])
        self.assertEqual(edit.mut_insert_ph_num(md, 5, 4.2), 4)
        self.assertEqual(md.data.ph_num, [2, 2, 1])
        self.assertEqual(edit.mut_insert_ph_num(md, 5, 3.1), 4)
        self.assertEqual(md.data.ph_num, [2, 3])
        self.assert_aligned()

    def test_word_split_snaps_and_names_survive_sync_and_undo(self):
        md = self.md
        md.data.words_ref = [["AP"], ["sh", "en"], ["s", "e"]]
        original = md.data.to_dict()
        self.assertFalse(edit.split_word(md, 0, .5, "a"))
        self.assertFalse(edit.split_word(md, 1, 1.9, " "))
        for left, names in [(True, ["新", "深"]), (False, ["深", "新"])]:
            self.assertTrue(edit.split_word(md, 1, 1.8, "新", left=left))
            self.assertFalse(edit.sync_word_marks(md))
            self.assertEqual(md.words[1:3], [(1, 2, names[0]), (2, 3, names[1])])
            self.assertEqual(md.data.ph_num, original["ph_num"])
            self.assertEqual(md.data.to_dict()["phones"], original["phones"])
            self.assert_aligned()
            md.undo()
            self.assertEqual(md.data.to_dict(), original)
