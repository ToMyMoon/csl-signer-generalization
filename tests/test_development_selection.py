"""Check development sampling without reading or changing actual source data."""
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.inspect_public_data import processed_sample_root, select_sequences, selection_class_ids, main


class DevelopmentSelectionTests(unittest.TestCase):
    def test_explicit_ids_preserve_zeroes_and_only_select_front(self):
        sequences = ["Participant_01/front/0000", "Participant_01/front/0047",
                     "Participant_01/left/0047", "Participant_01/front/1931"]
        self.assertEqual(select_sequences(sequences, 0, ["1931", "0047"]),
                         ["Participant_01/front/0047", "Participant_01/front/1931"])

    def test_missing_front_is_not_replaced_by_left_view(self):
        with self.assertRaisesRegex(ValueError, "no front sequence"):
            select_sequences(["Participant_01/left/0047"], 0, ["0047"])

    def test_windows_sequence_paths_are_supported(self):
        sequence = r"Participant_01\front\0047"
        self.assertEqual(select_sequences([sequence], 0, ["0047"]), [sequence])

    def test_invalid_duplicate_and_conflicting_selection_are_rejected(self):
        for ids, count in [(["47"], 0), (["0047", "0047"], 0), (["0047"], 2)]:
            with self.subTest(ids=ids, count=count), self.assertRaises(ValueError):
                select_sequences(["Participant_01/front/0047"], count, ids)

    def test_existing_count_selection_is_preserved(self):
        self.assertEqual(select_sequences(["A/front/0002", "A/front/0000"], 1),
                         ["A/front/0000"])
        self.assertEqual(select_sequences(["A/left/0002"], 1), ["A/left/0002"])

    def test_new_source_copies_cannot_be_written_to_raw_or_outside_processed(self):
        with patch("scripts.inspect_public_data.ROOT", Path.cwd()):
            # Real paths are used for containment; no filesystem mutation occurs.
            self.assertTrue(processed_sample_root("data/processed/development/source_frames")
                            .is_relative_to(Path.cwd() / "data/processed"))
            for path in ("data/raw/new_samples", "../outside"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    processed_sample_root(path)

    def test_frozen_plan_cannot_download_another_participant(self):
        plan = {"schema_version":1,"download_file_ids":[1,2,3],"selected_class_ids":["0047"]}
        self.assertEqual(selection_class_ids(plan,[1],True,"data/processed/test"),["0047"])
        with self.assertRaisesRegex(ValueError,"outside"):
            selection_class_ids(plan,[4],True,"data/processed/test")

    def test_frozen_plan_requires_full_sequences_and_processed_destination(self):
        plan = {"schema_version":1,"download_file_ids":[1],"selected_class_ids":["0047"]}
        for full, destination in [(False,"data/processed/test"),(True,None)]:
            with self.subTest(full=full), self.assertRaises(ValueError):
                selection_class_ids(plan,[1],full,destination)

    def test_processed_only_import_never_creates_missing_raw_metadata(self):
        missing_root = Path.cwd()/"outputs/missing_metadata_guard_test"
        self.assertFalse(missing_root.exists())
        with patch("scripts.inspect_public_data.ROOT",missing_root), \
                patch("sys.argv",["inspect_public_data.py","--file-id","1","--sample-root",
                                  "data/processed/test/source_frames","--audit-dir","data/processed/test"]), \
                patch("scripts.inspect_public_data.fetch_small") as fetch:
            with self.assertRaises(FileNotFoundError):
                main()
            fetch.assert_not_called()
            self.assertFalse(missing_root.exists())


if __name__ == "__main__":
    unittest.main()
