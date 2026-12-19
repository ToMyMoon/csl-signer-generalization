import unittest

from scripts.plan_development_batch import audit_inventory, select_classes


def image_row(member):
    return {"member":member,"size":"10","compressed_size":"8","crc32":"00000000"}


class CatalogTests(unittest.TestCase):
    def test_views_and_zero_padded_labels_remain_separate(self):
        rows = [image_row("Participant_04/front/0007/00001.jpg"),
                image_row("Participant_04/front/0007/00002.jpg"),
                image_row("Participant_04/left/0007/00001.jpg")]
        summary, sequences, available = audit_inventory(rows,"Participant_04",{"0007":"word"},["front","left"])
        self.assertEqual(summary["images_listed"],3)
        self.assertEqual(available["front"],{"0007"})
        self.assertEqual(len(sequences),2)
        self.assertFalse(summary["image_payloads_decoded"])

    def test_gaps_and_duplicate_members_are_not_eligible(self):
        rows = [image_row("Participant_04/front/0007/00001.jpg"),
                image_row("Participant_04/front/0007/00003.jpg"),
                image_row("Participant_04/front/0008/00001.jpg"),
                image_row("Participant_04/front/0008/00001.jpg")]
        summary, _, available = audit_inventory(rows,"Participant_04",{"0007":"a","0008":"b"},["front","left"])
        self.assertEqual(available["front"],set())
        self.assertEqual(len(summary["invalid_sequences"]),2)
        self.assertEqual(summary["duplicate_image_members"],1)

    def test_wrong_signer_view_or_unknown_label_is_rejected(self):
        for member in ["Participant_05/front/0007/1.jpg", "Participant_04/right/0007/1.jpg",
                       "Participant_04/front/9999/1.jpg"]:
            with self.subTest(member=member), self.assertRaises(ValueError):
                audit_inventory([image_row(member)],"Participant_04",{"0007":"word"},["front","left"])

    def test_selection_is_reproducible_and_excludes_existing_classes(self):
        ids = {"0001","0002","0003","0004"}
        counts = {("A",c):2 for c in ids}
        a = select_classes(ids,{"0001"},counts,["A"],20261111,2,100)
        b = select_classes(reversed(sorted(ids)),{"0001"},counts,["A"],20261111,2,100)
        self.assertEqual(a,b)
        self.assertEqual(len(a[0]),2)
        self.assertNotIn("0001",a[0])

    def test_frame_budget_stops_prefix_without_skipping_costly_class(self):
        ids = {"0001","0002","0003"}
        counts = {("A",c):1 for c in ids}
        ranked = select_classes(ids,set(),counts,["A"],5,3,100)[3]
        counts[("A",ranked[1])] = 100
        selected, frames, reason, _ = select_classes(ids,set(),counts,["A"],5,3,2)
        self.assertEqual(selected,[ranked[0]])
        self.assertEqual(frames,1)
        self.assertEqual(reason,"frame_limit_prefix_stop")


if __name__ == "__main__":
    unittest.main()
