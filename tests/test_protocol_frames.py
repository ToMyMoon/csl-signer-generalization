import csv
import hashlib
from pathlib import Path
import tempfile
import unittest
import zlib

from PIL import Image
from scripts.finalize_protocol_frames import publish_json, verify_archive


class ProtocolFrameTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / "source"
        self.source.mkdir()
        self.sequence = "Participant_01/front/0007"
        self.inventory = self.root / "members.csv"
        self.rows = []
        with self.inventory.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["member", "size", "crc32"])
            for frame in range(2):
                path = self.source / f"{frame}.png"
                Image.new("RGB", (256, 256), (frame * 80, 10, 0)).save(path)
                data = path.read_bytes()
                crc = f"{zlib.crc32(data):08x}"
                member = f"{self.sequence}/{frame + 1:05d}.png"
                writer.writerow([member, len(data), crc])
                self.rows.append(dict(sequence=self.sequence, file_id=123, member=member,
                                      path=str(path.relative_to(self.root)), frame_index=frame,
                                      sequence_frames=2, crc32=crc, sha256=hashlib.sha256(data).hexdigest()))

    def verify(self, rows):
        return verify_archive(rows, self.inventory, "Participant_01", 123,
                              {self.sequence: 2}, self.root, self.source)

    def test_complete_sequence_in_reversed_manifest_order(self):
        self.assertEqual(self.verify(list(reversed(self.rows))),
                         sum(p.stat().st_size for p in self.source.iterdir()))

    def test_corrupt_or_partial_sequence_and_wrong_source_identity(self):
        wrong_number = self.sequence + "/00012.png"
        invalid_sets = [self.rows[:1], self.rows + self.rows[:1],
                        [dict(self.rows[0], member=wrong_number), self.rows[1]],
                        [dict(self.rows[0], file_id=456), self.rows[1]],
                        [dict(self.rows[0], path="../escape.png"), self.rows[1]],
                        [dict(self.rows[0], sha256="0" * 64), self.rows[1]],
                        [dict(self.rows[0], crc32="00000000"), self.rows[1]]]
        for rows in invalid_sets:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.verify(rows)

    def test_conflicting_republish_keeps_original(self):
        target = self.root / "new" / "frames.json"
        publish_json(target, self.rows)
        original = target.read_bytes()
        publish_json(target, self.rows)
        with self.assertRaises(FileExistsError):
            publish_json(target, self.rows[:1])
        self.assertEqual(target.read_bytes(), original)
