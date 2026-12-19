import io
import unittest
import urllib.error
from unittest.mock import patch
import zipfile

from src.datasets.remote_zip import HTTPRangeFile


class Reply(io.BytesIO):
    status = 206

    def __init__(self, data, start, end, total):
        super().__init__(data)
        self.headers = {"Content-Range": f"bytes {start}-{end}/{total}"}


class RangeTests(unittest.TestCase):
    def test_large_directory_read_is_assembled_from_validated_bounded_ranges(self):
        data = bytes(range(251)) * 1000
        spans = []
        def respond(request, timeout):
            start, end = map(int, request.get_header("Range").split("=")[1].split("-"))
            spans.append((start, end))
            return Reply(data[start:end+1], start, end, len(data))
        with patch("urllib.request.urlopen", side_effect=respond):
            source = HTTPRangeFile("https://example.invalid/a",len(data),max_range_bytes=65536)
            source.seek(15)
            self.assertEqual(source.read(210000),data[15:210015])
        self.assertEqual(source.tell(),210015)
        self.assertEqual(len(spans),4)
        self.assertTrue(all(end-start+1 <= 65536 for start,end in spans))

    def test_zip_crc_and_seek(self):
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("Participant_01/front/0001/00001.jpeg", b"sample" * 100)
        data = content.getvalue()

        def respond(request, timeout):
            start, end = map(int, request.get_header("Range").split("=")[1].split("-"))
            return Reply(data[start:end + 1], start, end, len(data))

        with patch("urllib.request.urlopen", side_effect=respond):
            source = HTTPRangeFile("https://example.invalid/archive", len(data))
            with zipfile.ZipFile(source) as archive:
                self.assertEqual(archive.read(archive.namelist()[0]), b"sample" * 100)
            source.seek(-2, 2)
            self.assertEqual(source.read(10), data[-2:])
            self.assertEqual(source.read(10), b"")

    def test_server_ignoring_range_is_rejected(self):
        reply = Reply(b"0123", 0, 3, 4)
        reply.status = 200
        with patch("urllib.request.urlopen", return_value=reply):
            with self.assertRaises(ValueError):
                HTTPRangeFile("https://example.invalid/archive", 4).read(2)

    def test_budget_prevents_download(self):
        with patch("urllib.request.urlopen") as request:
            with self.assertRaises(ValueError):
                HTTPRangeFile("https://example.invalid/archive", 100, max_bytes=20).read(1)
            request.assert_not_called()

    def test_transient_connection_is_retried_with_identical_byte_range(self):
        reply = Reply(b"0123", 0, 3, 4)
        with patch("urllib.request.urlopen", side_effect=[
            urllib.error.URLError("connection interrupted"), reply
        ]) as request, patch("src.datasets.remote_zip.time.sleep"):
            source = HTTPRangeFile("https://example.invalid/archive", 4, max_bytes=8)
            self.assertEqual(source.read(2), b"01")
            self.assertEqual(source.tell(), 2)
            self.assertEqual(source.transferred, 4)
            self.assertEqual(source.requested_bytes, 8)
            self.assertEqual(request.call_args_list[0].args[0].get_header("Range"),
                             request.call_args_list[1].args[0].get_header("Range"))

    def test_failed_attempts_consume_budget_and_do_not_advance_position(self):
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")) as request, \
                patch("src.datasets.remote_zip.time.sleep"):
            source = HTTPRangeFile("https://example.invalid/archive", 4, max_bytes=8)
            with self.assertRaisesRegex(ValueError, "budget"):
                source.read(2)
            self.assertEqual(request.call_count, 2)
            self.assertEqual(source.tell(), 0)
            self.assertEqual(source.transferred, 0)

    def test_retries_are_bounded_and_access_errors_fail_immediately(self):
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")) as request, \
                patch("src.datasets.remote_zip.time.sleep"):
            with self.assertRaises(urllib.error.URLError):
                HTTPRangeFile("https://example.invalid/archive", 4).read(1)
            self.assertEqual(request.call_count, 3)
        error = urllib.error.HTTPError("https://example.invalid/archive", 403, "Forbidden", {}, None)
        with patch("urllib.request.urlopen", side_effect=error) as request:
            with self.assertRaises(urllib.error.HTTPError):
                HTTPRangeFile("https://example.invalid/archive", 4).read(1)
            self.assertEqual(request.call_count, 1)


if __name__ == "__main__":
    unittest.main()
