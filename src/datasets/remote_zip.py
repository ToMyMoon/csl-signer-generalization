"""Read public ZIP members with validated HTTP byte ranges; never extract paths."""

import io
from bisect import bisect_left
import re
import time
import urllib.error
import urllib.request


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, size, max_bytes=96 * 1024 * 1024, max_range_bytes=None):
        self.url = url
        self.size = size
        self.position = 0
        self.transferred = 0
        # Failed requests can still consume traffic; reserve every requested range.
        self.requested_bytes = 0
        self.max_bytes = max_bytes
        self.max_range_bytes = max_range_bytes
        if max_range_bytes is not None and max_range_bytes < 65536:
            raise ValueError("Range limit must accommodate the cache window")
        self.cache = []
        self.cache_offsets = []
        self.request_count = 0
        self.retry_count = 0
        self.failed_attempts = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if whence not in (0, 1, 2) or position < 0:
            raise ValueError("Invalid seek")
        self.position = position
        return position

    def read(self, size=-1):
        start = self.position
        end = self.size if size < 0 else min(self.size, start + size)
        if end <= start:
            return b""
        if self.max_range_bytes and end - start > self.max_range_bytes:
            chunks = []
            while self.position < end:
                chunks.append(self.read(min(self.max_range_bytes, end - self.position)))
            return b"".join(chunks)
        if self.max_range_bytes:
            index = bisect_left(self.cache_offsets, start)
            for offset, data in self.cache[max(0,index-1):index+1]:
                if offset <= start < offset + len(data):
                    covered_end = min(end, offset + len(data))
                    self.position = covered_end
                    covered = data[start - offset:covered_end - offset]
                    return covered if covered_end == end else covered + self.read(end - covered_end)
        else:
            for offset, data in self.cache:
                if offset <= start and end <= offset + len(data):
                    self.position = end
                    return data[start - offset:end - offset]
        # Cache a small window to avoid separate requests for ZIP local headers.
        fetch_end = (min(end, self.cache_offsets[index]) if index < len(self.cache_offsets) else end) if self.max_range_bytes else min(self.size, max(end, start + 65536))
        expected = fetch_end - start
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{fetch_end - 1}", "Accept-Encoding": "identity"}
        )
        for attempt in range(3):
            if self.requested_bytes + expected > self.max_bytes:
                raise ValueError("Remote ZIP transfer budget exceeded")
            self.requested_bytes += expected
            self.request_count += 1
            self.retry_count += int(attempt > 0)
            try:
                with urllib.request.urlopen(request, timeout=45) as response:
                    content_range = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if response.status != 206 or not match or tuple(map(int, match.groups())) != (
                        start, fetch_end - 1, self.size
                    ):
                        raise ValueError(f"Server did not honor requested range: {content_range}")
                    data = response.read(expected + 1)
                    if len(data) != expected:
                        raise ValueError(f"Incomplete or oversized range response: expected {expected}, got {len(data)}")
                break
            except urllib.error.HTTPError:
                # Access errors are not retried or worked around.
                self.failed_attempts += 1
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                self.failed_attempts += 1
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))
            except ValueError:
                self.failed_attempts += 1
                raise
        self.transferred += len(data)
        if self.max_range_bytes:
            self.cache_offsets.insert(index,start)
            self.cache.insert(index,(start,data))
            self.position = fetch_end
            return data if fetch_end == end else data + self.read(end - fetch_end)
        self.cache.append((start, data))
        self.position = end
        return data[:end - start]
