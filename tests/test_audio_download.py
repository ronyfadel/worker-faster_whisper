"""
python -m unittest tests/test_audio_download.py   (needs requests; serves files from a local HTTP server)

Replays the ways the public R2 domain failed workers on Nov 17-18 and Dec 2 2026: slow or failing answers,
streams cut off mid-file, and connections that crawl.
"""

import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from audio_download import AudioDownloadError, download_audio  # noqa: E402

BODY = bytes(range(256)) * 4096  # 1 MiB


class Script:
    """What the server does on each request, in order; the last step repeats."""

    def __init__(self, *steps, ranges=False):
        self.steps = list(steps)
        self.requests = []
        self.ranges = ranges  # say Accept-Ranges: bytes, as R2 does
        self.lock = threading.Lock()

    def next(self, headers):
        with self.lock:
            self.requests.append(dict(headers))
            return self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]


def make_handler(script):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            step = script.next(self.headers)
            start, stop = 0, len(BODY) - 1
            rng = self.headers.get("Range")
            if rng and step in ("ok", "cut", "crawl"):
                first, last = rng.split("=")[1].split("-")
                start, stop = int(first), int(last) if last else len(BODY) - 1
            if isinstance(step, int):
                self.send_response(step)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = BODY[start:stop + 1]
            self.send_response(206 if rng else 200)
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{stop}/{len(BODY)}")
            if script.ranges:
                self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if step == "crawl":
                # a connection that delivers a little, then next to nothing (Dec 2 2026: 0-150 kB/s)
                try:
                    self.wfile.write(body[:65536])
                    self.wfile.flush()
                    for i in range(40):
                        time.sleep(0.05)
                        self.wfile.write(body[65536 + i * 256:65536 + (i + 1) * 256])
                        self.wfile.flush()
                    self.connection.shutdown(2)
                except OSError:
                    pass  # the client dropped us, as it should
                return
            if step == "cut":
                # promise the whole file, send a third, hang up (a stalled R2 stream)
                self.wfile.write(body[: len(body) // 3])
                self.wfile.flush()
                self.connection.shutdown(2)
                return
            self.wfile.write(body)

    return Handler


class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def serve(self, script):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(script))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}/AB12.m4a"

    def download(self, url, **kwargs):
        self.sleeps = []
        return download_audio(url, directory=self.dir, sleep=self.sleeps.append, **kwargs)

    def test_plain_download(self):
        path = self.download(self.serve(Script("ok")))
        self.assertTrue(path.endswith(".m4a"))
        with open(path, "rb") as file:
            self.assertEqual(file.read(), BODY)

    def test_server_errors_are_retried_with_backoff(self):
        script = Script(503, 502, "ok")
        path = self.download(self.serve(script))
        with open(path, "rb") as file:
            self.assertEqual(file.read(), BODY)
        self.assertEqual(self.sleeps, [0.5, 1])
        self.assertEqual(len(script.requests), 3)

    def test_a_cut_off_stream_resumes_where_it_stopped(self):
        script = Script("cut", "cut", "ok")
        path = self.download(self.serve(script))
        with open(path, "rb") as file:
            self.assertEqual(file.read(), BODY)
        # the second and third requests ask only for what's missing
        self.assertNotIn("Range", script.requests[0])
        self.assertTrue(script.requests[1]["Range"].startswith("bytes="))
        self.assertNotEqual(script.requests[1]["Range"], "bytes=0-")

    FAST = dict(slow_after_sec=0.1, slow_window_sec=0.2, min_bytes_per_sec=100_000, chunk_bytes=1024)

    def test_a_crawling_connection_is_dropped_and_the_download_resumes_on_a_new_one(self):
        script = Script("crawl", "ok")
        report = {}
        path = self.download(self.serve(script), report=report, **self.FAST)
        with open(path, "rb") as file:
            self.assertEqual(file.read(), BODY)
        self.assertEqual(len(script.requests), 2)
        self.assertNotIn("Range", script.requests[0])
        self.assertTrue(script.requests[1]["Range"].startswith("bytes="))
        self.assertNotEqual(script.requests[1]["Range"], "bytes=0-")
        self.assertEqual(self.sleeps, [], "a slow connection is replaced at once, with no backoff")
        self.assertEqual((report["tries"], report["slow_drops"], report["bytes"]), (2, 1, len(BODY)))

    def test_when_every_connection_crawls_it_stops_dropping_them(self):
        script = Script("crawl")
        report = {}
        with self.assertRaises(AudioDownloadError):
            self.download(self.serve(script), max_slow_drops=2, max_tries=4, report=report, **self.FAST)
        # two dropped for being slow, then two left to run until the server hung up
        self.assertEqual(len(script.requests), 4)
        self.assertEqual(report["slow_drops"], 2)
        self.assertEqual(os.listdir(self.dir), [])

    def test_a_fast_download_is_never_dropped(self):
        script = Script("ok")
        report = {}
        self.download(self.serve(script), report=report, **self.FAST)
        self.assertEqual((report["tries"], report["slow_drops"]), (1, 0))

    def test_every_file_gets_ten_minutes(self):
        from audio_download import deadline_for
        self.assertEqual(deadline_for(None), 600)
        self.assertEqual(deadline_for(1_000_000), 600)
        self.assertEqual(deadline_for(500_000_000), 600)

    PARALLEL = dict(min_parallel_bytes=0, parts=8)

    def test_a_file_from_a_server_that_takes_ranges_comes_in_parallel_parts(self):
        script = Script("ok", ranges=True)
        report = {}
        path = self.download(self.serve(script), report=report, **self.PARALLEL)
        with open(path, "rb") as file:
            self.assertEqual(file.read(), BODY)
        self.assertEqual(report["parts"], 8)
        self.assertEqual(report["bytes"], len(BODY))
        # the first plain request, then one range request per part
        self.assertEqual(len(script.requests), 9)
        self.assertEqual(sorted(r["Range"] for r in script.requests[1:])[0], "bytes=0-131071")

    def test_parts_that_break_or_crawl_resume_and_the_file_is_whole(self):
        script = Script("ok", "cut", "crawl", "ok", "cut", "ok", ranges=True)
        report = {}
        path = self.download(self.serve(script), report=report, **self.PARALLEL,
                             slow_after_sec=0.1, slow_window_sec=0.2, min_part_bytes_per_sec=50_000, chunk_bytes=1024)
        with open(path, "rb") as file:
            self.assertEqual(file.read(), BODY)
        self.assertGreater(report["tries"], 9)

    def test_a_server_without_ranges_gets_one_connection(self):
        script = Script("ok")
        report = {}
        self.download(self.serve(script), report=report, **self.PARALLEL)
        self.assertEqual((report["parts"], len(script.requests)), (1, 1))

    def test_a_part_the_server_refuses_fails_the_download_and_cleans_up(self):
        script = Script("ok", 404, ranges=True)
        with self.assertRaises(AudioDownloadError):
            self.download(self.serve(script), **self.PARALLEL)
        self.assertEqual(os.listdir(self.dir), [])

    def test_missing_file_fails_at_once_with_a_clear_error(self):
        script = Script(404)
        with self.assertRaises(AudioDownloadError) as raised:
            self.download(self.serve(script))
        self.assertIn("Couldn't download the audio", str(raised.exception))
        self.assertIn("HTTP 404", str(raised.exception))
        self.assertEqual(len(script.requests), 1)
        self.assertEqual(os.listdir(self.dir), [])

    def test_gives_up_after_the_last_try_and_cleans_up(self):
        script = Script(503)
        with self.assertRaises(AudioDownloadError) as raised:
            self.download(self.serve(script), max_tries=3)
        self.assertIn("after 3 tries", str(raised.exception))
        self.assertEqual(len(script.requests), 3)
        self.assertEqual(os.listdir(self.dir), [])

    def test_nothing_listening(self):
        with self.assertRaises(AudioDownloadError) as raised:
            self.download("http://127.0.0.1:9/AB12.m4a", max_tries=2, connect_timeout=1)
        self.assertIn("after 2 tries", str(raised.exception))
        self.assertEqual(os.listdir(self.dir), [])


if __name__ == "__main__":
    unittest.main()
