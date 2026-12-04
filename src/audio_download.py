"""
Download a job's audio without waiting on a bad connection.

The worker fetched the upload with one plain request: a connection that broke failed the job, and one that only
crawled held the GPU until it broke (Dec 2 2026: 20 minutes for 2 of 16 MB). That evening Cloudflare had network
trouble and the public R2 domain served some connections at 0-150 kB/s while a fresh connection to the same file,
seconds later, ran at 1 MB/s or more. In two hours 10 long recordings failed on Ultra (requests
ChunkedEncodingError, IncompleteRead), and the Whisper and ivrit workers, whose downloader waits 60 s between
bytes, ran into their 10-minute limit on files that trickled.

This downloader:
- resumes where it stopped (HTTP Range) on a new connection when one breaks, stalls for READ_TIMEOUT_SEC, or is slow:
  under MIN_BYTES_PER_SEC over SLOW_WINDOW_SEC, once the connection is SLOW_AFTER_SEC old;
- stops dropping slow connections after MAX_SLOW_DROPS in a row that each brought under USEFUL_BYTES, and takes what
  it gets: when every connection is slow, reconnecting only adds delay;
- retries connection errors, timeouts, 408, 429 and 5xx, backing off 0.5 to 4 s;
- checks the size against Content-Length so a truncated file never reaches the decoder;
- gives up with a clear AudioDownloadError after deadline_for(size) seconds or MAX_TRIES connections.

Dec 4 2026: the slowness is per file on Cloudflare's side. Read from elsewhere at the same time, some uploads came at
14-36 MB/s and others at 44-713 kB/s; a file got faster once it had been read, and the worker is the first reader.
With a 2-minute floor, 6 Ultra jobs gave up in 40 minutes on files that would have finished in 3-10. So:
- the time limit is 10 minutes for every file (Dec 4 12:38 and 13:17: two Ultra jobs gave up at a size-based limit of
  5.6 and 8.5 minutes, one with 94% of the file in; a worker waiting 10 minutes costs about 4 cents);
- a file of MIN_PARALLEL_BYTES or more, from a server that takes ranges, is fetched as PARTS ranges at once, each
  resuming and replacing slow connections on its own: on slow files 8 ranges came 4-5x faster than one connection.
"""

import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import requests

CONNECT_TIMEOUT_SEC = 10
READ_TIMEOUT_SEC = 10
SLOW_AFTER_SEC = 4
SLOW_WINDOW_SEC = 5
MIN_BYTES_PER_SEC = 150_000
MAX_SLOW_DROPS = 6
USEFUL_BYTES = 1_000_000
MAX_TRIES = 40
BACKOFF_SEC = (0.5, 1, 2, 4)
CHUNK_BYTES = 16 * 1024  # the speed is checked as each chunk arrives: at 5 kB/s that is every 3 s
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
HEADERS = {"User-Agent": "vidcap-transcription-worker"}
PARTS = 8
MIN_PARALLEL_BYTES = 4_000_000
# a part's connection counts as slow under this (the whole download still gets PARTS of them)
MIN_PART_BYTES_PER_SEC = 40_000


class AudioDownloadError(Exception):
    """The audio couldn't be downloaded; the message says why."""


class _Retry(Exception):
    pass


class _Slow(Exception):
    pass


class _GoParallel(Exception):
    pass


DEADLINE_SEC = 600


def deadline_for(size):
    """Seconds the whole download may take, whatever the size."""
    return DEADLINE_SEC


def _extension(url):
    return os.path.splitext(urlparse(url).path)[1][:10]


def _content_length(response, already):
    """Total size of the file, from Content-Range on a resumed request, else Content-Length."""
    content_range = response.headers.get("Content-Range", "")
    if "/" in content_range:
        total = content_range.rsplit("/", 1)[1]
        return int(total) if total.isdigit() else None
    length = response.headers.get("Content-Length")
    if length and length.isdigit():
        return int(length) + already
    return None


def download_audio(url, directory=None, session=None, sleep=time.sleep, clock=time.monotonic,
                   connect_timeout=CONNECT_TIMEOUT_SEC, read_timeout=READ_TIMEOUT_SEC, max_tries=MAX_TRIES,
                   deadline_sec=None, min_bytes_per_sec=MIN_BYTES_PER_SEC, slow_after_sec=SLOW_AFTER_SEC,
                   slow_window_sec=SLOW_WINDOW_SEC, max_slow_drops=MAX_SLOW_DROPS, chunk_bytes=CHUNK_BYTES, useful_bytes=USEFUL_BYTES, parts=PARTS,
                   min_parallel_bytes=MIN_PARALLEL_BYTES, min_part_bytes_per_sec=MIN_PART_BYTES_PER_SEC, report=None):
    """
    Download `url` to a new file in `directory` (a temp dir by default) and return its path.
    Raises AudioDownloadError when it can't. `report`, a dict, gets the counts: tries, slow_drops, bytes, seconds, parts.
    """
    session = session or requests.Session()
    fd, path = tempfile.mkstemp(suffix=_extension(url), prefix="audio-", dir=directory)
    os.close(fd)
    started = clock()
    written = 0
    total = None
    last_error = None
    errors = 0
    slow_drops = 0       # slow connections dropped in a row that brought little
    connection_bytes = 0
    all_slow_drops = 0
    tries = 0

    def limit():
        return deadline_sec if deadline_sec is not None else deadline_for(total)

    def done(result, used_parts=1):
        if report is not None:
            report.update({"tries": tries, "slow_drops": all_slow_drops, "bytes": written, "seconds": round(clock() - started, 2),
                           "parts": used_parts})
        return result

    while tries < max_tries:
        tries += 1
        headers = dict(HEADERS)
        if written:
            headers["Range"] = f"bytes={written}-"
        try:
            with session.get(url, stream=True, timeout=(connect_timeout, read_timeout), headers=headers) as response:
                if response.status_code in RETRYABLE_STATUS:
                    raise _Retry(f"HTTP {response.status_code}")
                if response.status_code == 416 and total is not None and written >= total:
                    break  # asked for bytes past the end: we already have the whole file
                if response.status_code >= 400:
                    raise AudioDownloadError(f"Couldn't download the audio from {url}: HTTP {response.status_code}")
                resumed = written and response.status_code == 206
                if written and not resumed:
                    written = 0  # the server ignored the Range header: start over
                total = _content_length(response, written) or total
                if tries == 1 and not written and parts > 1 and total and total >= min_parallel_bytes \
                        and response.headers.get("Accept-Ranges", "").lower() == "bytes":
                    raise _GoParallel()
                connected = window_start = clock()
                window_bytes = connection_start = written
                watch_speed = slow_drops < max_slow_drops
                with open(path, "ab" if resumed else "wb") as file:
                    for chunk in response.iter_content(chunk_size=chunk_bytes):
                        if chunk:
                            file.write(chunk)
                            written += len(chunk)
                        now = clock()
                        if now - started > limit():
                            raise AudioDownloadError(
                                f"Couldn't download the audio from {url} within {round(limit())} s ({written} bytes so far)")
                        if now - window_start >= slow_window_sec:
                            rate = (written - window_bytes) / (now - window_start)
                            if rate < min_bytes_per_sec and watch_speed and now - connected >= slow_after_sec \
                                    and (total is None or written < total):
                                connection_bytes = written - connection_start
                                raise _Slow(f"{round(rate / 1000)} kB/s")
                            window_start, window_bytes = now, written
            if total is not None and written < total:
                raise _Retry(f"connection closed at {written} of {total} bytes")
            if written == 0:
                raise _Retry("empty response")
            return done(path)
        except _GoParallel:
            counts = {"tries": 1, "slow_drops": 0, "bytes": 0}
            try:
                _download_parts(url, path, total, parts, started, limit(), session, sleep, clock, connect_timeout,
                                read_timeout, max_tries, min_part_bytes_per_sec, slow_after_sec, slow_window_sec,
                                max_slow_drops, chunk_bytes, useful_bytes, counts)
            except AudioDownloadError:
                tries, all_slow_drops, written = counts["tries"], counts["slow_drops"], counts["bytes"]
                _remove(path)
                done(None, parts)
                raise
            tries, all_slow_drops, written = counts["tries"], counts["slow_drops"], counts["bytes"]
            return done(path, parts)
        except AudioDownloadError:
            _remove(path)
            done(None)
            raise
        except _Slow as error:
            # a new connection, where it stopped, at once
            last_error = error
            slow_drops = 1 if connection_bytes >= useful_bytes else slow_drops + 1
            all_slow_drops += 1
            print(f"audio download: connection {tries} slow ({error}), {written} bytes kept, reconnecting", flush=True)
        except (requests.RequestException, _Retry) as error:
            last_error = error
            print(f"audio download: connection {tries} failed ({written} bytes kept): {error}", flush=True)
            if clock() - started > limit():
                break
            sleep(BACKOFF_SEC[min(errors, len(BACKOFF_SEC) - 1)])
            errors += 1

    if total is not None and written >= total and written > 0:
        return done(path)
    _remove(path)
    done(None)
    raise AudioDownloadError(f"Couldn't download the audio from {url} after {tries} tries: {last_error}")


def _download_parts(url, path, total, parts, started, limit, session, sleep, clock, connect_timeout, read_timeout,
                    max_tries, min_rate, slow_after_sec, slow_window_sec, max_slow_drops, chunk_bytes, useful_bytes,
                    counts):
    """Fetches `total` bytes of `url` into `path` as `parts` ranges at once; the first part to fail stops the others."""
    with open(path, "wb") as file:
        file.truncate(total)
    lock = threading.Lock()
    stop = threading.Event()
    bounds = [(k * total // parts, (k + 1) * total // parts - 1) for k in range(parts)]
    bounds = [(a, b) for a, b in bounds if a <= b]

    def count(key, n=1):
        with lock:
            counts[key] += n

    def part(start, end):
        session_ = session if session is not None else requests.Session()
        pos, errors, slow_drops, tries, last_error = start, 0, 0, 0, None
        fd = os.open(path, os.O_WRONLY)
        try:
            while pos <= end:
                if stop.is_set():
                    return
                if clock() - started > limit:
                    raise AudioDownloadError(f"Couldn't download the audio from {url} within {round(limit)} s "
                                             f"({counts['bytes']} bytes so far, {len(bounds)} parts)")
                if tries >= max_tries:
                    raise AudioDownloadError(f"Couldn't download the audio from {url} after {tries} tries on one part: {last_error}")
                tries += 1
                count("tries")
                connection_start = pos
                try:
                    headers = {**HEADERS, "Range": f"bytes={pos}-{end}"}
                    with session_.get(url, stream=True, timeout=(connect_timeout, read_timeout), headers=headers) as response:
                        if response.status_code in RETRYABLE_STATUS:
                            raise _Retry(f"HTTP {response.status_code}")
                        if response.status_code != 206:
                            raise AudioDownloadError(f"Couldn't download the audio from {url}: HTTP {response.status_code} to a range request")
                        connected = window_start = clock()
                        window_bytes = pos
                        watch_speed = slow_drops < max_slow_drops
                        for chunk in response.iter_content(chunk_size=chunk_bytes):
                            if stop.is_set():
                                return
                            if chunk:
                                piece = chunk[:end - pos + 1]
                                os.pwrite(fd, piece, pos)
                                pos += len(piece)
                                count("bytes", len(piece))
                            if pos > end:
                                break
                            now = clock()
                            if now - started > limit:
                                raise AudioDownloadError(f"Couldn't download the audio from {url} within {round(limit)} s "
                                                         f"({counts['bytes']} bytes so far, {len(bounds)} parts)")
                            if now - window_start >= slow_window_sec:
                                rate = (pos - window_bytes) / (now - window_start)
                                if rate < min_rate and watch_speed and now - connected >= slow_after_sec:
                                    raise _Slow(f"{round(rate / 1000)} kB/s")
                                window_start, window_bytes = now, pos
                    if pos <= end:
                        raise _Retry(f"connection closed at {pos} of {end + 1}")
                except _Slow as error:
                    last_error = error
                    slow_drops = 1 if pos - connection_start >= useful_bytes else slow_drops + 1
                    count("slow_drops")
                except (requests.RequestException, _Retry) as error:
                    last_error = error
                    sleep(BACKOFF_SEC[min(errors, len(BACKOFF_SEC) - 1)])
                    errors += 1
        except BaseException:
            stop.set()
            raise
        finally:
            os.close(fd)

    with ThreadPoolExecutor(len(bounds)) as pool:
        futures = [pool.submit(part, a, b) for a, b in bounds]
        errors = [f.exception() for f in futures]
    for error in errors:
        if isinstance(error, AudioDownloadError):
            raise error
    for error in errors:
        if error is not None:
            raise AudioDownloadError(f"Couldn't download the audio from {url}: {error}")
    if counts["bytes"] < total:
        raise AudioDownloadError(f"Couldn't download the audio from {url}: {counts['bytes']} of {total} bytes")


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass
