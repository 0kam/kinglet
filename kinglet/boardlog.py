# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""Reader for the microSD log of the Kinglet XS microcontroller firmware (paper/mcu/firmware/bird_pdm).

The board stores every 5.12-s window as a fixed-size record holding the 1,280-byte int8 trunk feature;
`read` returns the features with their window numbers and times, ready for
`kinglet.embedding_from_feature(model, log["feature"], log["scale"], log["zero_point"])` or for the
species scores of a head pack (softmax of dequantised feature @ W.T + b, as `Kinglet.run`).

Card layout: one directory per boot, KLnnnn/, with chunks Fcccc.BIN (this format), Dcccc.CSV
(detections) and, in the audio build, Acccc.WAV (`read_wav`). A .BIN file is a 128-byte header followed by
fixed-size records. The layout below mirrors `bird_sdlog.h` (the firmware's single definition);
tests/test_boardlog.py checks that the two agree. Version 2 added the wall-clock time of each window,
which the board asks from a XIAO nRF52840 plugged into it; version-1 logs are still read.
"""

import re
import warnings
import zlib
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

HEADER_DTYPE = np.dtype([
    ("magic", "S4"), ("version", "<u2"), ("header_bytes", "<u2"), ("record_bytes", "<u2"),
    ("feature_len", "<u2"), ("session", "<u4"), ("chunk", "<u4"), ("feature_scale", "<f4"),
    ("feature_zero_point", "<i4"), ("rate_hz", "<u4"), ("window_samples", "<u4"),
    ("xfer_samples", "<u4"), ("golden_pass", "<u4"), ("model", "S40"), ("start_time", "S44"),
])
RECORD_DTYPE = np.dtype([
    ("magic", "S4"), ("window", "<u4"), ("unix_ms", "<u8"), ("first_xfer", "<u4"),
    ("feature", "i1", (1280,)), ("crc32", "<u4"),
])
VERSION = 2
RECORD_DTYPES = {  # by log version
    1: np.dtype([("magic", "S4"), ("window", "<u4"), ("first_xfer", "<u4"), ("feature", "i1", (1280,)),
                 ("crc32", "<u4"),]),
    2: RECORD_DTYPE,
}


def read_file(path: str | Path) -> tuple[dict, np.ndarray, dict]:
    """One .BIN file -> (header as a dict, valid records, counts of what was skipped).

    A truncated last record (power cut during a write) is dropped; records whose magic or CRC do not
    match are dropped and counted."""
    return _read_file(path)[:3]


def _read_file(path: str | Path) -> tuple[dict, np.ndarray, dict, np.ndarray]:
    raw = Path(path).read_bytes()
    if len(raw) < HEADER_DTYPE.itemsize:
        raise ValueError(f"{path}: {len(raw)} bytes, shorter than the {HEADER_DTYPE.itemsize}-byte header")
    h = np.frombuffer(raw, HEADER_DTYPE, count=1)[0]
    header = {k: h[k].item() for k in HEADER_DTYPE.names}
    for k in ("magic", "model", "start_time"):
        header[k] = header[k].decode("utf-8", "replace")  # numpy strips the NUL padding
    if header["magic"] != "KLGH" or header["version"] not in RECORD_DTYPES:
        raise ValueError(f"{path}: not a Kinglet board log of version {sorted(RECORD_DTYPES)} "
                         f"(magic {header['magic']!r}, version {header['version']})")
    dtype = RECORD_DTYPES[header["version"]]
    if (header["header_bytes"], header["record_bytes"]) != (HEADER_DTYPE.itemsize, dtype.itemsize):
        raise ValueError(f"{path}: layout {header['header_bytes']}/{header['record_bytes']} bytes, reader "
                         f"expects {HEADER_DTYPE.itemsize}/{dtype.itemsize}")
    body = raw[HEADER_DTYPE.itemsize:]
    n = len(body) // dtype.itemsize
    rec = np.frombuffer(body, dtype, count=n)
    crc_end = dtype.fields["crc32"][1]
    rows = memoryview(body)
    ok = np.array([rec["magic"][i] == b"KLGR" and
                   zlib.crc32(rows[i * dtype.itemsize : i * dtype.itemsize + crc_end])
                   == rec["crc32"][i] for i in range(n)], bool)
    skipped = {"bad_records": int(n - ok.sum()), "truncated_bytes": len(body) - n * dtype.itemsize}
    return header, rec[ok], skipped, np.flatnonzero(ok)


def parse_time(text: str) -> datetime:
    """ISO 8601 time as written in START.TXT; also accepts a trailing "Z" (Python 3.10) and a BOM."""
    text = text.strip().lstrip("\ufeff").strip()
    return datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text)


def chunk_files(session: str | Path) -> list[Path]:
    """The Fcccc.BIN files of a session directory in chunk order (any case, as a computer may show it)."""
    found = [(int(m[1]), f) for f in Path(session).iterdir() if (m := re.fullmatch(r"F(\d+)\.BIN", f.name, re.I))]
    return [f for _, f in sorted(found)]


def read(path: str | Path, start: datetime | str | None = None) -> dict:
    """A session directory (KLnnnn/, all its .BIN chunks in order) or one .BIN file -> dict with
    "window" (n,), "chunk" (n, file number), "slot" (n, zero-based physical record index in that file),
    "first_xfer" (n,), "offset_s" (n,; window start in seconds after the board started
    capturing), "time" (n, datetime64[ms] or None), "unix_ms" (n,; the clock reading stored with each
    window, 0 where there is none), "feature" (n, 1280) int8, "scale", "zero_point",
    "header" (of the first file with a header; None if there is none), "files" and "skipped" (summed
    counts, see `read_file`, plus "short_files": files shorter than the header, which the board leaves
    when the card fails or the power goes while a chunk is being opened; they hold no records).

    "time" is the start of each window. `start` is the wall-clock time of capture start (a datetime or
    ISO 8601 string). Without it the clock readings in the log are used, if any (UTC; `clock_times`),
    else the header's start_time (the first line of START.TXT on the card; a warning if it does not
    parse), else "time" is None. With a start time, "time" is in UTC when that carries a UTC offset,
    else in its own clock. The board has no clock of its own: "time" is only as good as the XIAO's
    clock or that start time."""
    p = Path(path)
    files = chunk_files(p) if p.is_dir() else [p]
    if not files:
        raise FileNotFoundError(f"no F*.BIN files in {p}")
    short = [f for f in files if f.stat().st_size < HEADER_DTYPE.itemsize]
    parts = [_read_file(f) for f in files if f not in short]
    skipped = {"bad_records": 0, "truncated_bytes": 0, "short_files": len(short)}
    if not parts:
        return {"window": np.zeros(0, np.uint32), "first_xfer": np.zeros(0, np.uint32),
                "chunk": np.zeros(0, np.uint32), "slot": np.zeros(0, np.intp),
                "offset_s": np.zeros(0), "time": None, "unix_ms": np.zeros(0, np.uint64),
                "feature": np.zeros((0, 1280), np.int8),
                "scale": None, "zero_point": None, "header": None, "files": files, "skipped": skipped}
    header = parts[0][0]
    for h, _, s, _ in parts:
        for k in ("version", "session", "feature_scale", "feature_zero_point", "rate_hz", "xfer_samples",
                  "model"):
            if h[k] != header[k]:
                raise ValueError(f"chunk {h['chunk']}: {k} {h[k]!r} differs from chunk {header['chunk']}: "
                                 f"{header[k]!r}")
        for k in ("bad_records", "truncated_bytes"):
            skipped[k] += s[k]
    rec = np.concatenate([r for _, r, _, _ in parts])
    offset = rec["first_xfer"].astype(np.float64) * header["xfer_samples"] / header["rate_hz"]
    unix_ms = rec["unix_ms"].copy() if "unix_ms" in rec.dtype.names else np.zeros(len(rec), np.uint64)
    time = None
    if start is None and unix_ms.any():
        time = clock_times(offset, unix_ms, header["window_samples"] / header["rate_hz"])
    elif start is None and header["start_time"]:
        try:
            start = parse_time(header["start_time"])
        except ValueError:
            warnings.warn(f"start_time {header['start_time']!r} in the log does not parse; time is None",
                          stacklevel=2)
    if isinstance(start, str):
        start = parse_time(start)
    if start is not None:
        t0 = np.datetime64(start.replace(tzinfo=None) - (start.utcoffset() or timedelta(0)), "ms")
        time = t0 + np.round(offset * 1000).astype("timedelta64[ms]")  # UTC
    return {
        "window": rec["window"].copy(), "first_xfer": rec["first_xfer"].copy(), "offset_s": offset,
        "chunk": np.concatenate([np.full(len(r), h["chunk"], np.uint32) for h, r, _, _ in parts]),
        "slot": np.concatenate([slots for _, _, _, slots in parts]),
        "time": time, "unix_ms": unix_ms, "feature": rec["feature"].copy(),
        "scale": header["feature_scale"],
        "zero_point": header["feature_zero_point"], "header": header, "files": files, "skipped": skipped,
    }


def clock_times(offset_s: np.ndarray, unix_ms: np.ndarray, window_s: float) -> np.ndarray:
    """Window start times (datetime64[ms], UTC) from the clock readings of a version-2 log.

    The board reads the clock when it takes the last piece of a window from its audio buffer, so a
    reading is the window's end; the start is one window length earlier. A window without a reading
    (`unix_ms` 0: the clock was not set yet) is placed from the last window before it that has one, or
    from the first one that has, by the board's own sample count (`offset_s`)."""
    known = np.flatnonzero(unix_ms)
    ref = known[np.maximum(np.searchsorted(known, np.arange(len(unix_ms)), side="right") - 1, 0)]
    start_ms = unix_ms[ref].astype(np.int64) - round(window_s * 1000)
    return (start_ms + np.round((offset_s - offset_s[ref]) * 1000).astype(np.int64)).astype("datetime64[ms]")


def read_wav(path: str | Path) -> tuple[int, np.ndarray]:
    """Acccc.WAV of the audio build -> (sample rate, int16 samples). The board writes the WAV sizes only
    when a chunk closes; after a power cut they read 0, so the data length is taken from the file size
    (44-byte header, whole samples). For each row returned by `read`, open its chunk's WAV and take
    samples [slot * window_samples, (slot + 1) * window_samples) using the row's physical slot."""
    raw = Path(path).read_bytes()
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:16] != b"WAVEfmt ":
        raise ValueError(f"{path}: not a board WAV file")
    rate = int(np.frombuffer(raw, "<u4", 1, 24)[0])
    n = (len(raw) - 44) // 2
    return rate, np.frombuffer(raw, "<i2", n, 44).copy()
