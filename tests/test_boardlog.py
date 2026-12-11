# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""Offline test of kinglet.boardlog, the reader of the microcontroller's microSD log: a synthetic session
written byte by byte (struct module) is read back, including a truncated last record and a corrupted one;
the reader's layout is checked against the firmware header bird_sdlog.h, and, if a C compiler is present,
against records written by C code that includes that header (struct offsets and the firmware's CRC).
Run: python -m unittest discover tests"""

import re
import shutil
import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from kinglet import boardlog

FIRMWARE_H = Path(__file__).resolve().parents[1] / "paper/mcu/firmware/bird_pdm/bird_sdlog.h"
RATE, XFER, SCALE, ZP = 31250, 6400, 0.0027061118744313717, -128


def header_bytes(chunk: int, start_time: bytes = b"2026-12-05T06:00:00+09:00") -> bytes:
    return struct.pack("<4sHHHHIIfiIIII40s44s", b"KLGH", 1, 128, 1296, 1280, 7, chunk, SCALE, ZP, RATE,
                       160000, XFER, 1, b"kinglet-xs_pub-jp-int8", start_time)


def record_bytes(window: int, first_xfer: int, feature: np.ndarray) -> bytes:
    body = struct.pack("<4sII", b"KLGR", window, first_xfer) + feature.astype(np.int8).tobytes()
    return body + struct.pack("<I", zlib.crc32(body))


class ReadBackTest(unittest.TestCase):
    def test_session_with_two_chunks_truncation_and_corruption(self):
        rng = np.random.default_rng(0)
        feats = rng.integers(-128, 128, (6, 1280))
        xfers = [12, 37, 62, 112, 137, 162]  # window 3 is missing: an overrun dropped it
        with tempfile.TemporaryDirectory() as d:
            s = Path(d) / "KL0007"
            s.mkdir()
            recs = [record_bytes(w, x, f) for w, x, f in zip([0, 1, 2, 4, 5, 6], xfers, feats)]
            bad = bytearray(recs[1])
            bad[100] ^= 0xFF  # a flipped byte: CRC mismatch
            (s / "F0000.BIN").write_bytes(header_bytes(0) + recs[0] + bytes(bad) + recs[2])
            # power cut while writing the record after window 6: 500 of its 1,296 bytes reached the card
            (s / "F0001.BIN").write_bytes(header_bytes(1) + recs[3] + recs[4] + recs[5] + recs[5][:500])

            log = boardlog.read(s)
            keep = [0, 2, 3, 4, 5]
            np.testing.assert_array_equal(log["window"], [0, 2, 4, 5, 6])
            np.testing.assert_array_equal(log["slot"], [0, 2, 0, 1, 2])
            np.testing.assert_array_equal(log["chunk"], [0, 0, 1, 1, 1])
            np.testing.assert_array_equal(log["first_xfer"], [xfers[i] for i in keep])
            np.testing.assert_array_equal(log["feature"], feats[keep])
            self.assertEqual(log["feature"].dtype, np.int8)
            np.testing.assert_allclose(log["offset_s"], np.array([xfers[i] for i in keep]) * XFER / RATE)
            self.assertEqual(log["skipped"], {"bad_records": 1, "truncated_bytes": 500, "short_files": 0})
            self.assertAlmostEqual(log["scale"], SCALE, places=9)
            self.assertEqual((log["zero_point"], log["header"]["model"]), (ZP, "kinglet-xs_pub-jp-int8"))
            # START.TXT time 06:00 JST = 21:00 UTC the day before; window 0 starts 12 x 0.2048 s later
            self.assertEqual(log["time"][0], np.datetime64("2026-12-04T21:00:02.458"))

            # a start time given by the host overrides the card's; a naive time stays in its own clock
            log = boardlog.read(s / "F0001.BIN", start="2026-12-05T05:00:00")
            self.assertEqual(log["time"][0], np.datetime64("2026-12-05T05:00:22.938"))

            # header-only file (power cut right after the chunk was opened) is a valid empty chunk
            (s / "F0002.BIN").write_bytes(header_bytes(2))
            self.assertEqual(len(boardlog.read(s)["window"]), 5)

            # files the board leaves when the card fails while a chunk is opened: a short header (card
            # full) and an empty last chunk (CSV open failed); skipped and counted, never fatal
            (s / "F0003.BIN").write_bytes(header_bytes(3, b"")[:100])
            (s / "F0004.BIN").write_bytes(b"")
            log = boardlog.read(s)
            self.assertEqual(len(log["window"]), 5)
            self.assertEqual(log["skipped"], {"bad_records": 1, "truncated_bytes": 500, "short_files": 2})
            empty = boardlog.read(s / "F0004.BIN")
            self.assertEqual((empty["feature"].shape, empty["header"]), ((0, 1280), None))
            self.assertEqual((empty["chunk"].shape, empty["slot"].shape), ((0,), (0,)))

    def test_chunk_order_is_numeric_and_case_insensitive(self):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as d:
            s = Path(d)
            for chunk, name in ((10000, "F10000.BIN"), (2, "f0002.bin"), (9999, "F9999.BIN")):
                feature = rng.integers(-128, 128, 1280)
                (s / name).write_bytes(header_bytes(chunk) + record_bytes(chunk, chunk, feature))
            log = boardlog.read(s)
            np.testing.assert_array_equal(log["window"], [2, 9999, 10000])
            np.testing.assert_array_equal(log["chunk"], [2, 9999, 10000])

    def test_start_time_forms(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "F0000.BIN"
            for text in (b"2026-12-04T21:00:00Z", "\ufeff2026-12-05T06:00:00+09:00 ".encode()):
                f.write_bytes(header_bytes(0, text) + record_bytes(0, 0, np.zeros(1280)))
                self.assertEqual(boardlog.read(f)["time"][0], np.datetime64("2026-12-04T21:00:00.000"))
            f.write_bytes(header_bytes(0, b"5 Dec 6am") + record_bytes(0, 0, np.zeros(1280)))
            with self.assertWarns(UserWarning):
                self.assertIsNone(boardlog.read(f)["time"])

    def test_version_1_log_has_no_clock_readings(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "F0000.BIN"
            f.write_bytes(header_bytes(0, b"") + record_bytes(0, 0, np.zeros(1280)))
            log = boardlog.read(f)
            np.testing.assert_array_equal(log["unix_ms"], [0])
            self.assertIsNone(log["time"])

    def test_wav_length_from_file_size(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "A0000.WAV"
            pcm = np.arange(-5, 7, dtype="<i2")
            # header as the board leaves it after a power cut: sizes still 0
            f.write_bytes(struct.pack("<4sI8sIHHIIHH4sI", b"RIFF", 36, b"WAVEfmt ", 16, 1, 1, 31250, 62500, 2,
                                      16, b"data", 0) + pcm.tobytes() + b"\x01")  # and half a sample
            rate, x = boardlog.read_wav(f)
            self.assertEqual(rate, 31250)
            np.testing.assert_array_equal(x, pcm)


C_TYPES = {"char": "S", "int8_t": "i1", "uint16_t": "<u2", "int32_t": "<i4", "uint32_t": "<u4", "uint64_t": "<u8",
           "float": "<f4"}


def parse_firmware_header(text: str) -> tuple[dict, dict]:
    """bird_sdlog.h -> ({struct name: numpy dtype}, {struct name: size asserted in the header})."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    defines = dict(re.findall(r"#define\s+(\w+)\s+(\d+)\b", text))
    dtypes = {}
    for body, name in re.findall(r"typedef struct\s*\{(.*?)\}\s*(\w+)\s*;", text, flags=re.S):
        fields = []
        for ctype, decl in re.findall(r"(\w+)\s+([^;]+);", body):
            for item in decl.split(","):
                m = re.fullmatch(r"\s*(\w+)\s*(?:\[\s*(\w+)\s*\])?\s*", item)
                n = int(defines.get(m[2], m[2])) if m[2] else None
                t = C_TYPES[ctype]
                fields.append((m[1], f"S{n}") if t == "S" else (m[1], t, (n,)) if n else (m[1], t))
        dtypes[name] = np.dtype(fields)
    sizes = {k: int(v) for k, v in re.findall(r"_Static_assert\(sizeof\((\w+)\)\s*==\s*(\d+)", text)}
    return dtypes, sizes


@unittest.skipUnless(FIRMWARE_H.exists(), "firmware sources not in this checkout")
class FirmwareAgreementTest(unittest.TestCase):
    def test_reader_layout_matches_bird_sdlog_h(self):
        dtypes, sizes = parse_firmware_header(FIRMWARE_H.read_text())
        for c_name, ours in (("bird_log_header_t", boardlog.HEADER_DTYPE),
                             ("bird_log_record_t", boardlog.RECORD_DTYPE)):
            self.assertEqual(dtypes[c_name], ours, c_name)  # same names, types, offsets
            self.assertEqual(sizes[c_name], ours.itemsize, c_name)
        self.assertIn(f"#define BIRD_LOG_VERSION {boardlog.VERSION}\n", FIRMWARE_H.read_text())

    @unittest.skipUnless(shutil.which("cc"), "no C compiler")
    def test_records_written_by_c_code_read_back(self):
        src = r"""
#include <stdio.h>
#include <string.h>
#include "bird_sdlog.h"
int main(int argc, char **argv) {
    bird_log_header_t h; bird_log_record_t r;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, "KLGH", 4); h.version = BIRD_LOG_VERSION;
    h.header_bytes = sizeof h; h.record_bytes = sizeof r; h.feature_len = BIRD_LOG_FEATURE_LEN;
    h.session = 3; h.feature_scale = 0.5f; h.feature_zero_point = -128;
    h.rate_hz = 31250; h.window_samples = 160000; h.xfer_samples = 6400; h.golden_pass = 1;
    strcpy(h.model, "m");
    FILE *f = fopen(argv[1], "wb");
    fwrite(&h, sizeof h, 1, f);
    for (unsigned w = 0; w < 3; w++) {
        memcpy(r.magic, "KLGR", 4); r.window = w; r.first_xfer = 100 + 25 * w;
        r.unix_ms = w ? 1765432100000ULL + 5120 * w : 0; /* clock set during window 1 */
        for (int i = 0; i < BIRD_LOG_FEATURE_LEN; i++) r.feature[i] = (signed char)(i * 7 + w);
        r.crc32 = bird_crc32(&r, offsetof(bird_log_record_t, crc32));
        fwrite(&r, sizeof r, 1, f);
    }
    return fclose(f) != 0;
}
"""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "w.c").write_text(src)
            subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-include", "stddef.h", "-I",
                            str(FIRMWARE_H.parent), str(d / "w.c"), "-o", str(d / "w")], check=True)
            subprocess.run([str(d / "w"), str(d / "F0000.BIN")], check=True)
            log = boardlog.read(d / "F0000.BIN")
        self.assertEqual(log["skipped"], {"bad_records": 0, "truncated_bytes": 0, "short_files": 0})
        np.testing.assert_array_equal(log["window"], [0, 1, 2])
        np.testing.assert_array_equal(log["first_xfer"], [100, 125, 150])
        np.testing.assert_array_equal(log["unix_ms"], [0, 1765432105120, 1765432110240])
        # a reading is the window's end; window 0 (no reading) is placed 25 transfers before window 1
        np.testing.assert_array_equal(log["time"].astype(np.int64), 1765432100000 + 5120 * np.arange(-1, 2))
        expect = ((np.arange(1280)[None] * 7 + np.arange(3)[:, None]) & 0xFF).astype(np.uint8).view(np.int8)
        np.testing.assert_array_equal(log["feature"], expect)
        self.assertEqual((log["scale"], log["zero_point"], log["header"]["session"]), (0.5, -128, 3))


if __name__ == "__main__":
    unittest.main()
