# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""Offline tests for the model cache, the checked download and kinglet.load (network and ONNX Runtime mocked).
Run: python -m unittest discover tests"""

import contextlib
import hashlib
import http.client
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import kinglet
from kinglet import cli, pack


class FeatureSession:
    """onnxruntime.InferenceSession stand-in for a trunk whose feature is its input."""

    def __init__(self, *args, **kwargs):
        pass

    def get_inputs(self):
        return [SimpleNamespace(name="power")]

    def get_outputs(self):
        return [SimpleNamespace(name="embedding"), SimpleNamespace(name="feature")]

    def run(self, _, feeds):
        x = feeds["power"]
        return np.ones((len(x), 1536), np.float32), x[:, 0, :4]


class Chunks:
    """A response whose body arrives in two chunks; `between` runs after the first."""

    def __init__(self, data: bytes, between=None):
        self.parts, self.between = [data[:4], data[4:]], between

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n):
        if len(self.parts) == 1 and self.between:
            self.between, between = None, self.between
            between()
        return self.parts.pop(0) if self.parts else b""


class Download(unittest.TestCase):
    def test_checked_and_cached(self):
        data = b"model bytes"
        url = "https://example.org/m.onnx"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sub" / "m.onnx"
            with mock.patch("urllib.request.urlopen", lambda u, timeout: io.BytesIO(data)), \
                    mock.patch("sys.stderr", io.StringIO()):
                with self.assertRaises(RuntimeError):
                    kinglet._download(url, path, "0" * 64)
                self.assertEqual(list(path.parent.iterdir()), [])  # a corrupt download is not kept
                self.assertEqual(kinglet._download(url, path, hashlib.sha256(data).hexdigest()), path)
            self.assertEqual(path.read_bytes(), data)
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("downloaded twice")):
                kinglet._download(url, path, "not checked again")

    def test_concurrent_download(self):
        """A second process downloading the same file while the first is half-way: both end with the right file."""
        data = b"model bytes"
        sha = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as d, mock.patch("sys.stderr", io.StringIO()):
            path = Path(d) / "m.onnx"
            responses = [Chunks(data, between=lambda: kinglet._download("u", path, sha)), Chunks(data)]
            with mock.patch("urllib.request.urlopen", lambda u, timeout: responses.pop(0)):
                self.assertEqual(kinglet._download("u", path, sha), path)
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual([q.name for q in Path(d).iterdir()], ["m.onnx"])  # no temporary file left

    def test_failures_are_one_line(self):
        """Damaged file, dropped connection, timeout, unwritable cache: a DownloadError that says what to do,
        and no temporary file left."""
        def dropped(u, timeout):
            raise http.client.RemoteDisconnected("Remote end closed connection without response")

        class Slow(Chunks):
            def read(self, n):
                raise TimeoutError("timed out")

        cases = [(lambda u, timeout: io.BytesIO(b"other bytes"), "damaged", None),
                 (dropped, "check the connection", None),
                 (lambda u, timeout: Slow(b""), "timed out", None),
                 (lambda u, timeout: io.BytesIO(b"x"), "KINGLET_CACHE",
                  mock.patch("tempfile.NamedTemporaryFile", side_effect=PermissionError("read-only")))]
        for urlopen, msg, extra in cases:
            with tempfile.TemporaryDirectory() as d, mock.patch("sys.stderr", io.StringIO()), \
                    mock.patch("urllib.request.urlopen", urlopen), extra or contextlib.nullcontext():
                with self.assertRaises(kinglet.DownloadError) as cm:
                    kinglet._download("https://example.org/m.onnx", Path(d) / "m.onnx", "0" * 64)
                self.assertIn(msg, str(cm.exception))
                self.assertEqual(list(Path(d).iterdir()), [])
        with mock.patch.object(cli, "fetch", side_effect=kinglet.DownloadError("the download failed")), \
                mock.patch("sys.argv", ["kinglet", "download"]), self.assertRaises(SystemExit) as cm:
            cli.main()
        self.assertEqual(cm.exception.code, "the download failed")
        with mock.patch("sys.argv", ["kinglet", "download", "m"]), self.assertRaises(SystemExit) as cm:
            cli.main()
        self.assertIn("unknown model m", cm.exception.code)

    def test_cache_dir(self):
        with mock.patch.dict(os.environ, {"KINGLET_CACHE": "/somewhere/models"}):
            self.assertEqual(kinglet.cache_dir(), Path("/somewhere/models"))
        env = {k: v for k, v in os.environ.items() if k != "KINGLET_CACHE"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(kinglet.cache_dir().name, "kinglet")

    def test_every_released_name_has_a_checksum(self):
        for t in kinglet.TIERS:
            for kind in ("power.onnx", "headpack.npz", "onnx"):
                self.assertRegex(kinglet.SHA256[f"kinglet-{t}-{kinglet.MODEL_VERSION}.{kind}"], "^[0-9a-f]{64}$")


class Load(unittest.TestCase):
    """kinglet.load on a cache holding a toy headpack (2 species + the sound-group classes) and species list."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        cache = Path(td.name)
        members = [m for ms in pack.default_groups()[0].values() for m in ms]
        labels = ["Aus bus", "Bus cus"] + members
        np.savez(cache / f"kinglet-s-{kinglet.MODEL_VERSION}.headpack.npz",
                 W=np.random.default_rng(0).normal(size=(len(labels), 4)).astype(np.float16),
                 b=np.zeros(len(labels), np.float32), labels=np.array(labels), meta="{}")
        (cache / f"kinglet-s-{kinglet.MODEL_VERSION}.power.onnx").touch()
        (cache / "jp.csv").write_text("ebird_code,scientific_name,vocab_index\nbbb1,Bus cus,1\n", encoding="utf-8")
        for patch in (mock.patch.dict(os.environ, {"KINGLET_CACHE": str(cache)}),
                      mock.patch.object(kinglet, "JP_LIST", cache / "jp.csv"),
                      mock.patch("onnxruntime.InferenceSession", FeatureSession)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_every_class_by_default(self):
        m = kinglet.load("s")
        self.assertEqual(m.classes, [("Aus bus", "Aus bus", ""), ("Bus cus", "Bus cus", "")])
        self.assertEqual(m.group_thresholds, pack.default_groups()[1])

    def test_japanese_list(self):
        self.assertEqual(kinglet.load("s", species="JP").classes, [("bbb1", "Bus cus", "")])

    def test_species_rows_and_warning(self):
        with self.assertWarns(UserWarning) as cm:
            m = kinglet.load("s", species=[{"ebird_code": "aaa1", "scientific_name": "Aus bus", "common_name": "Ay"},
                                           {"ebird_code": "nnn1", "scientific_name": "Nus nus"}])
        self.assertIn("1 species are not in the model's vocabulary and are never detected: nnn1", str(cm.warning))
        self.assertEqual(m.common_names, ["Ay", ""])

    def test_rows_from_python_need_scientific_names_only(self):
        """The same keys as a CSV: ebird_code is optional; spaces are stripped; a repeated species is kept once."""
        with self.assertWarns(UserWarning) as cm:
            m = kinglet.load("s", species=[{"scientific_name": " Aus bus "}, {"scientific_name": "Bus cus"},
                                           {"scientific_name": "Aus bus", "ebird_code": "aaa1"}])
        self.assertEqual(m.classes, [("Aus bus", "Aus bus", ""), ("Bus cus", "Bus cus", "")])
        self.assertIn("listed more than once, kept once: aaa1", str(cm.warning))

    def test_cli_species_jp(self):
        audio = np.zeros(kinglet.WIN, np.float32)
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(kinglet, "stream", lambda path, hop_s=5.0: kinglet._blocks([audio], 160000, 128)), \
                mock.patch("sys.argv", ["kinglet", "analyze", "rec.wav", "--species", "JP", "--min-score", "0",
                                        "--out", str(Path(d) / "det.csv")]), contextlib.redirect_stdout(io.StringIO()):
            cli.main()
            rows = (Path(d) / "det.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(rows[1].split(",")[:6], ["rec.wav", "0.0", "5.0", "bbb1", "Bus cus", ""])

    def test_unknown_model(self):
        with self.assertRaises(ValueError):
            kinglet.load("m")


if __name__ == "__main__":
    unittest.main()
