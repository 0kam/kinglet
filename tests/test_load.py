# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""Offline tests for the model cache, the checked download and kinglet.load (network and ONNX Runtime mocked).
Run: python -m unittest discover tests"""

import hashlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import kinglet
from kinglet import pack


class FeatureSession:
    """onnxruntime.InferenceSession stand-in for a trunk whose feature is its input."""

    def __init__(self, *args, **kwargs):
        pass

    def get_inputs(self):
        return [SimpleNamespace(name="power")]

    def get_outputs(self):
        return [SimpleNamespace(name="embedding"), SimpleNamespace(name="feature")]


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
        (cache / f"kinglet-{kinglet.MODEL_VERSION}.species-jp.csv").write_text(
            "ebird_code,scientific_name,japanese_name,vocab_index\nbbb1,Bus cus,ビ,1\n", encoding="utf-8")
        for patch in (mock.patch.dict(os.environ, {"KINGLET_CACHE": str(cache)}),
                      mock.patch("onnxruntime.InferenceSession", FeatureSession)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_every_class_by_default(self):
        m = kinglet.load("s")
        self.assertEqual(m.classes, [("Aus bus", "Aus bus", ""), ("Bus cus", "Bus cus", "")])
        self.assertEqual(m.group_thresholds, pack.default_groups()[1])

    def test_japanese_list(self):
        self.assertEqual(kinglet.load("s", species="JP").classes, [("bbb1", "Bus cus", "ビ")])

    def test_species_rows_and_warning(self):
        with self.assertWarns(UserWarning) as cm:
            m = kinglet.load("s", species=[{"ebird_code": "aaa1", "scientific_name": "Aus bus", "common_name": "Ay"},
                                           {"ebird_code": "nnn1", "scientific_name": "Nus nus"}])
        self.assertIn("1 species are not in the model's vocabulary and are never detected: nnn1", str(cm.warning))
        self.assertEqual(m.common_names, ["Ay", ""])

    def test_unknown_model(self):
        with self.assertRaises(ValueError):
            kinglet.load("m")


if __name__ == "__main__":
    unittest.main()
