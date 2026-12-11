"""Released-model tests skip when a source distribution lacks their checkout fixtures."""

import runpy
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kinglet import MODEL_VERSION, cli


class SdistFixtures(unittest.TestCase):
    def test_missing_fixtures_with_models_cached(self):
        audio = [p for p in cli.DEMO_FILES if p.startswith("demo/audio/")]
        tables = ["demo/expected_detections.csv", "paper/results/regionlist_de.csv"]
        with tempfile.TemporaryDirectory() as d, mock.patch("kinglet.cache_dir", return_value=Path(d)):
            root = Path(d)
            (root / "tests").mkdir()
            for ext in ("onnx", "power.onnx", "headpack.npz"):
                (root / f"kinglet-s-{MODEL_VERSION}.{ext}").touch()
            for rel in audio + tables:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            for file, case, fixtures in (("test_demo.py", "Demo", audio + tables),
                                         ("test_perch.py", "ExportReleased", audio)):
                script = shutil.copy(Path(__file__).with_name(file), root / "tests")
                for rel in fixtures:
                    with self.subTest(case=case, missing=rel):
                        (root / rel).unlink()
                        test_case = runpy.run_path(script)[case]
                        self.assertTrue(getattr(test_case, "__unittest_skip__", False), f"{case} would run")
                    (root / rel).touch()
