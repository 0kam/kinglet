"""The board kit builder checks inputs and the destination before replacing any files."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "paper/mcu/kit/make_bundle.py"


@unittest.skipUnless(SCRIPT.is_file(), "board kit builder absent")
class MakeBundleTest(unittest.TestCase):
    def test_refusal_preserves_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "xmodem").mkdir()
            for name in ("board.img", "model", "zephyr.uf2", "zephyr.hex", "LICENSE",
                         "xmodem/xmodem_send.py", "xmodem/requirements.txt"):
                (root / name).touch()
            for earlier_bundle in (False, True):
                with self.subTest(earlier_bundle=earlier_bundle):
                    out = root / ("bundle" if earlier_bundle else "unrelated")
                    out.mkdir()
                    (out / "keep").touch()
                    if earlier_bundle:
                        (out / "SHA256SUMS").touch()
                        (root / "xmodem/requirements.txt").unlink()
                    result = subprocess.run(
                        [sys.executable, SCRIPT, "--board-image", root / "board.img", "--model", root / "model",
                         "--xiao-build", root, "--sdk", root, "--out", out],
                        capture_output=True, text=True, env={**os.environ, "PATH": d})
                    self.assertNotEqual(result.returncode, 0)
                    self.assertTrue((out / "keep").is_file(), "existing output was removed")
                    self.assertIn("requirements.txt" if earlier_bundle else str(out), result.stderr)
