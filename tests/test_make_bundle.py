"""The board kit builder checks inputs and the destination before replacing any files."""

import os
import runpy
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "paper/mcu/kit/make_bundle.py"


@unittest.skipUnless(SCRIPT.is_file(), "board kit builder absent")
class MakeBundleTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "xmodem").mkdir()
        for name in ("board.img", "model", "zephyr.uf2", "zephyr.hex", "LICENSE",
                     "xmodem/xmodem_send.py", "xmodem/requirements.txt"):
            (self.root / name).touch()
        self.args = [str(SCRIPT), "--board-image", str(self.root / "board.img"), "--model", str(self.root / "model"),
                     "--xiao-build", temp.name, "--sdk", temp.name, "--out"]

    def test_refusal_preserves_output(self):
        for earlier_bundle in (False, True):
            with self.subTest(earlier_bundle=earlier_bundle):
                out = self.root / ("bundle" if earlier_bundle else "unrelated")
                out.mkdir()
                (out / "keep").touch()
                if earlier_bundle:
                    (out / "SHA256SUMS").touch()
                    (self.root / "xmodem/requirements.txt").unlink()
                result = subprocess.run([sys.executable, *self.args, out], capture_output=True, text=True,
                                        env={**os.environ, "PATH": str(self.root)})
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue((out / "keep").is_file(), "existing output was removed")
                self.assertIn("requirements.txt" if earlier_bundle else out.name, result.stderr)  # Windows prints the long path

    def test_failed_rebuild_preserves_bundle_and_can_retry(self):
        out = self.root / "bundle"
        archive = self.root / "bundle.zip"
        out.mkdir()
        (out / "SHA256SUMS").write_text("old manifest")
        archive.write_bytes(b"old archive")
        with patch.object(sys, "argv", [*self.args, str(out)]):
            for error in (FileNotFoundError(), subprocess.CalledProcessError(1, "adafruit-nrfutil")):
                with self.subTest(error=type(error)), patch("subprocess.check_call", side_effect=error):
                    with self.assertRaises(type(error)):
                        runpy.run_path(str(SCRIPT), run_name="__main__")
                    self.assertEqual((out / "SHA256SUMS").read_text(), "old manifest")
                    self.assertEqual(archive.read_bytes(), b"old archive")

            with patch("subprocess.check_call", side_effect=lambda cmd: Path(cmd[-1]).write_bytes(b"dfu")):
                archive.unlink()
                archive.mkdir()
                with self.assertRaises(OSError):
                    runpy.run_path(str(SCRIPT), run_name="__main__")
                self.assertEqual((out / "SHA256SUMS").read_text(), "old manifest")
                archive.rmdir()
                with patch("builtins.print"):
                    runpy.run_path(str(SCRIPT), run_name="__main__")
        manifest = (out / "SHA256SUMS").read_bytes()
        self.assertIn(b"xiao_kinglet_dfu.zip", [line.split(b"  ")[1] for line in manifest.splitlines()])
        with zipfile.ZipFile(archive) as kit:
            self.assertEqual(kit.read("bundle/SHA256SUMS"), manifest)
