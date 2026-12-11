# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""End-to-end check on the demonstration recordings with the released Kinglet-S v0.4.0 and the paper's German
list, through both entry points: `kinglet analyze --species` (the head folded in memory) and the v0.4 one
(`kinglet build-pack`, then `kinglet analyze --model FILE --pack FILE`). Both must give
demo/expected_detections.csv. Needs the model in the cache (`kinglet download s` or `kinglet demo`) and ffmpeg;
skips without them. Run: python -m unittest discover tests"""

import contextlib
import csv
import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kinglet import MODEL_VERSION, cache_dir, cli

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
SPECIES = ROOT / "paper/results/regionlist_de.csv"  # the paper's German list (region_lists.py)
FIXTURES = [SPECIES, DEMO / "expected_detections.csv"] + [
    ROOT / p for p in cli.DEMO_FILES if p.startswith("demo/audio/")]
MODEL, HEADPACK = (cache_dir() / f"kinglet-s-{MODEL_VERSION}.{kind}" for kind in ("power.onnx", "headpack.npz"))


def run_cli(*argv: str) -> None:
    with mock.patch("sys.argv", ["kinglet", *argv]), contextlib.redirect_stdout(io.StringIO()):
        cli.main()


def read(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return {tuple(r[:6]): float(r[6]) for r in list(csv.reader(f))[1:]}


@unittest.skipUnless(all(p.is_file() for p in FIXTURES), "demo recordings or reference CSVs absent")
@unittest.skipUnless(MODEL.exists() and HEADPACK.exists(),
                     f"model files not in {cache_dir()}: run `kinglet download s` (see README.md)")
@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not on PATH")
class Demo(unittest.TestCase):
    def check(self, out: Path) -> None:
        got, expected = read(out), read(DEMO / "expected_detections.csv")
        self.assertEqual(sorted(got), sorted(expected))
        for row, score in expected.items():
            self.assertAlmostEqual(got[row], score, delta=cli.SCORE_TOL, msg=row)

    def test_species_list(self):
        with tempfile.TemporaryDirectory() as d:
            run_cli("analyze", str(DEMO / "audio"), "--species", str(SPECIES), "--out", str(Path(d) / "det.csv"))
            self.check(Path(d) / "det.csv")

    def test_pack_file(self):
        with tempfile.TemporaryDirectory() as d:
            pack, out = Path(d) / "de.npz", Path(d) / "det.csv"
            run_cli("build-pack", "--headpack", str(HEADPACK), "--species", str(SPECIES), "--out", str(pack))
            run_cli("analyze", str(DEMO / "audio"), "--model", str(MODEL), "--pack", str(pack), "--out", str(out))
            self.check(out)


class DemoAttribution(unittest.TestCase):
    def test_downloads_and_prints_the_recording_credits(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(cli, "cache_dir", return_value=Path(d)), \
                mock.patch.object(cli, "_download", side_effect=lambda url, path, sha: path) as download, \
                mock.patch.object(cli, "load") as load, contextlib.redirect_stdout(io.StringIO()) as out:
            folder = Path(d) / "demo"
            folder.mkdir()
            (folder / "expected_detections.csv").write_text("header\n", encoding="utf-8")
            load.return_value.analyze.return_value.detections = []
            cli.demo(mock.Mock(threads=1))
            download.assert_any_call(f"{cli.DEMO_URL}/demo/ATTRIBUTION.md", folder / "ATTRIBUTION.md",
                                     "b6b338baf5af9b62864dae26d9a1bd10157290e5453d08b86277bbd68d60ee30")
            self.assertIn(str(folder / "ATTRIBUTION.md"), out.getvalue())


if __name__ == "__main__":
    unittest.main()
