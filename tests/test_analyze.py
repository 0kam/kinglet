# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""Offline tests for decoding, 5-s windows and `kinglet analyze` (ONNX trunk and decoder mocked).
Run: python -m unittest discover tests"""

import contextlib
import csv
import io
import ntpath
import shutil
import tempfile
import unittest
import wave
import weakref
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest import mock

import numpy as np

import kinglet
from kinglet import SR, WIN, cli, pack

CHANGELOG = Path(__file__).resolve().parents[1] / "CHANGELOG.md"


class Windows(unittest.TestCase):
    def test_full_windows_only(self):
        audio = np.arange(12 * SR, dtype=np.float32)
        starts, wins = kinglet.windows(audio)
        np.testing.assert_array_equal(starts, [0.0, 5.0])  # the last 2 s do not fill a window
        np.testing.assert_array_equal(wins, [audio[:WIN], audio[WIN : 2 * WIN]])

    def test_hop(self):
        starts, wins = kinglet.windows(np.arange(10 * SR, dtype=np.float32), hop_s=2.5)
        np.testing.assert_array_equal(starts, [0.0, 2.5, 5.0])
        self.assertEqual(wins[1, 0], 2.5 * SR)

    def test_short_audio_is_zero_padded(self):
        audio = np.ones(SR, np.float32)
        starts, wins = kinglet.windows(audio)
        np.testing.assert_array_equal(starts, [0.0])
        self.assertEqual(wins.shape, (1, WIN))
        self.assertTrue((wins[0, :SR] == 1).all() and (wins[0, SR:] == 0).all())


class Blocks(unittest.TestCase):
    """Audio decoded piecewise must give exactly the windows of the whole file."""

    def test_same_windows_as_whole_file(self):
        rng = np.random.default_rng(0)
        for n_samples in (0, SR, WIN, WIN + 1, 22 * SR, 61 * SR + 7):
            audio = rng.uniform(-1, 1, n_samples).astype(np.float32)
            for hop_s in (5.0, 2.5, 1.0, 7.0):
                cuts = np.sort(rng.integers(0, n_samples + 1, 5))
                for block in (1, 3, 128):
                    blocks = list(kinglet._blocks(np.split(audio, cuts), int(hop_s * SR), block))
                    starts, wins = kinglet.windows(audio, hop_s)
                    self.assertTrue(all(len(b[0]) <= block for b in blocks))
                    np.testing.assert_array_equal(np.concatenate([b[0] for b in blocks]), starts)
                    np.testing.assert_array_equal(np.concatenate([b[1] for b in blocks]), wins)


class Hop(unittest.TestCase):
    def test_hop_below_one_sample_is_refused(self):
        """A hop of 0 (or under one sample) used to loop for ever."""
        for hop in (0, 1e-6, -5):
            with self.assertRaises(ValueError):
                kinglet.windows(np.zeros(WIN, np.float32), hop)
            with self.assertRaises(ValueError):
                next(kinglet.stream("rec.wav", hop))  # refused before ffmpeg starts


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.astype("<i2").tobytes())


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not on PATH")
class Decode(unittest.TestCase):
    def test_samples_at_32khz(self):
        pcm = np.random.default_rng(0).integers(-32768, 32768, SR // 10)
        with tempfile.TemporaryDirectory() as d:
            write_wav(Path(d) / "a.wav", pcm, SR)
            a = kinglet.decode(Path(d) / "a.wav")
        self.assertEqual(a.dtype, np.float32)
        np.testing.assert_array_equal(a, pcm / 32768)  # 16-bit PCM -> [-1, 1), no resampling

    def test_resampled_to_32khz(self):
        t = np.arange(48_000) / 48_000
        with tempfile.TemporaryDirectory() as d:
            write_wav(Path(d) / "a.wav", np.round(16000 * np.sin(2 * np.pi * 1000 * t)), 48_000)
            a = kinglet.decode(Path(d) / "a.wav")
        self.assertAlmostEqual(len(a), SR, delta=SR // 1000)
        self.assertEqual(np.argmax(np.abs(np.fft.rfft(a[: SR // 2]))) * 2, 1000)  # 1 kHz tone, 2-Hz bins

    def test_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            for content in (b"not audio", b""):
                (Path(d) / "x.wav").write_bytes(content)
                with self.assertRaises(RuntimeError):
                    kinglet.decode(Path(d) / "x.wav")
                with self.assertRaises(RuntimeError):
                    list(kinglet.stream(Path(d) / "x.wav"))

    def test_stream_matches_decode(self):
        """A 61-s file read 3 windows at a time (hop 2.5 s): the windows of the whole decoded file."""
        pcm = np.random.default_rng(1).integers(-32768, 32768, 61 * 48_000)
        with tempfile.TemporaryDirectory() as d:
            write_wav(Path(d) / "a.wav", pcm, 48_000)  # resampled to 32 kHz on the way
            starts, wins = kinglet.windows(kinglet.decode(Path(d) / "a.wav"), 2.5)
            blocks = list(kinglet.stream(Path(d) / "a.wav", 2.5, block=3))
        self.assertEqual([len(b[0]) for b in blocks], [3] * 7 + [2])
        np.testing.assert_array_equal(np.concatenate([b[0] for b in blocks]), starts)
        np.testing.assert_array_equal(np.concatenate([b[1] for b in blocks]), wins)


class MissingFfmpeg(unittest.TestCase):
    def test_install_hint(self):
        for fn in (kinglet.decode, lambda p, ffmpeg: list(kinglet.stream(p, ffmpeg=ffmpeg))):
            with self.assertRaises(FileNotFoundError) as cm:
                fn("a.wav", ffmpeg="kinglet-no-such-ffmpeg")
            self.assertIn("ffmpeg not found. Install it (", str(cm.exception))
            self.assertIn(kinglet.FFMPEG_HINT, str(cm.exception))


class FirstSamplesSession:
    """onnxruntime.InferenceSession stand-in: feature = the first 4 samples of each window, embedding constant."""

    def __init__(self, *args, **kwargs):
        pass

    def get_inputs(self):
        return [SimpleNamespace(name="waveform")]

    def get_outputs(self):
        return [SimpleNamespace(name="embedding"), SimpleNamespace(name="feature")]

    def run(self, _, feeds):
        x = feeds["waveform"]
        return np.full((len(x), 1536), 3.0, np.float32), x[:, :4]


def fake_stream(audio: dict):
    """kinglet.stream stand-in: the windows of audio[file name], or ffmpeg's failure when that is None."""

    def stream(path, hop_s=5.0, **kwargs):
        a = audio[Path(path).as_posix()]
        if a is None:
            raise RuntimeError(f"ffmpeg failed on {path}: Invalid data found when processing input")
        return kinglet._blocks([a], int(hop_s * SR), kinglet.BLOCK)

    return stream


def toy_pack(d: Path) -> Path:
    """Exact pack over an identity head of 4 classes: 3 species and one human_voice member (threshold 0.3);
    also an empty toy.onnx for the mocked ONNX Runtime session."""
    (d / "toy.onnx").touch()
    np.savez(d / "hp.npz", W=np.eye(4, dtype=np.float32), b=np.zeros(4, np.float32),
             labels=np.array(["Aus bus", "Bus cus", "Cus dus", "Speech"]), meta="{}")
    pack.build_pack(d / "hp.npz", [{"ebird_code": "aaa1", "scientific_name": "Aus bus", "japanese_name": "A"},
                                   {"ebird_code": "bbb1", "scientific_name": "Bus cus"},
                                   {"ebird_code": "ccc1", "scientific_name": "Cus dus"}],
                    d / "p.npz", groups={"human_voice": ["Speech"]}, group_thresholds={"human_voice": 0.3})
    return d / "p.npz"


def run_analyze(audio: dict, *argv: str) -> str:
    out = io.StringIO()
    with mock.patch("onnxruntime.InferenceSession", FirstSamplesSession), \
            mock.patch.object(kinglet, "stream", fake_stream(audio)), \
            mock.patch("sys.argv", ["kinglet", "analyze", *argv]), contextlib.redirect_stdout(out):
        cli.main()
    return out.getvalue()


def read_csv(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.reader(f))


class Analyze(unittest.TestCase):
    @unittest.skipUnless(CHANGELOG.is_file(), "no changelog in sdist")
    def test_cli_memory_claim(self):
        """If the CLI retains earlier embeddings, its release notes must say that results accumulate per file."""
        refs = []
        run = kinglet.Kinglet.run

        def track(model, windows):
            if len(refs) == 2 and refs[0]() is not None:
                notes = CHANGELOG.read_text(encoding="utf-8")
                self.assertTrue("results are kept until the file is written" in notes.split("## 0.4.0")[0],
                                "CLI still holds the first block's embeddings while scoring the third block")
            emb, scores, groups = run(model, windows)
            refs.append(weakref.ref(emb))
            return emb, scores, groups

        with tempfile.TemporaryDirectory() as d, mock.patch.object(kinglet, "BLOCK", 1), \
                mock.patch.object(kinglet.Kinglet, "run", track):
            d = Path(d)
            run_analyze({"rec.wav": np.zeros(3 * WIN, np.float32)}, "rec.wav", "--model", str(d / "toy.onnx"),
                        "--pack", str(toy_pack(d)), "--out", str(d / "det.csv"))
        self.assertEqual(len(refs), 3)

    def test_detections_csv(self):
        """Identity head over 4 classes, so window probabilities are the softmax of its first 4 samples:
        3 species, one group member ("Speech", human_voice threshold 0.3); exact pack."""
        probs = np.array([[0.60, 0.30, 0.05, 0.05],   # species 1 and 2 pass 0.1; species 3 does not
                          [0.12, 0.04, 0.04, 0.80],   # species 1; human_voice passes its threshold
                          [0.30, 0.28, 0.26, 0.16]])  # three species pass 0.1; --top-k 2 keeps two
        audio = np.zeros(17 * SR, np.float32)  # three windows; the last 2 s are dropped
        audio[np.arange(3)[:, None] * WIN + np.arange(4)] = np.log(probs)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            out = run_analyze({(d / "rec.wav").as_posix(): audio}, str(d / "rec.wav"), "--model", str(d / "toy.onnx"),
                              "--pack", str(toy_pack(d)), "--out", str(d / "det.csv"), "--top-k", "2",
                              "--embeddings", str(d / "emb"))
            rows = read_csv(d / "det.csv")
            with np.load(d / "emb" / "rec.wav.npz") as z:
                emb = dict(z)
        self.assertEqual(rows, [
            ["file", "start_s", "end_s", "label", "scientific_name", "japanese_name", "score", "common_name"],
            ["rec.wav", "0.0", "5.0", "aaa1", "Aus bus", "A", "0.600", ""],  # toy names: no English name
            ["rec.wav", "0.0", "5.0", "bbb1", "Bus cus", "", "0.300", ""],
            ["rec.wav", "5.0", "10.0", "aaa1", "Aus bus", "A", "0.120", ""],
            ["rec.wav", "5.0", "10.0", "human_voice", "", "", "0.8000", ""],
            ["rec.wav", "10.0", "15.0", "aaa1", "Aus bus", "A", "0.300", ""],
            ["rec.wav", "10.0", "15.0", "bbb1", "Bus cus", "", "0.280", ""]])
        self.assertIn("6 rows (species top 2/window >= 0.1; groups: human_voice >= 0.3)", out)
        np.testing.assert_array_equal(emb["t_start"], [0.0, 5.0, 10.0])
        self.assertEqual(emb["embedding"].shape, (3, 1536))
        np.testing.assert_allclose(np.linalg.norm(emb["embedding"].astype(np.float32), axis=1), 1, atol=1e-3)

    def test_formats(self):
        """BirdNET CSV, Raven selection table and Audacity labels carry species rows only (no sound groups)."""
        audio = np.zeros(10 * SR, np.float32)
        audio[:4] = np.log([0.60, 0.30, 0.05, 0.05])
        audio[WIN : WIN + 4] = np.log([0.12, 0.04, 0.04, 0.80])  # human_voice in the second window
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "sub").mkdir()
            run_analyze({(d / "sub/rec.wav").as_posix(): audio}, str(d / "sub/rec.wav"), "--model",
                        str(d / "toy.onnx"), "--pack", str(toy_pack(d)), "--format", "kinglet,birdnet,raven,audacity",
                        "--out", str(d / "res"))
            kinglet_rows, birdnet = read_csv(d / "res/detections.csv"), read_csv(d / "res/detections.birdnet.csv")
            raven = (d / "res/rec.wav.selection.table.txt").read_text(encoding="utf-8")
            labels = (d / "res/rec.wav.labels.txt").read_text(encoding="utf-8")
        self.assertEqual([r[3] for r in kinglet_rows[1:]], ["aaa1", "bbb1", "aaa1", "human_voice"])
        self.assertEqual(birdnet, [
            ["Start (s)", "End (s)", "Scientific name", "Common name", "Confidence", "File"],
            ["0.0", "5.0", "Aus bus", "A", "0.6000", str(d / "sub/rec.wav")],  # no common_name: japanese_name
            ["0.0", "5.0", "Bus cus", "Bus cus", "0.3000", str(d / "sub/rec.wav")],  # neither: scientific name
            ["5.0", "10.0", "Aus bus", "A", "0.1200", str(d / "sub/rec.wav")]])
        self.assertEqual(raven.splitlines(), [
            "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tSpecies Code"
            "\tScientific Name\tCommon Name\tConfidence",
            "1\tSpectrogram 1\t1\t0.000\t5.000\t0\t16000\taaa1\tAus bus\tA\t0.6000",
            "2\tSpectrogram 1\t1\t0.000\t5.000\t0\t16000\tbbb1\tBus cus\tBus cus\t0.3000",
            "3\tSpectrogram 1\t1\t5.000\t10.000\t0\t16000\taaa1\tAus bus\tA\t0.1200"])
        self.assertEqual(labels.splitlines(), ["0.000\t5.000\tA 0.600", "0.000\t5.000\tBus cus 0.300",
                                               "5.000\t10.000\tA 0.120"])

    def test_common_name_column(self):
        """The species list's common names fill the last column of the kinglet table."""
        audio = np.zeros(WIN, np.float32)
        audio[0] = 9
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            toy_pack(d)
            pack.build_pack(d / "hp.npz", [{"ebird_code": "aaa1", "scientific_name": "Aus bus", "common_name": "Ay"}],
                            d / "c.npz", groups={})
            run_analyze({(d / "rec.wav").as_posix(): audio}, str(d / "rec.wav"), "--model", str(d / "toy.onnx"),
                        "--pack", str(d / "c.npz"), "--out", str(d / "det.csv"))
            rows = read_csv(d / "det.csv")
        self.assertEqual(rows, [["file", "start_s", "end_s", "label", "scientific_name", "japanese_name", "score",
                                 "common_name"], ["rec.wav", "0.0", "5.0", "aaa1", "Aus bus", "", "1.000", "Ay"]])

    def test_same_file_name_in_two_folders(self):
        """Recorders that reuse file names: rows and embedding files stay apart (v0.4 kept the name only)."""
        a, b = np.zeros(WIN, np.float32), np.zeros(WIN, np.float32)
        a[0], b[1] = 9, 9  # window scores: species 1 / species 2
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for sub in ("rec1", "rec2"):
                (d / "site" / sub).mkdir(parents=True)
                (d / "site" / sub / "20240501_0500.wav").touch()
            run_analyze({(d / "site/rec1/20240501_0500.wav").as_posix(): a,
                         (d / "site/rec2/20240501_0500.wav").as_posix(): b},
                        str(d / "site"), "--model", str(d / "toy.onnx"), "--pack", str(toy_pack(d)),
                        "--out", str(d / "det.csv"), "--embeddings", str(d / "emb"))
            rows = read_csv(d / "det.csv")
            self.assertEqual(sorted(p.relative_to(d / "emb").as_posix() for p in (d / "emb").rglob("*.npz")),
                             ["rec1/20240501_0500.wav.npz", "rec2/20240501_0500.wav.npz"])
        self.assertEqual([r[:4] for r in rows[1:]], [["rec1/20240501_0500.wav", "0.0", "5.0", "aaa1"],
                                                     ["rec2/20240501_0500.wav", "0.0", "5.0", "bbb1"]])

    def test_unreadable_file_is_skipped(self):
        """A file ffmpeg cannot read is listed at the end; the files after it are still analysed."""
        a = np.zeros(WIN, np.float32)
        a[0] = 9
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name in ("a.wav", "b.wav", "c.wav"):
                (d / name).touch()
            err = io.StringIO()
            with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(err):
                run_analyze({(d / "a.wav").as_posix(): a, (d / "b.wav").as_posix(): None,
                             (d / "c.wav").as_posix(): a},
                            str(d), "--model", str(d / "toy.onnx"), "--pack", str(toy_pack(d)),
                            "--out", str(d / "det.csv"))
            rows = read_csv(d / "det.csv")
        self.assertEqual([r[0] for r in rows[1:]], ["a.wav", "c.wav"])
        self.assertEqual(cm.exception.code, "1 of 3 files could not be read and were skipped:\n  b.wav")
        self.assertIn("[2/3] b.wav: skipped (ffmpeg failed on", err.getvalue())

    def test_missing_model_is_one_line(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit) as cm:
            run_analyze({}, "rec.wav", "--model", str(Path(d) / "missing.onnx"), "--pack", "p.npz")
        self.assertEqual(cm.exception.code, f"model file not found: {Path(d) / 'missing.onnx'}")

    def test_version(self):
        out = io.StringIO()
        with mock.patch("sys.argv", ["kinglet", "--version"]), contextlib.redirect_stdout(out), \
                self.assertRaises(SystemExit):
            cli.main()
        self.assertEqual(out.getvalue().strip(), f"kinglet {kinglet.__version__}")

    def test_python_api(self):
        """Kinglet.analyze: the rows of the CLI as dicts, plus window times, embeddings and all group scores."""
        audio = np.zeros(10 * SR, np.float32)
        audio[:4] = np.log([0.60, 0.30, 0.05, 0.05])
        audio[WIN : WIN + 4] = np.log([0.12, 0.04, 0.04, 0.80])
        with tempfile.TemporaryDirectory() as d, mock.patch("onnxruntime.InferenceSession", FirstSamplesSession), \
                mock.patch.object(kinglet, "stream", fake_stream({"rec.wav": audio})):
            d = Path(d)
            model = kinglet.Kinglet(d / "toy.onnx", toy_pack(d))
            res = model.analyze("rec.wav")
        np.testing.assert_array_equal(res.starts, [0.0, 5.0])
        self.assertEqual(res.embeddings.shape, (2, 1536))
        np.testing.assert_allclose(res.group_scores["human_voice"], [0.05, 0.80], rtol=1e-5)
        self.assertEqual(model.group_thresholds, {"human_voice": 0.3})
        self.assertEqual([(r["start_s"], r["label"], r["group"]) for r in res.detections],
                         [(0.0, "aaa1", False), (0.0, "bbb1", False), (5.0, "aaa1", False),
                          (5.0, "human_voice", True)])
        self.assertEqual(res.detections[0], {"start_s": 0.0, "end_s": 5.0, "label": "aaa1",
                                             "scientific_name": "Aus bus", "japanese_name": "A", "common_name": "",
                                             "score": res.detections[0]["score"], "group": False})
        self.assertAlmostEqual(res.detections[0]["score"], 0.6, places=6)

    def test_species_needs_a_released_model(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for argv, msg in ((["--model", str(d / "toy.onnx"), "--species", "JP", "--pack", str(toy_pack(d))],
                               "--species and --pack exclude each other"),
                              (["--model", str(d / "toy.onnx")], "use s, xs or b, or give the pack")):
                with self.assertRaises(SystemExit) as cm:
                    run_analyze({}, "rec.wav", *argv)
                self.assertIn(msg, cm.exception.code)

    def test_out_file_names(self):
        """A file name with any extension holds one table, as in v0.4 (det.tsv was a file); a name without one is
        a folder; a file name cannot hold raven or audacity files."""
        audio = np.zeros(WIN, np.float32)
        audio[0] = 9
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            argv = [str(d / "rec.wav"), "--model", str(d / "toy.onnx"), "--pack", str(toy_pack(d))]
            run_analyze({(d / "rec.wav").as_posix(): audio}, *argv, "--out", str(d / "det.tsv"))
            run_analyze({(d / "rec.wav").as_posix(): audio}, *argv, "--out", str(d / "res"))
            self.assertEqual(read_csv(d / "det.tsv")[1][3], "aaa1")
            self.assertEqual(read_csv(d / "res/detections.csv")[1][3], "aaa1")
            with self.assertRaises(SystemExit) as cm:
                run_analyze({}, *argv, "--format", "raven", "--out", str(d / "x.tsv"))
            self.assertIn("is a file name, which holds one table", cm.exception.code)

    def test_refuses_output_aliases_before_writing(self):
        for name in (None, "detections.csv", "detections.birdnet.csv", "a.wav.selection.table.txt",
                     "a.wav.labels.txt", "a.wav.npz", "species.csv"):
            with self.subTest(output=name), tempfile.TemporaryDirectory() as d:
                first, second = Path(d) / "a.wav", Path(d) / "b.wav"
                first.touch()
                second.touch()
                out, formats, dest = second, "kinglet", second
                if name:
                    out, formats = Path(d) / "out", "kinglet,birdnet,raven,audacity"
                    out.mkdir()
                    dest = out / name
                    if name == "a.wav.labels.txt":
                        try:
                            dest.symlink_to(second)
                        except OSError as e:
                            if getattr(e, "winerror", None) == 1314:
                                self.skipTest("creating a symlink needs Windows developer mode or a privilege")
                            raise
                    else:
                        dest.hardlink_to(second)
                with mock.patch.object(cli, "open_model") as model, \
                        mock.patch.object(Path, "open", side_effect=AssertionError("opened an output for writing")), \
                        self.assertRaises(SystemExit) as cm:
                    run_analyze({}, str(first), str(second), "--format", formats, "--out", str(out),
                                "--embeddings", str(out), "--species", "ebird:DE")
                self.assertIn(repr(str(dest)), str(cm.exception))
                self.assertEqual(len(str(cm.exception).splitlines()), 1)
                model.assert_not_called()  # resolving an eBird region also writes a file

    def test_hop_zero_is_one_line(self):
        with self.assertRaises(SystemExit) as cm:
            run_analyze({}, "rec.wav", "--hop", "0")
        self.assertIn("the hop must be positive", cm.exception.code)

    def test_earlier_outputs_of_a_skipped_file_are_named(self):
        """An unreadable file keeps its output from an earlier run; the summary says so (nothing is deleted)."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "in").mkdir()
            (d / "in/b.wav").touch()
            (d / "res").mkdir()
            (d / "res/b.wav.labels.txt").write_text("old", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(io.StringIO()):
                run_analyze({(d / "in/b.wav").as_posix(): None}, str(d / "in"), "--model", str(d / "toy.onnx"),
                            "--pack", str(toy_pack(d)), "--format", "audacity", "--out", str(d / "res"))
            self.assertEqual((d / "res/b.wav.labels.txt").read_text(encoding="utf-8"), "old")
        self.assertIn(f"(an earlier run's output is still there: {d / 'res/b.wav.labels.txt'})", cm.exception.code)

    def test_export_perch_checks_onnx_first(self):
        with mock.patch("importlib.util.find_spec", return_value=None), \
                mock.patch.object(cli, "fetch", side_effect=AssertionError("downloaded before the check")), \
                mock.patch("sys.argv", ["kinglet", "export-perch", "--out", "x.onnx"]), \
                self.assertRaises(SystemExit) as cm:
            cli.main()
        self.assertIn("pip install 'kinglet-bio[mcu]'", cm.exception.code)

    def test_gather(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name in ("b.WAV", "a.flac", "notes.txt", "sub/c.mp3"):
                (d / name).parent.mkdir(exist_ok=True)
                (d / name).touch()
            self.assertEqual(cli.gather([d]), [(d / "a.flac", "a.flac"), (d / "b.WAV", "b.WAV"),
                                               (d / "sub/c.mp3", "sub/c.mp3")])
            self.assertEqual(cli.gather([d / "sub", d / "a.flac"]), [(d / "sub/c.mp3", "sub/c.mp3"),
                                                                       (d / "a.flac", "a.flac")])
            self.assertEqual(cli.gather([d / "a.flac"]), [(d / "a.flac", "a.flac")])
            (d / "._a.flac").touch()  # macOS metadata on SD cards: not audio
            self.assertEqual(cli.gather([d, d / "a.flac"]), [(d / "a.flac", "a.flac"), (d / "b.WAV", "b.WAV"),
                                                              (d / "sub/c.mp3", "sub/c.mp3")])  # a.flac once

    def test_gather_mixed_windows_roots(self):
        files = [PureWindowsPath(p) for p in ("C:/site/rec.wav", "//server/share/site/rec.wav",
                                              "//?/D:/site/rec.wav", "//?/UNC/server/share2/site/rec.wav")]
        with mock.patch.object(cli, "os", SimpleNamespace(path=ntpath)), \
                mock.patch.object(cli, "Path", PureWindowsPath), \
                mock.patch.object(PureWindowsPath, "is_dir", return_value=False, create=True):
            names = [name for _, name in cli.gather(files)]
        self.assertTrue(all(not PureWindowsPath(name).anchor for name in names), names)
        self.assertEqual(names, ["C/site/rec.wav", "UNC/server/share/site/rec.wav",
                                 "D/site/rec.wav", "UNC/server/share2/site/rec.wav"])


if __name__ == "__main__":
    unittest.main()
