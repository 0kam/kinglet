# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""The Perch-layout export must reproduce Kinglet's own embeddings and scores: offline on a toy model, and on
the released Kinglet-S with the demonstration recordings when the model files are in the cache.
Run: python -m unittest discover tests"""

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

import kinglet
from kinglet import MODEL_VERSION, Kinglet, cache_dir, cli, pack

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    from kinglet.perch import OUTPUTS, export_perch
except ImportError:  # optional dependency (kinglet-bio[mcu])
    onnx = None

ROOT = Path(__file__).resolve().parents[1]
RELEASED = {k: cache_dir() / f"kinglet-s-{MODEL_VERSION}.{k}" for k in ("onnx", "power.onnx", "headpack.npz")}


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def toy_model(path: Path) -> None:
    """A waveform model shaped like a Kinglet trunk: log front end (batch, 2 bins, 4 frames) -> feature map
    (batch, 2, 2, 2) -> GlobalAveragePool -> feature (batch, 2) -> embedding = Gemm(feature) (batch, 3)."""
    rng = np.random.default_rng(0)
    inits = [numpy_helper.from_array(np.array([0, 2, 4]), "s3"), numpy_helper.from_array(np.array([0, 2, 2, 2]), "s4"),
             numpy_helper.from_array(np.array([1e-3], np.float32), "eps"),
             numpy_helper.from_array(rng.normal(size=(3, 2)).astype(np.float32), "we")]
    nodes = [helper.make_node("Reshape", ["waveform", "s3"], ["r"]), helper.make_node("Abs", ["r"], ["a"]),
             helper.make_node("Add", ["a", "eps"], ["ae"]), helper.make_node("Log", ["ae"], ["logmel"]),
             helper.make_node("Reshape", ["logmel", "s4"], ["fmap"]),
             helper.make_node("GlobalAveragePool", ["fmap"], ["pooled"]),
             helper.make_node("Flatten", ["pooled"], ["feature"]),
             helper.make_node("Gemm", ["feature", "we"], ["embedding"], transB=1)]
    graph = helper.make_graph(nodes, "toy", [helper.make_tensor_value_info("waveform", TensorProto.FLOAT, ["n", 8])],
                              [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["n", 3]),
                               helper.make_tensor_value_info("feature", TensorProto.FLOAT, ["n", 2])], inits)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9), path)


@unittest.skipUnless(onnx, "onnx not installed")
class ExportToy(unittest.TestCase):
    def test_reproduces_kinglet(self):
        import onnxruntime as ort

        labels = ["Aus bus", "Bus cus", "Bicycle, tricycle", "Speech"]
        rng = np.random.default_rng(1)
        wins = rng.normal(size=(5, 8)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            toy_model(d / "toy.onnx")
            np.savez(d / "hp.npz", W=rng.normal(size=(4, 2)).astype(np.float16),
                     b=rng.normal(size=4).astype(np.float32), labels=np.array(labels), meta="{}")
            class_list = export_perch(d / "toy.onnx", d / "hp.npz", d / "toy-perch.onnx")
            sess = ort.InferenceSession(str(d / "toy-perch.onnx"), providers=["CPUExecutionProvider"])
            emb, spatial, spec, label = sess.run(None, {"inputs": wins})
            names = ([i.name for i in sess.get_inputs()], [o.name for o in sess.get_outputs()])
            with class_list.open(encoding="utf-8") as f:
                rows = list(csv.reader(f))
            k = Kinglet(d / "toy.onnx", pack.fold(d / "hp.npz", groups={})[0])  # every class
        self.assertEqual(names, (["inputs"], list(OUTPUTS)))
        self.assertEqual(class_list.name, "toy-perch.labels.csv")
        self.assertEqual(rows, [["kinglet"]] + [[n] for n in labels])
        e2, s2, _ = k.run(wins)
        np.testing.assert_allclose(emb, e2, atol=1e-6)
        np.testing.assert_allclose(softmax(label), s2, atol=1e-6)
        np.testing.assert_allclose(spec, np.log(np.abs(wins) + 1e-3).reshape(5, 2, 4).transpose(0, 2, 1), atol=1e-6)
        self.assertEqual(spatial.shape, (5, 2, 2, 2))

    def test_needs_the_waveform_model(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            toy_model(d / "toy.onnx")
            m = onnx.load(str(d / "toy.onnx"))
            m.graph.input[0].name = "power"
            onnx.save(m, str(d / "power.onnx"))
            with self.assertRaises(AssertionError):
                export_perch(d / "power.onnx", d / "hp.npz", d / "x.onnx")


@unittest.skipUnless(all((ROOT / p).is_file() for p in cli.DEMO_FILES if p.startswith("demo/audio/")),
                     "demo recordings absent")
@unittest.skipUnless(onnx, "onnx not installed")
@unittest.skipUnless(all(p.exists() for p in RELEASED.values()),
                     f"Kinglet-S files not in {cache_dir()}: run `kinglet download s` and `kinglet export-perch`")
@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not on PATH")
class ExportReleased(unittest.TestCase):
    def test_reproduces_kinglet_s(self):
        """Scores over all 14,795 classes and embeddings of the 12 demonstration windows."""
        import onnxruntime as ort

        wins = np.concatenate([kinglet.windows(kinglet.decode(p))[1] for p in sorted((ROOT / "demo/audio").iterdir())])
        with tempfile.TemporaryDirectory() as d:
            export_perch(RELEASED["onnx"], RELEASED["headpack.npz"], Path(d) / "s.onnx")
            sess = ort.InferenceSession(str(Path(d) / "s.onnx"), providers=["CPUExecutionProvider"])
            emb, _, _, label = sess.run(None, {"inputs": wins})
        k = Kinglet(RELEASED["power.onnx"], pack.fold(RELEASED["headpack.npz"], groups={})[0])
        e2, s2, _ = k.run(wins)
        self.assertEqual(label.shape, (12, 14795))
        self.assertLess(np.abs(softmax(label) - s2).max(), 1e-5)
        self.assertGreater((emb * e2).sum(1).min(), 0.99999)


if __name__ == "__main__":
    unittest.main()
