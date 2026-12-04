# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""Kinglet in the input/output layout of the community Perch 2.0 ONNX file, for Perch-Hoplite.

The exported model has the input `inputs` (batch, 160000): 5 s at 32 kHz, mono, in [-1, 1]. Its outputs, in this
order: `embedding` (batch, 1536), unit length as Kinglet.run returns it; `spatial_embedding`, Kinglet's last
feature map (batch, channels, frequency, time), not Perch's shape; `spectrogram`, Kinglet's log-mel spectrogram
(batch, frames, mel bins), not Perch's front end; `label` (batch, 14795), logits over the Perch 2.0 vocabulary,
whose softmax is Kinglet's score. Usage with Perch-Hoplite: docs (Use with Perch-Hoplite).
"""

import csv
from pathlib import Path

import numpy as np

OUTPUTS = ("embedding", "spatial_embedding", "spectrogram", "label")


def export_perch(model_path: str | Path, headpack: str | Path, out: str | Path) -> Path:
    """Waveform-input model (kinglet-<tier>-v0.4.0.onnx) + its headpack -> `out` (.onnx) and the class list
    `out` with suffix .labels.csv (namespace "kinglet" in the first row, then one class per row, as Perch-Hoplite's
    ClassList.from_csv reads it). Returns the path of the class list. Needs the onnx package (kinglet-bio[mcu])."""
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError:
        raise ImportError("export_perch needs the onnx package: pip install 'kinglet-bio[mcu]'") from None

    m = onnx.load(str(model_path))
    g = m.graph
    assert [i.name for i in g.input] == ["waveform"], \
        "needs the waveform-input model (kinglet-<tier>-v0.4.0.onnx, not .power.onnx)"
    for n in g.node:
        n.input[:] = ["inputs" if i == "waveform" else i for i in n.input]
    g.input[0].name = "inputs"
    next(n for n in g.node if "embedding" in n.output).output[:] = ["embedding_raw"]
    spatial = [n for n in g.node if n.op_type == "GlobalAveragePool"][-1].input[0]  # the map pooled into `feature`
    logmel = next(n for n in g.node if n.op_type == "Log").output[0]  # (batch, mel bins, frames)
    with np.load(headpack, allow_pickle=False) as hp:
        W, b, labels = hp["W"].astype(np.float32), hp["b"].astype(np.float32), hp["labels"]
    g.initializer.extend([numpy_helper.from_array(W, "kinglet_head_W"), numpy_helper.from_array(b, "kinglet_head_b")])
    g.node.extend([helper.make_node("LpNormalization", ["embedding_raw"], ["embedding"], axis=1, p=2),
                   helper.make_node("Identity", [spatial], ["spatial_embedding"]),
                   helper.make_node("Transpose", [logmel], ["spectrogram"], perm=[0, 2, 1]),
                   helper.make_node("Gemm", ["feature", "kinglet_head_W", "kinglet_head_b"], ["label"], transB=1)])
    del g.output[:]
    dims = (["batch", "embedding"], ["batch", "channels", "frequency", "time"], ["batch", "frames", "mel_bins"],
            ["batch", len(b)])
    g.output.extend(helper.make_tensor_value_info(n, TensorProto.FLOAT, d) for n, d in zip(OUTPUTS, dims))
    onnx.checker.check_model(m)
    onnx.save(m, str(out))
    class_list = Path(out).with_suffix(".labels.csv")
    with class_list.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["kinglet"]] + [[str(n)] for n in labels])
    return class_list
