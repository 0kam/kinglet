"""Offline regression tests for the regional board PCM comparison."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

if (Path(__file__).resolve().parents[1] / "paper/mcu/board_pcm_test.py").is_file():
    from paper.mcu import board_pcm_test as pcm
else:
    pcm = None


@unittest.skipIf(pcm is None, "board PCM script absent")
class BoardPcmTest(unittest.TestCase):
    def test_regional_host_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            deploy = Path(tmp)
            model = deploy / "kinglet-xs_pub-de-int8.tflite"
            model.touch()
            model.with_name(model.stem + "_vela.tflite").touch()
            for stage, option, path in [("prep", "--deploy", deploy), ("analyze", "--model", model)]:
                with self.subTest(stage=stage), mock.patch.object(pcm, stage) as handler, \
                        mock.patch.object(sys, "argv", ["board_pcm_test.py", stage, option, str(path)]):
                    pcm.main()
                    handler.assert_called_once_with(deploy, model)

    def test_board_reply_uses_prepared_probability_width(self):
        audio = np.array([[2, 4]], dtype="<i2")
        probs = np.array([0.5, 0.375, 0.125], dtype=">f4")
        for legacy in (False, True):
            with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                if legacy:
                    np.savez(out / "windows.npz", exact32k=audio)
                    np.savez(out / "host.npz", exact32k_p_int8=probs[None])
                else:
                    np.savez(out / "windows.npz", exact32k=audio, n_classes=len(probs))
                serial = mock.Mock()
                serial.Serial.return_value.read_until.side_effect = [
                    b"[pcm] ready", f"[pcmres 0] fnv {pcm.fnv1a(audio.tobytes()):08x} mel_cyc 10 npu_cyc 20".encode(),
                    b"[probs] " + probs.tobytes().hex().encode(), b"[emb] " + b"00" * pcm.N_FEAT, b"[pcm] ready",
                ]
                with mock.patch.dict(sys.modules, serial=serial), mock.patch.object(pcm, "N_MEL_DUMP", 0), \
                        mock.patch("builtins.print"):
                    pcm.run(out, "mock-port", ["exact32k"], 1)
                with np.load(out / "board_exact32k.npz") as result:
                    np.testing.assert_array_equal(result["probs"], probs[None])
                    self.assertTrue(result["done"][0])
