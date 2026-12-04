# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""Offline test of the mcumic_v1 microphone-comparison analysis (paper/mcu/mictest): a short synthetic playlist
(sync chirps, silence, pink noise, tone, four tone-burst "windows") is "recorded" by a simulated board (card
format, features from a stand-in model) and a simulated Song Meter with different responses, noise, offsets and
clock drifts; the analysis must recover the drifts and offsets with every bug check passing, and each bug check
must fail alone when it is broken once. No model files or WABAD needed (scipy required).
Run: python -m unittest discover tests"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper/mcu/mictest"))
try:
    import analyse_mictest as am
    import make_playlist as mp
    import selftest_mictest as st

    reason = None
except ImportError as e:  # scipy
    am = None
    reason = f"scipy not installed ({e})"


class StandIn:
    """Stand-in for the host int8 model: features = int8 frame log energies, classes = four band energies."""

    codes = ["low", "mid", "high", "other"]
    scale, zp = 0.1, 0

    def run(self, pcm16):
        x = pcm16.astype(np.float32) / 32768.0
        e = 10 * np.log10((x.reshape(len(x), 1280, -1) ** 2).mean(2) + 1e-10)
        feat = np.clip(np.round(1.2 * e + 60), -128, 127).astype(np.int8)
        spec = np.abs(np.fft.rfft(x, axis=1)) ** 2
        edges = np.linspace(0, spec.shape[1], 5).astype(int)
        logit = np.log(np.stack([spec[:, a:b].sum(1) for a, b in zip(edges[:-1], edges[1:])], 1) + 1e-9)
        p = np.exp(logit - logit.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True), feat

    def embed(self, feat, scale=None, zp=None):
        return feat.astype(np.float32) + 128


@unittest.skipIf(am is None, reason)
class MicTestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        rng = np.random.default_rng(0)
        t = np.arange(int(mp.WIN_S * mp.FS)) / mp.FS
        clips = [
            np.sin(2 * np.pi * f * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) + 0.05 * rng.standard_normal(len(t))
            for f in (700, 2500, 6000, 9000)
        ]
        meta = [
            {"source": f"synth{k}", "source_offset_s": 0.0, "species": s, "teacher_p": 0.9, "site": "S", "labels": s}
            for k, s in enumerate(["low", "mid", "high", "absent"])
        ]
        x, rows = mp.build(clips, meta, silence_s=4.0, pink_s=4.0, tone_s=2.0)
        mp.save(d, x, rows)
        cls.playlist, cls.manifest, cls.model = d / "playlist.wav", d / "manifest.csv", StandIn()
        cls.trim = mock.patch.object(am, "TRIM_S", {"silence": 0.5, "pink": 0.5, "tone": 0.3})
        cls.trim.start()
        cls.sim = st.make_devices(d, cls.playlist, cls.manifest, cls.model, per_file=5)  # several chunks
        cls.res = am.analyse(d / "KL0003", [d / "SMM_sim.wav"], cls.playlist, cls.manifest, cls.model)
        cls.dir = d

    @classmethod
    def tearDownClass(cls):
        cls.trim.stop()
        cls.tmp.cleanup()

    def test_recovers_clock_and_checks_pass(self):
        r = self.res
        self.assertTrue(r["all_bug_checks_pass"], {k: v["pass"] for k, v in r["bug_checks"].items()})
        e = r["readouts"]["e_clock"]
        self.assertAlmostEqual(e["board_ppm_vs_playlist_clock"], float(st.BOARD["ppm"]), delta=1.0)
        self.assertAlmostEqual(e["songmeter_ppm_vs_playlist_clock"], float(st.SONGMETER["ppm"]), delta=1.0)
        self.assertAlmostEqual(e["board_drift_vs_songmeter_ppm"], 65.0, delta=1.0)
        self.assertAlmostEqual(e["board_offset_s"], st.BOARD["pre_s"], delta=1e-3)
        self.assertAlmostEqual(e["songmeter_offset_s"], st.SONGMETER["pre_s"], delta=1e-3)
        self.assertEqual(r["bug_checks"]["2_songmeter_path_on_clean_file"]["cos_min"], 1.0)
        b = r["readouts"]["b_top1_and_recall"]
        self.assertEqual((b["n_windows"], b["n_windows_species_in_model"]), (4, 3))
        self.assertIsNotNone(r["gate"]["wording"])
        # the board's noise is higher in the simulation: its tone stands less far above its floor
        self.assertLess(r["readouts"]["d_tone_minus_floor"]["board_minus_songmeter_db"], 0)

    def test_each_bug_check_fails_alone_when_broken(self):
        broken = st.break_cases(self.dir, self.sim, self.playlist, self.manifest, self.model)
        self.assertEqual(
            broken,
            {
                "1_corrupt_features": ["1_board_features_reproduced"],
                "2_biased_chirp_locator": ["2_songmeter_path_on_clean_file"],
                "3_songmeter_gap_between_chirps": ["3_alignment_residual"],
                "4_dropped_board_window": ["4_no_playlist_item_missing_on_board"],
            },
        )


if __name__ == "__main__":
    unittest.main()
