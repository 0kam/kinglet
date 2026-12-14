"""The public calibration filter must preserve source licences and sample without replacement."""
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless((Path(__file__).resolve().parents[1] / "paper/mcu/calibration.py").is_file(),
                     "requires paper calibration code")
class CalibrationTest(unittest.TestCase):
    def test_only_unrestricted_cc_by_and_cc0(self):
        from paper.mcu.calibration import licence_family, licence_uri

        base = "//creativecommons.org/"
        for raw in ("cc-by", base + "licenses/by/4.0/", base + "licenses/by/2.5/scotland/"):
            self.assertEqual(licence_family(licence_uri(raw)), "cc-by")
        for raw in ("cc0", base + "publicdomain/zero/1.0/"):
            self.assertEqual(licence_family(licence_uri(raw)), "cc0")
        for raw in ("", "cc-by-nc", "cc-by-sa", "cc-by-nd", base + "licenses/by-nc-sa/4.0/",
                    base + "licenses/by/999.0/", base + "publicdomain/mark/1.0/", "Public Domain",
                    "Any Use", "https://example.org/licenses/by/4.0/"):
            self.assertEqual(licence_family(licence_uri(raw)), "")

    def test_historical_stride_and_relaxed_spread(self):
        from paper.mcu.calibration import _select

        candidates = [(part, np.arange(n)) for part, n in enumerate([6, 1, 5, 4, 3, 2, 5])]
        selected = _select(candidates, n_parts=2, per_part=4, count=8)
        self.assertEqual([(part, rows.tolist()) for part, rows in selected],
                         [(0, [0, 1, 3, 5]), (3, [0, 1, 2, 3])])
        # No part supplies eight rows. Allocate one per part first and spread the final two.
        selected = _select(candidates, n_parts=1, per_part=8, count=9)
        self.assertEqual([(part, rows.tolist()) for part, rows in selected],
                         [(0, [0, 5]), (1, [0]), (2, [0]), (3, [0]), (4, [0]), (5, [0]), (6, [0, 4])])

    def test_short_pool_fails_and_explicit_smaller_count_uses_every_row(self):
        from paper.mcu.calibration import _select

        candidates = [(0, np.array([], dtype=int)), (1, np.array([5, 6])), (2, np.array([0, 3, 9]))]
        with self.assertRaisesRegex(ValueError, "Only 5 eligible validation windows.*6 requested"):
            _select(candidates, n_parts=2, per_part=3, count=6)
        chosen = _select(candidates, n_parts=2, per_part=3, count=5)
        self.assertEqual([(p, r.tolist()) for p, r in chosen], [(1, [5, 6]), (2, [0, 3, 9])])
