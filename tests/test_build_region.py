"""Offline checks for the regional board build."""
from argparse import Namespace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "paper/mcu/build_region.py"


@unittest.skipUnless(SCRIPT.is_file() and os.name == "posix", "requires the POSIX regional build script")
class RegionBuildTest(unittest.TestCase):
    def test_japan_measurement_and_regional_estimate(self):
        from paper.mcu.build_region import estimated_tflm_overhead

        self.assertEqual(estimated_tflm_overhead(318), 4756)
        self.assertEqual(estimated_tflm_overhead(599), 7285)

    def test_species_csv_uses_lf_and_remains_readable(self):
        from kinglet.pack import read_species_csv
        from paper.mcu.build_region import species_report

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            source = out / "list.csv"
            source.write_bytes(b"ebird_code,scientific_name\r\nunknown,Unknown bird\r\n"
                               b"reebun,Schoeniclus schoeniclus\r\n")
            pack = out / "pack.npz"
            matches = [{"ebird_code": "reebun", "scientific_name": "Schoeniclus schoeniclus",
                        "class_name": "Emberiza schoeniclus"}]
            np.savez(pack, codes=["unknown", "reebun", "other"], b=[-1e9, 0, 0],
                     meta=json.dumps({"taxonomy_matches": matches}))
            report = species_report(pack, source, out)
            self.assertEqual(report["taxonomy_matches"], matches)
            result = out / "species.csv"
            self.assertEqual(result.read_bytes(), b"ebird_code,scientific_name,model_row,no_class,class_name\n"
                                                  b"unknown,Unknown bird,0,1,\n"
                                                  b"reebun,Schoeniclus schoeniclus,1,0,Emberiza schoeniclus\n")
            self.assertEqual(read_species_csv(result)[0]["no_class"], "1")

    def test_report_records_signed_image_size_and_limit(self):
        from paper.mcu import build_region

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            sdk = out / "sdk"
            signer = sdk / "we2_image_gen_local"
            image = signer / "output_case1_sec_wlcsp/output.img"
            image.parent.mkdir(parents=True)
            (signer / "input_case1_secboot").mkdir()
            (signer / "project_case1_blp_wlcsp.json").write_text('{"flash_max_size": "0x1000000"}')
            (out / (build_region.ELF + ".elf")).touch()
            model = "kinglet-xs_pub-test-int8"
            (out / (model + "_vela.tflite")).write_bytes(b"model")
            (out / (model + "_summary_Ethos_U55_High_End_Embedded.csv")).write_text(
                "sram_memory_used,nn_macs\n1,10\n")
            (out / "parity_results.json").write_text('{"n_parity_windows": 2048}')
            calls = {}

            def run(log, *cmd, cwd=None):
                calls[log.stem] = cmd
                if log.name == "image_gen.log":
                    image.write_bytes(b"signed image")

            args = Namespace(name="test", sdk=sdk, out=out, converter_python=out / "python",
                             species=None, inputs=out / "inputs", calib=None, parity=None, dead_logit=None)
            with patch.object(build_region.shutil, "which", return_value="arm-none-eabi-gcc"), \
                    patch.object(build_region, "species_report", return_value={"classes": 2}), \
                    patch.object(build_region, "firmware", return_value=65536), patch.object(build_region, "run", run):
                build_region.build(args)
                report = json.loads((out / "report.json").read_text())
                self.assertEqual(report["image_bytes"], (out / "output.img").stat().st_size)
                self.assertEqual(report["image_limit_bytes"], build_region.MODEL_START)
                self.assertIsNone(report["parity"])
                self.assertNotIn("--parity", calls["convert"])
                self.assertIn(args.inputs / "kinglet-xs_pub.pt", calls["pack"])
                self.assertIn(args.inputs / "calib.npz", calls["prep"])

                args.inputs.mkdir()
                (args.inputs / "parity.npz").touch()
                build_region.build(args)
                self.assertIn(args.inputs / "parity.npz", calls["prep"])
                self.assertIn(out.resolve() / "parity.npz", calls["convert"])
                report = json.loads((out / "report.json").read_text())
                self.assertEqual(report["parity"]["n_parity_windows"], 2048)
