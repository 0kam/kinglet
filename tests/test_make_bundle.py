"""The board kit builder checks inputs and the destination before replacing any files."""

import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "paper/mcu/kit/make_bundle.py"
JAPAN_MODEL = "kinglet-xs_pub-jp-int8_vela.tflite"


@unittest.skipUnless(SCRIPT.is_file(), "board kit builder absent")
class MakeBundleTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "xmodem").mkdir()
        (self.root / "models").mkdir()
        self.japan_model = self.root / "models" / JAPAN_MODEL
        self.japan_model.touch()
        for name in ("board.img", "zephyr.uf2", "zephyr.hex", "LICENSE",
                     "xmodem/xmodem_send.py", "xmodem/requirements.txt"):
            (self.root / name).touch()
        (self.root / "xmodem/xmodem_send.py").write_text(
            'if __name__ == "__main__":\n    ret = xmodem_send_bin()\n    reboot()\n', encoding="utf-8")
        self.args = [str(SCRIPT), "--board-image", str(self.root / "board.img"),
                     "--xiao-build", temp.name, "--sdk", temp.name]

    def test_flash_finds_one_bundled_vela_model(self):
        flash = shutil.copy(SCRIPT.with_name("flash_board.py"), self.root)
        (self.root / "uncompiled.tflite").touch()
        japan, germany = "kinglet-xs_pub-jp-int8_vela.tflite", "kinglet-xs_pub-de-int8_vela.tflite"
        for models in ((), (japan,), (germany,), (japan, germany)):
            with self.subTest(models=models), patch.object(sys, "argv", [flash, "--port", "TEST"]), \
                    patch("subprocess.call", return_value=0) as send:
                for name in models:
                    (self.root / name).touch()
                with self.assertRaises(SystemExit) as result:
                    runpy.run_path(flash, run_name="__main__")
                if len(models) == 1:
                    self.assertEqual(result.exception.code, 0)
                    self.assertIn(f"--model={models[0]} 0xB7B000 0x00000", send.call_args.args[0])
                    self.assertTrue(send.call_args.kwargs["cwd"].samefile(self.root))
                else:
                    self.assertIn(f"found {len(models)}", str(result.exception))
                    send.assert_not_called()
                for name in models:
                    (self.root / name).unlink()

        with patch.object(sys, "argv", [flash, "--port", "TEST", "--image-only"]), \
                patch("subprocess.call", return_value=0) as send, self.assertRaises(SystemExit) as result:
            runpy.run_path(flash, run_name="__main__")
        self.assertEqual(result.exception.code, 0)
        self.assertFalse(any(arg.startswith("--model=") for arg in send.call_args.args[0]))

    def test_bundled_sender_stops_on_failed_transfer(self):
        out = self.root / "test-kit"
        args = [*self.args, "--model", str(self.japan_model), "--out", str(out)]
        with patch.object(sys, "argv", args), patch("builtins.print"), \
                patch("subprocess.check_call", side_effect=lambda cmd: Path(cmd[-1]).write_bytes(b"dfu")):
            runpy.run_path(str(SCRIPT), run_name="__main__")
        sender = str(out / "xmodem_send.py")
        state = {"xmodem_send_bin": lambda: False, "reboot": lambda: self.fail("unexpected reboot")}
        with self.assertRaisesRegex(SystemExit, "Transfer failed"):
            runpy.run_path(sender, init_globals=state, run_name="__main__")
        called = []
        state = {"xmodem_send_bin": lambda: True, "reboot": lambda: called.append(True)}
        runpy.run_path(sender, init_globals=state, run_name="__main__")
        self.assertEqual(called, [True])
        self.assertNotIn("SystemExit", (self.root / "xmodem/xmodem_send.py").read_text())

    def test_refusal_preserves_output(self):
        for earlier_bundle in (False, True):
            with self.subTest(earlier_bundle=earlier_bundle):
                out = self.root / ("bundle" if earlier_bundle else "unrelated")
                out.mkdir()
                (out / "keep").touch()
                if earlier_bundle:
                    (out / "SHA256SUMS").touch()
                    (self.root / "xmodem/requirements.txt").unlink()
                result = subprocess.run([sys.executable, *self.args, "--model", self.japan_model, "--out", out],
                                        capture_output=True, text=True,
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
        with patch.object(sys, "argv", [*self.args, "--model", str(self.japan_model), "--out", str(out)]):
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

    def test_regional_kit_contains_matching_files_and_instructions(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        germany_model = "kinglet-xs_pub-de-int8_vela.tflite"
        (self.root / "models" / germany_model).write_bytes(b"regional model")
        species = Path("input.csv")
        species.write_bytes(b"ebird_code,scientific_name,model_row,no_class\r\n"
                            b"eurrob1,Erithacus rubecula,0,0\r\nreebun,Emberiza schoeniclus,1,1\r\n")
        for source in (None, "ebird", "custom"):
            model = germany_model if source else JAPAN_MODEL
            folder = "kinglet-board-kit-de" if source else "kinglet-board-kit"
            args = [*self.args, "--model", str(self.root / "models" / model)]
            if source:
                args.extend(["--region", "de", "--species-csv", str(species), "--list-source", source])
            with self.subTest(model=model, source=source), patch.object(sys, "argv", args), \
                    patch("subprocess.check_call", side_effect=lambda cmd: Path(cmd[-1]).write_bytes(b"dfu")), \
                    patch("builtins.print"):
                runpy.run_path(str(SCRIPT), run_name="__main__")
                with zipfile.ZipFile(folder + ".zip") as kit:
                    expected = {"README.md", "flash_board.py", "assembled.jpg", "NOTICE", "SHA256SUMS",
                                "grove_kinglet_xs.img", model, "xiao_kinglet.uf2", "xiao_kinglet_dfu.zip",
                                "xmodem_send.py", "requirements.txt", "LICENSE.apache-2.0", "LICENSE.himax-sdk", "LICENSE.newlib",
                                "app/index.html", "app/app.mjs", "app/parse.mjs", "app/names.json"}
                    if model == germany_model:
                        expected.add("species.csv")
                    self.assertEqual({entry.filename for entry in kit.infolist() if not entry.is_dir()},
                                     {f"{folder}/{name}" for name in expected})
                    readme = kit.read(f"{folder}/README.md").decode()
                    notice = kit.read(f"{folder}/NOTICE").decode()
                    self.assertIn(model, readme)
                    self.assertIn(model, notice)
                    for document in (readme, notice):
                        self.assertNotIn("{list_terms}", document)
                        self.assertNotIn("{licensed_model}", document)
                        self.assertEqual("base model" in document, source == "ebird")
                        self.assertEqual("user-supplied species list" in document, source == "custom")
                        for phrase in ("https://ebird.org/", "non-commercial use",
                                       "https://www.birds.cornell.edu/home/ebird-api-terms-of-use/",
                                       "https://www.birds.cornell.edu/home/ebird-data-access-terms-of-use/"):
                            self.assertEqual(phrase in document, source == "ebird", phrase)
                    self.assertIn("The column `code` holds eBird species codes", readme)
                    if source == "ebird":
                        for phrase in ("species.csv", "species code table in the Grove image", "regional model outputs",
                                       "underlying model", "no commercial rights over eBird data or derived products",
                                       "Cornell Lab of Ornithology for prior written permission"):
                            self.assertIn(phrase, " ".join(notice.split()))
                    self.assertIn("python flash_board.py", readme.splitlines())
                    if model == JAPAN_MODEL:
                        self.assertIn("The model knows 317 bird species of Japan.", readme)
                    else:
                        self.assertIn("The list for Germany contains 2 bird species.", readme)
                        self.assertIn("no_class=1", readme)
                        self.assertNotIn(JAPAN_MODEL, readme)
                        self.assertEqual(kit.read(f"{folder}/species.csv"), species.read_bytes())
                        self.assertEqual(kit.read(f"{folder}/{model}"), b"regional model")

    def gbif_inputs(self):
        kit = self.root / "paper/mcu/kit"
        shutil.copytree(SCRIPT.parent, kit)
        app = kit.parent / "app"
        app.mkdir()
        for name in ("index.html", "app.mjs", "parse.mjs"):
            (app / name).touch()
        species = self.root / "species.csv"
        species.write_text("ebird_code,scientific_name,model_row,no_class,class_name\n"
                           "k2b3eb209b1,Erithacus rubecula,0,0,Erithacus rubecula\n"
                           "ka278faef93,Emberiza schoeniclus,1,1,\n", encoding="utf-8")
        catalog = {
            "k2b3eb209b1": {"en": "European Robin", "ja": "ヨーロッパコマドリ", "sci": "Erithacus rubecula"},
            "ka278faef93": {"en": "Common Reed Bunting", "ja": "", "sci": "Emberiza schoeniclus"},
            "k293f35f341": {"en": "Great Tit", "ja": "", "sci": "Parus major"},
            "eurrob1": {"en": "European Robin", "ja": "", "sci": "Erithacus rubecula"},
        }
        names = app / "names.json"
        names.write_text(json.dumps(catalog), encoding="utf-8")
        model = self.root / "models" / "de_vela.tflite"
        model.touch()
        args = [str(kit / SCRIPT.name), *self.args[1:], "--model", str(model), "--region", "de",
                "--species-csv", str(species), "--list-source", "gbif", "--out", str(self.root / "de")]
        return args, species, names

    def test_gbif_kit_bundles_regional_names_and_credits(self):
        args, species, names = self.gbif_inputs()
        catalog = json.loads(names.read_text(encoding="utf-8"))
        with patch.object(sys, "argv", args), patch("builtins.print"), \
                patch("subprocess.check_call", side_effect=lambda cmd: Path(cmd[-1]).write_bytes(b"dfu")):
            runpy.run_path(args[0], run_name="__main__")
        with zipfile.ZipFile(self.root / "de.zip") as kit:
            self.assertEqual(kit.read("de/species.csv"), species.read_bytes())
            bundled = kit.read("de/app/names.json")
            self.assertEqual(json.loads(bundled), {k: catalog[k] for k in ("k2b3eb209b1", "ka278faef93")})
            self.assertIn(hashlib.sha256(bundled).hexdigest() + "  app/names.json",
                          kit.read("de/SHA256SUMS").decode().splitlines())
            readme = kit.read("de/README.md").decode()
            self.assertIn("The column `code` holds Kinglet IDs", readme)
            self.assertIn("legacy `ebird_code` column of `species.csv`", readme)
            for document in (readme, kit.read("de/NOTICE").decode()):
                document = " ".join(document.split())
                for credit in ("Imani et al. (2026)", "EOD – eBird Observation Dataset", "Cornell Lab of Ornithology",
                               "https://doi.org/10.15468/aomfnb", "GBIF.org on 14 December 2026",
                               "Records through 2025", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/",
                               "Kinglet names-v1", "https://github.com/0kam/kinglet/releases/tag/names-v1",
                               "CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/", "Apache License"):
                    self.assertIn(credit, document)
                for phrase in ("eBird species codes", "eBird API", "non-commercial", "user-supplied species list"):
                    self.assertNotIn(phrase, document)
        self.assertEqual(json.loads(names.read_text(encoding="utf-8")), catalog)

    def test_gbif_rejects_invalid_ids_and_incomplete_names(self):
        args, species, names = self.gbif_inputs()
        rows = species.read_text(encoding="utf-8")
        catalog = json.loads(names.read_text(encoding="utf-8"))
        code = "ka278faef93"  # Coverage includes no_class=1.
        for csv_input, entries, error in (
            (rows.replace("k2b3eb209b1", "eurrob1"), catalog, "expected Kinglet ID"),
            (rows.replace("Erithacus rubecula,", "Erithacus rubecula ,"), catalog, "expected Kinglet ID"),
            (rows + rows.splitlines(keepends=True)[1], catalog, "duplicate Kinglet ID"),
            (rows, {k: v for k, v in catalog.items() if k != code}, code),
            (rows, {**catalog, code: catalog["k2b3eb209b1"]}, code),
            (rows, {**catalog, code: {"sci": "Emberiza schoeniclus", "en": ""}}, code),
        ):
            with self.subTest(csv_input=csv_input, entry=entries.get(code)):
                species.write_text(csv_input, encoding="utf-8")
                names.write_text(json.dumps(entries), encoding="utf-8")
                result = subprocess.run([sys.executable, *args], capture_output=True, text=True,
                                        env={**os.environ, "PATH": str(self.root)})
                self.assertEqual(result.returncode, 2)
                self.assertIn(error, result.stderr.splitlines()[-1])
                self.assertFalse((self.root / "de.zip").exists())

    def test_region_requires_source_and_species_csv_with_no_class(self):
        species = self.root / "species.csv"
        species.write_text("ebird_code,scientific_name\neurrob1,Erithacus rubecula\n")
        regional = ["--region", "de", "--species-csv", species]
        for options, message in ((["--region", "de"], "--species-csv"),
                                 (["--species-csv", species], "--region"),
                                 (["--list-source", "ebird"], "--region"),
                                 (regional, "--list-source"),
                                 ([*regional, "--list-source", "other"], "invalid choice"),
                                 ([*regional, "--list-source", "custom"], "no_class")):
            with self.subTest(options=options):
                result = subprocess.run([sys.executable, *self.args, "--model", self.japan_model, *options],
                                        cwd=self.root, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr.splitlines()[-1])
                self.assertFalse((self.root / "kinglet-board-kit-de.zip").exists())
