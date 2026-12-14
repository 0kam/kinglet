# Written with Claude (Anthropic) and Codex (OpenAI) under the author's direction; see README.md (Tests and demonstration data).
"""Offline tests for the common names: the bundled English table, the multilingual file (a small local fixture;
the network is never used) and the common_name column (ONNX Runtime and the decoder mocked).
Run: python -m unittest discover tests"""

import csv
import gzip
import json
import subprocess
import sys
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import kinglet
from kinglet import WIN, pack
from tests.test_analyze import FirstSamplesSession, read_csv, run_analyze


def names_file(path: Path) -> Path:
    """A multilingual names file in the released layout: '#' notes, then vocab_index, label, one column per
    language; Erithacus rubecula has a Japanese name, Turdus merula only a German one."""
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        f.write(
            "# test fixture, CC BY-SA 4.0\nvocab_index,label,de,ja\n"
            f"{ROBIN},Erithacus rubecula,Rotkehlchen,ヨーロッパコマドリ\n"
            f"{BLACKBIRD},Turdus merula,Amsel,\n"
        )
    return path


EN_INDEX, EN_LABEL = kinglet.common_names()
with gzip.open(Path(kinglet.__file__).with_name("names_en.csv.gz"), "rt", encoding="utf-8") as f:
    VOCAB_INDEX = {r["label"]: int(r["vocab_index"]) for r in csv.DictReader(f)}
ROBIN, BLACKBIRD = VOCAB_INDEX["Erithacus rubecula"], VOCAB_INDEX["Turdus merula"]


@unittest.skipUnless((Path(__file__).resolve().parents[1] / "paper/mcu/app/make_names.py").exists(),
                     "board name generator absent")
class BoardNames(unittest.TestCase):
    def test_gbif_names_need_only_released_tables(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "out").mkdir()
            names_file(directory / "out/kinglet-names-v1.csv.gz")
            japanese = directory / "japan.csv"
            japanese.write_text("ebird_species_code,japanese_name\ngoldcr1,キクイタダキ\n", encoding="utf-8")
            region = directory / "sample.csv"
            region.write_text("ebird_code,scientific_name\n"
                              "k2b3eb209b1,Erithacus rubecula\n"
                              "k0000000000,Unlisted bird\n", encoding="utf-8")
            command = [sys.executable, "-X", "utf8", "paper/mcu/app/make_names.py",
                       "kinglet/species-jp.csv", "kinglet/names_en.csv.gz", str(japanese),
                       str(region), "--gbif", "--names-dir", tmp]
            names = json.loads(subprocess.check_output(command, cwd=repo))
            self.assertEqual(names["k2b3eb209b1"], {"en": "European Robin", "ja": "ヨーロッパコマドリ",
                                                    "sci": "Erithacus rubecula"})
            self.assertEqual(names["k0000000000"], {"en": "", "ja": "", "sci": "Unlisted bird"})
            self.assertEqual(names["goldcr1"]["ja"], "キクイタダキ")


class English(unittest.TestCase):
    def test_bundled_table(self):
        self.assertEqual(EN_LABEL["Erithacus rubecula"], "European Robin")
        self.assertEqual(EN_LABEL["Bicycle_bell"], "Bicycle bell")  # sound classes: the FSD50K name, spaced
        self.assertGreater(len(EN_INDEX), 11_000)
        self.assertTrue(all(0 <= i < kinglet.VOCAB for i in EN_INDEX))

    def test_japan_list_ships_without_names(self):
        rows = pack.read_species_csv(kinglet.JP_LIST)
        self.assertEqual(len(rows), 317)
        self.assertEqual(list(rows[0]), ["ebird_code", "scientific_name", "vocab_index"])


class Languages(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.d = Path(td.name)
        patch = mock.patch.dict(os.environ, {"KINGLET_CACHE": str(self.d / "cache")})
        patch.start()
        self.addCleanup(patch.stop)

    def test_language_from_a_local_file(self):
        idx, lab = kinglet.common_names("ja", names_file(self.d / "n.csv.gz"))
        self.assertEqual(lab["Erithacus rubecula"], "ヨーロッパコマドリ")
        self.assertEqual(idx[ROBIN], "ヨーロッパコマドリ")
        self.assertEqual(lab["Turdus merula"], EN_LABEL["Turdus merula"])  # no Japanese name: English kept

    def test_file_in_the_cache(self):
        (self.d / "cache").mkdir()
        names_file(self.d / "cache" / kinglet.NAMES_FILE)
        self.assertEqual(kinglet.common_names("de")[1]["Turdus merula"], "Amsel")  # found: nothing downloaded

    def test_unknown_language(self):
        with self.assertRaises(ValueError) as cm:
            kinglet.common_names("xx", names_file(self.d / "n.csv.gz"))
        self.assertIn("the names file has: de, ja", str(cm.exception))

    def test_unavailable_file_falls_back_to_english(self):
        failed = kinglet.DownloadError("the download of X failed (no network)")
        with mock.patch.object(kinglet, "_download", side_effect=failed), self.assertWarns(UserWarning) as cm:
            _, lab = kinglet.common_names("ja")
        self.assertIn("common names in 'ja' are not available (the download of X failed", str(cm.warning))
        self.assertEqual(lab, EN_LABEL)
        with self.assertWarns(UserWarning):
            self.assertEqual(kinglet.common_names("ja", self.d / "missing.csv.gz")[1], EN_LABEL)


class Column(unittest.TestCase):
    """The common_name column of the outputs, on a toy exact pack whose classes have real Perch labels."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.d = d = Path(td.name)
        (d / "toy.onnx").touch()
        np.savez(
            d / "hp.npz",
            W=np.eye(4, dtype=np.float32),
            b=np.zeros(4, np.float32),
            labels=np.array(["Erithacus rubecula", "Turdus merula", "Aus bus", "Speech"]),
            meta="{}",
        )
        self.audio = np.zeros(WIN, np.float32)
        self.audio[:4] = np.log([0.5, 0.3, 0.15, 0.05])

    def analyze(self, species, *argv):
        pack.build_pack(self.d / "hp.npz", species, self.d / "p.npz", groups={})
        run_analyze(
            {(self.d / "rec.wav").as_posix(): self.audio},
            str(self.d / "rec.wav"),
            "--model",
            str(self.d / "toy.onnx"),
            "--pack",
            str(self.d / "p.npz"),
            "--format",
            "kinglet,birdnet",
            "--out",
            str(self.d / "res"),
            *argv,
        )
        return read_csv(self.d / "res/detections.csv"), read_csv(self.d / "res/detections.birdnet.csv")

    def test_english_by_default_and_the_list_wins(self):
        rows, birdnet = self.analyze(
            [
                {"scientific_name": "Erithacus rubecula"},
                {"scientific_name": "Turdus merula", "common_name": "My blackbird"},
                {"scientific_name": "Aus bus"},
            ]
        )
        self.assertEqual(rows[0][-1], "common_name")
        self.assertEqual([r[-1] for r in rows[1:]], ["European Robin", "My blackbird", ""])
        self.assertEqual([r[3] for r in birdnet[1:]], ["European Robin", "My blackbird", "Aus bus"])

    def test_names_option(self):
        rows, _ = self.analyze(
            [{"scientific_name": "Erithacus rubecula"}, {"scientific_name": "Turdus merula"}],
            "--names",
            "ja",
            "--names-file",
            str(names_file(self.d / "n.csv.gz")),
        )
        self.assertEqual([r[-1] for r in rows[1:]], ["ヨーロッパコマドリ", EN_LABEL["Turdus merula"]])

    def test_common_name_precedence_with_pinned_indices(self):
        names = self.d / "toy-names.csv.gz"
        with gzip.open(names, "wt", encoding="utf-8") as f:
            f.write("vocab_index,label,de\n0,Erithacus rubecula,Rotkehlchen\n1,Turdus merula,Amsel\n"
                    "2,Aus bus,Testvogel\n")
        species = [
            {"scientific_name": "Erithacus rubecula", "vocab_index": 1},
            {"scientific_name": "Unknown species", "vocab_index": 2},
            {"scientific_name": "Turdus merula", "vocab_index": 0, "common_name": "My blackbird"},
        ]
        fields, _ = pack.fold(self.d / "hp.npz", species, groups={})
        with mock.patch.object(kinglet, "VOCAB", 4), mock.patch("onnxruntime.InferenceSession", FirstSamplesSession):
            model = kinglet.Kinglet(self.d / "toy.onnx", fields, names="de", names_file=names)
        self.assertEqual(model.common_names, ["Rotkehlchen", "Testvogel", "My blackbird"])

    def test_unknown_language_is_one_line(self):
        with self.assertRaises(SystemExit) as cm:
            self.analyze(
                [{"scientific_name": "Erithacus rubecula"}],
                "--names",
                "xx",
                "--names-file",
                str(names_file(self.d / "n.csv.gz")),
            )
        self.assertIn("no names in 'xx'", str(cm.exception.code))

    def test_vocab_index_of_a_full_vocabulary_pack(self):
        """An exact pack over the 14,795-class head uses the pinned class's name for an unknown scientific name."""
        np.savez(
            self.d / "full.npz",
            W=np.zeros((kinglet.VOCAB, 4), np.float16),
            b=np.zeros(kinglet.VOCAB, np.float32),
            labels=np.array([f"L {i}" for i in range(kinglet.VOCAB)]),
            meta="{}",
        )
        fields, _ = pack.fold(
            self.d / "full.npz", [{"scientific_name": "Erithacus rubeculus", "vocab_index": ROBIN}], groups={}
        )
        with mock.patch("onnxruntime.InferenceSession", FirstSamplesSession):
            self.assertEqual(kinglet.Kinglet(self.d / "toy.onnx", fields).common_names, ["European Robin"])


if __name__ == "__main__":
    unittest.main()
