# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""Offline tests for build-pack (eBird API and ONNX trunk mocked). Run: python -m unittest discover tests"""

import contextlib
import csv
import io
import json
import os
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from kinglet import Kinglet, cli, pack

KEY = "secret-ebird-key"
TOY = Path(__file__)  # stands for a model file: the ONNX Runtime session is mocked
TAXA = {
    "aaa1": {"speciesCode": "aaa1", "sciName": "Aus bus", "category": "species"},
    "ccc1": {"speciesCode": "ccc1", "sciName": "Cus novus", "category": "species"},  # not in vocab
    "duck1": {"speciesCode": "duck1", "sciName": "Anas sp.", "category": "spuh"},
}


def fake_ebird(spplist: list[str], calls: list):
    """urlopen stand-in serving a region list and the taxonomy of the codes in TAXA."""

    def urlopen(req, timeout=None):
        calls.append(req)
        url = urllib.parse.urlsplit(req.full_url)
        if url.path.startswith("/v2/product/spplist/"):
            body = spplist
        else:
            codes = urllib.parse.parse_qs(url.query)["species"][0].split(",")
            body = [TAXA.get(c, {"speciesCode": c, "sciName": f"Genus {c}", "category": "species"})
                    for c in codes if c != "gone1"]
        return io.BytesIO(json.dumps(body).encode())

    return urlopen


class FeatureSession:
    """onnxruntime.InferenceSession stand-in for a trunk whose feature is its input."""

    def __init__(self, *args, **kwargs):
        pass

    def get_inputs(self):
        return [SimpleNamespace(name="waveform")]

    def get_outputs(self):
        return [SimpleNamespace(name="embedding"), SimpleNamespace(name="feature")]

    def run(self, _, feeds):
        x = feeds["waveform"]
        return np.ones((len(x), 1536), np.float32), x  # the embedding is not under test; non-zero for L2 normalisation


def run_cli(*argv: str) -> str:
    out = io.StringIO()
    with mock.patch("sys.argv", ["kinglet", *argv]), contextlib.redirect_stdout(out):
        cli.main()
    return out.getvalue()


class FetchRegionSpecies(unittest.TestCase):
    def test_happy_path(self):
        calls = []
        with mock.patch("urllib.request.urlopen", fake_ebird(["aaa1", "duck1", "ccc1", "gone1"], calls)):
            rows = pack.fetch_region_species("US-CA", KEY)
        self.assertEqual(rows, [{"ebird_code": "aaa1", "scientific_name": "Aus bus"},
                                {"ebird_code": "ccc1", "scientific_name": "Cus novus"},
                                {"ebird_code": "gone1", "scientific_name": ""}])
        self.assertEqual(calls[0].full_url, "https://api.ebird.org/v2/product/spplist/US-CA")
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(c.get_header("X-ebirdapitoken") == KEY for c in calls))

    def test_chunked_taxonomy(self):
        codes = [f"sp{i:03d}" for i in range(450)]
        calls = []
        with mock.patch("urllib.request.urlopen", fake_ebird(codes, calls)):
            rows = pack.fetch_region_species("CR", KEY)
        self.assertEqual([r["ebird_code"] for r in rows], codes)
        self.assertEqual(rows[449]["scientific_name"], "Genus sp449")
        sizes = [len(urllib.parse.parse_qs(urllib.parse.urlsplit(c.full_url).query)["species"][0].split(","))
                 for c in calls[1:]]
        self.assertEqual(sizes, [200, 200, 50])


class CompactPackScores(unittest.TestCase):
    def test_hand_computed_scores(self):
        """Compact pack, Eq. (S3) of the paper: p_k = exp(z_k) / (sum over pack rows exp(z_j) + exp(o));
        "other" not returned."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "compact.npz"
            # rows: two species, one group member, "other"; feature (1, 0) gives logits log(2, 1, 1, 4)
            np.savez(path, W=np.array([[np.log(2), 0], [0, 0], [0, 0], [np.log(4), 0]], np.float32),
                     b=np.zeros(4, np.float32), codes=np.array(["aaa1", "bbb1", "Speech", "other"]), n_species=2,
                     scientific_name=np.array(["Aus bus", "Bus cus"]), japanese_name=np.array(["", ""]),
                     groups=json.dumps({"human_voice": ["Speech"]}), group_thresholds=json.dumps({"human_voice": 0.1}),
                     meta="{}")
            with mock.patch("onnxruntime.InferenceSession", FeatureSession):
                m = Kinglet(TOY, path)
        _, scores, groups = m.run(np.array([[1, 0], [0, 1]], np.float32))
        np.testing.assert_allclose(scores, [[2 / 8, 1 / 8], [1 / 4, 1 / 4]], rtol=1e-6)
        np.testing.assert_allclose(groups["human_voice"], [1 / 8, 1 / 4], rtol=1e-6)
        self.assertEqual(m.classes, [("aaa1", "Aus bus", ""), ("bbb1", "Bus cus", "")])
        self.assertEqual(m.groups, {"human_voice": 0.1})


class SpeciesCsv(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.path = Path(td.name) / "species.csv"

    def test_excel_utf8_with_scientific_names_only(self):
        """Excel's 'CSV UTF-8' starts with a byte-order mark; a list may carry scientific names only."""
        self.path.write_bytes("scientific_name,japanese_name\nAus bus,ウグイス\n".encode("utf-8-sig"))
        self.assertEqual(pack.read_species_csv(self.path),
                         [{"scientific_name": "Aus bus", "japanese_name": "ウグイス"}])

    def test_missing_column(self):
        self.path.write_text("species,code\nAus bus,aaa1\n", encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            pack.read_species_csv(self.path)
        self.assertIn("needs a scientific_name column (found: species, code)", str(cm.exception))

    def test_empty_and_header_only(self):
        for content, msg in (("", "needs a scientific_name column (found: an empty file)"),
                             ("scientific_name,ebird_code\n", "has no species")):
            self.path.write_text(content, encoding="utf-8")
            with self.assertRaises(ValueError) as cm:
                pack.read_species_csv(self.path)
            self.assertIn(msg, str(cm.exception))

    def test_not_utf8(self):
        self.path.write_bytes("scientific_name,japanese_name\nAus bus,ウグイス\n".encode("cp932"))
        with self.assertRaises(ValueError) as cm:
            pack.read_species_csv(self.path)
        self.assertIn("save it as 'CSV UTF-8'", str(cm.exception))


class BuildPackRegion(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)
        groups, _ = pack.default_groups()
        labels = ["Aus bus", "Genus zzz"] + [m for ms in groups.values() for m in ms]
        rng = np.random.default_rng(0)
        self.headpack = self.tmp / "hp.npz"
        np.savez(self.headpack, W=rng.normal(size=(len(labels), 4)).astype(np.float32),
                 b=np.zeros(len(labels), np.float32), labels=np.array(labels),
                 calib_h=rng.normal(size=(40, 4)).astype(np.float32),
                 calib_is_holdout=np.arange(40) % 2 == 0, meta=json.dumps({}))

    def hp(self) -> dict:
        with np.load(self.headpack) as z:
            return dict(z)

    def test_no_group_rows(self):
        out = self.tmp / "species_only.npz"
        pack.build_pack(self.headpack, [{"ebird_code": "aaa1", "scientific_name": "Aus bus"}], out, groups={})
        p = pack.load_pack(out)
        self.assertEqual([str(c) for c in p["codes"]], ["aaa1", "other"])
        self.assertEqual(p["groups"], {})

    def test_training_checkpoint_path_does_not_change_compact_pack(self):
        src = self.hp()
        species = [{"scientific_name": "Aus bus"}]
        packs = []
        for i, ckpt in enumerate(("/private/training/best.pt", r"C:\training\best.pt", None)):
            metadata = {"backbone": "test"}
            if ckpt:
                metadata["ckpt"] = ckpt
            np.savez(self.headpack, **(src | {"meta": json.dumps(metadata)}))
            dst = self.tmp / f"pack{i}.npz"
            pack.build_pack(self.headpack, species, dst, groups={}, compact=True)
            self.assertEqual(pack.load_pack(dst)["meta"]["headpack_meta"], {"backbone": "test"})
            packs.append(dst.read_bytes())
        self.assertEqual(len(set(packs)), 1)

    def test_region_keeps_unresolved_code(self):
        out = self.tmp / "region.npz"
        with mock.patch("urllib.request.urlopen", fake_ebird(["aaa1", "gone1"], [])):
            stdout = run_cli("build-pack", "--headpack", str(self.headpack), "--region", "CR",
                             "--ebird-key", KEY, "--out", str(out))
        self.assertIn("1 species not in the Perch vocabulary (dead rows, never detected): gone1", stdout)
        p = pack.load_pack(out)
        self.assertEqual(p["cols"][:2].tolist(), [0, len(p["W"]) - 1])
        saved = pack.read_species_csv(out.with_suffix(".species.csv"))
        self.assertEqual(pack.fold(self.headpack, saved)[1]["unmatched"], ["gone1"])

    def test_omitted_optional_csv_cells_round_trip(self):
        path, out = self.tmp / "species.csv", self.tmp / "pack.npz"
        path.write_text("scientific_name,common_name,japanese_name\nAus bus\n", encoding="utf-8")
        pack.build_pack(self.headpack, pack.read_species_csv(path), out)
        p = pack.load_pack(out)
        self.assertEqual((p["common_name"].tolist(), p["japanese_name"].tolist()), ([""], [""]))

    def test_compact_full_vocabulary_has_dead_other(self):
        fields, report = pack.fold(self.headpack, species=None, compact=True)
        self.assertLess(report["prob_err_max"], 1e-6)
        np.testing.assert_array_equal(fields["W"][-1], 0)
        self.assertEqual(fields["b"][-1], pack.DEAD_BIAS)

    def test_unmatched_species_excluded_at_zero_threshold(self):
        species = [{"ebird_code": "gone1", "vocab_index": -1}, {"scientific_name": "Aus bus"}]
        hp = self.hp()
        hp["b"][0] = -1000  # a real species may also have a probability that rounds to zero
        np.savez(self.headpack, **hp)
        for compact in (False, True):
            with self.subTest(compact=compact), mock.patch("onnxruntime.InferenceSession", FeatureSession), \
                    mock.patch("kinglet.stream", return_value=[(np.array([0.]), np.zeros((1, 4), np.float32))]):
                fields, _ = pack.fold(self.headpack, species, groups={}, compact=compact)
                result = Kinglet(TOY, fields).analyze("rec.wav", top_k=2, min_score=0)
                self.assertEqual([d["label"] for d in result.detections], ["Aus bus"])

    def test_region_builds_pack_and_species_csv(self):
        out = self.tmp / "my_region.npz"
        with mock.patch("urllib.request.urlopen", fake_ebird(["aaa1", "duck1", "ccc1"], [])), \
                mock.patch.dict(os.environ, {"EBIRD_API_KEY": KEY}):
            stdout = run_cli("build-pack", "--headpack", str(self.headpack), "--region", "US-CA",
                             "--out", str(out))
        self.assertNotIn(KEY, stdout)
        self.assertIn("WARNING: 1 species not in the Perch vocabulary (dead rows, never detected): ccc1", stdout)
        with (self.tmp / "my_region.species.csv").open() as f:
            self.assertEqual(list(csv.DictReader(f)), [{"ebird_code": "aaa1", "scientific_name": "Aus bus"},
                                                        {"ebird_code": "ccc1", "scientific_name": "Cus novus"}])
        p = pack.load_pack(out)
        self.assertEqual(p["n_species"], 2)
        self.assertEqual(p["meta"]["unmatched"], ["ccc1"])

    def test_exact_pack_is_the_full_softmax(self):
        # pack rows deliberately out of vocabulary order; the two unmatched species are dead rows
        species = [{"ebird_code": "ccc1", "scientific_name": "Cus novus"},
                   {"ebird_code": "aaa1", "scientific_name": "Aus bus"},
                   {"ebird_code": "ddd1", "scientific_name": "Dus novus"}]
        pack.build_pack(self.headpack, species, self.tmp / "exact.npz")
        run_cli("build-pack", "--headpack", str(self.headpack), "--species", str(self._csv(species)),
                "--out", str(self.tmp / "compact.npz"), "--compact")
        hp = self.hp()
        labels = [str(n) for n in hp["labels"]]
        h = 3 * np.random.default_rng(1).normal(size=(9, 4)).astype(np.float32)
        lg = h.astype(np.float64) @ hp["W"].astype(np.float64).T + hp["b"]
        ref = np.exp(lg - lg.max(1, keepdims=True))
        ref /= ref.sum(1, keepdims=True)
        with mock.patch("onnxruntime.InferenceSession", FeatureSession):
            exact, compact = Kinglet(TOY, self.tmp / "exact.npz"), Kinglet(TOY, self.tmp / "compact.npz")
        _, scores, groups = exact.run(h)
        np.testing.assert_allclose(scores[:, 1], ref[:, labels.index("Aus bus")], rtol=1e-5, atol=1e-9)
        self.assertTrue((scores[:, [0, 2]] == 0).all())
        for g, members in pack.default_groups()[0].items():
            np.testing.assert_allclose(groups[g], ref[:, [labels.index(m) for m in members]].sum(1),
                                       rtol=1e-5, atol=1e-9)
        # the compact pack keeps its own layout (listed rows + "other") and the same outputs
        self.assertIsNone(compact.cols)
        self.assertEqual(len(compact.W), len(pack.load_pack(self.tmp / "compact.npz")["codes"]))
        _, c_scores, c_groups = compact.run(h)
        self.assertEqual(c_scores.shape, scores.shape)
        self.assertEqual(c_groups.keys(), groups.keys())

    def _csv(self, rows: list[dict]) -> Path:
        path = self.tmp / "species.csv"
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, ["ebird_code", "scientific_name"])
            w.writeheader()
            w.writerows(rows)
        return path

    def test_compact_equals_exact_when_other_is_exact(self):
        # one class outside the pack: its logit is the exact out-of-pack logsumexp and is linear in the
        # feature, so an unpenalised ridge recovers it and the compact pack must give the exact scores
        groups = pack.default_groups()[0]
        hp = self.hp()
        labels = [str(n) for n in hp["labels"]]
        species = [{"ebird_code": "aaa1", "scientific_name": "Aus bus"},
                   {"ebird_code": "ddd1", "scientific_name": "Dus novus"}]  # "Genus zzz" stays out of the pack
        pack.build_pack(self.headpack, species, self.tmp / "exact.npz", groups=groups)
        report = pack.build_pack(self.headpack, species, self.tmp / "compact.npz", groups=groups,
                                 ridge_lambda=0.0, compact=True)
        self.assertLess(report["prob_err_max"], 1e-5)
        p = pack.load_pack(self.tmp / "compact.npz")
        np.testing.assert_allclose(p["W"][-1], hp["W"][labels.index("Genus zzz")], atol=1e-4)
        np.testing.assert_array_equal(p["W"][0], hp["W"][labels.index("Aus bus")])  # listed rows are sliced
        self.assertEqual(p["b"][1], pack.DEAD_BIAS)  # unmatched species: dead row
        h = 3 * np.random.default_rng(2).normal(size=(9, 4)).astype(np.float32)
        with mock.patch("onnxruntime.InferenceSession", FeatureSession):
            exact, compact = Kinglet(TOY, self.tmp / "exact.npz"), Kinglet(TOY, self.tmp / "compact.npz")
        (_, s_exact, g_exact), (_, s_compact, g_compact) = exact.run(h), compact.run(h)
        np.testing.assert_allclose(s_compact, s_exact, atol=1e-5)
        self.assertTrue((s_compact[:, 1] == 0).all())
        for g in groups:
            np.testing.assert_allclose(g_compact[g], g_exact[g], atol=1e-5)

    def test_all_classes_without_a_list(self):
        """species=None: every vocabulary class outside the sound groups, scored by the full softmax."""
        fields, report = pack.fold(self.headpack)
        groups = pack.default_groups()[0]
        hp = self.hp()
        labels = [str(n) for n in hp["labels"]]
        members = {m for ms in groups.values() for m in ms}
        self.assertEqual([str(c) for c in fields["codes"][: fields["n_species"]]],
                         [n for n in labels if n not in members])
        self.assertEqual(report["unmatched"], [])
        h = 3 * np.random.default_rng(3).normal(size=(5, 4)).astype(np.float32)
        lg = h.astype(np.float64) @ hp["W"].astype(np.float64).T + hp["b"]
        ref = np.exp(lg - lg.max(1, keepdims=True))
        ref /= ref.sum(1, keepdims=True)
        with mock.patch("onnxruntime.InferenceSession", FeatureSession):
            m = Kinglet(TOY, fields)
        _, scores, _ = m.run(h)
        np.testing.assert_allclose(scores, ref[:, [labels.index(n) for n in ("Aus bus", "Genus zzz")]],
                                   rtol=1e-5, atol=1e-9)
        self.assertEqual(m.classes[0], ("Aus bus", "Aus bus", ""))

    def test_common_name_is_kept(self):
        with mock.patch("onnxruntime.InferenceSession", FeatureSession):
            m = Kinglet(TOY, pack.fold(self.headpack, [{"ebird_code": "aaa1", "scientific_name": "Aus bus",
                                                        "common_name": "Common Aus"}])[0])
        self.assertEqual(m.common_names, ["Common Aus"])

    def test_species_rows_are_cleaned(self):
        """Spaces stripped, missing codes filled, the same class listed twice kept once (it would take two top-k
        places and give every detection twice), out-of-range indices refused."""
        fields, report = pack.fold(self.headpack, [{"scientific_name": " Aus bus "}, {"scientific_name": "Genus zzz"},
                                                   {"ebird_code": "aaa1", "scientific_name": "x", "vocab_index": "0"}])
        self.assertEqual([str(c) for c in fields["codes"][: fields["n_species"]]], ["Aus bus", "Genus zzz"])
        self.assertEqual((report["unmatched"], report["duplicates"]), ([], ["aaa1"]))
        for bad in ("99999", "-2", "one"):
            with self.assertRaises(ValueError) as cm:
                pack.fold(self.headpack, [{"ebird_code": "aaa1", "scientific_name": "Aus bus", "vocab_index": bad}])
            self.assertIn("vocab_index", str(cm.exception))
        self.assertEqual(pack.fold(self.headpack, [])[0]["n_species"], 0)  # an empty list folds to no species

    def test_vocab_index_minus_one_is_reported(self):
        species = [{"ebird_code": "aaa1", "scientific_name": "Aus bus", "vocab_index": "0"},
                   {"ebird_code": "macbus1", "scientific_name": "Aus bus", "vocab_index": "-1"}]
        report = pack.build_pack(self.headpack, species, self.tmp / "p.npz")
        self.assertEqual(report["unmatched"], ["macbus1"])

    def test_taxonomy_match_preserves_list_names_and_pinned_indices(self):
        old, current = "Emberiza schoeniclus", "Schoeniclus schoeniclus"
        hp = self.hp()
        hp["labels"] = np.array([old, "Numenius phaeopus", *hp["labels"][2:]])
        np.savez(self.headpack, **hp)
        source, out = self.tmp / "list.csv", self.tmp / "pack.npz"
        source.write_text("ebird_code,scientific_name,vocab_index\n"
                          f"reebun,{current},\nold,{old},\npinned,{current},-1\n"
                          "whimbr3,Numenius hudsonicus,\n")
        for compact in ((), ("--compact",)):
            with self.subTest(compact=bool(compact)):
                stdout = run_cli("build-pack", "--headpack", str(self.headpack), "--species", str(source),
                                 "--out", str(out), *compact)
                self.assertIn(f"Matched through taxonomy synonyms: reebun ({current} -> {old})", stdout)
                p = pack.load_pack(out)
                self.assertEqual(p["codes"][:3].tolist(), ["reebun", "pinned", "whimbr3"])
                self.assertEqual(p["scientific_name"].tolist(), [current, current, "Numenius hudsonicus"])
                self.assertEqual(p["meta"]["taxonomy_matches"],
                                 [{"ebird_code": "reebun", "scientific_name": current, "class_name": old}])
                self.assertEqual(p["meta"]["duplicates"], ["old"])
                self.assertEqual(p["meta"]["unmatched"], ["pinned", "whimbr3"])
                if compact:
                    np.testing.assert_array_equal(p["W"][0], hp["W"][0])
                else:
                    self.assertEqual(p["cols"][0], 0)
        # A head with the current name matches it directly, even when the input is a previous build's CSV.
        rows, indices, _, _ = pack.species_rows([{"scientific_name": current, "class_name": old}],
                                               {old: 0, current: 1})
        self.assertEqual(indices.tolist(), [1])
        self.assertNotIn("class_name", rows[0])

    def test_missing_key(self):
        env = {k: v for k, v in os.environ.items() if k != "EBIRD_API_KEY"}
        with mock.patch.dict(os.environ, env, clear=True), self.assertRaises(SystemExit) as cm:
            run_cli("build-pack", "--headpack", str(self.headpack), "--region", "CR",
                    "--out", str(self.tmp / "x.npz"))
        self.assertIn("https://ebird.org/api/keygen", str(cm.exception.code))

    def test_species_and_region_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as cm:
            run_cli("build-pack", "--headpack", str(self.headpack), "--species", "s.csv",
                    "--region", "CR", "--out", str(self.tmp / "x.npz"))
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("not allowed with argument", err.getvalue())


if __name__ == "__main__":
    unittest.main()
