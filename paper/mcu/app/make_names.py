# Written with Claude (Anthropic) and Codex (OpenAI) under the author's direction; see paper/README.md.
"""Build the board page's English, Japanese and scientific names by board ID.

From the repository root:
  python paper/mcu/app/make_names.py kinglet/species-jp.csv kinglet/names_en.csv.gz \
      paper/data_prep/species/species_list.csv [REGION.csv ...] > paper/mcu/app/names.json
For additional regions, --names-dir points to the src/ and out/ of names/build_names.py.
For GBIF lists use --gbif. Only the released names table in out/ is needed for that route.
"""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "kinglet"), str(ROOT / "paper")]
from _names import _read_names, _row_common_name  # noqa: E402
from common.config import DISTILL_ROOT  # noqa: E402
from names.build_names import birdnet_rows, ioc_names, perch_classes  # noqa: E402


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def gbif_names(regions, english, japanese):
    """Use each list's own identifiers. Fall back to the scientific name on the page."""
    result = {}
    for path in regions:
        for row in csv_rows(path):
            code, sci = row["ebird_code"].strip(), row["scientific_name"].strip()
            if not code or not sci:
                raise ValueError(f"{path}: missing board ID or scientific name")
            if code in result and result[code]["sci"] != sci:
                raise ValueError(f"{path}: conflicting names for {code}")
            result[code] = {"en": english.get(sci, ""), "ja": japanese.get(sci, ""), "sci": sci}
    return dict(sorted(result.items()))


def regional_names(regions, names_dir, english, japan_codes, gbif=False):
    src = names_dir / "src"
    with gzip.open(names_dir / "out/kinglet-names-v1.csv.gz", "rt", encoding="utf-8") as f:
        japanese = _read_names(f, "ja")

    if gbif:
        entries = gbif_names(regions, english[1], japanese[1])
        if entries.keys() & japan_codes.keys():
            raise ValueError("a GBIF ID conflicts with a Japan code")
        return entries

    indices = {r["ebird"]: r["index"] for r in perch_classes(src) if r["ebird"]}
    # The regional checklists also include species added or split after Perch's taxonomy.
    birdnet, _ = birdnet_rows(src)
    tax = {r["ebird_code"]: r for r in birdnet if r["ebird_code"]}
    ioc, _ = ioc_names(src)
    result = {}
    for path in regions:
        for row in csv_rows(path):
            code, sci = row["ebird_code"].strip(), row["scientific_name"].strip()
            if code in japan_codes:
                continue
            taxon = tax.get(code, {})
            sci = sci or taxon.get("scientific_name", "")
            idx = indices.get(code, -1)
            en = (row.get("common_name") or taxon.get("common_name_en")
                  or _row_common_name("", sci, idx, *english) or ioc.get(sci))
            if not en or not sci:
                raise ValueError(f"{path}: supply common_name and scientific_name for {code}")
            entry = {"en": en, "ja": _row_common_name("", sci, idx, *japanese), "sci": sci}
            if code in result and result[code] != entry:
                raise ValueError(f"{path}: conflicting names for {code}")
            result[code] = entry
    return dict(sorted(result.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species_jp", type=Path)
    parser.add_argument("names_en", type=Path)
    parser.add_argument("japanese_csv", type=Path, help="ebird_species_code, japanese_name")
    parser.add_argument("regions", type=Path, nargs="*", help="regional species CSVs")
    parser.add_argument("--names-dir", type=Path, default=DISTILL_ROOT / "names_v1")
    parser.add_argument("--gbif", action="store_true", help="regional CSVs use Kinglet IDs and GBIF scientific names")
    args = parser.parse_args()
    with gzip.open(args.names_en, "rt", encoding="utf-8") as f:
        english = _read_names(f, "common_name")
    japanese = {r["ebird_species_code"]: r["japanese_name"] for r in csv_rows(args.japanese_csv)}
    names = {}
    for row in sorted(csv_rows(args.species_jp), key=lambda r: r["ebird_code"]):
        code, sci = row["ebird_code"], row["scientific_name"]
        en = _row_common_name(row.get("common_name", ""), sci, int(row["vocab_index"] or -1), *english)
        names[code] = {"en": en, "ja": japanese.get(code, ""), "sci": sci}
    if args.regions:
        names.update(regional_names(args.regions, args.names_dir, english, names, args.gbif))
    json.dump(names, sys.stdout, ensure_ascii=False, indent=0)


if __name__ == "__main__":
    main()
