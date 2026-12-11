# Written with Claude (Anthropic) under the author's direction; see paper/README.md.
"""names.json for the page: the board's class codes -> English, Japanese and scientific names.

usage: make_names.py species-jp.csv names_en.csv.gz species_list.csv > names.json
  species-jp.csv    the board's species: ebird_code, scientific_name, vocab_index (kinglet package)
  names_en.csv.gz   vocab_index, label, common_name: English names (kinglet package)
  species_list.csv  ebird_species_code, japanese_name"""

import csv
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kinglet"))
from _names import _read_names, _row_common_name  # noqa: E402

species_csv, names_gz, japanese_csv = sys.argv[1:]
with gzip.open(names_gz, "rt", encoding="utf-8") as f:
    by_index, by_label = _read_names(f, "common_name")
with open(japanese_csv, encoding="utf-8-sig") as f:
    japanese = {r["ebird_species_code"]: r["japanese_name"] for r in csv.DictReader(f)}
with open(species_csv, encoding="utf-8-sig") as f:
    names = {}
    for row in csv.DictReader(f):
        code, sci = row["ebird_code"], row["scientific_name"]
        english = _row_common_name(row.get("common_name", ""), sci, int(row["vocab_index"] or -1), by_index, by_label)
        names[code] = {"en": english, "ja": japanese.get(code, ""), "sci": sci}
json.dump(names, sys.stdout, ensure_ascii=False, indent=0)
