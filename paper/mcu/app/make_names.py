# Written with Claude (Anthropic) under the author's direction; see paper/README.md.
"""names.json for the page: the board's class codes -> English, Japanese and scientific names.

usage: make_names.py species-jp.csv names_en.csv.gz species_list.csv > names.json
  species-jp.csv    the board's species: ebird_code, scientific_name, vocab_index (kinglet package)
  names_en.csv.gz   vocab_index, common_name: IOC English names (kinglet package)
  species_list.csv  ebird_species_code, japanese_name"""

import csv
import gzip
import json
import sys

species_csv, names_gz, japanese_csv = sys.argv[1:]
with gzip.open(names_gz, "rt") as f:
    english = {r["vocab_index"]: r["common_name"] for r in csv.DictReader(f)}
with open(japanese_csv, encoding="utf-8-sig") as f:
    japanese = {r["ebird_species_code"]: r["japanese_name"] for r in csv.DictReader(f)}
with open(species_csv) as f:
    names = {r["ebird_code"]: {"en": english.get(r["vocab_index"], ""), "ja": japanese.get(r["ebird_code"], ""),
                               "sci": r["scientific_name"]} for r in csv.DictReader(f)}
json.dump(names, sys.stdout, ensure_ascii=False, indent=0)
