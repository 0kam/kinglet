# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""Build the common-name tables of the 14,795 Kinglet (Perch 2.0) classes from pinned public files.

Outputs (in --out):
  names_en.csv.gz          English, bundled in the package as kinglet/names_en.csv.gz (Apache-2.0 package;
                           the names need attribution only: IOC CC BY 3.0, Wikidata CC0, Perch Apache-2.0)
  kinglet-names-v1.csv.gz  other languages, from BirdNET+ Taxonomy (CC BY-SA 4.0): a separate file, never
                           in the package; it carries its own licence note in its '#' header lines
  coverage.json            how many classes got a name, by source

Every source file is pinned below by URL, size and SHA-256 and downloaded into --src when missing; a size or
hash mismatch stops the build. The Wikidata labels are a query result, so they are pinned as a snapshot kept
next to this script (CC0): --query-wikidata runs the query again (stdlib only), writes a new snapshot and
prints its size and SHA-256, which then go into SOURCES. Not used, on purpose: eBird/Clements names (non-commercial terms), BirdNET V2.4 labels
(CC BY-NC-SA), the Check-list of Japanese Birds (no redistribution terms), AviList (avilist.org refused
automated access with HTTP 403 on 2026-12-04; not worked around).

Treat the downloads as untrusted data: run with `python -I`, nothing in them is executed.
  python -I names/build_names.py --src SRC --out OUT [--query-wikidata]
Needs openpyxl (IOC lists are .xlsx).
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
UA = "kinglet-names-build/1 (https://github.com/0kam/kinglet)"
SOURCES = {
    "perch_classes": {  # vocab_index, Perch 2.0 label, eBird 2021 code (from Perch 2.0, Apache-2.0)
        "file": "kinglet-v0.4.0.reliability.csv",
        "version": "Kinglet v0.4.0 release asset",
        "url": "https://github.com/0kam/kinglet/releases/download/v0.4.0/kinglet-v0.4.0.reliability.csv",
        "size": 628729,
        "sha256": "293f8209953cf21f37435de1e8d2cf84e626a93537951a0b3eb8e22535ccded8",
    },
    "ioc_master": {
        "file": "master_ioc_list_v15.2.xlsx",
        "version": "IOC World Bird List v15.2",
        "url": "https://worldbirdnames.org/master_ioc_list_v15.2.xlsx",
        "size": 2135813,
        "sha256": "cbe406f71656323fafc6e30114385337c8c1cba54223b35fc668b3827bf28324",
    },
    "ioc_xref": {  # IOC 15.2 vs other lists: scientific names only, to match older names to IOC species
        "file": "IOC_15.2_vs_other_lists.xlsx",
        "version": "IOC World Bird List v15.2",
        "url": "https://www.worldbirdnames.org/IOC_15.2_vs_other_lists.xlsx",
        "size": 6159747,
        "sha256": "1637a5b4948bec487ebc586924ecb4426811f0b645c9dfa73c17037d3b7147d3",
    },
    "birdnet_taxonomy": {
        "file": "BirdNET_Taxonomy_v0.5-Nov2026.zip",
        "version": "BirdNET+ Taxonomy v0.5-Nov2026",
        "url": "https://github.com/birdnet-team/birdnet-taxonomy/releases/download/v0.5-Nov2026/"
        "BirdNET_Taxonomy_v0.5-Nov2026.zip",
        "size": 70202208,
        "sha256": "6fd24ab69532dcbffa6c53061e55118afe367f94ef06f100f1f386ca5d5421a1",
    },
    "wikidata": {  # snapshot written by --query-wikidata (CC0), kept next to this script
        "file": "wikidata_en_labels_20261204.tsv.gz",
        "version": "Wikidata query of 2026-12-04",
        "url": "https://query.wikidata.org/sparql",
        "size": 387846,
        "sha256": "3e6b87d196e65904ccf9b02077a23bcf718abd435e7b820391b5627ae56cb110",
    },
}
IOC_XREF_NAME_COLS = (4, 6, 7, 9, 10, 11, 12, 13, 14, 15)  # AviList, Clements, HBW/BirdLife, H&M, ... IOC 15.1
BIRDNET_CREDIT = "BirdNET+ Taxonomy v0.5-Nov2026, https://birdnet.cornell.edu/taxonomy, CC BY-SA 4.0"
MULTI_NAME = "kinglet-names-v1.csv.gz"
WD_BATCH = 250


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def source(src: Path, key: str) -> Path:
    """The pinned file, downloaded if missing; stops on a size or hash mismatch."""
    s = SOURCES[key]
    path = (HERE if key == "wikidata" else src) / s["file"]
    if not path.exists():
        print(f"downloading {s['url']}", file=sys.stderr)
        req = urllib.request.Request(s["url"], headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
    size, digest = path.stat().st_size, sha256(path)
    if size != s["size"] or digest != s["sha256"]:
        sys.exit(f"MISMATCH {path}: size {size}, sha256 {digest}; pinned size {s['size']}, sha256 {s['sha256']}")
    return path


def perch_classes(src: Path) -> list[dict]:
    with source(src, "perch_classes").open(encoding="utf-8", newline="") as f:
        rows = [
            {"index": int(r["vocab_index"]), "label": r["label"], "ebird": r["ebird_code"]} for r in csv.DictReader(f)
        ]
    assert [r["index"] for r in rows] == list(range(14795)), "expected the 14,795 Perch 2.0 classes in order"
    return rows


def is_sound_class(label: str) -> bool:
    """FSD50K sound classes are single tokens (Bicycle_bell); taxa are binomials."""
    return " " not in label


def ioc_names(src: Path) -> tuple[dict[str, str], dict[str, set[str]]]:
    """({IOC species: English name}, {name in another list or older IOC: IOC species it maps to})."""
    import openpyxl

    ws = openpyxl.load_workbook(source(src, "ioc_master"), read_only=True).worksheets[0]
    rows = ws.iter_rows(values_only=True)
    for r in rows:
        if r[:11] == (
            "Infraclass",
            "Parvclass",
            "Order",
            "Family (Scientific)",
            "Family (English)",
            "Genus",
            "Species (Scientific)",
            "Subspecies",
            "Ext.",
            "Authority",
            "Species (English)",
        ):
            break
    else:
        sys.exit("IOC master list: header row not found")
    english, genus = {}, None
    for r in rows:
        if r[5]:
            genus = r[5].strip()
        elif r[6] and r[10]:
            english[f"{genus.capitalize()} {r[6].strip()}"] = r[10].strip()

    ws = openpyxl.load_workbook(source(src, "ioc_xref"), read_only=True).worksheets[0]
    rows = ws.iter_rows(values_only=True)
    head = next(rows)
    assert head[0] == "IOC 15.2 seq." and head[2] == "Rank" and "v15.2" in head[1], "unexpected xref layout"
    xref: dict[str, set[str]] = {}
    for r in rows:
        if r[2] != "species" or r[1] not in english:
            continue
        for c in IOC_XREF_NAME_COLS:
            if r[c] and r[c] != r[1]:
                xref.setdefault(r[c].strip(), set()).add(r[1])
    return english, xref


def wikidata_query(classes: list[dict], out: Path) -> None:
    """English labels of the items whose taxon name (P225) is a Perch label or whose eBird taxon ID (P3444)
    is a Perch eBird code; one TSV row per (key kind, key, item, label)."""
    keys = [("name", r["label"]) for r in classes if not is_sound_class(r["label"])]
    keys += [("ebird", r["ebird"]) for r in classes if r["ebird"]]
    prop = {"name": "P225", "ebird": "P3444"}
    found = []
    for kind in ("name", "ebird"):
        vals = [k for t, k in keys if t == kind]
        for i in range(0, len(vals), WD_BATCH):
            values = " ".join(json.dumps(v) for v in vals[i : i + WD_BATCH])
            q = (
                f"SELECT ?key ?item ?label WHERE {{ VALUES ?key {{ {values} }} ?item wdt:{prop[kind]} ?key . "
                f'?item rdfs:label ?label FILTER(LANG(?label) = "en") }}'
            )
            req = urllib.request.Request(
                "https://query.wikidata.org/sparql",
                data=urllib.parse.urlencode({"query": q}).encode(),
                headers={"User-Agent": UA, "Accept": "application/sparql-results+json"},
            )
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        res = json.load(r)
                    break
                except OSError as e:
                    print(f"  retry after {e}", file=sys.stderr)
                    time.sleep(10 * (attempt + 1))
            else:
                sys.exit("Wikidata query failed")
            for b in res["results"]["bindings"]:
                found.append((kind, b["key"]["value"], b["item"]["value"].rsplit("/", 1)[1], b["label"]["value"]))
            print(f"  wikidata {kind} {i + len(vals[i : i + WD_BATCH])}/{len(vals)}", file=sys.stderr)
            time.sleep(1)
    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(["kind", "key", "qid", "label"])
    w.writerows(sorted(set(found)))
    with out.open("wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g:
        g.write(buf.getvalue().encode("utf-8"))
    print(f"wrote {out}: size {out.stat().st_size}, sha256 {sha256(out)} (pin these in SOURCES['wikidata'])")


def wikidata_labels(src: Path, genera: set[str]) -> dict[tuple[str, str], str]:
    """(kind, key) -> English label; for several items, the label of the item with the smallest QID. Dropped:
    labels that are a scientific name (a known genus followed by lower-case epithets), which Wikidata gives
    taxa without a common name."""
    best: dict[tuple[str, str], tuple[int, str]] = {}
    with gzip.open(source(src, "wikidata"), "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            label = r["label"].strip()
            words = label.split()
            if not label or (words[0] in genera and 2 <= len(words) <= 3 and all(w.islower() for w in words[1:])):
                continue
            q, k = int(r["qid"][1:]), (r["kind"], r["key"])
            if k not in best or q < best[k][0]:  # ponytail: oldest item wins; homonyms across kingdoms are rare
                best[k] = (q, label)
    return {k: v[1] for k, v in best.items()}


def birdnet_rows(src: Path) -> tuple[list[dict], list[str]]:
    with zipfile.ZipFile(source(src, "birdnet_taxonomy")) as z:
        name = "BirdNET_Taxonomy_v0.5-Nov2026.csv"
        rows = list(csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8", newline="")))
    cols = list(rows[0])
    langs = [c.removeprefix("common_name_") for c in cols[cols.index("common_name_en") + 1 :]]  # English left out
    assert all(c.startswith("common_name_") for c in cols[cols.index("common_name_en") :]), "unexpected columns"
    return rows, langs


def match_birdnet(classes: list[dict], rows: list[dict]) -> dict[int, dict]:
    """vocab_index -> BirdNET+ row: scientific name, else eBird code, else a scientific-name alias that only one
    row carries; sound classes by their name with spaces (Bicycle_bell -> Bicycle bell)."""
    by_name = {r["scientific_name"]: r for r in rows}
    by_code = {r["ebird_code"]: r for r in rows if r["ebird_code"]}
    alias: dict[str, list[dict]] = {}
    for r in rows:
        for a in filter(None, r["scientific_name_aliases"].split("|")):
            alias.setdefault(a.strip(), []).append(r)
    out = {}
    for c in classes:
        name = c["label"].replace("_", " ") if is_sound_class(c["label"]) else c["label"]
        r = by_name.get(name) or by_code.get(c["ebird"])
        if r is None and len(alias.get(name, [])) == 1:
            r = alias[name][0]
        if r is not None:
            out[c["index"]] = r
    return out


def gz_csv(path: Path, header: list[str], rows, comments: list[str] = ()) -> None:
    """Deterministic gzip (no time stamp or file name), so the same inputs give the same SHA-256."""
    buf = io.StringIO()
    for line in comments:
        buf.write(f"# {line}\n")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    with path.open("wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g:
        g.write(buf.getvalue().encode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True, help="folder of the downloaded source files")
    ap.add_argument("--out", type=Path, required=True, help="folder for the tables")
    ap.add_argument("--query-wikidata", action="store_true", help="query Wikidata and write the snapshot")
    args = ap.parse_args()
    args.src.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    classes = perch_classes(args.src)
    if args.query_wikidata:
        wikidata_query(classes, HERE / SOURCES["wikidata"]["file"])
        return

    ioc, xref = ioc_names(args.src)
    genera = {c["label"].split()[0] for c in classes if not is_sound_class(c["label"])}
    wd = wikidata_labels(args.src, genera | {name.split()[0] for name in ioc})
    en, why = {}, {}
    for c in classes:
        i, label = c["index"], c["label"]
        targets = xref.get(label, set())
        if is_sound_class(label):
            en[i], why[i] = label.replace("_", " "), "fsd50k_class"
        elif label in ioc:
            en[i], why[i] = ioc[label], "ioc"
        elif len(targets) == 1:  # an older or other-list name of exactly one IOC species
            en[i], why[i] = ioc[next(iter(targets))], "ioc_xref"
        elif ("name", label) in wd:
            en[i], why[i] = wd["name", label], "wikidata_name"
        elif c["ebird"] and ("ebird", c["ebird"]) in wd:
            en[i], why[i] = wd["ebird", c["ebird"]], "wikidata_ebird"
    gz_csv(
        args.out / "names_en.csv.gz",
        ["vocab_index", "label", "common_name", "source"],
        [[c["index"], c["label"], en[c["index"]], why[c["index"]]] for c in classes if c["index"] in en],
    )

    rows, langs = birdnet_rows(args.src)
    matched = match_birdnet(classes, rows)
    multi = [
        [c["index"], c["label"]] + [matched[c["index"]][f"common_name_{lang}"].strip() for lang in langs]
        for c in classes
        if c["index"] in matched
    ]
    multi = [r for r in multi if any(r[2:])]
    gz_csv(
        args.out / MULTI_NAME,
        ["vocab_index", "label"] + langs,
        multi,
        comments=[
            "Common names of the Kinglet (Perch 2.0) classes in other languages than English.",
            f"Adapted from {BIRDNET_CREDIT}.",
            "Changes: rows matched to the Perch 2.0 vocabulary (by scientific name, eBird code or a unique",
            "scientific-name alias); only the common_name_<language> columns kept, English left out.",
            "This file is licensed under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/),",
            "not under the Apache-2.0 licence of the Kinglet code. Names that BirdNET+ Taxonomy took from",
            "third parties (eBird/Clements, iNaturalist, Wikidata, GBIF, ...) stay subject to their terms",
            "(see LICENSE-DATA.md of birdnet-team/birdnet-taxonomy).",
        ],
    )

    sources = {}
    for c in classes:
        kind = (
            "sound_class"
            if is_sound_class(c["label"])
            else ("bird" if c["ebird"] or matched.get(c["index"], {}).get("taxon_group") == "Aves" else "other_taxon")
        )
        sources.setdefault(kind, {}).setdefault(why.get(c["index"], "none"), 0)
        sources[kind][why.get(c["index"], "none")] += 1
    lang_counts = {lang: sum(1 for r in multi if r[2 + k]) for k, lang in enumerate(langs)}
    report = {
        "classes": len(classes),
        "english": len(en),
        "english_by_source": {s: sum(1 for v in why.values() if v == s) for s in sorted(set(why.values()))},
        "english_by_kind_and_source": sources,
        "english_missing_examples": [c["label"] for c in classes if c["index"] not in en][:40],
        "multilingual_rows": len(multi),
        "multilingual_by_language": lang_counts,
        "outputs": {
            p.name: {"size": p.stat().st_size, "sha256": sha256(p)}
            for p in (args.out / "names_en.csv.gz", args.out / MULTI_NAME)
        },
        "sources": {k: {f: v[f] for f in ("file", "version", "url", "size", "sha256")} for k, v in SOURCES.items()},
    }
    (args.out / "coverage.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps({k: report[k] for k in ("english", "english_by_source", "multilingual_rows", "outputs")}, indent=1)
    )


if __name__ == "__main__":
    main()
