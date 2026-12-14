# Written with Codex (OpenAI) under the author's direction. See paper/README.md.
"""Rebuild the reviewed scientific-name matches used by the board kits.

Run from the repository root with the source directory used by names/build_names.py.
The two inputs are the pinned BirdNET+ Taxonomy v0.5-Nov2026 archive and Kinglet
v0.4.0 reliability CSV. The latter supplies the Perch 2.0 model labels and codes.

    python names/build_taxonomy_synonyms.py SRC kinglet/taxonomy-synonyms.csv

The resulting table is adapted from BirdNET+ Taxonomy under CC BY-SA 4.0. See NOTICE.
"""
import argparse
import csv
from pathlib import Path

if __package__:
    from .build_names import birdnet_rows, perch_classes
else:
    from build_names import birdnet_rows, perch_classes

# Keep the reviewed set fixed. These additional spelling and genus changes
# in the BirdNET+ comparison have not been approved for the model.
UNREVIEWED = {
    "Chloephaga melanoptera", "Cyanocorax coeruleus", "Icterus bullockiorum",
    "Neochen jubata", "Pica nuttallii", "Poospizopsis hypocondria",
    "Ramphocelus bresilia", "Sylviorthorhynchus desmurii",
}


def matches(birds, classes):
    """Require a unique code in both lists and no direct match for either name."""
    bird_names = {r["scientific_name"] for r in birds if r["taxon_group"] == "Aves"}
    labels = {r["label"] for r in classes}
    model = {}
    for row in classes:
        if row["ebird"]:
            model.setdefault(row["ebird"], set()).add(row["label"])
    current = {}
    for row in birds:
        if row["taxon_group"] == "Aves" and row["ebird_code"]:
            current.setdefault(row["ebird_code"], set()).add(row["scientific_name"])
    for code, names in sorted(current.items()):
        if len(names) != 1 or len(model.get(code, ())) != 1:
            continue
        name, = names
        label, = model[code]
        if name in labels or label in bird_names or name in UNREVIEWED:
            continue
        yield code, name, label, "rename"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    birds, _ = birdnet_rows(args.src)
    rows = list(matches(birds, perch_classes(args.src)))
    if len(rows) != 78 or len({row[1] for row in rows}) != len(rows):
        raise ValueError("Review the matches before changing the pinned 78-name table")
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("ebird_code", "scientific_name", "class_name", "kind"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
