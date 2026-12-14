# Written with Claude (Anthropic) and Codex (OpenAI) under the author's direction; see paper/README.md.
"""Assemble the kit: the files a person needs to flash both boards without building anything.

    python make_bundle.py --board-image .../output.img --model .../kinglet-xs_pub-jp-int8_vela.tflite \
        --xiao-build .../xiao_build/zephyr --sdk .../Seeed_Grove_Vision_AI_Module_V2 --out kinglet-board-kit

Writes the folder OUT and OUT.zip; SHA256SUMS lists every file in the folder.
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REGION_NAMES = {"jp": "Japan", "de": "Germany", "gb": "the United Kingdom",
                "us-ca": "California", "au": "Australia", "cn-11": "Beijing",
                "kr": "South Korea", "tw": "Taiwan", "th": "Thailand", "fr": "France",
                "es": "Spain", "nl": "the Netherlands", "se": "Sweden", "ca": "Canada",
                "nz": "New Zealand", "za": "South Africa", "us-ny": "New York", "us-tx": "Texas",
                "in": "India", "sg": "Singapore", "my": "Malaysia", "vn": "Vietnam",
                "ph": "the Philippines", "id": "Indonesia", "np": "Nepal", "lk": "Sri Lanka",
                "br": "Brazil", "ar": "Argentina", "cl": "Chile", "co": "Colombia",
                "pe": "Peru", "ec": "Ecuador", "ke": "Kenya", "tz": "Tanzania",
                "ug": "Uganda", "gh": "Ghana", "et": "Ethiopia", "ma": "Morocco", "ng": "Nigeria"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("board-image", "model", "xiao-build", "sdk"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--region", help="region, e.g. de or us-ca (requires --species-csv and --list-source)")
    ap.add_argument("--species-csv", type=Path, help="species.csv from the regional build, including no_class")
    ap.add_argument("--list-source", choices=("ebird", "custom", "gbif"),
                    help="ebird for the eBird API, gbif for EOD via GBIF.org, custom for other user-supplied lists")
    ap.add_argument("--out", type=Path, help="output folder and ZIP stem (default: kinglet-board-kit[-REGION])")
    a = ap.parse_args()
    if (a.region is None) != (a.species_csv is None):
        ap.error("--region and --species-csv must be supplied together")
    if (a.region is None) != (a.list_source is None):
        ap.error("--region and --list-source must be supplied together")
    if a.region is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", a.region):
            ap.error("--region must start with a letter or digit and use letters, digits, - or _")
        if not a.model.match("*_vela.tflite"):
            ap.error("--model must be a compiled *_vela.tflite for the regional kit")
    out = a.out or Path(f"kinglet-board-kit-{a.region}" if a.region else "kinglet-board-kit")
    copies = [(a.board_image, "grove_kinglet_xs.img"), (a.model, a.model.name),
              (a.xiao_build / "zephyr.uf2", "xiao_kinglet.uf2"),
              (a.sdk / "LICENSE", "LICENSE.himax-sdk"), (HERE.parents[2] / "LICENSE", "LICENSE.apache-2.0")]
    for f in ("xmodem_send.py", "requirements.txt"):  # Himax SDK (MIT)
        copies.append((a.sdk / "xmodem" / f, f))
    for f in ("flash_board.py", "README.md", "assembled.jpg", "NOTICE", "LICENSE.newlib"):
        copies.append((HERE / f, f))
    for f in ("index.html", "app.mjs", "parse.mjs", "names.json"):  # the web page, served from localhost
        copies.append((HERE.parent / "app" / f, Path("app") / f))
    if a.species_csv:
        copies.append((a.species_csv, "species.csv"))

    hex_file = a.xiao_build / "zephyr.hex"
    for src in [hex_file, *(src for src, _ in copies)]:
        if not src.is_file():
            ap.error(f"missing input file: {src}")
    summary = "The model knows 317 bird species of Japan."
    names = "name of each"
    card_codes = "eBird species codes"
    list_terms = ""
    gbif_species = {}
    if a.species_csv:
        with a.species_csv.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"ebird_code", "scientific_name", "no_class"}.issubset(reader.fieldnames or []):
                ap.error(f"{a.species_csv}: expected ebird_code, scientific_name and no_class columns")
            count = 0
            for row in reader:
                if row["no_class"] not in ("0", "1"):
                    ap.error(f"{a.species_csv}:{reader.line_num}: no_class must be 0 or 1")
                if a.list_source == "gbif":
                    code, sci = row["ebird_code"], row["scientific_name"]
                    if not sci or not sci.strip():
                        ap.error(f"{a.species_csv}:{reader.line_num}: missing scientific_name")
                    expected = "k" + hashlib.sha256(sci.encode("utf-8")).hexdigest()[:10]
                    if code != expected:
                        ap.error(f"{a.species_csv}:{reader.line_num}: expected Kinglet ID {expected} for {sci!r}")
                    if code in gbif_species:
                        ap.error(f"{a.species_csv}:{reader.line_num}: duplicate Kinglet ID {code}")
                    gbif_species[code] = sci
                count += 1
        if not count:
            ap.error(f"{a.species_csv}: empty species list")
        region_name = REGION_NAMES.get(a.region.lower(), a.region)
        summary = (f"The list for {region_name} contains {count} bird species. In `species.csv`, "
                   "`no_class=1` marks species the model cannot detect.")
        if "class_name" in reader.fieldnames:
            summary += " For renamed species, `class_name` gives the older scientific name used by the model."
        names = "names where available"
        if a.list_source == "ebird":
            list_terms = (HERE / "NOTICE.ebird").read_text(encoding="utf-8").rstrip()
        elif a.list_source == "gbif":
            list_terms = (HERE / "NOTICE.gbif").read_text(encoding="utf-8").rstrip()
            card_codes = "Kinglet IDs from the legacy `ebird_code` column of `species.csv`"
        else:
            list_terms = "This regional build uses a user-supplied species list. The source's terms apply to that list."
    if out.is_symlink():
        ap.error(f"{out}: expected a directory, found a symbolic link")
    out = out.resolve()
    if out.exists() and (not out.is_dir() or (any(out.iterdir()) and not (out / "SHA256SUMS").is_file())):
        ap.error(f"{out}: expected an empty directory or an earlier bundle containing SHA256SUMS")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / out.name
        (staged / "app").mkdir(parents=True)

        for src, name in copies:
            shutil.copy(src, staged / name)
        # The vendor script can announce success after a failed transfer. Only patch
        # the packaged copy, and fail the build if the expected call has changed.
        sender = staged / "xmodem_send.py"
        text = sender.read_text(encoding="utf-8")
        call = "    ret = xmodem_send_bin()\n"
        if text.count(call) != 1:
            ap.error("unexpected xmodem_send.py, use the SDK revision in BUILD.md")
        guard = ('    if not ret:\n'
                 '        raise SystemExit("Transfer failed. Reset the Grove board and retry both files.")\n')
        sender.write_text(text.replace(call, call + guard), encoding="utf-8", newline="\n")
        if a.list_source == "gbif":
            names_file = staged / "app/names.json"
            try:
                catalog = json.loads(names_file.read_text(encoding="utf-8"))
            except ValueError as exc:
                ap.error(f"app/names.json: {exc}")
            if not isinstance(catalog, dict):
                ap.error("app/names.json: expected an object keyed by Kinglet ID")
            regional_names = {}
            for code, sci in gbif_species.items():
                entry = catalog.get(code)
                if (not isinstance(entry, dict) or entry.get("sci") != sci
                        or not all(isinstance(entry.get(lang), str) for lang in ("en", "ja"))):
                    ap.error(f"app/names.json: expected en, ja and matching sci for {code} ({sci})")
                regional_names[code] = entry
            names_file.write_text(json.dumps(regional_names, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
        substitutions = {"{model_filename}": a.model.name, "{species_summary}": summary, "{names}": names,
                         "{card_codes}": card_codes,
                         "{licensed_model}": "base model" if a.list_source == "ebird" else "model",
                         "{list_terms}": "\n\n" + list_terms if list_terms else "",
                         "{test_kit}": " with the original kit" if a.region else ""}
        for name in ("README.md", "NOTICE"):
            document = staged / name
            template = document.read_text(encoding="utf-8")
            for token, value in substitutions.items():
                template = template.replace(token, value)
            document.write_text(template, encoding="utf-8")
        # the same image as a serial-DFU package, for hosts where the UF2 drive cannot be mounted
        subprocess.check_call(["adafruit-nrfutil", "dfu", "genpkg", "--dev-type", "0x0052", "--application",
                               str(hex_file), str(staged / "xiao_kinglet_dfu.zip")])

        files = sorted(p for p in staged.rglob("*") if p.is_file())
        (staged / "SHA256SUMS").write_text(
            "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(staged).as_posix()}\n" for p in files))
        archive = Path(shutil.make_archive(str(staged), "zip", tmp, out.name))

        previous = Path(tmp) / (out.name + ".old")
        if out.exists():
            out.rename(previous)
        try:
            staged.replace(out)
            archive.replace(str(out) + ".zip")
        except OSError:
            if not staged.exists():
                out.rename(staged)
            if previous.exists():
                previous.rename(out)
            raise
    print(f"{out}.zip: {len(files) + 1} files")
