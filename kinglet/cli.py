# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""kinglet CLI: find bird species and other sounds in audio recordings on a laptop CPU.

kinglet demo
  Downloads three public 20-s recordings and the model, analyses them and checks the result.

kinglet analyze
  Writes one detections CSV (file, start_s, end_s, label, scientific_name, japanese_name, score,
  common_name) with every window x species whose score >= --min-score
  (at most --top-k per window), plus one row per sound group (human_voice, vehicle, ...) whose score
  passes that group's own operating threshold (groups without a calibrated threshold are skipped;
  see MODEL_CARD.md). --format birdnet, raven and audacity write species rows only, in the columns of
  BirdNET-Analyzer, as Raven selection tables or as Audacity labels. Optionally one .npz
  of embeddings per audio file (t_start, embedding; L2-normalised) for downstream probes / similarity
  search. The model (--model s, xs or b) is downloaded on first use. Without --species every class
  the model knows is reported; --species takes JP, a CSV (scientific_name, + optional ebird_code,
  common_name, japanese_name, vocab_index) or ebird:REGION (needs a free eBird API key). Common names
  are English unless --names picks another language (e.g. ja; a separate CC BY-SA 4.0 file, downloaded on
  first use); a common_name column of the species list is kept.

kinglet download
  Downloads models ahead of time, for computers without an internet connection.

kinglet export-perch
  Writes one ONNX file with the inputs and outputs of the community Perch 2.0 ONNX, for Perch-Hoplite.

kinglet build-pack
  Folds the full-vocabulary head (the .headpack.npz release asset) onto your species list, as a
  file: a CSV (see above) or an eBird region code (--region; needs a free eBird API key, writes
  <out>.species.csv too). The default pack is exact (full 14,795-way softmax read at your species);
  --compact writes the ~2 MB approximate pack for microcontrollers / low-memory use.

Usage:
  kinglet demo
  kinglet analyze recordings/ --species JP --out detections.csv
  kinglet analyze recordings/ --species my_list.csv --model xs --format raven,audacity --out results/
  kinglet analyze recordings/ --model kinglet-s.onnx --pack kinglet-s.pack-jp.npz --out det.csv
  kinglet build-pack --headpack kinglet-s.headpack.npz --species my_region.csv --out pack_my.npz
  kinglet build-pack --headpack kinglet-s.headpack.npz --region US-CA --out pack_us-ca.npz
"""

import argparse
import contextlib
import csv
import importlib.util
import json
import os
import sys
import time
import urllib.error
import warnings
from pathlib import Path

import numpy as np

from . import MODEL_VERSION, SR, TIERS, DownloadError, Kinglet, __version__, _download, _hop, cache_dir, fetch, load
from .pack import build_pack, fetch_region_species, read_species_csv

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".wma", ".aac", ".opus"}
# the demonstration files, at a fixed commit of the repository (the recordings are CC BY-NC: not in the package)
DEMO_URL = "https://raw.githubusercontent.com/0kam/kinglet/5adadc7049c8669425bce15311bce44fd5773036"
DEMO_FILES = {
    "demo/ATTRIBUTION.md": "b6b338baf5af9b62864dae26d9a1bd10157290e5453d08b86277bbd68d60ee30",
    "demo/audio/BIAL_20210420_071504_0-20s.flac": "97a6f6c8a346eade4c9ea6f1bb2148334aacc313549c6e02499eb5f037982ca9",
    "demo/audio/SCHF_20230422_045610_0-20s.flac": "4154b1a7d08de0f987e8715902db9be7049970f608b0123e7e51ec06673391af",
    "demo/audio/SCHG_20160501_034000_0-20s.flac": "5bc9b7be227252849d5c3b94c6851d25eff6fd651fa7c9d5610538659fb16e17",
    "demo/expected_detections.csv": "895fa945f175bd998a19ae2aacaca241ec290445747828c5b4ef2ba08a24aec0",
    "paper/results/regionlist_de.csv": "4fd1643e15f68f0b7993666145235a7209e44796ed5a8756fcbea650338b88eb",
}
SCORE_TOL = 0.01  # scores may differ in the last digits between CPUs and onnxruntime builds
FORMATS = ("kinglet", "birdnet", "raven", "audacity")
TABLES = {"kinglet": "detections.csv", "birdnet": "detections.birdnet.csv"}  # one table for all files
HEADERS = {
    "kinglet": ["file", "start_s", "end_s", "label", "scientific_name", "japanese_name", "score", "common_name"],
    "birdnet": ["Start (s)", "End (s)", "Scientific name", "Common name", "Confidence", "File"],
    "raven": ["Selection", "View", "Channel", "Begin Time (s)", "End Time (s)", "Low Freq (Hz)", "High Freq (Hz)",
              "Species Code", "Scientific Name", "Common Name", "Confidence"],
}


def gather(paths: list[Path]) -> list[tuple[Path, str]]:
    """Audio files under the given files and directories, each with its path relative to the folder that holds
    all inputs ('/'-separated): unique, so recorders that reuse file names in their own folders stay apart."""
    files = []
    for p in paths:  # "._*" files are macOS metadata (AppleDouble), not audio
        files += sorted(q for q in p.rglob("*") if q.suffix.lower() in AUDIO_EXTS
                        and not q.name.startswith("._")) if p.is_dir() else [p]
    files = list({os.path.abspath(f): f for f in files}.values())  # a file given twice is analysed once
    try:
        base = os.path.commonpath([os.path.abspath(p if p.is_dir() else p.parent) for p in paths])
    except ValueError:  # different Windows roots: C:/... -> C/..., //server/share/... -> UNC/server/share/...
        names = []
        for f in files:
            p = Path(os.path.abspath(f))
            drive = p.drive.replace("\\", "/").removeprefix("//?/").removeprefix("//./")
            root = drive.replace("//", "UNC/", 1).removesuffix(":")
            names.append((f, Path(root, *p.parts[1:]).as_posix()))
        return names
    return [(f, Path(os.path.relpath(f, base)).as_posix()) for f in files]


def region_species(region: str, key: str | None, save: Path) -> list[dict]:
    """The eBird species list of a region, also saved as a CSV to edit and reuse with --species."""
    key = key or os.environ.get("EBIRD_API_KEY")
    if not key:
        sys.exit("an eBird region needs an eBird API key: pass --ebird-key or set EBIRD_API_KEY "
                 "(free key: https://ebird.org/api/keygen)")
    try:
        species = fetch_region_species(region, key)
    except urllib.error.URLError as e:  # HTTPError included; neither message carries the key
        sys.exit(f"eBird API error for region {region}: {e}")
    if not species:
        sys.exit(f"eBird returned no species for region {region} (check the region code)")
    save.parent.mkdir(parents=True, exist_ok=True)
    with save.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["ebird_code", "scientific_name"])
        w.writeheader()
        w.writerows(species)
    print(f"{len(species)} species in {region} -> {save} (edit and rerun with --species)")
    return species


def open_model(args, species_csv: Path) -> Kinglet:
    """--model s|xs|b (downloaded) with --species, or v0.4 style: --model FILE --pack FILE."""
    if args.pack:
        if args.species:
            sys.exit("--species and --pack exclude each other: a pack already holds its species list")
        model = fetch(f"kinglet-{args.model}-{MODEL_VERSION}.power.onnx") if args.model in TIERS else args.model
        try:
            return Kinglet(model, args.pack, args.threads, args.names, args.names_file)
        except ValueError as e:  # a language the names file lacks
            sys.exit(str(e))
    if args.model not in TIERS:
        sys.exit(f"--model {args.model}: use s, xs or b, or give the pack of your model file with --pack")
    species = args.species
    if species and species.startswith("ebird:"):
        species = region_species(species.removeprefix("ebird:"), args.ebird_key, species_csv)
    try:
        return load(args.model, species, args.threads, args.names, args.names_file)
    except ValueError as e:  # a species CSV without the needed column, or not UTF-8; a language the file lacks
        sys.exit(str(e))


def common(d: dict) -> str:
    """The name shown in the BirdNET, Raven and Audacity formats."""
    return d["common_name"] or d["japanese_name"] or d["scientific_name"]


def print_taxonomy_matches(matches: list[dict]) -> None:
    if matches:
        print("Matched through taxonomy synonyms: " + ", ".join(
            f"{r['ebird_code']} ({r['scientific_name']} -> {r['class_name']})" for r in matches))


def write_tsv(path: Path, header: list | None, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        if header:
            w.writerow(header)
        w.writerows(rows)


def _file_identity(path: Path) -> tuple[int, int] | Path:
    """Identify hard links by inode, falling back to the resolved path on filesystems that report zero."""
    st = path.stat()
    return (st.st_dev, st.st_ino) if st.st_ino else path.resolve()


def analyze(args) -> None:
    formats = args.format.split(",")
    if unknown := set(formats) - set(FORMATS):
        sys.exit(f"--format: unknown {', '.join(sorted(unknown))} (choose from {', '.join(FORMATS)})")
    try:
        _hop(args.hop)
    except ValueError as e:
        sys.exit(str(e))
    out = args.out or Path("kinglet_detections.csv" if formats == ["kinglet"] else "kinglet_results")
    to_file = bool(out.suffix) and not out.is_dir()  # a file name (det.csv, det.tsv), as in v0.4; else a folder
    if to_file:
        if len(formats) > 1 or formats[0] not in TABLES:
            sys.exit(f"--out {out} is a file name, which holds one table (--format kinglet or birdnet); "
                     "give a folder name without an extension for raven, audacity or several formats")
        tables, folder = {formats[0]: out}, out.parent
    else:
        tables, folder = {f: out / TABLES[f] for f in formats if f in TABLES}, out
    files = gather(args.audio)
    if not files:
        sys.exit("no audio files found")
    species_csv = out.with_suffix(".species.csv") if to_file else out / "species.csv"
    outputs = list(tables.values())
    if args.species and args.species.startswith("ebird:"):
        outputs.append(species_csv)
    inputs, per_file = set(), {}
    for path, name in files:
        if path.exists():
            inputs.add(_file_identity(path))
        paths = {}
        if "raven" in formats:
            paths["raven"] = folder / (name + ".selection.table.txt")
        if "audacity" in formats:
            paths["audacity"] = folder / (name + ".labels.txt")
        if args.embeddings:
            paths["embeddings"] = args.embeddings / (name + ".npz")
        per_file[name] = paths
        outputs.extend(paths.values())
    for path in outputs:
        if path.exists() and _file_identity(path) in inputs:
            sys.exit(f"output would overwrite an input file: {str(path)!r}")
    model = open_model(args, species_csv)
    print_taxonomy_matches(model.taxonomy_matches)
    live_groups = {g: t for g, t in model.group_thresholds.items() if t is not None}
    t0, audio_s, n_det, failed = time.time(), 0.0, 0, []
    with contextlib.ExitStack() as stack:
        writers = {}
        for fmt, path in tables.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            writers[fmt] = csv.writer(stack.enter_context(path.open("w", newline="", encoding="utf-8")))
            writers[fmt].writerow(HEADERS[fmt])
        for k, (path, name) in enumerate(files, 1):
            try:  # rows are written once the whole file has been read
                res = model.analyze(path, args.hop, args.top_k, args.min_score)
            except RuntimeError as e:  # unreadable file: skip it, list it at the end
                failed.append(name)
                print(f"[{k}/{len(files)}] {name}: skipped ({e})", file=sys.stderr, flush=True)
                continue
            species = [d for d in res.detections if not d["group"]]  # the other formats carry species only
            if "kinglet" in writers:
                writers["kinglet"].writerows(
                    [name, f"{d['start_s']:.1f}", f"{d['end_s']:.1f}", d["label"], d["scientific_name"],
                     d["japanese_name"], f"{d['score']:.4f}" if d["group"] else f"{d['score']:.3f}", d["common_name"]]
                    for d in res.detections)
            if "birdnet" in writers:
                writers["birdnet"].writerows([f"{d['start_s']:.1f}", f"{d['end_s']:.1f}", d["scientific_name"],
                                              common(d), f"{d['score']:.4f}", str(path)] for d in species)
            if "raven" in formats:
                write_tsv(per_file[name]["raven"], HEADERS["raven"],
                          [[i, "Spectrogram 1", 1, f"{d['start_s']:.3f}", f"{d['end_s']:.3f}", 0, SR // 2,
                            d["label"], d["scientific_name"], common(d), f"{d['score']:.4f}"]
                           for i, d in enumerate(species, 1)])
            if "audacity" in formats:
                write_tsv(per_file[name]["audacity"], None,
                          [[f"{d['start_s']:.3f}", f"{d['end_s']:.3f}", f"{common(d)} {d['score']:.3f}"]
                           for d in species])
            n_det += len(res.detections)
            if args.embeddings:
                npz = per_file[name]["embeddings"]
                npz.parent.mkdir(parents=True, exist_ok=True)
                np.savez(npz, t_start=res.starts, embedding=res.embeddings.astype(np.float16))
            audio_s += res.starts[-1] + 5.0
            el = time.time() - t0
            print(f"[{k}/{len(files)}] {name}: {len(res.starts)} windows | total {audio_s / 3600:.2f} h "
                  f"in {el:.0f} s ({audio_s / max(el, 1e-9):.0f}x realtime)", flush=True)
    print(f"{n_det} rows (species top {args.top_k}/window >= {args.min_score}; groups: "
          f"{', '.join(f'{g} >= {t}' for g, t in live_groups.items()) or 'none'}) -> {out}")
    if failed:
        stale = [p for name in failed for p in per_file[name].values() if p.exists()]
        sys.exit(f"{len(failed)} of {len(files)} files could not be read and were skipped:\n  " + "\n  ".join(failed)
                 + "".join(f"\n  (an earlier run's output is still there: {p})" for p in stale))


def demo(args) -> None:
    """Analyse the three demonstration recordings with Kinglet-S and the German list; compare with the
    detections the release produced (demo/expected_detections.csv)."""
    files = {Path(n).name: _download(f"{DEMO_URL}/{n}", cache_dir() / "demo" / Path(n).name, h)
             for n, h in DEMO_FILES.items()}
    with warnings.catch_warnings():  # the German list holds one species the vocabulary lacks (macbus1)
        warnings.simplefilter("ignore")
        model = load("s", species=files["regionlist_de.csv"], threads=args.threads)
    with files["expected_detections.csv"].open(encoding="utf-8") as f:
        expected = {tuple(r[:4]): float(r[6]) for r in list(csv.reader(f))[1:]}
    got = {}
    print(f"{'file':34} {'start_s':>7} {'end_s':>5}  {'scientific_name':26} score")
    for audio in sorted(p for n, p in files.items() if n.endswith(".flac")):
        for d in model.analyze(audio).detections:
            got[(audio.name, f"{d['start_s']:.1f}", f"{d['end_s']:.1f}", d["label"])] = d["score"]
            print(f"{audio.name:34} {d['start_s']:7.1f} {d['end_s']:5.1f}  {d['scientific_name']:26} {d['score']:.3f}")
    bad = sorted(set(got) ^ set(expected)) + [k for k in expected if abs(got.get(k, -1) - expected[k]) > SCORE_TOL]
    if bad:
        sys.exit(f"demo FAILED: {len(bad)} detections differ from demo/expected_detections.csv: {bad}")
    print(f"\nOK: all {len(got)} detections match the expected ones (scores within {SCORE_TOL}).\n"
          f"The recordings are in {audio.parent} (WABAD excerpts, CC BY-NC 4.0).\n"
          f"Recording credits: {files['ATTRIBUTION.md']}\n"
          "Next: kinglet analyze YOUR_FOLDER --species JP   (or --species your_list.csv)")


def download(args) -> None:
    if unknown := set(args.models) - set(TIERS):
        sys.exit(f"kinglet download: unknown model {', '.join(sorted(unknown))} (choose from s, xs, b)")
    for t in args.models or ["s"]:
        fetch(f"kinglet-{t}-{MODEL_VERSION}.power.onnx")
        fetch(f"kinglet-{t}-{MODEL_VERSION}.headpack.npz")
    print(f"models are in {cache_dir()} (set KINGLET_CACHE to use another folder)")


def export(args) -> None:
    from .perch import export_perch

    if importlib.util.find_spec("onnx") is None:  # before downloading ~150 MB
        sys.exit("export-perch needs the onnx package: pip install 'kinglet-bio[mcu]'")
    labels = export_perch(fetch(f"kinglet-{args.model}-{MODEL_VERSION}.onnx"),
                          fetch(f"kinglet-{args.model}-{MODEL_VERSION}.headpack.npz"), args.out)
    print(f"wrote {args.out} and {labels}")


def build(args) -> None:
    if args.region:
        species = region_species(args.region, args.ebird_key, args.out.with_suffix(".species.csv"))
    else:
        try:
            species = read_species_csv(args.species)
        except ValueError as e:
            sys.exit(str(e))
    try:
        report = build_pack(args.headpack, species, args.out, compact=args.compact)
    except ValueError as e:  # e.g. a vocab_index outside the vocabulary
        sys.exit(str(e))
    print(json.dumps(report, indent=1))
    print_taxonomy_matches(report.get("taxonomy_matches", []))
    if report["unmatched"]:
        print(f"WARNING: {len(report['unmatched'])} species not in the Perch vocabulary "
              f"(dead rows, never detected): {', '.join(report['unmatched'])}")
    if report["duplicates"]:
        print(f"WARNING: listed more than once, kept once: {', '.join(report['duplicates'])}")
    print(f"wrote {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="kinglet", description=__doc__.splitlines()[0])
    ap.add_argument("--version", action="version", version=f"kinglet {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    de = sub.add_parser("demo", help="analyse three public recordings and check the result")
    de.add_argument("--threads", type=int, default=4)
    de.set_defaults(fn=demo)

    an = sub.add_parser("analyze", help="detect species / sound groups, extract embeddings")
    an.add_argument("audio", nargs="+", type=Path, help="audio files and/or directories")
    an.add_argument("--model", default="s",
                    help="s (default), xs or b, downloaded on first use; or a model .onnx file (with --pack)")
    an.add_argument("--species", help="JP (317 Japanese species), a species CSV, or ebird:REGION "
                                      "(e.g. ebird:US-CA; needs an eBird API key). Default: every class")
    an.add_argument("--pack", type=Path, help="a head pack .npz from build-pack, instead of --species")
    an.add_argument("--format", default="kinglet",
                    help="kinglet (default), birdnet (BirdNET-Analyzer CSV columns), raven (a selection table "
                         "per audio file), audacity (a label file per audio file); several: raven,audacity")
    an.add_argument("--out", type=Path, help="a file name with an extension (det.csv) holds one table "
                                             "(default kinglet_detections.csv); a name without one, or an "
                                             "existing folder, is a folder (default kinglet_results/ for other "
                                             "formats)")
    an.add_argument("--top-k", type=int, default=3, help="keep at most the k best species per window")
    an.add_argument("--min-score", type=float, default=0.1,
                    help="drop species rows below this softmax probability; 0.1 is the operating "
                         "point used by the Perch ecosystem and in the Kinglet evaluations")
    an.add_argument("--hop", type=float, default=5.0, help="window hop in seconds")
    an.add_argument("--threads", type=int, default=4)
    an.add_argument("--embeddings", type=Path, default=None, help="directory for per-file .npz embeddings")
    an.add_argument("--ebird-key", help="eBird API key for --species ebird:REGION (default: $EBIRD_API_KEY)")
    an.add_argument("--names", default="en", metavar="LANG",
                    help="language of the common names: en (default, comes with Kinglet) or e.g. ja, de, fr "
                         "(from a separate CC BY-SA 4.0 file, downloaded on first use)")
    an.add_argument("--names-file", type=Path, help="that file, if you have it locally (kinglet-names-v1.csv.gz)")
    an.set_defaults(fn=analyze)

    dl = sub.add_parser("download", help="download models ahead of time (for offline use)")
    dl.add_argument("models", nargs="*", help="s, xs and/or b (default: s)")  # no choices=: Python 3.10's
    # argparse rejects an empty list against them
    dl.set_defaults(fn=download)

    ex = sub.add_parser("export-perch", help="write the model in the layout of the Perch 2.0 ONNX (for Perch-Hoplite)")
    ex.add_argument("--model", choices=TIERS, default="s", help="s (default), xs or b")
    ex.add_argument("--out", type=Path, required=True, help="output .onnx (the class list goes next to it)")
    ex.set_defaults(fn=export)

    bp = sub.add_parser("build-pack", help="fold the full-vocabulary head onto a species list (a file)")
    bp.add_argument("--headpack", type=Path, required=True, help=".headpack.npz release asset")
    src = bp.add_mutually_exclusive_group(required=True)
    src.add_argument("--species", type=Path,
                     help="CSV: scientific_name (+ ebird_code, common_name, japanese_name, vocab_index)")
    src.add_argument("--region", help="eBird region code (US-CA, CR, AU-NSW, ...): fetch its species "
                                      "list from the eBird API")
    bp.add_argument("--ebird-key", help="eBird API key for --region (default: $EBIRD_API_KEY)")
    bp.add_argument("--out", type=Path, required=True, help="output pack .npz")
    bp.add_argument("--compact", action="store_true",
                    help="approximate ~2 MB pack (ridge-fitted 'other' row) for microcontrollers / "
                         "low-memory use; the default exact pack carries the full head (~26-38 MB)")
    bp.set_defaults(fn=build)

    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):  # a file name the console cannot show must not stop the run
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    warnings.formatwarning = lambda message, *_, **__: f"WARNING: {message}\n"  # no source line for users
    try:
        args.fn(args)
    except (FileNotFoundError, DownloadError) as e:  # a missing model, list or ffmpeg, a failed download: one line
        sys.exit(str(e))


if __name__ == "__main__":
    main()
