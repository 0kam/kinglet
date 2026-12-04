# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""kinglet CLI: analyze audio on a laptop CPU; build regional head packs.

kinglet analyze
  Writes one detections CSV (file, start_s, end_s, label, scientific_name, japanese_name, score)
  with every window x species whose score >= --min-score, plus one row per sound group
  (human_voice, vehicle, ...) whose score passes that group's own operating threshold
  (groups without a calibrated threshold are skipped; see MODEL_CARD.md). Optionally one .npz
  of embeddings per audio file (t_start, embedding; L2-normalised) for downstream probes / similarity
  search.

kinglet build-pack
  Folds the full-vocabulary head (the .headpack.npz release asset) onto your species list:
  a CSV with columns ebird_code, scientific_name (+ optional japanese_name, vocab_index), or
  an eBird region code (--region; needs a free eBird API key, writes <out>.species.csv too).
  The default pack is exact (full 14,795-way softmax read at your species); --compact writes the
  ~2 MB approximate pack for microcontrollers / low-memory use.

Usage:
  kinglet analyze recordings/ --model kinglet-s.onnx --pack kinglet-s.pack-jp.npz --out det.csv
  kinglet build-pack --headpack kinglet-s.headpack.npz --species my_region.csv --out pack_my.npz
  kinglet build-pack --headpack kinglet-s.headpack.npz --region US-CA --out pack_us-ca.npz
"""

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
from pathlib import Path

import numpy as np

from . import Kinglet, __version__, stream
from .pack import build_pack, fetch_region_species, read_species_csv

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".wma", ".aac", ".opus"}


def gather(paths: list[Path]) -> list[tuple[Path, str]]:
    """Audio files under the given files and directories, each with its path relative to the folder that holds
    all inputs ('/'-separated): unique, so recorders that reuse file names in their own folders stay apart."""
    files = []
    for p in paths:
        files += sorted(q for q in p.rglob("*") if q.suffix.lower() in AUDIO_EXTS) if p.is_dir() else [p]
    base = os.path.commonpath([os.path.abspath(p if p.is_dir() else p.parent) for p in paths])
    return [(f, Path(os.path.relpath(f, base)).as_posix()) for f in files]


def analyze(args) -> None:
    model = Kinglet(args.model, args.pack, threads=args.threads)
    files = gather(args.audio)
    if not files:
        sys.exit("no audio files found")
    live_groups = {g: t for g, t in model.groups.items() if t is not None}
    t0, audio_s, n_det, failed = time.time(), 0.0, 0, []
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "start_s", "end_s", "label", "scientific_name", "japanese_name", "score"])
        for k, (path, name) in enumerate(files, 1):
            try:  # rows are written once the whole file has been read
                blocks = [(st, *model.run(wins)) for st, wins in stream(path, args.hop)]
            except RuntimeError as e:  # unreadable file: skip it, list it at the end
                failed.append(name)
                print(f"[{k}/{len(files)}] {name}: skipped ({e})", file=sys.stderr, flush=True)
                continue
            starts, emb, scores = (np.concatenate([b[i] for b in blocks]) for i in range(3))
            gscores = {g: np.concatenate([b[3][g] for b in blocks]) for g in live_groups}
            audio_s += starts[-1] + 5.0
            top = np.argsort(-scores, axis=1)[:, : args.top_k]
            for i, row in enumerate(top):
                for j in row:
                    if scores[i, j] < args.min_score:
                        break
                    code, sci, ja = model.classes[j]
                    w.writerow([name, f"{starts[i]:.1f}", f"{starts[i] + 5.0:.1f}", code, sci,
                                ja, f"{scores[i, j]:.3f}"])
                    n_det += 1
                for g, thr in live_groups.items():
                    if gscores[g][i] >= thr:
                        w.writerow([name, f"{starts[i]:.1f}", f"{starts[i] + 5.0:.1f}", g, "",
                                    "", f"{gscores[g][i]:.4f}"])
                        n_det += 1
            if args.embeddings:
                npz = args.embeddings / (name + ".npz")
                npz.parent.mkdir(parents=True, exist_ok=True)
                np.savez(npz, t_start=starts, embedding=emb.astype(np.float16))
            el = time.time() - t0
            print(f"[{k}/{len(files)}] {name}: {len(starts)} windows | total {audio_s / 3600:.2f} h "
                  f"in {el:.0f} s ({audio_s / max(el, 1e-9):.0f}x realtime)", flush=True)
    print(f"{n_det} rows (species top {args.top_k}/window >= {args.min_score}; groups: "
          f"{', '.join(f'{g} >= {t}' for g, t in live_groups.items()) or 'none'}) -> {args.out}")
    if failed:
        sys.exit(f"{len(failed)} of {len(files)} files could not be read and were skipped:\n  " + "\n  ".join(failed))


def build(args) -> None:
    if args.region:
        key = args.ebird_key or os.environ.get("EBIRD_API_KEY")
        if not key:
            sys.exit("--region needs an eBird API key: pass --ebird-key or set EBIRD_API_KEY "
                     "(free key: https://ebird.org/api/keygen)")
        try:
            species = fetch_region_species(args.region, key)
        except urllib.error.URLError as e:  # HTTPError included; neither message carries the key
            sys.exit(f"eBird API error for region {args.region}: {e}")
        if not species:
            sys.exit(f"eBird returned no species for region {args.region} (check the region code)")
        sp_csv = args.out.with_suffix(".species.csv")
        with sp_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, ["ebird_code", "scientific_name"])
            w.writeheader()
            w.writerows(species)
        print(f"{len(species)} species in {args.region} -> {sp_csv} (edit and rerun with --species)")
    else:
        try:
            species = read_species_csv(args.species)
        except ValueError as e:
            sys.exit(str(e))
    report = build_pack(args.headpack, species, args.out, compact=args.compact)
    print(json.dumps(report, indent=1))
    if report["unmatched"]:
        print(f"WARNING: {len(report['unmatched'])} species not in the Perch vocabulary "
              f"(dead rows, never detected): {', '.join(report['unmatched'])}")
    print(f"wrote {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="kinglet", description=__doc__.splitlines()[0])
    ap.add_argument("--version", action="version", version=f"kinglet {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    an = sub.add_parser("analyze", help="detect species / sound groups, extract embeddings")
    an.add_argument("audio", nargs="+", type=Path, help="audio files and/or directories")
    an.add_argument("--model", type=Path, required=True, help="Kinglet trunk .onnx (power or waveform input)")
    an.add_argument("--pack", type=Path, required=True, help="regional head pack .npz")
    an.add_argument("--out", type=Path, default=Path("kinglet_detections.csv"))
    an.add_argument("--top-k", type=int, default=3, help="keep at most the k best species per window")
    an.add_argument("--min-score", type=float, default=0.1,
                    help="drop species rows below this softmax probability; 0.1 is the operating "
                         "point used by the Perch ecosystem and in the Kinglet evaluations")
    an.add_argument("--hop", type=float, default=5.0, help="window hop in seconds")
    an.add_argument("--threads", type=int, default=4)
    an.add_argument("--embeddings", type=Path, default=None, help="directory for per-file .npz embeddings")
    an.set_defaults(fn=analyze)

    bp = sub.add_parser("build-pack", help="fold the full-vocabulary head onto a species list")
    bp.add_argument("--headpack", type=Path, required=True, help=".headpack.npz release asset")
    src = bp.add_mutually_exclusive_group(required=True)
    src.add_argument("--species", type=Path,
                     help="CSV: ebird_code, scientific_name (+ japanese_name, vocab_index)")
    src.add_argument("--region", help="eBird region code (US-CA, CR, AU-NSW, ...): fetch its species "
                                      "list from the eBird API")
    bp.add_argument("--ebird-key", help="eBird API key for --region (default: $EBIRD_API_KEY)")
    bp.add_argument("--out", type=Path, required=True, help="output pack .npz")
    bp.add_argument("--compact", action="store_true",
                    help="approximate ~2 MB pack (ridge-fitted 'other' row) for microcontrollers / "
                         "low-memory use; the default exact pack carries the full head (~26-38 MB)")
    bp.set_defaults(fn=build)

    args = ap.parse_args()
    try:
        args.fn(args)
    except FileNotFoundError as e:  # a missing model, pack, list or ffmpeg: one line, not a traceback
        sys.exit(str(e))


if __name__ == "__main__":
    main()
