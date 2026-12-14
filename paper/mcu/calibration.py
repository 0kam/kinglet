"""Trace focal calibration windows to the source recording and select attributed windows by licence.

The part NPZ contains the recording ID and start time for each row of its sibling mel NPY.
Training manifests define the validation split. Their source-specific metadata supplies the
recording licence and credit. All indices in the output CSV are zero based.
"""

import csv
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Recording:
    source: str
    author: str
    licence: str
    url: str
    archive_member: str = ""


def licence_uri(value: str) -> str:
    """Keep recording-specific CC versions/ports and Macaulay's original terms."""
    value = str(value).strip()
    # iNaturalist's sound API uses unversioned codes. The site links these codes to the
    # deeds at https://www.inaturalist.org/pages/search+urls (Media and observation licenses).
    if value == "cc0":
        return "https://creativecommons.org/publicdomain/zero/1.0/"
    if value in {"cc-by", "cc-by-nc", "cc-by-nd", "cc-by-sa", "cc-by-nc-nd", "cc-by-nc-sa"}:
        return f"https://creativecommons.org/licenses/{value[3:]}/4.0/"
    return re.sub(r"^(?:https?:)?//creativecommons\.org/", "https://creativecommons.org/", value)


def licence_family(uri: str) -> str:
    """Match exact CC0 or Attribution deeds. Other CC variants and unknown terms stay out."""
    if re.fullmatch(r"https://creativecommons\.org/publicdomain/zero/1\.0/?", uri):
        return "cc0"
    if re.fullmatch(r"https://creativecommons\.org/licenses/by/(?:1\.0|2\.[015]|3\.0|4\.0)"
                    r"(?:/[a-z]{2}|/scotland)?/?", uri):
        return "cc-by"
    return ""


def _japan_recordings(wanted: set[str]) -> dict[str, Recording]:
    import pandas as pd

    from common.config import AUDIO_ROOT

    audio = AUDIO_ROOT / "audio"
    meta = pd.read_parquet(AUDIO_ROOT / "metadata/unified_metadata_v3.parquet",
                           columns=["recording_id", "source", "license"])
    meta = meta.loc[meta.recording_id.isin(wanted)].fillna("")
    result = {rid: Recording(src, "", licence_uri(lic), "") for rid, src, lic in
              meta.itertuples(index=False, name=None)}

    def credit(rid, raw_licence, author, url, member=""):
        recording = result[rid]
        # A join with a conflicting licence is ambiguous. Do not silently choose between them.
        if licence_uri(raw_licence) != recording.licence:
            raise ValueError(f"{rid}: conflicting source licences {raw_licence!r} and {recording.licence!r}")
        result[rid] = Recording(recording.source, author.strip(), recording.licence, url, member)

    def rows(path, fields):
        df = pd.read_parquet(audio / path, columns=["recording_id", "license", *fields])
        matched = df.loc[df.recording_id.isin(result)].fillna("")
        if (matched.groupby("recording_id").license.nunique() > 1).any():
            raise ValueError(f"{path}: multiple licences for a recording")
        return matched.drop_duplicates("recording_id").itertuples(index=False, name=None)

    for rid, lic, author in rows("xeno-canto/metadata/xc_metadata.parquet", ["xc_recordist"]):
        credit(rid, lic, author, "https://xeno-canto.org/" + rid.split(":")[1])
    for rid, lic, author in rows("macaulay/metadata/ml_metadata.parquet", ["ml_user"]):
        credit(rid, lic, author, "https://macaulaylibrary.org/asset/" + rid.split(":")[1])
    for rid, lic, attr, observer, obs in rows("inat-api/metadata/inat_api_metadata.parquet",
                                              ["inat_api_attribution", "inat_api_observer", "inat_api_obs_id"]):
        author = observer if attr == "no rights reserved" else (attr or observer)
        credit(rid, lic, author, f"https://www.inaturalist.org/observations/{int(obs)}")
    for split in ("train", "val"):
        data = json.loads((audio / f"inat-sounds/annotations/{split}.json").read_text())
        licences = {lic["id"]: lic["url"] for lic in data["licenses"]}
        for item in data["audio"]:
            rid = f"inat:{item['id']}"
            if rid in result:
                credit(rid, licences[item["license"]], item.get("rights_holder") or "",
                       f"https://ml-inat-competition-datasets.s3.amazonaws.com/sounds/2024/{split}.tar.gz",
                       item["file_name"])
    return result


def _recordings() -> dict[str, dict[str, Recording]]:
    import pandas as pd

    from common.config import DOWNLOADS
    from train.train_distill import SOURCES

    result = {}
    for source, manifest in SOURCES.items():
        data = pd.read_parquet(manifest, columns=["rec_id", "split"])
        wanted = set(data.loc[data.split == "val", "rec_id"])
        if source == "emb_train60":
            result[source] = _japan_recordings(wanted)
            continue
        name = {"emb_xcm60": "XCM", "emb_xcl60": "XCL"}[source]
        meta = pd.read_parquet(DOWNLOADS / f"birdset_{name}/{name}/{name}_metadata.parquet",
                               columns=["filepath", "license", "licence", "recordist"])
        meta["rec_id"] = meta.filepath.str.extract(r"(XC\d+)\.ogg$")[0]
        meta = meta.loc[meta.rec_id.isin(wanted)].fillna("")
        records = {}
        for row in meta.itertuples():
            licence = licence_uri(row.license or row.licence)
            if row.licence and licence_uri(row.licence) != licence:
                raise ValueError(f"{row.rec_id}: conflicting BirdSet licences")
            records[row.rec_id] = Recording(f"BirdSet {name} (Xeno-canto)", row.recordist, licence,
                                            f"https://xeno-canto.org/{row.rec_id[2:]}")
        result[source] = records
    return result


def _select(candidates, n_parts: int, per_part: int, count: int):
    """Apply the historical stride first, then spread a shortfall over all available parts."""
    full = [(p, rows) for p, rows in candidates if len(rows) >= per_part]
    if len(full) >= n_parts and count == n_parts * per_part:
        chosen = full[::len(full) // n_parts][:n_parts]
        counts = [per_part] * n_parts
    else:
        chosen = [(p, rows) for p, rows in candidates if len(rows)]
        capacity = np.array([len(rows) for _, rows in chosen], dtype=int)
        if capacity.sum() < count:
            raise ValueError(f"Only {capacity.sum()} eligible validation windows in {len(chosen)} parts "
                             f"after relaxing the spread; {count} requested.")
        # Give one row at a time to each part with room. Space the last partial round evenly.
        counts = np.zeros(len(chosen), dtype=int)
        remaining = count
        while remaining:
            available = np.flatnonzero(counts < capacity)
            take = min(remaining, len(available))
            counts[available[np.linspace(0, len(available) - 1, take).astype(int)]] += 1
            remaining -= take
        print(f"Relaxed calibration spread across {np.count_nonzero(counts)} parts.")
    return [(p, rows[np.linspace(0, len(rows) - 1, n).astype(int)])
            for (p, rows), n in zip(chosen, counts) if n]


def _windows(selected, recordings, mu, sd):
    wins, attribution = [], []
    for p, rows in selected:
        path = p["npz"]
        values = np.asarray(np.load(p["npy"], mmap_mode="r")[rows], np.float32)
        wins.append(((values - mu) / sd)[:, None].astype(np.float16))
        with np.load(path) as index:
            ids, offsets = index["ids"][rows], index["t_start"][rows]
        for row, rid, offset in zip(rows, ids, offsets):
            rec = recordings[path.parent.name].get(rid, Recording(path.parent.name, "", "", ""))
            attribution.append(dict(window=len(attribution), part=f"{path.parent.name}/{path.stem}",
                                    row=int(row), recording_id=rid, offset_s=float(offset), **asdict(rec)))
    return np.concatenate(wins), attribution


def _write_csv(path, attribution):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(attribution[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(attribution)


def licensed_mels(n_parts: int, per_part: int, mu: float, sd: float, licences: str,
                  attribution_path: Path, *, count: int | None = None) -> np.ndarray:
    """Generate attributed validation mels without replacement; fail if the pool is too small."""
    allowed = {lic.strip().lower() for lic in licences.split(",")}
    if not allowed <= {"cc0", "cc-by"}:
        raise ValueError("--calib-licences accepts only cc0 and cc-by")
    count = n_parts * per_part if count is None else count
    if count <= 0:
        raise ValueError("calibration count must be positive")
    from train.train_distill import SOURCES, parts_index

    records = _recordings()
    eligible = {}
    for source, recordings in records.items():
        families = {}
        for rid, rec in recordings.items():
            family = licence_family(rec.licence)
            if family in allowed and rec.author and rec.url:
                families[rid] = family
        eligible[source] = families
    candidates, population = [], Counter()
    for p in parts_index(0, SOURCES):
        rows = np.flatnonzero(p["val"])
        with np.load(p["npz"]) as index:
            ids = index["ids"][rows]
        families = eligible[p["npz"].parent.name]
        matches = np.array([rid in families for rid in ids], dtype=bool)
        population.update(families[rid] for rid in ids[matches])
        candidates.append((p, rows[matches]))
    print(f"Attributed validation windows by source licence: {dict(population)}; "
          f"{sum(len(rows) >= per_part for _, rows in candidates)} parts with at least {per_part}.")
    selected = _select(candidates, n_parts, per_part, count)
    mels, attribution = _windows(selected, records, mu, sd)
    _write_csv(attribution_path, attribution)
    print(f"Selected calibration licences: {dict(Counter(r['licence'] for r in attribution))}")
    return mels


def audit_deployed(ckpt: Path, calib: Path, csv_path: Path):
    """Recover attribution only after the selected part rows reproduce the deployed fp16 array."""
    import torch

    from train.train_distill import SOURCES, parts_index

    cfg = torch.load(ckpt, map_location="cpu", weights_only=False)["cfg"]
    selected = _select([(p, np.flatnonzero(p["val"])) for p in parts_index(0, SOURCES)], 8, 64, 512)
    mels, attribution = _windows(selected, _recordings(), cfg["mel_mu"], cfg["mel_sd"])
    with np.load(calib) as cached:
        expected = cached["mels"]
        if expected.dtype != mels.dtype or expected.shape != mels.shape or expected.tobytes() != mels.tobytes():
            raise ValueError("The selected rows do not reproduce the deployed calibration data")
    _write_csv(csv_path, attribution)
    print(f"{len(mels)} verified windows. Recording licences: {dict(Counter(r['licence'] for r in attribution))}")


if __name__ == "__main__":
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description="Reconstruct and verify each deployed calibration row.")
    parser.add_argument("--ckpt", type=Path, required=True, help="checkpoint containing mel normalisation")
    parser.add_argument("--calib", type=Path, required=True, help="original deployed calibration NPZ")
    parser.add_argument("--csv", type=Path, required=True, help="destination for the verified window index")
    args = parser.parse_args()
    audit_deployed(args.ckpt, args.calib, args.csv)
