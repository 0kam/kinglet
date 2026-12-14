# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""Regional head packs: build one from a headpack bundle, load one for scoring.

A v0.3 model is a trunk ONNX (waveform -> embedding + trunk feature h) plus a head pack
folding the full 14,795-class Perch vocabulary onto
<region species> + <sound-group member classes> + "other". Two kinds:

- exact (default): the full head plus the column of each pack row; scores are the full 14,795-way
  softmax read at those columns (~26-38 MB, fp16 like the headpack; the default on computers).
- compact (build_pack(compact=True)): species rows slice exactly from the full head; the "other"
  row is a ridge fit of the exact out-of-pack logsumexp on calibration features shipped inside the
  headpack (closed form, seconds on a laptop). Scores are softmax probabilities over the pack rows
  (~2 MB; for microcontrollers / low-memory use; approximate, see MODEL_CARD.md).

Group scores are sums of member probabilities.

Pack npz fields: W (R, d) f32, b (R,) f32, codes (R,) str (species codes, member class names,
"other" last), n_species, scientific_name/japanese_name/common_name (n_species,), groups json,
group_thresholds json, meta json (build report included). An exact pack instead stores the full
head W (V + 1, d), b (V + 1,) (the last row is dead: unmatched species point at it) and
cols (R - 1,) int, the full-head row of every pack row but "other".

A species list comes from a CSV or, for any eBird region, from the eBird API (free key). Without a
list (species=None) every vocabulary class outside the sound groups is a species row.
`kinglet.load` folds in memory (fold); `kinglet build-pack` writes the same fields to a file (build_pack).
"""

import csv
import json
import urllib.parse
import urllib.request
from functools import cache
from importlib import resources
from pathlib import Path, PureWindowsPath

import numpy as np

RIDGE_LAMBDA = 1.0
DEAD_BIAS = -1.0e9  # species absent from the vocabulary keep an exact-0 probability row
CHUNK = 2048
EBIRD_API = "https://api.ebird.org/v2"
EBIRD_CHUNK = 200  # species codes per taxonomy request (keeps the URL short)


def default_groups() -> tuple[dict[str, list[str]], dict[str, float | None]]:
    """The shipped FSD50K class -> group mapping and per-group operating thresholds."""
    d = json.loads(resources.files("kinglet").joinpath("groups.json").read_text())
    return d["groups"], d["thresholds"]


def load_pack(pack: str | Path | dict) -> dict:
    """A pack from its .npz file, or from the fields fold() returns."""
    if not isinstance(pack, dict):
        with np.load(pack, allow_pickle=False) as z:  # closed at once (Windows cannot delete an open file)
            pack = dict(z)
    pack = dict(pack)
    for k in ("groups", "group_thresholds", "meta"):
        pack[k] = json.loads(str(pack[k]))
    pack["n_species"] = int(pack["n_species"])
    codes = [str(c) for c in pack["codes"]]
    pack["group_cols"] = {g: np.array([codes.index(m) for m in members])
                          for g, members in pack["groups"].items()}
    return pack


def read_species_csv(path: str | Path) -> list[dict]:
    """Read a UTF-8 CSV with a required scientific_name column and optional ebird_code, common_name,
    japanese_name and vocab_index columns. If a row has an ebird_code but no scientific_name or
    vocab_index, fold keeps it as unmatched and the CLI warns. A UTF-8 byte-order mark is accepted."""
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, restval="")
            fields, rows = reader.fieldnames or [], list(reader)
    except UnicodeDecodeError:
        raise ValueError(f"{path} is not UTF-8 text: save it as 'CSV UTF-8'") from None
    if "scientific_name" not in fields:
        raise ValueError(f"{path}: a species list needs a scientific_name column "
                         f"(found: {', '.join(fields) or 'an empty file'})")
    if not rows:
        raise ValueError(f"{path}: the species list has no species")
    return rows


@cache
def _taxonomy_synonyms() -> dict[str, str]:
    rows = read_species_csv(Path(__file__).with_name("taxonomy-synonyms.csv"))
    return {r["scientific_name"]: r["class_name"] for r in rows}


def species_rows(species: list[dict], lab_idx: dict[str, int], *,
                 keep_duplicate_classes: bool = False) -> tuple[list[dict], np.ndarray, list, list]:
    """(rows, vocabulary index of each row, unmatched codes, codes dropped as duplicates) for a species list from
    a CSV or from Python: values stripped of spaces, ebird_code defaulting to the scientific name, vocab_index
    pinning the vocabulary row exactly (-1: a species the vocabulary lacks), else scientific_name matched
    directly or through the packaged taxonomy synonyms. In the latter case class_name records the model label.
    A row naming the same class as an earlier row is kept
    once: it would be reported twice and take two top-k places. keep_duplicate_classes preserves the
    original rows when rebuilding a pack that predates this rule."""
    rows, vidx, unmatched, dups, seen = [], [], [], [], set()
    for r in species:
        r = {k: v.strip() if isinstance(v, str) else v for k, v in r.items()}
        r.pop("class_name", None)  # a previous build's output CSV may be used as the input list
        vi = r.get("vocab_index")
        if not r.get("scientific_name") and vi in (None, ""):
            if not r.get("ebird_code"):
                raise ValueError(f"a species row needs a scientific_name: {r}")
            vi = -1  # the eBird taxonomy did not resolve this code
        r["scientific_name"] = r.get("scientific_name") or ""
        code = r["ebird_code"] = r.get("ebird_code") or r["scientific_name"]
        try:
            i = int(vi) if vi not in (None, "") else lab_idx.get(r["scientific_name"], -1)
        except ValueError:
            raise ValueError(f"vocab_index {vi!r} of {code} is not a whole number") from None
        if i < 0 and vi in (None, ""):
            class_name = _taxonomy_synonyms().get(r["scientific_name"])
            if class_name in lab_idx:
                r["class_name"] = class_name
                i = lab_idx[class_name]
        if not -1 <= i < len(lab_idx):
            raise ValueError(f"vocab_index {i} of {code} is outside the vocabulary "
                             f"(0 to {len(lab_idx) - 1}, or -1 for a species it lacks)")
        if i >= 0 and i in seen and not keep_duplicate_classes:
            dups.append(code)
            continue
        seen.add(i)
        if i < 0:
            unmatched.append(code)
        rows.append(r)
        vidx.append(i)
    return rows, np.array(vidx, dtype=int), unmatched, dups


def _ebird_get(path: str, key: str):
    req = urllib.request.Request(f"{EBIRD_API}/{path}", headers={"X-eBirdApiToken": key})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def fetch_region_species(region: str, key: str) -> list[dict]:
    """eBird species list of a region (US-CA, CR, AU-NSW, ...) as ebird_code + scientific_name rows.
    Names come from the current eBird taxonomy. Folding resolves documented renames to Perch classes
    and lists species without a match in the build report. Non-species taxa (spuhs, hybrids, forms)
    are dropped; codes the taxonomy does not resolve are kept with an empty name (dead rows too)."""
    codes = _ebird_get(f"product/spplist/{urllib.parse.quote(region)}", key)
    tax = {}
    for i in range(0, len(codes), EBIRD_CHUNK):
        q = urllib.parse.urlencode({"fmt": "json", "species": ",".join(codes[i : i + EBIRD_CHUNK])},
                                   safe=",")
        tax |= {t["speciesCode"]: t for t in _ebird_get(f"ref/taxonomy/ebird?{q}", key)}
    return [{"ebird_code": c, "scientific_name": tax.get(c, {}).get("sciName", "")}
            for c in codes if tax.get(c, {}).get("category", "species") == "species"]


def build_pack(headpack: str | Path, species: list[dict] | None, out: str | Path,
               groups: dict[str, list[str]] | None = None,
               group_thresholds: dict[str, float | None] | None = None,
               ridge_lambda: float = RIDGE_LAMBDA, compact: bool = False) -> dict:
    """Fold the full head onto a species list and write the pack; returns the build report (also stored in
    meta). Writes an exact pack, or with compact=True the approximate compact pack (see module doc)."""
    fields, report = fold(headpack, species, groups, group_thresholds, ridge_lambda, compact)
    np.savez(Path(out), **fields)
    return report


def fold(headpack: str | Path, species: list[dict] | None = None,
         groups: dict[str, list[str]] | None = None,
         group_thresholds: dict[str, float | None] | None = None,
         ridge_lambda: float = RIDGE_LAMBDA, compact: bool = False, *,
         keep_duplicate_classes: bool = False) -> tuple[dict, dict]:
    """(pack fields, build report): the pack build_pack writes, in memory. species=None: every vocabulary
    class outside the sound groups, labelled by its name."""
    with np.load(headpack, allow_pickle=False) as hp:
        W, b, labels = hp["W"], hp["b"].astype(np.float32), hp["labels"]  # W stays fp16 in an exact pack
        hp_meta = json.loads(str(hp["meta"]))
        # Training-host paths are private and play no part in folding a regional pack.
        ckpt = hp_meta.get("ckpt")
        if isinstance(ckpt, str) and (ckpt.startswith("/") or PureWindowsPath(ckpt).is_absolute()):
            del hp_meta["ckpt"]
        calib = (hp["calib_h"], hp["calib_is_holdout"]) if compact else None
    lab_idx = {str(n): i for i, n in enumerate(labels)}
    if groups is None:
        groups, dft = default_groups()
        group_thresholds = group_thresholds or dft
    group_thresholds = group_thresholds or {}
    members = [m for ms in groups.values() for m in ms]
    if species is None:
        in_group = set(members)
        species = [{"ebird_code": n, "scientific_name": n, "vocab_index": i}
                   for n, i in lab_idx.items() if n not in in_group]

    species, vidx, unmatched, dups = species_rows(species, lab_idx, keep_duplicate_classes=keep_duplicate_classes)
    matches = [{k: r[k] for k in ("ebird_code", "scientific_name", "class_name")}
               for r in species if "class_name" in r]
    # Keep packs without taxonomy matches (including JP) byte-identical to previous releases.
    taxonomy = {"taxonomy_matches": matches} if matches else {}
    assert len(set(members)) == len(members), "a class may belong to one group only"
    midx = np.array([lab_idx[m] for m in members], dtype=int)  # shipped groups always resolve; {} = no group rows
    overlap = set(vidx[vidx >= 0]) & set(midx)
    assert not overlap, f"species rows overlap group members: {sorted(overlap)}"

    in_mask = np.zeros(len(labels), bool)
    in_mask[vidx[vidx >= 0]] = True
    in_mask[midx] = True
    out_idx = np.flatnonzero(~in_mask)

    n_sp = len(vidx)
    codes = [r["ebird_code"] for r in species] + members + ["other"]
    common = {"codes": np.array(codes), "n_species": n_sp,
              "scientific_name": np.array([r.get("scientific_name", "") for r in species]),
              "japanese_name": np.array([r.get("japanese_name", "") for r in species]),
              "common_name": np.array([r.get("common_name", "") for r in species]),
              "groups": json.dumps(groups), "group_thresholds": json.dumps(group_thresholds)}
    if not compact:
        report = {"exact": True, "n_species": n_sp, "unmatched": unmatched, "duplicates": dups,
                  "n_group_rows": len(midx), **taxonomy}
        return dict(W=np.vstack([W, np.zeros((1, W.shape[1]), W.dtype)]),
                    b=np.append(b, DEAD_BIAS).astype(np.float32),
                    cols=np.concatenate([np.where(vidx >= 0, vidx, len(labels)), midx]),
                    meta=json.dumps({"headpack_meta": hp_meta} | report), **common), report

    # exact out-of-pack logsumexp on the calibration features, chunked (W alone is ~40 MB)
    W = W.astype(np.float32)
    h, is_ho = calib[0].astype(np.float32), calib[1]
    cols = np.concatenate([np.where(vidx >= 0, vidx, 0), midx])
    z = np.empty(len(h), np.float32)
    p_in = np.empty((len(h), len(cols)), np.float32)  # exact folded probs for the report
    for i in range(0, len(h), CHUNK):
        lg = h[i : i + CHUNK] @ W.T + b
        mx = lg.max(1, keepdims=True)
        e = np.exp(lg - mx)
        if out_idx.size:
            z[i : i + CHUNK] = np.log(e[:, out_idx].sum(1)) + mx[:, 0]
        p_in[i : i + CHUNK] = e[:, cols] / e.sum(1, keepdims=True)
    p_in[:, :n_sp][:, vidx < 0] = 0.0

    d = W.shape[1]
    Wp = np.zeros((len(cols) + 1, d), np.float32)
    bp = np.full(len(cols) + 1, DEAD_BIAS, np.float32)
    Wp[:-1], bp[:-1] = W[cols], b[cols]
    Wp[:n_sp][vidx < 0], bp[:n_sp][vidx < 0] = 0.0, DEAD_BIAS
    if out_idx.size:  # otherwise "other" keeps zero weights and DEAD_BIAS
        ht = np.hstack([h[~is_ho], np.ones((int((~is_ho).sum()), 1))]).astype(np.float64)
        A = ht.T @ ht + ridge_lambda * np.eye(ht.shape[1])
        wb = np.linalg.solve(A, ht.T @ z[~is_ho].astype(np.float64))
        Wp[-1], bp[-1] = wb[:-1], wb[-1]

    # holdout report in probability space (where the operating threshold lives)
    hh, pe = h[is_ho], p_in[is_ho]
    lg = hh @ Wp.T + bp
    e = np.exp(lg - lg.max(1, keepdims=True))
    pp = (e / e.sum(1, keepdims=True))[:, :-1]
    fire_pack, fire_full = (pp[:, :n_sp] > 0.1).any(1), (pe[:, :n_sp] > 0.1).any(1)
    report = {
        "exact": False, "n_species": n_sp, "unmatched": unmatched, "duplicates": dups, "n_group_rows": len(midx),
        "holdout_windows": int(is_ho.sum()),
        "prob_err_mean": float(np.abs(pp - pe).mean()), "prob_err_max": float(np.abs(pp - pe).max()),
        "fire@0.1_disagree": float((fire_pack != fire_full).mean()),
        **taxonomy,
    }

    return dict(W=Wp, b=bp, meta=json.dumps({"headpack_meta": hp_meta, "ridge_lambda": ridge_lambda} | report),
                **common), report
