# Written with Claude (Anthropic) under the author's direction; see paper/README.md.
"""mcumic_v1: analysis of the desk comparison of the board's microphone with a Song Meter Micro 2.

Inputs: the board's session directory (KLnnnn/ from the card of the BIRD_SD_AUDIO=1 build: Fcccc.BIN +
Acccc.WAV), the Song Meter WAV file(s) (joined in name order; continuity checked, A6), and the
playlist + manifest of make_playlist.py. Output: one JSON with every registered readout and bug check.

Alignment: each recording is matched to the playlist by the two chirp blocks (block template over the whole
recording, then each chirp to a fraction of a sample); a straight line device sample = a + b * playlist time
through the 6 chirps corrects offset and clock drift.

Audio handled as the board handles it: the board reads 160,000 consecutive samples at its own rate (31,250 Hz
measured, rate_hz in the log header) as one 5-s window at 32 kHz, i.e. 5.12 s of sound. Every played
5-s WABAD window is therefore taken with the 0.12 s of gap after it (5.12 s from the item start):
  board      160,000 consecutive samples of the board's own recording from the aligned item start
  songmeter  the aligned 5.12 s of the Song Meter recording, resampled to rate_hz (= 160,000 samples)
  clean      the same 5.12 s of the playlist itself, resampled to rate_hz
each int16, through the same host int8 model as the board (mcu/board_pcm_test.py: host log-mel + int8 TFLite of
the flashed model; embeddings via kinglet.embedding_from_feature, as mcuboard_v1). The board's stored features
serve only bug check (1).

Readouts (experiments.tsv mcumic_v1 with its AMENDMENT 2026-12-04, A1-A6): (a) cosine of each path's
embedding to the clean one, all windows of blocks A and B; (b) on the windows of A and B whose species is in
the board's list: top-class agreement with the clean top class where that is a species (agreement on 'other'
separately), and recall of the annotated species at p > 0.1; no wording class below 100 such windows;
(c) relative response board / Song Meter on the pink noise (Welch, third-octave bands 200 Hz - 12.5 kHz,
noise floor subtracted), referenced to the 1 kHz band, unreferenced difference alongside; (d) tone level and
floor (speaker silent) in the 1-kHz third-octave band, per device, and the difference; (e) the board's rate
(header) and its drift against the Song Meter. Bug checks: (1) board vs host int8 on the board's stored audio,
top-class agreement >= 0.98 and mean restored-embedding cosine >= 0.98 (within-1-LSB share reported only);
(2)-(4) as registered; plus the Song Meter files' continuity from header sample counts and start times (A6;
check (3) cannot see a gap inside the recording). The wording class is set only if all pass; exit status 1
if any fails.

  python mcu/mictest/analyse_mictest.py --board /media/card/KL0003 --songmeter SMM*.wav \
      [--playlist P --manifest M] [--out results/mcumic_v1.json]
"""

import argparse
import csv
import json
import re
import sys
from datetime import datetime
from fractions import Fraction
from math import ceil
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import maximum_filter1d
from scipy.signal import correlate, oaconvolve, resample_poly, welch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # this checkout's kinglet (boardlog)
sys.path.insert(1, str(Path(__file__).resolve().parents[2]))  # paper/
from kinglet import boardlog  # noqa: E402

WIN = 160_000
FRAME_EXTRA_S = 0.12  # nominal; the exact frame is WIN / rate_hz seconds
SEARCH_S = 0.1  # each chirp is looked for within +-0.1 s of where its block puts it
TRIM_S = {"silence": 2.0, "pink": 2.0, "tone": 1.0}  # dropped at both ends (speaker wake-up, fades)
BANDS = (
    200,
    250,
    315,
    400,
    500,
    630,
    800,
    1000,
    1250,
    1600,
    2000,
    2500,
    3150,
    4000,
    5000,
    6300,
    8000,
    10000,
    12500,
)  # nominal third-octave centres; exact centres 1000 * 2^(k/3)
CENTRES = 1000.0 * 2.0 ** (np.arange(-7, 12) / 3)
P_FIRE = 0.1
# bug-check limits (registered)
TOP1_MIN, EMB_COS_MIN = 0.98, 0.98  # check (1), amendment A1: the mcuboard_v1 bound
MIN_B_WINDOWS = 100  # readout (b) needs at least this many windows of species in the board's list (A2)
GAP_TOL_S = 1.0  # Song Meter file start times have 1-s resolution (A6)
RESID_MS = 10.0
COS_EXACT = 1 - 1e-6
WORDING = (
    (0.9, "comparable to the reference recorder in this test"),
    (0.7, "somewhat lower"),
    (-np.inf, "clearly lower"),
)


# ------------------------------------------------------------------------------------------------ inputs
def load_playlist(wav: Path, manifest: Path) -> tuple[int, np.ndarray, list[dict]]:
    fs, x = wavfile.read(wav)
    with open(manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("item", "start_sample", "end_sample"):
            r[k] = int(r[k])
        for k in ("start_s", "end_s"):
            r[k] = float(r[k])
    return fs, to_float(x), rows


def to_float(x: np.ndarray) -> np.ndarray:
    if x.ndim > 1:
        x = x[:, 0]
    if x.dtype.kind == "f":
        return x.astype(np.float32)
    return (x / float(-np.iinfo(x.dtype).min)).astype(np.float32)


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)


def read_recorder(paths: list[Path]) -> tuple[int, np.ndarray, list[int]]:
    """One or more WAV files of one recorder, concatenated in the given order -> (rate, audio, samples per file)."""
    rates, parts = set(), []
    for p in paths:
        fs, x = wavfile.read(p)
        rates.add(fs)
        parts.append(to_float(x))
    if len(rates) != 1:
        raise ValueError(f"recorder files have different rates: {rates}")
    return rates.pop(), np.concatenate(parts), [len(x) for x in parts]


def start_time(path: Path) -> datetime | None:
    """A WAV file's start time: GUANO "Timestamp:" if present, else YYYYMMDD_HHMMSS in the file name."""
    with open(path, "rb") as f:
        f.seek(12)
        while (head := f.read(8)) and len(head) == 8:
            cid, size = head[:4], int.from_bytes(head[4:], "little")
            if cid == b"guan":
                m = re.search(r"^Timestamp:\s*(\S+)", f.read(size).decode("utf-8", "replace"), re.M)
                if m:
                    try:
                        return boardlog.parse_time(m[1]).replace(tzinfo=None)
                    except ValueError:
                        pass
                break
            f.seek(size + size % 2, 1)
    m = re.search(r"(\d{8})_(\d{6})", path.name)
    return datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S") if m else None


def continuity(paths: list[Path], fs: int, n_samples: list[int]) -> dict:
    """Amendment A6: gaps between consecutive Song Meter files, start time of the next minus start + length
    (from the header sample count) of the previous. Bug check (3) cannot see such a gap."""
    t = [start_time(p) for p in paths]
    files = [
        {"file": p.name, "samples": n, "seconds": round(n / fs, 3), "start": None if s is None else s.isoformat()}
        for p, n, s in zip(paths, n_samples, t)
    ]
    if len(paths) == 1:
        return {"pass": True, "files": files, "gaps_s": [], "note": "one file: nothing joined"}
    if None in t:
        return {"pass": False, "files": files, "gaps_s": None, "note": "start time missing: continuity not checkable"}
    gaps = [round((t[i + 1] - t[i]).total_seconds() - n_samples[i] / fs, 3) for i in range(len(t) - 1)]
    return {
        "pass": all(abs(g) <= GAP_TOL_S for g in gaps),
        "files": files,
        "gaps_s": gaps,
        "rule": f"|gap| <= {GAP_TOL_S} s between consecutive files (start times have 1-s resolution)",
    }


def read_board(session: Path) -> dict:
    """The board's session as one timeline in board samples from capture start: audio (int16), mask (True
    where a stored window covers the sample), and per window its start sample, stored feature and audio."""
    header, starts, feats, pcm = None, [], [], []
    files = [f for f in boardlog.chunk_files(session) if f.stat().st_size >= boardlog.HEADER_DTYPE.itemsize]
    if not files:
        raise FileNotFoundError(f"no usable F*.BIN in {session}")
    by_name = {p.name.upper(): p for p in Path(session).iterdir()}
    for f in files:
        h, rec, skipped = boardlog.read_file(f)
        if skipped["bad_records"]:  # a dropped record would shift the WAV-record correspondence
            raise ValueError(f"{f}: {skipped['bad_records']} records failed magic/CRC")
        wav = by_name.get("A" + f.name[1:-4].upper() + ".WAV")
        if wav is None:
            raise FileNotFoundError(f"{f}: no matching A*.WAV (audio build BIRD_SD_AUDIO=1 needed)")
        rate, audio = boardlog.read_wav(wav)
        header = header or h
        if (rate, h["rate_hz"], h["window_samples"]) != (header["rate_hz"],) * 2 + (WIN,):
            raise ValueError(f"{f}: rate/window differ ({rate}, {h['rate_hz']}, {h['window_samples']})")
        n = min(len(rec), len(audio) // WIN)
        starts += [int(x) * h["xfer_samples"] for x in rec["first_xfer"][:n]]
        feats.append(rec["feature"][:n])
        pcm.append(audio[: n * WIN].reshape(n, WIN))
    starts, pcm = np.array(starts), np.concatenate(pcm)
    if np.any(np.diff(starts) < WIN):
        raise ValueError("board windows overlap or are out of order")
    audio, mask = np.zeros(starts[-1] + WIN, np.int16), np.zeros(starts[-1] + WIN, bool)
    for s, w in zip(starts, pcm):
        audio[s : s + WIN], mask[s : s + WIN] = w, True
    return {
        "header": header,
        "rate": header["rate_hz"],
        "audio": audio,
        "mask": mask,
        "starts": starts,
        "feature": np.concatenate(feats),
        "pcm": pcm,
    }


# --------------------------------------------------------------------------------------------- alignment
def to_rate(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    r = Fraction(int(fs_out), int(fs_in))
    return x if r == 1 else resample_poly(x, r.numerator, r.denominator)


def locate(y: np.ndarray, tpl: np.ndarray, centre: float, half: float) -> float:
    """Start of tpl in y (fractional sample, parabolic peak) within centre +- half."""
    lo = max(0, int(centre - half))
    hi = min(len(y), int(centre + half) + len(tpl))
    c = correlate(y[lo:hi], tpl, mode="valid", method="fft")
    k = int(np.argmax(c))
    d = 0.0
    if 0 < k < len(c) - 1:
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        d = 0.5 * (c[k - 1] - c[k + 1]) / den if den else 0.0
    return lo + k + d


def align(y: np.ndarray, fs: int, x: np.ndarray, fs_x: int, rows: list[dict]) -> dict:
    """device sample = a + b * playlist time, fitted through the 6 chirps; residuals in ms of playlist time."""
    t, s = [], []
    for kind in ("chirp_start", "chirp_end"):
        cr = [r for r in rows if r["kind"] == kind]
        tpl = to_rate(x[cr[0]["start_sample"] : cr[0]["end_sample"]], fs_x, fs).astype(np.float32)
        # block position: the chirp matched filter's envelope (max over 5 ms, so clock drift between the
        # chirps of a block does not matter) summed at the block's chirp offsets
        e = maximum_filter1d(np.abs(oaconvolve(y, tpl[::-1], mode="valid")), int(0.005 * fs) | 1)
        offs = [int(round((r["start_s"] - cr[0]["start_s"]) * fs)) for r in cr]
        n = len(e) - offs[-1]
        b0 = int(np.argmax(sum(e[o : o + n] for o in offs)))
        for r, o in zip(cr, offs):
            s.append(locate(y, tpl, b0 + o, SEARCH_S * fs))
            t.append(r["start_s"])
    t, s = np.array(t), np.array(s)
    b, a = np.polyfit(t, s, 1)
    resid = (s - (a + b * t)) / b * 1000
    return {
        "a": float(a),
        "b": float(b),
        "chirp_t_s": t.tolist(),
        "chirp_sample": s.tolist(),
        "residual_ms": resid.round(4).tolist(),
    }


def cut(y: np.ndarray, fs: int, fit: dict, t0: float, rate_out: int) -> np.ndarray:
    """WIN samples at rate_out from playlist time t0 of a recording at fs (resampled; edges with margin)."""
    r = Fraction(int(rate_out), int(fs))
    up, down = r.numerator, r.denominator
    m = down * ceil(0.02 * fs / down)  # input margin, a whole number of resampler periods
    s = int(round(fit["a"] + fit["b"] * t0)) - m
    n_in = ceil(WIN * down / up) + 2 * m
    if s < 0 or s + n_in > len(y):
        raise ValueError(f"item at {t0:.2f} s lies outside the recording")
    seg = y[s : s + n_in]
    out = seg if r == 1 else resample_poly(seg, up, down)
    return out[m * up // down : m * up // down + WIN]


def frame_s(rate: int) -> float:
    return WIN / rate


# -------------------------------------------------------------------------------------------- the model
class HostInt8:
    """The flashed int8 model on the host (mcuboard_v1: host log-mel + int8 TFLite), with its class codes and
    the embedding restored from the int8 feature (released XS trunk)."""

    def __init__(self):
        from kinglet import embedding_from_feature
        from mcu.board_pcm_test import DEPLOY, N_FEAT, TRUNK_ONNX, host_models, quantize_input, tflite_run

        _, self.it, self.mel = host_models()
        pack = np.load(DEPLOY / "pack_jp_focal.npz", allow_pickle=True)  # the output layer of the flashed model
        self.codes, self.W, self.b = [str(c) for c in pack["codes"]], pack["W"].astype(np.float32), pack["b"]
        self.scale, self.zp = next(d for d in self.it.get_output_details() if d["shape"][-1] == N_FEAT)["quantization"]
        self._q, self._run = quantize_input, tflite_run
        self._emb = lambda f, s, z: embedding_from_feature(TRUNK_ONNX, f, s, z)

    def run(self, pcm16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = [self._run(self.it, self._q(self.it, self.mel(pcm16[i : i + 32]))) for i in range(0, len(pcm16), 32)]
        return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])

    def classify(self, feat: np.ndarray, scale: float, zp: int) -> np.ndarray:
        """Class probabilities from an int8 feature: softmax of the float output layer on the dequantised feature."""
        z = ((feat.astype(np.float32) - zp) * scale) @ self.W.T + self.b
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def embed(self, feat: np.ndarray, scale: float | None = None, zp: int | None = None) -> np.ndarray:
        return np.asarray(
            self._emb(feat, self.scale if scale is None else scale, self.zp if zp is None else zp), np.float32
        )


def cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)


def stats(c: np.ndarray) -> dict:
    return {
        "median": round(float(np.median(c)), 4),
        "mean": round(float(c.mean()), 4),
        "p10": round(float(np.percentile(c, 10)), 4),
        "min": round(float(c.min()), 4),
    }


# --------------------------------------------------------------------------------------------- spectra
def bands_db(y: np.ndarray, fs: float, fit: dict, t0: float, t1: float) -> np.ndarray:
    """Third-octave band powers (dB, Welch) of playlist time [t0, t1) of a recording."""
    s0, s1 = int(round(fit["a"] + fit["b"] * t0)), int(round(fit["a"] + fit["b"] * t1))
    f, p = welch(y[s0:s1].astype(np.float64), fs=fs, nperseg=8192)
    df = f[1] - f[0]
    pw = np.array([p[(f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))].sum() * df for c in CENTRES])
    return 10 * np.log10(np.maximum(pw, 1e-30))


def segment_db(y: np.ndarray, fs: float, fit: dict, row: dict) -> np.ndarray:
    tr = TRIM_S[row["kind"]]
    return bands_db(y, fs, fit, row["start_s"] + tr, row["end_s"] - tr)


def floor_corrected(sig_db: np.ndarray, floor_db: np.ndarray) -> np.ndarray:
    d = 10 ** (sig_db / 10) - 10 ** (floor_db / 10)
    return np.where(d > 0, 10 * np.log10(np.maximum(d, 1e-30)), np.nan)


# -------------------------------------------------------------------------------------------- analysis
def analyse(board_dir: Path, sm_paths: list[Path], playlist: Path, manifest: Path, model) -> dict:
    fs_x, x, rows = load_playlist(playlist, manifest)
    board = read_board(board_dir)
    rate = board["rate"]
    fs_sm, y_sm, n_sm = read_recorder(sm_paths)
    y_b = board["audio"].astype(np.float32) / 32768.0
    fit_b = align(y_b, rate, x, fs_x, rows)
    fit_s = align(y_sm, fs_sm, x, fs_x, rows)
    fit_x = {"a": 0.0, "b": float(fs_x)}
    by_kind = {r["kind"]: r for r in rows}
    win_rows = [r for r in rows if r["kind"] == "window"]
    fr = frame_s(rate)
    res = {
        "run": "mcumic_v1",
        "registration": "experiments.tsv mcumic_v1 with AMENDMENT 2026-12-04 (A1-A6)",
        "playlist_note": "each WABAD window peak-normalised to -3 dBFS in the playlist (A5)",
        "inputs": {
            "board": str(board_dir),
            "songmeter": [str(p) for p in sm_paths],
            "playlist": str(playlist),
            "manifest": str(manifest),
        },
        "board": {k: board["header"][k] for k in ("session", "rate_hz", "golden_pass", "model", "start_time")}
        | {"n_windows": len(board["starts"])},
        "songmeter": {"rate_hz": fs_sm, "seconds": round(len(y_sm) / fs_sm, 2)},
        "frame_s": fr,
        "n_playlist_windows": len(win_rows),
    }
    checks = {}

    # (1) amendment A1: board vs host int8 on the board's own stored audio (the mcuboard_v1 bound). The board
    # stores features, not probabilities, so both top classes come from the same float output layer applied to
    # the dequantised feature (board: header scale / zero point; host: the TFLite output quantisation)
    _, f_host = model.run(board["pcm"])
    hs, hz = board["header"]["feature_scale"], board["header"]["feature_zero_point"]
    top_b = model.classify(board["feature"], hs, hz).argmax(1)
    top_h = model.classify(f_host, model.scale, model.zp).argmax(1)
    c1 = cos(model.embed(board["feature"], hs, hz), model.embed(f_host))
    dq = np.abs(board["feature"].astype(np.int16) - f_host.astype(np.int16))
    agree1 = float((top_b == top_h).mean())
    checks["1_board_vs_host_int8"] = {
        "pass": bool(agree1 >= TOP1_MIN and c1.mean() >= EMB_COS_MIN),
        "rule": f"top-class agreement >= {TOP1_MIN} and mean restored-embedding cosine >= {EMB_COS_MIN}",
        "n_windows": len(c1),
        "top1_agreement": round(agree1, 4),
        "emb_cos": stats(c1),
        "reported_not_gated": {
            "within1_lsb_frac": round(float((dq <= 1).mean()), 4),
            "identical_frac": round(float((dq == 0).mean()), 4),
            "max_abs_dq": int(dq.max()),
        },
    }

    # (4) every playlist item lies wholly in stored board windows
    missing = []
    for r in rows:
        t1 = r["start_s"] + fr if r["kind"] == "window" else r["end_s"]
        s0, s1 = int(round(fit_b["a"] + fit_b["b"] * r["start_s"])), int(round(fit_b["a"] + fit_b["b"] * t1))
        if s0 < 0 or s1 > len(board["mask"]) or not board["mask"][s0:s1].all():
            missing.append(r["item"])
    checks["4_no_playlist_item_missing_on_board"] = {
        "pass": not missing,
        "missing_items": missing[:50],
        "n_missing": len(missing),
    }

    # (3) alignment residuals at both chirp blocks
    checks["3_alignment_residual"] = {
        "pass": bool(max(np.abs(fit_b["residual_ms"]).max(), np.abs(fit_s["residual_ms"]).max()) < RESID_MS),
        "rule": f"|residual| < {RESID_MS} ms at all 6 chirps, both devices",
        "board_residual_ms": fit_b["residual_ms"],
        "songmeter_residual_ms": fit_s["residual_ms"],
    }

    # the three paths of (a) and (b), plus the Song Meter path applied to the playlist file itself (check 2)
    t0s = [r["start_s"] for r in win_rows]
    pcm = {"clean": np.stack([to_int16(cut(x, fs_x, fit_x, t, rate)) for t in t0s])}
    fit_self = align(x, fs_x, x, fs_x, rows)
    pcm["self"] = np.stack([to_int16(cut(x, fs_x, fit_self, t, rate)) for t in t0s])
    pcm["songmeter"] = np.stack([to_int16(cut(y_sm, fs_sm, fit_s, t, rate)) for t in t0s])
    starts_b = [int(round(fit_b["a"] + fit_b["b"] * t)) for t in t0s]
    pcm["board"] = np.stack(
        [
            board["audio"][s : s + WIN] if 0 <= s and s + WIN <= len(board["audio"]) else np.zeros(WIN, np.int16)
            for s in starts_b
        ]
    )
    out = {k: model.run(v) for k, v in pcm.items()}
    emb = {k: model.embed(v[1]) for k, v in out.items()}
    top = {k: v[0].argmax(1) for k, v in out.items()}

    c_self = cos(emb["self"], emb["clean"])
    checks["2_songmeter_path_on_clean_file"] = {
        "pass": bool(c_self.min() >= COS_EXACT and (top["self"] == top["clean"]).all()),
        "cos_min": float(c_self.min()),
        "top1_agreement": float((top["self"] == top["clean"]).mean()),
        "pcm_identical_frac": float((pcm["self"] == pcm["clean"]).mean()),
        "fit_a": fit_self["a"],
        "fit_b": fit_self["b"],
    }
    checks["A6_songmeter_continuity"] = continuity(list(sm_paths), fs_sm, n_sm)
    res["bug_checks"] = {k: checks[k] for k in sorted(checks)}
    res["all_bug_checks_pass"] = all(c["pass"] for c in checks.values())

    # (a) on all windows (blocks A and B); (b) on the windows whose species is in the board's list (A2)
    codes = list(model.codes)
    other = codes.index("other") if "other" in codes else -1
    in_list = [(i, codes.index(r["species"])) for i, r in enumerate(win_rows) if r["species"] in codes]
    ii, cc = (np.array(v, int) for v in zip(*in_list)) if in_list else (np.zeros(0, int),) * 2
    sp_top = ii[top["clean"][ii] != other]  # clean source's top class is a species
    ot_top = ii[top["clean"][ii] == other]
    ra, rb = {}, {}
    for k in ("songmeter", "board"):
        ra[k] = stats(cos(emb[k], emb["clean"]))
        agree = top[k] == top["clean"]
        rb[k] = {
            "top1_agreement": round(float(agree[sp_top].mean()), 4) if len(sp_top) else None,
            "agreement_on_other": round(float(agree[ot_top].mean()), 4) if len(ot_top) else None,
            "recall_at_0.1": round(float((out[k][0][ii, cc] > P_FIRE).mean()), 4) if len(ii) else None,
        }
    rb["clean_recall_at_0.1"] = round(float((out["clean"][0][ii, cc] > P_FIRE).mean()), 4) if len(ii) else None
    rb["n_windows"] = len(ii)
    rb["n_windows_clean_top_species"], rb["n_windows_clean_top_other"] = len(sp_top), len(ot_top)
    rb["n_species"] = len({win_rows[i]["species"] for i in ii})
    rb["n_windows_by_block"] = {blk: sum(win_rows[i].get("block") == blk for i in ii) for blk in ("A", "B")}
    rb["rule"] = (
        "windows of blocks A and B whose species is in the board's list; top-class agreement counted "
        "where the clean source's top class is a species, agreement on 'other' separately (A2)"
    )
    ra["n_windows"] = len(win_rows)
    ra["median_cos_board_minus_songmeter"] = round(ra["board"]["median"] - ra["songmeter"]["median"], 4)

    # (c), (d)
    dev = {"board": (y_b, fit_b["b"], fit_b), "songmeter": (y_sm, fit_s["b"], fit_s)}
    spec = {
        k: {kind: segment_db(y, fs, fit, by_kind[kind]) for kind in ("silence", "pink", "tone")}
        for k, (y, fs, fit) in dev.items()
    }
    corr = {k: floor_corrected(v["pink"], v["silence"]) for k, v in spec.items()}
    rel = corr["board"] - corr["songmeter"]
    k1 = BANDS.index(1000)
    rel_n = rel - rel[k1]
    mid = [i for i, b in enumerate(BANDS) if 500 <= b <= 8000]
    rc = {
        "rule": "relative response referenced to the 1 kHz band (0 dB there), the +-6 dB read on that curve; "
        "unreferenced difference alongside; both with the noise floor (speaker silent) subtracted (A3)",
        "bands_hz": list(BANDS),
        "relative_db": np.round(rel, 2).tolist(),
        "relative_db_norm_1k": np.round(rel_n, 2).tolist(),
        "max_abs_norm_500_8k_db": round(float(np.nanmax(np.abs(rel_n[mid]))), 2),
        "pink_over_floor_db": {k: np.round(v["pink"] - v["silence"], 1).tolist() for k, v in spec.items()},
    }
    tone = {k: round(float(v["tone"][k1] - v["silence"][k1]), 2) for k, v in spec.items()}
    rd = {
        "rule": "tone level and floor taken in the third-octave band at 1 kHz (A4)",
        "tone_minus_floor_db": tone,
        "board_minus_songmeter_db": round(tone["board"] - tone["songmeter"], 2),
        "band_hz": [round(CENTRES[k1] * 2 ** (-1 / 6), 1), round(CENTRES[k1] * 2 ** (1 / 6), 1)],
    }

    # (e) clock: device samples per playlist second; the board against the Song Meter's clock
    b_vs_sm = fit_b["b"] / (fit_s["b"] / fs_sm)
    re = {
        "board_rate_header_hz": rate,
        "board_rate_in_songmeter_seconds_hz": round(b_vs_sm, 3),
        "board_drift_vs_songmeter_ppm": round((b_vs_sm / rate - 1) * 1e6, 2),
        "board_ppm_vs_playlist_clock": round((fit_b["b"] / rate - 1) * 1e6, 2),
        "songmeter_ppm_vs_playlist_clock": round((fit_s["b"] / fs_sm - 1) * 1e6, 2),
        "board_offset_s": round(fit_b["a"] / fit_b["b"], 4),
        "songmeter_offset_s": round(fit_s["a"] / fit_s["b"], 4),
    }
    span = {
        k: (int(fit["a"] + fit["b"] * rows[0]["start_s"]), int(fit["a"] + fit["b"] * rows[-1]["end_s"]))
        for k, (_, _, fit) in dev.items()
    }
    re["clipped_frac"] = {k: float((np.abs(dev[k][0][a:b]) >= 32767 / 32768).mean()) for k, (a, b) in span.items()}
    res["readouts"] = {
        "a_cos_to_clean": ra,
        "b_top1_and_recall": rb,
        "c_relative_response": rc,
        "d_tone_minus_floor": rd,
        "e_clock": re,
    }

    # wording (gate) and the registered expectation, both only when every bug check passed
    sm, bd = rb["songmeter"], rb["board"]
    ratios = {
        "top1_agreement": bd["top1_agreement"] / sm["top1_agreement"] if sm["top1_agreement"] else None,
        "recall_at_0.1": bd["recall_at_0.1"] / sm["recall_at_0.1"] if sm["recall_at_0.1"] else None,
    }
    word, why = None, None
    if not res["all_bug_checks_pass"]:
        why = "a bug check failed"
    elif rb["n_windows"] < MIN_B_WINDOWS:
        why = f"only {rb['n_windows']} windows of species in the board's list (< {MIN_B_WINDOWS}, A2)"
    elif None in ratios.values():
        why = "a ratio is undefined (Song Meter value 0 or no windows)"
    else:
        word = next(w for thr, w in WORDING if min(ratios.values()) >= thr)
    res["gate"] = {
        "ratio_board_over_songmeter": {k: None if v is None else round(v, 4) for k, v in ratios.items()},
        "wording": word,
        "no_wording_reason": why,
    }
    if None not in ratios.values():
        res["expectation"] = {
            "tone_minus_floor_5_to_20_dB_lower_on_board": bool(-20 <= rd["board_minus_songmeter_db"] <= -5),
            "median_cos_lower_by_0.02_to_0.10": bool(-0.10 <= ra["median_cos_board_minus_songmeter"] <= -0.02),
            "top1_ratio_ge_0.8": bool(ratios["top1_agreement"] >= 0.8),
            "recall_ratio_ge_0.8": bool(ratios["recall_at_0.1"] >= 0.8),
            "relative_response_within_6_dB_500_8k": bool(rc["max_abs_norm_500_8k_db"] <= 6),
        }
    return res


def failed(res: dict) -> list[str]:
    return [k for k, v in res["bug_checks"].items() if not v["pass"]]


def main() -> None:
    from common.config import DISTILL_ROOT, RESULTS

    d = DISTILL_ROOT / "mcumic_v1"
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--board", type=Path, required=True, help="session directory KLnnnn/ copied from the card")
    ap.add_argument(
        "--songmeter", type=Path, nargs="+", required=True, help="Song Meter WAV file(s); joined in name order"
    )
    ap.add_argument("--playlist", type=Path, default=d / "playlist.wav")
    ap.add_argument("--manifest", type=Path, default=d / "manifest.csv")
    ap.add_argument("--out", type=Path, default=RESULTS / "mcumic_v1.json")
    args = ap.parse_args()
    res = analyse(args.board, sorted(args.songmeter), args.playlist, args.manifest, HostInt8())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(
        json.dumps({"bug_checks": {k: v["pass"] for k, v in res["bug_checks"].items()}, "gate": res["gate"]}, indent=1)
    )
    print(f"-> {args.out}")
    if failed(res):
        sys.exit(f"BUG CHECK FAILED: {', '.join(failed(res))} - do not read the readouts; see {args.out}")


if __name__ == "__main__":
    main()
