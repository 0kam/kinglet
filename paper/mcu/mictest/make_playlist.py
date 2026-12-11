# Written with Claude (Anthropic) under the author's direction; see paper/README.md.
"""mcumic_v1: the playback playlist of the microphone comparison (board vs Song Meter Micro 2).

One 48-kHz mono 16-bit WAV for a Bluetooth speaker, items in the registered order:
  start sync chirps (3 up-sweeps), 60 s silence, 60 s pink noise, 10 s 1-kHz tone,
  block A: 300 annotated 5-s WABAD windows, block B: up to 200 more of species in the board's list
  (1 s gap after each window), end sync chirps (3 down-sweeps).
Every item gets 10-ms raised-cosine fades; 1 s of silence separates the items and pads both ends.
Levels: each WABAD window is peak-normalised to -3 dBFS (amendment A5), so quiet soundscapes stay audible
over the room; chirps and pink noise peak at -3 dBFS, the tone at -6 dBFS.

WABAD windows (seed 0): all 60,158 windows of the WABAD manifest; eligible where the Perch 2.0 teacher's
top class over the 1,189 WABAD codes is one of the window's annotated species and its full-vocabulary
softmax probability (exp(logit - logsumexp over all classes), DISTILL_ROOT/revstats_lse/WABAD) is > 0.5
(p > 0.5 also makes it the top class of the whole vocabulary). The eligible windows are shuffled with
numpy default_rng(0) and taken in that order, skipping a window whose species already has 3, until 300
(block A, as registered). Block B (amendment A2): the eligible windows whose species is one of the 317 species
of the board's list (data_prep/jp_list.json) and that are not in block A, shuffled with a fresh
default_rng(0), taken in that order with at most 10 per species, until 200 (or the pool runs out).

  python mcu/mictest/make_playlist.py      # -> DISTILL_ROOT/mcumic_v1/{playlist.wav, manifest.csv}
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import chirp, resample_poly

FS = 48_000
WIN_S, GAP_S, PAD_S = 5.0, 1.0, 1.0
SILENCE_S, PINK_S, TONE_S, TONE_HZ = 60.0, 60.0, 10.0, 1000.0
CHIRP_S, CHIRP_HZ = 0.5, (1000.0, 10000.0)
# chirp starts within a block (s); the two blocks differ in sweep direction and spacing, so neither
# template matches the other block
START_CHIRPS, END_CHIRPS = (0.0, 1.5, 3.5), (0.0, 2.0, 3.0)
FADE_S = 0.01
PEAK, TONE_PEAK = 10 ** (-3 / 20), 10 ** (-6 / 20)
N_WINDOWS, PER_SPECIES, P_MIN, SEED = 300, 3, 0.5, 0
N_B, PER_SPECIES_B = 200, 10  # block B (amendment A2)
COLUMNS = [
    "item",
    "kind",
    "block",
    "start_sample",
    "end_sample",
    "start_s",
    "end_s",
    "source",
    "source_offset_s",
    "species",
    "teacher_p",
    "site",
    "labels",
]


def fade(x: np.ndarray) -> np.ndarray:
    n = int(FADE_S * FS)
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)
    x = x.copy()
    x[:n] *= w
    x[-n:] *= w[::-1]
    return x


def sweep(up: bool) -> np.ndarray:
    t = np.arange(int(CHIRP_S * FS)) / FS
    f0, f1 = CHIRP_HZ if up else CHIRP_HZ[::-1]
    return fade(PEAK * chirp(t, f0, CHIRP_S, f1))


def pink(seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Pink noise (power ~ 1/f from 20 Hz to 20 kHz), peak-normalised to PEAK."""
    n = int(seconds * FS)
    f = np.fft.rfftfreq(n, 1 / FS)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.sqrt(np.maximum(f, 1.0))
    spec[(f < 20) | (f > 20_000)] = 0
    x = np.fft.irfft(spec, n)
    return fade(PEAK * x / np.abs(x).max())


def build(
    windows: list[np.ndarray],
    meta: list[dict],
    silence_s: float = SILENCE_S,
    pink_s: float = PINK_S,
    tone_s: float = TONE_S,
    seed: int = SEED,
) -> tuple[np.ndarray, list[dict]]:
    """windows: 5-s clips at FS (any level) with one metadata dict each (source, source_offset_s, species,
    teacher_p, site, labels) -> (playlist float32 at FS, manifest rows). Durations are parameters only for
    the offline test; the registered playlist uses the defaults."""
    rng = np.random.default_rng(seed)
    parts, rows, pos = [np.zeros(int(PAD_S * FS))], [], int(PAD_S * FS)

    def add(kind: str, x: np.ndarray, gap_s: float = GAP_S, **info) -> None:
        nonlocal pos
        rows.append({"item": len(rows), "kind": kind, "start_sample": pos, "end_sample": pos + len(x), **info})
        parts.extend([x, np.zeros(int(gap_s * FS))])
        pos += len(x) + int(gap_s * FS)

    def chirps(kind: str, starts: tuple, up: bool) -> None:
        for k, s in enumerate(starts):
            nxt = starts[k + 1] if k + 1 < len(starts) else s + CHIRP_S + GAP_S
            add(kind, sweep(up), gap_s=nxt - s - CHIRP_S)

    chirps("chirp_start", START_CHIRPS, up=True)
    add("silence", np.zeros(int(silence_s * FS)))
    add("pink", pink(pink_s, rng))
    t = np.arange(int(tone_s * FS)) / FS
    add("tone", fade(TONE_PEAK * np.sin(2 * np.pi * TONE_HZ * t)))
    for x, m in zip(windows, meta):
        assert len(x) == int(WIN_S * FS), len(x)
        add("window", fade(PEAK * x / max(np.abs(x).max(), 1e-9)), **m)
    chirps("chirp_end", END_CHIRPS, up=False)
    parts.append(np.zeros(int(PAD_S * FS) - int(GAP_S * FS)))  # the last gap + this = PAD_S
    for r in rows:
        r["start_s"], r["end_s"] = r["start_sample"] / FS, r["end_sample"] / FS
    return np.concatenate(parts).astype(np.float32), rows


def save(out: Path, x: np.ndarray, rows: list[dict]) -> None:
    """playlist.wav (16-bit) and manifest.csv in out/."""
    out.mkdir(parents=True, exist_ok=True)
    wavfile.write(out / "playlist.wav", FS, np.round(x * 32767).astype(np.int16))
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def draw(candidates: np.ndarray, species: list[str], cap: int, n: int) -> list[int]:
    """Shuffle (default_rng(SEED)), then take in order with at most cap per species, up to n."""
    picked, per = [], Counter()
    for i in np.random.default_rng(SEED).permutation(candidates):
        if per[species[i]] < cap:
            per[species[i]] += 1
            picked.append(int(i))
            if len(picked) == n:
                break
    return picked


def select_windows() -> tuple[list[dict], dict]:
    """The registered draw: (metadata of the block A then block B windows in playlist order, counts)."""
    import pandas as pd

    from common.config import DATA_ROOT, DISTILL_ROOT, jp_list
    from common.scoring import load_parts

    lse_dir = DISTILL_ROOT / "revstats_lse/WABAD"
    t = load_parts(lse_dir, keys=("ids", "logits", "lse"))
    codes = [c["species"] for c in json.loads((lse_dir / "classes.json").read_text())]
    man = pd.read_parquet(DATA_ROOT / "wabad/test.parquet").set_index("window_id").loc[t["ids"]]
    logits = t["logits"].astype(np.float32)
    logits = np.where(np.isnan(logits), -np.inf, logits)  # codes without a Perch class
    top = logits.argmax(1)
    p = np.exp(logits[np.arange(len(top)), top] - t["lse"])
    in_labels = np.array([codes[k] in labs for k, labs in zip(top, man["labels"])])
    ok = in_labels & (p > P_MIN)
    sp = [codes[k] for k in top]
    picked = draw(np.flatnonzero(ok), sp, PER_SPECIES, N_WINDOWS)
    assert len(picked) == N_WINDOWS, len(picked)
    board_list = {r["species"] for r in jp_list()}
    in_list = np.array([s in board_list for s in sp])
    pool_b = np.setdiff1d(np.flatnonzero(ok & in_list), picked)
    picked_b = draw(pool_b, sp, PER_SPECIES_B, N_B)
    meta = []
    for i, block in [(i, "A") for i in picked] + [(i, "B") for i in picked_b]:
        wid = t["ids"][i]
        rec, k = wid.rsplit("_", 1)
        meta.append(
            {
                "block": block,
                "source": rec,
                "source_offset_s": int(k) * WIN_S,
                "species": codes[top[i]],
                "teacher_p": round(float(p[i]), 4),
                "site": man["site"].iloc[i],
                "labels": " ".join(man["labels"].iloc[i]),
                "path": man["path"].iloc[i],
            }
        )
    counts = {
        "windows": len(top),
        "top_class_annotated": int(in_labels.sum()),
        "p_gt_0.5": int((p > P_MIN).sum()),
        "eligible": int(ok.sum()),
        "eligible_species": len({codes[k] for k in top[ok]}),
        "eligible_sites": int(man["site"][ok].nunique()),
        "pool_at_most_3_per_species": int(
            sum(min(v, PER_SPECIES) for v in Counter(codes[k] for k in top[ok]).values())
        ),
        "selected": len(picked),
        "selected_species": len({sp[i] for i in picked}),
        "selected_sites": len({m["site"] for m in meta if m["block"] == "A"}),
        "A_windows_species_in_board_list": int(in_list[picked].sum()),
        "B_eligible_in_board_list": int((ok & in_list).sum()),
        "B_eligible_not_in_A": len(pool_b),
        "B_eligible_species": len({sp[i] for i in pool_b}),
        "B_pool_at_most_10_per_species": int(
            sum(min(v, PER_SPECIES_B) for v in Counter(sp[i] for i in pool_b).values())
        ),
        "B_selected": len(picked_b),
        "B_selected_species": len({sp[i] for i in picked_b}),
        "B_selected_sites": len({m["site"] for m in meta if m["block"] == "B"}),
        "B_windows_per_species": dict(sorted(Counter(sp[i] for i in picked_b).items(), key=lambda kv: -kv[1])),
    }
    return meta, counts


def main() -> None:
    from common.config import DISTILL_ROOT
    from teacher.embed_perch import SR, decode

    meta, counts = select_windows()
    clips = []
    for m in meta:
        x = decode(m.pop("path"), WIN_S)
        x = np.pad(x, (0, max(0, int(WIN_S * SR) - len(x))))[: int(WIN_S * SR)]  # ffmpeg may be a sample short
        clips.append(resample_poly(x, FS // 16_000, SR // 16_000))  # 32 kHz -> 48 kHz
    x, rows = build(clips, meta)
    out = DISTILL_ROOT / "mcumic_v1"
    save(out, x, rows)
    (out / "selection_counts.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1))
    print(f"playlist {len(x) / FS:.1f} s ({len(x) / FS / 60:.2f} min), {len(rows)} items -> {out}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # paper/
    main()
