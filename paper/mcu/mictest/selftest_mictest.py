# Written with Claude (Anthropic) under the author's direction; see paper/README.md.
"""mcumic_v1: end-to-end self-test of analyse_mictest.py on two simulated devices (no hardware).

The registered playlist is "recorded" by two devices that differ in everything the analysis has to undo or
measure: frequency response (a common speaker response, then a device response), gain, white self-noise,
start offset and clock drift (exact rational rates, resampled from the 48-kHz playlist). The board is written in
its card format (Fcccc.BIN + Acccc.WAV, chunks of 200 windows to cross a chunk boundary) with features from the
host int8 model on its own windows; the Song Meter as a plain 32-kHz WAV. Checks: the analysis recovers the
known drifts, offsets, relative response and tone-minus-floor values, and bug checks (1)-(4) and the Song
Meter continuity check (A6) pass; then each check is broken once and must fail alone: features of every window
plus Gaussian noise (sigma 10 LSB), a chirp locator biased by 10 ms, 30 ms cut out of the Song Meter recording
between two chirps, a dropped board window, 2 s lost between two Song Meter files. Controls that must pass:
+-1 LSB on every non-zero activation, the Song Meter recording split into two contiguous files.

  python mcu/mictest/selftest_mictest.py   # -> DISTILL_ROOT/mcumic_v1/selftest/{*, selftest.json}
"""

import json
import shutil
import sys
import zlib
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt, sosfreqz

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse_mictest as am  # noqa: E402
from kinglet import boardlog  # noqa: E402

XFER = 6400
SPEAKER = [("hp", 120.0), ("peak", 2500.0, 4.0, 1.0)]
BOARD = {
    "rate": 31_250,
    "ppm": Fraction(40),
    "gain": 0.5,
    "pre_s": 7.3,
    "sigma": 4e-4,
    "first_xfer": 13,
    "filters": [("hp", 300.0), ("peak", 9000.0, 6.0, 1.5)],
}
SONGMETER = {
    "rate": 32_000,
    "ppm": Fraction(-25),
    "gain": 0.3,
    "pre_s": 3.1,
    "sigma": 5e-5,
    "filters": [("hp", 80.0), ("lp", 13_000.0)],
}


def sos_of(filters: list, fs: int) -> np.ndarray:
    out = []
    for f in filters:
        if f[0] in ("hp", "lp"):
            out.append(butter(2, f[1], "highpass" if f[0] == "hp" else "lowpass", fs=fs, output="sos"))
        else:  # RBJ peaking EQ: centre, gain dB, Q
            _, f0, g, q = f
            amp, w = 10 ** (g / 40), 2 * np.pi * f0 / fs
            al = np.sin(w) / (2 * q)
            b = np.array([1 + al * amp, -2 * np.cos(w), 1 - al * amp])
            a = np.array([1 + al / amp, -2 * np.cos(w), 1 - al / amp])
            out.append(np.concatenate([b / a[0], a / a[0]])[None])
    return np.concatenate(out)


def true_rate(dev: dict) -> Fraction:
    return Fraction(dev["rate"]) * (1 + dev["ppm"] / 10**6)


def simulate(x: np.ndarray, fs_x: int, dev: dict, seed: int) -> np.ndarray:
    """The device's recording (float, device samples) of playlist x: speaker -> device response -> gain,
    started dev['pre_s'] before the playlist, sampled at the device's true rate, plus white self-noise."""
    y = sosfilt(sos_of(dev["filters"], fs_x), sosfilt(sos_of(SPEAKER, fs_x), x)) * dev["gain"]
    y = np.concatenate([np.zeros(int(dev["pre_s"] * fs_x)), y, np.zeros(3 * fs_x)])
    r = true_rate(dev) / fs_x
    y = resample_poly(y, r.numerator, r.denominator)
    return y + np.random.default_rng(seed).normal(0, dev["sigma"], len(y))


def board_windows(y: np.ndarray, first_xfer: int) -> tuple[np.ndarray, np.ndarray]:
    """(first_xfer per window, int16 windows) as the firmware stores them: consecutive 160,000-sample windows."""
    s0 = first_xfer * XFER
    n = (len(y) - s0) // am.WIN
    pcm = am.to_int16(y[s0 : s0 + n * am.WIN]).reshape(n, am.WIN)
    return first_xfer + 25 * np.arange(n), pcm


def write_session(
    d: Path,
    first_xfer: np.ndarray,
    pcm: np.ndarray,
    feat: np.ndarray,
    rate: int,
    scale: float,
    zp: int,
    per_file: int = 720,
) -> None:
    """A session directory in the board's card format (layout from kinglet.boardlog / bird_sdlog.h)."""
    d.mkdir(parents=True, exist_ok=True)
    for c, i in enumerate(range(0, len(pcm), per_file)):
        h = np.zeros(1, boardlog.HEADER_DTYPE)
        h[0] = (
            b"KLGH",
            boardlog.VERSION,
            128,
            boardlog.RECORD_DTYPE.itemsize,
            1280,
            3,
            c,
            scale,
            zp,
            rate,
            am.WIN,
            XFER,
            1,
            b"kinglet-xs_pub-jp-int8",
            b"2026-12-05T10:00:00+09:00",
        )
        rec = np.zeros(len(pcm[i : i + per_file]), boardlog.RECORD_DTYPE)
        rec["magic"], rec["window"], rec["first_xfer"] = (
            b"KLGR",
            np.arange(i, i + len(rec)),
            first_xfer[i : i + per_file],
        )
        rec["feature"] = feat[i : i + per_file]
        end = boardlog.RECORD_DTYPE.fields["crc32"][1]
        rec["crc32"] = [zlib.crc32(rec[k : k + 1].tobytes()[:end]) for k in range(len(rec))]
        (d / f"F{c:04d}.BIN").write_bytes(h.tobytes() + rec.tobytes())
        wavfile.write(d / f"A{c:04d}.WAV", rate, pcm[i : i + per_file].reshape(-1))


def band_mean_db(sos_list: list, gain: float, fs: int, weight=lambda f: 1 / f) -> np.ndarray:
    """Expected third-octave band power (dB) of pink noise through the given filters: mean |H|^2 g^2 over the band."""
    out = []
    for c in am.CENTRES:
        f = np.geomspace(c * 2 ** (-1 / 6), c * 2 ** (1 / 6), 400)
        h2 = np.ones_like(f)
        for sos in sos_list:
            h2 *= np.abs(sosfreqz(sos, worN=f, fs=fs)[1]) ** 2
        out.append(10 * np.log10(np.trapezoid(h2 * gain**2 * weight(f), f)))
    return np.array(out)


def expected(fs_x: int, x: np.ndarray, rows: list[dict]) -> dict:
    """What the analysis should find, from the simulation's parameters alone."""
    k1 = am.BANDS.index(1000)
    resp = band_mean_db([sos_of(BOARD["filters"], fs_x)], BOARD["gain"], fs_x) - band_mean_db(
        [sos_of(SONGMETER["filters"], fs_x)], SONGMETER["gain"], fs_x
    )
    tone_amp = np.abs(x[[r for r in rows if r["kind"] == "tone"][0]["start_sample"] :][:fs_x]).max()
    lo, hi = am.CENTRES[k1] * 2 ** (-1 / 6), am.CENTRES[k1] * 2 ** (1 / 6)
    tone = {}
    for name, dev in (("board", BOARD), ("songmeter", SONGMETER)):
        h = np.prod(
            [np.abs(sosfreqz(sos_of(f, fs_x), worN=[1000.0], fs=fs_x)[1][0]) for f in (SPEAKER, dev["filters"])]
        )
        p_tone = (tone_amp * h * dev["gain"]) ** 2 / 2
        p_floor = dev["sigma"] ** 2 * (hi - lo) / (float(true_rate(dev)) / 2)
        tone[name] = 10 * np.log10(p_tone / p_floor)
    return {
        "relative_db": resp,
        "tone_minus_floor_db": tone,
        "board_ppm": float(BOARD["ppm"]),
        "songmeter_ppm": float(SONGMETER["ppm"]),
        "board_vs_songmeter_ppm": float(((1 + BOARD["ppm"] / 10**6) / (1 + SONGMETER["ppm"] / 10**6) - 1) * 10**6),
        "board_offset_s": BOARD["pre_s"],
        "songmeter_offset_s": SONGMETER["pre_s"],
    }


def make_devices(out: Path, playlist: Path, manifest: Path, model, per_file: int = 720) -> dict:
    """Simulated board session + Song Meter WAV under out/; returns the pieces the break cases modify."""
    fs_x, x, rows = am.load_playlist(playlist, manifest)
    yb = simulate(x, fs_x, BOARD, seed=1)
    fx, pcm = board_windows(yb, BOARD["first_xfer"])
    feat = model.run(pcm)[1]
    write_session(out / "KL0003", fx, pcm, feat, BOARD["rate"], model.scale, model.zp, per_file)
    ys = am.to_int16(simulate(x, fs_x, SONGMETER, seed=2))
    wavfile.write(out / "SMM_sim.wav", SONGMETER["rate"], ys)
    return {
        "fs_x": fs_x,
        "x": x,
        "rows": rows,
        "fx": fx,
        "pcm": pcm,
        "feat": feat,
        "ys": ys,
        "scale": model.scale,
        "zp": model.zp,
        "per_file": per_file,
    }


def break_cases(out: Path, sim: dict, playlist: Path, manifest: Path, model, split_s: int = 900) -> dict:
    """Each bug check broken once; returns ({case: failed checks}, check (1) numbers of the feature cases)."""
    rows, res, info = sim["rows"], {}, {}
    run = lambda b, s: am.failed(am.analyse(b, [s], playlist, manifest, model))  # noqa: E731
    good_b, good_s = out / "KL0003", out / "SMM_sim.wav"
    mid = [r for r in rows if r["kind"] == "window"][len([r for r in rows if r["kind"] == "window"]) // 2]
    j = int(np.searchsorted((sim["fx"] * XFER - BOARD["pre_s"] * BOARD["rate"]) / BOARD["rate"], mid["start_s"]))

    # (1) features of every window perturbed. Control (must pass): +-1 LSB on every non-zero activation (values
    # above the zero point; a rounding-level difference: the ReLU zeros stay exact). Break (must fail): Gaussian
    # noise sigma 10 LSB on every value. Information only (no verdict): +-1 LSB on every value, zeros included.
    rng = np.random.default_rng(3)
    f0, active = sim["feat"].astype(int), sim["feat"] > sim["zp"]
    pm1 = rng.integers(-1, 2, f0.shape)
    for case, noise in (
        ("1_control_1lsb_active", pm1 * active),
        ("1_info_1lsb_all_values", pm1),
        ("1_features_noise_sigma10", np.round(rng.normal(0, 10, f0.shape)).astype(int)),
    ):
        feat = np.clip(f0 + noise, -128, 127).astype(np.int8)
        write_session(out / case, sim["fx"], sim["pcm"], feat, BOARD["rate"], sim["scale"], sim["zp"], sim["per_file"])
        r = am.analyse(out / case, [good_s], playlist, manifest, model)
        res[case] = am.failed(r)
        c1 = r["bug_checks"]["1_board_vs_host_int8"]
        info[case] = {
            "top1_agreement": c1["top1_agreement"],
            "emb_cos_mean": c1["emb_cos"]["mean"],
            "within1_lsb_frac": c1["reported_not_gated"]["within1_lsb_frac"],
        }

    orig = am.locate  # (2) chirp locator biased by 10 ms (a lag-convention bug common to every chirp)
    with mock.patch.object(am, "locate", lambda y, tpl, c, h: orig(y, tpl, c, h) + len(tpl) / 50):
        res["2_biased_chirp_locator"] = run(good_b, good_s)

    ys = sim["ys"]  # (3) 30 ms of the Song Meter recording lost between the first two start chirps
    fit = am.align(ys / 32768.0, SONGMETER["rate"], sim["x"], sim["fs_x"], rows)
    cut_at = int((fit["chirp_sample"][0] + fit["chirp_sample"][1]) / 2)
    wavfile.write(
        out / "break3.wav",
        SONGMETER["rate"],
        np.concatenate([ys[:cut_at], ys[cut_at + int(0.03 * SONGMETER["rate"]) :]]),
    )
    res["3_songmeter_gap_between_chirps"] = run(good_b, out / "break3.wav")

    keep = np.arange(len(sim["fx"])) != j  # (4) one board window dropped (as after an overrun)
    write_session(
        out / "break4",
        sim["fx"][keep],
        sim["pcm"][keep],
        sim["feat"][keep],
        BOARD["rate"],
        sim["scale"],
        sim["zp"],
        sim["per_file"],
    )
    res["4_dropped_board_window"] = run(out / "break4", good_s)

    # (A6) the Song Meter recording split into two files named by start time: contiguous must pass; with 2 s
    # lost between them (truthful start times) must fail
    n1 = split_s * SONGMETER["rate"]
    for case, lost in (("A6_control_contiguous_split", 0), ("A6_songmeter_gap_2s_between_files", 2)):
        d = out / case
        d.mkdir()
        wavfile.write(d / "SMM01_20261205_100000.wav", SONGMETER["rate"], ys[:n1])
        t2 = f"{100000 + 100 * (split_s // 60) + split_s % 60 + lost:06d}"  # split_s < 3600, minutes < 60
        wavfile.write(d / f"SMM01_20261205_{t2}.wav", SONGMETER["rate"], ys[n1 + lost * SONGMETER["rate"] :])
        res[case] = am.failed(am.analyse(good_b, sorted(d.glob("*.wav")), playlist, manifest, model))
    return res, info


def compare(res: dict, exp: dict) -> dict:
    rc, rd, re = (res["readouts"][k] for k in ("c_relative_response", "d_tone_minus_floor", "e_clock"))
    d_resp = np.array(rc["relative_db"]) - exp["relative_db"]
    return {
        "board_ppm": (re["board_ppm_vs_playlist_clock"], exp["board_ppm"]),
        "songmeter_ppm": (re["songmeter_ppm_vs_playlist_clock"], exp["songmeter_ppm"]),
        "board_vs_songmeter_ppm": (re["board_drift_vs_songmeter_ppm"], round(exp["board_vs_songmeter_ppm"], 3)),
        "board_offset_s": (re["board_offset_s"], exp["board_offset_s"]),
        "songmeter_offset_s": (re["songmeter_offset_s"], exp["songmeter_offset_s"]),
        "response_max_abs_err_db": round(float(np.nanmax(np.abs(d_resp))), 3),
        "response_err_db_per_band": np.round(d_resp, 2).tolist(),
        "tone_minus_floor_db": {
            k: (rd["tone_minus_floor_db"][k], round(float(v), 2)) for k, v in exp["tone_minus_floor_db"].items()
        },
    }


def verdict(cmp: dict, res: dict, breaks: dict) -> dict:
    ok = {
        "drift_within_0.5_ppm": all(
            abs(a - b) < 0.5 for a, b in (cmp[k] for k in ("board_ppm", "songmeter_ppm", "board_vs_songmeter_ppm"))
        ),
        "offset_within_1_ms": all(
            abs(a - b) < 1e-3 for a, b in (cmp[k] for k in ("board_offset_s", "songmeter_offset_s"))
        ),
        "response_within_1_dB": cmp["response_max_abs_err_db"] < 1.0,
        "tone_minus_floor_within_1_dB": all(abs(a - b) < 1.0 for a, b in cmp["tone_minus_floor_db"].values()),
        "bug_checks_pass_on_clean_simulation": res["all_bug_checks_pass"],
    }
    for case, f in breaks.items():
        if "_info_" in case:
            continue
        want = (
            [] if "control" in case else [next(k for k in res["bug_checks"] if k.split("_")[0] == case.split("_")[0])]
        )
        ok[f"{case}: {'passes' if not want else 'caught alone'}"] = f == want
    return ok


def main() -> None:
    from common.config import DISTILL_ROOT

    d = DISTILL_ROOT / "mcumic_v1"
    out = d / "selftest"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    model = am.HostInt8()
    playlist, manifest = d / "playlist.wav", d / "manifest.csv"
    sim = make_devices(out, playlist, manifest, model, per_file=200)
    res = am.analyse(out / "KL0003", [out / "SMM_sim.wav"], playlist, manifest, model)
    exp = expected(sim["fs_x"], sim["x"], sim["rows"])
    cmp = compare(res, exp)
    breaks, info = break_cases(out, sim, playlist, manifest, model)
    ok = verdict(cmp, res, breaks)
    report = {
        "verdict": ok,
        "all_ok": all(ok.values()),
        "recovered_vs_true": cmp,
        "break_cases_failed_checks": breaks,
        "check1_feature_cases": info,
        "analysis": res,
    }
    (out / "selftest.json").write_text(json.dumps(report, indent=1, default=float))
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("verdict", "recovered_vs_true", "break_cases_failed_checks", "check1_feature_cases")
            },
            indent=1,
            default=float,
        )
    )
    print(f"-> {out / 'selftest.json'}")
    sys.exit(0 if report["all_ok"] else "SELF-TEST FAILED")


if __name__ == "__main__":
    main()
