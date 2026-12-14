# Written with Claude (Anthropic) under the author's direction; see paper/README.md.
"""Export Kinglet XS as the int8 TFLite model of the microcontroller (Grove Vision AI V2, Ethos-U55).

Deploy graph = trunk (normalized log-mel (1, 1, 128, 501) -> feature) + a compact regional output layer
(species + "other", no sound-group rows) + softmax. Only public audio is used: the int8 ranges are
calibrated on 512 focal validation windows (8 validation parts spread over the training sources x 64 windows);
the parity check uses 2,048 WABAD windows evenly spaced over the manifest (never used for calibration).

Three stages; the TFLite converter needs its own environment (litert-torch 0.8.0 requires torch < 2.10; see
mcu/BUILD.md):

  stage pack (main environment): the compact output layer, kinglet.pack.fold on the focal-only output
    layer bundle (<ckpt dir>/headpack_focal.npz, evaluate/species_lists/export_headpack.py --focal-only) for the
    requested species (default: the 317 Japanese species) -> pack_<tag>_focal.npz
  stage prep (main environment, GPU optional):
    - deploy_state.pt {backbone state_dict, W, b, codes, mel_mu, mel_sd}
    - calib.npz: the 512 normalized log-mel calibration windows (fp16)
    - with --make-parity or --parity: parity.npz, the WABAD windows (fp16) + regional fp32 probabilities
  stage convert (converter environment): rebuild the graph, pt2e static int8 (per-channel weights, calibration =
    calib.npz), export TFLite, optional --parity check against the fp32 probabilities -> parity_results.json

Usage:
  python mcu/export_int8.py --stage pack
  python mcu/export_int8.py --stage prep --make-parity
  <converter env>/bin/python mcu/export_int8.py --stage convert --parity "$DISTILL_ROOT/xs_pub_deploy/parity.npz"
Output: DISTILL_ROOT/xs_pub_deploy/{pack_jp_focal.npz, deploy_state.pt, calib.npz, parity.npz,
        kinglet-xs_pub-jp-int8.tflite, parity_results.json}; then Vela (mcu/BUILD.md).
For another region pass the same --species or --tag and --out (default: current directory)
to all three stages. Prep accepts cached --calib and --parity windows.
"""

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import DATA_ROOT, DISTILL_ROOT, jp_list  # noqa: E402

TAG = "xs_pub"
OUT = DISTILL_ROOT / f"{TAG}_deploy"
CKPT = DISTILL_ROOT / "g2xcl_v1/mobilenetv4_conv_small_full/best.pt"  # Kinglet XS
FIRE_THR = 0.1


class Deploy(torch.nn.Module):
    """Trunk + folded regional head + softmax: the graph that runs on the NPU."""

    def __init__(self, backbone: str, n_rows: int):
        super().__init__()
        import timm

        self.net = timm.create_model(backbone, pretrained=False, num_classes=0, in_chans=1).eval()
        with torch.no_grad():
            d = self.net(torch.zeros(1, 1, 128, 501)).shape[1]
        self.head = torch.nn.Linear(d, n_rows)

    def forward(self, x: torch.Tensor):
        e = self.net(x)  # the embedding feature is exposed as a second output
        return torch.softmax(self.head(e), 1), e


def build_focal_pack(ckpt: Path, dst: Path, species_csv: Path | None = None) -> None:
    """Compact regional output layer (ridge "other" row, no sound-group rows) from the focal-only bundle."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from kinglet.pack import fold, read_species_csv

    if species_csv is None:
        species = [{"ebird_code": r["species"], "scientific_name": "", "vocab_index": r["perch_idx"]}
                   for r in jp_list()]
    else:
        species = read_species_csv(species_csv)
        codes = [r.get("ebird_code", "").strip() for r in species]
        for code in codes:
            if not re.fullmatch(r"[A-Za-z0-9_]+", code) or code == "other":
                raise ValueError(f"{species_csv}: invalid or reserved ebird_code {code!r}")
        if len(set(codes)) != len(codes):
            raise ValueError(f"{species_csv}: ebird_code must be unique")
    dst.parent.mkdir(parents=True, exist_ok=True)
    # The paper's Japan list pins two different codes to the same vocabulary row.
    headpack = ckpt.parent / "headpack_focal.npz"
    fields, rep = fold(headpack, species, groups={}, compact=True,
                       keep_duplicate_classes=species_csv is None)
    if species_csv is None:
        # The published MCU archive predates common_name, exact and duplicates. All Japan
        # rows had a pinned vocab_index, so even a pinned -1 was absent from its unmatched list.
        del fields["common_name"]
        meta = json.loads(fields.pop("meta"))
        # Reproduce the deployed Japan pack, including its original training metadata,
        # only when using the historical headpack at its paper location.
        if headpack.resolve() == CKPT.with_name("headpack_focal.npz").resolve():
            with np.load(headpack) as hp:
                meta["headpack_meta"] = json.loads(str(hp["meta"]))
        del meta["exact"], meta["duplicates"]
        meta["unmatched"] = []
        fields["meta"] = json.dumps(meta)  # last field in the published npz
    np.savez(dst, **fields)
    print(json.dumps(rep, indent=1, default=str))


def focal_mels(n_parts: int, per_part: int, mu: float, sd: float) -> np.ndarray:
    """Normalized log-mels of focal val windows, spread over the public training sources."""
    from train.train_distill import SOURCES, parts_index

    parts = [p for p in parts_index(0, SOURCES) if p["val"].sum() >= per_part]
    wins = []
    for p in parts[:: len(parts) // n_parts][:n_parts]:
        rows = np.flatnonzero(p["val"])
        rows = rows[np.linspace(0, len(rows) - 1, per_part).astype(int)]
        m = np.asarray(np.load(p["npy"], mmap_mode="r")[rows], np.float32)
        wins.append(((m - mu) / sd)[:, None].astype(np.float16))
    return np.concatenate(wins)


def wabad_mels(n: int, mel, mu: float, sd: float, dev: str) -> np.ndarray:
    """Normalized log-mels of n WABAD windows evenly spaced over the manifest (one 5 s file each)."""
    import pandas as pd

    from teacher.embed_perch import decode, windows

    paths = pd.read_parquet(DATA_ROOT / "wabad/test.parquet", columns=["path"])["path"]
    if len(paths) < n:
        raise ValueError(f"expected at least {n} WABAD windows, found {len(paths)}")
    paths = paths.iloc[np.linspace(0, len(paths) - 1, n).astype(int)]
    batches = []
    for i in range(0, n, 64):
        waveforms = []
        for path in paths.iloc[i:i + 64]:
            audio = decode(path, 0)
            if audio is None:
                raise ValueError(f"ffmpeg could not decode WABAD window {path}")
            waveforms.append(windows(audio, 5.0)[1][0])
        w = torch.from_numpy(np.stack(waveforms)).to(dev)
        m = (torch.log(mel(w) + 1e-6) - mu) / sd
        batches.append(m.unsqueeze(1).cpu().numpy().astype(np.float16))
    return np.concatenate(batches)


def prepare_calibration(out: Path, mu: float, sd: float, cached: Path | None,
                        licences: str | None, count: int | None) -> np.ndarray:
    """Keep the window file and its attribution together when reusing a prep folder."""
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "calib.npz"
    attribution = out / "calib_ATTRIBUTION.csv"
    with tempfile.TemporaryDirectory(dir=out) as staging:
        new_csv = Path(staging) / attribution.name
        if cached:
            with np.load(cached) as z:
                mels = z["mels"]
            if cached.resolve() == dst.resolve():
                return mels
            source_csv = cached.with_name(attribution.name)
            if cached.name == dst.name and source_csv.is_file():
                shutil.copyfile(source_csv, new_csv)
        elif licences is not None:
            from mcu.calibration import licensed_mels

            mels = licensed_mels(8, 64, mu, sd, licences, new_csv, count=count)
        else:
            mels = focal_mels(8, 64, mu, sd)
        new_npz = Path(staging) / dst.name
        np.savez(new_npz, mels=mels)
        # No attribution is safer than a retained CSV naming entirely different recordings.
        attribution.unlink(missing_ok=True)
        new_npz.replace(dst)
        if new_csv.exists():
            new_csv.replace(attribution)
    return mels


def prep(ckpt: Path, pack_path: Path, out: Path = OUT, calib_path: Path | None = None,
         parity_path: Path | None = None, dead_logit: float | None = None,
         make_parity: bool = False, calib_licences: str | None = None, calib_count: int | None = None) -> None:
    from train.train_distill import Student

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = state["cfg"]
    pack = np.load(pack_path, allow_pickle=True)
    W, b = pack["W"].astype(np.float32), pack["b"].astype(np.float32)

    student = Student(cfg["backbone"], cfg["n_out"], head=cfg.get("head", "full"))
    student.load_state_dict(state["model"])
    deploy = Deploy(cfg["backbone"], len(W))
    deploy.net.load_state_dict(student.backbone.state_dict())
    deploy.head.weight.data = torch.from_numpy(W)
    deploy.head.bias.data = torch.from_numpy(b)
    deploy = deploy.to(dev).eval()

    calib = prepare_calibration(out, cfg["mel_mu"], cfg["mel_sd"], calib_path, calib_licences, calib_count)
    parity = None
    if parity_path:
        # Only the windows are shared across regions. The fp32 reference uses this pack's head.
        with np.load(parity_path) as z:
            parity = z["mels"]
    elif make_parity:
        import torchaudio
        from train.backbones import MEL, SR

        mel = torchaudio.transforms.MelSpectrogram(sample_rate=SR, **MEL).to(dev)
        parity = wabad_mels(2048, mel, cfg["mel_mu"], cfg["mel_sd"], dev)

    dead = b < -1e8  # dead rows (bias -1e9, species without a class) would blow up the int8 logit scale:
    if dead.any():   # clamp below the observed real-logit floor (still ~0 prob after softmax)
        with torch.no_grad():
            lg = deploy.head(deploy.net(torch.from_numpy(calib[:64]).float().to(dev)))
        floor = float(lg[:, ~torch.from_numpy(dead).to(dev)].min())
        clamp = floor - 10.0 if dead_logit is None else dead_logit
        if not np.isfinite(clamp) or clamp >= floor:
            raise ValueError(f"dead-row logit {clamp} must be finite and below the observed floor {floor}")
        W[dead], b[dead] = 0.0, clamp
        deploy.head.weight.data = torch.from_numpy(W).to(dev)
        deploy.head.bias.data = torch.from_numpy(b).to(dev)
        print(f"clamped {int(dead.sum())} dead rows to logit {clamp} (computed floor - 10 = {floor - 10.0})")
    torch.save({"backbone": cfg["backbone"], "net": deploy.net.state_dict(), "W": W, "b": b,
                "codes": pack["codes"], "mel_mu": cfg["mel_mu"], "mel_sd": cfg["mel_sd"]},
               out / "deploy_state.pt")
    if parity is not None:
        with torch.no_grad():
            ref = np.concatenate([deploy(torch.from_numpy(parity[i:i + 64]).float().to(dev))[0].cpu().numpy()
                                  for i in range(0, len(parity), 64)])
        np.savez(out / "parity.npz", mels=parity, ref=ref)
        print(f"prep: parity {parity.shape}, ref {ref.shape} -> {out / 'parity.npz'}")
    print(f"prep: calib {calib.shape} -> {out / 'calib.npz'}")


def convert(out: Path = OUT, tag: str = "jp", parity_path: Path | None = None) -> None:
    import litert_torch
    from litert_torch.quantize import pt2e_quantizer, quant_config
    from torchao.quantization.pt2e import move_exported_model_to_eval
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    state = torch.load(out / "deploy_state.pt", map_location="cpu", weights_only=False)
    deploy = Deploy(state["backbone"], len(state["W"]))
    deploy.net.load_state_dict(state["net"])
    deploy.head.weight.data = torch.from_numpy(state["W"])
    deploy.head.bias.data = torch.from_numpy(state["b"])
    deploy.eval()

    calib = np.load(out / "calib.npz")["mels"]
    sample = (torch.zeros(1, 1, 128, 501),)
    quantizer = pt2e_quantizer.PT2EQuantizer().set_global(
        pt2e_quantizer.get_symmetric_quantization_config(is_per_channel=True))
    exported = torch.export.export_for_training(deploy, sample).module()
    prepared = prepare_pt2e(exported, quantizer)
    move_exported_model_to_eval(prepared)
    with torch.no_grad():  # the exported graph is fixed at batch 1
        for i in range(len(calib)):
            prepared(torch.from_numpy(calib[i:i + 1]).float())
    converted = convert_pt2e(prepared, fold_quantize=False)
    edge = litert_torch.convert(converted, sample,
                                quant_config=quant_config.QuantConfig(pt2e_quantizer=quantizer))
    dst = out / f"kinglet-{TAG}-{tag}-int8.tflite"
    edge.export(str(dst))
    print(f"exported {dst} ({dst.stat().st_size / 1e6:.2f} MB)")

    results_path = out / "parity_results.json"
    if parity_path is None:
        results_path.write_text("null\n")
        print("The 8-bit model was not compared with the full-precision model (no parity windows supplied).")
        return
    with np.load(parity_path) as p:
        mels, ref = p["mels"], p["ref"]
    probs = int8_probabilities(dst, mels)
    if probs.shape != ref.shape:
        raise ValueError(f"probability shape {probs.shape} disagrees with fp32 reference {ref.shape}")
    sp, sp_ref = probs[:, :-1], ref[:, :-1]  # species rows ("other" is last)
    fire, fire_ref = sp > FIRE_THR, sp_ref > FIRE_THR
    res = {
        "tflite_mb": round(dst.stat().st_size / 1e6, 2),
        "n_parity_windows": len(mels),
        "top1_agreement": round(float((probs.argmax(1) == ref.argmax(1)).mean()), 4),
        "mean_abs_dprob": round(float(np.abs(sp - sp_ref).mean()), 6),
        "max_abs_dprob": round(float(np.abs(sp - sp_ref).max()), 4),
        "fire_flag_disagree": round(float((fire != fire_ref).mean()), 6),
        "window_fire_disagree": round(float((fire.any(1) != fire_ref.any(1)).mean()), 4),
    }
    print(json.dumps(res, indent=1))
    results_path.write_text(json.dumps(res, indent=1))


def int8_probabilities(model: Path, mels: np.ndarray) -> np.ndarray:
    """Run the uncompiled TFLite model on normalized windows, using its own input quantization."""
    from mcu.board_pcm_test import host_interpreter, quantize_input, tflite_run

    it = host_interpreter(model)
    for d in it.get_output_details():
        print(f"output {d['name']}: shape {d['shape'].tolist()} dtype {d['dtype'].__name__} "
              f"quant {d['quantization']}")
    scale, zp = it.get_input_details()[0]["quantization"]
    print(f"input quantization: scale {scale!r}, zero point {zp}")
    batches = []
    for i in range(0, len(mels), 64):
        q = quantize_input(it, mels[i:i + 64].astype(np.float32))
        probs, _ = tflite_run(it, q)
        batches.append(probs)
    return np.concatenate(batches)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=["pack", "prep", "convert"], required=True)
    ap.add_argument("--ckpt", type=Path, default=CKPT)
    ap.add_argument("--species", type=Path, help="species CSV (ebird_code, scientific_name); default: Japan")
    ap.add_argument("--out", type=Path, help="deployment folder (default: current directory with --species or --tag, "
                                             "otherwise DISTILL_ROOT/xs_pub_deploy)")
    ap.add_argument("--tag", help="region in pack/model file names (default: output folder name, "
                                  "or jp for the default folder)")
    calib = ap.add_mutually_exclusive_group()
    calib.add_argument("--calib", type=Path, help="reuse normalized calibration windows from this npz in prep")
    calib.add_argument("--calib-licences", help="select validation windows carrying the named recording licences "
                                                "(cc0,cc-by) in prep and write calib_ATTRIBUTION.csv")
    ap.add_argument("--calib-count", type=int, help="number of distinct windows with --calib-licences (default: 512)")
    parity = ap.add_mutually_exclusive_group()
    parity.add_argument("--parity", type=Path, help="in prep, reuse these windows and compute regional references; "
                                                   "in convert, compare against the parity.npz written by prep")
    parity.add_argument("--make-parity", action="store_true", help="generate parity windows from WABAD in prep")
    ap.add_argument("--dead-logit", type=float, help="reuse a published dead-row clamp in prep "
                                                     "(default: 10 below the observed live-logit floor)")
    ap.add_argument("--pack", type=Path,
                    help="compact output layer (W, b, codes), written by --stage pack")
    args = ap.parse_args()
    if args.stage != "prep" and (args.make_parity or args.calib_licences is not None):
        ap.error("--make-parity and --calib-licences are prep options")
    if args.calib_count is not None and (args.calib_licences is None or args.calib_count < 1):
        ap.error("--calib-count requires --calib-licences and a positive count")
    out = args.out or (Path.cwd() if args.species is not None or args.tag is not None else OUT)
    tag = args.tag or ("jp" if out.resolve() == OUT.resolve() and args.species is None else out.resolve().name)
    if not tag or Path(tag).name != tag or tag in (".", ".."):
        ap.error("--tag must be a file name component")
    pack = args.pack or out / f"pack_{tag}_focal.npz"
    if args.stage == "pack":
        build_focal_pack(args.ckpt, pack, args.species)
    elif args.stage == "prep":
        prep(args.ckpt, pack, out, args.calib, args.parity, args.dead_logit,
             args.make_parity, args.calib_licences, args.calib_count)
    else:
        convert(out, tag, args.parity)


if __name__ == "__main__":
    main()
