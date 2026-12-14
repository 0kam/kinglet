#!/usr/bin/env python3
"""Build and sign a Kinglet XS region in a writable, patched Grove Vision AI V2 SDK copy."""
import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

MCU = Path(__file__).resolve().parent
sys.path.insert(0, str(MCU.parent))
from common.config import DISTILL_ROOT  # noqa: E402

DEPLOY = DISTILL_ROOT / "xs_pub_deploy"
ELF = "EPII_CM55M_gnu_epii_evb_WLCSP65_s"
# Case 1 uses the 16-MiB flash. The last 4-KiB sector holds the boot indicator (SDK swd_debugging/README.md).
MODEL_START = 0xB7B000
BOOT_SECTOR = 0x1000


def estimated_tflm_overhead(classes):
    # AllocateTensors usage minus Vela SRAM for the 318-class Japan model (BUILD.md sections 3 and 5).
    japan_overhead = 657876 - 653120
    # Allow 9 bytes per additional class for int8 logits, dequantized float logits and float softmax output.
    return japan_overhead + 9 * (classes - 318)


def run(log, *cmd, cwd=None):
    print(f"{log.stem} -> {log}", flush=True)
    with log.open("w") as f:
        subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, check=True)


def species_report(pack_path, source, out):
    with np.load(pack_path) as pack:
        codes = pack["codes"].tolist()
        dead = {code for code, b in zip(codes[:-1], pack["b"][:-1]) if b < -1e8}
        meta = json.loads(str(pack["meta"]))
        duplicates = meta.get("duplicates", [])
        matches = meta.get("taxonomy_matches", [])
    if codes[-1] != "other" or len(set(codes)) != len(codes):
        raise ValueError("firmware expects unique eBird codes followed by other")
    # XIAO has 158 bytes before the newline. Allow a full timestamp, window and five :1000 scores.
    longest = sorted(codes + ["other"] * max(0, 5 - len(codes)), key=len, reverse=True)[:5]
    if 26 + sum(6 + len(code.encode()) for code in longest) > 158:
        raise ValueError("five longest codes exceed the XIAO result-line buffer")

    indices = {code: i for i, code in enumerate(codes[:-1])}
    class_names = {row["ebird_code"]: row["class_name"] for row in matches}
    with source.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = list(dict.fromkeys([*reader.fieldnames, "model_row", "no_class", "class_name"]))
    with (out / "species.csv").open("w", newline="", encoding="utf-8") as g:
        writer = csv.DictWriter(g, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            code = row["ebird_code"].strip()
            if code not in indices and code not in duplicates:
                raise ValueError(f"{source}: missing pack row for {code}")
            writer.writerow(row | {"model_row": indices.get(code, ""), "no_class": int(code in dead),
                                   "class_name": class_names.get(code, "")})
    return {"species_in_list": len(rows), "classes": len(codes), "unmatched": sorted(dead),
            "duplicates_dropped": duplicates, "taxonomy_matches": matches}


def firmware(sdk, out, model_id):
    app = sdk / "EPII_CM55M_APP_S"
    scenario = app / "app/scenario_app/bird_pdm"
    if scenario.is_dir():
        shutil.rmtree(scenario)
    shutil.copytree(MCU / "firmware/bird_pdm", scenario)
    for name in ("mel_assets.h", "mel_assets.c"):
        shutil.copyfile(out / name, scenario / name)
    run(out / "make_clean.log", "make", "clean", cwd=app)
    run(out / "make.log", "make", "-j4", "BIRD_SD_AUDIO=1", f"BIRD_MODEL_ID={model_id}", cwd=app)
    obj = app / "obj_epii_evb_icv30_bdv10/gnu_epii_evb_WLCSP65"
    for suffix in (".elf", ".map"):
        shutil.copyfile(obj / (ELF + suffix), out / (ELF + suffix))
    elf = out / (ELF + ".elf")
    run(out / "size.txt", "arm-none-eabi-size", "-A", elf)
    # Read the linked arena allocation to keep the check in sync with cvapp_bird.cpp.
    symbols = subprocess.check_output(["arm-none-eabi-nm", "-S", "-C", elf], text=True)
    arena = re.search(r"^\w+ ([0-9a-fA-F]+) \w tensor_arena$", symbols, re.M)
    if not arena:
        raise ValueError(f"tensor_arena missing from {elf}")
    return int(arena[1], 16)


def build(args):
    out = args.out.resolve()
    if args.inputs and out == args.inputs.resolve():
        raise ValueError("--out must be a separate directory from --inputs")
    ckpt = ["--ckpt", args.inputs / "kinglet-xs_pub.pt"] if args.inputs else []
    calib = args.calib or (args.inputs or DEPLOY) / "calib.npz"
    parity = args.parity
    if parity is None and args.inputs and (args.inputs / "parity.npz").is_file():
        parity = args.inputs / "parity.npz"
    sdk = args.sdk.resolve()
    signer = sdk / "we2_image_gen_local"
    project = "project_case1_blp_wlcsp.json"
    flash_end = int(json.loads((signer / project).read_text())["flash_max_size"], 0) - BOOT_SECTOR
    converter = args.converter_python.absolute()  # keep the venv's python symlink
    model_id = f"kinglet-xs_pub-{args.name}-int8"
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name) or len(model_id) >= 40:
        raise ValueError("name must fit the 40-byte card model field and use letters, digits, - or _")
    if not shutil.which("arm-none-eabi-gcc"):
        raise FileNotFoundError("add the Arm GNU toolchain bin directory to PATH")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (out / "report.json").unlink(missing_ok=True)
        export = [MCU / "export_int8.py", "--out", out, "--tag", args.name]
        species_args = ["--species", args.species] if args.species else []
        run(out / "pack.log", sys.executable, *export, "--stage", "pack", *ckpt, *species_args)
        source = args.species or MCU.parents[1] / "kinglet/species-jp.csv"
        report = species_report(out / f"pack_{args.name}_focal.npz", source, out)
        clamp = ["--dead-logit", str(args.dead_logit)] if args.dead_logit is not None else []
        run(out / "prep.log", sys.executable, *export, "--stage", "prep", *ckpt, "--calib", calib,
            *(["--parity", parity] if parity else []), *clamp)
        run(out / "convert.log", converter, *export, "--stage", "convert",
            *(["--parity", out / "parity.npz"] if parity else []))
        if parity is None:
            print("The 8-bit model was not compared with the full-precision model.", flush=True)
        model = out / (model_id + ".tflite")
        run(out / "vela.log", converter.with_name("vela"), "--accelerator-config", "ethos-u55-64",
            "--output-dir", out, model)
        summary = out / (model_id + "_summary_Ethos_U55_High_End_Embedded.csv")
        with summary.open(newline="") as f:
            row, = csv.DictReader(f)
        sram = int(float(row["sram_memory_used"]) * 1024)
        compiled = out / (model_id + "_vela.tflite")
        size = compiled.stat().st_size
        flash_margin = flash_end - MODEL_START - size
        if size <= 0 or flash_margin < 0:
            raise ValueError(f"{compiled}: {size} bytes, flash slot is {flash_end - MODEL_START} bytes")
        run(out / "assets.log", sys.executable, MCU / "gen_mel_assets.py", "--deploy", out,
            "--model", model, "--write-golden", "--out", out)

        # Make and the vendor signer both use fixed paths inside the SDK.
        with (sdk / ".bird_pdm.lock").open("a") as sdk_lock:
            fcntl.flock(sdk_lock, fcntl.LOCK_EX)
            arena = firmware(sdk, out, model_id)
            overhead = estimated_tflm_overhead(report["classes"])
            arena_margin = arena - sram - overhead
            if arena_margin < 0:
                raise ValueError(f"Vela SRAM {sram} + estimated TFLM overhead {overhead} exceeds arena {arena}")
            shutil.copyfile(out / (ELF + ".elf"), signer / "input_case1_secboot" / (ELF + ".elf"))
            image = signer / "output_case1_sec_wlcsp/output.img"
            image.unlink(missing_ok=True)
            run(out / "image_gen.log", "./we2_local_image_gen", project, cwd=signer)
            image_bytes = image.stat().st_size
            if not 0 < image_bytes <= MODEL_START:
                raise ValueError("signed image is empty or overlaps the model slot")
            shutil.copyfile(image, out / "output.img")

        report.update(region=args.name, parity=json.loads((out / "parity_results.json").read_text()) if parity else None,
                      vela_sram_bytes=sram, vela_macs=int(row["nn_macs"]), arena_bytes=arena,
                      arena_margin_after_overhead_bytes=arena_margin,
                      model_bytes=size, flash_limit_bytes=flash_end - MODEL_START, flash_margin_bytes=flash_margin,
                      image_bytes=image_bytes, image_limit_bytes=MODEL_START,
                      image_md5=hashlib.md5((out / "output.img").read_bytes()).hexdigest())
        if args.dead_logit is not None:
            report["dead_logit_override"] = args.dead_logit
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(out / "report.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", type=Path, help="species CSV (default: the paper's Japan list)")
    parser.add_argument("--name", required=True)
    parser.add_argument("--sdk", type=Path, required=True, help="disposable writable copy of the patched SDK")
    parser.add_argument("--converter-python", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, help="folder with kinglet-xs_pub.pt, headpack_focal.npz, "
                        "calib.npz and optional parity.npz (default: paper DISTILL_ROOT layout)")
    parser.add_argument("--calib", type=Path, help="override the calibration windows")
    parser.add_argument("--parity", type=Path, help="compare on these windows (default: parity.npz in --inputs if present)")
    parser.add_argument("--dead-logit", type=float, help="reproduce a previously measured dead-row clamp")
    build(parser.parse_args())
