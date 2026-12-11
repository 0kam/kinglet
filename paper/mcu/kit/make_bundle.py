# Written with Claude (Anthropic) under the author's direction; see paper/README.md.
"""Assemble the kit: the files a person needs to flash both boards without building anything.

    python make_bundle.py --board-image .../output.img --model .../kinglet-xs_pub-jp-int8_vela.tflite \
        --xiao-build .../xiao_build/zephyr --sdk .../Seeed_Grove_Vision_AI_Module_V2 --out kinglet-board-kit

Writes the folder OUT and OUT.zip; SHA256SUMS lists every file in the folder.
"""
import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("board-image", "model", "xiao-build", "sdk", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    a = ap.parse_args()
    out = a.out
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    shutil.copy(a.board_image, out / "grove_kinglet_xs.img")
    shutil.copy(a.model, out / a.model.name)
    shutil.copy(a.xiao_build / "zephyr.uf2", out / "xiao_kinglet.uf2")
    # the same image as a serial-DFU package, for hosts where the UF2 drive cannot be mounted
    subprocess.check_call(["adafruit-nrfutil", "dfu", "genpkg", "--dev-type", "0x0052", "--application",
                           str(a.xiao_build / "zephyr.hex"), str(out / "xiao_kinglet_dfu.zip")])
    for f in ("xmodem_send.py", "requirements.txt"):  # Himax's flashing script, unchanged (MIT)
        shutil.copy(a.sdk / "xmodem" / f, out / f)
    shutil.copy(a.sdk / "LICENSE", out / "LICENSE.himax-sdk")
    shutil.copy(HERE.parents[2] / "LICENSE", out / "LICENSE.apache-2.0")
    for f in ("flash_board.py", "README.md", "assembled.jpg", "NOTICE"):
        shutil.copy(HERE / f, out / f)

    (out / "app").mkdir()
    for f in ("index.html", "app.mjs", "parse.mjs", "names.json"):  # the web page, served from localhost
        shutil.copy(HERE.parent / "app" / f, out / "app" / f)

    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}\n" for p in files))
    shutil.make_archive(str(out), "zip", out.parent, out.name)
    print(f"{out}.zip: {len(files) + 1} files")
