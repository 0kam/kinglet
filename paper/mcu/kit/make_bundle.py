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
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("board-image", "model", "xiao-build", "sdk", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    a = ap.parse_args()
    out = a.out
    copies = [(a.board_image, "grove_kinglet_xs.img"), (a.model, a.model.name),
              (a.xiao_build / "zephyr.uf2", "xiao_kinglet.uf2"),
              (a.sdk / "LICENSE", "LICENSE.himax-sdk"), (HERE.parents[2] / "LICENSE", "LICENSE.apache-2.0")]
    for f in ("xmodem_send.py", "requirements.txt"):  # Himax's flashing script, unchanged (MIT)
        copies.append((a.sdk / "xmodem" / f, f))
    for f in ("flash_board.py", "README.md", "assembled.jpg", "NOTICE"):
        copies.append((HERE / f, f))
    for f in ("index.html", "app.mjs", "parse.mjs", "names.json"):  # the web page, served from localhost
        copies.append((HERE.parent / "app" / f, Path("app") / f))

    hex_file = a.xiao_build / "zephyr.hex"
    for src in [hex_file, *(src for src, _ in copies)]:
        if not src.is_file():
            ap.error(f"missing input file: {src}")
    if out.is_symlink():
        ap.error(f"{out}: expected a directory, found a symbolic link")
    out = out.resolve()
    if out.exists() and (not out.is_dir() or (any(out.iterdir()) and not (out / "SHA256SUMS").is_file())):
        ap.error(f"{out}: expected an empty directory or an earlier bundle containing SHA256SUMS")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / out.name
        (staged / "app").mkdir(parents=True)

        for src, name in copies:
            shutil.copy(src, staged / name)
        # the same image as a serial-DFU package, for hosts where the UF2 drive cannot be mounted
        subprocess.check_call(["adafruit-nrfutil", "dfu", "genpkg", "--dev-type", "0x0052", "--application",
                               str(hex_file), str(staged / "xiao_kinglet_dfu.zip")])

        files = sorted(p for p in staged.rglob("*") if p.is_file())
        (staged / "SHA256SUMS").write_text(
            "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(staged).as_posix()}\n" for p in files))
        archive = Path(shutil.make_archive(str(staged), "zip", tmp, out.name))

        previous = Path(tmp) / (out.name + ".old")
        if out.exists():
            out.rename(previous)
        try:
            staged.replace(out)
            archive.replace(str(out) + ".zip")
        except OSError:
            if not staged.exists():
                out.rename(staged)
            if previous.exists():
                previous.rename(out)
            raise
    print(f"{a.out}.zip: {len(files) + 1} files")
