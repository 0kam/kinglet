# Written with Claude (Anthropic) under the author's direction; see paper/README.md.
"""Flash the Grove Vision AI V2 with the kit's image and model (run from the unpacked kit folder).

    python flash_board.py              # finds the board's serial port by its USB id
    python flash_board.py --port COM5  # or name it

Calls Himax's xmodem_send.py (in this folder) with the kit's two files. Press the board's
reset button if the script waits; press it again after "Firmware upgrade completed".
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGE = "grove_kinglet_xs.img"
MODEL_FLASH_ADDR = "0xB7B000"  # BIRD_FLASH_ADDR in firmware/bird_pdm/common_config.h
USB_ID = (0x1A86, 0x55D3)  # the board's USB-serial bridge (WCH CH343)


def find_port() -> str:
    from serial.tools import list_ports

    ports = [p.device for p in list_ports.comports() if (p.vid, p.pid) == USB_ID]
    if len(ports) != 1:
        sys.exit(f"found {len(ports)} boards {ports}; connect one board by USB-C or pass --port")
    return ports[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port")
    ap.add_argument("--image-only", action="store_true", help="leave the model in the flash as it is")
    args = ap.parse_args()
    model_args = []
    if not args.image_only:
        models = sorted(p.name for p in HERE.glob("*_vela.tflite") if p.is_file())
        if len(models) != 1:
            sys.exit(f"expected one *_vela.tflite in {HERE}, found {len(models)}: {models}")
        model_args.append(f"--model={models[0]} {MODEL_FLASH_ADDR} 0x00000")
    cmd = [sys.executable, "-u", "xmodem_send.py", f"--port={args.port or find_port()}",
           "--baudrate=921600", "--protocol=xmodem", f"--file={IMAGE}", *model_args]
    sys.exit(subprocess.call(cmd, cwd=HERE))
