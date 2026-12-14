# Kinglet on a board: a kit to build and try

Kinglet is a small neural network that recognises bird sounds. This kit puts its smallest version, Kinglet XS,
on a board the size of a postage stamp. The board listens through its own microphone. It cuts the sound into
windows of 5.12 seconds and runs the network on every window. It writes everything to a microSD card: the
audio, the species it found, and for each window a list of numbers (an *embedding*) that describes the sound
and can be searched or classified later on a computer.

A second, thumb-sized board adds a clock and Bluetooth. A web page uses it to set the time and to show the
results as they come.

This folder holds ready-made programs (*firmware*) for both boards. Nothing has to be compiled. Copying
firmware onto a board is called *flashing*. To build the firmware yourself, or to see how any of it works, read
`paper/mcu/BUILD.md` in the Kinglet repository (https://github.com/0kam/kinglet).

[English guide](https://0kam.github.io/kinglet/board-kit/) · [日本語の手順](https://0kam.github.io/kinglet/ja/board-kit/)

Keep each kit in its own folder. Use the Grove image and model from the same ZIP.
If you already run Kinglet on the XIAO, leave its USB-C port unplugged and flash only the Grove
board in step 2. After a failed transfer, reset the Grove and rerun `python flash_board.py` with both files.

Read the five steps in order. A statement marked **[not verified]** was not tried by the author.

{species_summary} Any other sound falls into one class called `other`.

The board records all sound around it, voices included. Tell the people nearby, and follow the rules of the
place where you use it.

## What is in this folder

| File | What it is |
|---|---|
| `README.md`, `assembled.jpg` | this guide and its photograph |
| `flash_board.py` | flashes the larger board (step 2) |
| `grove_kinglet_xs.img`, `{model_filename}` | firmware and model for the larger board |
| `xiao_kinglet.uf2`, `xiao_kinglet_dfu.zip` | firmware for the smaller board, in two forms |
| `xmodem_send.py`, `requirements.txt` | the board maker's flashing program, used by `flash_board.py` |
| `app/` | the web page (step 4) |
| `SHA256SUMS` | checksums of the files; `sha256sum -c SHA256SUMS` checks the download |
| `NOTICE`, `LICENSE.*` | licences |

## 1. Parts

| Part | Note |
|---|---|
| Seeed Studio Grove Vision AI Module V2 | "the Grove board": microphone, processor, microSD slot, and a socket for a XIAO |
| Seeed Studio XIAO nRF52840, or XIAO nRF52840 Sense | "the XIAO": clock and Bluetooth. Either model works. It must have pin headers to sit in the socket |
| microSD card | used as sold (FAT32 or exFAT). The board writes about 225 MB per hour, 5.4 GB per day |
| USB-C data cable | one is enough; a charge-only cable will not work for flashing |
| Computer with Python 3.10 or later | to flash the boards and to read the card |
| Phone or computer with Chrome or Edge and Bluetooth | for the web page. Safari and Firefox cannot do this, and no browser on an iPhone can |

One soldering job may be needed. On the boards used here the Grove board came with its socket fitted, and the
XIAO came with its pin headers loose. Solder the two 7-pin headers to the XIAO, pins pointing down, away from
the metal can. A XIAO sold with headers already soldered needs nothing.

When the card is full the board stops writing and goes on classifying **[not verified]**.

## 2. Flash the two boards

Open a terminal in this folder. A virtual environment keeps the installed packages apart from the rest of your
computer:

```bash
python3 -m venv .venv
. .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt adafruit-nrfutil
```

### The Grove board

Connect the Grove board's USB-C port to the computer. The XIAO must not be connected to USB at the same time
(see step 3). Then:

```bash
python flash_board.py
```

The script finds the board, sends the firmware and then the model, and ends with the line
`Firmware upgrade completed`. It takes a few minutes. If it waits at the start without sending anything, press
the small reset button on the Grove board once.

On Linux, opening the board needs membership of the group `dialout`
(`sudo usermod -aG dialout $USER`, then log out and in again). The script was tried on Linux only; macOS and
Windows **[not verified]**.

### The XIAO

Connect the XIAO's own USB-C port to the computer. Press its reset button twice, quickly. The XIAO now shows up
as a USB drive, and also as a serial port. List the serial ports to find its name:

```bash
python -m serial.tools.list_ports -v
```

Send the firmware to that port (for example `/dev/ttyACM0`, or `COM5` on Windows):

```bash
adafruit-nrfutil dfu serial --package xiao_kinglet_dfu.zip -p /dev/ttyACM0 -b 115200 --singlebank
```

It ends with `Device programmed.` after a few seconds. From then on the XIAO no longer shows up on USB at all.
That is intended. To flash it again, start with the double press.

The other way is to copy `xiao_kinglet.uf2` onto the USB drive. It holds the same firmware. This way was not
tried by the author **[not verified]**.

## 3. Put it together

![The XIAO seated in the Grove board's socket, with the card in its slot](assembled.jpg)

1. Unplug both boards.
2. Push the microSD card into the Grove board's slot. The slot is at the end opposite the USB-C port, on the
   same face as the socket. The card goes in with its label facing up.
3. Seat the XIAO in the Grove board's socket, the two rows of pin holes along the board's long edges. The
   XIAO's USB-C port points the same way as the Grove board's own USB-C port, and the XIAO's metal can faces
   up. The XIAO then sits above the white Grove connector. All 14 pins must be in their holes.
4. Power the pair with **one** USB-C cable in either board's port. A phone charger or a power bank will do.
   A computer is no longer needed.

**Never connect both USB-C ports at the same time.** The two boards share their supply.

The author tried the XIAO's port and the assembled kit ran.

The board starts by itself. Within seconds of power-on it is classifying and writing to the card. It goes on
until the power is removed. There is no switch and nothing to start. Step 4 shows whether it is running.

To flash the Grove board again later, connect its USB-C port as in step 2. The XIAO can stay in the socket as
long as the XIAO's own port is not connected.

## 4. Set the clock and look

The Grove board has no clock. The XIAO keeps one, but only while it has power. It must be told the time once
after every power-on. The web page does that.

Open https://0kam.github.io/kinglet/board/ in Chrome or Edge, on a computer or an Android phone with Bluetooth.
The page talks to the board directly; it sends nothing to a server.

The same page is in this folder, for use without a network. Start it on the computer, from this folder:

```bash
python -m http.server -d app 8000
```

Then open `http://localhost:8000` on the same computer. (A browser allows Bluetooth only on `localhost` or on
an `https://` address.)

1. Press **Connect and set the clock** and choose **Kinglet** in the list.
2. Wait for three lines to fill:
   - **Clock**: the time was sent.
   - **Board**: a window arrived, with the board's time.
   - **Card**: the folder being written, and what is stored in it.

When all three are filled the board is running as it should, and the page can be closed. To watch instead,
open the **Live** view. It lists what the board hears, window by window, with the species names in Japanese,
English or Latin.

Windows recorded before the clock was set are not lost. Their times are worked out later, counting back from
the first window that has a time. If the clock is never set, the card still holds everything, without times.

There is no pairing and no password. Anyone within Bluetooth range can connect, see the results and set the
clock.

## 5. Read the card

Remove the power, then take the card out. Each power-on made one folder: `KL0000`, `KL0001`, and so on. A
folder holds one set of files per 61 minutes (720 windows):

| File | Content |
|---|---|
| `A0000.WAV` | the audio, 16-bit mono, 31,250 samples per second (the rate of the board's microphone) |
| `D0000.CSV` | one row per species found with probability 0.1 or more: window, species code, probability, time |
| `F0000.BIN` | one record per window: its embedding, stored as 8-bit numbers, and its time |

**A first check.** Open `D0000.CSV` in a spreadsheet. The column `code` holds {card_codes};
`app/names.json` gives the Japanese, English and scientific {names}. The column `unix_ms` is the time in
milliseconds since 1970 (UTC); it is 0 for windows before the clock was set. Then listen to the audio at the
time of a row and judge for yourself.

The files are saved after every window, so at most the last window is lost when the power goes. One effect of
this: the last `.WAV` file of a folder was never closed, and its header says it is empty. Some audio players
will refuse it. The reader below opens it correctly.

**In Python.** Install Kinglet, version 0.5.0 or later:

```bash
python -m pip install "kinglet-bio[mcu]"
```

```python
import kinglet
from kinglet import boardlog

log = boardlog.read("/media/card/KL0000")   # the folder on the card; on Windows for example "E:/KL0000"
log["time"]      # time of each window, in UTC
log["first_xfer"] # where each window starts, in audio transfers; a step over 25 means sound that was not stored
model = kinglet.fetch("kinglet-xs-v0.4.0.power.onnx")   # the XS model, downloaded on first use
emb = kinglet.embedding_from_feature(model, log["feature"], log["scale"], log["zero_point"])
rate, audio = boardlog.read_wav("/media/card/KL0000/A0000.WAV")
```

`emb` holds one embedding per window: 1,536 numbers. It is close to what Kinglet XS gives on a computer for the
same input (mean cosine similarity 0.990 in a test of 512 windows{test_kit}), not equal to it.
`log["scale"]` and `log["zero_point"]` turn the stored 8-bit numbers back into ordinary numbers; pass them on
as shown.

## If something does not work

| What you see | Likely cause |
|---|---|
| `flash_board.py` finds 0 boards | a charge-only cable, or (Linux) no membership of `dialout` |
| No **Kinglet** in the browser's list | the XIAO has no power, or was not flashed |
| | Bluetooth is switched off |
| | on macOS: Chrome lacks the Bluetooth permission (System Settings, Privacy & Security, Bluetooth) |
| Board line: "no window" | the Grove board is not running, or the XIAO is not seated |
| Board line: "the board has no time" | set the clock again |
| Card line: "not writing" | no card, a card the board cannot read, or a full card. The board goes on classifying |
| Folders on the card, but no times | the clock was not set during that power-on |

The Grove board also prints messages on its USB serial port, at 921,600 baud. Sections 5 and 9 of
`paper/mcu/BUILD.md` in the repository explain them.

## What this is not

This kit shows that such a network runs on a board of this size, and it lets you check every number yourself.
It is not a field instrument. It has no housing and no battery management, and its microphone and clock were
not tested for surveys.

## Licences

The firmware files contain third-party code; `NOTICE` lists it. Kinglet's own code and {licensed_model}s are under the
Apache License 2.0.{list_terms}
