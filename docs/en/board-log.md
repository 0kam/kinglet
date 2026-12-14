# Reading the board's card

The [Grove Vision AI Module V2](microcontroller.md) is a small computer board that identifies bird sounds with Kinglet XS.
Its microSD card holds the sound and results.
You can match a detection in the table to the sound the board classified.

## What is on the card

![The microSD card in the lower board of the assembled kit](assets/assembled.jpg)

*The card sits in the lower [Grove board](https://wiki.seeedstudio.com/grove_vision_ai_v2/).
The smaller [XIAO](https://wiki.seeedstudio.com/XIAO_BLE/) above it keeps the time.*

Each time you power the board, it makes a new folder, starting with `KL0000`, then `KL0001`.
Inside that folder, the board stores every 5.12-second stretch of sound, called a **window**.
The board also stores **features**, numbers the model calculates from the sound in each window.

| File | What it holds |
|---|---|
| `A0000.WAV` | The sound in one channel. The board stores about 31,250 samples (measurements of the sound) per second, with 16 bits per sample. |
| `D0000.CSV` | One row per species with a score of 0.1 or more in a window. |
| `F0000.BIN` | The stored features and the clock reading for every window. |

Every 720 windows (about 61 minutes), the board starts a new set of files in the same folder.
The next set is `A0001.WAV`, `D0001.CSV` and `F0001.BIN`.

## Open the detections table in a spreadsheet

Open a detections table (`D*.CSV`) in a spreadsheet. The first row holds the column names.

```text
window,first_xfer,class,code,prob,unix_ms
```

`window` is the window number within the folder. `first_xfer` is the number of the first audio transfer in that window.
`class` is the model's number for the species.
The `code` column identifies the species. In the Japan kit it holds an eBird code, such as `goldcr1` for Goldcrest. The regional samples based on GBIF use short Kinglet IDs beginning with `k`. Look up the code in the kit’s `app/names.json` for its scientific name and any Japanese or English name.
The score in `prob` is the probability the model gives that species.

The board reads its clock at the **end** of a window. It writes that time in `unix_ms` as milliseconds since 1 January 1970 in Coordinated Universal Time (UTC).
Zero means the board had no clock reading. Windows before you set the clock have this value.
To see a date and time, enter `=A1/86400000+DATE(1970,1,1)` in an empty cell.
Replace `A1` with the cell containing a nonzero `unix_ms`. Format the result as a date and time. It is in UTC.

Choose a detection you want to hear. Copy its number from the `window` column.

## Install the reader

Use the terminal in the kit folder and the `.venv` from [step 2 of the board kit guide](board-kit.md#2-copy-the-programs-to-the-boards).
If you open a new terminal, return to the kit folder and activate that environment again.
If you still need `kinglet-bio[mcu]` version 0.5.0 or later in this environment, run the command below.
The `[mcu]` extra installs the software for rebuilding embeddings.

```bash
pip install -U "kinglet-bio[mcu]"
```

## Listen to a detection { #listen }

The following program saves the window you chose as a short WAV file you can open in an audio player.
In a text editor, copy the following lines into a new file. Save it as `listen.py` in the kit folder on your computer.

```python
import sys
import wave
from pathlib import Path

import numpy as np
from kinglet import boardlog

folder = Path(sys.argv[1])
number = int(sys.argv[2])
log = boardlog.read(folder)
matches = np.flatnonzero(log["window"] == number)
if not matches.size:
    sys.exit(f"Window {number} was not found in {folder}.")

i = matches[0]
source = folder / f"A{log['chunk'][i]:04d}.WAV"
rate, audio = boardlog.read_wav(source)
n = log["header"]["window_samples"]
start = int(log["slot"][i]) * n
clip = audio[start : start + n]
if len(clip) != n:
    sys.exit(f"Window {number} is incomplete in {source.name}.")

output = Path(__file__).with_name(f"window-{number}.wav")
with wave.open(str(output), "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(rate)
    wav.writeframes(clip.tobytes())

print(f"{output.name} ({source.name} + {start / rate:.2f} s)")
```

In the same terminal, run the command below. Replace the folder path with the session folder containing your CSV.
On Linux it might be `/media/card/KL0000`. On Windows it might be `E:/KL0000`.
On macOS, an untested example is `/Volumes/CARD/KL0000` for a card named `CARD`.
Replace `12` with the window number you copied.

```bash
python listen.py "/media/card/KL0000" 12
```

Open the printed file name (for example, `window-12.wav`) in the kit folder.
The number in seconds tells you where that window starts in the named `A*.WAV`.
The program uses the window's file number and its slot in that file. Slots keep their positions even if a damaged record was skipped.

If you unplug the board while the last WAV file in a folder is open, its header says it is empty.
The header is the information at the start of the file. Some audio players cannot open a file with this header.
`read_wav` gets the length from the actual file size.

## Read a folder in Python

In the same terminal, type `python` and press Enter. Use your session folder in the example below.

```python
import numpy as np
import kinglet
from kinglet import boardlog

log = boardlog.read("/media/card/KL0000")
print(log["time"][:3] if log["time"] is not None else None)
print(log["window"][:3])
print(log["first_xfer"][:3])
```

Here are the first three start times, window numbers and `first_xfer` values from one session.
The first line says `None` if the session has no time.

```text
['2026-12-05T01:00:02.662' '2026-12-05T01:00:07.782'
 '2026-12-05T01:00:12.902']
[0 1 2]
[13 38 63]
```

| Value in Python | What it tells you |
|---|---|
| `log["window"]` | The number used in the table's `window` column. |
| `log["first_xfer"]` | Compare successive windows. A step above 25 marks a gap in the audio. Some sound between those windows was not stored. No repair is needed. |
| `log["time"]` | Each window's **start** time. With the kit clock set, this is in UTC, about 5.12 seconds before the time in `unix_ms`. |
| `log["unix_ms"]` | The clock reading used in the table's `unix_ms` column. |
| `log["chunk"]` | The file number for each window. For sound, 2 means `A0002.WAV`. |
| `log["slot"]` | The window's position in that file. The first slot is 0. |
| `log["header"]` | Settings from the first file with a header. Its `window_samples` value gives the number of sound samples in one window. |
| `log["skipped"]` | Counts of damaged records, cut-off bytes and files too short to read. |

The Grove board gets the time from the XIAO. Set the XIAO's clock from the [kit's web page](https://0kam.github.io/kinglet/board/).
The times you read depend on how accurately you set that clock.

To read a whole sound file, use the path to a WAV file in your folder.

```python
rate, audio = boardlog.read_wav("/media/card/KL0000/A0000.WAV")
```

`rate` gives the number of samples per second. `audio` holds the sound.

## Embeddings from the card

An **embedding** is a list of numbers that describes a window and helps you find similar sounds.
The board stores 1,280 features per window as 8-bit numbers.
On your computer, `embedding_from_feature` turns them into a 1,536-number embedding.
The first line downloads the XS model on first use.

```python
model = kinglet.fetch("kinglet-xs-v0.4.0.power.onnx")
emb = kinglet.embedding_from_feature(model, log["feature"], log["scale"], log["zero_point"])
```

`log["scale"]` and `log["zero_point"]` convert the stored 8-bit numbers back to the model's scale.
Pass both values as shown.

For the same input, the rebuilt embedding is close to the one Kinglet XS gives on a computer.
Cosine similarity measures how closely two embeddings point in the same direction. A perfect match in direction scores 1.
Across 512 windows, the mean was 0.990 and the lowest was 0.958.
The board also uses its own microphone and sample rate.
Another device can give different numbers for the same scene.

To search for sounds similar to the first window, compare its embedding with the other rows of `emb`.
Each row has unit length. Its values squared and added together give 1.
For these rows, the dot product (`@`) gives the cosine similarity.
These lines print the window numbers of the three closest matches, closest first.

```python
similarity = emb[1:] @ emb[0]
matches = np.argsort(-similarity)[:3] + 1
print(log["window"][matches])
```

[Choose the kit for your region](board-kit.md#region-kits). Use the name table from the kit that wrote the card.
The firmware (the boards' programs) and build notes are in [`paper/mcu`](https://github.com/0kam/kinglet/tree/main/paper/mcu).

**Next:** [Searching with embeddings](embeddings.md)
