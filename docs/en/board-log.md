# Reading a board's card

Kinglet XS also runs on a microcontroller board, the Grove Vision AI Module V2.
A ready-made kit turns the board into a bench device you can try.
It classifies every 5.12-second window and writes the result to a microSD card.
This page shows how to read that card on a computer.

The kit and its guide are on the
[releases page](https://github.com/0kam/kinglet/releases) ("Board kit").
Use the [kit's web page](https://0kam.github.io/kinglet/board/) to set the board's clock and view results over Bluetooth.
The firmware and its build notes are in
[`paper/mcu`](https://github.com/0kam/kinglet/tree/main/paper/mcu) of the repository.

The kit is for trying things out on a desk.
It is not a field instrument: it has no housing, and long runs were not tested.

## What is on the card

Each time the board is powered it makes a new folder: `KL0000`, `KL0001`, and so on.

| file | what it holds |
|---|---|
| `A0000.WAV` | the sound the board heard, about 31,250 Hz, one channel |
| `D0000.CSV` | one row per species found with probability 0.1 or more |
| `F0000.BIN` | one record per window: the stored features and the time |

Long runs continue in `A0001.WAV`, `D0001.CSV`, `F0001.BIN`, and so on.

You can open `D0000.CSV` in a spreadsheet.
The column `code` holds eBird species codes.
The column `unix_ms` is the time in milliseconds since 1970 (UTC).
It is 0 for windows before the clock was set.

## Read a folder in Python

```bash
pip install "kinglet-bio[mcu]"
```

```python
import kinglet
from kinglet import boardlog

log = boardlog.read("/media/card/KL0000")   # on Windows for example "E:/KL0000"
log["window"]    # window numbers, counted through the whole folder
log["first_xfer"] # where each window starts, in audio transfers; a step over 25 means sound that was not stored
log["time"]      # start time of each window (UTC), or None if the card holds no time at all
log["unix_ms"]   # the clock reading stored with each window, 0 where there is none
log["skipped"]   # counts of what could not be read: bad records, cut-off bytes, empty files
```

The board has no clock of its own.
The times are only as good as the clock that was set from the kit's web page.

## Embeddings from the card

The board stores 1,280 features per window as 8-bit numbers.
`embedding_from_feature` turns them into the 1,536-number embedding.
It is close to the embedding Kinglet XS gives on a computer for the same input, but not equal.
In a test of 512 windows the mean cosine similarity was 0.990 (lowest 0.958).
The board also hears the sound through its own microphone, at its own sample rate.
So do not expect the numbers of another device's recording of the same scene.

```python
model = kinglet.fetch("kinglet-xs-v0.4.0.power.onnx")   # downloaded on first use
emb = kinglet.embedding_from_feature(model, log["feature"], log["scale"], log["zero_point"])
```

`log["scale"]` and `log["zero_point"]` turn the stored 8-bit numbers back into ordinary numbers.
Pass them on as shown.
You can use `emb` as in [Searching with embeddings](embeddings.md).

## The audio

```python
rate, audio = boardlog.read_wav("/media/card/KL0000/A0000.WAV")
```

Use `read_wav` and not an audio player for the last file of a folder.
The board saves after every window, so that file was never closed and its header says it is empty.
`read_wav` takes the length from the file size.

For row `i`, `log["chunk"][i]` gives the WAV file number (for example, 2 means `A0002.WAV`).
Set `slot = log["slot"][i]` and `n = log["header"]["window_samples"]`.
The window is `audio[slot * n : (slot + 1) * n]` in that WAV.
Slots start at zero in each file and count damaged records too, so the audio stays aligned when the reader skips a record.
