# mcumic_v1: board microphone vs Song Meter Micro 2 (desk test)

Pre-registered test `mcumic_v1` (2026-12-04). A Bluetooth speaker plays one playlist; the board and a Song
Meter Micro 2 record it side by side. `make_playlist.py` builds the playlist (32.4 min), `analyse_mictest.py` computes the
registered readouts and bug checks, `selftest_mictest.py` runs the analysis on two simulated devices
(`tests/test_mictest.py` is its fast offline version). Files live in `DISTILL_ROOT/mcumic_v1/`.

**How the board's audio is handled.** The PDM microphone runs at the rate measured at boot (31,250 Hz on
our board; `rate_hz` in the log header). The firmware feeds 25 DMA transfers of 6,400 samples = 160,000
consecutive samples (5.12 s) to the 32-kHz model as if they were 5 s, and stores those same int16 samples in
`Acccc.WAV` (one file per chunk of 720 windows, at `rate_hz`), next to the int8 feature in `Fcccc.BIN`
(`bird_pdm.c`, `bird_sdlog.c`, BUILD.md section 9). The analysis re-cuts every played 5-s window plus 0.12 s
of the following gap from each recording: 160,000 board samples as they are; the Song Meter and the playlist
resampled to `rate_hz`. The board's stored features are used only for bug check (1).

## Before the day
1. Board: flash the `mcu-sdlog` firmware built with `BIRD_SD_AUDIO=1` (BUILD.md section 9). Card: FAT32 or
   exFAT, at least 1 GB free. Put `START.TXT` at the card root; its first line is the time you will power the
   board, e.g. `2026-12-10T10:00:00+09:00` (only labels the log; the analysis does not need it).
2. Song Meter Micro 2 (settings not checked against the device): sample rate 32 kHz (if not offered, the
   next higher one, e.g. 48 kHz), default gain, no high-pass filter, continuous recording (no duty cycle),
   longest file length so the session is one file. Fresh batteries, empty card, clock set.
3. Copy `playlist.wav` to the phone or laptop that drives the speaker. Turn off notifications, equaliser,
   "sound enhancement", volume levelling and crossfade. Charge the speaker.

## On the day
1. Quiet room; nobody talks or moves during the run. Speaker on a table, both recorders on the same table
   1 m from it, side by side (about 10 cm apart), microphones at the same height, facing the speaker, nothing
   in between. Note the room, speaker model and distances.
2. Speaker level: play the pink noise (1:07 to 2:07 of the playlist) and set the volume clearly loud but
   comfortable (about 70 dB(A) at the recorders if a meter is at hand). Then stop, rewind and do not change
   the volume again.
3. Start the Song Meter recording. Power the board (USB power bank or charger) and wait 30 s.
4. Play `playlist.wav` from the start to the end (32.4 min) without touching anything.
5. Wait 10 s after the last chirps, stop the Song Meter, then unplug the board.

## Copy back
- From the board's card: the whole session directory `KLnnnn/` (the highest number; `Fcccc.BIN`,
  `Dcccc.CSV`, `Acccc.WAV`) and `START.OLD`.
- From the Song Meter: every WAV file of the session.
- A note: date, room, speaker, distances, volume setting, anything unusual (noises, reboots).

## Analysis (run from `paper/`)
```
python mcu/mictest/analyse_mictest.py --board /path/KL0003 --songmeter /path/SMM*.wav
```
Writes `results/mcumic_v1.json` (readouts (a)-(e), bug checks (1)-(4), gate wording). It exits with
status 1 and names the failed check if any bug check fails; then the readouts are not to be read.
Several Song Meter files are joined in name order and assumed contiguous.

Self-tests: `python mcu/mictest/selftest_mictest.py` (registered playlist, about 1 min; writes
`DISTILL_ROOT/mcumic_v1/selftest/selftest.json`) and `python -m unittest tests.test_mictest` (repository root).
Rebuild the playlist with `python mcu/mictest/make_playlist.py` (deterministic, seed 0).
