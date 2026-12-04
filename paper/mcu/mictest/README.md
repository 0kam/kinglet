# mcumic_v1: board microphone vs Song Meter Micro 2 (desk test)

Pre-registered test `mcumic_v1` (2026-12-04, with its amendment A1-A6 of the same day). A Bluetooth speaker
plays one playlist; the board and a Song Meter Micro 2 record it side by side. `make_playlist.py` builds the
playlist (52.4 min; block A = the 300 registered WABAD windows, block B = 200 windows of species in the
board's list; each window peak-normalised to -3 dBFS), `analyse_mictest.py` computes the readouts and bug
checks, `selftest_mictest.py` tests it on two simulated devices. Files live in `DISTILL_ROOT/mcumic_v1/`.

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
2. Song Meter Micro 2: sample rate 32 kHz, default gain (the device has no high-pass filter setting),
   continuous recording (no duty cycle),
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
   The board's microphone clips on loud sound (talking next to it reached full scale). So check the level
   once before the real run: power the board, play the first 2:20 (chirps, silence, noise, tone), unplug it
   and read the card. Lower the volume and repeat until the clipped share is 0 and the peak is below -6 dBFS:
   `python -c "import sys, numpy as np; from kinglet import boardlog; a = boardlog.read_wav(sys.argv[1])[1].astype(int); print('peak dBFS %.1f, clipped share %.2g' % (20 * np.log10(abs(a).max() / 32768), (abs(a) >= 32767).mean()))" /path/KLnnnn/A0000.WAV`
3. Start the Song Meter recording. Power the board (USB power bank or charger) and wait 30 s.
4. Play `playlist.wav` from the start to the end (52.4 min) without touching anything.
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
Writes `results/mcumic_v1.json`: readouts (a)-(e), bug checks (1)-(4), the Song Meter continuity check and
the gate wording. Bug check (1) is the mcuboard_v1 bound (A1): board vs host int8 on the board's stored audio,
top-class agreement >= 0.98 and mean restored-embedding cosine >= 0.98; the within-1-LSB share is reported,
not gated. Readout (b) uses the windows of A and B whose species is in the board's list (no wording class
below 100). The relative response is referenced to the 1 kHz band (A3); tone and floor are taken in the 1-kHz
third-octave band (A4). Several Song Meter files are joined in name order; bug check (3) cannot see a gap
inside the recording, so their continuity is checked from header sample counts and start times (file name
`..._YYYYMMDD_HHMMSS` or GUANO `Timestamp`), A6. Exit status 1 names any failed check; then the readouts are
not to be read.

Self-tests: `python mcu/mictest/selftest_mictest.py` (registered playlist, a few minutes; `selftest/selftest.json`)
and `python -m unittest tests.test_mictest`. Playlist: `python mcu/mictest/make_playlist.py` (seed 0).
