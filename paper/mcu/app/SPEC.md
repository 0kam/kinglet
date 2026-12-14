# Board page: specification

The page in this folder is the one screen a person uses with the board of `paper/mcu` (a Grove Vision AI V2
running Kinglet XS, with a XIAO nRF52840 in its socket). Its job, in order of importance:

1. **Set the board's clock** from the phone or computer.
2. **Show that the board is working**: it has the time, windows arrive, and the card is being written.
3. **Live view**: show what the board hears, window by window.

The board classifies and writes to its card from power-on, with or without the page. The page starts nothing and
stops nothing; after step 2 it can be closed.

## Constraints

- Static files only, served as they are: `index.html`, `app.mjs`, `parse.mjs` (pure functions, no DOM),
  `parse.test.mjs`, `names.json`, `make_names.py`. No build step, no framework, no dependency, no request to any
  other host (no fonts, no analytics). Works from `https://` and `http://localhost`.
- Web Bluetooth (Chrome, Edge). In a browser without it the page says so at load, on the set-up view, and the
  connect button is disabled; the demo still works. The message names what works: Chrome or Edge on a computer
  or an Android phone, and no browser on an iPhone or iPad.
- The wire format is fixed by the firmware (`../BUILD.md` section 10): Nordic UART Service UUIDs, device name
  prefix `Kinglet`, notifications in pieces of at most 20 bytes, lines ending in `\n`:
  - `W,<window>,<unix ms or 0>,<code>:<probability x 1000>,...` (five slots, padded with `other:0` if the model has fewer outputs)
  - `S,<session or -1>,<audio 0|1>` (card state after that window)
  - written by the page: `T<unix ms>\n`
  Unknown or malformed lines are ignored without an error. A line longer than 512 characters without its end is
  dropped (the XIAO sends at most 160).
- Phone first: usable at 360 px width without horizontal scrolling; touch targets at least 44 px high; light and
  dark by `prefers-color-scheme`.
- Accessibility: real `<button>`, `<select>`, `<label>`; the status message is an `aria-live="polite"` region;
  state is never shown by colour alone (text says it); visible focus.
- Stored in the browser (`localStorage`, every access in try/catch, the page works without it): the two language
  choices only.

## Languages

- **Page language**: English or Japanese, one `<select>` in the header, on every view. Default: English, whatever
  the browser's language (owner's decision, 2026-12-11); a saved choice wins. All visible text, including status and error messages,
  comes from one table in `app.mjs` with the two languages side by side; `<html lang>` follows the choice.
- **Species names** (live view): Japanese, English or scientific, its own `<select>`. Default: the page
  language. The chosen name is shown large, the other two small beside it. A species without the chosen name
  falls back to English, then scientific, then the code. Changing it relabels the windows already listed.

`make_names.py` builds `names.json` from the Japan table and any additional regional CSVs.
Japan keeps its eBird codes. GBIF kits use short Kinglet IDs and the scientific names
from the [eBird Observation Dataset via GBIF](https://doi.org/10.15468/aomfnb).
With `--gbif`, the generator looks up each scientific name in `names_en.csv.gz`
and `kinglet-names-v1.csv.gz`. A missing common name is an empty string.
The shared page covers all regions. Each regional ZIP carries just its own table.
The regional common names include selections from [BirdNET+ Taxonomy v0.5-Nov2026](https://birdnet.cornell.edu/taxonomy)
and [IOC World Bird List v15.2](https://doi.org/10.14344/IOC.ML.15.2). The regional adaptations are
shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Views

Two views in one page, chosen by the URL fragment: `#setup` (default, also for any other fragment) and `#live`.
A two-item navigation at the top shows which is current (`aria-current="page"`). The connection and everything
received stay as they are when the view changes.

### Set-up view

- One main button: **Connect and set the clock**. It opens the browser's device chooser (filter: name prefix
  `Kinglet`), connects, subscribes to notifications, then writes the time (`Date.now()` taken immediately before
  the write).
- While connected the main button reads **Set the clock again** (writes the time again, no new chooser) and a
  second button **Disconnect** is shown.
- A message line under the buttons: connecting, connected, disconnected, or the failure with its reason.
  The browser reports a cancelled chooser and "no Bluetooth on this device" in the same way, so both give one
  neutral message: no board was chosen, and Bluetooth must be on.
- Three status rows. Each has a state: *waiting* (neutral), *ok*, or *problem*; the state is given by a text
  mark before the value (for example "OK" / "!") as well as by colour.

  | Row | waiting | ok | problem |
  |---|---|---|---|
  | Clock | "not set from this page" | "set at HH:MM:SS (this device's time)" | write failed: the reason; or this device's own clock is before 2020-09-13 (the XIAO ignores such a time): "this device's clock is wrong", nothing is written |
  | Board | "no window received yet" | "window N, board time <date and time>" | see below |
  | Card | "unknown" | "writing to KLnnnn: audio, embeddings, detections" (without "audio, " when the flag is 0) | "not writing: no card, or a card error" |

- Board row, problems (checked whenever a `W` line arrives and once a second while connected):
  - connected for more than 12 s and no `W` line in the last 12 s: "no window for N s: is the board powered and
    the XIAO seated?" (windows come every 5.12 s);
  - a `W` line whose time is 0 received more than 12 s after the clock was written: "window N, but the board has
    no time: set the clock again";
  - a `W` line whose time differs from this device's time at arrival by more than 10 s: "window N, board time
    <date and time>: differs from this device by N s; set the clock again".
- The two 12-s limits are measured with a clock that does not jump when the device's time is changed
  (`performance.now()`); only the 10-s comparison uses the device's time of day.
- After a disconnect the three rows keep their last values, marked as last known ("... (before disconnecting)"),
  and the Board row's once-a-second check stops.
- One sentence stays visible under the rows: the board records from power-on, and this page can be closed.

### Live view

- A list of windows, newest first, at most 200 kept. Each entry: the window's date and time (or "clock not
  set") and its number; then one row per class with probability at or above 0.1, except the class `other`: the
  name (see Languages) and the probability with two decimals. An entry without such a class says "nothing at
  0.1 or above".
- Above the list: the species-name `<select>`, and one line with the connection state and a link to the set-up
  view when not connected.
- **Demo without a board**: a button that feeds made-up `W` and `S` lines through the same code path, cut into
  20-byte pieces, one window every 5.12 s; pressing it again stops it. While the demo runs, a visible note says
  the results are made up. The demo is switched off when a board connects.

## Behaviour that must hold

- Pressing connect twice, or reconnecting after a disconnect, never lists a window twice.
- A line split across notifications at any byte, including inside a multi-byte character, is read correctly
  (one streaming `TextDecoder` per connection, made by a function in `parse.mjs` that takes the bytes, so that
  the test runs the decoder the page uses).
- Nothing received is ever inserted as HTML (`textContent` only).
- The page never reloads itself and never reconnects by itself.

## Checks

`node parse.test.mjs` exits 0 and prints `ok`. Every function in `parse.mjs` has at least one case there,
including: lines split at every possible position; malformed `W` and `S` lines; the three Board-row problems and
the ok case as a pure function of (now, connected since, clock written at, last window); name fallback.

## Known limits

A failure reason that comes from the browser stays in the browser's language. A `W` line that names one
species twice is shown as sent. The firmware sends each species once and the page hides all `other` slots.

## Out of scope

Starting, stopping or scheduling the board; changing thresholds, gain or any other setting of the board;
reading files from the card; battery or power display; pairing or passwords; more than one board at a time;
installing as an app or working offline.
