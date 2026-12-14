# Microcontroller build: Kinglet XS on the Grove Vision AI V2

This folder holds everything behind section 3.7, Fig. 4 and Table S6 / Appendix S5: the int8 export of
Kinglet XS, the Vela compilation for the Ethos-U55, the firmware (a scenario app of the vendor SDK), the board
agreement test and the power measurement. Paths in capitals (`DISTILL_ROOT`, `DATA_ROOT`, `RELEASE_ASSETS`) are
the locations set by environment variables or in `paper/config.yaml` (see `paper/common/config.py`).
The default Japan deployment folder is `DISTILL_ROOT/xs_pub_deploy/`.

Facts marked **[log]** were checked against the scripts and logs of the run (conversion log, Vela log and
summary, flashing log, UART log of the board, power logs); facts marked **[not verified]** come from the vendor
documentation or were not recorded in a log.

| File | Role |
|---|---|
| `export_int8.py` | compact output layer, deploy graph, calibration / parity windows, int8 TFLite conversion |
| `build_region.py` | regional model, generated assets, signed audio-logging firmware and host checks (section 5.1) |
| `gen_mel_assets.py` | firmware constants `firmware/bird_pdm/mel_assets.{h,c}` (mel filterbank, normalisation, input quantisation, class codes, golden reference) |
| `firmware/bird_pdm/` | the scenario app (16 files; the microSD log is section 9, the link to a XIAO section 10) |
| `xiao/` | firmware for a XIAO nRF52840 in the board's socket: clock and Bluetooth (section 10) |
| `app/` | web page that sets the clock and lists the results over Bluetooth (see section 10 and `app/SPEC.md`). The docs workflow publishes it from `paper/mcu/app` at https://0kam.github.io/kinglet/board/ |
| `kit/` | the ready-made kit: `README.md` (a guide for someone who only wants to flash and try), `flash_board.py`, `make_bundle.py` (assembles the kit folder and zip from the built images), `NOTICE` |
| `firmware/sdk.patch` | the two changes to the SDK itself (`app/main.c`, `makefile`) |
| `board_pcm_test.py` | board vs host on 512 WABAD windows sent over the UART (mcuboard_v1) |
| `mcurate.py` | host emulation of the board's 31,250 Hz capture (mcurate_v1b) |
| `measure_power.py` | power trace with a Nordic Power Profiler Kit II |

## 1. Environments

| Environment | Used for | Versions |
|---|---|---|
| main | `export_int8.py --stage pack/prep`, `gen_mel_assets.py`, `board_pcm_test.py prep/analyze`, `mcurate.py` | Python 3.12, PyTorch / torchaudio, timm, TensorFlow (for `tf.lite.Interpreter`), the `kinglet` package of this archive. **[not verified]** exact versions at run time; the environment as inspected afterwards had torch 2.10.0, torchaudio 2.10.0, timm 1.0.30, numpy 2.4.2, tensorflow 2.20.0 |
| converter | `export_int8.py --stage convert`, Vela | Python 3.12.3, torch 2.9.1+cpu, torchvision 0.24.1+cpu, torchao 0.14.1, litert-torch 0.8.0 (requires torch < 2.10), ai-edge-litert 2.1.2, ai-edge-tensorflow 2.21.0.dev20251110, timm 1.0.31, ethos-u-vela 5.2.0. torch 2.9.1 / torchao 0.14.1 are confirmed by the conversion log **[log]**; the other versions are those found in the environment afterwards **[not verified]** |
| board | flashing, `board_pcm_test.py run/log`, `measure_power.py` | pyserial 3.5, xmodem 0.4.7 (the SDK's `xmodem/requirements.txt`), ppk2-api 0.9.2, numpy |
| firmware | building the image | Arm GNU Toolchain 13.2.Rel1 (`arm-none-eabi`); the board reports "ARM GNU, 13.2.1 20231009" at boot **[log]**; GNU make |

## 2. Int8 model

The checkpoint is Kinglet XS (`DISTILL_ROOT/g2xcl_v1/mobilenetv4_conv_small_full/best.pt`). Its focal-only output
layer bundle `headpack_focal.npz` lies next to it (`evaluate/species_lists/export_headpack.py --focal-only`).

```bash
python mcu/export_int8.py --stage pack      # pack_jp_focal.npz: 317 species + ridge "other" row, no sound groups
python mcu/export_int8.py --stage prep --make-parity   # deploy state, historical calibration and WABAD reference
<converter env>/bin/python mcu/export_int8.py --stage convert --parity "$DISTILL_ROOT/xs_pub_deploy/parity.npz"
```

- The species without a Perch 2.0 class (bias -1e9) is clamped to a finite logit below the observed floor before
  quantisation (one row in the deployed layer: W = 0, b = -33.5 in `deploy_state.pt` **[log]**).
- Conversion result **[log]**: 3.33 MB TFLite; outputs = probabilities (1 x 318, float32, after an on-CPU
  dequantize + softmax) and the embedding feature (1 x 1280, int8, scale 0.0027061118744313717, zero point -128);
  input int8 (1, 1, 128, 501), scale 0.023585379123687744, zero point -33.
  Parity on the 2,048 WABAD windows: top-1 agreement 0.9946, window detection (p > 0.1) disagreement 0.0083.
- `--stage pack` reproduces the deployed `pack_jp_focal.npz` bit for bit (checked).

### Calibration and recording credits

The shipped Japan model used 512 windows from the validation split. The [deployed window list](calib_deployed_windows.csv)
gives their original order, recording IDs, source URLs and five-second start offsets. Use the source archive member
where given. Follow the recording-specific terms in that list when obtaining a recording. Thirteen BirdSet XCL
windows have an empty recordist field in the available manifests. The deployed window file is kept out of the
reader inputs. To reconstruct its mels from the aligned training parts, run the original `--stage prep` **without**
`--calib` or `--calib-licences` into a separate output directory containing the Japan pack. To verify every selected
row and regenerate the CSV, run this from the repository root:

```bash
python paper/mcu/calibration.py --ckpt "$DISTILL_ROOT/g2xcl_v1/mobilenetv4_conv_small_full/best.pt" \
    --calib "$DISTILL_ROOT/xs_pub_deploy/calib.npz" --csv calib_deployed_windows.csv
```

The licence-filtered prep needs `DISTILL_ROOT` for the aligned teacher indices and mel arrays,
`DATA_ROOT` for the three validation manifests, `AUDIO_ROOT` for the Japanese per-recording metadata,
and `DOWNLOADS` for the BirdSet XCM/XCL metadata. The paper's data preparation and training layout
is described in [paper/README.md](../README.md). On the same pack/prep commands, add
`--calib-licences cc0,cc-by` to **prep** to request 512 distinct, attributed validation rows. It first
tries eight parts with 64 rows each, then spreads the selection over more parts. It stops if the
entire eligible pool is too small. The available manifests yielded only 384 windows (220 CC BY 4.0,
164 CC0 1.0) from 115 recordings across 57 parts. The largest part had 30. To reproduce the smaller
candidate explicitly, pass `--calib-licences cc0,cc-by --calib-count 384`. This selects every eligible row
once in part/row order and writes `calib.npz` and `calib_ATTRIBUTION.csv` together.

Both calibrations were compared on the same 2,048 WABAD windows with 16 converter threads. Japan used
the deployed clamp (`-33.50804901123047`) in both runs. Germany's usual calibration-dependent clamp
changed from `-31.719532012939453` to `-30.70675277709961`. Top-1 includes `other`. The fire tests use
species probabilities strictly above 0.1 and exclude `other`.

| Build report field | Japan, original 512 | Japan, CC 384 | Germany, original 512 | Germany, CC 384 |
|---|---:|---:|---:|---:|
| `tflite_mb` | 3.33 | 3.33 | 3.70 | 3.70 |
| `n_parity_windows` | 2,048 | 2,048 | 2,048 | 2,048 |
| `top1_agreement` | 0.9946 | 0.9961 | 0.9780 | 0.9746 |
| `mean_abs_dprob` | 0.000052 | 0.000054 | 0.000075 | 0.000078 |
| `max_abs_dprob` | 0.2129 | 0.1583 | 0.1801 | 0.1968 |
| `fire_flag_disagree` | 0.000031 | 0.000028 | 0.000064 | 0.000066 |
| `window_fire_disagree` | 0.0083 | 0.0078 | 0.0210 | 0.0210 |
| Vela SRAM (bytes) | 653,120 | 653,120 | 653,120 | 653,120 |
| Vela model (bytes) | 2,799,984 | 2,799,984 | 3,114,448 | 3,114,448 |

Comparing the two int8 models directly, Japan agreed on top-1 in 2,041/2,048 windows. It changed
24/649,216 species flags and the any-species decision in 21/2,048 windows. Germany agreed on top-1
in 2,003/2,048 windows, changed 91/1,224,704 species flags and changed the any-species decision in
46/2,048 windows. Relative to fp32, the smaller calibration gained three top-1 matches in Japan and
lost seven in Germany. It did not match or improve all parity measures in both regions. These are
host comparisons of quantization fidelity. Field accuracy and board operation of the candidate remain untested.

## 3. Vela (Ethos-U55-64)

```bash
<converter env>/bin/vela --accelerator-config ethos-u55-64 --output-dir DISTILL_ROOT/xs_pub_deploy \
    DISTILL_ROOT/xs_pub_deploy/kinglet-xs_pub-jp-int8.tflite > DISTILL_ROOT/xs_pub_deploy/xs_pub_vela.log
```

Writes `kinglet-xs_pub-jp-int8_vela.tflite` and `kinglet-xs_pub-jp-int8_summary_Ethos_U55_High_End_Embedded.csv`.
**[log]** accelerator Ethos_U55_64, Vela's default configuration file (system configuration
Ethos_U55_High_End_Embedded, memory mode Shared_Sram), 48 NPU and 38 CPU operators, 637.81 KiB SRAM,
2,699.42 KiB off-chip flash, 230,358,784 MACs per inference. **[not verified]** the exact command line (only the
accelerator and the default configuration are recorded in the log and summary).

## 4. Firmware assets

```bash
python mcu/gen_mel_assets.py --write-golden   # golden_{probs,emb}_int8.npy, then firmware/bird_pdm/mel_assets.{h,c}
```

The golden window is LCG noise that the firmware regenerates at boot (`bird_golden_fill` in `bird_pdm.c`); its
reference is the host int8 TFLite output. With the defaults (deployed XS model, input scale / zero point of §2)
the script regenerates the committed `mel_assets.h` / `mel_assets.c` and the deployed golden files byte for byte
(checked).

## 5. Building, signing and flashing the firmware

SDK: Himax `Seeed_Grove_Vision_AI_Module_V2` (github.com/HimaxWiseEyePlus/Seeed_Grove_Vision_AI_Module_V2) at
commit `d3265e20d75fe20faccbf185d24454ad08b2fda8`.

```bash
git clone https://github.com/HimaxWiseEyePlus/Seeed_Grove_Vision_AI_Module_V2 sdk
cd sdk && git checkout d3265e20d75fe20faccbf185d24454ad08b2fda8
git apply <paper>/mcu/firmware/sdk.patch                 # BIRD_PDM main(), APP_TYPE = bird_pdm, bounded SPI wait
cp -r <paper>/mcu/firmware/bird_pdm EPII_CM55M_APP_S/app/scenario_app/bird_pdm
mkdir -p model_zoo/bird_pdm && cp DISTILL_ROOT/xs_pub_deploy/kinglet-xs_pub-jp-int8_vela.tflite model_zoo/bird_pdm/

cd EPII_CM55M_APP_S && make clean && make                # production image (logs to a microSD card if present)
#                      make clean && make BIRD_PCM_TEST=1  # test image for board_pcm_test.py (section 6)
#                      make clean && make BIRD_SD_AUDIO=1  # also stores the raw audio on the card (section 9)
#                      make clean && make BIRD_IDLE_WFI=1  # sleeps between audio transfers (experimental; not the measured image)
#                      make clean && make BIRD_POWER_STAIRS=1  # measurement image for the power breakdown, not for use

cd ../we2_image_gen_local                                 # secure-boot image (signing)
cp ../EPII_CM55M_APP_S/obj_epii_evb_icv30_bdv10/gnu_epii_evb_WLCSP65/EPII_CM55M_gnu_epii_evb_WLCSP65_s.elf input_case1_secboot/
./we2_local_image_gen project_case1_blp_wlcsp.json       # -> output_case1_sec_wlcsp/output.img

cd ..
python xmodem/xmodem_send.py --port=<board serial port> --baudrate=921600 --protocol=xmodem \
    --file=we2_image_gen_local/output_case1_sec_wlcsp/output.img \
    --model="model_zoo/bird_pdm/kinglet-xs_pub-jp-int8_vela.tflite 0xB7B000 0x00000"
# press the board's reset button when asked; after "Firmware upgrade completed" press reset again
# (on the Linux host used here, opening the serial port reset the board, so no button press was needed)
```

- **[log]** The flashing log shows the image `we2_image_gen_local/output_case1_sec_wlcsp/output.img` and the model
  `model_zoo/bird_pdm/kinglet-xs_pub-jp-int8_vela.tflite` being sent by `xmodem_send.py`; the model flash address
  0xB7B000 (read by the CPU at 0x3AB7B000 through the XIP window) is `BIRD_FLASH_ADDR` in `common_config.h`; the
  ELF name matches the build output of both images. **[not verified]** the `make` and `we2_local_image_gen`
  command lines (they follow the SDK README; the build itself was not logged).
- The SDK patch was produced from the local SDK clone, restricted to `app/main.c` and `makefile` and ignoring
  line-ending changes; it applies with `git apply` (or `patch -p1 --binary`) to the SDK commit above (checked).
  A third change, added with the microSD log (section 9), bounds the SPI wait in the card driver
  `middleware/fatfs/port/mmc_spi/mmc_we2_spi.c`; the combined patch applies to the SDK commit (checked).
  Other files that differed in the local clone (prebuilt libraries, secure-boot files) were not inspected
  **[not verified]** whether they matter for the build.
- Boot log of the production image (`fw_xs_pub_uart.log`) **[log]**: PDM rate measured 31,250 Hz (FREQ_16K + OSR 6;
  see `bird_pdm.c`), tensor arena 1,146,880 bytes of which 657,876 used, golden check PASS (host top-1 other 0.785,
  device 0.804, max |dp| 0.019), log-mel 108 ms and NPU + CPU 365 ms per window at 400 MHz, a new window every
  5.12 s (25 DMA transfers of 6,400 samples), no overruns.

### 5.1. Another species list

From the repository root, run this with the main Python of section 1. Put `kinglet-xs_pub.pt`,
`headpack_focal.npz` (both Apache-2.0) and `calib.npz` (CC BY 4.0, with `calib_ATTRIBUTION.csv`)
together in the directory passed to `--inputs`. The optional fourth input, `parity.npz`, is made locally
from [WABAD v3](https://zenodo.org/records/17293588). With this file the build compares the int8 scores
on its 2,048 mel windows against fresh fp32 scores for the regional list. With three inputs the build
prints a message and records `"parity": null` in `report.json`. See the
[regional build guide](../../docs/en/board-region.md#optional-score-comparison-with-wabad) for the full recipe,
including how to prepare the WABAD manifest from the site archives. The lower-level export stages also
accept the historical paper layout under `DISTILL_ROOT`.
Put Arm GNU 13.2.Rel1 on `PATH`. Use a **disposable, writable copy** of the patched SDK of section 5. The build
replaces its `bird_pdm` scenario, runs a clean `BIRD_SD_AUDIO=1` kit build, and runs its case-1 signer.
Create the converter once on x86-64 Linux with `uv venv --python 3.12 convert_env` and
`uv pip sync --python convert_env/bin/python paper/mcu/requirements-convert.txt`.

```bash
python paper/mcu/build_region.py --species ebird_GB.csv --name gb --sdk /path/to/sdk-copy \
    --converter-python /path/to/convert_env/bin/python --inputs /path/to/inputs_v1 --out /path/to/builds/gb
```

The CSV needs unique `ebird_code` values and a `scientific_name` column. Rows without a vocabulary match
remain in the model with a clamped logit. To reproduce the deployed Japan model on the build host, use the original calibration
(`--calib "$DISTILL_ROOT/xs_pub_deploy/calib.npz"`), omit `--species` and use
`--name jp --dead-logit -33.50804901123047` with `OMP_NUM_THREADS=16 MKL_NUM_THREADS=16`.
This preserves the paper's pinned vocabulary rows, archive format, measured dead-row bias and CPU
calibration threading. For a new region the build measures its clamp from the calibration windows.
The output contains the signed `output.img`, the
`*_vela.tflite` model for address `0xB7B000`, the Vela CSV, generated C assets, a per-row `species.csv`,
the comparison when requested, and `report.json`. The build checks the model against the space below the SDK's boot-indicator
sector at `0xFFF000` (4,734,976 bytes available). For the arena check and reported margin, it adds an estimated
TFLite Micro overhead of `4756 + 9 * (classes - 318)` bytes to Vela SRAM. The 318-class Japan build used
4,756 bytes above Vela SRAM. The 9 bytes per class account for int8 logits, dequantized float logits and
float softmax output. Actual arena usage and the boot-time golden check require hardware.

### Packaging regional samples

The samples outside Japan use [EOD via GBIF](https://doi.org/10.15468/aomfnb) through 2025.
Use the sample's `species.csv` to repeat the build. The `ebird_code` column holds a Kinglet ID
in these lists. It is `k` plus the first ten hexadecimal digits of the SHA-256 digest of the
UTF-8 scientific name. Keep the spelling and ID together.

The [regional kits](https://github.com/0kam/kinglet/releases/tag/board-regions-v1) use
the 78 reviewed name matches in `kinglet/taxonomy-synonyms.csv`. The build first looks up
an exact scientific name. For a renamed species, `class_name` gives the model label.
To regenerate the table, run `python names/build_taxonomy_synonyms.py SRC OUTPUT.csv`
from the repository root. `SRC` is the source folder used by `names/build_names.py`.
The script uses the pinned BirdNET+ taxonomy and Kinglet v0.4.0 reliability table.
See the repository's `NOTICE` for data credits.

To package a sample, add `--region NAME --species-csv OUT/species.csv --list-source gbif`
to the command in `kit/make_bundle.py`. This selects the notice for the December 2026 GBIF
snapshot and copies just that region's display names from `app/names.json`.

The shared display table ships in the repository. To rebuild it from public files, unpack all
38 regional ZIPs in `kits/` and put the [names-v1](https://github.com/0kam/kinglet/releases/tag/names-v1)
file at `names-data/out/kinglet-names-v1.csv.gz`. Run the following from the repository root.
It preserves the Japanese names from the checked-in table and writes the result to a separate file.
The original `paper/data_prep/species/species_list.csv` is a local build input.

```bash
python -X utf8 - <<'PYTHON'
import csv
import json
from pathlib import Path

names = json.loads(Path("paper/mcu/app/names.json").read_text(encoding="utf-8"))
with open("kinglet/species-jp.csv", encoding="utf-8-sig", newline="") as src, \
        open("names-data/japan.csv", "w", encoding="utf-8", newline="") as dst:
    writer = csv.writer(dst)
    writer.writerow(["ebird_species_code", "japanese_name"])
    for row in csv.DictReader(src):
        code = row["ebird_code"]
        writer.writerow([code, names[code]["ja"]])
PYTHON
python -X utf8 paper/mcu/app/make_names.py kinglet/species-jp.csv kinglet/names_en.csv.gz \
    names-data/japan.csv kits/kinglet-board-kit-*/species.csv --gbif --names-dir names-data \
    > names-data/rebuilt.json
```

For your own lists from the eBird API, including edited ones, use `--list-source ebird`.
Use `--list-source custom` for other sources. The ZIP includes the CSV and the Grove image
contains the species codes. Check the source terms before sharing a build.
Omit all three options for the standard Japan kit.

## 6. Board agreement test (mcuboard_v1)

```bash
python mcu/board_pcm_test.py prep                          # main env: 512 windows, host int8 / fp32 references
<board env>/bin/python mcu/board_pcm_test.py run --port <board serial port>   # test image; resumable
python mcu/board_pcm_test.py analyze                       # -> results/mcuboard_v1.json
# after re-flashing the production image:
<board env>/bin/python mcu/board_pcm_test.py log --seconds 75 --port <board serial port> --log fw_prod_uart_after.log
```

For a regional image, pass the same `--deploy /path/to/builds/gb` to `prep`, `run` and `analyze`.
For the board agreement test, prepare the WABAD parity reference in that deployment folder first.
Use `--model FILE` to select its matching uncompiled TFLite explicitly. Regional results go under `mcuboard_v1/` in that folder.

The test image (`make BIRD_PCM_TEST=1`) receives each window as int16 PCM over the console UART (921,600 baud),
checks it with an FNV-1a hash and runs the unchanged log-mel + network. Windows are every 4th of the 2,048 parity
windows of §2, in two arms (`exact32k`: the 5-s window at 32 kHz; `mcu31k`: the window plus 0.12 s of the next one
resampled to 31,250 Hz, as `mcurate.py`). Known limitation: the `[mel]` dump of the first 8 windows is printed
after the inference, when TFLite Micro has reused the input tensor's memory, so `mel_input_diag_first_windows` in
the result is not the network input and is not used in the paper.

## 7. Power measurement

Wiring: Nordic Power Profiler Kit II (PPK2) in source-meter mode powers the board at the 5 V pin of
its header, the XIAO socket (PPK2 VOUT -> 5 V pin, GND -> GND pin); the board's USB-C is unplugged. The Grove
connector's 5 V pin is a separate input with its own step-down converter; the same image reads about 7% lower
there, so numbers from the two feed points are not compared with each other. The production image runs
without a host.

```bash
<board env>/bin/python mcu/measure_power.py --seconds 60 --mv 5000 --out DISTILL_ROOT/xs_pub_deploy/power_xspub_5v_60s_r1.npz
# r2, r3 likewise
```

**[log]** three 60-s runs at 5.000 V, 100.0 kS/s each (no dropped samples): mean 110.3 / 110.4 / 110.4 mW over the
whole trace, steady state over 10 whole windows 110.1 / 110.2 / 110.2 mW (22.02-22.04 mA); one 353-354-ms burst per
window; window period 5.107 / 5.120 / 5.120 s. `figures/build_figure_data.py` reads the three traces.

## 8. Licences of the firmware files

The SDK is distributed under the MIT licence (Copyright (c) 2023 Himax Technologies, Inc.). None of the SDK files
used here carries a per-file licence header (the Arm-licensed files of the SDK's `kws_pdm_record` app, which do,
are not used), so there was no vendor header to keep. Each file now states its origin in its first line:

| File | Origin |
|---|---|
| `bird_pdm.ld`, `bird_pdm.sct`, `drv_user_defined.mk` | copied unchanged from the SDK's `kws_pdm_record` app (MIT, Himax) |
| `bird_pdm.mk` | adapted from `kws_pdm_record.mk` (MIT, Himax) |
| `bird_pdm.c` | new; PDM / DMA set-up follows `kws_pdm_record.c` (MIT, Himax) |
| `bird_sdlog.c` | new; FatFs-over-SPI set-up (pins, chip-select callbacks) follows the SDK's `pdm_record` app (MIT, Himax) |
| `bird_sdlog.h` | new |
| `ffconf.h` | FatFs configuration, copied unchanged from the SDK's `pdm_record` app (FatFs R0.15 by ChaN, FatFs licence in the SDK's `middleware/fatfs/LICENSE.txt`) |
| `cvapp_bird.cpp` | new; Ethos-U55 initialisation follows the SDK's scenario apps (MIT, Himax) |
| `bird_pdm.h`, `cvapp_bird.h`, `common_config.h` | new |
| `mel_assets.h`, `mel_assets.c` | generated by `gen_mel_assets.py` |
| `sdk.patch` | changes to three SDK files: `app/main.c`, `makefile` (MIT, Himax) and `middleware/fatfs/port/mmc_spi/mmc_we2_spi.c` (Himax's port of the FatFs disk I/O skeleton, "(C)ChaN, 2019" and no licence text in the file; FatFs licence in the SDK's `middleware/fatfs/LICENSE.txt`, MIT for the SDK) |

MIT licence text of the SDK, which applies to the SDK-derived parts:

```
MIT License

Copyright (c) 2023 Himax Technologies, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 9. microSD log

The production image writes every window to a microSD card in the board's slot (`bird_sdlog.c`; the record
layout is defined once, in `bird_sdlog.h`). Nothing is selected: each window gets one record, whatever the
network found. `kinglet/boardlog.py` reads the card back on a computer.

**Card.** FAT16, FAT32 or exFAT (`FF_FS_EXFAT 1` in `ffconf.h`), so a card over 32 GB works as sold. Optional: a text file `START.TXT` at the card root whose first line is the wall-clock time
at which capture starts (ISO 8601, e.g. `2026-12-05T06:00:00+09:00`); the board copies that line, unparsed, into
the headers of that session and then renames the file `START.OLD` (replacing an older one), so a session started
by a later, perhaps unintended, reboot has an empty start time instead of a stale one. The offsets of the records
count from the start of capture, which follows boot, flash set-up and PDM set-up; the gap between power-on and
capture start was not measured **[not verified]**; in the boot log of section 5 capture starts about 0.2 s after
the bootloader's first UART line (from the `[rate]` line: 1.445 s - 1.024 s of measurement - one 0.205-s
transfer) **[log]**. The board
has no battery-backed clock: file dates on the card are all 2022-01-01 (`FF_FS_NORTC`), and times come from the
host (or `START.TXT`) plus the window's position in the capture, or from the clock of a XIAO in the board's
socket (section 10), which the board reads once per window and stores with the record.

**Files.** One directory per boot, `KL0000`, `KL0001`, ... (the first unused number = the session id). In it,
chunks of 720 windows (61.4 min) each:

| File | Content |
|---|---|
| `Fcccc.BIN` | 128-byte header, then one 1,304-byte record per window (every window; about 0.9 MB per hour) |
| `Dcccc.CSV` | `window,first_xfer,class,code,prob,unix_ms`: one row per class with p >= 0.1 (the window-detection threshold of section 2; the "other" class is not listed); `unix_ms` as in the record, `0` without a time |
| `Acccc.WAV` | only in the `BIRD_SD_AUDIO=1` build: 16-bit mono audio of the same windows in the same order, at the rate measured at boot (31,250 Hz on the board of section 5) |

Header (little-endian, 128 bytes):

| Offset | Field | Type | Content |
|---|---|---|---|
| 0 | magic | char[4] | `KLGH` |
| 4 | version | uint16 | 2 (version 1, read by `kinglet/boardlog.py` as well, had 1,296-byte records without `unix_ms`) |
| 6 | header_bytes, record_bytes, feature_len | 3 x uint16 | 128, 1304, 1280 |
| 12 | session, chunk | 2 x uint32 | directory and file numbers |
| 20 | feature_scale | float32 | float feature = (q - zero_point) x scale |
| 24 | feature_zero_point | int32 | |
| 28 | rate_hz | uint32 | PDM rate measured at boot |
| 32 | window_samples, xfer_samples | 2 x uint32 | 160,000; 6,400 (samples per DMA transfer) |
| 40 | golden_pass | uint32 | 1 if the boot-time golden check passed |
| 44 | model | char[40] | `BIRD_MODEL_ID` from the build, e.g. `kinglet-xs_pub-jp-int8` |
| 84 | start_time | char[44] | first line of `START.TXT`, or empty |

Record (1,304 bytes):

| Offset | Field | Type | Content |
|---|---|---|---|
| 0 | magic | char[4] | `KLGR` |
| 4 | window | uint32 | window number, as `[win N]` on the UART |
| 8 | unix_ms | uint64 | wall-clock time (Unix, ms) read from the XIAO when the main loop took the window's last transfer from the ring, i.e. at the window's end (later by the time the main loop was behind, see Timing); 0 if no XIAO answered or its clock was not set |
| 16 | first_xfer | uint32 | DMA transfer index of the window's first sample; the window starts first_xfer x xfer_samples / rate_hz s after the capture start. A gap larger than 25 means audio not stored: after an overrun, an arbitrary stretch (the partly filled window and the transfers skipped by the resync, not a whole number of windows); after a failed inference (`cv_bird_run`), exactly that window |
| 20 | feature | int8[1280] | the trunk feature (`kinglet.embedding_from_feature` turns it into the Perch-space embedding) |
| 1300 | crc32 | uint32 | CRC-32 (as `zlib.crc32`) of bytes 0-1299 |

Reading a card:

```python
from kinglet import boardlog, embedding_from_feature
log = boardlog.read("/media/card/KL0000", start="2026-12-05T06:00:00+09:00")  # start optional
emb = embedding_from_feature("kinglet-xs-v0.4.0.power.onnx", log["feature"], log["scale"], log["zero_point"])
# log["window"], log["offset_s"], log["time"] (UTC), log["skipped"] (truncated / bad records, short files)
# without `start`, log["time"] comes from the stored clock readings (log["unix_ms"]) if there are any
rate, audio = boardlog.read_wav("/media/card/KL0000/A0000.WAV")  # audio build only
```

**Robustness.** Every file is synced after every window, so a power cut loses at most the window being written;
the reader drops a truncated last record and any record failing its magic or CRC, and skips (and counts) a .BIN
file shorter than its header, which the board leaves when the card fails or the power goes while a chunk is being
opened. A new chunk starts every 720 windows (UART line `[sd] new chunk KLnnnn/Fcccc.BIN`), and files are opened
with "create new", so nothing is overwritten. Without a card, with an unreadable card, or at the first failed card
operation (including a full card), the board prints an `[sd] ...` line, stops logging until the next reset without
touching the card again (the files stay as last synced), and goes on classifying with the UART output of section
5, unchanged. Without a card the SDK's driver adds its own lines before that (`Put the card SPI/Idle state fail`,
and the R1 decoding of `SD_printR1`, e.g. `Error: MSB = 1`) **[not verified]** which ones appear. A failure while
a chunk is being closed also prints `[sd] close ... failed`. While logging, each window adds one UART line
`[sd N] <ms>`, the time the card took for that window.

**Timing.** The card is written from the main loop after the inference. The PDM capture is not blocked: its DMA
re-arms itself in the interrupt handler, and the SDK's SPI driver moves the card's bytes by interrupt, not by
DMA (the CMSIS `Send` reaches `dw_spi_write_int` in the linked image), so the two do not share a DMA channel.
The ring of 10 transfers (2.05 s) is the budget: after the 0.47-s log-mel + inference the main loop is
2 transfers behind **[log]**, so a card write of more than about 1.4 s makes the next window an overrun, which
the existing check drops and reports (`[overrun]`); stored windows are never torn. The audio build doubles the
ring to 20 transfers (4.1 s) for its 320-KB write per window; its WAV sizes are written only when a chunk closes
(rewriting the header every window would seek back through the whole file), so after a power cut the WAV header
says 0 bytes and `boardlog.read_wav` takes the length from the file size.

Waits for the card are bounded: the SDK driver gives up after 500 ms for the card to become ready, 200 ms for a
read token and about 1 s for initialisation, and `sdk.patch` bounds its wait for the SPI controller to 0.1 s
(unbounded in the SDK; after an SPI receive error it waited for ever and stopped the whole firmware). After that
timeout the driver reads every byte as 0xFF, so card commands fail at once and logging stops. A failing card can
therefore stall the main loop once, for the one failing operation: up to about 2.5 s for a multi-sector write
(ready waits of 0.5 s for two command selects, the write command, the first block and the stop token), which
drops one or two windows through the overrun check; then logging is off (worked out from the driver's
timeouts, not measured). Not covered by these bounds: the
`assert` in the driver's chip-select macros (it cannot fail with the callbacks of `bird_sdlog.c`) and the SPI
controller's interrupt handler in the prebuilt driver library. **[not verified]** all of this on the board, the
actual write time per window on a real card (the `[sd N]` line will show it), the boot delay without a card,
and the extra current drawn by the card (section 7 was measured without a card).

**Sizes** (`-print-memory-usage` of the link; the same SDK copy and toolchain for all three):

| Image | ROM (of 256 KB) | Data (of 256 KB) | SRAM static (of 1,924 KB) | SRAM left after heap (28 KB) and stack (68 KB) | Signed image |
|---|---|---|---|---|---|
| without logging (section 5) | 136,584 B | 193,012 B | 1,617,768 B | 254,104 B | 503,808 B |
| with logging | 155,140 B | 195,708 B | 1,621,620 B | 250,252 B | 528,384 B |
| with logging, `BIRD_SD_AUDIO=1` | 155,940 B | 195,836 B | 1,750,216 B | 121,656 B | 528,384 B |

The tensor arena is unchanged (1,146,880 bytes, of which 657,876 used **[log]**, section 5). The rebuilt image
without logging has the same section sizes as the image of section 5. The `BIRD_PCM_TEST=1` image does not
contain the logging code (the linker drops it, since the PCM test loop never returns).

**Microphone comparison (`BIRD_SD_AUDIO=1`).** For a one-off comparison of the board's microphone with a
reference recorder. `Acccc.WAV` holds the windows in the order of the records in `Fcccc.BIN`; a window dropped
by an overrun is missing from both, and its gap shows in `first_xfer`. About 225 MB per hour of audio. Read it with
`boardlog.read_wav` (correct length even after a power cut).

**[log]** on the board: sessions written by both images were read back with `kinglet.boardlog` (records
consecutive, checksums good, WAV length equal to the windows logged; runs of one minute to 2 h 20 min). Not
verified: a full card, a card pulled while writing, days of running. Not addressed: card wear from syncing the directory entries every 5.12 s (each window with CSV rows rewrites
the entries of both files, up to about 34,000 writes a day to the same logical sector, about 51,000 in the audio
build; the card's own wear levelling is relied on), and FAT repair after a power cut during a sync
(the file system is not journaled; a computer's disk check repairs a lost cluster).

## 10. Clock and Bluetooth: a XIAO nRF52840 in the board's socket

The Grove board has no clock and no radio. A Seeed XIAO nRF52840 plugged into the board's XIAO socket adds
both: it keeps the wall-clock time, and it passes each window's result on over Bluetooth Low Energy to a web
page. The two boards share their supply: the XIAO's 3V3 pin joins the board's 3.3 V rail, so one USB-C cable
on the Grove board runs both (the feed through the XIAO's own port was not tried). Nothing here selects or changes what is stored: with or without a XIAO the board
classifies every window and writes every window to the card.

**Bench check (one XIAO nRF52840 Sense, one Grove board, powered through the Grove board's USB-C).** Without a
XIAO the board starts and classifies as before, with no clock readings. With the XIAO in the socket the page
connects from Chrome on macOS, lists one entry per window, and after "Connect" the board prints a `[time N]`
line for every window; over five windows those readings were 0.6-1.0 s behind the workstation's clock when the
console line arrived, which is after the inference (about 0.47 s) and a console read of up to 0.5 s. The XIAO
kept its clock across a reset of the Grove board. Not checked: the clock's drift, more than one visitor, hours
of running, and power with the XIAO (all **[not verified]**).

**Wiring** (from Seeed's published schematic and board layout; nothing to solder if the socket is fitted):

| XIAO pad | Grove board | Use here |
|---|---|---|
| D6 (XIAO TX) | PB6 = UART1 RX | XIAO -> board |
| D7 (XIAO RX) | PB7 = UART1 TX | board -> XIAO |
| 3V3 | 3.3 V rail | the XIAO's regulator powers the board |
| D8, D9, D10 | microSD clock, data out, data in | never driven by the XIAO (`xiao/boards/*.overlay`) |
| D4, D5 | I2C | not used |
| D3 | reset | not used |

Do not feed 5 V into the board's pin header while a XIAO sits in the socket with its USB cable connected.

**Protocol** (UART1, 115,200 baud 8N1, text lines; `firmware/bird_pdm/bird_link.{h,c}` and `xiao/src/main.c`):

| Direction | Line | Meaning |
|---|---|---|
| board -> XIAO | `?` | sent when the board takes a window's last transfer; the XIAO answers at once |
| XIAO -> board | `T<unix ms>` | the time; `T0` while the clock is not set. No answer within 10 ms counts as no time |
| board -> XIAO | `W,<window>,<unix ms>,<code>:<p x 1000>,...` | the five highest classes of the window, after the inference |
| board -> XIAO | `S,<session or -1>,<audio 0 or 1>` | after the card write of the window: the `KLnnnn` being written (-1: logging is off), and whether the image stores audio |

The XIAO sends every `W` and `S` line on unchanged as Bluetooth notifications (Nordic UART Service UUIDs, device name
`Kinglet`, pieces of at most 20 bytes), and a line `T<unix ms>` written to it over Bluetooth sets its clock. The
clock is the time given plus the XIAO's uptime counter (32.768 kHz crystal); it is lost when the power goes, and
its drift was not measured **[not verified]**. There is no pairing: anyone in radio range can connect, read the
results and set the clock. With a clock reading the board also prints `[time N] <unix ms>` on its console UART.

**XIAO firmware** (Zephyr 4.4.2; the toolchain of section 1 serves, `ZEPHYR_TOOLCHAIN_VARIANT=gnuarmemb`):

```bash
west build -b xiao_ble/nrf52840 paper/mcu/xiao      # the Sense variant: -b xiao_ble/nrf52840/sense
# double-tap the XIAO's reset button, then copy build/zephyr/zephyr.uf2 onto the USB drive that appears
```

The image has no USB serial port (the USB stack would keep the fast clock running); flashing again always starts
with the double tap.

Where the drive cannot be mounted, the same bootloader takes the image over its serial port (the XIAO still in
the double-tap state; `pip install adafruit-nrfutil`):

```bash
adafruit-nrfutil dfu genpkg --dev-type 0x0052 --application build/zephyr/zephyr.hex xiao.zip
adafruit-nrfutil dfu serial --package xiao.zip -p /dev/ttyACM0 -b 115200 --singlebank
```

The `xiao_ble/nrf52840` image also runs on the Sense variant (the bench check used it that way).

On the board side the link adds 804 bytes of ROM, 64 of data and 12 of SRAM to the logging image (same SDK copy
and toolchain; the sizes table of section 9 predates it).

**Web page** (`app/`, static files; Chrome or Edge, which have Web Bluetooth; Safari and Firefox do not):
two views. "Set up" (the default) connects, sets the XIAO's clock from the phone or computer, and shows three
lines: the clock, the last window with the board's time, and the card (the session being written and what is
stored, or that the board is not logging). The board records from power-on with or without the page, so the
page can be closed once the three lines are filled. "Live" lists each window's classes at or above 0.1 with
their names (`names.json`, made by `make_names.py`); "Demo without a board" runs it on made-up lines.
A browser only offers Web Bluetooth on `https://` or `localhost`:

```bash
python -m http.server -d paper/mcu/app 8000         # then open http://localhost:8000
node paper/mcu/app/parse.test.mjs                   # check of the line parser
python -m unittest tests.test_boardlog              # card reader, versions 1 and 2
```
