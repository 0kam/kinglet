# Use another species list on the board

The [regional kit list](board-kit.md#region-kits) covers the original Japan kit and 38 GBIF example kits outside Japan. To change what the Grove board can report, edit the Germany kit’s `species.csv` or supply your own list. Build the firmware and Kinglet XS model together on Linux. The firmware stores the species IDs in the same order as the model outputs, with a final `other` class for other sounds.

Hardware checks covered the Japan rebuild and two prebuilt GBIF kits, Germany (DE) and Colombia (CO). Both regional kits passed their startup checks. Each processed three consecutive live microphone windows and synced to the microSD card after every window. Separate checks used selected PCM audio clips. These checks did not measure species-identification accuracy.

## What you need

Start with a working [Japan kit](https://github.com/0kam/kinglet/releases/tag/board-kit-v0.1). Follow the [setup guide](board-kit.md) and keep the unpacked folder and its Python environment (`.venv`) to restore it later.
Unpack the [Germany ZIP](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-de.zip) in your `Downloads` folder. Step 6 uses its transfer tool even if you supply your own list. Use the same Bash terminal throughout.

- Use x86-64 Linux (an Intel or AMD computer) with the GNU C library (glibc). The converter needs 64-bit CPython 3.12. Its environment was built with Python 3.12.3 and uv 0.11.7. A CPU is sufficient.
- Allow about 8 GB of free disk space for the work folder.
- You need network access to GitHub, PyPI, `download-r2.pytorch.org`, the eBird API (`api.ebird.org`) if you fetch a list, and `developer.arm.com`. A first run downloads several GB of Python packages and takes longer than a run with those packages already cached.
- You need Git, GNU Make and tar with xz support. The build host has Ubuntu 24.04.5 with glibc 2.39, Git 2.43.0, GNU Make 4.3, GNU tar 1.35 and xz 5.4.5.
- Get the Arm GNU Toolchain **13.2.Rel1**, which compiles the Grove program. Save [Arm's Linux x86-64 `arm-none-eabi` archive](https://developer.arm.com/-/media/Files/downloads/gnu/13.2.rel1/binrel/arm-gnu-toolchain-13.2.rel1-x86_64-arm-none-eabi.tar.xz) (171 MB) in your `Downloads` folder.

On Ubuntu 24.04, install any missing tools with `sudo apt install git make tar xz-utils python3.12 python3.12-venv`. Once installed, `python3.12 --version` should show Python 3.12.

Open a terminal in the **unpacked Japan kit**, in the folder containing `flash_board.py`. Use a new work folder outside the kit. Clone the regional kit tag to get the matching build script.

```bash
KIT="$PWD"
WORK="$HOME/kinglet-region"
REPO="$WORK/kinglet"
MAIN="$WORK/main_env"
INPUTS="$WORK/inputs_v1"
mkdir -p "$WORK/arm" "$WORK/lists" "$INPUTS"
git clone --branch board-regions-v1 https://github.com/0kam/kinglet.git "$REPO"
cd "$REPO"
ls paper/mcu/build_region.py
tar -xJf "$HOME/Downloads/arm-gnu-toolchain-13.2.rel1-x86_64-arm-none-eabi.tar.xz" \
    --strip-components=1 -C "$WORK/arm"
export PATH="$WORK/arm/bin:$PATH"
arm-none-eabi-gcc --version
```

You should see the script name and the compiler version `13.2.1 20231009`.

Create the main Python environment here. It runs Kinglet, prepares the model and builds the firmware data. These package versions come from the inspected build environment. This command selects the CPU packages.

```bash
python3.12 -m venv "$MAIN"
"$MAIN/bin/python" -m pip install uv==0.11.7
export PATH="$MAIN/bin:$PATH"
uv pip install --python "$MAIN/bin/python" --torch-backend cpu -e . \
    torch==2.10.0 torchaudio==2.10.0 torchvision==0.25.0 timm==1.0.30 \
    numpy==2.4.2 pandas==3.0.0 tensorflow==2.20.0 onnxruntime==1.31.0
"$MAIN/bin/kinglet" --version
```

The last line should print `kinglet 0.5.0` for this checkout. Step 3 uses the `uv` installed in this main environment, so run the `export PATH="$MAIN/bin:$PATH"` line in this terminal. When it creates the converter environment, `uv` may download its own Python 3.12.

Download the regional build inputs from the release [Board build inputs v1](https://github.com/0kam/kinglet/releases/tag/board-inputs-v1) (about 264 MB). Save the bundle contents together in `$INPUTS`. The build needs these three files.

| File | What the build reads | Licence |
|---|---|---|
| `kinglet-xs_pub.pt` | Trained Kinglet XS weights, class configuration and input normalization. | Apache-2.0 (repository licence) |
| `headpack_focal.npz` | Focal output layer, class names and features used to fit the regional “other” row. | Apache-2.0 (repository licence) |
| `calib.npz` | Normalized five-second log-mel windows used to set the int8 ranges. | CC BY 4.0. Keep `calib_ATTRIBUTION.csv` with the file for recording credits and original licences. |

The original Japan kit used a different calibration set. In the checkout, `paper/mcu/calib_deployed_windows.csv` identifies its 512 original windows by recording, offset and source licence. The setup below uses the attributed calibration set.

Keep `README.md`, `LICENSE`, `NOTICE` and `SHA256SUMS` in the same folder. Verify the download before building.

```bash
(cd "$INPUTS" && sha256sum -c SHA256SUMS)
```

To compare the 8-bit scores with full-precision scores, make a fourth file, `parity.npz`, from WABAD using the optional instructions before step 4. The build reads it automatically when present in `$INPUTS`. A three-file build records `"parity": null` in its report.

## 1. Make the species list

Choose one list source below. Use `de` for the Germany kit, or choose a new `NAME` for a custom list (for example, `de-local`). Use at most 19 ASCII letters, digits, hyphens or underscores, starting with a letter or digit.

```bash
NAME=de
LIST="$WORK/lists/$NAME.species.csv"
OUT="$WORK/builds/$NAME"
```

### Start with the Germany kit

Copy the CSV into your work folder.

```bash
cp "$HOME/Downloads/kinglet-board-kit-de/species.csv" "$LIST"
```

The Germany list has **576 species rows, 575 with a matching model class**. It includes birds recorded through 2025 in the eBird Observation Dataset via GBIF. Use the copy as supplied or delete rows for birds you want to leave out. Keep each scientific name paired with its original ID. In the GBIF kits, `ebird_code` holds **Kinglet IDs**. The build recalculates `model_row`, `no_class` and `class_name`. Keep the kit’s `NOTICE` for the source and licence. Continue at **Check your list**.

### Use your own CSV

Save a UTF-8 CSV at `$LIST` with one row per species. The board build requires both headings below. It uses `scientific_name` to find the model class and `ebird_code` as the ID in the board’s results. Each ID must be unique and contain only ASCII letters, digits or underscores. The ID `other` is reserved.

```csv
ebird_code,scientific_name
robin,Erithacus rubecula
blackbird,Turdus merula
```

### Optional list from the eBird API

For a custom eBird list, set `REGION` to an eBird region code and choose a fresh `NAME` when setting `LIST` and `OUT` above. The command saves the CSV to `$LIST`. Get a [free eBird API key](https://ebird.org/api/keygen) and enter it at the hidden prompt.

Keep the original API list private. Commercial use requires Cornell’s prior written permission. The firmware contains the species codes, so check the terms before sharing a build. [eBird API terms](https://www.birds.cornell.edu/home/ebird-api-terms-of-use/) · [Data terms](https://www.birds.cornell.edu/home/ebird-data-access-terms-of-use/)

```bash
REGION=DE
if [ -z "${EBIRD_API_KEY:-}" ]; then
    read -rs -p 'eBird API key: ' EBIRD_API_KEY
    echo
fi
export EBIRD_API_KEY
"$MAIN/bin/kinglet" build-pack --headpack "$INPUTS/headpack_focal.npz" \
    --region "$REGION" --out "$WORK/lists/$NAME.npz"
```

If eBird returns a code its taxonomy cannot resolve, Kinglet keeps the code with an empty scientific name. The build reports it as unmatched. Review the saved CSV and edit it if needed. Step 4 reads the CSV directly.

### Check your list

Run `head "$LIST"` to check the headings and the first rows. If two rows match the same model class, only the first gets an output. A species without a class keeps its own row with a score near zero. The command below prints these unmatched IDs and names. For the unedited Germany list, expect one line, `k5fa84c1997 Ciconia abdimii`.

```bash
"$MAIN/bin/python" - "$LIST" "$INPUTS/headpack_focal.npz" <<'PY'
import sys
import numpy as np
from kinglet.pack import read_species_csv, species_rows

with np.load(sys.argv[2]) as headpack:
    classes = {name: i for i, name in enumerate(headpack["labels"])}
rows, indices, _, _ = species_rows(read_species_csv(sys.argv[1]), classes)
for row, index in zip(rows, indices):
    if index == -1:
        print(row["ebird_code"], row["scientific_name"])
PY
```

## 2. Get the board SDK

The SDK is the board maker's software for building and signing the firmware. The board only starts images signed in the maker's format. The SDK tool adds that signature. Use a fresh, writable copy. The build replaces the Kinglet program inside it. Get the tested revision and apply Kinglet's patch.

```bash
SDK="$WORK/sdk"
git clone https://github.com/HimaxWiseEyePlus/Seeed_Grove_Vision_AI_Module_V2 "$SDK"
cd "$SDK"
git checkout d3265e20d75fe20faccbf185d24454ad08b2fda8
git apply "$REPO/paper/mcu/firmware/sdk.patch"
git rev-parse HEAD
git diff --name-only
cd "$REPO"
```

You should see the commit above and these three changed files.

```text
EPII_CM55M_APP_S/app/main.c
EPII_CM55M_APP_S/makefile
EPII_CM55M_APP_S/middleware/fatfs/port/mmc_spi/mmc_we2_spi.c
```

## 3. Make the converter environment

The converter makes an 8-bit model. Its compiler, Vela, prepares that model for the Grove board's accelerator. Install the exact versions in `requirements-convert.txt` in a second Python environment. It uses PyTorch 2.9.1 for CPU, litert-torch 0.8.0 and Vela 5.2.0.

```bash
CONVERT="$WORK/convert_env"
uv venv --python 3.12 "$CONVERT"
uv pip sync --python "$CONVERT/bin/python" paper/mcu/requirements-convert.txt
"$CONVERT/bin/vela" --version
```

The last command should print `5.2.0`.

### Optional score comparison with WABAD

To make `parity.npz` for local use, install ffmpeg and allow extra disk space. The site archives used about 20 GiB and the sliced audio another 24 GiB, plus temporary extraction space. The commands below download the site ZIPs and annotations from [WABAD v3](https://zenodo.org/records/17293588). First save the **eBird Taxonomy v2024** CSV in `Downloads` from [Cornell’s 2024 checklist downloads](https://www.birds.cornell.edu/clementschecklist/introduction/updateindex/october-2024/2024-citation-checklist-downloads/).

```bash
export WABAD_SRC="$WORK/wabad-17293588"
export DATA_ROOT="$WORK/benchmark-data"
export AUDIO_ROOT="$WORK/audio"
mkdir -p "$AUDIO_ROOT/taxonomy"
cp "$HOME/Downloads/eBird_taxonomy_v2024.csv" "$AUDIO_ROOT/taxonomy/ebird_taxonomy_v2024.csv"
uv pip install --python "$MAIN/bin/python" pyarrow soundfile
bash paper/data_prep/download/download_zenodo.sh wabad
"$MAIN/bin/python" paper/data_prep/prepare_wabad.py
PREP="$WORK/parity-prep/$NAME"
EXPORT=(paper/mcu/export_int8.py --ckpt "$INPUTS/kinglet-xs_pub.pt"
        --species "$LIST" --tag "$NAME" --out "$PREP")
"$MAIN/bin/python" "${EXPORT[@]}" --stage pack
"$MAIN/bin/python" "${EXPORT[@]}" --stage prep --calib "$INPUTS/calib.npz" --make-parity
cp "$PREP/parity.npz" "$INPUTS/"
```

Prep uses 2,048 evenly spaced entries in the sorted five-second window manifest. If you already prepared WABAD, set `DATA_ROOT` to the folder containing `wabad/test.parquet` and start at `PREP=` with the audio paths mounted. Each regional build uses the stored mel windows and computes fresh full-precision scores for its own classes. Keep this file local.

## 4. Build the board image and model

Run this from the Kinglet repository in the same terminal. It reads the files in `$INPUTS`, prepares the model, builds the firmware and signs the board image.

```bash
"$MAIN/bin/python" paper/mcu/build_region.py \
    --species "$LIST" --name "$NAME" --sdk "$SDK" \
    --converter-python "$CONVERT/bin/python" \
    --inputs "$INPUTS" --out "$OUT"
```

Each stage prints its log path. A successful build ends by printing the path to `$OUT/report.json`. In the Germany example, the files for the board are `$OUT/output.img` (signed firmware) and `$OUT/kinglet-xs_pub-de-int8_vela.tflite` (compiled model).

## 5. Read the build report

Run `cat "$OUT/report.json"`. With the Germany CSV as supplied, expect `species_in_list` to be 576 and `classes` to be 577. The model retains the unmatched row and adds `other`.

| What to check | Where to look |
|---|---|
| Which species got an output? | `$OUT/species.csv` gives the index in `model_row`. A blank index means a duplicate class, listed in `duplicates_dropped`. |
| Which species lack a matching class? | `unmatched` lists their IDs. The output CSV marks them with `no_class=1`. For matches through a documented rename, `class_name` gives the model’s name. |
| Do both files fit? | The compiled model must satisfy `0 < model_bytes <= flash_limit_bytes` and the signed image `0 < image_bytes <= image_limit_bytes`. |
| How much memory is left? | `flash_margin_bytes` gives free space in the model slot. `arena_margin_after_overhead_bytes` gives estimated free working memory. The build stops if either margin is negative. |
| How close are the 8-bit scores to the full-precision scores? | With `parity.npz`, `parity` reports agreement on the same windows, including how often the two models disagree at the 0.1 reporting threshold. Otherwise it is `null`. |

## 6. Copy the files to the kit and flash the Grove board

Create a folder for the regional build. Use the Germany kit’s flashing tools. They recognize the regional model filename and stop if a transfer fails.

```bash
REGIONAL_KIT="$WORK/kit-$NAME"
mkdir -p "$REGIONAL_KIT"
cp "$HOME/Downloads/kinglet-board-kit-de/"{xmodem_send.py,flash_board.py} "$REGIONAL_KIT/"
cp "$OUT/output.img" "$REGIONAL_KIT/grove_kinglet_xs.img"
cp "$OUT/kinglet-xs_pub-${NAME}-int8_vela.tflite" "$OUT/species.csv" "$REGIONAL_KIT/"
(cd "$REGIONAL_KIT" && ls grove_kinglet_xs.img *_vela.tflite)
```

For Germany, `ls` should show `grove_kinglet_xs.img` and `kinglet-xs_pub-de-int8_vela.tflite`. The flashing script expects exactly one model in this folder. Whenever you rebuild, copy the image and model together.

Connect the Grove board as described in [Flash the Grove board](board-kit.md#flash-the-grove-board). Run the regional script using the Japan kit’s Python environment to send both files. Look for the regional model name during transfer and `Firmware upgrade completed` at the end. Only the Grove board needs flashing.

```bash
"$KIT/.venv/bin/python" "$REGIONAL_KIT/flash_board.py"
```

**To restore the Japan kit**, run its original script. It sends the original `grove_kinglet_xs.img` and `kinglet-xs_pub-jp-int8_vela.tflite`. Wait for the same completion message.

```bash
"$KIT/.venv/bin/python" "$KIT/flash_board.py"
```

## 7. Read species names on the web page

On the [board’s web page](https://0kam.github.io/kinglet/board/) you can choose Japanese, English or scientific names. To use the page offline with the tag’s name table, copy its four files and start the local server.

```bash
mkdir -p "$REGIONAL_KIT/app"
cp "$REPO/paper/mcu/app/"{index.html,app.mjs,parse.mjs,names.json} "$REGIONAL_KIT/app/"
"$KIT/.venv/bin/python" -m http.server -d "$REGIONAL_KIT/app" 8000
```

Open `http://localhost:8000` on the same computer. If the selected name is missing, the page tries English, then the scientific name. If the table has no entry for an ID, the page shows the ID itself. Look it up in the `ebird_code` column of `$OUT/species.csv`. An ID can have a matching model class even when the page has no display name.

## If something fails

Look at the last stage printed in the terminal. If that stage failed, open the log at the path beside it. Fix the problem and rerun that step. Use files from a run that finishes by printing `report.json`.

| Message or part of it | What to do |
|---|---|
| `eBird returned no species for region` | Check the eBird region code in step 1. |
| `invalid or reserved ebird_code` or `ebird_code must be unique` | Open the CSV. Correct empty or invalid codes, the reserved code `other`, or repeated codes. See `pack.log`. |
| `add the Arm GNU toolchain bin directory to PATH` | Set `PATH` as above in this terminal and check `arm-none-eabi-gcc --version`. |
| `bytes, flash slot is` or `exceeds arena` | The model exceeds its storage or estimated working memory. Shorten the CSV and rebuild. |
| `expected one *_vela.tflite` | Keep only the matching regional model in the kit folder with `flash_board.py`. |

**Next:** [Reading the board's card](board-log.md)
