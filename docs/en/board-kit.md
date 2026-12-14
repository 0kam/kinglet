# Build and try the board kit

Follow these five steps if this is your first time using a board.
You will put Kinglet on two boards, join them and watch the results on a web page.
At the end, you can open the detections table in a spreadsheet.

The author tried flashing (copying the programs) on Linux only. The macOS and Windows commands are expected to work but have not been tested.

## 1. Gather the parts and unpack the kit

The kit is for trying Kinglet on a desk. Its microphone and clock were not tested for surveys.
The [board introduction](microcontroller.md) explains what the kit demonstrates.

| What you need | What to look for |
|---|---|
| [Seeed Studio Grove Vision AI Module V2](https://wiki.seeedstudio.com/grove_vision_ai_v2/) | The larger board, called the **Grove board** here. It has the microphone, processor, microSD card slot and a socket for the smaller board. |
| [Seeed Studio XIAO nRF52840 or XIAO nRF52840 Sense](https://wiki.seeedstudio.com/XIAO_BLE/) | Either model works. This smaller board, the **XIAO**, adds a clock and a Bluetooth connection. It needs two rows of pins to fit the socket. |
| Soldering iron and solder | Needed only if the XIAO's pin headers are loose. |
| microSD card | Use a card as sold in FAT32 or exFAT format. Allow about 225 MB per hour of sound. |
| One USB-C data cable | Use a cable that carries data. A charge-only cable cannot copy programs to the boards. |
| Computer with Python 3.10 or later | Use it to copy the programs and read the card. |
| Computer or Android phone with Bluetooth | Use Chrome or Edge for the board's web page. Safari, Firefox and browsers on iPhones and iPads cannot connect to the board. |

Check the XIAO for **pin headers**, the two strips of seven pins underneath.
The Grove board comes with its socket fitted. The XIAO's headers may come as loose strips.
If they are loose, they need to be soldered to the XIAO with the pins pointing away from the metal cover.
If you have never soldered, ask someone who has for help.

### Choose the kit for your region { #region-kits }

Select **ZIP** to download the Japan kit or a sample for one of 38 other regions. Each kit is ready to flash. You do not need to compile anything.

Unpack each ZIP into its own folder. Always use the Grove firmware and Kinglet XS model from the same ZIP. The XIAO firmware is the same for every region.

The last column counts listed species the model cannot detect. For example, the Germany kit supports 575 of the 576 listed species. The model groups other sounds under `other`.

#### Africa

| Region | Download | Species in the list | Species without a model class |
|---|---|---:|---:|
| Ethiopia | [ZIP · ET](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-et.zip) | 836 | 22 |
| Ghana | [ZIP · GH](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-gh.zip) | 667 | 21 |
| Kenya | [ZIP · KE](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ke.zip) | 1,142 | 30 |
| Morocco | [ZIP · MA](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ma.zip) | 496 | 1 |
| Nigeria | [ZIP · NG](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ng.zip) | 765 | 26 |
| South Africa | [ZIP · ZA](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-za.zip) | 880 | 27 |
| Tanzania | [ZIP · TZ](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-tz.zip) | 1,102 | 31 |
| Uganda | [ZIP · UG](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ug.zip) | 1,006 | 31 |

#### Asia

| Region | Download | Species in the list | Species without a model class |
|---|---|---:|---:|
| Beijing | [ZIP · CN-11](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-cn-11.zip) | 514 | 9 |
| India | [ZIP · IN](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-in.zip) | 1,410 | 28 |
| Indonesia | [ZIP · ID](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-id.zip) | 1,650 | 139 |
| Japan | [ZIP · JP](https://github.com/0kam/kinglet/releases/download/board-kit-v0.1/kinglet-board-kit.zip) | 317 | 1 |
| Malaysia | [ZIP · MY](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-my.zip) | 847 | 25 |
| Nepal | [ZIP · NP](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-np.zip) | 853 | 5 |
| Philippines | [ZIP · PH](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ph.zip) | 727 | 43 |
| Singapore | [ZIP · SG](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-sg.zip) | 598 | 9 |
| South Korea | [ZIP · KR](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-kr.zip) | 524 | 8 |
| Sri Lanka | [ZIP · LK](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-lk.zip) | 466 | 6 |
| Taiwan | [ZIP · TW](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-tw.zip) | 750 | 10 |
| Thailand | [ZIP · TH](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-th.zip) | 1,111 | 22 |
| Vietnam | [ZIP · VN](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-vn.zip) | 848 | 11 |

#### Europe

| Region | Download | Species in the list | Species without a model class |
|---|---|---:|---:|
| France | [ZIP · FR](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-fr.zip) | 672 | 5 |
| Germany | [ZIP · DE](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-de.zip) | 576 | 1 |
| Netherlands | [ZIP · NL](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-nl.zip) | 580 | 1 |
| Spain | [ZIP · ES](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-es.zip) | 779 | 9 |
| Sweden | [ZIP · SE](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-se.zip) | 535 | 3 |
| United Kingdom | [ZIP · GB](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-gb.zip) | 862 | 10 |

#### North America

| Region | Download | Species in the list | Species without a model class |
|---|---|---:|---:|
| California | [ZIP · US-CA](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-us-ca.zip) | 889 | 21 |
| Canada | [ZIP · CA](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ca.zip) | 793 | 17 |
| New York State | [ZIP · US-NY](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-us-ny.zip) | 592 | 9 |
| Texas | [ZIP · US-TX](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-us-tx.zip) | 781 | 7 |

#### Oceania

| Region | Download | Species in the list | Species without a model class |
|---|---|---:|---:|
| Australia | [ZIP · AU](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-au.zip) | 937 | 34 |
| New Zealand | [ZIP · NZ](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-nz.zip) | 388 | 29 |

#### South America

| Region | Download | Species in the list | Species without a model class |
|---|---|---:|---:|
| Argentina | [ZIP · AR](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ar.zip) | 1,083 | 11 |
| Brazil | [ZIP · BR](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-br.zip) | 1,858 | 26 |
| Chile | [ZIP · CL](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-cl.zip) | 614 | 21 |
| Colombia | [ZIP · CO](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-co.zip) | 1,970 | 35 |
| Ecuador | [ZIP · EC](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ec.zip) | 1,715 | 30 |
| Peru | [ZIP · PE](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-pe.zip) | 1,904 | 33 |

The [regional release](https://github.com/0kam/kinglet/releases/tag/board-regions-v1) includes `SHA256SUMS` for the 38 ZIPs. The [Japan kit](https://github.com/0kam/kinglet/releases/tag/board-kit-v0.1) has its own release.

#### What we tested on the board

The Japan rebuild and the Germany and Colombia kits passed the startup checks. Each produced three consecutive results about 5.12 seconds apart and reported a successful microSD write each time. These brief checks do not measure identification accuracy in each region.

#### Where the lists come from

Japan uses the original Kinglet list. The other 38 samples include species with at least one record in the region through 2025 in the [eBird Observation Dataset](https://doi.org/10.15468/aomfnb). These lists can include rare visitors.

We grouped records by region and scientific name and assigned each species a Kinglet ID. The source is EOD, Cornell Lab of Ornithology (Imani et al. 2026), accessed via GBIF on 14 December 2026 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

If your region is missing, try a nearby region. To change the species the board can report, [edit a species list and rebuild](board-region.md). To try a kit as supplied, unzip it and open the folder containing `flash_board.py`.

![The Grove board with a microSD card in its slot, and the XIAO with its pin headers soldered on](assets/parts.jpg)

*The two boards before they are joined. Left: the Grove board, with a microSD card in its slot and the socket (two black strips) at the top. Right: the XIAO, with its pin headers soldered on.*

#### Switch regions on an assembled kit

If the XIAO already runs Kinglet, leave it in its socket with its USB-C port unplugged. In the new kit folder, follow [step 2](#2-copy-the-programs-to-the-boards) through the Grove flash. When you see `Firmware upgrade completed`, skip the XIAO flash and assembly. Go to [step 4](#4-set-the-clock-and-check-the-results) to set the clock. To switch back, repeat with the original folder.

## 2. Copy the programs to the boards

[Open a terminal in the kit folder](first-analysis.md#open-a-terminal), the folder containing `flash_board.py`.
If your computer has `sha256sum`, you can check the downloaded files against the supplied list.

```bash
sha256sum -c SHA256SUMS
```

Create and activate a virtual environment. This keeps the tools in their own folder.
On macOS and Linux, run both lines.

```bash
python3 -m venv .venv
. .venv/bin/activate
```

On Windows, run these two lines in Command Prompt.

```text
python -m venv .venv
.venv\Scripts\activate.bat
```

Next, install the tools for flashing in the active environment.

```bash
pip install -r requirements.txt adafruit-nrfutil
```

### Flash the Grove board

**Never connect both USB-C ports at the same time. The two boards share their power supply.**
Leave the XIAO unplugged. Connect the Grove board's USB-C port to the computer.

On Linux, your account must belong to the `dialout` group to open the board's connection.
To add your account, run the following command, then log out and back in.
If you opened a new terminal, return to the kit folder and activate the environment again.

```bash
sudo usermod -aG dialout $USER
```

Run the Grove flashing program.

```bash
python flash_board.py
```

Watch the terminal. It shows the firmware file (`grove_kinglet_xs.img`) being sent first, then the model file whose name ends in `_vela.tflite`.
If the program waits without sending the first file, press the small reset button on the Grove board once.
After a few minutes you should see `Firmware upgrade completed`.
If a transfer fails, reset the Grove board. Run `python flash_board.py` again in the same folder to resend both files.

### Flash the XIAO

1. Unplug the Grove board. Connect the XIAO's own USB-C port to the computer.
2. Before pressing reset, run the command below. It lists the computer's serial ports, the named connections it can use to send data.
3. Press the reset button on the XIAO twice, quickly. The XIAO should appear as a USB drive. Run the same command again. Use the port that has appeared since the first list.

```bash
python -m serial.tools.list_ports -v
```

Replace `/dev/ttyACM0` below with that port name.
On macOS, look for a name beginning with `/dev/cu.usbmodem` (untested example). On Windows, the name might be `COM5`.

```bash
adafruit-nrfutil dfu serial --package xiao_kinglet_dfu.zip -p /dev/ttyACM0 -b 115200 --singlebank
```

After a few seconds you should see `Device programmed.`
The XIAO then disappears from USB. This is expected.
To flash it again, start with the double press.

There is another method after the double press. Copy `xiao_kinglet.uf2` to the USB drive.
The file contains the same firmware. The kit author did not test this method.

## 3. Assemble the boards and start

1. Unplug both boards.
2. Find the Grove board's card slot at the end opposite its USB-C port. The slot is on the same face as the socket. Push the microSD card in with its label facing up.
3. Find the two rows of holes along the Grove board's long edges. Fit the XIAO into this socket, with its metal cover facing up. Point its USB-C port the same way as the Grove board's USB-C port.
4. Check all 14 pins are in their holes. The XIAO should sit above the white Grove connector, as shown below.

![The XIAO in the Grove board's socket, with both USB-C ports facing the same way](assets/assembled.jpg)

*The Grove board and microSD card are underneath. The XIAO sits in the socket on top. Both USB-C ports are visible. The ruler shows centimetres.*

The board records all sound around it, including voices.
Tell the people nearby and follow the rules of the place where you use it.

**Never connect both USB-C ports at the same time. The two boards share their power supply.**
Plug one USB-C cable into either port to power the assembled kit.
The author tried the XIAO's port and the kit ran.
A phone charger will do. You can now use the boards without the computer.

The board starts within seconds. There is no switch to press.
It classifies every 5.12 seconds of sound, called a **window**, and writes every window to the card.
There are no settings. The next step lets you check that the board is writing.

To flash the Grove board again later, use its port as in step 2.
The XIAO can stay in its socket. Leave the XIAO's port unplugged.

## 4. Set the clock and check the results

The Grove board has no clock. The XIAO keeps time while it has power.
Set the clock after each power-on, using the time on your phone or computer.

1. Turn on Bluetooth on your computer or Android phone. Open the [board's web page](https://0kam.github.io/kinglet/board/) in Chrome or Edge. It connects directly to the XIAO and sends nothing to a server.
2. Press **Connect and set the clock**. Choose **Kinglet** from the list. Once connected, the button reads **Set the clock again**, as in the screenshot.
3. Wait for **OK** at the start of each of the three status rows.

| Row | What you should see |
|---|---|
| **Clock** | The time when you set the clock. |
| **Board** | A window number and its time on the board. This shows a result has arrived. |
| **Card** | A folder such as `KL0000` and the items being written there. The row calls the stored features “embeddings”. It also lists the audio and detections. |

![The Set up tab with the Clock, Board and Card rows all showing OK](assets/page-setup-en.png){ width="300" }

*The **Set up** tab on a phone after connecting. All three rows show OK.*

**Features** are numbers the model calculates from a window of sound.
The computer uses the features to rebuild an **embedding**, a list of numbers describing that sound.

Once all three rows show success, you can close the page. The board keeps writing.
To watch the results, open **Live**. It lists each window as it arrives.
You can choose Japanese, English or scientific names. The web page and its local copy (which uses `app/names.json`) show a common name when available, otherwise the scientific name. For an unknown ID in a custom build, they show the code itself.
When no board is connected, **Demo without a board** shows made-up results, one window every 5.12 seconds.

![The Live tab listing one window about every five seconds, two of them with Goldcrest](assets/page-live-en.png){ width="300" }

*The **Live** tab. Each box is one window. A window with no species at or above the threshold says “nothing at 0.1 or above”.*

The board also saves windows before you set the clock.
When you read the card, Kinglet works back from the first window with a time.
If you never set the clock, the card still holds the sound and results, without times.

The connection needs no pairing (registering the devices with each other) or password. Anyone within Bluetooth range can connect, see results and set the clock.

### Open the same page without a network

To open the copy in `app/`, run this command in the kit folder on your computer.

```bash
python -m http.server -d app 8000
```

Open `http://localhost:8000` in Chrome or Edge on that same computer.
You should see the same page. The browser allows Bluetooth on `localhost` or an `https://` address.
When you have finished with the page, press Ctrl+C in the terminal to stop the server.

## 5. Stop the board and read the card

Unplug the USB-C cable, then take out the card. The board saves after every window.
At most the last window is lost when you unplug it.

Open the card on the computer. Each power-on creates a folder numbered `KL0000`, `KL0001` and so on.

- `A*.WAV` holds the sound.
- `D*.CSV` is the detections table.
- `F*.BIN` holds the features.

You can open `D*.CSV` in a spreadsheet.

**Next:** [Reading the board's card](board-log.md)

## If something does not work

| What you see | What to check |
|---|---|
| `flash_board.py` finds 0 boards | Use a USB-C data cable. On Linux, check that your account belongs to `dialout`. |
| No **Kinglet** in the browser's list | Check that Bluetooth is on and the XIAO has power and was flashed. On macOS, give Chrome Bluetooth permission under **System Settings → Privacy & Security → Bluetooth**. |
| **Board** says “no window” | Check the Grove board has power and the XIAO sits in its socket. |
| **Board** says “the board has no time” | Set the clock again. |
| **Card** says “not writing” | Check for a missing card, a card the board cannot read, or a full card. With a full card the board should stop writing and keep classifying. This was not tested. |
| The card has folders but no times | The clock was not set while the board had power. Set it after each power-on. |

The Grove board sends messages to the computer over USB.
Sections 5 and 9 of the [firmware build notes](https://github.com/0kam/kinglet/blob/main/paper/mcu/BUILD.md) explain those messages.

## Files in the kit folder

| File | Use |
|---|---|
| `README.md`, `assembled.jpg` | The kit instructions and assembly photograph. |
| `flash_board.py` | Copies the firmware and model to the Grove board. |
| `grove_kinglet_xs.img`, `*_vela.tflite` | The Grove board firmware and the model for your region. |
| `species.csv` (when included) | The species list. A `1` in the `no_class` column marks a species the model cannot detect. |
| `xiao_kinglet.uf2`, `xiao_kinglet_dfu.zip` | Two forms of the same XIAO firmware. |
| `xmodem_send.py`, `requirements.txt` | The board maker's flashing tool and its list of required packages. |
| `app/` | The web page used in step 4. |
| `SHA256SUMS` | The values used in step 2 to check the downloaded files. |
| `NOTICE`, `LICENSE.*` | The licences. `NOTICE` lists third-party code included in the firmware. |

The Apache License 2.0 covers Kinglet's own code and base model. For samples outside Japan, Japanese names come from Kinglet’s `names-v1`, adapted from [BirdNET+ Taxonomy v0.5-Nov2026](https://birdnet.cornell.edu/taxonomy) ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)). English labels come from Kinglet’s `names_en.csv.gz`, which draws on the [IOC World Bird List v15.2](https://doi.org/10.14344/IOC.ML.15.2) by Gill, Donsker and Rasmussen ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)) and Wikidata ([CC0](https://creativecommons.org/publicdomain/zero/1.0/)). See the kit’s `NOTICE` for full credits.
To build the firmware yourself, follow the [firmware build notes](https://github.com/0kam/kinglet/blob/main/paper/mcu/BUILD.md).
