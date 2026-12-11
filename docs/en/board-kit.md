# Build and try the board kit

Follow these five steps if this is your first time using a board.
You will put Kinglet on two boards, join them and watch the results on a web page.
At the end, you can open the card and listen to a sound the board classified.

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

Download the zip file under **Board kit** on the [releases page](https://github.com/0kam/kinglet/releases).
Unzip it and open the folder containing `flash_board.py`.
It includes ready-made board programs, called **firmware**. You can use them as supplied.
It also includes Kinglet XS, the model that recognises sounds.
It knows 317 bird species of Japan and has one class called `other` for other sounds.

![The Grove board with a microSD card in its slot, and the XIAO with its pin headers soldered on](assets/parts.jpg)

*The two boards before they are joined. Left: the Grove board, with a microSD card in its slot and the socket (two black strips) at the top. Right: the XIAO, with its pin headers soldered on.*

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

Watch the terminal. It shows the firmware file (`grove_kinglet_xs.img`) being sent first, then the model (`kinglet-xs_pub-jp-int8_vela.tflite`).
If the program waits without sending the first file, press the small reset button on the Grove board once.
After a few minutes you should see `Firmware upgrade completed`.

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
Use one USB-C cable on the **Grove board's port** to power both boards.
A phone charger will do. You can now use the boards without the computer.
Powering the assembled boards through the XIAO's port was not tested.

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
You can choose Japanese, English or scientific species names.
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
Each folder has a new set of files every 720 windows, about 61 minutes.

| First file of each kind | What it holds |
|---|---|
| `A0000.WAV` | The sound in one channel. Each sample is one measurement of the sound. The board stores about 31,250 samples per second, with 16 bits per sample. |
| `D0000.CSV` | A row for each species with a score (`prob`) of 0.1 or more in a window. The score is the probability the model gives that species. |
| `F0000.BIN` | The time and features for each window. Each feature is stored as an 8-bit number. |

Open `D0000.CSV` in a spreadsheet. The header is `window,first_xfer,class,code,prob,unix_ms`.
The `code` column gives the eBird species code.
Look up the code in `app/names.json` for the Japanese, English and scientific names.
The board reads `unix_ms` at the end of the window, about 5.12 seconds after its start time in Python (`log["time"]`).
This value counts milliseconds since the start of 1970 in UTC (Coordinated Universal Time).
A zero means the clock had not yet been set.
To display it as a date and time, enter `=A1/86400000+DATE(1970,1,1)` in an empty cell.
Replace `A1` with the cell holding the nonzero `unix_ms` value. Format the result as a date and time. It is in UTC.
Choose a detection and copy the number from its `window` column.

The last WAV file in each folder was still open when power stopped.
Its header, the information at the start of the file, says it is empty.
Some audio players cannot open it. The Python reader below uses the actual file size.

### Read the sound and rebuild embeddings in Python

In the kit folder, use the same `.venv` you created in step 2. If you opened a new terminal, activate it again.
Install `kinglet-bio` version 0.5.0 or later. The `[mcu]` extra adds the software for rebuilding embeddings.

```bash
pip install -U "kinglet-bio[mcu]"
```

Find the path to the session folder on your card. On Linux, it might be `/media/card/KL0000`. On Windows, it might be `E:/KL0000`.
On macOS, an untested example is `/Volumes/CARD/KL0000` for a card named `CARD`.
To listen to your detection, use that path and the window number you copied in [the listening example](board-log.md#listen).
It writes a short WAV file you can open in an audio player.

To read the features as well, type `python` in the same terminal and press Enter.
In the example below, replace `/media/card/KL0000` in both paths with your card's folder.

```python
import kinglet
from kinglet import boardlog

log = boardlog.read("/media/card/KL0000")
print(log["time"][:3] if log["time"] is not None else None)
print(log["first_xfer"][:3])
model = kinglet.fetch("kinglet-xs-v0.4.0.power.onnx")
emb = kinglet.embedding_from_feature(model, log["feature"], log["scale"], log["zero_point"])
rate, audio = boardlog.read_wav("/media/card/KL0000/A0000.WAV")
```

`log["time"]` gives the start time of each window in UTC if the clock was set.
If successive values in `log["first_xfer"]` increase by more than 25, the sound between those two windows was not stored.
There is a gap in the audio there. You do not need to repair anything.

`kinglet.fetch` downloads the XS model on first use.
Pass `log["scale"]` and `log["zero_point"]` as shown to convert the stored 8-bit numbers.
`emb` holds 1,536 numbers per window. `rate` gives the number of samples per second and `audio` holds the sound.

A test compared the rebuilt embeddings with computer XS embeddings for the same 512 windows.
The average cosine similarity, a measure of how closely two embeddings point in the same direction, was 0.990.
The rebuilt values can differ from the computer's values.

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
| `grove_kinglet_xs.img`, `kinglet-xs_pub-jp-int8_vela.tflite` | The Grove board firmware and model. |
| `xiao_kinglet.uf2`, `xiao_kinglet_dfu.zip` | Two forms of the same XIAO firmware. |
| `xmodem_send.py`, `requirements.txt` | The board maker's flashing tool and its list of required packages. |
| `app/` | The web page used in step 4. |
| `SHA256SUMS` | The values used in step 2 to check the downloaded files. |
| `NOTICE`, `LICENSE.*` | The licences. `NOTICE` lists third-party code included in the firmware. |

Kinglet's own code and models use the Apache License 2.0.
To build the firmware yourself, follow the [firmware build notes](https://github.com/0kam/kinglet/blob/main/paper/mcu/BUILD.md).

**Next:** [Reading the board's card](board-log.md)
