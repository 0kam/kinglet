# Kinglet on a microcontroller

A microcontroller board is a small computer that runs a program.
In this kit, the board listens through its own microphone and identifies bird sounds.
If this is your first board, start here to see how it works and what you need.

## Meet the two boards

The [Seeed Studio Grove Vision AI Module V2](https://wiki.seeedstudio.com/grove_vision_ai_v2/) is the Grove board.
It has the microphone and a slot for a small memory card called a microSD card.
The [Seeed Studio XIAO nRF52840](https://wiki.seeedstudio.com/XIAO_BLE/) fits into a socket on the Grove board.
The XIAO keeps the time and sends each result to a web page over Bluetooth, a wireless connection.
The programs that run on the boards are called *firmware*.

![The Grove board with a microSD card in its slot, and the XIAO with its pin headers soldered on](assets/parts.jpg)

*The two boards before they are joined. Left: the Grove board, with a microSD card in its slot and the socket (two black strips) at the top. Right: the XIAO, with its pin headers soldered on.*

![The assembled boards beside a ruler](assets/assembled.jpg)

*The Grove board underneath holds the microSD card. The XIAO sits on top in the socket.
The two USB-C ports face the same way. The ruler shows the size in centimetres.*

## What the board writes

The Grove board runs Kinglet XS, the smallest Kinglet model, on the board itself.
Choose a [ready-made kit for Japan or 38 other regions](board-kit.md#region-kits). Each kit has a model for its region. The Japan kit has 317 species in its list. The model groups other sounds under `other`.
Every 5.12 seconds, the board classifies the sound its microphone heard during that time.
This stretch of sound is called a **window**.
The board stores every window on the microSD card. The kit has no settings.

The board writes three things to the card.

- The sound from the microphone.
- The species the model found. The detections table (`D*.CSV`) lists each species with a score of 0.1 or more in a window.
  The score is the probability the model gives that species.
- **Features**, numbers the model uses to describe the sound.
  On a computer, you can use them to rebuild the **embedding**, a list of numbers for finding similar sounds.

## Where this stands

The board kit is a proof of concept. It shows that a model of this kind can listen and classify without
pause on a board of this size.

At present it is a toy for the desk: two bare boards, the microphone that
comes on the board, a clock you set by hand, and firmware that was run for hours, not weeks. It is not a
field instrument, and it was not tested as one.

We want to develop it into a proper device. This kit is the
first step, shared so that others can try the idea and build on it. Nothing on these pages describes that
future device.

## What you need

- The Grove board and a XIAO nRF52840 or XIAO nRF52840 Sense.
  The XIAO needs two rows of pins to fit the socket. You may need to solder them on.
- A microSD card. The kit accepts cards in the FAT32 or exFAT format as sold.
- One USB-C data cable. A cable that only charges devices cannot transfer the firmware.
- A computer with Python 3.10 or later to copy the firmware to the boards.
  This step is called **flashing**. The kit supplies the firmware ready to copy.
- Chrome or Edge on a computer or Android phone with Bluetooth, for the [kit's web page](https://0kam.github.io/kinglet/board/).
  The Bluetooth connection does not work in Safari, Firefox or any browser on an iPhone.

Use either USB-C port to power the assembled kit.
The author tried the XIAO's port and the kit ran.
**Never connect both USB-C ports at the same time.** The boards share their power supply.
A full card was not tested. Writing is expected to stop. Classification is expected to continue.

## Follow the board guide

1. This page introduces the boards and their limits.
2. [Choose a ready-made kit for your region](board-kit.md#region-kits) and follow the instructions on that page to assemble the boards and see your first results.
3. If your region has no kit or you want to edit its list, follow [Use another species list on the board](board-region.md).
4. [Reading the board's card](board-log.md) shows how to read the sound and results on a computer.

Released kit ZIPs are listed under **Board kit** on the [releases page](https://github.com/0kam/kinglet/releases).
The firmware source is in [`paper/mcu`](https://github.com/0kam/kinglet/tree/main/paper/mcu).
The instructions for building the firmware are in [`BUILD.md`](https://github.com/0kam/kinglet/blob/main/paper/mcu/BUILD.md).

**Next:** [Build and try the board kit](board-kit.md)
