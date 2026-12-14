# Kinglet

Kinglet is software for finding bird species and other sounds in your field recordings.
It checks five seconds at a time on a laptop without a graphics card.
Use this guide to make a table showing what Kinglet detected and when.

## Two ways to use Kinglet

1. On a computer, analyse recordings you already have. This is the main use.
2. On a small board, identify sounds as the board listens through its own microphone.
   The board kit is a proof of concept. For now, it is a desk toy.

Both use the same family of models. The board runs the smallest one, Kinglet XS.

## What do you want to do?

- [Analyse recordings on a laptop](first-analysis.md)
- [Report only the species in my area](species-lists.md)
- [Check whether detections are right](checking-detections.md)
- [Find sounds like an example](embeddings.md)
- [Search and label recordings with Kinglet in Perch-Hoplite](perch-hoplite.md)
- [Try Kinglet on a small board](microcontroller.md)
- [Choose a board kit for Japan or 38 other regions](board-kit.md#region-kits)
- [Read what the board wrote](board-log.md)
- [Use Kinglet from Python](python-api.md)

## Install Kinglet and try the demo

You need Python 3.10 or newer and ffmpeg, a program that reads audio files.
Create and activate a Python environment as shown in [Your first analysis](first-analysis.md).
In that environment, run these commands to install Kinglet and check three example recordings.

```bash
pip install kinglet-bio
kinglet demo
```

**Next:** [What Kinglet is](about.md)
