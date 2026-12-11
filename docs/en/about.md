# What Kinglet is

Kinglet helps people who record birds find calls and other sounds in their field recordings.
It uses a model, a program that learned to recognise sounds.
This page explains one result and helps you choose a model for your laptop.

## Two ways to use Kinglet

The main use is to analyse existing recordings on a computer.
You can also try Kinglet on a small board that listens through its own microphone.
The board uses Kinglet XS, the smallest model in the same family.
The kit is a proof of concept and, for now, a desk toy. [Kinglet on a microcontroller](microcontroller.md)

## From a recording to a row in a table

Give Kinglet a folder of audio files. It checks each recording in five-second sections called **windows**.
One row in the results describes one species or one **sound group** in one window.
A sound group combines related sounds, such as rain and wind.
The **score** is the probability, from 0 to 1, that the model assigns to that sound.

Here are five columns from one row for the Polish demo recording.

| `file` | `start_s` | `end_s` | `common_name` | `score` |
|---|---|---|---|---|
| `BIAL_20210420_071504_0-20s.flac` | 0.0 | 5.0 | Common Chiffchaff | 0.624 |

Kinglet gave Common Chiffchaff a score of 0.624. To check it, listen from 0 to 5 seconds.

You can also save an **embedding**, a list of 1,536 numbers describing a window.
Compare embeddings to find more calls like one you choose.

## How Kinglet recognises sounds

Kinglet's three small models learned from Google's bird-sound model, Perch 2.0.
They give similar answers for the same recording.
They analyse recordings much faster than Perch 2.0 on a laptop without a graphics card.

A **class** is a species or a kind of sound.
Kinglet gives scores for the same 14,795 classes as Perch 2.0.
These include birds, frogs, insects, mammals and everyday sounds.
Kinglet also reports sound groups for human voices, vehicles, rain and wind, gunshots and domestic animals.

## Choose a model

Start with `s`. Choose `xs` for speed or `b` for accuracy.
All three give the same kinds of results.

WABAD is a collection of field recordings from 72 sites on six continents.
Accuracy measures how well windows containing a species rank above windows where it is absent.
Each species counts equally in the average. Higher values are better.

| Model | Hours of audio per hour on a 2018 laptop | WABAD accuracy (Perch 2.0 scored 0.291) |
|---|---|---|
| `s` (default) | 307 | 0.269 |
| `xs` | 565 | 0.259 |
| `b` | 158 | 0.283 |

The first download is about 130–140 MB per model.

The speed test includes reading the recording, dividing it into windows and analysing them.
The laptop used an Intel Core i7-8565U processor with four tasks running in parallel.

The [model card](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md) gives the full results.

## If you have used BirdNET

Kinglet can write a species table with the same columns as BirdNET-Analyzer.
The `Confidence` column contains Kinglet scores.
Listen to sample detections to choose a separate minimum score for Kinglet. [Checking detections and thresholds](checking-detections.md)

## Limits

- Kinglet generally scores below Perch 2.0 in accuracy tests. Model `b` comes closest overall.
- A **species list** names the species you want Kinglet to report. Include every species you might hear. Species missing from your list will never appear as species detections.
- Kinglet detects clear voices. It misses about half the audible voices in WABAD. Use a separate voice detector when privacy matters.
- The rain and wind group and the vehicle group miss most quiet sounds. Listen to check detections from both groups.
- WABAD and BirdSet, another collection of field recordings, cover only some regions and species. Elsewhere, accuracy depends on what Perch 2.0 learned. The tests included few species that had no training recordings.
- Kinglet skips an incomplete window at the end of a recording, up to the last five seconds. If the whole recording is shorter than five seconds, Kinglet adds silence to fill one window.

## Licence and code

Kinglet is free software under the [Apache License 2.0](https://github.com/0kam/kinglet/blob/main/LICENSE).
The code is on [GitHub](https://github.com/0kam/kinglet).

## Glossary

| Word | Meaning |
|---|---|
| Window | The section of a recording Kinglet analyses at one time. |
| Score | The probability the model gives a species or sound group, from 0 to 1. |
| Species list | The species you want Kinglet to report at your site. |
| Sound group | Related sounds that Kinglet reports together, such as rain and wind. |
| Embedding | A list of 1,536 numbers describing the sound in a window. |
| Model | The part of Kinglet that learned to recognise sounds. |

**Next:** [Your first analysis](first-analysis.md)
