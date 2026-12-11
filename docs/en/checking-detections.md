# Checking detections and thresholds

Before you report a species, listen to a sample of the sounds Kinglet identified.
Use what you hear to choose a threshold, the lowest score you accept for that species.

## What a score means

A score is a probability between 0 and 1, from the model's point of view.
It is not the chance that the detection is right at your site.
That chance depends on the species, the site and the recorder.

Kinglet keeps a species when its score is at least **0.1**.
The Perch ecosystem uses this value, and the Kinglet evaluations used it too.
It is a starting point, not a rule.

## Listen to a sample

1. Write files that a sound editor can open:

    ```bash
    kinglet analyze recordings/ --species my_species.csv --format kinglet,raven,audacity --out results/
    ```

    `results/` then holds `detections.csv` and, for every recording, a Raven selection table
    (`<recording>.selection.table.txt`) and an Audacity label file (`<recording>.labels.txt`).

2. Open a recording with its file.
   In Audacity: open the recording, then **File > Import > Labels**.
   In Raven: open the recording, then the selection table.

3. For each species, listen to a random sample of detections, for example 20.
   Count how many are right.

4. If too many are wrong, raise the threshold for that species.
   Filter `detections.csv` by `score`, or run again with `--min-score`.
   If too many calls are missed, lower it.

Keep the threshold and the sample with your results, so others can follow your choice.

## Sound groups

Kinglet also reports a few groups of sounds.
Each group has its own fixed threshold, set during development.

| group | threshold | what it catches |
|---|---|---|
| `human_voice` | 0.005 | clear voices, about half the audible voices in WABAD's soundscapes (recordings of the mix of sounds at a place) |
| `gunshot` | 0.0003 | gunshots |
| `domestic_animal` | 0.003 | dogs, cats, chickens and other farm animals |
| `geophony` | 0.1 | rain, wind, thunder, water, fire (provisional) |
| `vehicle` | 0.05 | road traffic, trains, aircraft, boats (provisional) |

- **`human_voice` is not a privacy mask.** It misses about half of the voices you can hear.
  Where privacy matters, add a dedicated voice detector.
- **`geophony` and `vehicle` are provisional.** They catch loud events and miss most quiet ones.
  Use them as hints for review.
- Group rows appear only in the Kinglet table (`--format kinglet`).
  The BirdNET, Raven and Audacity outputs hold species only.
- A sixth group, `other_anthrophony`, has no threshold. It is not written to the table.
  From Python you can read every group score (see [Python API](python-api.md)).

The [model card](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md#sound-groups)
gives the measurements behind these numbers.

**Next:** [Output columns](output-columns.md)
