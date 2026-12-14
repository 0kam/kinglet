# Your own species list

A species list tells Kinglet which species can occur at your site.
You can make one in a spreadsheet and use it when you analyse your recordings.
Kinglet then reports only those species.

## Why a list helps

Kinglet knows 14,795 classes from all over the world.
Without a list, it can report a species from another continent
that sounds like one of yours.
A list removes these mistakes. It does not change the scores of the listed species.

## The list that comes with Kinglet

```bash
kinglet analyze recordings/ --species JP
```

`JP` is the list of 317 bird species of Japan. It comes with Kinglet.
It holds scientific names and codes only; for Japanese names, add `--names ja` (see [Common names](#common-names)).

## Make your own list

A list is a CSV file. Only one column is required: `scientific_name`.

```text
scientific_name,common_name
Turdus philomelos,Song Thrush
Phylloscopus collybita,Common Chiffchaff
Erithacus rubecula,European Robin
```

```bash
kinglet analyze recordings/ --species my_species.csv
```

Optional columns:

| column | what it does |
|---|---|
| `ebird_code` | a short code, written to the `label` column (else the scientific name is used) |
| `common_name` | your own name for the species; it replaces the name Kinglet would give (see [Common names](#common-names)) |
| `japanese_name` | written to the `japanese_name` column (Kinglet does not fill this column itself) |
| `vocab_index` | the row of the species in the Perch 2.0 vocabulary; `-1` marks a species it lacks |

**Saving from Excel.** Choose "CSV UTF-8". Other encodings stop Kinglet with a message.

Spaces before and after a name are ignored. A species listed twice is kept once.

The Python package on PyPI (0.5.0) looks for the scientific name in the Perch 2.0 vocabulary.
The [regional board build](board-region.md) also checks a table of 78 reviewed name changes.
For example, *Schoeniclus schoeniclus* matches the model class *Emberiza schoeniclus*.
The kit keeps the original name and ID in `species.csv` and lists the model name in `class_name`.
Check species splits separately. On a computer, a missing class produces a warning.

```text
WARNING: 1 species are not in the model's vocabulary and are never detected: macbus1
```

Check the spelling, or try the other name of the species.
A species that the vocabulary does not have can never be detected.

## A list from eBird

eBird can give the species list of any country or region.
You need a free eBird API key from <https://ebird.org/api/keygen>.

```bash
kinglet analyze recordings/ --species ebird:US-CA --ebird-key YOUR_KEY
```

You can also set the key once, in the environment variable `EBIRD_API_KEY`.
Kinglet saves the list it received next to the output, as `kinglet_detections.species.csv`.
Edit it and use it again with `--species`.

## Common names

Kinglet adds a common name to every species it reports:
in the last column of the Kinglet table (`common_name`),
and in the name field of the BirdNET, Raven and Audacity outputs.

By default the names are in English. They come with Kinglet.
Other languages come from a separate file, which Kinglet downloads the first time you ask for a language.
For Japanese names, run this command.

```bash
kinglet analyze recordings/ --species JP --names ja
```

If you already have the names file, give its path with `--names-file`. This example asks for German names.

```bash
kinglet analyze recordings/ --names de --names-file kinglet-names-v1.csv.gz
```

The file is kept in the same folder as the models (`kinglet download` does not fetch it).
Where the file has no name in your language for a species, Kinglet gives the English name.
If the file cannot be downloaded, Kinglet says so in one line and uses English names.

Kinglet uses the row's `common_name` if you supply one. Otherwise, it looks up the row's `scientific_name`
in the names table. If the table has no name for that label, Kinglet uses the name at `vocab_index` when available.

### Japanese names with the `JP` list

The Japanese names come from the names file, not from the Check-list of Japanese Birds.
For a few species of the `JP` list they differ from the names used in Japan:

| scientific name in the list | name shown | name in Japan |
|---|---|---|
| *Anthus rubescens* | アメリカタヒバリ | タヒバリ |
| *Hirundo tahitica* | タヒチツバメ | リュウキュウツバメ |
| *Saxicola stejnegeri* | シベリアノビタキ | ノビタキ |
| *Anser fabalis* | オオヒシクイ | ヒシクイ |
| *Columba livia* | カワラバト | カワラバト（ドバト） |

*Butorides striata* (ササゴイ) has no Japanese name in the file and is shown in English.
*Phoebastria albatrus* (アホウドリ) is not among the model's classes and is never detected.
The model has one class for the two pheasants of the list.
Kinglet reports it as *Phasianus versicolor* (キジ) and warns that `rinphe1` (*P. colchicus*) was "listed more than once, kept once".
To show your own names, add a `common_name` column to a copy of the list.

Some classes have no common name, for example many insects and frogs. Their `common_name` is empty,
and the other formats show the scientific name instead.

**Where the names come from.**

- English: bird names from the [IOC World Bird List](https://www.worldbirdnames.org) v15.2
  (Gill, Donsker & Rasmussen, CC BY 3.0); other animals from [Wikidata](https://www.wikidata.org) (CC0);
  sound classes from their FSD50K names. The English table is part of Kinglet (Apache-2.0); the credits are in
  the `NOTICE` file.
- Other languages: adapted from *BirdNET+ Taxonomy v0.5-Nov2026, https://birdnet.cornell.edu/taxonomy,
  CC BY-SA 4.0*. This file is not part of Kinglet and not under Kinglet's licence: it has its own licence,
  CC BY-SA 4.0, written at the top of the file. If you pass the file on, or a changed copy of it,
  keep that licence and the credit line.

## Lists for microcontrollers

A **pack** is a file that tells Kinglet how to score your species list.
`kinglet build-pack` writes this file. The output is **folded** to match the list. Species outside the list go into “other”.
Use `--compact` to make a smaller pack for a microcontroller. You can also use packs made with Kinglet v0.4.
On a computer, pass your list with `--species`.

For the board, [choose a ready-made kit for your region](board-kit.md#region-kits). If your region has no kit or you want to edit the list, [build the firmware and model for your list](board-region.md).

**Next:** [Checking detections and thresholds](checking-detections.md)
