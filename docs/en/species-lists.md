# Your own species list

A species list tells Kinglet which species can occur at your site.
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

`JP` is the list of 317 bird species of Japan that comes with the release.
It is downloaded with the model.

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
| `common_name` | the name shown in the BirdNET, Raven and Audacity outputs; also added to the Kinglet table |
| `japanese_name` | written to the `japanese_name` column |
| `vocab_index` | the row of the species in the Perch 2.0 vocabulary; `-1` marks a species it lacks |

**Saving from Excel.** Choose "CSV UTF-8". Other encodings stop Kinglet with a message.

Spaces before and after a name are ignored. A species listed twice is kept once.

**Names must match.** Kinglet looks up each scientific name in the Perch 2.0 vocabulary.
A name that differs, for example an older or newer name of the same species, is not found.
Kinglet then warns:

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
eBird names are newer than the Perch 2.0 vocabulary, so some species may not be found.
Kinglet lists them.

## Lists for microcontrollers

`kinglet build-pack` writes a folded model output as a file.
You need it only for small devices such as microcontrollers (`--compact`),
or to keep using a pack you built with Kinglet v0.4.
On a computer, `--species` is simpler and gives the same result.
