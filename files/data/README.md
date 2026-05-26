# English-Spanish Dataset

This assignment uses the first 20,000 short English-Spanish sentence pairs from the ManyThings English-Spanish export, which is selected from the Tatoeba Project.

- Source page: https://www.manythings.org/anki/
- Archive used: https://www.manythings.org/anki/spa-eng.zip
- Date in downloaded archive: 2026-02-13
- License: CC BY 2.0 France, as noted by Tatoeba/ManyThings

Files:

- `english.txt`: one English sentence per line
- `spanish.txt`: matching Spanish sentence per line
- `attribution.txt`: per-line attribution from the original export
- `manythings_about.txt`: original `_about.txt` from the downloaded archive

The notebook trains on a configurable subset of these files by default so that runtime stays reasonable on Google Colab or USC CARC.
