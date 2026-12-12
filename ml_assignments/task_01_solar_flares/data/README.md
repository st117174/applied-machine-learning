# Saint Petersburg State University (SPbU) · Solar Flare data

## Source and licence

[Solar Flare](https://archive.ics.uci.edu/dataset/89/solar+flare) [Dataset]. (1989). UCI Machine Learning Repository. [DOI 10.24432/C5530G](https://doi.org/10.24432/C5530G). The [field dictionary](flare.names) credits Gary Bradshaw as the donor. UCI distributes the data under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

Both data files and the dictionary match the corresponding entries in the [UCI source archive](https://archive.ics.uci.edu/static/public/89/solar+flare.zip) byte for byte. The archive also contains an index and a note on earlier research. The study preserves the original rows, including repetitions, and stores its splits, predictions and statistics separately in [results](../results).

## Observations and evaluation

The first line of each file gives the observation period. Row numbers in the results start at 1 on the following line. Each record describes one active solar region. Its first ten fields form a categorical profile. The final three fields count C-, M- and X-class flares in that region over the following 24 hours. The response is the C-class count. Both other counts refer to the same future interval and are excluded from the inputs.

| File | Period in the header | Records | Distinct profiles | Role |
|---|---|---:|---:|---|
| [flare.data2](flare.data2) | 19 August – 23 December 1978 | 1,066 | 244 | Primary sample. UCI reports more extensive error correction for this period. |
| [flare.data1](flare.data1) | 13 February – 27 March 1969 | 323 | 157 | Earlier period used as a transfer check in both studies. |

The [1978 split](../results/splits.csv) assigns entire profiles to training (796 records), testing within the represented Zürich classes (227) or testing on class F (43). The [1969 split](../results/archive_split.csv) excludes 71 records from 23 profiles also present anywhere in 1978. The remaining 252 records cover 134 distinct profiles. The [evaluation script](../src/evaluate.py) saves predictions before reading the 1969 response column. Both test sets and the earlier archive have been evaluated in previous studies.

Profile separation applies to the ten recorded codes. The tenth code, area of the largest spot, is always 1 in 1978, so it drops out of the fitted design. In 1969 it equals 2 in 244 of the 252 retained records. Comparing only the first nine fields, 127 retained records match a training profile, 43 match one of the two 1978 test sets and 82 have no match in 1978. The comparison evaluates transfer to an earlier period under different data correction practices. Neither file identifies individual regions or gives a date for each record, so chronological forecasting and independence of observations cannot be established.

## Data quality

All records contain 13 fields. The [1978 checks](../results/profile_quality.csv) confirm the published C-class frequency table. Of the 884 records with zero C-class events, 19 include M- or X-class events. A zero is a measured count. The previous-day activity code 1 means that no event reached the M1 threshold.

The dictionary lists one 1978 record with six M-class events and none with five. The data contain one with five (row 972) and none with six. This discrepancy concerns an excluded response. In 41 records the historical complexity field is coded “no” and the current passage field “yes”. The dictionary gives no rule for reconciling these fields. Both codes are retained as recorded.

## File integrity

Run `shasum -a 256 flare.data1 flare.data2 flare.names` in this directory to verify the source files.

| File | SHA-256 |
|---|---|
| `flare.data1` | `5d278f5ba26a5ee00a19ce930d446e511c6772196e73f6ebc34d668fb4730819` |
| `flare.data2` | `78fdb7a42bfc9c8c3fffc81624b18a700a2e2aeca7a47e3c1f4939c830b41832` |
| `flare.names` | `885e1d5c5e94a1c89c5cf21998bba89f1b7b3ba29b82350c8fddd91ab74654a3` |
