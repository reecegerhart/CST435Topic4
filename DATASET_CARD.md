# Dataset Card: Jena Climate hourly temperature

## Source and licence
Jena Climate, recorded by the Max Planck Institute for Biogeochemistry weather station in Jena, Germany, 2009 to 2016. 14 variables every 10 minutes; this project uses only the air temperature column `T (degC)`. Public research data, redistributed in the Keras datasets bucket (`jena_climate_2009_2016.csv.zip`). It contains no personal information.

## What is stored
`db/load.py` keeps the readings on the hour (minute == 0), drops duplicate timestamps, and keeps the most recent 20,000 hours (about 2.3 years). Each row in the Supabase `sequences` table is `(ts, value in degC, split)`.

| Property | Value |
|---|---|
| Unit of observation | one hourly air temperature |
| Rows | up to 20,000 |
| Split | chronological 70% train / 15% validation / 15% test, never shuffled across time |
| Windows | 48 input hours, target = the reading 24 h after the last input hour |
| Scaling | mean and standard deviation of the **train** split only |
| Missing values | none after hourly subsampling; windows never cross a split boundary |

## Tokenization and sequence representation
There is no vocabulary. A "token" is one real-valued hourly reading. Each window is a fixed-length `[48]` vector of standardized temperatures that the model embeds with a learned `Linear(1, d)`. Because every example is a full window, no padding is needed in training or serving. For shorter histories, `shared.data.pad_window` left-pads to 48 and returns a boolean mask; the attention block gives masked hours exactly zero weight (tested in `tests/test_attention_block.py`).

## Known biases and limits
- One station in central Germany: the model should not be used for other climates.
- 2009 to 2016 only: warming and changed weather patterns since then are not represented.
- Seasonality: with only about 2.3 years loaded, the test split covers a short span of the year, so test MAE depends on the season it lands in.
- Single variable: pressure, humidity, wind and cloud cover are available in the full dataset but unused.

## Synthetic stand-in
`shared.data.make_synthetic_series` generates a Jena-like series (yearly and daily cycles plus AR(1) noise). It is used only by the offline tests and `db.load --synthetic` smoke runs. It is never used for the reported results.
