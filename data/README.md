# Data

Market data are published by the Australian Energy Market Operator
(AEMO) and used under its copyright permissions, which allow use for
any purpose with attribution
(https://aemo.com.au/privacy-and-legal-notices/copyright-permissions).
They are downloaded with NEMOSIS (UNSW Collaboration on Energy and
Environmental Markets, https://www.github.com/UNSW-CEEM/NEMOSIS).
AEMO's pre-dispatch forecasts are downloaded directly from the same
archive. The code is in `batsim.data`.

## Processed inputs

The processed hourly inputs are committed in `processed/`, so the
tests and the study run without downloading anything:

| File | Contents |
| --- | --- |
| `hourly_inputs.csv` | Hourly demand, interchange, wind and solar availability and dispatch, thermal and battery dispatch, and prices for South Australia, with the Victorian price, the limits on flows into and out of South Australia over its interconnectors, AEMO's day-ahead forecasts of demand and of wind and solar availability, the prices of reserve capacity (FCAS) to raise and to lower output, the capacity the batteries had enabled for reserves, and the registered capacity of thermal units generating (committed capacity) |
| `units.csv` | Each South Australian unit: its category (wind, solar, battery, thermal, other) and how it was classified, its maximum output and storage capacity, and its first and last dispatch in the data period |
| `coverage.csv` | Per month, the hours expected, the hours with all 12 five-minute intervals, and the share of hours missing for each series |
| `renewable_offers.csv` | For each sampled month, the available wind and solar output offered at each price in their bids |
| `thermal_offers.csv` | For each hour of the sampled months, the thermal capacity offered at or below 0, 100, 300, 1,000 and 5,000 AUD/MWh, and in total |

Only complete hours are kept in `hourly_inputs.csv`. AEMO's unit-level
dispatch archive for September 2025, as downloaded, ends at 04:00 on
30 September, so the remaining 20 hours of that day are dropped.
`coverage.csv` records the gap.

## Rebuilding from scratch

Downloading is only needed to rebuild the data from scratch. All
commands run from the root of the repository.

1. Download AEMO's NEM Registration and Exemption List in a browser
   (AEMO's website blocks scripted downloads) from
   https://www.aemo.com.au/-/media/Files/Electricity/NEM/Participant_Information/NEM-Registration-and-Exemption-List.xls
   and save it as `data/raw/NEM-Registration-and-Exemption-List.xlsx`.
   It is linked from AEMO's registration page,
   https://aemo.com.au/en/energy-systems/electricity/national-electricity-market-nem/participate-in-the-market/registration.
2. Download the market data:

   ```bash
   uv sync --group data
   uv run python scripts/download_data.py
   ```

3. Rebuild the processed files from the extracts:

   ```bash
   uv run python scripts/prepare_inputs.py
   ```

Step 2 downloads several gigabytes into `raw/` (not under version
control) and can take hours. It can be interrupted and restarted;
tables already saved are skipped. Once the extracts are saved, the
NEMOSIS and forecast caches in `raw/nemosis/` and `raw/predispatch/`
can be deleted to free space.
