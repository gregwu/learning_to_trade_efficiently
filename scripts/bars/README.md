# The method on one-minute bars

A rebuild of the paper's three arms on one-minute trade bars (Alpaca SIP), for a machine without the licensed
one-second quotes, CRSP and WRDS data. **It is not a reproduction of the paper's Sharpe ratios** and its numbers are not
comparable with them: other data, other years, a shorter history, smaller models, no quotes.

| file | what |
|---|---|
| `build_data.py` | the bars, the universe and the modelled spread -> `data/bars/` |
| `run.py` | one walk-forward fold: encoder, World Model, Frozen Return, Supervised, and a Simple baseline |
| `report.py` | the test folds side by side, with day-bootstrap intervals |
| `export_indicator.py` | the World Model as one score a stock and window, and what it was worth out of sample |
| `serve_indicator.py`, `world-model.service` | those scores over HTTP (127.0.0.1:8795) for a price chart |

```bash
python scripts/bars/build_data.py --cache <alpaca_1m> --meta meta.csv --spreads spreads.csv
python scripts/bars/run.py --fold val --seeds 0              # settings are looked at here alone
python scripts/bars/run.py --fold test1 --seeds 0 1 2        # and test2
python scripts/bars/report.py
python scripts/bars/export_indicator.py --fold test1 --seed 0
python scripts/bars/serve_indicator.py --check               # the served scores against the GPU run's
```

## What differs from the paper

- **Data**: October 2024 to October 2026, minute open / high / low / close / volume / trades. No bid, ask or book sizes.
- **Universe**: stocks in the bar cache for every month of the span. Months are also cached because a stock gapped in
  them, so "cached that month" would leak the month's moves. Requiring all of them needs a stock to be alive at the
  end: some survivorship bias is left. A stock-day is in it with $10M a day and 20% of the minutes traded over the 20
  days before, and a previous close of $5 (split-adjusted). There is no market-value filter.
- **Trade**: in at the first print from the window's second minute on, out at its last print, hedged with SPY.
- **Cost**: a share of a MODELLED quoted spread: a regression on price, dollar volume and volatility fitted to 278
  stocks' order-book snapshots of December 2026 (cross-validated R2 0.82), applied to the whole span, at least one cent.
- **Views**: 15 bars in 8 buckets; the encoder has 3 layers of width 96, the transformers 3 of 192.
- **Copies**: starts are shifted by 1-14 whole minutes, so there are 14 distinct copies at most.

`data/market_holidays.csv` follows the bond market's calendar in 2024-2025 (New Year's Eve short, Columbus and Veterans
Day closed). The sessions here are the days SPY traded; the file is read only for later dates.
