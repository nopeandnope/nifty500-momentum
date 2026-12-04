# Does price momentum work in Indian equities once you remove the easy biases?

[![tests](https://github.com/nopeandnope/nifty500-momentum/actions/workflows/tests.yml/badge.svg)](https://github.com/nopeandnope/nifty500-momentum/actions/workflows/tests.yml) ![Python 3.11](https://img.shields.io/badge/python-3.11-blue)

*Results as of 23 Nov 2026 (Yahoo Finance data).*

A replication of the classic 12-1 cross-sectional momentum factor (Jegadeesh and Titman, 1993) on a NIFTY 500-like universe, February 2011 to November 2026. The aim was not to find the best backtest, but to find out how much of the headline number survives a point-in-time universe, transaction costs and out-of-sample testing.

Built in Python with Claude Code as a coding assistant. All design choices, checks and conclusions are my own.

## Results in one table

Monthly rebalance, top 30 stocks by 12-1 momentum, equal-weighted, long-only, 0.25% cost per side on actual turnover. 190 months (Feb 2011 to 23 Nov 2026).

| Strategy | CAGR | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| **Momentum, point-in-time universe (after costs)** | **28.2%** | 28.3% | 0.81 | -48.7% |
| Equal-weight, same universe (after costs) | 14.4% | 23.3% | 0.43 | -53.1% |
| NIFTY 500 index (price only, no dividends) | 11.2% | 17.0% | 0.34 | -30.0% |
| *Naive momentum on today's NIFTY 500 list* | *43.0%* | *24.8%* | *1.33* | *-29.8%* |

Sharpe uses a constant 6.5% risk-free rate. Against the equal-weight universe the strategy has a beta of 1.05, annualised alpha of 13.1%, tracking error of 14.2% and an information ratio of 0.90.

![Growth of 1 rupee](results/equity_curve.png)

## What I found

1. **Survivorship bias is the biggest error you can make here, and it flatters momentum most.** Testing on today's NIFTY 500 list gives 43% a year. Today's list contains the stocks that rose enough to get into the index, and momentum buys exactly those rising stocks. Equal-weighting today's list beats the real index by 11.6 points a year, which is pure hindsight. Rebuilding the universe point-in-time takes momentum down to 28.2%.

2. **The result is in line with NSE's published momentum indices once the universe matches.** Restricted to the 200 most liquid stocks, the strategy returns 19.2% a year against 12.3% for its equal-weight universe. NSE's Nifty200 Momentum 30 returned 18.9% and the Nifty500 Momentum 50 returned 20.8% over the 15 years to Feb 2026, against 13.2% for the NIFTY 500 (total-return indices, from NSE's 2026 momentum white paper). The extra return in the 500-stock version comes from smaller, less liquid names, which is where costs, circuit limits and capacity bite hardest (see caveats).

3. **The 12-month lookback is robust; shorter lookbacks are not.** I tested 24 variants (lookback 3/6/9/12 months, with and without skipping the latest month, 20/30/50 stocks). In-sample Sharpe (2011-2018) and out-of-sample Sharpe (2019-2026) have a rank correlation of 0.62. All 24 variants beat the equal-weight universe out of sample, and 12-month lookbacks took the top four places in-sample and the top five out of sample. 3-month momentum was worst and traded 13-17 times its book a year (buys plus sells).

   ![In-sample vs out-of-sample](results/is_vs_oos.png)

4. **Walk-forward selection added nothing over the textbook rule.** Re-choosing the best variant each January using only past data (2015-2026) gave 24.2% a year (Sharpe 0.68), against 25.8% (Sharpe 0.72) for simply holding 12-1 top 30 over the same years. The selection picked a 12-month lookback every year (always 12-0, with 20, 30 or 50 stocks). On this evidence, tuning the parameters is not worth it.

5. **Skipping the latest month did not help in India.** In US data, skipping month t avoids short-term reversal. Here 12-0 slightly beat 12-1 in both periods (out-of-sample Sharpe 0.91 vs 0.84 for top 30). I would want to test this on more data before relying on it.

6. **Costs matter but do not kill it.** Turnover (buys plus sells) is about 7.9 times the portfolio a year, or about 3.9 times one-way, so every 0.25% of cost per side removes about 2.5 points of CAGR:

   | Cost per side | CAGR | Sharpe | Information ratio |
   |---|---|---|---|
   | 0% | 30.8% | 0.88 | 1.04 |
   | 0.25% | 28.2% | 0.81 | 0.90 |
   | 0.50% | 25.7% | 0.74 | 0.76 |
   | 1.00% | 20.8% | 0.59 | 0.48 |

7. **It fails at sharp reversals, as momentum does everywhere.** The worst months against the equal-weight universe were May 2014 (election rally, -12.2 points), June 2020 (the post-COVID rebound in beaten-down stocks, -10.7), November 2016 (demonetisation, -9.7), November 2026 so far (-9.2) and February 2016 (-9.0). Calendar years 2016 (-21%) and 2018 (-21%) were the weak ones. The max drawdown (-48.7%, from April 2018 to the March 2020 COVID low) is much deeper than the index's (-30.0%) and only slightly better than the equal-weight universe's (-53.1%).

   ![Drawdowns](results/drawdown.png)

## Method

- **Universe (point-in-time):** every equity currently listed on NSE (2,642 symbols with data). At each month-end, keep the 500 with the highest median daily traded value (close times volume) over the previous 126 trading days (at least 63 days required), using only data available on that date. A stock also needs 12 months of price history to get a signal.
- **Signal:** `mom(L, skip) = P[t - skip] / P[t - L] - 1` on month-end prices. Headline: L = 12, skip = 1.
- **Portfolio:** top 30 by signal, equal weight, rebalanced at month-end close, held one month.
- **Costs:** charged on actual turnover. Weights drift with returns during the month, so turnover is measured against the drifted portfolio, not last month's targets. Turnover is the sum of absolute weight changes (buys plus sells), and each side pays the cost. 0.25% per side covers STT (0.1%), stamp duty, exchange and SEBI fees, GST and an allowance for slippage. Taxes are not modelled.
- **Data:** Yahoo Finance daily closes, adjusted for splits and dividends. A data-quality gate removed 99 one-day spikes (a move of more than 40% that fully reverses the next day) across 16 stocks. The filter looks one day ahead to confirm the reversal; none of the 99 removed ticks falls on a month-end, so no rebalance price is affected. A held stock with no next-month price would be credited 0%; this never happens in the headline run.
- **Tests (`tests/`):** look-ahead tests scramble all prices (and, separately, all volumes) after a cutoff date and check that no weight, return or universe member before the cutoff changes. Other tests check weights, eligibility and costs.

## Caveats (what this does not prove)

- **Residual survivorship bias.** Stocks delisted before today are missing from both NSE's list and Yahoo. Most delisted stocks were losers that momentum would not have held, but momentum did hold some stocks that later collapsed (for example, finance companies in 2018-19). If any of those are missing, the result is overstated by an amount I cannot measure with free data.
- **Circuit limits.** The backtest buys at the closing price. Indian small caps often lock at upper circuit, when there are no sellers. One example in the data is a stock that rose from Rs 14 to Rs 57 in five weeks after a demerger in early 2020. Capping the best 1% of held stock-months at +51% lowers CAGR from 28.2% to 25.7%, so a few extreme names do not drive the result, but execution would be worse than modelled.
- **Capacity.** The bottom of a 500-stock liquidity universe is thin. The 200-stock version (19.2%) is the safer estimate for real money.
- **Benchmark.** The NIFTY 500 series here is the price index; dividends add roughly 1-1.5 points a year. The fair comparison for the factor is the equal-weight universe, which uses the same data and the same biases.
- **One factor, long-only.** No risk management, volatility scaling or crash protection. The drawdowns show why a real implementation would need them.
- November 2026 is a partial month (to the 23rd).

## Data sources

| File | What it is | Source |
|---|---|---|
| `data/EQUITY_L.csv` | All equities currently listed on NSE (symbol, name, series, listing date, ISIN). Defines the broad pool for the point-in-time universe. | National Stock Exchange of India, [nsearchives.nseindia.com/content/equities/EQUITY_L.csv](https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv) |
| `data/ind_nifty500list.csv` | Current NIFTY 500 constituents. Used only for the naive (survivorship-biased) comparison. | NSE Indices Ltd, [niftyindices.com/IndexConstituent/ind_nifty500list.csv](https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv) |
| Daily prices and volumes (not in the repo) | Split- and dividend-adjusted closes and volumes for every symbol above, plus the NIFTY 500 (`^CRSLDX`) and NIFTY 50 (`^NSEI`) price indices. Downloaded by `src/run.py` and cached as `data/*.parquet`. | Yahoo Finance via [yfinance](https://github.com/ranaroussi/yfinance) |

Both NSE files were downloaded on 24 Nov 2026 and are included unchanged so the study can be re-run; they are public reference lists and remain the property of NSE and NSE Indices Ltd. The price data is not redistributed here because of Yahoo's terms; `src/run.py` fetches it on first run. Benchmark figures quoted from NSE's [momentum strategy white paper (2026)](https://www.niftyindices.com/docs/default-source/indices/nifty200-momentum-30/momentum-strategy-whitepaper_2026.pdf) are total-return index values to 27 Feb 2026.

## Run it

```bash
pip install -r requirements.txt   # pinned versions, Python 3.11
python src/run.py        # downloads data on first run (about 10 minutes), then writes results/
python -m pytest tests   # look-ahead and accounting tests
```

Outputs in `results/`: `headline.csv`, `cost_sensitivity.csv`, `is_vs_oos_grid.csv` (all 24 variants), `walk_forward_log.csv`, `calendar_years.csv`, `worst_relative_months.csv`, `robustness.csv`, `summary.json` and the three charts.

## Next steps

1. Compare against NSE's own methodology (volatility-adjusted 6- and 12-month momentum, semi-annual rebalance), to see how much the rebalance frequency costs or earns after costs.
2. Add volatility scaling or a market-trend filter, and check whether it fixes the crash months without fitting to them.
3. Combine momentum with a quality or low-volatility screen, since multi-factor portfolios are where factor PMS strategies actually operate.

---

Ashwin Chellissaryil Shaji - [LinkedIn](https://www.linkedin.com/in/ashwin-chellissaryil-shaji)
