"""Download and clean daily prices: every NSE-listed equity (point-in-time universe)
and, for comparison, the current NIFTY 500 constituents.

Source: Yahoo Finance via yfinance (dividend- and split-adjusted closes).
Universe: NSE's current NIFTY 500 list (data/ind_nifty500list.csv). Using today's
list for the past introduces survivorship bias; see README "Caveats".
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
START = "2010-01-01"
BENCHMARKS = {"^CRSLDX": "NIFTY500_PRICE", "^NSEI": "NIFTY50_PRICE"}

# A one-day move beyond this that fully reverses the next day is treated as a bad tick.
SPIKE_THRESHOLD = 0.40


def load_universe() -> list[str]:
    df = pd.read_csv(DATA / "ind_nifty500list.csv")
    df = df[df["Series"].str.strip() == "EQ"]
    return sorted(df["Symbol"].str.strip() + ".NS")


def download(refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices_path = DATA / "prices.parquet"
    bench_path = DATA / "benchmarks.parquet"
    if prices_path.exists() and bench_path.exists() and not refresh:
        return pd.read_parquet(prices_path), pd.read_parquet(bench_path)

    tickers = load_universe()
    raw = yf.download(tickers, start=START, auto_adjust=True, progress=False, threads=True)["Close"]
    raw = raw.dropna(axis=1, how="all")
    bench = yf.download(list(BENCHMARKS), start=START, auto_adjust=True, progress=False)["Close"]
    bench = bench.rename(columns=BENCHMARKS)

    raw.to_parquet(prices_path)
    bench.to_parquet(bench_path)
    return raw, bench


def load_all_nse() -> list[str]:
    df = pd.read_csv(DATA / "EQUITY_L.csv")
    df.columns = df.columns.str.strip()
    return sorted(df["SYMBOL"].str.strip() + ".NS")


def download_broad(refresh: bool = False, batch: int = 200) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Close and volume for every NSE-listed equity (used to build a point-in-time universe).

    Stocks delisted before today are absent from both NSE's list and Yahoo, so a small
    survivorship bias remains; see README.
    """
    close_path, vol_path = DATA / "broad_close.parquet", DATA / "broad_volume.parquet"
    if close_path.exists() and vol_path.exists() and not refresh:
        return pd.read_parquet(close_path), pd.read_parquet(vol_path)

    tickers = load_all_nse()
    closes, vols = [], []
    for i in range(0, len(tickers), batch):
        chunk = yf.download(tickers[i : i + batch], start=START, auto_adjust=True, progress=False, threads=True)
        closes.append(chunk["Close"])
        vols.append(chunk["Volume"])
    close = pd.concat(closes, axis=1).dropna(axis=1, how="all")
    vol = pd.concat(vols, axis=1).reindex(columns=close.columns)
    close.to_parquet(close_path)
    vol.to_parquet(vol_path)
    return close, vol


def clean(prices: pd.DataFrame, requested: int) -> tuple[pd.DataFrame, dict]:
    """Remove single-day spikes that fully reverse, and report what was changed.

    `requested` is the number of tickers asked of Yahoo for this price frame."""
    px = prices.copy()
    rets = px.pct_change(fill_method=None)
    nxt = rets.shift(-1)
    spike_up = (rets > SPIKE_THRESHOLD) & (nxt < -SPIKE_THRESHOLD / (1 + SPIKE_THRESHOLD))
    spike_dn = (rets < -SPIKE_THRESHOLD / (1 + SPIKE_THRESHOLD)) & (nxt > SPIKE_THRESHOLD)
    bad = spike_up | spike_dn
    px = px.mask(bad).ffill(limit=1)

    report = {
        "tickers_requested": requested,
        "tickers_with_data": prices.shape[1],
        "bad_ticks_removed": int(bad.values.sum()),
        "tickers_with_bad_ticks": int(bad.any().sum()),
        "first_date": str(px.index.min().date()),
        "last_date": str(px.index.max().date()),
        "tickers_with_history_from_2011": int(px.loc[:"2011-01-31"].notna().any().sum()),
    }
    return px, report


if __name__ == "__main__":
    p, b = download(refresh=True)
    _, rep = clean(p, requested=len(load_universe()))
    for k, v in rep.items():
        print(f"{k}: {v}")
    print(b.tail(2))
