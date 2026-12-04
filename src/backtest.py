"""Cross-sectional momentum on NIFTY 500 stocks, monthly rebalance, long-only.

Signal at month-end t uses prices up to t only:
    mom(L, skip) = P[t - skip] / P[t - L] - 1
Hold the top-N stocks equal-weighted over month t+1. Costs are charged on
actual turnover (weights drift during the month before rebalancing).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 12
RISK_FREE_ANNUAL = 0.065  # ~Indian 91-day T-bill average, held constant for simplicity


@dataclass(frozen=True)
class Config:
    lookback: int = 12  # months
    skip: int = 1  # months skipped before formation (short-term reversal)
    top_n: int = 30
    cost_per_side: float = 0.0025  # 0.25% each way: STT, stamp, exchange, GST, slippage

    @property
    def label(self) -> str:
        return f"{self.lookback}-{self.skip} top{self.top_n}"


def month_end_prices(daily: pd.DataFrame) -> pd.DataFrame:
    return daily.resample("M").last()


def momentum_signal(monthly: pd.DataFrame, lookback: int, skip: int) -> pd.DataFrame:
    """Signal known at each month-end; NaN where the stock lacks full history."""
    end = monthly.shift(skip)
    start = monthly.shift(lookback)
    sig = end / start - 1
    # Require a price at formation date too (stock must be trading now).
    return sig.where(monthly.notna())


def liquid_universe(
    close: pd.DataFrame, volume: pd.DataFrame, size: int = 500, window: int = 126
) -> pd.DataFrame:
    """Point-in-time universe: at each month-end, the `size` stocks with the highest
    median daily traded value (close x volume) over the trailing `window` trading days.
    Uses only data up to that month-end."""
    traded_value = (close * volume).where(volume > 0)
    liquidity = traded_value.rolling(window, min_periods=window // 2).median()
    monthly_liq = liquidity.resample("M").last()
    ranks = monthly_liq.rank(axis=1, ascending=False, method="first")
    return ranks <= size


def target_weights(signal: pd.DataFrame, top_n: int) -> pd.DataFrame:
    ranks = signal.rank(axis=1, ascending=False, method="first")
    chosen = ranks <= top_n
    counts = chosen.sum(axis=1).replace(0, np.nan)
    return chosen.div(counts, axis=0).fillna(0.0)


def equal_weight_universe(signal: pd.DataFrame) -> pd.DataFrame:
    eligible = signal.notna()
    counts = eligible.sum(axis=1).replace(0, np.nan)
    return eligible.div(counts, axis=0).fillna(0.0)


def simulate(weights: pd.DataFrame, monthly: pd.DataFrame, cost_per_side: float) -> pd.DataFrame:
    """Weights set at month-end t earn returns over month t+1.

    Returns a frame with gross return, cost, net return and turnover per month
    (sum of absolute weight changes, i.e. buys plus sells).
    """
    fwd_raw = monthly.pct_change(fill_method=None).shift(-1)
    has_next_month = fwd_raw.notna().any(axis=1)  # false for the final month-end
    # A held stock with no next-month price (data gap) earns 0; see README caveats.
    fwd = fwd_raw.fillna(0.0)
    w = weights.reindex(columns=monthly.columns, fill_value=0.0)
    gross = (w * fwd).sum(axis=1)

    drifted = w * (1 + fwd)
    drifted = drifted.div(drifted.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    prev = drifted.shift(1).fillna(0.0)
    turnover = (w - prev).abs().sum(axis=1)
    # First trade buys the whole book from cash: turnover 100% (buys only).
    cost = turnover * cost_per_side
    # Cost is paid at month-end t, before the month-t+1 return.
    net = (1 - cost) * (1 + gross) - 1

    out = pd.DataFrame({"gross": gross, "cost": cost, "net": net, "turnover": turnover})
    # Return realised over month t+1 is stamped at t+1.
    out.index = out.index.shift(1, freq="M")
    active = (w.sum(axis=1) > 0) & has_next_month
    return out[active.values]


def _signal(daily: pd.DataFrame, cfg: Config, universe: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    monthly = month_end_prices(daily)
    sig = momentum_signal(monthly, cfg.lookback, cfg.skip)
    if universe is not None:
        sig = sig.where(universe.reindex(index=sig.index, columns=sig.columns, fill_value=False))
    return monthly, sig


def run(
    daily: pd.DataFrame, cfg: Config, universe: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    monthly, sig = _signal(daily, cfg, universe)
    w = target_weights(sig, cfg.top_n)
    return simulate(w, monthly, cfg.cost_per_side), w


def run_equal_weight(daily: pd.DataFrame, cfg: Config, universe: pd.DataFrame | None = None) -> pd.DataFrame:
    monthly, sig = _signal(daily, cfg, universe)
    return simulate(equal_weight_universe(sig), monthly, cfg.cost_per_side)


# ---------------------------------------------------------------- metrics


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def stats(returns: pd.Series, bench: pd.Series | None = None) -> dict:
    r = returns.dropna()
    years = len(r) / PERIODS_PER_YEAR
    cagr = (1 + r).prod() ** (1 / years) - 1
    vol = r.std() * np.sqrt(PERIODS_PER_YEAR)
    rf_m = (1 + RISK_FREE_ANNUAL) ** (1 / PERIODS_PER_YEAR) - 1
    excess = r - rf_m
    sharpe = excess.mean() / r.std() * np.sqrt(PERIODS_PER_YEAR) if r.std() > 0 else np.nan
    out = {
        "start": r.index.min().strftime("%Y-%m"),
        "end": r.index.max().strftime("%Y-%m"),
        "months": len(r),
        "CAGR": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "max_dd": max_drawdown(r),
    }
    if bench is not None:
        b = bench.reindex(r.index).dropna()
        rr = r.reindex(b.index)
        beta, alpha_m = np.polyfit(b - rf_m, rr - rf_m, 1)
        active = rr - b
        out.update(
            {
                "beta": beta,
                "alpha_ann": (1 + alpha_m) ** PERIODS_PER_YEAR - 1,
                "tracking_err": active.std() * np.sqrt(PERIODS_PER_YEAR),
                "info_ratio": active.mean() / active.std() * np.sqrt(PERIODS_PER_YEAR),
                "hit_rate_vs_bench": float((active > 0).mean()),
            }
        )
    return out


# ---------------------------------------------------------------- walk-forward


def walk_forward(
    daily: pd.DataFrame,
    grid: list[Config],
    first_oos_year: int,
    min_train_months: int = 36,
    universe: pd.DataFrame | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Each January, pick the config with the best net Sharpe on all data before it,
    and trade that config for the calendar year. Returns the stitched out-of-sample
    net return series and the selection log."""
    results = {cfg: run(daily, cfg, universe)[0]["net"] for cfg in grid}
    last_year = max(s.index.max().year for s in results.values())
    pieces, log = [], []
    for year in range(first_oos_year, last_year + 1):
        cutoff = pd.Timestamp(f"{year - 1}-12-31")
        scores = {}
        for cfg, s in results.items():
            train = s[s.index <= cutoff]
            if len(train) >= min_train_months:
                scores[cfg] = stats(train)["sharpe"]
        best = max(scores, key=scores.get)
        test = results[best][results[best].index.year == year]
        pieces.append(test)
        log.append(
            {
                "year": year,
                "chosen": best.label,
                "train_sharpe": scores[best],
                "oos_return": float((1 + test).prod() - 1),
            }
        )
    return pd.concat(pieces), pd.DataFrame(log)
