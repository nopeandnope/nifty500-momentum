"""Run the full study and write results/ (tables + charts).

Main universe: point-in-time "NIFTY 500-like" set = the 500 most-traded NSE stocks
each month (trailing 6-month median traded value), built from all currently listed
NSE equities. The naive version (today's NIFTY 500 list applied to the past) is run
as a comparison to show how much survivorship bias inflates results.
"""
import itertools
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from backtest import (  # noqa: E402
    Config,
    liquid_universe,
    run,
    run_equal_weight,
    stats,
    walk_forward,
)
from data import clean, download, download_broad, load_all_nse, load_universe  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

IS_END = "2018-12-31"  # fixed split: in-sample to 2018, out-of-sample 2019 onwards
FIRST_WF_YEAR = 2015
GRID = [
    Config(lookback=lb, skip=sk, top_n=n)
    for lb, sk, n in itertools.product([3, 6, 9, 12], [0, 1], [20, 30, 50])
]
HEADLINE = Config()  # 12-1, top 30, 0.25% per side
PCT = {"CAGR", "vol", "max_dd", "alpha_ann", "tracking_err", "hit_rate_vs_bench"}


def fmt(d: dict) -> dict:
    return {k: (f"{v:.1%}" if k in PCT else round(v, 2) if isinstance(v, float) else v) for k, v in d.items()}


def yearly(r: pd.Series) -> pd.Series:
    return (1 + r).groupby(r.index.year).prod() - 1


def main() -> None:
    # ---- data
    close_raw, volume = download_broad()
    close, dq = clean(close_raw, requested=len(load_all_nse()))
    volume = volume.reindex_like(close)
    universe = liquid_universe(close, volume, size=500)
    naive_raw, bench_daily = download()
    naive, _ = clean(naive_raw, requested=len(load_universe()))
    bench_m = bench_daily.resample("M").last().pct_change()

    # ---- headline: point-in-time universe
    mom, weights = run(close, HEADLINE, universe)
    ew = run_equal_weight(close, HEADLINE, universe)
    idx = mom.index
    ew = ew.reindex(idx)
    n500 = bench_m["NIFTY500_PRICE"].reindex(idx)

    # ---- naive: today's constituents, for comparison
    mom_naive, _ = run(naive, HEADLINE)
    ew_naive = run_equal_weight(naive, HEADLINE).reindex(mom_naive.index)

    table = {
        "Momentum 12-1 top30, net (point-in-time universe)": stats(mom["net"], ew["net"]),
        "Momentum 12-1 top30, gross (point-in-time)": stats(mom["gross"], ew["gross"]),
        "Equal-weight universe, net (point-in-time)": stats(ew["net"]),
        "NIFTY 500 index (price only, no dividends)": stats(n500),
        "NAIVE momentum (today's NIFTY 500 list), net": stats(mom_naive["net"], ew_naive["net"]),
        "NAIVE equal-weight (today's NIFTY 500 list)": stats(ew_naive["net"]),
    }
    headline = pd.DataFrame({k: fmt(v) for k, v in table.items()}).T
    headline.to_csv(OUT / "headline.csv")

    turnover_annual = mom["turnover"].iloc[1:].mean() * 12
    years = len(mom) / 12
    cost_drag = (1 + mom["gross"]).prod() ** (1 / years) - (1 + mom["net"]).prod() ** (1 / years)

    # ---- cost sensitivity
    cost_rows = []
    for c in [0.0, 0.0025, 0.005, 0.01]:
        r, _ = run(close, Config(cost_per_side=c), universe)
        cost_rows.append({"cost_per_side": f"{c:.2%}", **fmt(stats(r["net"], ew["net"].reindex(r.index)))})
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(OUT / "cost_sensitivity.csv", index=False)

    # ---- fixed split over 24 variants
    split_rows = []
    for cfg in GRID:
        r, _ = run(close, cfg, universe)
        ins, oos = r["net"].loc[:IS_END], r["net"].loc[IS_END:].iloc[1:]
        e_oos = ew["net"].reindex(oos.index)
        split_rows.append(
            {
                "config": cfg.label,
                "IS_sharpe": stats(ins)["sharpe"],
                "OOS_sharpe": stats(oos)["sharpe"],
                "IS_CAGR": stats(ins)["CAGR"],
                "OOS_CAGR": stats(oos)["CAGR"],
                "OOS_excess_CAGR_vs_EW": stats(oos)["CAGR"] - stats(e_oos)["CAGR"],
                "OOS_max_dd": stats(oos)["max_dd"],
                "annual_turnover": r["turnover"].iloc[1:].mean() * 12,
            }
        )
    split = pd.DataFrame(split_rows).sort_values("IS_sharpe", ascending=False)
    split.to_csv(OUT / "is_vs_oos_grid.csv", index=False, float_format="%.4f")
    rank_corr = split["IS_sharpe"].rank().corr(split["OOS_sharpe"].rank())
    beats_ew_oos = int((split["OOS_excess_CAGR_vs_EW"] > 0).sum())

    # ---- expanding-window walk-forward
    wf, wf_log = walk_forward(close, GRID, FIRST_WF_YEAR, universe=universe)
    wf_log.to_csv(OUT / "walk_forward_log.csv", index=False, float_format="%.4f")

    # ---- calendar years
    cal = pd.DataFrame(
        {
            "momentum_net": yearly(mom["net"]),
            "equal_weight_net": yearly(ew["net"]),
            "nifty500_price": yearly(n500.dropna()),
        }
    )
    cal["momentum_minus_ew"] = cal["momentum_net"] - cal["equal_weight_net"]
    cal.to_csv(OUT / "calendar_years.csv", float_format="%.4f")

    # ---- worst months for momentum vs EW (momentum crashes)
    rel = (mom["net"] - ew["net"]).sort_values()
    worst = pd.DataFrame({"momentum": mom["net"], "equal_weight": ew["net"], "difference": rel}).loc[rel.index[:5]]
    worst.to_csv(OUT / "worst_relative_months.csv", float_format="%.4f")

    # ---- robustness: larger/more liquid universe, and capping extreme stock-months
    robust_rows = []
    for size in [200, 500]:
        u = liquid_universe(close, volume, size=size)
        r, _ = run(close, HEADLINE, u)
        e = run_equal_weight(close, HEADLINE, u).reindex(r.index)
        robust_rows.append({"variant": f"top {size} by liquidity", **fmt(stats(r["net"], e["net"]))})
        robust_rows.append({"variant": f"  equal-weight top {size}", **fmt(stats(e["net"]))})
    monthly_px = close.resample("M").last()
    fwd = monthly_px.pct_change(fill_method=None).shift(-1)
    held = fwd.where(weights > 0).stack()
    cap = float(held.quantile(0.99))
    capped = (weights * fwd.clip(upper=cap).fillna(0)).sum(axis=1)
    capped = capped[(weights.sum(axis=1) > 0) & fwd.notna().any(axis=1)]
    capped.index = capped.index.shift(1, freq="M")
    capped_net = (1 - mom["cost"].values) * (1 + capped.values) - 1
    robust_rows.append(
        {"variant": f"top 500, best 1% of stock-months capped at +{cap:.0%}",
         **fmt(stats(pd.Series(capped_net, index=capped.index), ew["net"]))}
    )
    robust = pd.DataFrame(robust_rows)
    robust.to_csv(OUT / "robustness.csv", index=False)

    # ---- charts
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for label, s in [
        ("Momentum 12-1, top 30, after costs", mom["net"]),
        ("Equal-weight, same point-in-time universe", ew["net"]),
        ("NIFTY 500 index (price only)", n500),
        ("Naive momentum on today's NIFTY 500 list", mom_naive["net"].reindex(idx)),
    ]:
        style = {"ls": ":", "color": "grey"} if label.startswith("Naive") else {}
        ax.plot((1 + s.fillna(0)).cumprod(), label=label, **style)
    ax.set_yscale("log")
    ax.set_title(f"Growth of 1 rupee, {idx[0]:%b %Y} to {idx[-1]:%b %Y} (log scale)")
    ax.axvline(pd.Timestamp(IS_END), color="grey", ls="--", lw=0.8)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "equity_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.2))
    for label, s in [("Momentum", mom["net"]), ("Equal-weight", ew["net"])]:
        w = (1 + s).cumprod()
        ax.plot(w / w.cummax() - 1, label=label)
    ax.set_title("Drawdown from previous peak")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "drawdown.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(split["IS_sharpe"], split["OOS_sharpe"])
    for _, row in split.iterrows():
        ax.annotate(row["config"], (row["IS_sharpe"], row["OOS_sharpe"]), fontsize=6)
    ax.set_xlabel("Sharpe 2011-2018 (in-sample)")
    ax.set_ylabel("Sharpe 2019-2026 (out-of-sample)")
    ax.set_title(f"24 variants, rank correlation {rank_corr:.2f}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "is_vs_oos.png", dpi=150)
    plt.close(fig)

    holdings = (weights > 0).sum(axis=1)
    summary = {
        "data_quality": dq,
        "universe_size_check": int(universe.loc[idx[0]:].sum(axis=1).min()),
        "months": len(idx),
        "period": [str(idx[0].date()), str(idx[-1].date())],
        "avg_holdings": float(holdings[holdings > 0].mean()),
        "annual_turnover_two_way": round(turnover_annual, 2),  # buys plus sells
        "cost_drag_cagr": round(cost_drag, 4),
        "naive_minus_pit_momentum_cagr": round(
            stats(mom_naive["net"])["CAGR"] - stats(mom["net"].reindex(mom_naive.index).dropna())["CAGR"], 4
        ),
        "pit_ew_gross_minus_index_cagr": round(stats(ew["gross"])["CAGR"] - stats(n500.dropna())["CAGR"], 4),
        "naive_ew_minus_index_cagr": round(stats(ew_naive["net"])["CAGR"] - stats(n500.dropna())["CAGR"], 4),
        "is_oos_rank_corr": round(rank_corr, 2),
        "variants_beating_ew_oos": f"{beats_ew_oos}/24",
        "walk_forward": fmt(stats(wf, ew["net"].reindex(wf.index))),
        "fixed_12_1_same_window": fmt(stats(mom["net"].reindex(wf.index), ew["net"].reindex(wf.index))),
        "ew_same_window": fmt(stats(ew["net"].reindex(wf.index))),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(headline.to_string())
    print(cost_df.to_string(index=False))
    print(split.round(3).to_string(index=False))
    print(wf_log.round(3).to_string(index=False))
    print(cal.round(3).to_string())
    print(worst.round(3).to_string())
    print(robust.to_string(index=False))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
