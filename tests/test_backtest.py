import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from backtest import Config, run, target_weights, momentum_signal, month_end_prices  # noqa: E402


@pytest.fixture
def daily() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2012-01-02", "2018-12-31")
    rets = rng.normal(0.0004, 0.02, size=(len(dates), 40))
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=dates,
                        columns=[f"S{i}" for i in range(40)])


def test_no_lookahead(daily: pd.DataFrame) -> None:
    """Scrambling prices after a cutoff must not change any weight or return before it."""
    cfg = Config(lookback=12, skip=1, top_n=10)
    cutoff = pd.Timestamp("2016-06-30")
    base_ret, base_w = run(daily, cfg)

    corrupted = daily.copy()
    after = corrupted.index > cutoff
    rng = np.random.default_rng(1)
    corrupted.loc[after] = corrupted.loc[after].values * rng.uniform(0.2, 5, size=corrupted.loc[after].shape)
    new_ret, new_w = run(corrupted, cfg)

    pd.testing.assert_frame_equal(base_w.loc[:cutoff], new_w.loc[:cutoff])
    pd.testing.assert_frame_equal(base_ret.loc[:cutoff], new_ret.loc[:cutoff])


def test_weights_sum_to_one_and_pick_top_n(daily: pd.DataFrame) -> None:
    monthly = month_end_prices(daily)
    sig = momentum_signal(monthly, 12, 1)
    w = target_weights(sig, 10)
    live = w.sum(axis=1) > 0
    assert np.allclose(w[live].sum(axis=1), 1.0)
    assert ((w[live] > 0).sum(axis=1) == 10).all()
    # Holdings are exactly the 10 highest signals.
    t = sig.dropna(how="all").index[5]
    assert set(sig.loc[t].nlargest(10).index) == set(w.loc[t][w.loc[t] > 0].index)


def test_signal_needs_full_history(daily: pd.DataFrame) -> None:
    monthly = month_end_prices(daily)
    sig = momentum_signal(monthly, 12, 1)
    assert sig.iloc[:12].isna().all().all()
    assert sig.iloc[12].notna().all()


def test_costs_reduce_returns(daily: pd.DataFrame) -> None:
    free, _ = run(daily, Config(top_n=10, cost_per_side=0.0))
    costly, _ = run(daily, Config(top_n=10, cost_per_side=0.005))
    assert (costly["net"] <= free["net"] + 1e-12).all()
    assert costly["turnover"].iloc[0] == pytest.approx(1.0)


def test_universe_has_no_lookahead(daily: pd.DataFrame) -> None:
    from backtest import liquid_universe

    rng = np.random.default_rng(2)
    volume = pd.DataFrame(rng.integers(1_000, 100_000, size=daily.shape), index=daily.index, columns=daily.columns)
    cutoff = pd.Timestamp("2015-03-31")
    base = liquid_universe(daily, volume, size=15)
    vol2 = volume.copy()
    vol2.loc[vol2.index > cutoff] *= rng.integers(1, 1000, size=vol2.loc[vol2.index > cutoff].shape)
    pd.testing.assert_frame_equal(base.loc[:cutoff], liquid_universe(daily, vol2, size=15).loc[:cutoff])
    assert (base.iloc[6:].sum(axis=1) == 15).all()
