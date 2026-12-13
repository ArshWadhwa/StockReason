import numpy as np
import pandas as pd
import pytest

from src.modules.common.data_loader import Panel


@pytest.fixture
def aligned_panel():
    dates = pd.bdate_range("2022-01-03", periods=150)
    market = .013*np.sin(np.arange(len(dates))*.75)
    frame = pd.DataFrame({
        "date": dates, "symbol": "ABC", "ret_1d": 1.5*market, "nifty50_ret_1d": market,
        "close": 100*np.cumprod(1+1.5*market), "delivery_pct": np.linspace(20, 70, len(dates)),
        "amihud_illiquidity": np.linspace(0, 1, len(dates)), "hl_spread": np.full(len(dates), .02),
    })
    return Panel(frame)


@pytest.fixture(scope="module")
def synthetic_market():
    from src.modules.common.data_loader import FILE
    rng = np.random.default_rng(204)
    calendar = pd.bdate_range("2018-01-01","2025-06-30")
    n, count = len(calendar), 30
    days = np.repeat(np.arange(n),count)
    names = np.tile(np.arange(count),n)
    market = rng.normal(0,.01,n)
    noise = rng.normal(0,1,(n,count)) * (.008 + .012 * np.cos(np.arange(n)[:,None]/27+np.arange(count))**2)
    values = market[:,None]*(.6+.05*np.arange(count)) + noise
    close=100*np.cumprod(1+values,axis=0)
    data = {column: rng.uniform(.01, 1, len(days)) for column in FILE}
    data.update(date=calendar[days], symbol=[f"TEST{k:02}" for k in names], ret_1d=values.ravel(),
                close=close.ravel(), nifty50_ret_1d=market[days], hl_spread=np.abs(noise).ravel(),
                amihud_illiquidity=(np.abs(values)+.02).ravel(),
                delivery_pct=50+20*np.sin(days/30+names), turnover=1_000_000+names*1000+days)
    return Panel(pd.DataFrame(data))


@pytest.fixture
def run_module(monkeypatch, synthetic_market):
    def run(name):
        from importlib import import_module
        mod = import_module(f"src.modules.{name}.evaluate")
        monkeypatch.setattr(mod, "load", lambda: synthetic_market)
        result = mod.evaluate()
        assert isinstance(result["passed"], bool)
        return result
    return run
