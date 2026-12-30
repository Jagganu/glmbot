"""Stub-based tests for the Kronos strategy (no torch / network needed).

Run: pytest test_kronos_strategy.py   (or: python test_kronos_strategy.py)

Checks:
  1. Registry wiring: 'kronos' listed + buildable without torch.
  2. BUY / SELL / HOLD decision logic vs thresholds.
  3. Per-bar prediction cache (no re-predict within same closed bar).
  4. refresh_every_bars reuses decisions across bars.
  5. Warmup HOLD on short history.
  6. Transient predict failure -> HOLD, not crash.
  7. Param validation rejects bad configs.
  8. `_klines_to_df` shapes/columns/timestamps.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from glmbot.klines import Klines  # noqa: E402
from glmbot.strategies import BUY, HOLD, SELL, REGISTRY, build_strategies  # noqa: E402

assert "kronos" in REGISTRY, "kronos not registered!"
print("OK 1: registry contains 'kronos'")


class FakePredictor:
    """Stands in for KronosPredictor; returns scripted close paths."""

    def __init__(self, mult=1.01, device="fake"):
        self.mult = mult
        self.device = device
        self.calls = 0
        self.last_df_len = None

    def predict(self, df, x_timestamp, y_timestamp, pred_len, T=1.0, top_k=0,
                top_p=0.9, sample_count=1, verbose=True):
        self.calls += 1
        self.last_df_len = len(df)
        last_close = float(df["close"].iloc[-1])
        n = len(y_timestamp)
        # linear path from last_close to last_close * mult
        closes = [last_close * (1 + (self.mult - 1) * (i + 1) / n) for i in range(n)]
        idx = pd.DatetimeIndex(y_timestamp)
        return pd.DataFrame(
            {
                "open": closes,
                "high": [c * 1.001 for c in closes],
                "low": [c * 0.999 for c in closes],
                "close": closes,
                "volume": [1.0] * n,
                "amount": [1.0] * n,
            },
            index=idx,
        )


def make_klines(n=300, start=100.0, drift=0.0, step_ms=15 * 60 * 1000):
    close = [start * (1 + drift) ** i for i in range(n)]
    high = [c * 1.002 for c in close]
    low = [c * 0.998 for c in close]
    opn = [c * (1 - drift / 2) for c in close]
    vol = [10.0 + i % 5 for i in range(n)]
    open_time = [i * step_ms for i in range(n)]
    rows = [
        {"open_time": open_time[i], "open": opn[i], "high": high[i],
         "low": low[i], "close": close[i], "volume": vol[i]}
        for i in range(n)
    ]
    return Klines(rows)


def make_strategy(params=None):
    from glmbot.strategies import KronosStrategy

    p = dict(params or {})
    mult = p.pop("_mult", 1.01)
    s = KronosStrategy(p)
    s._predictor = FakePredictor(mult=mult)
    return s


# --- 2: BUY when forecast above threshold ---
s = make_strategy({"_mult": 1.03, "buy_threshold_pct": 0.5})
sig = s.evaluate("BTCUSDT", make_klines())
assert sig.side == BUY, f"expected BUY, got {sig.side} ({sig.reason})"
print(f"OK 2: BUY -> {sig.reason}")

# --- 3: cache - same bar, no new prediction call ---
calls_before = s._predictor.calls
sig2 = s.evaluate("BTCUSDT", make_klines())
assert sig2.side == BUY and s._predictor.calls == calls_before, "cache miss!"
print("OK 3: same-bar decision cached (no model call)")

# --- 4: SELL when forecast below -threshold ---
s2 = make_strategy({"_mult": 0.95, "sell_threshold_pct": 0.5})
sig = s2.evaluate("ETHUSDT", make_klines())
assert sig.side == SELL, f"expected SELL, got {sig.side} ({sig.reason})"
print(f"OK 4: SELL -> {sig.reason}")

# --- 5: HOLD inside neutral band ---
s3 = make_strategy({"_mult": 1.002, "buy_threshold_pct": 0.5})
sig = s3.evaluate("SOLUSDT", make_klines())
assert sig.side == HOLD, f"expected HOLD, got {sig.side} ({sig.reason})"
assert "neutral" in sig.reason
print(f"OK 5: HOLD -> {sig.reason}")

# --- 6: refresh_every_bars=3 -> bars 2..3 reuse, bar 4 re-predicts ---
s4 = make_strategy({"_mult": 1.02, "refresh_every_bars": 3, "buy_threshold_pct": 0.1})
k1 = make_klines(n=300)
r1 = s4.evaluate("BTCUSDT", k1)
calls_after_first = s4._predictor.calls
k2 = make_klines(n=301)  # +1 bar
r2 = s4.evaluate("BTCUSDT", k2)
assert s4._predictor.calls == calls_after_first, "should reuse (bars_since=1 < 3)"
assert r2.side == HOLD and "cached" in r2.reason, f"expected cached HOLD, got {r2.reason}"
k4 = make_klines(n=303)  # +3 bars
r4 = s4.evaluate("BTCUSDT", k4)
assert s4._predictor.calls == calls_after_first + 1, "should re-predict at +3 bars"
print("OK 6: refresh_every_bars reuse + re-predict timing")

# --- 7: warmup HOLD on short history ---
s5 = make_strategy({"lookback": 300})
sig = s5.evaluate("BTCUSDT", make_klines(n=20))
assert sig.side == HOLD and "warmup" in sig.reason
print("OK 7: warmup HOLD on short history")

# --- 8: transient predict failure -> HOLD, not crash ---
s6 = make_strategy()


class Boom(FakePredictor):
    def predict(self, *a, **kw):
        raise ValueError("GPU OOM (fake)")


s6._predictor = Boom()
sig = s6.evaluate("BTCUSDT", make_klines())
assert sig.side == HOLD and "error" in sig.reason
print("OK 8: transient failure -> HOLD fail-safe")

# --- 9: param validation ---
from glmbot.strategies import KronosStrategy  # noqa: E402

for bad in (
    {"lookback": 600, "max_context": 512},        # lookback > context
    {"horizon_bars": 30, "pred_len": 24},         # horizon > pred_len
    {"buy_threshold_pct": -1},                    # negative threshold
    {"device": "tpu"},                            # invalid device
    {"refresh_every_bars": 0},                    # invalid refresh
    {"top_p": 1.5},                               # invalid top_p
):
    try:
        KronosStrategy(bad)
        raise AssertionError(f"params {bad} should have failed")
    except ValueError:
        pass
print("OK 9: invalid params rejected")

# --- 10: _klines_to_df shapes ---
s7 = make_strategy({"lookback": 100, "pred_len": 12})
k = make_klines(n=300)
df, x_idx, y_idx = s7._klines_to_df(k)
assert list(df.columns) == ["open", "high", "low", "close", "volume", "amount"], df.columns
assert len(df) == 100 and len(x_idx) == 100 and len(y_idx) == 12
assert (y_idx[-1] > x_idx[-1]) and (y_idx[0] > x_idx[-1]), "y must be in the future"
assert not df[["open", "high", "low", "close", "volume"]].isnull().values.any()
step = (y_idx[1] - y_idx[0]).total_seconds()
assert step == 15 * 60, f"y step should be 15min, got {step}s"
print("OK 10: klines->DataFrame conversion correct (100 rows, 12 future stamps, 15m step)")

# --- 11: build_strategies end-to-end (config path) ---
strats = build_strategies(["kronos"], {"kronos": {"pred_len": 12, "horizon_bars": 3}})
assert strats[0].name == "kronos" and strats[0].pred_len == 12
print("OK 11: build_strategies(['kronos']) works from config params")

print("\nALL 11 CHECKS PASSED")
