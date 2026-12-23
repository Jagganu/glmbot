"""Kronos AI strategy: foundation-model K-line forecasts -> BUY/SELL/HOLD.

Wraps `KronosPredictor` (github.com/shiyu-coder/Kronos, weights on HuggingFace
under the `NeoQuasar/` org) as a glmbot strategy. Kronos is a decoder-only
foundation model pre-trained on K-lines from 45+ exchanges; given a window of
historical OHLCV candles it samples a probabilistic forecast of the next
``pred_len`` candles.

How it trades
  1. Feed the last ``lookback`` closed candles (<= max_context, 512 for
     Kronos-small/base) to the model.
  2. Compare the predicted close at ``horizon_bars`` ahead with the last
     actual close -> expected return %.
  3. BUY if expected return >= ``buy_threshold_pct``; SELL if <=
     ``-sell_threshold_pct``; HOLD otherwise (neutral band = noise filter).

Compute economy (predictions are expensive - seconds on GPU, tens of
seconds on CPU):
  - Predictions are cached per (symbol, last closed bar). The live loop calls
    ``evaluate`` several times per candle; only the first call per closed bar
    hits the model.
  - ``refresh_every_bars`` optionally skips bars (reuse the last decision)
    to cut compute on slow devices / long backtests.

Dependencies are loaded lazily: importing/registering this strategy never
touches torch, so light installs (Termux) and `bot.py validate` still work.
The model itself loads on first ``evaluate``.

Config (strategies.kronos):
  model_name:          HF repo id (default NeoQuasar/Kronos-small)
  tokenizer_name:      HF tokenizer id (default NeoQuasar/Kronos-Tokenizer-base)
  device:              auto | cuda | cpu | mps
  max_context:         model context (512 for small/base, 2048 for mini)
  lookback:            candles fed to the model (<= max_context)
  pred_len:            candles to forecast
  horizon_bars:        which predicted bar to trade on (1..pred_len)
  buy_threshold_pct:   expected-return % above which we vote BUY
  sell_threshold_pct:  expected-return % below which we vote SELL
  refresh_every_bars:  re-predict every N closed bars (1 = every bar)
  T, top_p, top_k, sample_count: sampling params (see Kronos README)
  kronos_repo_path:    path to the Kronos repo checkout (contains model/)
                       - also settable via KRONOS_REPO_PATH env var
  clip:                normalization clip (KronosPredictor default 5)

Wiring: the Kronos repo root must be on sys.path (it provides the ``model``
package). Clone it next to glmbot (``git clone
https://github.com/shiyu-coder/Kronos.git``) and leave ``kronos_repo_path``
at its default, or point the config/env var at an existing checkout.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

from .klines import Klines
from .strategies import BUY, HOLD, SELL, Signal, Strategy, StrategyMeta

log = logging.getLogger("glmbot.strategy.kronos")

VALID_DEVICES = ("auto", "cuda", "cpu", "mps")


class KronosStrategy(Strategy):
    """Vote with Kronos's forecast: BUY above threshold, SELL below."""

    name = "kronos"
    meta = StrategyMeta(
        "kronos",
        "Kronos foundation-model K-line forecast: BUY if predicted return "
        "over horizon >= buy_threshold_pct, SELL if <= -sell_threshold_pct.",
        {
            "model_name": "NeoQuasar/Kronos-small (HF repo id)",
            "tokenizer_name": "NeoQuasar/Kronos-Tokenizer-base (HF repo id)",
            "device": "auto (cuda|cpu|mps|auto)",
            "max_context": "512 (model context length)",
            "lookback": "300 (candles fed to model, <= max_context)",
            "pred_len": "24 (forecast horizon in bars)",
            "horizon_bars": "6 (predicted bar to trade on)",
            "buy_threshold_pct": "0.5 (expected % return for BUY)",
            "sell_threshold_pct": "0.5 (expected % drop for SELL)",
            "refresh_every_bars": "1 (re-predict every N closed bars)",
            "T": "1.0 (sampling temperature)",
            "top_p": "0.9 (nucleus sampling)",
            "top_k": "0 (off)",
            "sample_count": "1 (paths averaged; >1 = slower, smoother)",
            "kronos_repo_path": "Kronos (repo checkout with model/ package)",
            "clip": "5 (normalization clip)",
        },
    )

    def __init__(self, params=None):
        super().__init__(params)
        p = self.params
        self.model_name = str(p.get("model_name", "NeoQuasar/Kronos-small"))
        self.tokenizer_name = str(p.get("tokenizer_name", "NeoQuasar/Kronos-Tokenizer-base"))
        self.device = str(p.get("device", "auto")).lower()
        if self.device not in VALID_DEVICES:
            raise ValueError(f"kronos: device must be one of {VALID_DEVICES}, got {self.device!r}")
        self.max_context = int(p.get("max_context", 512))
        self.lookback = int(p.get("lookback", 300))
        self.pred_len = int(p.get("pred_len", 24))
        self.horizon_bars = int(p.get("horizon_bars", 6))
        self.buy_threshold_pct = float(p.get("buy_threshold_pct", 0.5))
        self.sell_threshold_pct = float(p.get("sell_threshold_pct", 0.5))
        self.refresh_every_bars = int(p.get("refresh_every_bars", 1))
        self.T = float(p.get("T", 1.0))
        self.top_p = float(p.get("top_p", 0.9))
        self.top_k = int(p.get("top_k", 0))
        self.sample_count = int(p.get("sample_count", 1))
        self.clip = int(p.get("clip", 5))
        self.kronos_repo_path = str(
            p.get("kronos_repo_path", os.environ.get("KRONOS_REPO_PATH", "Kronos"))
        )

        self._validate_params_kronos()
        # runtime state
        self._predictor = None  # lazy: KronosPredictor, built on first evaluate
        self._cache: dict[str, dict] = {}  # symbol -> {open_time, signal, when, n_pred}

    # ---- config-time validation ----
    def _validate_params_kronos(self) -> None:
        if self.max_context < 8:
            raise ValueError("kronos: max_context must be >= 8")
        if not (8 <= self.lookback <= self.max_context):
            raise ValueError(
                f"kronos: lookback ({self.lookback}) must be within 8..max_context "
                f"({self.max_context})"
            )
        if not (1 <= self.pred_len <= 512):
            raise ValueError("kronos: pred_len must be within 1..512")
        if not (1 <= self.horizon_bars <= self.pred_len):
            raise ValueError(
                f"kronos: horizon_bars ({self.horizon_bars}) must be within 1..pred_len "
                f"({self.pred_len})"
            )
        if self.buy_threshold_pct <= 0 or self.sell_threshold_pct <= 0:
            raise ValueError("kronos: buy/sell thresholds must be > 0")
        if self.refresh_every_bars < 1:
            raise ValueError("kronos: refresh_every_bars must be >= 1")
        if not (0 < self.top_p <= 1.0):
            raise ValueError("kronos: top_p must be within (0, 1]")
        if self.sample_count < 1:
            raise ValueError("kronos: sample_count must be >= 1")
        if self.T <= 0:
            raise ValueError("kronos: T must be > 0")

    # ---- lazy model load ----
    def _ensure_loaded(self):
        """Import torch/Kronos and build KronosPredictor on first use.

        Raises RuntimeError with an actionable message on failure; the caller
        decides whether that is fatal (first call) or transient (later ones).
        """
        if self._predictor is not None:
            return self._predictor
        t0 = time.time()
        try:
            import torch  # noqa: PLC0415  (lazy: keep light installs torch-free)
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "kronos: PyTorch is required (pip install torch). "
                "On Colab it is preinstalled - make sure the runtime has a GPU for speed."
            ) from e

        repo = Path(self.kronos_repo_path)
        if not (repo / "model" / "__init__.py").exists():
            alt = Path(os.environ.get("KRONOS_REPO_PATH", ""))
            if alt.exists() and (alt / "model" / "__init__.py").exists():
                repo = alt
            else:
                raise RuntimeError(
                    f"kronos: Kronos repo not found at '{repo}' (expected a checkout of "
                    "https://github.com/shiyu-coder/Kronos containing model/). Clone it or "
                    "set strategies.kronos.kronos_repo_path / KRONOS_REPO_PATH."
                )
        repo_str = str(repo.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        try:
            from model import Kronos, KronosPredictor, KronosTokenizer  # type: ignore

            # drop the generic 'model' modules from the import cache so other
            # code bases with their own top-level 'model' package are unaffected
            for mod_name in [m for m in sys.modules if m == "model" or m.startswith("model.")]:
                sys.modules.pop(mod_name, None)
        except ImportError as e:
            raise RuntimeError(f"kronos: could not import Kronos model package: {e}") from e

        try:
            tokenizer = KronosTokenizer.from_pretrained(self.tokenizer_name)
            model = Kronos.from_pretrained(self.model_name)
        except Exception as e:
            raise RuntimeError(
                f"kronos: failed to load weights ({self.model_name} / "
                f"{self.tokenizer_name}) from HuggingFace: {e}"
            ) from e

        device = None if self.device == "auto" else self.device
        self._predictor = KronosPredictor(
            model, tokenizer, device=device, max_context=self.max_context, clip=self.clip
        )
        log.info(
            "kronos loaded %s on %s in %.1fs (lookback=%d pred_len=%d)",
            self.model_name,
            getattr(self._predictor, "device", device or "auto"),
            time.time() - t0,
            self.lookback,
            self.pred_len,
        )
        return self._predictor

    # ---- helpers ----
    @staticmethod
    def _candle_ms(k: Klines) -> int:
        """Median spacing of recent open_times (ms); falls back to 15m."""
        times = k.open_time[-min(len(k.open_time), 21):]
        diffs = [b - a for a, b in zip(times, times[1:]) if b - a > 0]
        if not diffs:
            return 15 * 60 * 1000
        diffs.sort()
        return diffs[len(diffs) // 2]

    def _klines_to_df(self, k: Klines):
        import pandas as pd  # pandas ships with Colab and most envs

        n = min(len(k), self.lookback, self.max_context)
        rows = k.rows(n)  # newest n bars, chronological
        idx = pd.to_datetime([r["open_time"] for r in rows], unit="ms", utc=True).tz_localize(None)
        df = pd.DataFrame(
            {
                "open": [r["open"] for r in rows],
                "high": [r["high"] for r in rows],
                "low": [r["low"] for r in rows],
                "close": [r["close"] for r in rows],
                "volume": [r["volume"] for r in rows],
            },
            index=idx,
        )
        df["amount"] = df["volume"] * df[["open", "high", "low", "close"]].mean(axis=1)
        step = pd.Timedelta(milliseconds=self._candle_ms(k))
        y_index = pd.DatetimeIndex([idx[-1] + step * i for i in range(1, self.pred_len + 1)])
        return df, idx, y_index

    def _predict(self, symbol: str, k: Klines):
        predictor = self._ensure_loaded()
        import pandas as pd  # local import keeps module import light

        df, x_idx, y_idx = self._klines_to_df(k)
        pred_df = predictor.predict(
            df=df,
            x_timestamp=pd.Series(x_idx),
            y_timestamp=pd.Series(y_idx),
            pred_len=self.pred_len,
            T=self.T,
            top_k=self.top_k,
            top_p=self.top_p,
            sample_count=self.sample_count,
            verbose=False,
        )
        return pred_df

    # ---- strategy entrypoint ----
    def evaluate(self, symbol: str, k: Klines) -> Signal:
        price = float(k.close[-1]) if k.close else 0.0
        if len(k) < max(32, self.lookback // 4):
            return Signal(HOLD, f"kronos warmup ({len(k)} bars)", symbol, price, self.name)
        if price <= 0:
            return Signal(HOLD, "no price data", symbol, price, self.name)

        last_open = int(k.open_time[-1]) if k.open_time else 0
        cached = self._cache.get(symbol)
        if cached and cached["open_time"] == last_open:
            return cached["signal"]  # same closed bar -> reuse decision
        if cached and self.refresh_every_bars > 1:
            candle_ms = max(1, self._candle_ms(k))
            bars_since = (last_open - cached["open_time"]) // candle_ms
            if bars_since < self.refresh_every_bars:
                stale = Signal(
                    HOLD,
                    f"kronos cached decision (refresh in "
                    f"{self.refresh_every_bars - bars_since} bars)",
                    symbol,
                    price,
                    self.name,
                )
                return stale

        try:
            pred_df = self._predict(symbol, k)
        except RuntimeError:
            raise  # load/config errors should surface loudly
        except Exception as e:  # transient inference failure: fail safe
            log.warning("kronos predict failed on %s: %s", symbol, e)
            return Signal(HOLD, f"kronos predict error: {e}", symbol, price, self.name)

        closes = pred_df["close"].tolist()
        last_close = price
        horizon = min(self.horizon_bars, len(closes))
        pred_close = float(closes[horizon - 1])
        path_max = max(closes)
        path_min = min(closes)
        if pred_close <= 0 or last_close <= 0:
            return Signal(HOLD, "kronos returned invalid prices", symbol, price, self.name)
        exp_ret = (pred_close / last_close - 1.0) * 100.0

        if exp_ret >= self.buy_threshold_pct:
            side = BUY
            reason = (
                f"kronos forecast +{exp_ret:.2f}% @bar{horizon} "
                f"(path {path_min:.6g}..{path_max:.6g})"
            )
        elif exp_ret <= -self.sell_threshold_pct:
            side = SELL
            reason = f"kronos forecast {exp_ret:.2f}% @bar{horizon}"
        else:
            side = HOLD
            reason = f"kronos neutral {exp_ret:+.2f}% (band +-{self.buy_threshold_pct:g}%)"

        sig = Signal(side, reason, symbol, price, self.name)
        self._cache[symbol] = {
            "open_time": last_open,
            "signal": sig,
            "when": time.time(),
            "exp_ret": exp_ret,
        }
        log.debug("kronos %s %s exp_ret=%.3f%%", symbol, side, exp_ret)
        return sig
