# glmbot × Kronos — Google Colab testing

Run **glmbot** with the **Kronos** K-line foundation model as a strategy, in
**paper mode**, on a free Google Colab GPU. No API keys required.

## What was added (branch `kronos-integration`)

| File | Purpose |
| --- | --- |
| `glmbot/kronos_strategy.py` | New strategy `kronos` (#19): wraps `KronosPredictor` (torch + HuggingFace weights) into glmbot's `Strategy` interface. Lazy loading (torch only needed on first evaluation — `bot.py validate` stays light), per-bar prediction cache, `refresh_every_bars` throttle, param validation. |
| `glmbot/strategies.py` | Registers `kronos` in `REGISTRY` / catalog (import kept at the bottom to avoid a circular import). |
| `glmbot/api.py` | `GLMBOT_DATA_BASE` env var to override the public market-data host — Colab's US IPs are often geo-blocked by `api.binance.com`; the official mirror `https://data-api.binance.vision` works (spot data, read-only). |
| `config.example.yml` | Documented `kronos` parameter block. |
| `colab/config.colab.yml` | Colab-tuned paper config: kronos-only voting, BTC/ETH, small budget, slippage on. |
| `colab/glmbot_kronos_colab.ipynb` | The notebook: setup → real forecast demo → backtest → live paper run → journal inspection. |

## How it trades

Kronos forecasts the next `pred_len` 15m candles (OHLCV) from the last `lookback`
closed bars. The strategy compares the predicted close at `horizon_bars` with the
last actual close:

- expected return ≥ `buy_threshold_pct` → **BUY** vote
- expected return ≤ −`sell_threshold_pct` → **SELL** vote
- otherwise **HOLD** (neutral band = noise filter)

Votes flow through glmbot's normal consensus (`risk.min_votes`, SELL veto),
risk engine (SL/TP/trailing/breakeven/kill-switches) and journal.

## Run it in Colab

1. Open [colab.research.google.com](https://colab.research.google.com) → `File → Upload notebook` → pick `colab/glmbot_kronos_colab.ipynb`.
2. `Runtime → Change runtime type → T4 GPU` (CPU works, ~10× slower).
3. Run cells top to bottom. Defaults: 2-day backtest (~15–25 min on T4) + 20-min paper run.

## Speed knobs

- `refresh_every_bars: 4` → one prediction per hour of bars (4× faster backtests, decision held between refreshes).
- `sample_count: 1` → keep at 1 for speed; 3–5 averages forecast paths (smoother, slower).
- `lookback: 300` → bigger context (up to `max_context: 512`) costs a little more compute.
- Fewer watchlist symbols = proportionally less compute per loop.

## Local (non-Colab) usage

```bash
git clone https://github.com/shiyu-coder/Kronos.git   # inside the glmbot dir (or set kronos_repo_path)
pip install torch einops huggingface_hub safetensors
# config.yml: strategies.active: ["kronos"]  +  the kronos: block from config.example.yml
python bot.py validate && python bot.py backtest -d 3
```

## Safety

- Colab = paper mode only. Notebooks are not a secure place for exchange keys.
- Kronos outputs are probabilistic samples, not financial advice; thresholds
  `±0.5 %` on 15m crypto are a starting point, not tuned parameters — backtest
  before believing anything.
