# Getting Started

## Installation

Requires Python 3.11+.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For data import, saved runs, reproduction, limitations and safe testing, see the
[Quickstart](quickstart.md).

## First Backtest (CLI)

```bash
# Run a simple SMA crossover backtest (364 daily BTC bars)
qp run sma_cross data/btc_daily_2025.csv

# With validation checks
qp run sma_cross data/btc_daily_2025.csv --validate

# List available strategies
qp list
```

## First Backtest (Python)

```python
from config import BacktestConfig
from engine import Backtester
from services.data_service import load_file
from strategy import SMACross

prices = load_file("data/btc_daily_2025.csv")
signals = SMACross({"fast": 10, "slow": 30})(prices)

result = Backtester(BacktestConfig()).run(prices, signals)
print(result.summary())
```

## With Cost Model and Risk Manager

```python
from config import BacktestConfig
from engine import Backtester
from engine.costs import SqrtImpactCost
from engine.risk import RiskManager
from services.data_service import load_file
from strategy import SMACross

prices = load_file("data/btc_daily_2025.csv")
signals = SMACross({"fast": 10, "slow": 30})(prices)

result = Backtester(BacktestConfig(
    commission_pct=0.05,
    slippage_pct=0.02,
    position_mode="one_position_only",
    stop_loss_pct=0.03,
    take_profit_pct=0.05,
    # An explicit cost_model replaces commission_pct/slippage_pct (they are
    # then ignored); use SqrtImpactCost(commission_bps=...) for a commission.
    # stop_loss_pct/take_profit_pct are fractions (0.03 = 3%), unlike
    # commission_pct (0.05 = 0.05%).
    cost_model=SqrtImpactCost(sigma=0.05),
    risk_manager=RiskManager(
        vol_target=0.15,
        max_leverage=2.0,
        dd_thresholds=[(0.20, 0.5), (0.30, 0.0)],
        kelly_fraction=0.5,
    ),
    close_on_end=True,
)).run(prices, signals)
print(result.summary())
```

## Optimization

```bash
# Grid search
qp optimize sma_cross data/btc_daily_2025.csv \
  --grid fast=5,10,20 \
  --grid slow=30,50,80

# Monte Carlo simulation
qp montecarlo sma_cross data/btc_daily_2025.csv --paths 1000
```

## Launch Dashboard

```bash
qp dashboard
```

The Streamlit dashboard provides 10 tabs: Backtest, Compare, Data Explorer, Research, Optimization, Bayesian Opt, Monte Carlo, Walk-Forward, Portfolio Opt, and History & Compare.

## Launch API

```bash
qp api --port 8000
```

API documentation is available at `http://localhost:8000/docs` once the server is running.

## Running Tests

Never run bare `pytest` in this repository. Always use the isolated runner,
which on macOS kernel-blocks writes to `data/` and `storage/` and redirects the
catalog, lake and run store to a temporary directory:

```bash
python .claude/skills/quant-verify/scripts/safe_pytest.py -q
```

Without the macOS sandbox it refuses to run (exit 4). `--allow-unsandboxed`
removes the write blocking and is not equivalent protection; see the
[Quickstart](quickstart.md#10-testing-safely).

## Data Loading

`load_bundle(dataset_ref=DatasetRef(...))` loads data by catalog generation.
The CLI does not create catalog generations: imports and downloads write
uncatalogued Parquet. The only code path that registers one is the gold
resample cache written by the Python function
`data.research.generate_timeframe()` from 1m raw data; that path is not yet
documented or verified as a user workflow. A `DatasetRef` without a matching
catalog generation fails with "DatasetRef: no catalog ...". For now, backtest
CSV files directly (see the
[Quickstart](quickstart.md#4-import-and-validate-data)).
