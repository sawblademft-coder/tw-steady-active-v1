from pathlib import Path
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data_store"
PARQUET_DIR = DATA_DIR / "parquet"
RESULTS_DIR = DATA_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BACKTEST_5Y_START = "2021-11-30"
BACKTEST_10Y_START = "2016-11-30"
BACKTEST_END = "2026-11-27"


class SteadyActiveParams(BaseModel):
    initial_capital: float = 1_000_000.0
    max_holdings: int = 5
    max_position_pct: float = 0.25
    risk_per_trade_pct: float = 0.006
    risk_hard_cap: float = 8_000.0
    total_risk_cap_pct: float = 0.03

    min_price: float = 10.0
    min_turnover_20d: float = 30_000_000.0
    min_score: float = 75.0
    eliminate_score: float = 65.0

    ma_fast: int = 5
    ma_mid: int = 20
    ma_slow: int = 60
    vol_break_mult: float = 1.3
    atr_stop_mult: float = 0.3
    max_stop_dist_pct: float = 0.08
    gap_skip_pct: float = 0.03

    # 市場環境資金上限
    cap_strong_bull: float = 0.90
    cap_bull: float = 0.70
    cap_range: float = 0.40
    cap_bear: float = 0.20

    # 交易成本 (單邊)
    fee_rate: float = 0.001425
    tax_rate: float = 0.003
    slippage_rate: float = 0.0005  # V1.0 第一版 0.05% 單邊滑價


DEFAULT_PARAMS = SteadyActiveParams()
