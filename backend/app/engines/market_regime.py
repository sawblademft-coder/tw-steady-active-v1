"""
模組 1：Market_Regime（大盤環境判斷與資金使用率）
4 種市場狀態：
- 強勢多頭 (90%): ^TWII > MA20 & MA60，且 MA20、MA60 均上揚
- 一般多頭 (70%): ^TWII > MA60，且 MA20 走平或上揚
- 盤整震盪 (40%): MA20 反覆交叉或 MA60 走平
- 空頭市場 (20%): ^TWII < MA60 且 MA60 下彎
"""
from typing import Dict
import pandas as pd
from app.config import SteadyActiveParams


def compute_market_regimes(twii_df: pd.DataFrame, params: SteadyActiveParams) -> Dict[str, Dict]:
    df = twii_df.sort_values("date").copy()
    c = df["adj_close"].astype(float)
    df["ma20"] = c.rolling(params.ma_mid).mean()
    df["ma60"] = c.rolling(params.ma_slow).mean()
    df["ma20_slope"] = df["ma20"] - df["ma20"].shift(5)
    df["ma60_slope"] = df["ma60"] - df["ma60"].shift(5)

    regimes: Dict[str, Dict] = {}
    for _, r in df.iterrows():
        dt = str(r["date"])
        px = float(r["adj_close"])
        ma20 = r["ma20"]
        ma60 = r["ma60"]
        s20 = r["ma20_slope"]
        s60 = r["ma60_slope"]

        if pd.isna(ma60) or pd.isna(s60):
            regimes[dt] = {"state": "盤整震盪", "cap": params.cap_range, "is_bear": False}
            continue

        if px > ma20 and px > ma60 and s20 > 0 and s60 > 0:
            state, cap, is_bear = "強勢多頭", params.cap_strong_bull, False
        elif px > ma60 and s20 >= -0.002 * ma20:
            state, cap, is_bear = "一般多頭", params.cap_bull, False
        elif px < ma60 and s60 < 0:
            state, cap, is_bear = "空頭市場", params.cap_bear, True
        else:
            state, cap, is_bear = "盤整震盪", params.cap_range, False

        regimes[dt] = {
            "state": state,
            "cap": cap,
            "is_bear": is_bear,
            "close": round(px, 2),
            "ma20": round(float(ma20), 2) if pd.notna(ma20) else 0.0,
            "ma60": round(float(ma60), 2) if pd.notna(ma60) else 0.0,
        }
    return regimes
