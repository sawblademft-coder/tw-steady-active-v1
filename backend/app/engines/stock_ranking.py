"""
模組 2：Stock_Ranking（上市櫃股票評分、分級與淘汰機制）
100 分評分制度：
- 趨勢方向 (20): 股價高於 20、60 日線
- 均線排列 (15): 5 > 20 > 60 日線多頭排列
- 相對強度 (20): 近 20 日報酬優於加權指數
- 成交量   (15): 上漲量增、回檔量縮
- K線型態  (15): 突破、止跌、整理完成
- 動能指標 (10): MACD 向上、KD 改善
- 風險報酬比 (5): 預期報酬 >= 2 * 風險
分級：85-100 S級、75-84 A級、65-74 B級、<65 淘汰
"""
import numpy as np
import pandas as pd
from app.config import SteadyActiveParams


def compute_stock_indicators_and_scores(
    df: pd.DataFrame,
    twii_ret20: pd.Series,
    params: SteadyActiveParams,
) -> pd.DataFrame:
    df = df.sort_values(["symbol", "date"]).copy()
    g = df.groupby("symbol", group_keys=False)

    df["prev_raw_close"] = g["raw_close"].shift(1)
    df["prev_adj_close"] = g["adj_close"].shift(1)
    df["prev_adj_high"] = g["adj_high"].shift(1)
    df["prev_adj_low"] = g["adj_low"].shift(1)

    # 均線
    df["ma5"] = g["adj_close"].transform(lambda s: s.rolling(params.ma_fast).mean())
    df["ma10"] = g["adj_close"].transform(lambda s: s.rolling(10).mean())
    df["ma20"] = g["adj_close"].transform(lambda s: s.rolling(params.ma_mid).mean())
    df["ma60"] = g["adj_close"].transform(lambda s: s.rolling(params.ma_slow).mean())
    df["ma20_prev5"] = g["ma20"].shift(5)
    df["ma60_prev5"] = g["ma60"].shift(5)

    # 成交量與成交金額
    df["turnover"] = df["raw_close"] * df["volume"]
    df["turnover_20d"] = g["turnover"].transform(lambda s: s.rolling(20).mean())
    df["vol_ma5"] = g["volume"].transform(lambda s: s.rolling(5).mean())
    df["vol_ma20"] = g["volume"].transform(lambda s: s.rolling(20).mean())

    # 區間高低與 ATR(14)
    df["high_20d_prev"] = g["adj_high"].transform(lambda s: s.shift(1).rolling(20).max())
    df["high_60d_prev"] = g["adj_high"].transform(lambda s: s.shift(1).rolling(60).max())
    df["low_10d"] = g["adj_low"].transform(lambda s: s.rolling(10).min())
    df["min_close_10d"] = g["adj_close"].transform(lambda s: s.rolling(10).min())
    df["high_5d_prev"] = g["adj_high"].transform(lambda s: s.shift(1).rolling(5).max())

    tr1 = df["adj_high"] - df["adj_low"]
    tr2 = (df["adj_high"] - df["prev_adj_close"]).abs()
    tr3 = (df["adj_low"] - df["prev_adj_close"]).abs()
    df["tr"] = np.maximum(tr1, np.maximum(tr2, tr3))
    df["atr14"] = g["tr"].transform(lambda s: s.rolling(14).mean())

    # KD(5,3,3) & MACD(12,26,9)
    low5 = g["adj_low"].transform(lambda s: s.rolling(5).min())
    high5 = g["adj_high"].transform(lambda s: s.rolling(5).max())
    rsv = ((df["adj_close"] - low5) / (high5 - low5).replace(0, np.nan) * 100.0).fillna(50.0)
    df["k5"] = rsv.groupby(df["symbol"]).transform(lambda s: s.ewm(alpha=1 / 3, adjust=False).mean())
    df["d5"] = df["k5"].groupby(df["symbol"]).transform(lambda s: s.ewm(alpha=1 / 3, adjust=False).mean())
    df["k5_prev"] = g["k5"].shift(1)
    df["d5_prev"] = g["d5"].shift(1)

    ema12 = g["adj_close"].transform(lambda s: s.ewm(span=12, adjust=False).mean())
    ema26 = g["adj_close"].transform(lambda s: s.ewm(span=26, adjust=False).mean())
    df["dif"] = ema12 - ema26
    df["macd_sig"] = df["dif"].groupby(df["symbol"]).transform(lambda s: s.ewm(span=9, adjust=False).mean())
    df["macd_hist"] = df["dif"] - df["macd_sig"]
    df["macd_hist_prev"] = g["macd_hist"].shift(1)

    # 相對大盤強度 (20日報酬差)
    df["ret20"] = df["adj_close"] / g["adj_close"].shift(20) - 1.0
    df["twii_ret20"] = df["date"].map(twii_ret20).fillna(0.0)
    df["rs_excess20"] = df["ret20"] - df["twii_ret20"]

    # 漲跌停標記 (以未還原價格)
    df["is_limit_up"] = df["raw_close"] >= df["prev_raw_close"] * 1.095
    df["is_limit_down"] = df["raw_close"] <= df["prev_raw_close"] * 0.905

    # 初步淘汰條件 (非 ETF、股價>=10、20日均成交金額>=門檻、未跌破下彎60MA)
    df["eliminated"] = (
        (df["raw_close"] < params.min_price)
        | (df["turnover_20d"] < params.min_turnover_20d)
        | (df["volume"] <= 0)
        | ((df["adj_close"] < df["ma60"]) & (df["ma60"] < df["ma60_prev5"]))
        | df["ma60"].isna()
        | df["atr14"].isna()
    )

    # 100 分評分計算
    c = df["adj_close"]
    o = df["adj_open"]
    s_trend = np.where((c > df["ma20"]) & (c > df["ma60"]), 20.0, np.where(c > df["ma60"], 10.0, 0.0))
    s_ma = np.where((df["ma5"] > df["ma20"]) & (df["ma20"] > df["ma60"]), 15.0, np.where(df["ma20"] > df["ma60"], 8.0, 0.0))
    s_rs = np.where(df["rs_excess20"] > 0.08, 20.0, np.where(df["rs_excess20"] > 0.03, 15.0, np.where(df["rs_excess20"] > 0.0, 10.0, 0.0)))

    vol_up = (c > o) & (df["volume"] > df["vol_ma5"])
    vol_pull = (c <= df["prev_adj_close"]) & (df["volume"] < df["vol_ma20"])
    s_vol = np.where(vol_up, 15.0, np.where(vol_pull, 10.0, 5.0))

    break_20 = c > df["high_20d_prev"]
    stop_fall = (c > o) & (c > df["prev_adj_high"])
    s_kbar = np.where(break_20, 15.0, np.where(stop_fall, 12.0, np.where(c > o, 6.0, 0.0)))

    s_mom = np.where(
        (df["macd_hist"] > df["macd_hist_prev"]) & (df["k5"] > df["k5_prev"]),
        10.0,
        np.where((df["macd_hist"] > df["macd_hist_prev"]) | (df["k5"] > df["d5"]), 5.0, 0.0),
    )

    stop_est = df["low_10d"] - params.atr_stop_mult * df["atr14"]
    risk_dist = (c - stop_est) / c
    upside_est = (df["high_60d_prev"] - c) / c
    s_rr = np.where((risk_dist > 0.01) & (risk_dist <= params.max_stop_dist_pct) & ((upside_est >= 2.0 * risk_dist) | break_20), 5.0, 0.0)

    df["score"] = np.where(df["eliminated"], 0.0, s_trend + s_ma + s_rs + s_vol + s_kbar + s_mom + s_rr)

    # 三種進場型態判斷 (A: 多頭回檔, B: 整理突破, C: 強勢二次發動)
    ma_rising = (df["ma20"] > df["ma20_prev5"]) & (df["ma60"] > df["ma60_prev5"])
    near_ma20 = (df["adj_low"] <= df["ma20"] * 1.03) & (c >= df["ma20"] * 0.985)
    sig_a = (
        (~df["eliminated"])
        & (df["score"] >= params.min_score)
        & (df["ma5"] > df["ma20"])
        & (df["ma20"] > df["ma60"])
        & ma_rising
        & near_ma20
        & (df["volume"] < df["vol_ma20"] * 1.2)
        & (c > o)
        & (c > df["prev_adj_high"])
    )

    range_5d = (g["adj_high"].transform(lambda s: s.shift(1).rolling(5).max()) - g["adj_low"].transform(lambda s: s.shift(1).rolling(5).min())) / c
    sig_b = (
        (~df["eliminated"])
        & (df["score"] >= params.min_score)
        & (c > df["ma60"])
        & (range_5d <= 0.08)
        & (c > df["high_20d_prev"])
        & (df["volume"] > df["vol_ma5"] * params.vol_break_mult)
    )

    sig_c = (
        (~df["eliminated"])
        & (df["score"] >= params.min_score)
        & (df["ret20"] > 0.10)
        & (df["ma20"] > df["ma20_prev5"])
        & (c > df["ma20"])
        & (c > df["high_5d_prev"])
        & (df["rs_excess20"] > 0.05)
    )

    df["entry_type"] = np.where(sig_b, "B型:整理突破", np.where(sig_a, "A型:多頭回檔", np.where(sig_c, "C型:二次發動", "")))
    return df
