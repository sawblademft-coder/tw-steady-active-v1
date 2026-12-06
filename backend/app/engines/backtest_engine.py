"""
模組 5：Backtest_Engine（5年/10年回測、四策略消融對照、樣本外驗證、參數敏感度與驗收計分卡）
"""
import hashlib
import json
import time
from datetime import datetime
from typing import Dict, List, Tuple

import duckdb
import numpy as np
import pandas as pd

from app.config import (
    BACKTEST_10Y_START,
    BACKTEST_5Y_START,
    BACKTEST_END,
    PARQUET_DIR,
    RESULTS_DIR,
    SteadyActiveParams,
)
from app.engines.entry_risk_engine import simulate_v1_strategy
from app.engines.market_regime import compute_market_regimes
from app.engines.stock_ranking import compute_stock_indicators_and_scores


def _calc_metrics(eq_df: pd.DataFrame, trades: List[Dict], total_divs: float = 0.0) -> Dict:
    eq = eq_df["equity"].astype(float).values
    ret_s = pd.Series(eq).pct_change().dropna()
    tot = (eq[-1] / eq[0] - 1.0) * 100.0 if len(eq) > 1 and eq[0] > 0 else 0.0
    d0 = datetime.strptime(str(eq_df["date"].iloc[0]), "%Y-%m-%d")
    d1 = datetime.strptime(str(eq_df["date"].iloc[-1]), "%Y-%m-%d")
    yrs = max((d1 - d0).days / 365.25, 0.1)
    cagr = ((eq[-1] / eq[0]) ** (1.0 / yrs) - 1.0) * 100.0 if eq[0] > 0 and eq[-1] > 0 else -100.0
    peak = np.maximum.accumulate(eq)
    mdd = float(((peak - eq) / np.where(peak > 0, peak, 1.0)).max() * 100.0)
    ann_vol = float(ret_s.std() * np.sqrt(252) * 100.0) if len(ret_s) > 1 else 0.0
    sharpe = float((ret_s.mean() * 252) / (ret_s.std() * np.sqrt(252))) if len(ret_s) > 1 and ret_s.std() > 0 else 0.0
    calmar = (cagr / mdd) if mdd > 0 else 0.0

    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
    avg_win = (sum(t["ret_pct"] for t in wins) / len(wins)) if wins else 0.0
    avg_loss = (sum(t["ret_pct"] for t in losses) / len(losses)) if losses else 0.0
    gross_win = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))
    pf = (gross_win / gross_loss) if gross_loss > 0 else 0.0
    util_pct = float(eq_df["invested_ratio"].mean() * 100.0) if "invested_ratio" in eq_df.columns else 0.0

    max_consec, cur = 0, 0
    for t in trades:
        if t["pnl"] <= 0:
            cur += 1
            max_consec = max(max_consec, cur)
        else:
            cur = 0

    return {
        "years": round(yrs, 2),
        "final_equity": round(float(eq[-1]), 0),
        "total_dividends": round(float(total_divs), 0),
        "total_return_pct": round(tot, 2),
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "ann_vol_pct": round(ann_vol, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "trade_count": len(trades),
        "trades_per_year": round(len(trades) / yrs, 1),
        "win_rate_pct": round(win_rate, 2),
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "profit_factor": round(pf, 2),
        "max_consec_losses": max_consec,
        "capital_util_pct": round(util_pct, 1),
        "cash_ratio_pct": round(100.0 - util_pct, 1),
    }


def _calc_walk_forward_5y(eq_df: pd.DataFrame) -> Dict:
    d0 = pd.to_datetime(eq_df["date"].iloc[0])
    d_is = (d0 + pd.DateOffset(months=36)).strftime("%Y-%m-%d")   # 前3年開發
    d_val = (d0 + pd.DateOffset(months=48)).strftime("%Y-%m-%d")  # 第4年驗證，第5年盲測
    segs = {
        "in_sample": eq_df[eq_df["date"] <= d_is],
        "validation": eq_df[(eq_df["date"] > d_is) & (eq_df["date"] <= d_val)],
        "out_of_sample": eq_df[eq_df["date"] > d_val],
    }
    out = {}
    for k, sub in segs.items():
        if len(sub) >= 2:
            ret = (float(sub["equity"].iloc[-1]) / float(sub["equity"].iloc[0]) - 1.0) * 100.0
            days = (datetime.strptime(str(sub["date"].iloc[-1]), "%Y-%m-%d") - datetime.strptime(str(sub["date"].iloc[0]), "%Y-%m-%d")).days
            yrs = max(days / 365.25, 0.1)
            ann = ((1.0 + ret / 100.0) ** (1.0 / yrs) - 1.0) * 100.0 if ret > -100 else -100.0
            out[k] = {"days": len(sub), "return_pct": round(ret, 2), "ann_return_pct": round(ann, 2)}
        else:
            out[k] = {"days": len(sub), "return_pct": 0.0, "ann_return_pct": 0.0}
    return out


def _load_market_data(params: SteadyActiveParams):
    con = duckdb.connect()
    prices = con.execute(
        f"SELECT symbol, date, open AS raw_open, high AS raw_high, low AS raw_low, close AS raw_close, "
        f"adj_open, adj_high, adj_low, adj_close, volume "
        f"FROM '{(PARQUET_DIR / 'daily_prices.parquet').as_posix()}' ORDER BY symbol, date"
    ).fetchdf()
    events = con.execute(
        f"SELECT symbol, event_date, value FROM '{(PARQUET_DIR / 'corporate_events.parquet').as_posix()}' "
        f"WHERE event_type = 'CASH_DIVIDEND' AND value > 0"
    ).fetchdf()
    stocks = con.execute(
        f"SELECT symbol, name, is_etf FROM '{(PARQUET_DIR / 'instruments.parquet').as_posix()}'"
    ).fetchdf()

    prices["date"] = prices["date"].astype(str)
    events["event_date"] = events["event_date"].astype(str)

    name_map = dict(zip(stocks["symbol"], stocks["name"]))
    etf_set = set(stocks[stocks["is_etf"] == True]["symbol"].tolist())
    div_map: Dict[Tuple[str, str], float] = {}
    for _, r in events.iterrows():
        k = (str(r["event_date"]), str(r["symbol"]))
        div_map[k] = div_map.get(k, 0.0) + float(r["value"])

    twii_df = prices[prices["symbol"] == "^TWII"].sort_values("date").copy()
    twii_df["ret20"] = twii_df["adj_close"] / twii_df["adj_close"].shift(20) - 1.0
    twii_ret20 = dict(zip(twii_df["date"], twii_df["ret20"]))
    regimes = compute_market_regimes(twii_df, params)

    # 排除 ETF 與指數
    stock_df = prices[(~prices["symbol"].isin(etf_set)) & (prices["symbol"] != "^TWII")].copy()
    scored_df = compute_stock_indicators_and_scores(stock_df, pd.Series(twii_ret20), params)

    # 併回 0050 & ^TWII 以供基準對照
    bench_df = prices[prices["symbol"].isin(["0050", "^TWII"])].copy()
    return scored_df, bench_df, regimes, div_map, name_map


def _build_lookup_and_candidates(scored_df: pd.DataFrame, start_dt: str, end_dt: str, params: SteadyActiveParams):
    sub = scored_df[(scored_df["date"] >= start_dt) & (scored_df["date"] <= end_dt)].copy()
    lookup: Dict[Tuple[str, str], Dict] = {}
    candidates_by_date: Dict[str, List[Dict]] = {}

    for _, r in sub.iterrows():
        dt = str(r["date"])
        sym = str(r["symbol"])
        lookup[(dt, sym)] = {
            "raw_open": float(r["raw_open"]),
            "raw_close": float(r["raw_close"]),
            "adj_close": float(r["adj_close"]),
            "volume": float(r["volume"]),
            "ma5": float(r["ma5"]) if pd.notna(r["ma5"]) else 0.0,
            "ma20": float(r["ma20"]) if pd.notna(r["ma20"]) else 0.0,
            "ma20_prev5": float(r["ma20_prev5"]) if pd.notna(r["ma20_prev5"]) else 0.0,
            "min_close_10d": float(r["min_close_10d"]) if pd.notna(r["min_close_10d"]) else 0.0,
            "high_5d_prev": float(r["high_5d_prev"]) if pd.notna(r["high_5d_prev"]) else 0.0,
            "atr14": float(r["atr14"]) if pd.notna(r["atr14"]) else 0.0,
            "score": float(r["score"]),
            "is_limit_up": bool(r["is_limit_up"]),
            "is_limit_down": bool(r["is_limit_down"]),
        }
        et = str(r["entry_type"])
        if et:
            tech_stop = float(r["low_10d"]) - params.atr_stop_mult * float(r["atr14"])
            candidates_by_date.setdefault(dt, []).append({
                "symbol": sym,
                "score": float(r["score"]),
                "entry_type": et,
                "signal_close": float(r["raw_close"]),
                "tech_stop": round(max(0.0, tech_stop), 2),
                "rs_excess20": float(r["rs_excess20"]),
                "atr14": float(r["atr14"]),
            })

    for dt in candidates_by_date:
        candidates_by_date[dt].sort(key=lambda x: (x["score"], x["rs_excess20"]), reverse=True)
    return lookup, candidates_by_date


def run_v1_backtest(params: SteadyActiveParams) -> Dict:
    t0 = time.time()
    scored_df, bench_df, regimes, div_map, name_map = _load_market_data(params)

    # 5 年主回測 (2021-11-30 ~ 2026-11-27)
    twii_5y = bench_df[(bench_df["symbol"] == "^TWII") & (bench_df["date"] >= BACKTEST_5Y_START) & (bench_df["date"] <= BACKTEST_END)].sort_values("date")
    dates_5y = twii_5y["date"].tolist()
    wk_5y = set()
    prev_w = None
    for idx, dt in enumerate(dates_5y):
        yw = pd.Timestamp(dt).isocalendar()[:2]
        if yw != prev_w:
            wk_5y.add(idx)
            prev_w = yw

    lookup_5y, cand_5y = _build_lookup_and_candidates(scored_df, BACKTEST_5Y_START, BACKTEST_END, params)

    ablation = {}
    for m, label in [
        ("A", "A: 原始講義基準"),
        ("B", "B: 風險部位計算(0.6%+ATR停損)"),
        ("C", "C: B+分批加碼(50/25/25)+移動停利"),
        ("D", "D: V1.0完整系統(市場配置+輪動+風控)"),
    ]:
        eq_m, tr_m, div_m = simulate_v1_strategy(m, dates_5y, wk_5y, lookup_5y, cand_5y, regimes, div_map, name_map, params)
        ablation[m] = {
            "label": label,
            "metrics": _calc_metrics(eq_m, tr_m, total_divs=div_m),
            "equity_curve": eq_m.to_dict("records"),
            "trades": tr_m if m == "D" else [],
            "walk_forward": _calc_walk_forward_5y(eq_m) if m == "D" else {},
        }

    # 5年雙基準 (^TWII & 0050 含息)
    tw0 = float(twii_5y["raw_close"].iloc[0])
    eq_twii_5y = pd.DataFrame([{"date": str(r["date"]), "equity": round(params.initial_capital * (float(r["raw_close"]) / tw0), 2)} for _, r in twii_5y.iterrows()])

    b50_5y = bench_df[(bench_df["symbol"] == "0050") & (bench_df["date"] >= BACKTEST_5Y_START) & (bench_df["date"] <= BACKTEST_END)].sort_values("date")
    b50_map = {str(r["date"]): {"open": float(r["raw_open"]), "close": float(r["raw_close"])} for _, r in b50_5y.iterrows()}
    px0 = b50_map[dates_5y[0]]["open"]
    sh50 = int((params.initial_capital * 0.99) // px0)
    cash50 = params.initial_capital - sh50 * px0 * (1.0 + params.fee_rate)
    divs50 = 0.0
    rows50 = []
    for dt in dates_5y:
        dv = div_map.get((dt, "0050"), 0.0)
        if dv > 0:
            dc = round(sh50 * dv, 2)
            cash50 += dc
            divs50 += dc
        rows50.append({"date": dt, "equity": round(cash50 + sh50 * b50_map[dt]["close"], 2)})
    eq_0050_5y = pd.DataFrame(rows50)

    # 滑價壓力測試 (0.05% / 0.10% / 0.20%)
    stress_tests = []
    for sl in [0.0005, 0.0010, 0.0020]:
        s_eq, s_tr, s_dv = simulate_v1_strategy("D", dates_5y, wk_5y, lookup_5y, cand_5y, regimes, div_map, name_map, params, slippage_override=sl)
        sm = _calc_metrics(s_eq, s_tr, total_divs=s_dv)
        stress_tests.append({
            "slippage_pct": round(sl * 100, 2),
            "total_return_pct": sm["total_return_pct"],
            "cagr_pct": sm["cagr_pct"],
            "mdd_pct": sm["mdd_pct"],
            "calmar": sm["calmar"],
            "profit_factor": sm["profit_factor"],
        })

    # 參數敏感度測試 (MA20: 18/20/22, Risk: 0.5%/0.6%/0.8%, MaxHoldings: 3/4/5)
    sensitivity = []
    for label, p_mod in [
        ("基準參數 (20MA / 0.6% / 5檔)", params),
        ("均線 18MA", params.model_copy(update={"ma_mid": 18})),
        ("均線 22MA", params.model_copy(update={"ma_mid": 22})),
        ("單筆風險 0.5%", params.model_copy(update={"risk_per_trade_pct": 0.005})),
        ("單筆風險 0.8%", params.model_copy(update={"risk_per_trade_pct": 0.008})),
        ("最大持股 3 檔", params.model_copy(update={"max_holdings": 3})),
        ("最大持股 4 檔", params.model_copy(update={"max_holdings": 4})),
    ]:
        if p_mod is params:
            sm = ablation["D"]["metrics"]
        else:
            s_eq, s_tr, s_dv = simulate_v1_strategy("D", dates_5y, wk_5y, lookup_5y, cand_5y, regimes, div_map, name_map, p_mod)
            sm = _calc_metrics(s_eq, s_tr, total_divs=s_dv)
        sensitivity.append({
            "case": label,
            "total_return_pct": sm["total_return_pct"],
            "cagr_pct": sm["cagr_pct"],
            "mdd_pct": sm["mdd_pct"],
            "calmar": sm["calmar"],
            "profit_factor": sm["profit_factor"],
        })

    # 10 年完整驗證 (D 模式)
    twii_10y = bench_df[(bench_df["symbol"] == "^TWII") & (bench_df["date"] >= BACKTEST_10Y_START) & (bench_df["date"] <= BACKTEST_END)].sort_values("date")
    dates_10y = twii_10y["date"].tolist()
    wk_10y = set()
    prev_w = None
    for idx, dt in enumerate(dates_10y):
        yw = pd.Timestamp(dt).isocalendar()[:2]
        if yw != prev_w:
            wk_10y.add(idx)
            prev_w = yw
    lookup_10y, cand_10y = _build_lookup_and_candidates(scored_df, BACKTEST_10Y_START, BACKTEST_END, params)
    eq_d_10y, tr_d_10y, div_d_10y = simulate_v1_strategy("D", dates_10y, wk_10y, lookup_10y, cand_10y, regimes, div_map, name_map, params)

    # 今日選股雷達與明日 SOP 計畫表
    last_dt = dates_5y[-1]
    last_reg = regimes.get(last_dt, {"state": "盤整震盪", "cap": 0.4})
    today_plan = []
    for c in cand_5y.get(last_dt, [])[:15]:
        px = c["signal_close"]
        stop_px = c["tech_stop"]
        r_sh = max(0.1, px - stop_px)
        qty_full = int(min(params.initial_capital * params.risk_per_trade_pct / r_sh, params.initial_capital * params.max_position_pct / px))
        init_qty = int(qty_full * 0.5)
        today_plan.append({
            "symbol": c["symbol"],
            "name": name_map.get(c["symbol"], c["symbol"]),
            "grade": "S級" if c["score"] >= 85 else "A級",
            "score": round(c["score"], 1),
            "entry_type": c["entry_type"],
            "close": round(px, 2),
            "stop_price": round(stop_px, 2),
            "init_shares": init_qty,
            "init_amount": round(init_qty * px, 0),
        })

    dm = ablation["D"]["metrics"]
    wf = ablation["D"]["walk_forward"]
    scorecard = [
        {"name": "年化報酬率 CAGR >= 15%", "actual": f"{dm['cagr_pct']}%", "passed": bool(dm["cagr_pct"] >= 15.0)},
        {"name": "最大回撤 MDD <= 15%", "actual": f"{dm['mdd_pct']}%", "passed": bool(dm["mdd_pct"] <= 15.0)},
        {"name": "獲利因子 Profit Factor >= 1.5", "actual": f"{dm['profit_factor']}", "passed": bool(dm["profit_factor"] >= 1.5)},
        {"name": "卡瑪比率 Calmar >= 1.0", "actual": f"{dm['calmar']}", "passed": bool(dm["calmar"] >= 1.0)},
        {"name": "樣本交易數 >= 200 筆", "actual": f"{dm['trade_count']} 筆", "passed": bool(dm["trade_count"] >= 200)},
        {"name": "第5年樣本外盲測 > 0%", "actual": f"{wf['out_of_sample']['return_pct']}%", "passed": bool(wf["out_of_sample"]["return_pct"] > 0)},
    ]

    payload = {
        "version": "v1.0-STEADY-ACTIVE",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "range_5y": {"start": dates_5y[0], "end": dates_5y[-1], "trading_days": len(dates_5y), "regime_today": last_reg},
        "range_10y": {"start": dates_10y[0], "end": dates_10y[-1], "trading_days": len(dates_10y)},
        "params": params.model_dump(),
        "ablation_5y": ablation,
        "d_10y": {"metrics": _calc_metrics(eq_d_10y, tr_d_10y, total_divs=div_d_10y), "equity_curve": eq_d_10y.to_dict("records")},
        "benchmark_0050_5y": {"metrics": _calc_metrics(eq_0050_5y, [], total_divs=divs50), "equity_curve": eq_0050_5y.to_dict("records")},
        "benchmark_twii_5y": {"metrics": _calc_metrics(eq_twii_5y, []), "equity_curve": eq_twii_5y.to_dict("records")},
        "stress_tests": stress_tests,
        "sensitivity": sensitivity,
        "scorecard": scorecard,
        "today_plan": today_plan,
    }
    raw_json = json.dumps(payload, ensure_ascii=False, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))
    sha = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    payload["sha256"] = sha
    manifest = {"version": payload["version"], "generated_at": payload["generated_at"], "sha256": sha}
    (RESULTS_DIR / "v1_results.json").write_text(json.dumps(payload, ensure_ascii=False, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)), encoding="utf-8")
    (RESULTS_DIR / "source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
