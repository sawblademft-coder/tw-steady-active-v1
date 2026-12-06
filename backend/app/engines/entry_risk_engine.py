"""
模組 3 & 4：Entry_Engine（進場與分批加碼） + Risk_Engine（風險部位、停損、移動停利與每週輪動）
支援四種消融模式：
- A: 原始講義基準 (等權重 20 萬/檔, -5% 硬停損, +10% 破5MA停利)
- B: A + 風險部位計算 (0.6% 風險預算, 技術結構-0.3*ATR停損, 無分批加碼/移動停利)
- C: B + 分批加碼 (50%/25%/25%) + 1R/2R/3R 分批停利與 20MA/10日低移動停利
- D: C + 市場環境資金上限 (90/70/40/20%) + 連虧/回撤風控 + 每週強弱輪動 (完整 V1.0)
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple
import pandas as pd

from app.config import SteadyActiveParams


@dataclass
class Position:
    symbol: str
    shares: int
    avg_cost: float
    init_entry_price: float
    entry_date: str
    entry_idx: int
    stop_price: float
    r_per_share: float
    target_full_shares: int
    stage: int = 1                # 1=50%, 2=75%, 3=100%
    sold_2r: bool = False
    sold_3r: bool = False
    moved_1r: bool = False
    entry_type: str = ""
    pending_exit_reason: str = ""


def _buy_cost(px: float, qty: int, fee_rate: float, slip: float) -> float:
    return px * qty * (1.0 + fee_rate + slip)


def _sell_proceeds(px: float, qty: int, fee_rate: float, tax_rate: float, slip: float) -> float:
    return px * qty * (1.0 - fee_rate - tax_rate - slip)


def simulate_v1_strategy(
    mode: str,
    dates: List[str],
    week_first_indices: set,
    lookup: Dict[Tuple[str, str], Dict],
    candidates_by_date: Dict[str, List[Dict]],
    regimes: Dict[str, Dict],
    div_map: Dict[Tuple[str, str], float],
    name_map: Dict[str, str],
    params: SteadyActiveParams,
    slippage_override: float = None,
) -> Tuple[pd.DataFrame, List[Dict], float]:
    slip = params.slippage_rate if slippage_override is None else slippage_override
    cash = params.initial_capital
    peak_equity = params.initial_capital
    total_divs = 0.0
    pos: Dict[str, Position] = {}
    trades: List[Dict] = []
    cooldown: Dict[str, int] = {}
    pending_entries: List[Dict] = []
    consec_losses = 0

    use_risk_sizing = mode in ("B", "C", "D")
    use_scaling_trailing = mode in ("C", "D")
    use_regime_rotation = mode == "D"

    eq_rows: List[Dict] = []

    for idx, dt in enumerate(dates):
        # 1. 獨立現金股利入帳
        for sym, p in pos.items():
            dv = div_map.get((dt, sym), 0.0)
            if dv > 0:
                dc = round(p.shares * dv, 2)
                cash += dc
                total_divs += dc

        # 2. 執行昨日觸發之 T+1 開盤出場（含跳空跌破停損按實際開盤價成交）
        for sym in list(pos.keys()):
            p = pos[sym]
            if not p.pending_exit_reason:
                continue
            bar = lookup.get((dt, sym))
            if not bar or bar["volume"] <= 0 or bar["is_limit_down"]:
                continue
            exec_px = bar["raw_open"] if bar["raw_open"] > 0 else bar["raw_close"]
            proc = _sell_proceeds(exec_px, p.shares, params.fee_rate, params.tax_rate, slip)
            cb = p.avg_cost * p.shares
            pnl = proc - cb
            cash += proc
            if pnl <= 0:
                consec_losses += 1
            else:
                consec_losses = 0
            trades.append({
                "symbol": sym,
                "name": name_map.get(sym, sym),
                "entry_date": p.entry_date,
                "exit_date": dt,
                "shares": p.shares,
                "entry_price": round(p.avg_cost, 2),
                "exit_price": round(exec_px, 2),
                "pnl": round(pnl, 2),
                "ret_pct": round(pnl / cb * 100.0, 2) if cb > 0 else 0.0,
                "hold_days": idx - p.entry_idx,
                "entry_type": p.entry_type,
                "reason": p.pending_exit_reason,
            })
            del pos[sym]
            cooldown[sym] = idx + 3

        # 計算當日開盤總權益與市場狀態
        mkt_open = sum(p.shares * lookup.get((dt, s), {"raw_open": p.avg_cost})["raw_open"] for s, p in pos.items())
        tot_eq_open = cash + mkt_open
        peak_equity = max(peak_equity, tot_eq_open)
        dd_pct = (peak_equity - tot_eq_open) / peak_equity if peak_equity > 0 else 0.0

        reg = regimes.get(dt, {"state": "盤整震盪", "cap": params.cap_range, "is_bear": False})
        max_invest_ratio = reg["cap"] if use_regime_rotation else 1.0

        # 回撤與連虧保護 (D模式)
        risk_mult = 1.0
        halt_new = False
        min_req_score = params.min_score
        if use_regime_rotation:
            if dd_pct >= 0.10 or consec_losses >= 5:
                halt_new = True
                # 若大盤轉強或無部位時逐步重置連虧鎖定
                if reg["state"] == "強勢多頭" and dd_pct < 0.08:
                    halt_new = False
                    risk_mult = 0.5
            elif dd_pct >= 0.08:
                halt_new = True
            elif dd_pct >= 0.05 or consec_losses >= 3:
                risk_mult = 0.5
            if consec_losses >= 2:
                min_req_score = max(min_req_score, 85.0)  # 連虧2筆暫停低評分，僅接S級

        # 3. 執行分批加碼 (C, D 模式：次日開盤)
        if use_scaling_trailing and not reg["is_bear"] and not halt_new:
            for sym, p in list(pos.items()):
                if p.stage >= 3:
                    continue
                bar = lookup.get((dt, sym))
                if not bar or bar["volume"] <= 0 or bar["is_limit_up"]:
                    continue
                if bar["score"] < params.eliminate_score:
                    continue
                exec_px = bar["raw_open"] if bar["raw_open"] > 0 else bar["raw_close"]
                if exec_px <= p.stop_price or exec_px <= p.init_entry_price * 1.02:
                    continue
                # 檢查是否突破短線高點
                if bar["adj_close"] <= bar["high_5d_prev"]:
                    continue
                add_shares = max(100, int(p.target_full_shares * 0.25))
                max_add_amt = min(tot_eq_open * params.max_position_pct - p.shares * exec_px, cash * 0.9)
                if max_add_amt <= 0:
                    continue
                qty = min(add_shares, int(max_add_amt // (exec_px * (1.0 + params.fee_rate + slip))))
                # 重新檢查整筆風險不得超標
                new_total_shares = p.shares + qty
                new_avg = (p.avg_cost * p.shares + exec_px * qty) / new_total_shares if new_total_shares > 0 else exec_px
                new_risk = max(0.0, (new_avg - p.stop_price) * new_total_shares)
                budget = min(tot_eq_open * params.risk_per_trade_pct * risk_mult, params.risk_hard_cap)
                if qty >= 100 and new_risk <= budget * 1.05 and _buy_cost(exec_px, qty, params.fee_rate, slip) <= cash:
                    cash -= _buy_cost(exec_px, qty, params.fee_rate, slip)
                    p.avg_cost = new_avg
                    p.shares = new_total_shares
                    p.stage += 1

        # 4. 執行昨日確認之 T+1 新進場
        if not halt_new and len(pos) < params.max_holdings and pending_entries:
            cur_total_risk = sum(max(0.0, (p.avg_cost - p.stop_price) * p.shares) for p in pos.values())
            for cand in pending_entries:
                if len(pos) >= params.max_holdings:
                    break
                sym = cand["symbol"]
                if sym in pos or idx < cooldown.get(sym, -1):
                    continue
                if cand["score"] < min_req_score:
                    continue
                bar = lookup.get((dt, sym))
                if not bar or bar["volume"] <= 0 or bar["is_limit_up"]:
                    continue
                exec_px = bar["raw_open"] if bar["raw_open"] > 0 else bar["raw_close"]
                if exec_px <= 0:
                    continue
                # 跳空超過 3% 不追價
                if exec_px > cand["signal_close"] * (1.0 + params.gap_skip_pct):
                    continue

                # 計算總資金上限餘額
                cur_mkt = sum(p.shares * lookup.get((dt, s), {"raw_open": p.avg_cost})["raw_open"] for s, p in pos.items())
                avail_cap = max(0.0, tot_eq_open * max_invest_ratio - cur_mkt)
                avail_cash = min(cash * 0.95, avail_cap)
                if avail_cash < 10_000:
                    continue

                if not use_risk_sizing:
                    # A 模式：等權重 ~20萬
                    stop_px = exec_px * 0.95
                    r_share = exec_px * 0.05
                    full_qty = int(min(tot_eq_open * 0.20, avail_cash) // (exec_px * (1.0 + params.fee_rate + slip)))
                    init_qty = full_qty
                else:
                    # B/C/D 模式：兩階段風險反推股數
                    stop_px = cand["tech_stop"]
                    r_share = exec_px - stop_px
                    if r_share <= 0 or (r_share / exec_px) > params.max_stop_dist_pct:
                        continue
                    budget = min(tot_eq_open * params.risk_per_trade_pct * risk_mult, params.risk_hard_cap)
                    if cur_total_risk + budget > tot_eq_open * params.total_risk_cap_pct:
                        continue
                    full_qty = int(budget // r_share)
                    max_pos_qty = int(min(tot_eq_open * params.max_position_pct, avail_cash) // (exec_px * (1.0 + params.fee_rate + slip)))
                    full_qty = min(full_qty, max_pos_qty)
                    init_qty = int(full_qty * 0.5) if use_scaling_trailing else full_qty

                if init_qty < 100:
                    continue
                cost = _buy_cost(exec_px, init_qty, params.fee_rate, slip)
                if cost > cash:
                    continue
                cash -= cost
                cur_total_risk += r_share * init_qty
                pos[sym] = Position(
                    symbol=sym,
                    shares=init_qty,
                    avg_cost=exec_px,
                    init_entry_price=exec_px,
                    entry_date=dt,
                    entry_idx=idx,
                    stop_price=stop_px,
                    r_per_share=r_share,
                    target_full_shares=full_qty,
                    stage=1,
                    entry_type=cand["entry_type"],
                )

        # 5. 收盤後檢查出場條件（次日 T+1 執行）+ 部分獲利了結 (2R / 3R)
        for sym, p in list(pos.items()):
            bar = lookup.get((dt, sym))
            if not bar:
                continue
            adj_c = bar["adj_close"]
            raw_c = bar["raw_close"]

            if not use_scaling_trailing:
                # A/B 原始出場：-5% 或技術停損、+10% 破5MA、高檔爆量黑K
                if raw_c <= p.stop_price:
                    p.pending_exit_reason = "觸及停損"
                elif raw_c >= p.avg_cost * 1.10 and adj_c < bar["ma5"]:
                    p.pending_exit_reason = "獲利10%破5MA"
                elif adj_c < bar["ma20"]:
                    p.pending_exit_reason = "跌破20MA"
                continue

            # C/D 完整停損＋分批停利＋移動停利
            if raw_c <= p.stop_price or (p.avg_cost - raw_c) * p.shares >= params.risk_hard_cap:
                p.pending_exit_reason = "觸及停損/金額上限"
                continue

            # 移動保本 1R / 2R / 3R
            r_gain = (raw_c - p.init_entry_price) / p.r_per_share if p.r_per_share > 0 else 0.0
            if r_gain >= 1.0 and not p.moved_1r:
                p.stop_price = max(p.stop_price, p.avg_cost)
                p.moved_1r = True

            if r_gain >= 2.0 and not p.sold_2r and p.shares >= 300:
                sell_q = max(100, p.shares // 3)
                proc = _sell_proceeds(raw_c, sell_q, params.fee_rate, params.tax_rate, slip)
                cash += proc
                pnl = proc - p.avg_cost * sell_q
                trades.append({
                    "symbol": sym, "name": name_map.get(sym, sym),
                    "entry_date": p.entry_date, "exit_date": dt, "shares": sell_q,
                    "entry_price": round(p.avg_cost, 2), "exit_price": round(raw_c, 2),
                    "pnl": round(pnl, 2), "ret_pct": round(pnl / (p.avg_cost * sell_q) * 100.0, 2),
                    "hold_days": idx - p.entry_idx, "entry_type": p.entry_type, "reason": "2R分批停利1/3",
                })
                p.shares -= sell_q
                p.sold_2r = True

            if r_gain >= 3.0 and not p.sold_3r and p.shares >= 200:
                sell_q = max(100, p.shares // 2)
                proc = _sell_proceeds(raw_c, sell_q, params.fee_rate, params.tax_rate, slip)
                cash += proc
                pnl = proc - p.avg_cost * sell_q
                trades.append({
                    "symbol": sym, "name": name_map.get(sym, sym),
                    "entry_date": p.entry_date, "exit_date": dt, "shares": sell_q,
                    "entry_price": round(p.avg_cost, 2), "exit_price": round(raw_c, 2),
                    "pnl": round(pnl, 2), "ret_pct": round(pnl / (p.avg_cost * sell_q) * 100.0, 2),
                    "hold_days": idx - p.entry_idx, "entry_type": p.entry_type, "reason": "3R分批停利1/3",
                })
                p.shares -= sell_q
                p.sold_3r = True

            # 移動停利：max(20MA, 近10日最低收盤價 - 0.5*ATR)
            trail_stop = max(bar["ma20"], bar["min_close_10d"] - 0.5 * bar["atr14"])
            if p.sold_2r and adj_c < trail_stop:
                p.pending_exit_reason = "跌破移動停利線"
                continue
            if adj_c < bar["ma20"] and bar["ma20"] < bar["ma20_prev5"]:
                p.pending_exit_reason = "跌破下彎20MA"
                continue

            # D 模式：每週強弱輪動淘汰 (<65分直接淘汰)
            if use_regime_rotation and idx in week_first_indices:
                if bar["score"] < params.eliminate_score:
                    p.pending_exit_reason = "每週輪動淘汰(<65分)"

        # 記錄當日收盤總權益
        mkt_close = sum(p.shares * lookup.get((dt, s), {"raw_close": p.avg_cost})["raw_close"] for s, p in pos.items())
        tot_eq = cash + mkt_close
        eq_rows.append({
            "date": dt,
            "equity": round(tot_eq, 2),
            "invested_ratio": (mkt_close / tot_eq if tot_eq > 0 else 0.0),
            "cash_ratio": (cash / tot_eq if tot_eq > 0 else 1.0),
            "regime": reg["state"],
        })

        # 6. 產生明日候選進場訊號
        pending_entries = candidates_by_date.get(dt, [])[:15]

    return pd.DataFrame(eq_rows), trades, total_divs
