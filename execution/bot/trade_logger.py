"""
trade_logger.py
---------------
Records every trade with full context for ML training and performance analysis.

Tracks:
  - Bias TF and Entry TF for every trade
  - Trade type: TREND (bias and entry same direction) or PULLBACK (entry against bias)
  - Multiple TP levels: 2R, 2.5R, 3R, 3.5R, 4R, 5R, 6R, 7R
  - Whether price reached each TP level (for optimal TP analysis)
  - Best TP achieved per trade
  - Performance breakdown by: alignment, trade type, entry model, timeframe

This enables answering:
  - What is the best TP for pullback trades on M15→M1?
  - What is the best TP for trend trades on D1→H1?
  - Which entry model performs best on which alignment?
"""

import csv
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

ROOT          = Path(__file__).resolve().parents[2]
TRADE_LOG_CSV = ROOT / "data" / "trade_log.csv"

# TP levels to track (multiples of R)
TP_LEVELS = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0]


# ── Trade record ──────────────────────────────────────────────────────────────

@dataclass
class TradeRecord:
    # ── Identity ──────────────────────────────────────────────────────────
    trade_id:       str   = ""
    timestamp:      str   = ""
    symbol:         str   = ""

    # ── Alignment ─────────────────────────────────────────────────────────
    bias_tf:        str   = ""    # e.g. "M15", "H1", "D1"
    entry_tf:       str   = ""    # e.g. "M1", "M5", "H1"

    # ── Trade type ────────────────────────────────────────────────────────
    # TREND:    bias TF and entry TF both moving in same direction
    # PULLBACK: entry TF moving against bias TF (trading the pullback)
    trade_type:     str   = ""    # "TREND" or "PULLBACK"

    # ── Signal context ────────────────────────────────────────────────────
    entry_model:    str   = ""    # M1-A, M1-B, M2, M3, M4, M5
    direction:      int   = 0     # 1=BUY, -1=SELL
    confidence:     float = 0.0

    # Market states at signal time
    bias_state:     str   = ""    # TREND_BUY, TREND_SELL, CONSOLIDATION etc.
    entry_state:    str   = ""
    cof_active:     bool  = False
    cof_confirmed:  bool  = False
    liq_run:        bool  = False      # entry TF liq-run
    bias_liq_run:   bool  = False      # bias TF liq-run (closed bar)
    bias_live_liq_run: bool = False    # bias TF live intra-bar liq-run
    fvg_present:    bool  = False

    # CS rankings
    cs_engine_type: str   = ""
    cs_base_rank:   int   = 0
    cs_quote_rank:  int   = 0
    cs_rank_diff:   int   = 0
    cs_top3:        str   = ""
    cs_bot3:        str   = ""

    # Session context
    session_5pm:    str   = ""
    session_9pm:    str   = ""
    session_1am:    str   = ""
    session_5am:    str   = ""
    is_pre_london:  bool  = False

    # ── Trade parameters ──────────────────────────────────────────────────
    entry_price:    float = 0.0
    stop_loss:      float = 0.0
    risk_pips:      float = 0.0   # stop distance in pips
    lot_size:       float = 0.0

    # TP levels (price targets at each R multiple)
    tp_2r:          float = 0.0
    tp_2_5r:        float = 0.0
    tp_3r:          float = 0.0
    tp_3_5r:        float = 0.0
    tp_4r:          float = 0.0
    tp_5r:          float = 0.0
    tp_6r:          float = 0.0
    tp_7r:          float = 0.0

    # ── Outcome ───────────────────────────────────────────────────────────
    close_price:    float = 0.0
    close_time:     str   = ""
    pnl_usd:        float = 0.0
    pnl_pips:       float = 0.0
    rr_achieved:    float = 0.0   # actual R:R at close

    # Which TP levels price reached before close
    reached_2r:     bool  = False
    reached_2_5r:   bool  = False
    reached_3r:     bool  = False
    reached_3_5r:   bool  = False
    reached_4r:     bool  = False
    reached_5r:     bool  = False
    reached_6r:     bool  = False
    reached_7r:     bool  = False

    # Best TP level reached
    best_rr_reached: float = 0.0

    # Max adverse excursion (how far against us before close)
    max_adverse_pips: float = 0.0

    outcome:        str   = "OPEN"  # WIN, LOSS, BREAKEVEN, OPEN
    hold_bars:      int   = 0
    mt5_ticket:     int   = 0

    # ML label
    label:          int   = -1    # 1=WIN, 0=LOSS, -1=OPEN


# ── Trade Logger ──────────────────────────────────────────────────────────────

class TradeLogger:

    def __init__(self):
        self._records: Dict[str, TradeRecord] = {}
        self._open_tickets: Dict[int, str]    = {}
        TRADE_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_csv_header()
        logger.info(f"TradeLogger initialised. Log: {TRADE_LOG_CSV}")

    # ── Log a new signal ──────────────────────────────────────────────────────

    def log_signal(
        self,
        symbol:        str,
        bias_tf:       str,
        entry_tf:      str,
        signal,
        bias_state,
        entry_state,
        cs_engine,
        session,
        entry_price:   float,
        stop_loss:     float,
        lot_size:      float,
        mt5_ticket:    int = 0,
    ) -> str:
        from execution.bot.strategy.market_state import ChangeOfFlow, MarketState
        from execution.bot.strategy.currency_strength_v2 import CurrencyStrengthEngineV2
        import execution.bot.config as config

        trade_id = (
            f"{symbol}_{bias_tf}{entry_tf}_"
            f"{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
        )
        ts = datetime.now(timezone.utc).isoformat()

        # ── Trade type: TREND or PULLBACK ─────────────────────────────────
        # TREND:    bias TF and entry TF both in same direction
        # PULLBACK: entry TF moving against bias TF
        bias_s  = bias_state.state.value
        entry_s = entry_state.state.value

        if signal.direction == 1:
            # BUY trade
            if "TREND_BUY" in bias_s or "INCLINED_BUY" in bias_s:
                if "TREND_SELL" in entry_s or "INCLINED_SELL" in entry_s:
                    trade_type = "PULLBACK"   # entry TF selling against bullish bias
                else:
                    trade_type = "TREND"
            else:
                trade_type = "PULLBACK"
        else:
            # SELL trade
            if "TREND_SELL" in bias_s or "INCLINED_SELL" in bias_s:
                if "TREND_BUY" in entry_s or "INCLINED_BUY" in entry_s:
                    trade_type = "PULLBACK"   # entry TF buying against bearish bias
                else:
                    trade_type = "TREND"
            else:
                trade_type = "PULLBACK"

        # ── CS context ────────────────────────────────────────────────────
        sym_upper = symbol.upper()
        sym_no_usd = sym_upper[:-3] if sym_upper.endswith("USD") else sym_upper
        base  = sym_upper[:3]
        quote = sym_upper[3:6] if len(sym_upper) >= 6 else "USD"

        # CS V2 is the only engine — log snapshot rankings for the bias TF
        cs_type = "cs_v2"
        try:
            # For non-forex assets (metals, crypto, oil, indices) — log asset bias
            # For forex — log strong/weak currency groups
            asset_bias = cs_engine.get_asset_bias(symbol, bias_tf)
            if asset_bias != "skip":
                # Non-forex asset — has its own bias
                top3 = f"{symbol}:{asset_bias}"
                bot3 = ""
                base_rank  = 1 if asset_bias == "bullish" else 0
                quote_rank = 0
            else:
                # Forex — log currency strength groups
                strong_grp, weak_grp = cs_engine.get_strong_weak(bias_tf)
                top3 = " > ".join(strong_grp[:3]) if strong_grp else ""
                bot3 = " < ".join(weak_grp[:3])   if weak_grp   else ""
                ranking_order = strong_grp + [
                    c for c in weak_grp if c not in strong_grp
                ]
                base_rank  = ranking_order.index(base)  + 1 if base  in ranking_order else 0
                quote_rank = ranking_order.index(quote) + 1 if quote in ranking_order else 0
        except Exception:
            top3 = bot3 = ""
            base_rank = quote_rank = 0

        # ── Session context ───────────────────────────────────────────────
        def _sess(c) -> str:
            if c is None: return "?"
            return "BULL" if c.is_bullish else "BEAR" if c.is_bearish else "CONSOL"

        # ── TP levels at each R multiple ──────────────────────────────────
        risk = abs(entry_price - stop_loss)

        def _tp(r: float) -> float:
            if signal.direction == 1:
                return round(entry_price + risk * r, 5)
            else:
                return round(entry_price - risk * r, 5)

        # ── FVG present ───────────────────────────────────────────────────
        fvg_type    = "bullish" if signal.direction == 1 else "bearish"
        fvg_present = any(
            not f.filled and f.fvg_type == fvg_type
            for f in entry_state.fvgs
        )

        record = TradeRecord(
            trade_id       = trade_id,
            timestamp      = ts,
            symbol         = symbol,
            bias_tf        = bias_tf,
            entry_tf       = entry_tf,
            trade_type     = trade_type,
            entry_model    = signal.entry_model,
            direction      = signal.direction,
            confidence     = signal.confidence,
            bias_state     = bias_s,
            entry_state    = entry_s,
            cof_active     = entry_state.change_of_flow.value != "NONE",
            cof_confirmed  = entry_state.cof_confirmed,
            liq_run        = entry_state.liquidity_run,
            fvg_present    = fvg_present,
            cs_engine_type = cs_type,
            cs_base_rank   = base_rank,
            cs_quote_rank  = quote_rank,
            cs_rank_diff   = abs(base_rank - quote_rank),
            cs_top3        = top3,
            cs_bot3        = bot3,
            session_5pm    = _sess(session.get_candle(1)),
            session_9pm    = _sess(session.get_candle(2)),
            session_1am    = _sess(session.get_candle(3)),
            session_5am    = _sess(session.get_candle(4)),
            is_pre_london  = session.is_pre_london(pd.Timestamp.now(tz="UTC")),
            entry_price    = entry_price,
            stop_loss      = stop_loss,
            risk_pips      = round(risk * 10000, 1),
            lot_size       = lot_size,
            tp_2r          = _tp(2.0),
            tp_2_5r        = _tp(2.5),
            tp_3r          = _tp(3.0),
            tp_3_5r        = _tp(3.5),
            tp_4r          = _tp(4.0),
            tp_5r          = _tp(5.0),
            tp_6r          = _tp(6.0),
            tp_7r          = _tp(7.0),
            outcome        = "OPEN",
            label          = -1,
            mt5_ticket     = mt5_ticket,
        )

        self._records[trade_id] = record
        if mt5_ticket:
            self._open_tickets[mt5_ticket] = trade_id

        self._append_csv(record)
        logger.info(
            f"TradeLogger: {trade_id} | {trade_type} | "
            f"{signal.entry_model} | {'BUY' if signal.direction==1 else 'SELL'} | "
            f"bias={bias_tf}({bias_s}) | entry={entry_tf}({entry_s}) | "
            f"entry={entry_price:.5f} | stop={stop_loss:.5f} | "
            f"TP levels: 2R={_tp(2.0):.5f} 3R={_tp(3.0):.5f} 5R={_tp(5.0):.5f}"
        )
        return trade_id

    # ── Update open trade with price extremes ─────────────────────────────────

    def update_open_trade(self, mt5_ticket: int, current_price: float) -> None:
        """
        Called periodically to track which TP levels price has reached.
        Updates reached_Xr flags and best_rr_reached.
        """
        trade_id = self._open_tickets.get(mt5_ticket)
        if not trade_id or trade_id not in self._records:
            return

        rec  = self._records[trade_id]
        risk = abs(rec.entry_price - rec.stop_loss)
        if risk <= 0:
            return

        # Calculate current RR
        if rec.direction == 1:
            current_rr = (current_price - rec.entry_price) / risk
        else:
            current_rr = (rec.entry_price - current_price) / risk

        # Update reached flags
        tp_map = {
            2.0: "reached_2r",   2.5: "reached_2_5r",
            3.0: "reached_3r",   3.5: "reached_3_5r",
            4.0: "reached_4r",   5.0: "reached_5r",
            6.0: "reached_6r",   7.0: "reached_7r",
        }
        for r, attr in tp_map.items():
            if current_rr >= r:
                setattr(rec, attr, True)

        # Update best RR reached
        reached = [r for r in TP_LEVELS if getattr(rec, tp_map[r], False)]
        rec.best_rr_reached = max(reached) if reached else 0.0

    # ── Close a trade ─────────────────────────────────────────────────────────

    def close_trade(
        self,
        mt5_ticket:  int,
        close_price: float,
        pnl_usd:     float,
        hold_bars:   int = 0,
    ) -> None:
        trade_id = self._open_tickets.get(mt5_ticket)
        if not trade_id or trade_id not in self._records:
            return

        rec = self._records[trade_id]
        rec.close_price = close_price
        rec.close_time  = datetime.now(timezone.utc).isoformat()
        rec.pnl_usd     = pnl_usd
        rec.hold_bars   = hold_bars

        if rec.entry_price > 0:
            rec.pnl_pips = round(
                (close_price - rec.entry_price) * rec.direction * 10000, 1
            )

        risk = abs(rec.entry_price - rec.stop_loss)
        if risk > 0:
            rec.rr_achieved = round(
                abs(close_price - rec.entry_price) / risk * rec.direction, 2
            )

        # Final TP level check at close
        self.update_open_trade(mt5_ticket, close_price)

        if pnl_usd > 0:
            rec.outcome = "WIN"
            rec.label   = 1
        elif pnl_usd < 0:
            rec.outcome = "LOSS"
            rec.label   = 0
        else:
            rec.outcome = "BREAKEVEN"
            rec.label   = 0

        self._open_tickets.pop(mt5_ticket, None)
        self._update_csv(rec)

        logger.info(
            f"TradeLogger: closed {trade_id} | {rec.outcome} | "
            f"PnL=${pnl_usd:.2f} | RR={rec.rr_achieved:.2f} | "
            f"Best TP reached: {rec.best_rr_reached}R | "
            f"type={rec.trade_type} | {rec.bias_tf}→{rec.entry_tf}"
        )

    # ── Performance analysis ──────────────────────────────────────────────────

    def get_training_data(self) -> pd.DataFrame:
        closed = [r for r in self._records.values() if r.label != -1]
        if not closed:
            return pd.DataFrame()
        return pd.DataFrame([asdict(r) for r in closed])

    def get_performance_by_alignment(self) -> pd.DataFrame:
        """Win rate and avg RR per bias_tf→entry_tf alignment."""
        df = self.get_training_data()
        if df.empty:
            return pd.DataFrame()
        df["alignment"] = df["bias_tf"] + "→" + df["entry_tf"]
        return self._summarise(df, "alignment")

    def get_performance_by_trade_type(self) -> pd.DataFrame:
        """Win rate and best TP per TREND vs PULLBACK."""
        df = self.get_training_data()
        if df.empty:
            return pd.DataFrame()
        return self._summarise(df, "trade_type")

    def get_performance_by_model(self) -> pd.DataFrame:
        """Win rate per entry model."""
        df = self.get_training_data()
        if df.empty:
            return pd.DataFrame()
        return self._summarise(df, "entry_model")

    def get_optimal_tp_analysis(self) -> pd.DataFrame:
        """
        For each grouping, show what % of trades reached each TP level.
        Helps determine the optimal TP for each scenario.
        """
        df = self.get_training_data()
        if df.empty:
            return pd.DataFrame()

        df["alignment"] = df["bias_tf"] + "→" + df["entry_tf"]
        rows = []
        for group_col in ["alignment", "trade_type", "entry_model"]:
            for group_val in df[group_col].unique():
                subset = df[df[group_col] == group_val]
                n = len(subset)
                row = {"group_by": group_col, "group_value": group_val, "trades": n}
                for r in TP_LEVELS:
                    col = f"reached_{str(r).replace('.', '_')}r"
                    if col in subset.columns:
                        row[f"pct_{r}R"] = round(subset[col].mean() * 100, 1)
                rows.append(row)
        return pd.DataFrame(rows)

    def export_training_csv(self) -> Path:
        df = self.get_training_data()
        if df.empty:
            return TRADE_LOG_CSV
        out = ROOT / "data" / "ml_training_data.csv"
        df.to_csv(out, index=False)
        logger.info(f"TradeLogger: exported {len(df)} trades → {out}")
        return out

    def _summarise(self, df: pd.DataFrame, group_col: str) -> pd.DataFrame:
        rows = []
        for val in df[group_col].unique():
            s = df[df[group_col] == val]
            wins  = (s["label"] == 1).sum()
            total = len(s)
            rows.append({
                group_col:       val,
                "trades":        total,
                "wins":          wins,
                "win_rate_pct":  round(wins / total * 100, 1) if total > 0 else 0,
                "avg_rr":        round(s["rr_achieved"].mean(), 2),
                "avg_best_rr":   round(s["best_rr_reached"].mean(), 2),
                "pct_reach_3R":  round(s["reached_3r"].mean() * 100, 1) if "reached_3r" in s else 0,
                "pct_reach_5R":  round(s["reached_5r"].mean() * 100, 1) if "reached_5r" in s else 0,
            })
        return pd.DataFrame(rows).sort_values("win_rate_pct", ascending=False)

    # ── CSV helpers ───────────────────────────────────────────────────────────

    def _ensure_csv_header(self) -> None:
        if not TRADE_LOG_CSV.exists():
            dummy = TradeRecord()
            with open(TRADE_LOG_CSV, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=asdict(dummy).keys())
                writer.writeheader()

    def _append_csv(self, record: TradeRecord) -> None:
        with open(TRADE_LOG_CSV, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=asdict(record).keys())
            writer.writerow(asdict(record))

    def _update_csv(self, record: TradeRecord) -> None:
        try:
            df = pd.read_csv(TRADE_LOG_CSV)
            mask = df["trade_id"] == record.trade_id
            if mask.any():
                for k, v in asdict(record).items():
                    df.loc[mask, k] = v
                df.to_csv(TRADE_LOG_CSV, index=False)
        except Exception as e:
            logger.warning(f"TradeLogger: could not update CSV: {e}")
