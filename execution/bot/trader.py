"""
trader.py
---------
Handles all order execution via the MetaTrader 5 Python bridge.

MT5 order model:
- Uses lots (0.01 = micro lot minimum on Exness)
- ORDER_TYPE_BUY  → open long
- ORDER_TYPE_SELL → open short
- Positions identified by symbol + magic number
- Close by sending an opposite order equal to open volume

Responsibilities:
- Submit market buy/sell orders
- Close existing positions
- Track open positions (via MT5 API, not just in-memory)
- Query account info
- Graceful error handling and logging
"""

import logging
from typing import Dict, Optional

import MetaTrader5 as mt5

from execution.bot import config

logger = logging.getLogger(__name__)


class Trader:
    def __init__(self, magic: int, lot_size: float, slippage: int):
        """
        Parameters
        ----------
        magic     : Magic number to tag all bot orders
        lot_size  : Default lot size per trade (e.g. 0.01)
        slippage  : Max slippage in points
        """
        self.magic    = magic
        self.lot_size = lot_size
        self.slippage = slippage
        logger.info(
            f"Trader initialized | magic={magic} | lot={lot_size} | slippage={slippage}"
        )

    # ── Position queries ──────────────────────────────────────────────────────

    def get_position(self, canonical: str) -> Optional[dict]:
        """
        Return the open position for a symbol (filtered by magic number), or None.
        Accepts canonical name (e.g. 'EURUSD'); translates to broker symbol internally.

        Returns a dict with keys: ticket, type ('long'/'short'), volume, price_open
        """
        broker_sym = config.to_broker_symbol(canonical)
        positions = mt5.positions_get(symbol=broker_sym)
        if positions is None:
            return None
        for pos in positions:
            if pos.magic == self.magic:
                return {
                    "ticket":     pos.ticket,
                    "type":       "long" if pos.type == mt5.POSITION_TYPE_BUY else "short",
                    "volume":     pos.volume,
                    "price_open": pos.price_open,
                }
        return None

    def get_all_positions(self) -> list:
        """Return all open positions tagged with this bot's magic number."""
        positions = mt5.positions_get()
        if not positions:
            return []
        return [
            {
                "canonical":  config.to_canonical_symbol(p.symbol),
                "symbol":     p.symbol,
                "ticket":     p.ticket,
                "type":       "long" if p.type == mt5.POSITION_TYPE_BUY else "short",
                "volume":     p.volume,
                "price_open": p.price_open,
                "profit":     p.profit,
            }
            for p in positions if p.magic == self.magic
        ]

    # ── Order execution ───────────────────────────────────────────────────────

    def execute_trade(
        self,
        symbol:     str,
        signal:     int,
        stop_loss:  float,
        tp_r:       float = 3.0,
        lot_size:   Optional[float] = None,
    ) -> bool:
        """
        Execute a trade with 1% risk sizing and dynamic TP.

        tp_r = 0.0 means TP is handled externally (consolidation trades)
               use 3R as fallback in that case.
        """
        if signal == 0:
            return False

        broker_sym  = config.to_broker_symbol(symbol)
        current_pos = self.get_position(symbol)

        if signal == 1:
            if current_pos and current_pos["type"] == "long":
                logger.debug(f"{symbol}: Already long, skipping.")
                return False
            if current_pos and current_pos["type"] == "short":
                self._close_position(broker_sym, current_pos)
            return self._open_order_with_risk(
                symbol, broker_sym, mt5.ORDER_TYPE_BUY, stop_loss,
                tp_r if tp_r > 0 else 3.0, lot_size
            )

        if signal == -1:
            if current_pos and current_pos["type"] == "short":
                logger.debug(f"{symbol}: Already short, skipping.")
                return False
            if current_pos and current_pos["type"] == "long":
                self._close_position(broker_sym, current_pos)
            return self._open_order_with_risk(
                symbol, broker_sym, mt5.ORDER_TYPE_SELL, stop_loss,
                tp_r if tp_r > 0 else 3.0, lot_size
            )

        return False

    def _calculate_lot_size(
        self,
        broker_sym:     str,
        entry_price:    float,
        stop_loss:      float,
        risk_pct:       float = 0.01,   # 1% of balance
    ) -> float:
        """
        Calculate lot size based on 1% account risk.

        Formula:
          risk_amount    = balance * risk_pct
          stop_distance  = abs(entry - stop) in price
          stop_points    = stop_distance / point_size
          lot_size       = risk_amount / (stop_points * point_value_per_lot)

        Returns the calculated lot size, clamped to broker min/max.
        """
        try:
            acct = mt5.account_info()
            if acct is None:
                logger.warning("Cannot get account info for lot sizing — using default")
                return self.lot_size

            balance       = float(acct.balance)
            risk_amount   = balance * risk_pct

            sym_info = mt5.symbol_info(broker_sym)
            if sym_info is None:
                logger.warning(f"Cannot get symbol info for {broker_sym} — using default lot")
                return self.lot_size

            point         = sym_info.point
            stop_distance = abs(entry_price - stop_loss)

            if stop_distance <= 0 or point <= 0:
                logger.warning(f"Invalid stop distance or point size — using default lot")
                return self.lot_size

            stop_points   = stop_distance / point

            # Minimum stop distance: at least 10 points
            # Prevents absurdly large lot sizes from tiny stops
            min_stop_points = max(10.0, stop_points)
            if stop_points < min_stop_points:
                logger.debug(
                    f"Stop distance {stop_points:.1f} pts too small — "
                    f"using minimum {min_stop_points:.1f} pts"
                )
                stop_points = min_stop_points

            # tick_value = value of 1 point move for 1 lot
            tick_value    = sym_info.trade_tick_value
            if tick_value <= 0:
                logger.warning(f"Invalid tick value for {broker_sym} — using default lot")
                return self.lot_size

            # Value per point per lot
            point_value_per_lot = tick_value / sym_info.trade_tick_size * point

            if point_value_per_lot <= 0:
                return self.lot_size

            raw_lots = risk_amount / (stop_points * point_value_per_lot)

            # Clamp to broker min/max and round to step
            min_lot  = sym_info.volume_min
            max_lot  = sym_info.volume_max
            lot_step = sym_info.volume_step

            # Round to nearest lot step
            lots = round(raw_lots / lot_step) * lot_step
            lots = max(min_lot, min(max_lot, lots))

            # Hard cap: never risk more than 10 lots regardless of calculation
            lots = min(lots, 10.0)

            logger.debug(
                f"Lot sizing | {broker_sym} | balance={balance:.2f} | "
                f"risk={risk_amount:.2f} | stop_pts={stop_points:.1f} | "
                f"raw_lots={raw_lots:.4f} | final_lots={lots:.4f}"
            )
            return lots

        except Exception as e:
            logger.error(f"Lot sizing error: {e} — using default lot")
            return self.lot_size

    def _open_order_with_risk(
        self,
        canonical:         str,
        broker_sym:        str,
        order_type:        int,
        stop_loss:         float,
        tp_r:              float = 3.0,
        lot_size_override: Optional[float] = None,
    ) -> bool:
        """Send a market order with calculated lot size, SL, and dynamic TP."""
        tick = mt5.symbol_info_tick(broker_sym)
        if tick is None:
            logger.error(f"{canonical} ({broker_sym}): Cannot get tick.")
            return False

        is_buy   = (order_type == mt5.ORDER_TYPE_BUY)
        price    = tick.ask if is_buy else tick.bid
        side_str = "BUY" if is_buy else "SELL"

        # Validate stop direction
        if is_buy and stop_loss >= price:
            logger.error(f"{canonical}: BUY stop ({stop_loss:.5f}) must be below entry ({price:.5f})")
            return False
        if not is_buy and stop_loss <= price:
            logger.error(f"{canonical}: SELL stop ({stop_loss:.5f}) must be above entry ({price:.5f})")
            return False

        # Stop distance
        stop_distance = price - stop_loss if is_buy else stop_loss - price
        if stop_distance <= 0:
            logger.error(f"{canonical}: Zero stop distance")
            return False

        # Enforce broker's minimum stop distance
        # MT5 provides stops_level in points — stop must be at least this far from price
        sym_info = mt5.symbol_info(broker_sym)
        if sym_info is not None and sym_info.trade_stops_level > 0:
            min_stop_dist = sym_info.trade_stops_level * sym_info.point
            if stop_distance < min_stop_dist:
                logger.warning(
                    f"{canonical}: Stop distance {stop_distance:.5f} below broker minimum "
                    f"{min_stop_dist:.5f} ({sym_info.trade_stops_level} pts) — adjusting stop"
                )
                # Push stop further away to meet minimum
                if is_buy:
                    stop_loss = price - min_stop_dist * 1.1   # 10% buffer beyond minimum
                else:
                    stop_loss = price + min_stop_dist * 1.1
                stop_distance = abs(price - stop_loss)

        # Lot size
        lots = lot_size_override if lot_size_override is not None else \
               self._calculate_lot_size(broker_sym, price, stop_loss)

        # Take profit at tp_r × stop distance
        take_profit = (price + stop_distance * tp_r) if is_buy else \
                      (price - stop_distance * tp_r)

        # Round to symbol digits (sym_info already fetched above)
        digits   = sym_info.digits if sym_info else 5
        stop_loss   = round(stop_loss,   digits)
        take_profit = round(take_profit, digits)

        request = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       broker_sym,
            "volume":       lots,
            "type":         order_type,
            "price":        price,
            "sl":           stop_loss,
            "tp":           take_profit,
            "slippage":     self.slippage,
            "magic":        self.magic,
            "comment":      "TradingBot",
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)

        if result is None:
            logger.error(f"{canonical}: order_send returned None. {mt5.last_error()}")
            return False

        if result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.info(
                f"ORDER FILLED | {side_str} {lots} lots {canonical} ({broker_sym}) "
                f"@ {result.price:.5f} | SL={stop_loss:.5f} | TP={take_profit:.5f} "
                f"({tp_r}R) | ticket={result.order}"
            )
            return True
        else:
            logger.error(
                f"ORDER FAILED | {side_str} {canonical} | "
                f"retcode={result.retcode} | {result.comment}"
            )
            return False

    def place_limit_order(
        self,
        symbol:      str,
        signal:      int,
        limit_price: float,
        stop_loss:   float,
        tp_r:        float = 3.0,
        lot_size:    Optional[float] = None,
    ) -> Optional[int]:
        """
        Place a limit order at the specified price.
        Returns the MT5 order ticket if successful, None otherwise.

        Used by M2: limit order at 61.8% retracement of liq-run candle.
        Valid only for the current candle — caller must cancel if not filled.
        """
        if signal == 0:
            return None

        broker_sym = config.to_broker_symbol(symbol)
        tick = mt5.symbol_info_tick(broker_sym)
        if tick is None:
            logger.error(f"{symbol}: Cannot get tick for limit order.")
            return None

        is_buy    = (signal == 1)
        side_str  = "BUY" if is_buy else "SELL"
        cur_price = tick.ask if is_buy else tick.bid

        # Validate limit price direction
        if is_buy and limit_price >= cur_price:
            logger.debug(f"{symbol}: BUY limit {limit_price:.5f} >= current {cur_price:.5f} — skip")
            return None
        if not is_buy and limit_price <= cur_price:
            logger.debug(f"{symbol}: SELL limit {limit_price:.5f} <= current {cur_price:.5f} — skip")
            return None

        # Validate stop direction
        if is_buy and stop_loss >= limit_price:
            logger.error(f"{symbol}: BUY stop {stop_loss:.5f} must be below limit {limit_price:.5f}")
            return None
        if not is_buy and stop_loss <= limit_price:
            logger.error(f"{symbol}: SELL stop {stop_loss:.5f} must be above limit {limit_price:.5f}")
            return None

        # Calculate lot size based on limit price (not current price)
        lots = lot_size if lot_size is not None else \
               self._calculate_lot_size(broker_sym, limit_price, stop_loss)

        # TP at tp_r × stop distance from limit price
        stop_distance = abs(limit_price - stop_loss)

        # Enforce broker's minimum stop distance from limit price
        sym_info = mt5.symbol_info(broker_sym)
        if sym_info is not None and sym_info.trade_stops_level > 0:
            min_stop_dist = sym_info.trade_stops_level * sym_info.point
            if stop_distance < min_stop_dist:
                logger.warning(
                    f"{symbol}: Limit order stop distance {stop_distance:.5f} below "
                    f"broker minimum {min_stop_dist:.5f} — adjusting stop"
                )
                if is_buy:
                    stop_loss = limit_price - min_stop_dist * 1.1
                else:
                    stop_loss = limit_price + min_stop_dist * 1.1
                stop_distance = abs(limit_price - stop_loss)

        take_profit   = (limit_price + stop_distance * tp_r) if is_buy else \
                        (limit_price - stop_distance * tp_r)

        digits      = sym_info.digits if sym_info else 5
        limit_price = round(limit_price, digits)
        stop_loss   = round(stop_loss,   digits)
        take_profit = round(take_profit, digits)

        order_type = mt5.ORDER_TYPE_BUY_LIMIT if is_buy else mt5.ORDER_TYPE_SELL_LIMIT

        request = {
            "action":       mt5.TRADE_ACTION_PENDING,
            "symbol":       broker_sym,
            "volume":       lots,
            "type":         order_type,
            "price":        limit_price,
            "sl":           stop_loss,
            "tp":           take_profit,
            "slippage":     self.slippage,
            "magic":        self.magic,
            "comment":      "TradingBot_M2",
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_RETURN,
        }

        result = mt5.order_send(request)

        if result is None:
            logger.error(f"{symbol}: limit order_send returned None. {mt5.last_error()}")
            return None

        if result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.info(
                f"LIMIT ORDER PLACED | {side_str} {lots} lots {symbol} "
                f"@ {limit_price:.5f} | SL={stop_loss:.5f} | TP={take_profit:.5f} "
                f"({tp_r}R) | ticket={result.order}"
            )
            return result.order
        else:
            logger.error(
                f"LIMIT ORDER FAILED | {side_str} {symbol} | "
                f"retcode={result.retcode} | {result.comment}"
            )
            return None

    def cancel_order(self, ticket: int) -> bool:
        """Cancel a pending limit order by ticket number."""
        request = {
            "action": mt5.TRADE_ACTION_REMOVE,
            "order":  ticket,
        }
        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.info(f"LIMIT ORDER CANCELLED | ticket={ticket}")
            return True
        else:
            retcode = result.retcode if result else "None"
            logger.warning(f"Cancel failed | ticket={ticket} | retcode={retcode}")
            return False

    def get_pending_orders(self) -> list:
        """Return all pending orders tagged with this bot's magic number."""
        orders = mt5.orders_get()
        if not orders:
            return []
        return [
            {
                "ticket":      o.ticket,
                "symbol":      config.to_canonical_symbol(o.symbol),
                "type":        "BUY_LIMIT" if o.type == mt5.ORDER_TYPE_BUY_LIMIT else "SELL_LIMIT",
                "price":       o.price_open,
                "sl":          o.sl,
                "tp":          o.tp,
                "volume":      o.volume_current,
            }
            for o in orders if o.magic == self.magic
        ]

    def _close_position(self, broker_sym: str, position: dict) -> bool:
        """Close an existing position by sending the opposite order."""
        close_type = (
            mt5.ORDER_TYPE_SELL if position["type"] == "long" else mt5.ORDER_TYPE_BUY
        )
        tick = mt5.symbol_info_tick(broker_sym)
        if tick is None:
            logger.error(f"{broker_sym}: Cannot get tick for close.")
            return False

        price = tick.bid if close_type == mt5.ORDER_TYPE_SELL else tick.ask

        request = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       broker_sym,
            "volume":       position["volume"],
            "type":         close_type,
            "position":     position["ticket"],
            "price":        price,
            "slippage":     self.slippage,
            "magic":        self.magic,
            "comment":      "TradingBot_Close",
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)

        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.info(
                f"POSITION CLOSED | {broker_sym} ({position['type']}) "
                f"| ticket={position['ticket']} | price={result.price:.5f}"
            )
            return True
        else:
            retcode = result.retcode if result else "None"
            comment = result.comment if result else mt5.last_error()
            logger.error(f"CLOSE FAILED | {broker_sym} | retcode={retcode} | {comment}")
            return False

    def close_all_positions(self) -> None:
        """Close all open positions tagged with this bot's magic number."""
        for pos in self.get_all_positions():
            self._close_position(pos["symbol"], pos)  # pos["symbol"] is already broker name
        logger.info("All bot positions closed.")

    # ── Account info ──────────────────────────────────────────────────────────

    def get_account_summary(self) -> dict:
        """Return key account metrics for logging."""
        info = mt5.account_info()
        if info is None:
            logger.error(f"Failed to get account info: {mt5.last_error()}")
            return {}
        return {
            "login":        info.login,
            "balance":      info.balance,
            "equity":       info.equity,
            "margin":       info.margin,
            "free_margin":  info.margin_free,
            "profit":       info.profit,
            "leverage":     info.leverage,
            "currency":     info.currency,
        }
