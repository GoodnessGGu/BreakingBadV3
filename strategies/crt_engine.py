"""
strategies/crt_engine.py - Autonomous Institutional Candle Range Theory (CRT) Engine
Upgraded for:
1. Real Multi-Timeframe Anchor Range Tracking (TRUE 1-Hour candles for H1_ANCHOR mode).
2. Institutional Killzone Timing (London Open 07:00-10:00 UTC | NY Open 12:30-16:00 UTC).
3. Trend Filter: 50 EMA on 1-Hour candles.
4. Dual-Ticket Partial Take-Profit Execution:
   - Leg 1 (50% size): Takes profit at +1.0R (banks guaranteed profit).
   - Leg 2 (50% size): Automatically moves SL to Breakeven when Leg 1 hits TP1, targets +2.2R runner.
5. High-resolution TradingView Pro graphical Telegram alerts.
"""

import time
import logging
import asyncio
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List, Tuple, Set, Callable
import pandas as pd
import numpy as np

from clients.forex_mcp_client import IQForexMCPClient, resolve_dual_ticket_positions
from utils.chart_generator import (
    generate_trade_execution_chart,
    generate_breakeven_chart,
    generate_trade_close_chart,
    generate_ict_setup_chart
)

try:
    from gsheet_logger import gsheet_logger
except ImportError:
    try:
        from utils.gsheet_logger import gsheet_logger
    except ImportError:
        gsheet_logger = None

logger = logging.getLogger("CRTEngine")

CRT_INSTRUMENT_PROFILES: Dict[str, Dict[str, Any]] = {
    "EURUSD": {
        "symbol": "EURUSD",
        "name": "EUR/USD",
        "asset_id": 1,
        "instrument_id": "mf.1",
        "min_sweep": 0.0004,
        "max_sweep": 0.0035,
        "sl_buffer": 0.0003,
        "default_lots": 0.1,
        "min_lots": 0.001,
        "contract_size": 100000,
        "target_rr": 2.2,
        "digits": 5,
        "mode": "ASIAN_JUDAS"
    },
    "GBPUSD": {
        "symbol": "GBPUSD",
        "name": "GBP/USD",
        "asset_id": 5,
        "instrument_id": "mf.5",
        "min_sweep": 0.0005,
        "max_sweep": 0.0040,
        "sl_buffer": 0.0004,
        "default_lots": 0.1,
        "min_lots": 0.001,
        "contract_size": 100000,
        "target_rr": 2.2,
        "digits": 5,
        "mode": "ASIAN_JUDAS"
    },
    "BTCUSD": {
        "symbol": "BTCUSD",
        "name": "Bitcoin (BTC/USD)",
        "asset_id": 816,
        "instrument_id": "mcrpt.816",
        "min_sweep": 120.0,
        "max_sweep": 1500.0,
        "sl_buffer": 150.0,      # Realistic buffer matching BTC volatility
        "default_lots": 0.02,     # Split into two 0.01 micro-lots
        "min_lots": 0.001,
        "contract_size": 1,
        "target_rr": 2.2,
        "digits": 2,
        "mode": "H1_ANCHOR"
    },
    "XAUUSD": {
        "symbol": "XAUUSD",
        "name": "Gold (XAU/USD)",
        "asset_id": 74,
        "instrument_id": "mcfd.74",
        "min_sweep": 3.0,
        "max_sweep": 35.0,
        "sl_buffer": 2.5,
        "default_lots": 2.0,      # Two 1.0-lot tickets
        "min_lots": 1.0,
        "contract_size": 100,
        "target_rr": 2.2,
        "digits": 2,
        "mode": "H1_ANCHOR"
    }
}


class CRTStrategyEngine:
    """
    Autonomous Institutional Candle Range Theory (CRT) Execution Engine.
    Specialized for Forex (EURUSD, GBPUSD), Crypto (BTCUSD), and Metals.
    """

    def __init__(
        self,
        mcp_client: IQForexMCPClient,
        symbols: Optional[List[str]] = None,
        account_type: str = "training",
        lots: float = 1.0,
        leverage: int = 100,
        notify_callback: Optional[Callable] = None,
        notify_photo_callback: Optional[Callable] = None
    ):
        self.mcp = mcp_client
        self.symbols = symbols or ["EURUSD", "BTCUSD"]
        self.account_type = account_type
        self.lots = lots
        self.leverage = leverage
        self.notify_cb = notify_callback
        self.notify_photo_cb = notify_photo_callback

        self.is_enabled: bool = True
        self.is_running: bool = False
        self.balance_id: Optional[int] = None
        self.active_trades: Dict[str, Optional[Dict[str, Any]]] = {s: None for s in self.symbols}
        self.enabled_symbols: Set[str] = set(self.symbols)
        self.unavailable_cooldown: Dict[str, float] = {}
        self.placed_position_ids: Set[str] = set()
        self.logged_trade_ids: Set[str] = set()
        self.last_trade_bar: Dict[str, str] = {}
        self.last_trade_time: Dict[str, float] = {}

    def set_notification_callback(self, cb: Callable):
        self.notify_cb = cb

    def set_photo_notification_callback(self, cb: Callable):
        self.notify_photo_cb = cb

    def set_balance(self, balance_id: int, account_type: str = "training"):
        self.balance_id = balance_id
        self.account_type = account_type
        logger.info(f"⚡ [CRTEngine] Balance ID set to: {balance_id} ({account_type.upper()})")

    def toggle(self) -> bool:
        self.is_enabled = not self.is_enabled
        logger.info(f"🔄 [CRTEngine] Master Switch: {'ENABLED' if self.is_enabled else 'DISABLED'}")
        return self.is_enabled

    def toggle_symbol(self, symbol: str) -> bool:
        if symbol in self.enabled_symbols:
            self.enabled_symbols.remove(symbol)
            state = False
        else:
            self.enabled_symbols.add(symbol)
            state = True
        logger.info(f"🔄 [CRTEngine] Asset {symbol}: {'ENABLED' if state else 'DISABLED'}")
        return state

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": self.is_enabled,
            "running": self.is_running,
            "account_type": self.account_type,
            "enabled_symbols": list(self.enabled_symbols),
            "lots": self.lots,
            "leverage": self.leverage,
            "active_trades": self.active_trades
        }

    async def notify_text(self, text: str):
        if self.notify_cb:
            try:
                await self.notify_cb(text)
            except Exception as e:
                logger.error(f"[CRTEngine] Text notification failed: {e}")

    async def notify_photo(self, photo_bytes: Optional[bytes], caption: str = ""):
        if self.notify_photo_cb and photo_bytes:
            try:
                await self.notify_photo_cb(photo_bytes, caption)
            except Exception as e:
                logger.error(f"[CRTEngine] Photo notification failed: {e}")
                await self.notify_text(caption)
        else:
            await self.notify_text(caption)

    def is_killzone_active(self, symbol: str) -> Tuple[bool, str]:
        """Returns True if within active trading killzones. Aligned with quantitative CRT study."""
        now = datetime.now(timezone.utc)
        mins = now.hour * 60 + now.minute
        if 420 <= mins <= 600:
            return True, "LONDON_OPEN"
        if 750 <= mins <= 960:
            return True, "NEW_YORK_OPEN"
        if symbol == "BTCUSD" and (1080 <= mins <= 1260):
            return True, "CRYPTO_US_SESSION"
        return False, "OFF_HOURS"

    def get_market_price(self, symbol: str) -> Dict[str, float]:
        profile = CRT_INSTRUMENT_PROFILES.get(symbol)
        if not profile:
            return {"buy": 0.0, "sell": 0.0, "mid": 0.0}

        try:
            candles = self.mcp.get_candles(asset_id=profile["asset_id"], size=60, count=2)
            if candles and len(candles) > 0:
                last_c = candles[-1]
                px = float(last_c.get("close", last_c.get("c", 0.0)))
                if px > 0:
                    return {"buy": px, "sell": px, "mid": px}
        except Exception as e:
            logger.debug(f"[CRTEngine] Candle price fetch error for {symbol}: {e}")

        lev = min(self.leverage, 20 if symbol == "BTCUSD" else self.leverage)
        try:
            p = self.mcp.calculate_order_size(
                asset_id=profile["asset_id"], balance_currency="USD",
                lots=self.lots, leverage=lev
            )
            if isinstance(p, dict) and "buy_price" in p and "sell_price" in p:
                buy = float(p.get("buy_price", 0.0))
                sell = float(p.get("sell_price", 0.0))
                if buy > 0 and sell > 0:
                    return {"buy": buy, "sell": sell, "mid": (buy + sell) / 2}
        except Exception:
            pass

        return {"buy": 0.0, "sell": 0.0, "mid": 0.0}

    async def run_loop(self):
        """Continuous async monitoring loop for active CRT instruments."""
        self.is_running = True
        logger.info(f"🚀 [CRTEngine] Activated for: {list(self.enabled_symbols)} (Account: {self.account_type})")

        while self.is_running:
            try:
                if self.is_enabled:
                    for symbol in list(self.enabled_symbols):
                        if symbol in CRT_INSTRUMENT_PROFILES:
                            await self._evaluate_symbol_cycle(symbol)
                            await asyncio.sleep(2.0)  # Stagger requests between assets
            except Exception as e:
                logger.error(f"[CRTEngine] Error in execution cycle: {e}", exc_info=True)

            await asyncio.sleep(20)

    async def _evaluate_symbol_cycle(self, symbol: str):
        if time.time() < self.unavailable_cooldown.get(symbol, 0.0):
            return

        # Cooldown guard: enforce spacing between trades on the same symbol (5 mins)
        if (time.time() - self.last_trade_time.get(symbol, 0.0)) < 300:
            return

        profile = CRT_INSTRUMENT_PROFILES[symbol]
        asset_id = profile["asset_id"]

        cur_px = self.get_market_price(symbol)
        if not cur_px or cur_px.get("mid", 0.0) <= 0:
            return

        # 1. Manage active dual-ticket trade if open in memory
        if self.active_trades.get(symbol):
            await self._manage_active_trade(symbol, cur_px)
            return

        # 2. Broker-Level Position Check: NEVER open duplicate if broker already has open positions
        try:
            open_positions = self.mcp.list_positions(balance_id=self.balance_id)
            if open_positions is not None:
                asset_open = [p for p in open_positions if p.get("asset_id") == asset_id]
                if asset_open:
                    logger.info(f"🔄 [CRTEngine] Found {len(asset_open)} existing broker position(s) for {symbol} (Asset {asset_id}). Reconnecting active trade tracking.")
                    first_pos = asset_open[0]
                    p1 = str(asset_open[0].get("position_id") or asset_open[0].get("id"))
                    p2 = str(asset_open[1].get("position_id") or asset_open[1].get("id")) if len(asset_open) >= 2 else None
                    side = (first_pos.get("direction") or first_pos.get("side") or "buy").upper()
                    entry_px = float(first_pos.get("open_price") or cur_px["mid"])
                    sl_px = float(first_pos.get("stop_loss") or 0.0)
                    tp_px = float(first_pos.get("take_profit") or 0.0)
                    self.active_trades[symbol] = {
                        "symbol": symbol,
                        "side": side,
                        "entry_price": entry_px,
                        "sl_price": sl_px,
                        "initial_sl": sl_px,
                        "tp1": tp_px,
                        "tp2": tp_px,
                        "leg1_pos_id": p1 if p2 else None,
                        "leg2_pos_id": p2 if p2 else p1,
                        "lot_tp1": float(first_pos.get("count") or self.lots * 0.5),
                        "lot_runner": float(asset_open[1].get("count") if p2 else first_pos.get("count") or self.lots * 0.5),
                        "tp1_closed": p2 is None,
                        "runner_at_be": False,
                        "opened_at": time.time(),
                        "group_id": f"crt_{symbol}_{int(time.time())}"
                    }
                    await self._manage_active_trade(symbol, cur_px)
                    return
        except Exception as be_err:
            logger.debug(f"[CRTEngine] Broker open position check error for {symbol}: {be_err}")

        in_kz, kz_name = self.is_killzone_active(symbol)
        if not in_kz:
            return

        mode = profile["mode"]
        digits = profile["digits"]
        min_sweep = profile["min_sweep"]
        max_sweep = profile["max_sweep"]
        sl_buffer = profile["sl_buffer"]
        target_rr = profile["target_rr"]

        # Fetch 5-Minute Execution Candles
        try:
            raw_5m = self.mcp.get_candles(asset_id=asset_id, count=30, size=300)
        except Exception as e:
            logger.debug(f"[CRTEngine] 5M candle fetch error for {symbol}: {e}")
            return
        if not raw_5m or len(raw_5m) < 15:
            return

        # Bar-Lock: Max 1 execution per 5-Minute Candle Bar
        cur_bar_time = str(raw_5m[-1].get("from") or raw_5m[-1].get("time") or raw_5m[-1].get("to") or "")
        if cur_bar_time and self.last_trade_bar.get(symbol) == cur_bar_time:
            return

        df_5m = pd.DataFrame([{
            "Open": float(c.get("open") or c.get("from", 0.0)),
            "High": float(c.get("max") or c.get("high", 0.0)),
            "Low": float(c.get("min") or c.get("low", 0.0)),
            "Close": float(c.get("close") or c.get("to", 0.0))
        } for c in raw_5m])

        recent_low = float(df_5m['Low'].tail(4).min())
        recent_high = float(df_5m['High'].tail(4).max())
        last_c = float(df_5m['Close'].iloc[-1])
        last_o = float(df_5m['Open'].iloc[-1])
        last_h = float(df_5m['High'].iloc[-1])
        last_l = float(df_5m['Low'].iloc[-1])

        # Fetch 1-Hour Candles for Macro Trend Flow (H1 50-EMA Filter) & Anchor
        try:
            raw_h1 = self.mcp.get_candles(asset_id=asset_id, count=60, size=3600)
        except Exception as e:
            logger.debug(f"[CRTEngine] H1 candle fetch error for {symbol}: {e}")
            raw_h1 = None
        # Fail closed if H1 candles are unavailable (prevents blind counter-trend entries on rate limits)
        h1_trend_up = False
        h1_trend_down = False
        df_h1 = None
        if raw_h1 and len(raw_h1) >= 15:
            df_h1 = pd.DataFrame([{
                "Open": float(c.get("open") or c.get("from", 0.0)),
                "High": float(c.get("max") or c.get("high", 0.0)),
                "Low": float(c.get("min") or c.get("low", 0.0)),
                "Close": float(c.get("close") or c.get("to", 0.0))
            } for c in raw_h1])
            span_val = min(50, len(df_h1))
            df_h1['ema50'] = df_h1['Close'].ewm(span=span_val, adjust=False).mean()
            h1_trend_up = bool(df_h1['Close'].iloc[-1] >= df_h1['ema50'].iloc[-1])
            h1_trend_down = bool(df_h1['Close'].iloc[-1] <= df_h1['ema50'].iloc[-1])

        # ── 1. H1 ANCHOR RANGE MODE (True 1-Hour Candles) ─────────────
        if mode == "H1_ANCHOR":
            if df_h1 is None or len(df_h1) < 5:
                return

            # Anchor is the COMPLETED previous 1-Hour candle (-2 because -1 is forming)
            prev_h1 = df_h1.iloc[-2]
            anchor_high = float(prev_h1['High'])
            anchor_low = float(prev_h1['Low'])
            anchor_mid = (anchor_high + anchor_low) / 2.0

        # ── 2. ASIAN JUDAS MODE (EURUSD / GBPUSD) ─────────────────────
        else:
            anchor_high = float(df_5m['High'].iloc[-24:-6].max()) if len(df_5m) >= 24 else float(df_5m['High'].iloc[0:8].max())
            anchor_low = float(df_5m['Low'].iloc[-24:-6].min()) if len(df_5m) >= 24 else float(df_5m['Low'].iloc[0:8].min())
            anchor_mid = (anchor_high + anchor_low) / 2.0

        # --- A. Bullish CRT: Sweep Anchor Low -> Displacement Reclaim UP ---
        sweep_d = anchor_low - recent_low
        if min_sweep <= sweep_d <= max_sweep and h1_trend_up:
            body = last_c - last_o
            tot_r = last_h - last_l
            if last_c > anchor_low and body > 0 and tot_r > 0 and (body / tot_r >= 0.40):
                entry = cur_px["buy"]
                sl = round(recent_low - sl_buffer, digits)
                risk = abs(entry - sl)
                if risk > sl_buffer:
                    tp1 = round(entry + risk, digits)
                    tp2 = round(entry + (risk * target_rr), digits)
                    await self._execute_dual_ticket_crt_trade(symbol, "BUY", entry, sl, tp1, tp2, anchor_mid, kz_name, df_5m, bar_time=cur_bar_time)

        # --- B. Bearish CRT: Sweep Anchor High -> Displacement Reclaim DOWN ---
        sweep_u = recent_high - anchor_high
        if min_sweep <= sweep_u <= max_sweep and h1_trend_down:
            body = last_o - last_c
            tot_r = last_h - last_l
            if last_c < anchor_high and body > 0 and tot_r > 0 and (body / tot_r >= 0.40):
                entry = cur_px["sell"]
                sl = round(recent_high + sl_buffer, digits)
                risk = abs(sl - entry)
                if risk > sl_buffer:
                    tp1 = round(entry - risk, digits)
                    tp2 = round(entry - (risk * target_rr), digits)
                    await self._execute_dual_ticket_crt_trade(symbol, "SELL", entry, sl, tp1, tp2, anchor_mid, kz_name, df_5m, bar_time=cur_bar_time)

    async def _execute_dual_ticket_crt_trade(
        self, symbol: str, side: str, entry: float, sl: float, tp1: float, tp2: float,
        mid: float, kz_name: str, df: pd.DataFrame, bar_time: Optional[str] = None
    ):
        profile = CRT_INSTRUMENT_PROFILES[symbol]
        instrument_id = profile["instrument_id"]
        asset_id = profile["asset_id"]

        min_l = profile.get("min_lots", 0.001)
        trade_lots = profile.get("default_lots") or self.lots

        # Weekend Protection Gate for Forex/CFD (Bitcoin trades 24/7 on crypto)
        if symbol != "BTCUSD":
            now_dt = datetime.now(timezone.utc)
            if (now_dt.weekday() == 4 and now_dt.hour >= 18) or now_dt.weekday() == 5 or (now_dt.weekday() == 6 and now_dt.hour < 21):
                logger.info(f"🛡️ [CRTEngine] {symbol} trade blocked: Weekend exposure protection active")
                return

        # Prop Firm Guardian Gatekeeper & Dynamic Risk Sizing
        if getattr(self, "prop_guardian", None) and self.prop_guardian.is_enabled:
            open_pos = self.mcp.list_positions(balance_id=self.balance_id) or []
            allowed, reason, rec_lots = self.prop_guardian.can_execute_trade(
                symbol=symbol,
                current_open_count=len(open_pos),
                entry_price=entry,
                sl_price=sl
            )
            if not allowed:
                logger.warning(f"🛡️ [PropFirm Guard] CRT trade rejected for {symbol}: {reason}")
                await self.notify_text(f"🛡️ **[PROP FIRM GUARD] CRT Trade Skipped ({symbol})**\n\nReason: {reason}")
                return
            if rec_lots > 0:
                trade_lots = rec_lots

        if symbol == "XAUUSD":
            min_l = 1.0
            trade_lots = max(2.0, float(trade_lots))
        elif symbol == "BTCUSD":
            min_l = 0.001
            trade_lots = max(0.02, float(trade_lots))

        if trade_lots >= (min_l * 2.0):
            lot_tp1 = round(trade_lots / 2.0, 4 if min_l < 1 else 2)
            lot_runner = round(trade_lots - lot_tp1, 4 if min_l < 1 else 2)
        else:
            lot_tp1 = min_l
            lot_runner = min_l

        trade_lev = min(self.leverage, 20 if symbol == "BTCUSD" else self.leverage)
        logger.info(f"⚡ [CRTEngine] Dual-Ticket {side} on {symbol} @ {entry:.5f} | SL: {sl} | TP1: {tp1} (+1.0R) | TP2: {tp2} ({kz_name})")

        # Leg 1: Banks profit at TP1 (+1.0R)
        res1 = self.mcp.place_market_order(
            side=side.lower(),
            balance_id=self.balance_id,
            instrument_id=instrument_id,
            asset_id=asset_id,
            lots=lot_tp1,
            leverage=trade_lev,
            stop_loss=sl,
            take_profit=tp1,
            is_margin_isolated=True,
            keep_position_open=False
        )

        # Leg 2: Runner to TP2
        res2 = self.mcp.place_market_order(
            side=side.lower(),
            balance_id=self.balance_id,
            instrument_id=instrument_id,
            asset_id=asset_id,
            lots=lot_runner,
            leverage=trade_lev,
            stop_loss=sl,
            take_profit=tp2,
            is_margin_isolated=True,
            keep_position_open=False
        )

        pos1_id = res1.get("position_id") or res1.get("order_id") if isinstance(res1, dict) else None
        pos2_id = res2.get("position_id") or res2.get("order_id") if isinstance(res2, dict) else None

        # Allow broker 1.0s to register actual position IDs and match by take_profit_price
        await asyncio.sleep(1.0)
        try:
            open_pos = self.mcp.list_positions(balance_id=self.balance_id)
            if open_pos:
                p1, p2 = resolve_dual_ticket_positions(
                    open_pos,
                    asset_id=asset_id,
                    tp1=tp1,
                    tp2=tp2,
                    order1_id=pos1_id,
                    order2_id=pos2_id,
                    fallback_leg1=pos1_id,
                    fallback_leg2=pos2_id,
                )
                if p1:
                    pos1_id = p1
                if p2:
                    pos2_id = p2
        except Exception as res_err:
            logger.debug(f"[CRTEngine] Post-entry position resolution error: {res_err}")

        if pos1_id: self.placed_position_ids.add(str(pos1_id))
        if pos2_id: self.placed_position_ids.add(str(pos2_id))
        if bar_time: self.last_trade_bar[symbol] = bar_time
        self.last_trade_time[symbol] = time.time()

        group_id = f"crt_{symbol}_{int(time.time())}"
        if hasattr(self, "trade_ledger") and self.trade_ledger:
            if pos1_id:
                try:
                    self.trade_ledger.record_open(
                        position_id=str(pos1_id),
                        strategy="CRT",
                        symbol=symbol,
                        side=side,
                        lots=lot_tp1,
                        entry_price=entry,
                        sl=sl,
                        tp=tp1,
                        balance_type=self.account_type,
                        group_id=group_id
                    )
                except Exception as tle:
                    logger.debug(f"[CRTEngine] TradeLedger open error: {tle}")
            if pos2_id:
                try:
                    self.trade_ledger.record_open(
                        position_id=str(pos2_id),
                        strategy="CRT",
                        symbol=symbol,
                        side=side,
                        lots=lot_runner,
                        entry_price=entry,
                        sl=sl,
                        tp=tp2,
                        balance_type=self.account_type,
                        group_id=group_id
                    )
                except Exception as tle:
                    logger.debug(f"[CRTEngine] TradeLedger open error: {tle}")

        self.active_trades[symbol] = {
            "symbol": symbol,
            "side": side,
            "entry_price": entry,
            "sl_price": sl,
            "initial_sl": sl,
            "tp1": tp1,
            "tp2": tp2,
            "leg1_pos_id": pos1_id,
            "leg2_pos_id": pos2_id,
            "lot_tp1": lot_tp1,
            "lot_runner": lot_runner,
            "tp1_closed": False,
            "runner_at_be": False,
            "opened_at": time.time(),
            "group_id": group_id
        }

        # Telegram Photo Notification
        chart_bytes = generate_trade_execution_chart(
            df=df,
            symbol=symbol,
            side=side,
            entry_px=entry,
            sl=sl,
            tp=tp2,
            engine_name="CRT",
            event_title=f"CRT Dual-Ticket Setup ({kz_name})"
        )

        caption = (
            f"⚡ **CRT Dual-Ticket Execution** | {symbol} {side}\n\n"
            f"• Strategy: Institutional Candle Range Theory ({kz_name})\n"
            f"• Entry: `{entry:.5f}`\n"
            f"• Stop Loss: `{sl:.5f}`\n"
            f"• Leg 1 (50% TP1): `{tp1:.5f}` (+1.0R guaranteed bank)\n"
            f"• Leg 2 (50% Runner): `{tp2:.5f}` (+2.2R)\n"
            f"• Exposure: `{lot_tp1 + lot_runner:.4f}` Lots ({trade_lev}x)\n\n"
            f"Leg 2 will automatically shift Stop Loss to Breakeven when Leg 1 hits TP1."
        )
        await self.notify_photo(chart_bytes, caption)

    async def _manage_active_trade(self, symbol: str, cur_prices: Dict[str, float]):
        trade = self.active_trades.get(symbol)
        if not trade:
            return

        profile = CRT_INSTRUMENT_PROFILES.get(symbol, {})
        side = trade["side"]
        entry = trade["entry_price"]
        sl = trade["sl_price"]
        tp1 = trade["tp1"]
        tp2 = trade["tp2"]
        mid = cur_prices["mid"]

        # Check broker positions
        open_positions = self.mcp.list_positions(balance_id=self.balance_id)
        if open_positions is None:
            logger.warning(f"⚠️ [CRTEngine] list_positions failed for {symbol} - keeping trade active (will retry next tick)")
            return

        # Build comprehensive set of all open IDs (position_id, id, order_id)
        open_ids = set()
        for p in open_positions:
            for k in ["position_id", "id", "order_id"]:
                v = p.get(k)
                if v:
                    open_ids.add(str(v))

        leg1_id = str(trade.get("leg1_pos_id"))
        leg2_id = str(trade.get("leg2_pos_id"))

        # Re-resolve if IDs still match broker open positions by asset_id and take_profit_price
        asset_open = [p for p in open_positions if p.get("asset_id") == profile.get("asset_id")]
        if (leg1_id not in open_ids and leg2_id not in open_ids) and asset_open:
            p1, p2 = resolve_dual_ticket_positions(
                open_positions,
                asset_id=profile.get("asset_id"),
                tp1=tp1,
                tp2=tp2,
                fallback_leg1=None,
                fallback_leg2=None,
            )
            if p1 and p2:
                trade["leg1_pos_id"] = p1
                trade["leg2_pos_id"] = p2
                leg1_id, leg2_id = p1, p2
                open_ids.add(p1)
                open_ids.add(p2)
            elif p2 or p1:
                rem_id = p2 or p1
                trade["leg1_pos_id"] = None
                trade["leg2_pos_id"] = rem_id
                leg1_id = "None"
                leg2_id = rem_id
                open_ids.add(rem_id)

        leg1_still_open = leg1_id in open_ids and leg1_id != "None"
        leg2_still_open = leg2_id in open_ids and leg2_id != "None"

        # Fallback safeguard: If asset_open still has positions, trade is NOT closed!
        if not leg1_still_open and not leg2_still_open and asset_open:
            p_rem = str(asset_open[0].get("position_id") or asset_open[0].get("id"))
            trade["leg1_pos_id"] = None
            trade["leg2_pos_id"] = p_rem
            leg1_id = "None"
            leg2_id = p_rem
            leg2_still_open = True
            open_ids.add(p_rem)

        # 1. Check if Leg 1 (TP1) closed while Leg 2 is still running
        if not trade.get("tp1_closed"):
            if leg1_id and not leg1_still_open and leg1_id != "None":
                trade["tp1_closed"] = True
                closed_pnl, closed_reason = await self._log_ticket_closure(
                    symbol=symbol,
                    tag="Leg 1 (50% TP1)",
                    pos_id=leg1_id,
                    lots=trade.get("lot_tp1", self.lots * 0.5),
                    entry_px=entry,
                    sl_px=trade.get("sl_price", 0.0),
                    tp_px=tp1,
                    default_reason="take_profit"
                )
                is_tp1_profit = (closed_pnl is not None and closed_pnl > 0) or str(closed_reason).lower() == "take_profit"
                if is_tp1_profit:
                    trade["leg2_pending_be"] = True
                    trade["tp1_banked"] = True
                    logger.info(f"🏆 [CRTEngine] {symbol} Leg 1 (#{leg1_id}) banked (+${closed_pnl or 0:.2f})! Arming Leg 2 for Breakeven...")
                else:
                    logger.info(f"📉 [CRTEngine] {symbol} Leg 1 (#{leg1_id}) closed via {closed_reason} (${closed_pnl or 0:.2f}). Skipping Breakeven arming.")

        # 1b. Continuous Breakeven Retry for Leg 2 (Runner)
        if trade.get("leg2_pending_be") and not trade.get("runner_at_be") and leg2_still_open:
            if leg2_id and leg2_id != "None":
                be_buf = profile.get("sl_buffer", 1.0) * 0.15
                if symbol == "XAUUSD":
                    be_buf = 0.25
                elif symbol == "BTCUSD":
                    be_buf = 25.0
                be_price = round(entry + be_buf if side == "BUY" else entry - be_buf, profile["digits"])

                min_dist = 0.50 if symbol == "XAUUSD" else (50.0 if symbol == "BTCUSD" else profile.get("sl_buffer", 0.0004) * 0.3)
                dist_to_market = abs(mid - be_price) if mid > 0 else 999.0

                if mid > 0 and dist_to_market < min_dist:
                    logger.info(f"⏳ [CRTEngine] {symbol} Leg 2 dist to market ({dist_to_market:.{profile['digits']}f}) < min allowed ({min_dist:.{profile['digits']}f}). Waiting for profit expansion.")
                else:
                    ep = "cfd" if symbol == "XAUUSD" else ("crypto" if symbol == "BTCUSD" else "forex")
                    logger.info(f"🛡️ [CRTEngine] Shifting Leg 2 (#{leg2_id}) to Breakeven @ {be_price}...")
                    res = self.mcp.change_position_stop_loss(position_id=int(leg2_id), level=be_price, endpoint=ep)
                    if not res.get("error") and not res.get("isError"):
                        trade["runner_at_be"] = True
                        trade["leg2_pending_be"] = False
                        logger.info(f"✅ [CRTEngine] Leg 2 (#{leg2_id}) SL shifted to Breakeven @ {be_price}!")
                        await self.notify_text(
                            f"🛡️ **[CRT PARTIAL PROFIT BANKED] {symbol}**\n\n"
                            f"• Leg 1 hit TP1 @ `{tp1}`! Profit locked in.\n"
                            f"• Leg 2 Runner Stop Loss moved to **Breakeven** (`{be_price}`).\n"
                            f"• Position is now **100% Risk-Free** running to `{tp2}`!"
                        )
                    else:
                        err_msg = res.get("error", {}).get("message", str(res.get("error")))
                        logger.warning(f"⚠️ [CRTEngine] Broker rejected Leg 2 SL update: {err_msg}. Will retry on next tick.")

        # 2. Check if all legs are closed
        if not leg1_still_open and not leg2_still_open:
            if asset_open:
                logger.warning(f"⚠️ [CRTEngine] {symbol} legs {leg1_id}/{leg2_id} not in open_ids, but {len(asset_open)} positions remain on broker. Keeping active.")
                return

            logger.info(f"🏁 [CRTEngine] {symbol} All trade legs closed. Cycle complete.")

            # Log Leg 2 (Runner) to Google Sheets
            if leg2_id and leg2_id != "None":
                await self._log_ticket_closure(
                    symbol=symbol,
                    tag="Leg 2 (Runner)",
                    pos_id=leg2_id,
                    lots=trade.get("lot_runner", self.lots * 0.5),
                    entry_px=entry,
                    sl_px=trade.get("sl_price", 0.0),
                    tp_px=tp2,
                    default_reason="take_profit" if trade.get("tp1_closed") else "stop_loss"
                )

            # If Leg 1 stopped out without hitting TP1, log Leg 1 as well
            if not trade.get("tp1_closed") and leg1_id and leg1_id != "None":
                await self._log_ticket_closure(
                    symbol=symbol,
                    tag="Leg 1 (50% TP1)",
                    pos_id=leg1_id,
                    lots=trade.get("lot_tp1", self.lots * 0.5),
                    entry_px=entry,
                    sl_px=trade.get("sl_price", 0.0),
                    tp_px=tp1,
                    default_reason="stop_loss"
                )

            self.active_trades[symbol] = None
            self.last_trade_time[symbol] = time.time()

    async def _log_ticket_closure(
        self, symbol: str, tag: str, pos_id: Any, lots: float,
        entry_px: float, sl_px: float, tp_px: float, default_reason: str = "closed",
        reason_override: Optional[str] = None
    ) -> Tuple[Optional[float], str]:
        if not pos_id or str(pos_id) == "None":
            return None, reason_override or default_reason
        pid_str = str(pos_id)
        if pid_str in self.logged_trade_ids:
            return None, reason_override or default_reason
        self.logged_trade_ids.add(pid_str)

        profile = CRT_INSTRUMENT_PROFILES.get(symbol, {})
        digits = profile.get("digits", 5)
        target_rr = profile.get("target_rr", 2.2)
        trade = self.active_trades.get(symbol) or {}
        side = trade.get("side", "BUY")

        pnl = None
        exit_px = entry_px
        reason = reason_override or default_reason

        # Fetch trade history from broker for exact PnL and exit price
        for attempt in range(3):
            try:
                hist = self.mcp.get_trade_history(balance_id=self.balance_id, limit=25)
                if hist is not None:
                    matched = next(
                        (h for h in hist if 
                         str(h.get("position_id")) == pid_str or 
                         str(h.get("order_id")) == pid_str or 
                         str(h.get("id")) == pid_str),
                        None
                    )
                    if matched:
                        pnl = float(matched.get("pnl", 0.0))
                        exit_px = float(matched.get("close_price", matched.get("exit_price", entry_px)))
                        reason = reason_override or matched.get("close_reason", reason)
                        break
            except Exception as e:
                logger.debug(f"[CRTEngine] History lookup attempt {attempt+1} error: {e}")
            if attempt < 2:
                await asyncio.sleep(0.8)

        if pnl is None:
            logger.warning(f"⚠️ [CRTEngine] Could not confirm PnL from history for {symbol} #{pid_str} - pending settlement")
            return None, reason

        # Settle into PropFirmGuardian exactly once per closed position
        if hasattr(self, "prop_guardian") and self.prop_guardian:
            try:
                await self.prop_guardian.on_trade_closed(
                    symbol=symbol,
                    pnl_usd=pnl,
                    side=side,
                    lots=lots,
                    reason=reason,
                    trade_id=pid_str
                )
                logger.info(f"🛡️ [CRTEngine] Settled {symbol} #{pid_str} into PropFirmGuardian (PnL: ${pnl:.2f})")
            except Exception as pge:
                logger.error(f"[CRTEngine] Error settling into PropFirmGuardian: {pge}")

        # Record ticket closure in persistent TradeLedger
        if hasattr(self, "trade_ledger") and self.trade_ledger:
            try:
                self.trade_ledger.record_close(
                    position_id=pid_str,
                    exit_price=exit_px,
                    pnl_usd=pnl,
                    exit_reason=reason
                )
            except Exception as tle:
                logger.debug(f"[CRTEngine] TradeLedger close error: {tle}")

        # Sync to Google Sheets
        if gsheet_logger:
            try:
                eq = 0.0
                try:
                    bals = self.mcp.list_balances() or []
                    cur_bal = next((b for b in bals if b.get("balance_id") == self.balance_id), None)
                    if cur_bal:
                        eq = float(cur_bal.get("equity") or cur_bal.get("amount", 0.0))
                except Exception:
                    pass

                result_str = "WIN" if (pnl or 0) > 0.0001 else ("LOSS" if (pnl or 0) < -0.0001 else "BREAKEVEN")
                trade_payload = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "asset": f"CRT {symbol} ({tag})",
                    "side": side,
                    "lots": lots,
                    "entry_price": entry_px,
                    "stop_loss": sl_px,
                    "take_profit": tp_px,
                    "exit_price": exit_px,
                    "pnl": pnl,
                    "result": result_str,
                    "pips": round(abs(exit_px - entry_px) * (10 ** (digits - 1)), 1),
                    "risk_reward": f"{tag} (1:{target_rr:.1f} Plan)",
                    "exit_reason": reason,
                    "position_id": pid_str,
                    "balance_equity": eq
                }
                asyncio.create_task(asyncio.to_thread(gsheet_logger.log_forex_margin_trade, trade_payload))
                logger.info(f"📊 [CRTEngine] Dispatched Google Sheets log for {symbol} #{pid_str} PnL=${pnl:.2f}")
            except Exception as ge:
                logger.warning(f"[CRTEngine] GSheet dispatch error: {ge}")
        return pnl, reason

    async def _log_trade_closure(self, symbol: str, trade_dict: Any, reason_override: Optional[str] = None):
        trade = self.active_trades.get(symbol) or trade_dict or {}
        if not trade:
            return
        leg1 = trade.get("leg1_pos_id")
        leg2 = trade.get("leg2_pos_id")
        if leg1 and str(leg1) != "None":
            await self._log_ticket_closure(
                symbol, "Leg 1 (50% TP1)", leg1, trade.get("lot_tp1", self.lots * 0.5),
                trade.get("entry_price", 0.0), trade.get("sl_price", 0.0), trade.get("tp1", 0.0),
                default_reason="closed", reason_override=reason_override
            )
        if leg2 and str(leg2) != "None":
            await self._log_ticket_closure(
                symbol, "Leg 2 (Runner)", leg2, trade.get("lot_runner", self.lots * 0.5),
                trade.get("entry_price", 0.0), trade.get("sl_price", 0.0), trade.get("tp2", 0.0),
                default_reason="closed", reason_override=reason_override
            )
