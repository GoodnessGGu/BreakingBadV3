"""
strategies/ict_engine.py - Concurrent Multi-Asset Autonomous ICT / SMC Strategy Engine

Trades Gold (XAUUSD), Bitcoin (BTCUSD), and Forex pairs simultaneously on IQ Option Marginal CFD engine.
Strategy:
  1. 15M Candlestick Orderflow & Liquidity Sweeps per active asset.
  2. Change in State of Delivery (CISD) Confirmation.
  3. Displacement + Fair Value Gap (FVG) creation.
  4. Dynamic Entry Zone on FVG retest.
  5. Auto-Breakeven at 1.0R profit.
  6. Calibrated Risk-to-Reward Ratio (1:2.0 / 1:2.2 / 1:2.5).
  7. Live Google Sheets logging to "Forex_Margin_Trades".
"""

import time
import logging
import asyncio
import inspect
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List, Set, Callable, Tuple
import pandas as pd
from clients.forex_mcp_client import IQForexMCPClient, resolve_dual_ticket_positions
from gsheet_logger import gsheet_logger
from utils.nn_meta_filter import nn_meta_filter
from utils.chart_generator import (
    generate_ict_setup_chart,
    generate_trade_execution_chart,
    generate_breakeven_chart,
    generate_trade_close_chart
)

logger = logging.getLogger("ICTEngine")

CANDLE_SIZE = 900  # 15 minutes (900s)

INSTRUMENT_PROFILES = {
    "XAUUSD": {
        "symbol": "XAUUSD",
        "name": "Gold (XAU/USD)",
        "asset_id": 74,
        "instrument_id": "mcfd.74",
        "sl_buffer": 3.0,
        "max_sl_dist": 12.0,
        "disp_threshold": 2.0,
        "min_fvg_gap": 0.3,
        "body_ratio_req": 0.50,
        "default_lots": 2.0,
        "min_lots": 1.0,
        "digits": 2
    },
    "BTCUSD": {
        "symbol": "BTCUSD",
        "name": "Bitcoin (BTC/USD)",
        "asset_id": 816,
        "instrument_id": "mcrpt.816",
        "sl_buffer": 50.0,
        "disp_threshold": 160.0,
        "min_fvg_gap": 20.0,
        "body_ratio_req": 0.50,
        "default_lots": 0.01,
        "digits": 2
    },
    "EURUSD": {
        "symbol": "EURUSD",
        "name": "EUR/USD",
        "asset_id": 1,
        "instrument_id": "mf.1",
        "sl_buffer": 0.0003,
        "disp_threshold": 0.0004,
        "min_fvg_gap": 0.0001,
        "body_ratio_req": 0.50,
        "default_lots": 1.0,
        "digits": 5
    },
    "GBPUSD": {
        "symbol": "GBPUSD",
        "name": "GBP/USD",
        "asset_id": 5,
        "instrument_id": "mf.5",
        "sl_buffer": 0.0004,
        "disp_threshold": 0.0005,
        "min_fvg_gap": 0.0001,
        "body_ratio_req": 0.50,
        "default_lots": 1.0,
        "digits": 5
    },
    "USDJPY": {
        "symbol": "USDJPY",
        "name": "USD/JPY",
        "asset_id": 6,
        "instrument_id": "mf.6",
        "sl_buffer": 0.04,
        "disp_threshold": 0.05,
        "min_fvg_gap": 0.01,
        "body_ratio_req": 0.50,
        "default_lots": 1.0,
        "digits": 3
    },
    "AUDUSD": {
        "symbol": "AUDUSD",
        "name": "AUD/USD",
        "asset_id": 99,
        "instrument_id": "mf.99",
        "sl_buffer": 0.0003,
        "disp_threshold": 0.0004,
        "min_fvg_gap": 0.0001,
        "body_ratio_req": 0.50,
        "default_lots": 1.0,
        "digits": 5
    },
    "XAGUSD": {
        "symbol": "XAGUSD",
        "name": "Silver (XAG/USD)",
        "asset_id": 1487,
        "instrument_id": "mcfd.1487",
        "sl_buffer": 0.25,
        "disp_threshold": 0.15,
        "min_fvg_gap": 0.06,
        "body_ratio_req": 0.50,
        "default_lots": 10.0,
        "min_lots": 10.0,
        "digits": 3
    }
}

HYBRID_PIP_THRESHOLDS = {
    "XAUUSD": {
        "stage1_pips": 80.0,   # Cut risk 50%
        "stage2_pips": 120.0,  # Move to Breakeven (+buffer)
        "stage3_pips": 180.0,  # Lock guaranteed profit
        "stage3_lock": 80.0,   # +80 pips ($8.00/oz) guaranteed green profit
        "stage4_pips": 250.0,  # Lock deeper profit
        "stage4_lock": 150.0,  # +150 pips ($15.00/oz) guaranteed
        "stage5_trail_trigger": 300.0, # Dynamic trailing stop
        "stage5_trail_distance": 50.0   # Trail 50 pips ($5.00/oz) behind market price
    },
    "XAGUSD": {
        "stage1_pips": 60.0,
        "stage2_pips": 100.0,
        "stage3_pips": 150.0,
        "stage3_lock": 60.0,
        "stage4_pips": 220.0,
        "stage4_lock": 120.0,
        "stage5_trail_trigger": 280.0,
        "stage5_trail_distance": 50.0
    },
    "EURUSD": {
        "stage1_pips": 15.0,
        "stage2_pips": 25.0,
        "stage3_pips": 40.0,
        "stage3_lock": 15.0,
        "stage4_pips": 60.0,
        "stage4_lock": 30.0,
        "stage5_trail_trigger": 80.0,
        "stage5_trail_distance": 20.0
    },
    "GBPUSD": {
        "stage1_pips": 18.0,
        "stage2_pips": 30.0,
        "stage3_pips": 45.0,
        "stage3_lock": 20.0,
        "stage4_pips": 70.0,
        "stage4_lock": 35.0,
        "stage5_trail_trigger": 90.0,
        "stage5_trail_distance": 25.0
    },
    "USDJPY": {
        "stage1_pips": 20.0,
        "stage2_pips": 35.0,
        "stage3_pips": 50.0,
        "stage3_lock": 20.0,
        "stage4_pips": 80.0,
        "stage4_lock": 40.0,
        "stage5_trail_trigger": 100.0,
        "stage5_trail_distance": 25.0
    },
    "AUDUSD": {
        "stage1_pips": 15.0,
        "stage2_pips": 25.0,
        "stage3_pips": 40.0,
        "stage3_lock": 15.0,
        "stage4_pips": 60.0,
        "stage4_lock": 30.0,
        "stage5_trail_trigger": 80.0,
        "stage5_trail_distance": 20.0
    },
    "BTCUSD": {
        "stage1_pips": 5000.0,
        "stage2_pips": 10000.0,
        "stage3_pips": 16000.0,
        "stage3_lock": 7000.0,
        "stage4_pips": 24000.0,
        "stage4_lock": 14000.0,
        "stage5_trail_trigger": 30000.0,
        "stage5_trail_distance": 6000.0
    }
}

class ICTStrategyEngine:
    def __init__(self, mcp_client: IQForexMCPClient, symbol: Optional[str] = None,
                 account_type: str = "training", lots: float = 1.0,
                 leverage: int = 100, rr_ratio: float = 2.2, enabled: bool = True,
                 use_hybrid_trailing: bool = True):
        self.mcp = mcp_client
        self.account_type = account_type.lower()
        self.lots = lots
        self.leverage = leverage
        self.rr_ratio = rr_ratio
        self.is_enabled = enabled
        self.use_hybrid_trailing = use_hybrid_trailing

        # Multi-asset state: Dedicated to Gold (XAUUSD); Silver (XAGUSD) disabled due to margin_erase
        self.enabled_symbols: Set[str] = {"XAUUSD"}
        if symbol:
            sym_clean = symbol.upper().replace("/", "").replace("-", "")
            if sym_clean in INSTRUMENT_PROFILES:
                self.enabled_symbols.add(sym_clean)
        self.pending_fvgs: Dict[str, Optional[Dict[str, Any]]] = {}
        self.active_trades: Dict[str, Optional[Dict[str, Any]]] = {}
        self.last_loss_time: Dict[str, float] = {}
        self.consecutive_losses: Dict[str, int] = {}
        self.min_cooldown_seconds: int = 1800  # 30 min cooldown
        
        self.balance_id: Optional[int] = None
        self.notify_cb: Optional[Callable] = None
        self.notify_photo_cb: Optional[Callable] = None
        self.is_running = False

    @property
    def pending_fvg(self) -> Optional[Dict[str, Any]]:
        for s, f in self.pending_fvgs.items():
            if f:
                return f
        return None

    @property
    def active_trade(self) -> Optional[Dict[str, Any]]:
        for s, t in self.active_trades.items():
            if t:
                return t
        return None

    def set_notification_callback(self, cb: Callable):
        self.notify_cb = cb

    def set_photo_notification_callback(self, cb: Callable):
        self.notify_photo_cb = cb

    async def notify(self, message: str):
        if self.notify_cb:
            try:
                res = self.notify_cb(message)
                if inspect.isawaitable(res):
                    await res
            except Exception as e:
                logger.warning(f"[ICTEngine] Notification error: {e}")

    async def notify_photo(self, photo_bytes: Optional[bytes], caption: str = ""):
        if photo_bytes and self.notify_photo_cb:
            try:
                res = self.notify_photo_cb(photo_bytes, caption)
                if inspect.isawaitable(res):
                    await res
                return
            except Exception as e:
                logger.error(f"[ICTEngine] Photo notification error: {e}")
        await self.notify(caption)

    def toggle_symbol(self, symbol: str) -> bool:
        sym = symbol.upper().replace("/", "").replace("-", "")
        if sym == "BTC":
            sym = "BTCUSD"
        if sym == "GOLD" or sym == "XAU":
            sym = "XAUUSD"
        if sym == "SILVER" or sym == "XAG":
            sym = "XAGUSD"

        if sym not in INSTRUMENT_PROFILES:
            logger.warning(f"⚠️ Unknown instrument: {symbol}")
            return False

        if sym in self.enabled_symbols:
            self.enabled_symbols.remove(sym)
            self.pending_fvgs.pop(sym, None)
            logger.info(f"🔴 [ICTEngine] Disabled asset: {sym}")
            return False
        else:
            self.enabled_symbols.add(sym)
            logger.info(f"🟢 [ICTEngine] Enabled asset: {sym}")
            return True

    def set_instrument(self, symbol: str) -> bool:
        """Helper to toggle or ensure an instrument is active."""
        return self.toggle_symbol(symbol)

    def set_balance(self, balance_id: int, account_type: str = "training"):
        self.balance_id = balance_id
        self.account_type = account_type

    def set_lots(self, lots: float):
        self.lots = max(0.01, round(float(lots), 2))
        logger.info(f"📊 [ICTEngine] Lot size set to: {self.lots}")

    def set_leverage(self, leverage: int):
        self.leverage = int(leverage)
        logger.info(f"⚡ [ICTEngine] Leverage set to: {self.leverage}x")

    def enable(self):
        self.is_enabled = True
        logger.info("🟢 [ICTEngine] Master switch Enabled")

    def disable(self):
        self.is_enabled = False
        logger.info("🔴 [ICTEngine] Master switch Disabled")

    def toggle(self) -> bool:
        self.is_enabled = not self.is_enabled
        logger.info(f"🔄 [ICTEngine] Toggled -> {'ENABLED' if self.is_enabled else 'DISABLED'}")
        return self.is_enabled

    def toggle_hybrid_trailing(self) -> bool:
        self.use_hybrid_trailing = not self.use_hybrid_trailing
        logger.info(f"🔄 [ICTEngine] Hybrid Trailing -> {'ENABLED' if self.use_hybrid_trailing else 'DISABLED'}")
        return self.use_hybrid_trailing

    def set_hybrid_trailing(self, enabled: bool):
        self.use_hybrid_trailing = enabled
        logger.info(f"🔄 [ICTEngine] Hybrid Trailing set to: {'ENABLED' if self.use_hybrid_trailing else 'DISABLED'}")

    def get_market_price(self, symbol: str) -> Dict[str, float]:
        profile = INSTRUMENT_PROFILES.get(symbol)
        if not profile:
            return {"buy": 0.0, "sell": 0.0, "mid": 0.0}

        # 1. Fetch latest candle for instant live pricing
        try:
            candles = self.mcp.get_candles(asset_id=profile["asset_id"], size=60, count=2)
            if candles and len(candles) > 0:
                last_c = candles[-1]
                px = float(last_c.get("close", last_c.get("c", 0.0)))
                if px > 0:
                    return {"buy": px, "sell": px, "mid": px}
        except Exception as e:
            logger.debug(f"[ICTEngine] Candle price fetch error for {symbol}: {e}")

        # 2. Fallback to calculate_order_size if candle is unavailable
        lev = min(self.leverage, 20 if symbol == "BTCUSD" else self.leverage)
        calc_lots = profile.get("default_lots", self.lots)
        try:
            p = self.mcp.calculate_order_size(
                asset_id=profile["asset_id"], balance_currency="USD",
                lots=calc_lots, leverage=lev
            )
            if isinstance(p, dict) and "buy_price" in p and "sell_price" in p:
                buy = float(p.get("buy_price", 0.0))
                sell = float(p.get("sell_price", 0.0))
                if buy > 0 and sell > 0:
                    return {"buy": buy, "sell": sell, "mid": (buy + sell) / 2}
        except Exception:
            pass

        return {"buy": 0.0, "sell": 0.0, "mid": 0.0}

    def fetch_recent_candles(self, symbol: str, count: int = 50) -> Optional[pd.DataFrame]:
        profile = INSTRUMENT_PROFILES.get(symbol)
        if not profile:
            return None
        try:
            candles = self.mcp.get_candles(asset_id=profile["asset_id"], size=CANDLE_SIZE, count=count)
            if not candles or len(candles) < 15:
                return None
            df = pd.DataFrame(candles)
            df.rename(columns={"open": "Open", "close": "Close", "min": "Low", "max": "High"}, inplace=True)
            for col in ["Open", "Close", "Low", "High"]:
                df[col] = df[col].astype(float)
            return df
        except Exception as e:
            logger.error(f"[ICTEngine] Error fetching candles for {symbol}: {e}")
            return None

    def _passes_mtf_bias(self, symbol: str, side: str) -> bool:
        """Verify 15M ICT setup aligns with H1/H4 higher-timeframe EMA structure."""
        try:
            from utils.mtf_confirmation import MTFConfirmation
            asset_id = INSTRUMENT_PROFILES[symbol]["asset_id"]
            mtf_checker = getattr(self, "mtf_confirmation", None) or MTFConfirmation()
            is_aligned, mtf_reason, _ = mtf_checker.check_higher_timeframe_bias(
                self.mcp, asset_id, side, symbol
            )
            if not is_aligned:
                logger.warning(f"🚫 [ICTEngine] {symbol} {side} blocked by MTF trend filter: {mtf_reason}")
                return False
        except Exception as e:
            logger.debug(f"[ICTEngine] MTF check exception (failing open): {e}")
        return True

    @staticmethod
    def _in_london_ny_session() -> bool:
        """Allow new ICT Gold setups only during high-liquidity London + NY hours (07:00–17:00 UTC)."""
        now_dt = datetime.now(timezone.utc)
        if now_dt.weekday() >= 5:
            return False
        return 7 <= now_dt.hour < 17

    async def scan_for_setups(self, symbol: str, df: pd.DataFrame):
        if not self.is_enabled or self.active_trades.get(symbol) or self.pending_fvgs.get(symbol):
            return
        if not self._in_london_ny_session():
            return
        if len(df) < 16:
            return

        # Exclude the live forming candle (iloc[-1]) so FVG 3rd-candle & CISD are confirmed on closed 15M bars
        closed_df = df.iloc[:-1]

        profile = INSTRUMENT_PROFILES[symbol]
        sl_buffer = profile["sl_buffer"]
        disp_threshold = profile["disp_threshold"]
        min_fvg_gap = profile["min_fvg_gap"]
        body_ratio_req = profile.get("body_ratio_req", 0.50)
        digits = profile["digits"]

        highs = closed_df['High'].values
        lows = closed_df['Low'].values
        closes = closed_df['Close'].values
        opens = closed_df['Open'].values

        recent_high = max(highs[-25:-5])
        recent_low = min(lows[-25:-5])

        # 1. Bearish Liquidity Sweep (High swept + CISD + Bearish FVG + Solid Displacement)
        swept_h = (highs[-3] > recent_high and closes[-3] < recent_high) or \
                  (highs[-2] > recent_high and closes[-2] < recent_high)
        has_bearish_fvg = lows[-3] > (highs[-1] + min_fvg_gap)
        disp_range_down = highs[-2] - lows[-2]
        disp_body_down = abs(closes[-2] - opens[-2])
        disp_down = closes[-2] < opens[-2] and disp_range_down > disp_threshold
        body_ok_down = (disp_body_down / max(0.0001, disp_range_down)) >= body_ratio_req

        # Explicit ICT CISD: Displacement closes below the Open of the high-forming candle
        sweep_open_h = opens[-3] if highs[-3] >= highs[-2] else opens[-2]
        cisd_down = (closes[-2] < sweep_open_h) or (closes[-1] < sweep_open_h)

        if swept_h and has_bearish_fvg and disp_down and body_ok_down and cisd_down:
            if not self._passes_mtf_bias(symbol, "SELL"):
                return
            sweep_peak = max(highs[-3], highs[-2])
            sl = round(sweep_peak + sl_buffer, digits)
            fvg_h = round(lows[-3], digits)
            fvg_l = round(highs[-1], digits)
            risk_dist = abs(sl - fvg_h)
            max_sl = profile.get("max_sl_dist")
            if max_sl and risk_dist > max_sl:
                logger.info(f"🛡️ [ICTEngine] Skipped {symbol} SELL: SL dist {risk_dist:.2f} > max {max_sl:.2f}")
                return
            tp = round(fvg_h - (risk_dist * self.rr_ratio), digits)

            logger.info("=" * 60)
            logger.info(f"🔥 [ICT CISD SETUP DETECTED] {symbol} Bearish Sweep at {sweep_peak} | CISD Open: {sweep_open_h}!")
            logger.info(f"   Bearish FVG Zone : {fvg_l} - {fvg_h} | SL: {sl} | TP: {tp}")
            logger.info("=" * 60)

            chart_bytes = generate_ict_setup_chart(
                df=df,
                symbol=symbol,
                side="SELL",
                sweep_level=sweep_peak,
                cisd_level=sweep_open_h,
                fvg_low=fvg_l,
                fvg_high=fvg_h,
                sl=sl,
                tp=tp,
                timeframe="15M" if CANDLE_SIZE == 900 else "M1"
            )

            caption = (
                f"ICT Setup Detected | {symbol} SELL\n\n"
                f"• Sweep Peak: {sweep_peak}\n"
                f"• CISD Shift: Broken below {sweep_open_h}\n"
                f"• FVG Zone: {fvg_l} – {fvg_h}\n"
                f"• Stop Loss: {sl}\n"
                f"• Target TP: {tp} (1:{self.rr_ratio:.1f} RR)\n\n"
                f"Waiting for FVG retest..."
            )
            await self.notify_photo(chart_bytes, caption)

            self.pending_fvgs[symbol] = {
                "symbol": symbol,
                "side": "SELL",
                "fvg_high": fvg_h,
                "fvg_low": fvg_l,
                "sl": sl,
                "detected_at": time.time()
            }
            return

        # 2. Bullish Liquidity Sweep (Low swept + CISD + Bullish FVG + Solid Displacement)
        swept_l = (lows[-3] < recent_low and closes[-3] > recent_low) or \
                  (lows[-2] < recent_low and closes[-2] > recent_low)
        has_bullish_fvg = highs[-3] < (lows[-1] - min_fvg_gap)
        disp_range_up = highs[-2] - lows[-2]
        disp_body_up = abs(closes[-2] - opens[-2])
        disp_up = closes[-2] > opens[-2] and disp_range_up > disp_threshold
        body_ok_up = (disp_body_up / max(0.0001, disp_range_up)) >= body_ratio_req

        # Explicit ICT CISD: Displacement closes above the Open of the low-forming candle
        sweep_open_l = opens[-3] if lows[-3] <= lows[-2] else opens[-2]
        cisd_up = (closes[-2] > sweep_open_l) or (closes[-1] > sweep_open_l)

        if swept_l and has_bullish_fvg and disp_up and body_ok_up and cisd_up:
            if not self._passes_mtf_bias(symbol, "BUY"):
                return
            sweep_trough = min(lows[-3], lows[-2])
            sl = round(sweep_trough - sl_buffer, digits)
            fvg_l = round(highs[-3], digits)
            fvg_h = round(lows[-1], digits)
            risk_dist = abs(fvg_l - sl)
            max_sl = profile.get("max_sl_dist")
            if max_sl and risk_dist > max_sl:
                logger.info(f"🛡️ [ICTEngine] Skipped {symbol} BUY: SL dist {risk_dist:.2f} > max {max_sl:.2f}")
                return
            tp = round(fvg_l + (risk_dist * self.rr_ratio), digits)

            logger.info("=" * 60)
            logger.info(f"🔥 [ICT CISD SETUP DETECTED] {symbol} Bullish Sweep at {sweep_trough} | CISD Open: {sweep_open_l}!")
            logger.info(f"   Bullish FVG Zone : {fvg_l} - {fvg_h} | SL: {sl} | TP: {tp}")
            logger.info("=" * 60)

            chart_bytes = generate_ict_setup_chart(
                df=df,
                symbol=symbol,
                side="BUY",
                sweep_level=sweep_trough,
                cisd_level=sweep_open_l,
                fvg_low=fvg_l,
                fvg_high=fvg_h,
                sl=sl,
                tp=tp,
                timeframe="15M" if CANDLE_SIZE == 900 else "M1"
            )

            caption = (
                f"ICT Setup Detected | {symbol} BUY\n\n"
                f"• Sweep Trough: {sweep_trough}\n"
                f"• CISD Shift: Broken above {sweep_open_l}\n"
                f"• FVG Zone: {fvg_l} – {fvg_h}\n"
                f"• Stop Loss: {sl}\n"
                f"• Target TP: {tp} (1:{self.rr_ratio:.1f} RR)\n\n"
                f"Waiting for FVG retest..."
            )
            await self.notify_photo(chart_bytes, caption)

            self.pending_fvgs[symbol] = {
                "symbol": symbol,
                "side": "BUY",
                "fvg_high": fvg_h,
                "fvg_low": fvg_l,
                "sl": sl,
                "detected_at": time.time()
            }

    async def check_fvg_retest_and_enter(self, symbol: str, cur_prices: Dict[str, float]):
        pending = self.pending_fvgs.get(symbol)
        if not self.is_enabled or not pending or self.active_trades.get(symbol):
            return
        if not self._in_london_ny_session():
            self.pending_fvgs[symbol] = None
            return

        # Check Post-Loss Cooldown & Consecutive Loss Lockout
        now_ts = time.time()
        last_loss = self.last_loss_time.get(symbol, 0.0)
        cons_losses = self.consecutive_losses.get(symbol, 0)
        cooldown_needed = 7200 if cons_losses >= 2 else self.min_cooldown_seconds
        if (now_ts - last_loss) < cooldown_needed:
            return

        profile = INSTRUMENT_PROFILES[symbol]
        digits = profile["digits"]
        min_fvg_gap = profile["min_fvg_gap"]

        mid = cur_prices["mid"]
        side = pending["side"]
        fvg_h = pending["fvg_high"]
        fvg_l = pending["fvg_low"]
        sl = pending["sl"]

        if time.time() - pending["detected_at"] > (3 * 3600):
            logger.info(f"⏰ [ICTEngine] {symbol} FVG expired without retest. Resetting.")
            self.pending_fvgs.pop(symbol, None)
            return

        in_fvg = (fvg_l <= mid <= fvg_h)
        if in_fvg:
            exec_px = cur_prices["buy"] if side == "BUY" else cur_prices["sell"]
            risk_dist = abs(exec_px - sl)
            if risk_dist < (min_fvg_gap * 0.5):
                return
            if symbol == "XAGUSD" and risk_dist < 0.25:
                risk_dist = 0.25
                sl = round(exec_px - risk_dist if side == "BUY" else exec_px + risk_dist, digits)

            fvg_sz = abs(float(fvg_h) - float(fvg_l))
            nn_ok, _ = nn_meta_filter.passes("ICT", df, side, risk_dist, fvg_sz, self.mcp, profile["asset_id"])
            if not nn_ok:
                self.pending_fvgs.pop(symbol, None)
                return

            # Calculate dual-take-profit targets:
            # Leg 1: +1.0R (Stage 2 Partial Profit Bank)
            # Leg 2: 1:self.rr_ratio (Macro Runner Target)
            tp1 = round(exec_px + risk_dist if side == "BUY" else exec_px - risk_dist, digits)
            tp2 = round(exec_px + (risk_dist * self.rr_ratio) if side == "BUY" else exec_px - (risk_dist * self.rr_ratio), digits)

            # Determine lot sizes respecting broker minimum quantity rules
            min_l = profile.get("min_lots", 0.001)
            trade_lots = profile.get("default_lots") or self.lots

            # Weekend Protection Gate for Forex/CFD (Bitcoin trades 24/7 on crypto)
            if symbol != "BTCUSD":
                now_dt = datetime.now(timezone.utc)
                if (now_dt.weekday() == 4 and now_dt.hour >= 18) or now_dt.weekday() == 5 or (now_dt.weekday() == 6 and now_dt.hour < 21):
                    logger.info(f"🛡️ [ICTEngine] {symbol} trade blocked: Weekend exposure protection active")
                    return

            # Prop Firm Guardian Gatekeeper & Dynamic Risk Sizing
            if getattr(self, "prop_guardian", None) and self.prop_guardian.is_enabled:
                open_pos = self.mcp.list_positions(balance_id=self.balance_id) or []
                allowed, reason, rec_lots = self.prop_guardian.can_execute_trade(
                    symbol=symbol,
                    current_open_count=len(open_pos),
                    entry_price=exec_px,
                    sl_price=sl
                )
                if not allowed:
                    logger.warning(f"🛡️ [PropFirm Guard] ICT trade rejected for {symbol}: {reason}")
                    await self.notify_text(f"🛡️ **[PROP FIRM GUARD] ICT Trade Skipped ({symbol})**\n\nReason: {reason}")
                    return
                if rec_lots > 0:
                    trade_lots = rec_lots
            if symbol == "XAGUSD":
                min_l = 10.0
                trade_lots = max(10.0, float(trade_lots))
            elif symbol == "XAUUSD":
                min_l = 1.0
                trade_lots = max(1.0, float(trade_lots))
            elif symbol == "BTCUSD":
                min_l = 0.001
                trade_lots = max(min_l, float(trade_lots))

            if trade_lots >= (min_l * 2.0):
                lot_tp1 = round(trade_lots / 2.0, 4 if min_l < 1 else 2)
                lot_runner = round(trade_lots - lot_tp1, 4 if min_l < 1 else 2)
            else:
                lot_tp1 = min_l
                lot_runner = min_l

            total_lots = round(lot_tp1 + lot_runner, 4)
            trade_lev = min(self.leverage, 20 if symbol == "BTCUSD" else self.leverage)

            await self.notify(
                f"⚡ **[ICT EXECUTION] {symbol} {side} @ {exec_px}**\n\n"
                f"• Entry : `{exec_px}` (FVG Retest)\n"
                f"• Stop Loss : `{sl}`\n"
                f"• Leg 1 (50% TP1)    : `{tp1}` (+1.0R | {lot_tp1} Lots)\n"
                f"• Leg 2 (50% Runner) : `{tp2}` (1:{self.rr_ratio:.1f} RR | {lot_runner} Lots)\n"
                f"• Total Exposure     : `{total_lots}` Lots ({trade_lev}x)"
            )

            # Leg 1: TP1 Partial Order (50%)
            res1 = self.mcp.place_market_order(
                side=side.lower(),
                balance_id=self.balance_id,
                instrument_id=profile["instrument_id"],
                asset_id=profile["asset_id"],
                lots=lot_tp1,
                leverage=trade_lev,
                stop_loss=sl,
                take_profit=tp1,
                is_margin_isolated=True,
                keep_position_open=False
            )

            # Leg 2: Macro Runner Order (50%)
            res2 = self.mcp.place_market_order(
                side=side.lower(),
                balance_id=self.balance_id,
                instrument_id=profile["instrument_id"],
                asset_id=profile["asset_id"],
                lots=lot_runner,
                leverage=trade_lev,
                stop_loss=sl,
                take_profit=tp2,
                is_margin_isolated=True,
                keep_position_open=False
            )

            candles = self.mcp.get_candles(profile["asset_id"], count=40)
            chart_bytes = generate_trade_execution_chart(
                df=candles,
                symbol=symbol,
                side=side,
                entry_px=exec_px,
                sl=sl,
                tp=tp2,
                engine_name="ICT",
                event_title=f"FVG Retest Entry [{fvg_l} - {fvg_h}]",
                timeframe="15M" if CANDLE_SIZE == 900 else "M1"
            )

            tickets = []
            if "order_id" in res1:
                oid1 = res1["order_id"]
                logger.info(f"✅ [ICTEngine] {symbol} Leg 1 (TP1) placed! ID: #{oid1}")
                tickets.append({
                    "tag": "TP1 Partial (50%)",
                    "order_id": oid1,
                    "position_id": None,
                    "lots": lot_tp1,
                    "side": side,
                    "entry_price": exec_px,
                    "sl": sl,
                    "initial_sl": sl,
                    "tp": tp1,
                    "is_tp1": True,
                    "is_open": True,
                    "moved_to_be": False,
                    "trailing_stage": 0
                })
            else:
                logger.warning(f"⚠️ [ICTEngine] {symbol} Leg 1 (TP1) order failed: {res1}")

            if "order_id" in res2:
                oid2 = res2["order_id"]
                logger.info(f"✅ [ICTEngine] {symbol} Leg 2 (Runner) placed! ID: #{oid2}")
                tickets.append({
                    "tag": "Macro Runner (50%)",
                    "order_id": oid2,
                    "position_id": None,
                    "lots": lot_runner,
                    "side": side,
                    "entry_price": exec_px,
                    "sl": sl,
                    "initial_sl": sl,
                    "tp": tp2,
                    "is_tp1": False,
                    "is_open": True,
                    "moved_to_be": False,
                    "trailing_stage": 0
                })
            else:
                logger.warning(f"⚠️ [ICTEngine] {symbol} Leg 2 (Runner) order failed: {res2}")

            if tickets:
                self.pending_fvgs.pop(symbol, None)
                primary_oid = tickets[-1]["order_id"]
                group_id = f"ict_{symbol}_{int(time.time())}"
                self.active_trades[symbol] = {
                    "order_id": primary_oid,
                    "position_id": None,
                    "symbol": symbol,
                    "side": side,
                    "entry_price": exec_px,
                    "initial_sl": sl,
                    "current_sl": sl,
                    "tp": tp2,
                    "tp1": tp1,
                    "tp2": tp2,
                    "lots": total_lots,
                    "moved_to_be": False,
                    "trailing_stage": 0,
                    "opened_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "tickets": tickets,
                    "group_id": group_id
                }
                caption = (
                    f"ICT Dual-Ticket Order Filled | {symbol} ({'BUY' if side == 'BUY' else 'SELL'})\n\n"
                    f"• Entry: {exec_px}\n"
                    f"• Stop Loss: {sl}\n"
                    f"• Leg 1 (TP1): {tp1} (+1.0R | {lot_tp1}L)\n"
                    f"• Leg 2 (Runner): {tp2} (1:{self.rr_ratio:.1f} RR | {lot_runner}L)\n"
                    f"• Total Exposure: {total_lots} Lots ({trade_lev}x)"
                )
                await self.notify_photo(chart_bytes, caption)
            else:
                logger.error(f"[ICTEngine] {symbol} Order placement failed: Leg1={res1}, Leg2={res2}")
                self.pending_fvgs.pop(symbol, None)
                err_dict = res1.get('error', {}) or res2.get('error', {})
                err_msg = err_dict.get('message', str(err_dict)) if isinstance(err_dict, dict) else str(res1)
                if "not_available" in err_msg.lower():
                    logger.warning(f"[ICTEngine] Instrument {symbol} is not tradeable on broker. Disabling {symbol}.")
                    if symbol != "XAUUSD":
                        self.enabled_symbols.discard(symbol)
                    await self.notify(f"ICT Alert: {symbol} is currently unavailable on broker.")
                else:
                    caption = f"ICT Order Failed | {symbol}: {err_msg}"
                    await self.notify_photo(chart_bytes, caption)
                    await self.notify(caption)

    async def manage_active_trade(self, symbol: str, cur_prices: Dict[str, float]):
        trade = self.active_trades.get(symbol)
        if not trade:
            return

        profile = INSTRUMENT_PROFILES[symbol]
        digits = profile["digits"]
        asset_id = profile["asset_id"]

        tickets = trade.get("tickets", [])
        if not tickets:
            tickets = [{
                "tag": "Standard Position (100%)",
                "order_id": trade.get("order_id"),
                "position_id": trade.get("position_id"),
                "lots": trade.get("lots", self.lots),
                "side": trade.get("side"),
                "entry_price": trade.get("entry_price"),
                "sl": trade.get("current_sl", trade.get("initial_sl")),
                "initial_sl": trade.get("initial_sl"),
                "tp": trade.get("tp"),
                "is_tp1": False,
                "is_open": True,
                "moved_to_be": trade.get("moved_to_be", False),
                "trailing_stage": trade.get("trailing_stage", 0)
            }]
            trade["tickets"] = tickets

        # 1. Resolve missing position_ids from open broker positions accurately by take_profit_price
        open_positions = self.mcp.list_positions(balance_id=self.balance_id)
        if open_positions is None:
            logger.warning(f"⚠️ [ICTEngine] list_positions failed for {symbol} - keeping trade active (will retry next tick)")
            return

        if len(tickets) == 2 and any(not t.get("position_id") and t.get("is_open") for t in tickets):
            tp1_tk = next((t for t in tickets if t.get("is_tp1")), tickets[0])
            run_tk = next((t for t in tickets if not t.get("is_tp1")), tickets[1])
            p1_id, p2_id = resolve_dual_ticket_positions(
                open_positions,
                asset_id=asset_id,
                tp1=tp1_tk.get("tp"),
                tp2=run_tk.get("tp"),
                order1_id=tp1_tk.get("order_id"),
                order2_id=run_tk.get("order_id"),
                fallback_leg1=tp1_tk.get("position_id"),
                fallback_leg2=run_tk.get("position_id"),
            )
            if p1_id and not tp1_tk.get("position_id"):
                tp1_tk["position_id"] = int(p1_id) if str(p1_id).isdigit() else p1_id
            if p2_id and not run_tk.get("position_id"):
                run_tk["position_id"] = int(p2_id) if str(p2_id).isdigit() else p2_id

        assigned_pids = {t["position_id"] for t in tickets if t.get("position_id")}

        for t in tickets:
            if not t.get("position_id") and t.get("is_open"):
                for p in open_positions:
                    if p.get("asset_id") == asset_id:
                        p_id = p.get("position_id") or p.get("id")
                        if p_id in assigned_pids:
                            continue
                        p_tp = float(p.get("take_profit_price") or p.get("take_profit") or p.get("tp") or 0)
                        tp_tol = max(0.2, abs(float(t.get("tp") or 0)) * 0.0005)
                        if p_tp > 0 and abs(p_tp - t["tp"]) <= tp_tol:
                            t["position_id"] = p_id
                            assigned_pids.add(p_id)
                            break
                        elif not t.get("position_id"):
                            t["position_id"] = p_id
                            assigned_pids.add(p_id)

            # Record newly discovered position ID into persistent TradeLedger
            if t.get("position_id") and hasattr(self, "trade_ledger") and self.trade_ledger and not t.get("ledger_recorded"):
                try:
                    self.trade_ledger.record_open(
                        position_id=str(t["position_id"]),
                        strategy="ICT",
                        symbol=symbol,
                        side=t["side"],
                        lots=float(t.get("lots", self.lots)),
                        entry_price=float(t["entry_price"]),
                        sl=float(t.get("sl", 0.0)),
                        tp=float(t.get("tp", 0.0)),
                        balance_type=self.account_type,
                        group_id=trade.get("group_id")
                    )
                    t["ledger_recorded"] = True
                except Exception as tle:
                    logger.debug(f"[ICTEngine] TradeLedger open record error: {tle}")

        # Sync top-level position_id to runner for backwards compatibility
        runner_tk = next((t for t in tickets if not t["is_tp1"]), tickets[0])
        trade["position_id"] = runner_tk.get("position_id")

        # 1b. Naked-position failsafe: attach missing Stop Loss or close if SL already breached
        ep_for_sym = "cfd" if symbol in ("XAUUSD", "XAGUSD") else ("crypto" if symbol == "BTCUSD" else "forex")
        mid_now = cur_prices.get("mid", 0.0)
        for t in tickets:
            if not t.get("is_open") or not t.get("position_id"):
                continue
            broker_pos = next((p for p in open_positions if str(p.get("position_id") or p.get("id")) == str(t["position_id"])), None)
            if broker_pos:
                broker_sl = float(broker_pos.get("stop_lose_price") or broker_pos.get("stop_loss") or broker_pos.get("sl") or 0.0)
                target_sl = float(t.get("sl") or 0.0)
                if broker_sl <= 0.0 and target_sl > 0.0:
                    side_u = str(t.get("side") or trade.get("side", "BUY")).upper()
                    sl_breached = (mid_now > 0) and (
                        (side_u == "BUY" and mid_now <= target_sl) or
                        (side_u == "SELL" and mid_now >= target_sl)
                    )
                    if sl_breached:
                        logger.error(f"🚨 [ICT Naked Failsafe] {symbol} #{t['position_id']} has NO broker SL and price {mid_now} breached SL {target_sl}! Emergency closing...")
                        self.mcp.close_position(int(t["position_id"]))
                    else:
                        logger.warning(f"🛡️ [ICT Naked Failsafe] {symbol} #{t['position_id']} missing broker SL! Attaching SL @ {target_sl}...")
                        self.mcp.change_position_stop_loss(position_id=int(t["position_id"]), level=target_sl, endpoint=ep_for_sym)

        # 2. Check open / closed status of each ticket
        for t in tickets:
            if not t.get("is_open"):
                continue
            pos_id = t.get("position_id")
            if not pos_id:
                continue

            is_still_open = any(str(p.get("position_id") or p.get("id")) == str(pos_id) for p in open_positions)
            if not is_still_open:
                t["is_open"] = False
                logger.info(f"📊 [ICTEngine] {symbol} {t['tag']} #{pos_id} closed! Syncing Google Sheets...")
                closed_pnl, closed_reason = await self._log_ticket_closure(symbol, t)
                t["closed_pnl"] = closed_pnl
                t["close_reason"] = closed_reason

                # ONLY arm Runner for Breakeven if Leg 1 (TP1) actually closed in profit / take_profit
                is_tp1_profit = (
                    t.get("is_tp1")
                    and ((closed_pnl is not None and closed_pnl > 0) or str(closed_reason).lower() == "take_profit")
                )
                if is_tp1_profit:
                    for r_tk in tickets:
                        if not r_tk.get("is_tp1") and r_tk.get("is_open"):
                            r_tk["pending_be"] = True
                            logger.info(f"🛡️ [ICT Partial Protection] TP1 banked (+${closed_pnl or 0:.2f}). Armed Runner #{r_tk.get('position_id')} for Breakeven.")

        # 2b. Continuous Breakeven Retry for armed Runner tickets
        for r_tk in tickets:
            if not r_tk.get("is_tp1") and r_tk.get("is_open") and r_tk.get("pending_be") and not r_tk.get("moved_to_be"):
                r_pid = r_tk.get("position_id")
                if not r_pid:
                    continue

                be_buf = profile["min_fvg_gap"] * 0.5
                if symbol == "XAUUSD":
                    be_buf = 0.25
                elif symbol in ("EURUSD", "GBPUSD"):
                    be_buf = profile.get("sl_buffer", 0.0004) * 0.2
                be_level = round(trade["entry_price"] + be_buf if trade["side"] == "BUY" else trade["entry_price"] - be_buf, digits)

                # Enforce minimum distance to current market price to satisfy broker stop_levels
                mid = cur_prices.get("mid", 0.0)
                min_dist = 0.50 if symbol == "XAUUSD" else (0.10 if symbol == "XAGUSD" else profile.get("sl_buffer", 0.0004) * 0.3)
                dist_to_market = abs(mid - be_level) if mid > 0 else 999.0

                if mid > 0 and dist_to_market < min_dist:
                    logger.info(f"⏳ [ICT Breakeven] {symbol} #{r_pid} dist to market (${dist_to_market:.{digits}f}) < min allowed (${min_dist:.{digits}f}). Waiting for profit expansion to shift SL.")
                else:
                    ep = "cfd" if symbol in ("XAUUSD", "XAGUSD") else ("crypto" if symbol == "BTCUSD" else "forex")
                    logger.info(f"🛡️ [ICT Breakeven Execution] Shifting Runner #{r_pid} to Breakeven @ {be_level}")
                    res_be = self.mcp.change_position_stop_loss(position_id=int(r_pid), level=be_level, endpoint=ep)
                    if not res_be.get("error") and not res_be.get("isError"):
                        r_tk["sl"] = be_level
                        r_tk["moved_to_be"] = True
                        r_tk["pending_be"] = False
                        r_tk["trailing_stage"] = max(r_tk.get("trailing_stage", 0), 2)
                        trade["current_sl"] = be_level
                        trade["moved_to_be"] = True
                        trade["trailing_stage"] = max(trade.get("trailing_stage", 0), 2)
                        await self.notify(
                            f"🛡️ **[ICT RUNNER RISK-FREE] {symbol} #{r_pid}**\n\n"
                            f"• Trigger : TP1 Partial Banked!\n"
                            f"• Runner SL shifted to Breakeven: `{be_level:.{digits}f}`\n"
                            f"• Target  : `{r_tk['tp']:.{digits}f}` (Risk-Free Run)"
                        )
                    else:
                        err_msg = res_be.get("error", {}).get("message", str(res_be.get("error")))
                        logger.warning(f"⚠️ [ICT Breakeven] Broker rejected SL update for #{r_pid}: {err_msg}. Will retry on next tick.")

        # If all tickets closed, cleanup trade
        if all(not t.get("is_open") for t in tickets):
            logger.info(f"🏁 [ICTEngine] {symbol} all legs closed. Trade completed.")
            tp1_hit = any(
                t.get("is_tp1") and not t.get("is_open") and (
                    t.get("moved_to_be")
                    or ((t.get("closed_pnl") or 0.0) > 0)
                    or str(t.get("close_reason") or "").lower() == "take_profit"
                )
                for t in tickets
            ) or trade.get("moved_to_be", False)
            if not tp1_hit:
                self.last_loss_time[symbol] = time.time()
                self.consecutive_losses[symbol] = self.consecutive_losses.get(symbol, 0) + 1
                self.pending_fvgs.pop(symbol, None)  # Purge failed setup
                logger.warning(
                    f"⚠️ [ICTEngine] {symbol} Loss registered. Consecutive losses: {self.consecutive_losses[symbol]}. "
                    f"FVG purged. Enforcing {'2-Hour Lockout' if self.consecutive_losses[symbol] >= 2 else '30-Minute Cooldown'}."
                )
            else:
                self.consecutive_losses[symbol] = 0
                self.last_loss_time[symbol] = time.time() - (self.min_cooldown_seconds - 900)

            self.active_trades.pop(symbol, None)
            return

        # 3. Multi-stage Trailing Logic for the active Runner ticket
        active_runner = next((t for t in tickets if not t["is_tp1"] and t.get("is_open")), None)
        if not active_runner or not active_runner.get("position_id"):
            return

        pos_id = active_runner["position_id"]
        mid = cur_prices.get("mid", 0.0)
        if mid <= 0:
            return

        entry = trade["entry_price"]
        initial_sl = trade["initial_sl"]
        risk_dist = abs(entry - initial_sl)
        if risk_dist <= 0:
            return

        side = trade["side"]
        gain = (mid - entry) if side == "BUY" else (entry - mid)
        r_mult = gain / risk_dist
        stage = active_runner.get("trailing_stage", 0)

        pip_multiplier = 10 ** (digits - 1)
        gain_pips = gain * pip_multiplier
        pip_cfg = HYBRID_PIP_THRESHOLDS.get(symbol) if self.use_hybrid_trailing else None

        # Stage 1: +0.5R or pip threshold -> Cut initial risk by 50% (skip if already pending or moved to BE)
        trigger_stage1 = (r_mult >= 0.5) or (pip_cfg is not None and gain_pips >= pip_cfg["stage1_pips"])
        if trigger_stage1 and stage < 1 and not active_runner.get("moved_to_be") and not active_runner.get("pending_be"):
            half_risk_sl = round(entry - (risk_dist * 0.5) if side == "BUY" else entry + (risk_dist * 0.5), digits)
            res = self.mcp.change_position_stop_loss(position_id=pos_id, level=half_risk_sl, endpoint="cfd" if symbol == "XAUUSD" else None)
            if not res.get("error"):
                active_runner["sl"] = half_risk_sl
                active_runner["trailing_stage"] = 1
                trade["current_sl"] = half_risk_sl
                trade["trailing_stage"] = 1
                logger.info(f"🛡️ [ICT Risk Defense] Risk cut 50% on {symbol} #{pos_id}! SL: {half_risk_sl} (Gain: +{gain_pips:.1f}p / +{r_mult:.2f}R)")
                await self.notify(
                    f"🛡️ **[ICT RISK DEFENSE] {symbol} #{pos_id}**\n\n"
                    f"• Side: `{side}` | Gain: `+{gain_pips:.1f} pips` (`+{r_mult:.2f}R`)\n"
                    f"• Risk reduced by 50% | New SL: `{half_risk_sl:.{digits}f}`"
                )

        # Stage 2: +1.0R or pip threshold -> Move Runner to Breakeven (+ buffer)
        trigger_stage2 = (r_mult >= 1.0) or (pip_cfg is not None and gain_pips >= pip_cfg["stage2_pips"])
        if trigger_stage2 and stage < 2 and not active_runner.get("moved_to_be") and not active_runner.get("pending_be"):
            be_buf = profile["min_fvg_gap"] * 0.5
            if symbol == "XAUUSD":
                be_buf = 0.25
            be_level = round(entry + be_buf if side == "BUY" else entry - be_buf, digits)
            res = self.mcp.change_position_stop_loss(position_id=pos_id, level=be_level, endpoint="cfd" if symbol == "XAUUSD" else None)
            if not res.get("error"):
                active_runner["sl"] = be_level
                active_runner["moved_to_be"] = True
                active_runner["trailing_stage"] = 2
                trade["current_sl"] = be_level
                trade["moved_to_be"] = True
                trade["trailing_stage"] = 2
                logger.info(f"🛡️ [ICT Breakeven] Breakeven activated on {symbol} #{pos_id}! SL: {be_level} (Gain: +{gain_pips:.1f}p / +{r_mult:.2f}R)")
                
                candles = self.mcp.get_candles(profile["instrument_id"], count=40)
                chart_bytes = generate_breakeven_chart(
                    df=candles,
                    symbol=symbol,
                    side=side,
                    entry_px=entry,
                    be_sl=be_level,
                    initial_sl=initial_sl,
                    tp=active_runner.get("tp", 0.0),
                    cur_px=mid,
                    engine_name="ICT",
                    timeframe="15M" if CANDLE_SIZE == 900 else "M1"
                )
                caption = (
                    f"ICT Breakeven Locked | {symbol} #{pos_id}\n\n"
                    f"• Side: {'BUY' if side == 'BUY' else 'SELL'}\n"
                    f"• Gain: +{gain_pips:.1f} pips (+{r_mult:.2f}R)\n"
                    f"• Status: Risk-Free (Breakeven SL: {be_level:.{digits}f})\n"
                    f"• Current Price: {mid:.{digits}f} (Runner Target: {active_runner.get('tp', 0.0):.{digits}f})"
                )
                await self.notify_photo(chart_bytes, caption)

        # Stage 3: +1.5R or pip threshold -> Lock in guaranteed profit
        trigger_stage3 = (r_mult >= 1.5) or (pip_cfg is not None and gain_pips >= pip_cfg["stage3_pips"])
        if trigger_stage3 and stage < 3:
            if pip_cfg is not None:
                pip_lock_dist = pip_cfg["stage3_lock"] / pip_multiplier
                r_lock_dist = (risk_dist * 0.75) if r_mult >= 1.5 else 0.0
                lock_dist = max(pip_lock_dist, r_lock_dist)
            else:
                lock_dist = risk_dist * 0.75

            lock_075_level = round(entry + lock_dist if side == "BUY" else entry - lock_dist, digits)
            current_sl = active_runner.get("sl", initial_sl)
            is_improvement = (side == "BUY" and lock_075_level > current_sl) or (side == "SELL" and lock_075_level < current_sl)

            if is_improvement:
                res = self.mcp.change_position_stop_loss(position_id=pos_id, level=lock_075_level, endpoint="cfd" if symbol == "XAUUSD" else None)
                if not res.get("error"):
                    active_runner["sl"] = lock_075_level
                    active_runner["trailing_stage"] = 3
                    trade["current_sl"] = lock_075_level
                    trade["trailing_stage"] = 3
                    locked_pips = lock_dist * pip_multiplier
                    logger.info(f"💰 [ICT Profit Lock Stage 3] Locked +{locked_pips:.1f} pips profit on {symbol} #{pos_id}! SL: {lock_075_level}")
                    await self.notify(
                        f"💰 **ICT Profit Lock (Stage 3) | {symbol} #{pos_id}**\n\n"
                        f"• Side: `{side}` | Gain: `+{gain_pips:.1f} pips` (`+{r_mult:.2f}R`)\n"
                        f"• Secured guaranteed green profit: `+{locked_pips:.1f} pips`\n"
                        f"• New Protected SL: `{lock_075_level:.{digits}f}`"
                    )
            else:
                active_runner["trailing_stage"] = 3
                trade["trailing_stage"] = 3

        # Stage 4: +2.0R or pip threshold -> Lock in deeper guaranteed profit
        trigger_stage4 = (r_mult >= 2.0) or (pip_cfg is not None and gain_pips >= pip_cfg["stage4_pips"])
        if trigger_stage4 and stage < 4:
            if pip_cfg is not None:
                pip_lock_dist = pip_cfg["stage4_lock"] / pip_multiplier
                r_lock_dist = (risk_dist * 1.25) if r_mult >= 2.0 else 0.0
                lock_dist = max(pip_lock_dist, r_lock_dist)
            else:
                lock_dist = risk_dist * 1.25

            lock_125_level = round(entry + lock_dist if side == "BUY" else entry - lock_dist, digits)
            current_sl = active_runner.get("sl", initial_sl)
            is_improvement = (side == "BUY" and lock_125_level > current_sl) or (side == "SELL" and lock_125_level < current_sl)

            if is_improvement:
                res = self.mcp.change_position_stop_loss(position_id=pos_id, level=lock_125_level, endpoint="cfd" if symbol == "XAUUSD" else None)
                if not res.get("error"):
                    active_runner["sl"] = lock_125_level
                    active_runner["trailing_stage"] = 4
                    trade["current_sl"] = lock_125_level
                    trade["trailing_stage"] = 4
                    locked_pips = lock_dist * pip_multiplier
                    logger.info(f"💰 [ICT Profit Lock Stage 4] Locked +{locked_pips:.1f} pips profit on {symbol} #{pos_id}! SL: {lock_125_level}")
                    await self.notify(
                        f"💰 **ICT Profit Lock (Stage 4) | {symbol} #{pos_id}**\n\n"
                        f"• Side: `{side}` | Gain: `+{gain_pips:.1f} pips` (`+{r_mult:.2f}R`)\n"
                        f"• Secured deep green profit: `+{locked_pips:.1f} pips`\n"
                        f"• New Protected SL: `{lock_125_level:.{digits}f}`"
                    )
            else:
                active_runner["trailing_stage"] = 4
                trade["trailing_stage"] = 4

        # Stage 5: +2.5R+ or pip threshold -> Dynamic Trailing Stop (Ratchets behind market price)
        trigger_stage5 = (r_mult >= 2.5) or (pip_cfg is not None and gain_pips >= pip_cfg["stage5_trail_trigger"])
        if trigger_stage5:
            if pip_cfg is not None:
                pip_trail_dist = pip_cfg["stage5_trail_distance"] / pip_multiplier
                trail_dist = min(risk_dist * 0.75, pip_trail_dist)
            else:
                trail_dist = risk_dist * 0.75

            trail_sl = round(mid - trail_dist if side == "BUY" else mid + trail_dist, digits)
            current_sl = active_runner.get("sl", initial_sl)
            step_buf = profile["min_fvg_gap"] * 0.2
            should_update = (side == "BUY" and trail_sl > current_sl + step_buf) or \
                            (side == "SELL" and trail_sl < current_sl - step_buf)
            if should_update:
                res = self.mcp.change_position_stop_loss(position_id=pos_id, level=trail_sl, endpoint="cfd" if symbol == "XAUUSD" else None)
                if not res.get("error"):
                    active_runner["sl"] = trail_sl
                    active_runner["trailing_stage"] = 5
                    trade["current_sl"] = trail_sl
                    trade["trailing_stage"] = 5
                    logger.info(f"🚀 [ICT Dynamic Trailing] Ratchet SL on {symbol} #{pos_id}! SL: {trail_sl} (trailing {trail_dist * pip_multiplier:.1f} pips behind)")
                    await self.notify(
                        f"🚀 **ICT Dynamic Trailing | {symbol} #{pos_id}**\n\n"
                        f"• Side: `{side}` | Current Price: `{mid:.{digits}f}`\n"
                        f"• SL ratcheted to: `{trail_sl:.{digits}f}` (Trailing {trail_dist * pip_multiplier:.1f} pips behind market)"
                    )

    async def _log_ticket_closure(self, symbol: str, ticket: Dict[str, Any], reason_override: Optional[str] = None) -> Tuple[Optional[float], str]:
        pos_id = ticket.get("position_id") or ticket.get("order_id")
        if not pos_id:
            return None, reason_override or "unknown"
        profile = INSTRUMENT_PROFILES[symbol]
        digits = profile["digits"]
        reason = reason_override or ("TP1 Partial Hit" if ticket.get("is_tp1") else "closed")
        pnl = None
        try:
            exit_px = 0.0

            for attempt in range(3):
                try:
                    history = self.mcp.get_trade_history(balance_id=self.balance_id, limit=20)
                    if history is not None:
                        matched = next(
                            (h for h in history if 
                             str(h.get("position_id")) == str(pos_id) or 
                             str(h.get("order_id")) == str(pos_id) or 
                             str(h.get("id")) == str(pos_id)),
                            None
                        )
                        if matched:
                            pnl = float(matched.get("pnl", 0.0))
                            exit_px = float(matched.get("close_price", matched.get("exit_price", 0.0)))
                            reason = reason_override or matched.get("close_reason", reason)
                            break
                except Exception as he:
                    logger.debug(f"[ICTEngine] History lookup attempt {attempt+1} error: {he}")
                if attempt < 2:
                    await asyncio.sleep(0.8)

            if pnl is None:
                logger.warning(f"⚠️ [ICTEngine] Could not confirm PnL from history for {symbol} #{pos_id} - pending settlement")
                return None, reason

            # Settle into PropFirmGuardian exactly once per closed ticket
            if hasattr(self, "prop_guardian") and self.prop_guardian:
                try:
                    await self.prop_guardian.on_trade_closed(
                        symbol=symbol,
                        pnl_usd=pnl,
                        side=ticket["side"],
                        lots=ticket.get("lots", self.lots),
                        reason=reason,
                        trade_id=str(pos_id)
                    )
                    logger.info(f"🛡️ [ICTEngine] Settled {symbol} #{pos_id} into PropFirmGuardian (PnL: ${pnl:.2f})")
                except Exception as pge:
                    logger.error(f"[ICTEngine] Error settling into PropFirmGuardian: {pge}")

            # Record ticket closure in persistent TradeLedger
            if hasattr(self, "trade_ledger") and self.trade_ledger:
                try:
                    self.trade_ledger.record_close(
                        position_id=str(pos_id),
                        exit_price=exit_px if exit_px > 0 else ticket["entry_price"],
                        pnl_usd=pnl,
                        exit_reason=reason
                    )
                except Exception as tle:
                    logger.debug(f"[ICTEngine] TradeLedger close record error: {tle}")

            entry_px = ticket["entry_price"]
            if exit_px == 0.0:
                candles = self.mcp.get_candles(profile["asset_id"], count=2)
                if candles and len(candles) > 0:
                    last_c = candles[-1]
                    exit_px = float(last_c.get("close", last_c.get("c", entry_px)))
                else:
                    exit_px = entry_px

            pnl_str = f"+${pnl:.2f}" if pnl >= 0 else f"-${abs(pnl):.2f}"
            tag = ticket.get("tag", "Position")
            if pnl > 0:
                header_line = f"🏆 [ICT WON - {tag.upper()}] {symbol} {pnl_str}"
            elif pnl == 0.0 and ("breakeven" in reason.lower() or ticket.get("moved_to_be")):
                header_line = f"🛡️ [ICT BREAKEVEN - {tag.upper()}] {symbol} $0.00"
            elif pnl < 0:
                header_line = f"❌ [ICT CLOSED - {tag.upper()}] {symbol} {pnl_str}"
            else:
                header_line = f"🛡️ [ICT CLOSED - {tag.upper()}] {symbol} {pnl_str}"

            caption = (
                f"{header_line}\n\n"
                f"• Leg: {tag} ({ticket.get('lots', self.lots)} Lots)\n"
                f"• Side: {ticket['side']}\n"
                f"• Entry: {entry_px:.{digits}f}\n"
                f"• Exit: {exit_px:.{digits}f}\n"
                f"• Net PnL: {pnl_str}\n"
                f"• Reason: {reason}"
            )

            # Try generating trade close chart; fallback to text if chart fails
            try:
                candles = self.mcp.get_candles(profile["instrument_id"], count=40)
                chart_bytes = generate_trade_close_chart(
                    df=candles,
                    symbol=symbol,
                    side=ticket["side"],
                    entry_px=entry_px,
                    exit_px=exit_px,
                    tp=ticket.get("tp", 0.0),
                    sl=ticket.get("sl", 0.0),
                    pnl=pnl,
                    reason=reason,
                    engine_name="ICT",
                    event_title=f"{tag} - 1:{self.rr_ratio:.1f} Plan",
                    timeframe="15M" if CANDLE_SIZE == 900 else "M1"
                )
                await self.notify_photo(chart_bytes, caption)
            except Exception as ce:
                logger.warning(f"[ICTEngine] Chart gen error: {ce}, sending text card")
                await self.notify_text(caption)

            # Async non-blocking Google Sheets log in background
            try:
                bal = self.mcp.get_training_balance() if self.account_type == "training" else self.mcp.get_real_balance()
                eq = bal.get("equity", 0.0) if bal else 0.0
                trade_payload = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "asset": f"ICT {symbol} ({tag})",
                    "side": ticket["side"],
                    "lots": ticket.get("lots", self.lots),
                    "entry_price": entry_px,
                    "stop_loss": ticket.get("sl", 0.0),
                    "take_profit": ticket.get("tp", 0.0),
                    "exit_price": exit_px,
                    "pnl": pnl,
                    "pips": round(abs(exit_px - entry_px) * (10 ** (digits - 1)), 1),
                    "risk_reward": f"{tag} (1:{self.rr_ratio:.1f} Plan)",
                    "exit_reason": reason,
                    "position_id": pos_id,
                    "balance_equity": eq
                }
                asyncio.create_task(asyncio.to_thread(gsheet_logger.log_forex_margin_trade, trade_payload))
            except Exception as ge:
                logger.warning(f"[ICTEngine] GSheet background dispatch error: {ge}")
            return pnl, reason
        except Exception as e:
            logger.error(f"[ICTEngine] Error logging trade closure for {symbol}: {e}")
            return pnl, reason

    async def _log_trade_closure(self, symbol: str, pos_id: int, reason_override: Optional[str] = None):
        trade = self.active_trades.get(symbol)
        if not trade:
            return
        ticket = next((t for t in trade.get("tickets", []) if str(t.get("position_id")) == str(pos_id) or str(t.get("order_id")) == str(pos_id)), None)
        if ticket:
            ticket["is_open"] = False
            await self._log_ticket_closure(symbol, ticket, reason_override)
        else:
            dummy_ticket = {
                "tag": "Standard Position (100%)",
                "order_id": trade.get("order_id"),
                "position_id": pos_id,
                "lots": trade.get("lots", self.lots),
                "side": trade.get("side"),
                "entry_price": trade.get("entry_price"),
                "sl": trade.get("current_sl"),
                "tp": trade.get("tp"),
                "is_tp1": False
            }
            await self._log_ticket_closure(symbol, dummy_ticket, reason_override)

    async def run_loop(self):
        self.is_running = True
        logger.info(f"🚀 [ICTEngine] Started concurrent multi-asset loop: {list(self.enabled_symbols)}")
        last_candle_scan: Dict[str, float] = {}

        while self.is_running:
            try:
                if self.is_enabled and self.enabled_symbols:
                    now = time.time()
                    for sym in list(self.enabled_symbols):
                        prices = self.get_market_price(sym)
                        if prices["mid"] > 0:
                            if now - last_candle_scan.get(sym, 0) > 60:
                                df = self.fetch_recent_candles(sym, count=50)
                                if df is not None:
                                    logger.info(f"🔍 [ICTEngine] Monitoring {sym} (ID: {INSTRUMENT_PROFILES[sym]['asset_id']}) | Mid Price: ${prices['mid']:.2f} | Analyzed {len(df)} 15M candles")
                                    await self.scan_for_setups(sym, df)
                                last_candle_scan[sym] = now

                            await self.check_fvg_retest_and_enter(sym, prices)
                            await self.manage_active_trade(sym, prices)

                has_active = any(self.active_trades.values()) or any(self.pending_fvgs.values())
                await asyncio.sleep(15 if has_active else 25)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[ICTEngine] Unexpected loop error: {e}")
                await asyncio.sleep(15)

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": self.is_enabled,
            "use_hybrid_trailing": self.use_hybrid_trailing,
            "enabled_symbols": list(self.enabled_symbols),
            "symbol": ", ".join(self.enabled_symbols) if self.enabled_symbols else "None",
            "name": f"Multi-Asset ({len(self.enabled_symbols)} Active)",
            "lots": self.lots,
            "leverage": self.leverage,
            "rr_ratio": self.rr_ratio,
            "pending_fvgs": {k: v for k, v in self.pending_fvgs.items() if v},
            "active_trades": {k: v for k, v in self.active_trades.items() if v}
        }
