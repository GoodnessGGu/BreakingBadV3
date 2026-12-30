"""
strategies/gushtec_engine.py - Gushtec Gold Strategy Engine (15M FVG + Rejection Close)

Implements the Gushtec Gold Pine Script v5 strategy on XAUUSD (15-minute candles):
  1. FVG Detection on completed 15M bars:
       Bullish FVG: Low[t] > High[t-2]  -> bull_bot = High[t-2], bull_top = Low[t]
       Bearish FVG: High[t] < Low[t-2]  -> bear_top = Low[t-2], bear_bot = High[t]
  2. Rejection Close Entry (non-repainting, evaluated on completed 15M bar close):
       Long:  Low <= bull_top and Low > bull_bot and Close > Open and Close[1] < Open[1]
       Short: High >= bear_bot and High < bear_top and Close < Open and Close[1] > Open[1]
  3. Stop Loss at FVG outer boundary (bull_bot / bear_top), Take Profit at 1:2.0 RR.
  4. Invalidation cleanup when price breaches bull_bot / bear_top.
  5. Integrated with PropFirmGuardian risk sizing/circuit breakers and TradeLedger.
"""

import time
import logging
import asyncio
import inspect
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List, Callable
import pandas as pd
from clients.forex_mcp_client import IQForexMCPClient
from bot.trade_ledger import TradeLedger
from utils.nn_meta_filter import nn_meta_filter

logger = logging.getLogger("GushtecEngine")

CANDLE_SIZE = 300  # 5 minutes


class GushtecGoldEngine:
    """Autonomous 15M FVG + Rejection Close strategy engine for XAUUSD."""

    def __init__(
        self,
        mcp_client: IQForexMCPClient,
        account_type: str = "training",
        lots: float = 1.0,
        leverage: int = 50,
        rr_ratio: float = 2.0,
        fvg_threshold: float = 0.0,
        min_risk_usd_pts: float = 1.0,
        enabled: bool = True,
    ):
        self.mcp = mcp_client
        self.account_type = account_type
        self.balance_id: Optional[int] = None
        self.lots = float(lots)
        self.leverage = int(leverage)
        self.rr_ratio = float(rr_ratio)
        self.fvg_threshold = float(fvg_threshold)
        self.min_risk_pts = float(min_risk_usd_pts)
        self.is_enabled = bool(enabled)

        self.symbol = "XAUUSD"
        self.asset_id = 74
        self.instrument_id = "mcfd.74"
        self.digits = 2

        self.prop_guardian = None
        self.ledger = TradeLedger()
        self.notify_text_cb: Optional[Callable] = None
        self.notify_photo_cb: Optional[Callable] = None

        # Active FVG state (matches Pine Script var float bull_top/bull_bot/bear_top/bear_bot)
        self.bull_top: Optional[float] = None
        self.bull_bot: Optional[float] = None
        self.bear_top: Optional[float] = None
        self.bear_bot: Optional[float] = None
        self.last_evaluated_bar: Optional[str] = None

        # Active trade state
        self.active_trade: Optional[Dict[str, Any]] = None
        self.consecutive_losses: int = 0
        self.last_loss_time: float = 0.0
        self._seen_closed_ids: set = set()

    def set_balance(self, balance_id: int, account_type: str = "training"):
        self.balance_id = balance_id
        self.account_type = account_type

    def set_notification_callback(self, cb: Callable):
        self.notify_text_cb = cb

    def set_photo_notification_callback(self, cb: Callable):
        self.notify_photo_cb = cb

    def toggle(self) -> bool:
        self.is_enabled = not self.is_enabled
        logger.info(f"🔄 [GushtecEngine] Master Switch: {'ENABLED' if self.is_enabled else 'DISABLED'}")
        return self.is_enabled

    async def notify_text(self, text: str):
        if self.notify_text_cb:
            try:
                res = self.notify_text_cb(text)
                if inspect.isawaitable(res):
                    await res
            except Exception as e:
                logger.error(f"[GushtecEngine] Notification error: {e}")

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": self.is_enabled,
            "symbol": self.symbol,
            "lots": self.lots,
            "leverage": self.leverage,
            "rr_ratio": self.rr_ratio,
            "fvg_threshold": self.fvg_threshold,
            "min_risk_pts": self.min_risk_pts,
            "bull_fvg": (self.bull_bot, self.bull_top) if self.bull_top is not None else None,
            "bear_fvg": (self.bear_bot, self.bear_top) if self.bear_top is not None else None,
            "active_trade": self.active_trade,
        }

    def _fetch_15m_candles(self, count: int = 60) -> Optional[pd.DataFrame]:
        raw = self.mcp.get_candles(asset_id=self.asset_id, size=CANDLE_SIZE, count=count)
        if not raw or len(raw) < 10:
            return None
        df = pd.DataFrame([
            {
                "Time": str(c.get("from_time") or c.get("from") or c.get("time") or c.get("to") or c.get("at") or ""),
                "Open": float(c.get("open") or 0.0),
                "High": float(c.get("max") or c.get("high") or 0.0),
                "Low": float(c.get("min") or c.get("low") or 0.0),
                "Close": float(c.get("close") or 0.0),
            }
            for c in raw
        ])
        return df

    def _sync_fvg_from_history(self, df: pd.DataFrame):
        """Rebuild latest active bull/bear FVG over recent completed bars on cold start."""
        self.bull_top = None
        self.bull_bot = None
        self.bear_top = None
        self.bear_bot = None
        # Exclude forming bar (-1); iterate completed bars up to -2
        end = len(df) - 1
        for i in range(2, end):
            low_i = float(df["Low"].iloc[i])
            high_i = float(df["High"].iloc[i])
            high_2 = float(df["High"].iloc[i - 2])
            low_2 = float(df["Low"].iloc[i - 2])

            if low_i > high_2 and (low_i - high_2) > self.fvg_threshold:
                self.bull_bot = high_2
                self.bull_top = low_i
            if high_i < low_2 and (low_2 - high_i) > self.fvg_threshold:
                self.bear_top = low_2
                self.bear_bot = high_i

            # Cleanup if breached on subsequent bars
            if self.bull_bot is not None and low_i < self.bull_bot:
                self.bull_top = None
                self.bull_bot = None
            if self.bear_top is not None and high_i > self.bear_top:
                self.bear_top = None
                self.bear_bot = None

    def _passes_mtf_bias(self, side: str) -> bool:
        """Align 5M Gushtec Gold entries with H1/H4 macro trend structure."""
        try:
            from utils.mtf_confirmation import MTFConfirmation
            mtf_checker = MTFConfirmation()
            is_aligned, mtf_reason, _ = mtf_checker.check_higher_timeframe_bias(
                self.mcp, self.asset_id, side, self.symbol
            )
            if not is_aligned:
                logger.info(f"🚫 [GushtecEngine] {self.symbol} {side} blocked by MTF filter: {mtf_reason}")
                return False
        except Exception as e:
            logger.debug(f"[GushtecEngine] MTF check exception (failing open): {e}")
        return True

    async def _evaluate_cycle(self):
        if not self.is_enabled or self.balance_id is None:
            return

        # Weekend gate
        now_dt = datetime.now(timezone.utc)
        if (now_dt.weekday() == 4 and now_dt.hour >= 21) or now_dt.weekday() == 5 or (now_dt.weekday() == 6 and now_dt.hour < 22):
            return

        # Check active trade status first (always manage open positions regardless of session)
        if self.active_trade is not None:
            await self._manage_active_trade()
            return

        # London + NY session gate (07:00 - 17:00 UTC): skip Asian/late-night chop for new entries
        if not (7 <= now_dt.hour < 17):
            return

        df = self._fetch_15m_candles(count=60)
        if df is None or len(df) < 6:
            return

        # Completed bar is iloc[-2]; prior completed bar is iloc[-3]
        bar = df.iloc[-2]
        prev = df.iloc[-3]
        bar_time = str(bar["Time"])
        if bar_time and bar_time == self.last_evaluated_bar:
            return
        self.last_evaluated_bar = bar_time or None

        # Maintain rolling FVG state on each newly closed 15M bar
        if self.bull_top is None and self.bear_top is None:
            self._sync_fvg_from_history(df.iloc[:-1])  # up to -2

        bar_o = float(bar["Open"])
        bar_h = float(bar["High"])
        bar_l = float(bar["Low"])
        bar_c = float(bar["Close"])
        prev_o = float(prev["Open"])
        prev_c = float(prev["Close"])

        # Detect new FVG on completed bar (-2 vs -4)
        bar_2 = df.iloc[-4]
        if bar_l > float(bar_2["High"]) and (bar_l - float(bar_2["High"])) > self.fvg_threshold:
            self.bull_bot = float(bar_2["High"])
            self.bull_top = bar_l
        if bar_h < float(bar_2["Low"]) and (float(bar_2["Low"]) - bar_h) > self.fvg_threshold:
            self.bear_top = float(bar_2["Low"])
            self.bear_bot = bar_h

        # Check Long entry: retest bull FVG + red->green rejection close
        can_long = (
            self.bull_top is not None
            and self.bull_bot is not None
            and bar_l <= self.bull_top
            and bar_l > self.bull_bot
            and bar_c > bar_o
            and prev_c < prev_o
        )
        if can_long:
            sl = round(self.bull_bot, self.digits)
            risk_dist = bar_c - sl
            if risk_dist < self.min_risk_pts:
                logger.info(f"⏭️ [GushtecEngine] Skipped BUY @ {bar_c:.2f}: risk {risk_dist:.2f} < min {self.min_risk_pts:.2f}")
            elif self._passes_mtf_bias("BUY"):
                fvg_sz = float(self.bull_top - self.bull_bot)
                nn_ok, _ = nn_meta_filter.passes("GUSHTEC", df.iloc[:-1], "BUY", risk_dist, fvg_sz, self.mcp, self.asset_id)
                if not nn_ok:
                    self.bull_top = None
                    self.bull_bot = None
                    return
                tp = round(bar_c + risk_dist * self.rr_ratio, self.digits)
                self.bull_top = None
                self.bull_bot = None
                await self._execute_trade("BUY", bar_c, sl, tp)
                return

        # Check Short entry: retest bear FVG + green->red rejection close
        can_short = (
            self.bear_top is not None
            and self.bear_bot is not None
            and bar_h >= self.bear_bot
            and bar_h < self.bear_top
            and bar_c < bar_o
            and prev_c > prev_o
        )
        if can_short:
            sl = round(self.bear_top, self.digits)
            risk_dist = sl - bar_c
            if risk_dist < self.min_risk_pts:
                logger.info(f"⏭️ [GushtecEngine] Skipped SELL @ {bar_c:.2f}: risk {risk_dist:.2f} < min {self.min_risk_pts:.2f}")
            elif self._passes_mtf_bias("SELL"):
                fvg_sz = float(self.bear_top - self.bear_bot)
                nn_ok, _ = nn_meta_filter.passes("GUSHTEC", df.iloc[:-1], "SELL", risk_dist, fvg_sz, self.mcp, self.asset_id)
                if not nn_ok:
                    self.bear_top = None
                    self.bear_bot = None
                    return
                tp = round(bar_c - risk_dist * self.rr_ratio, self.digits)
                self.bear_top = None
                self.bear_bot = None
                await self._execute_trade("SELL", bar_c, sl, tp)
                return

        # Cleanup breached FVGs
        if self.bull_bot is not None and bar_l < self.bull_bot:
            self.bull_top = None
            self.bull_bot = None
        if self.bear_top is not None and bar_h > self.bear_top:
            self.bear_top = None
            self.bear_bot = None

        bull_str = f"{self.bull_bot:.2f}-{self.bull_top:.2f}" if self.bull_top is not None else "None"
        bear_str = f"{self.bear_bot:.2f}-{self.bear_top:.2f}" if self.bear_top is not None else "None"
        logger.info(f"🥇 [GushtecEngine] 5M Close {bar_c:.2f} | Bull FVG: {bull_str} | Bear FVG: {bear_str}")

    async def _execute_trade(self, side: str, entry: float, sl: float, tp: float):
        trade_lots = self.lots
        if getattr(self, "prop_guardian", None) and self.prop_guardian.is_enabled:
            open_pos = self.mcp.list_positions(balance_id=self.balance_id) or []
            allowed, reason, rec_lots = self.prop_guardian.can_execute_trade(
                symbol=self.symbol,
                current_open_count=len(open_pos),
                entry_price=entry,
                sl_price=sl,
            )
            if not allowed:
                logger.warning(f"🛡️ [PropFirm Guard] Gushtec {self.symbol} {side} skipped: {reason}")
                return
            if rec_lots > 0:
                trade_lots = rec_lots

        trade_lots = max(1.0, float(trade_lots))
        logger.info(f"⚡ [GushtecEngine] Executing {self.symbol} {side} @ {entry:.2f} | SL: {sl:.2f} | TP: {tp:.2f} | Lots: {trade_lots}")

        res = self.mcp.place_market_order(
            side=side.lower(),
            balance_id=self.balance_id,
            instrument_id=self.instrument_id,
            asset_id=self.asset_id,
            lots=trade_lots,
            leverage=self.leverage,
            stop_loss=sl,
            take_profit=tp,
            is_margin_isolated=True,
            keep_position_open=False,
        )
        pos_id = (
            res.get("position_id") or res.get("id") or res.get("order_id")
            if isinstance(res, dict) and not res.get("error")
            else None
        )
        if not pos_id:
            logger.warning(f"⚠️ [GushtecEngine] Order rejected: {res}")
            return

        order_id_str = str(res.get("order_id") or pos_id)
        resolved_pos_id = str(res.get("position_id") or res.get("id") or "")
        if not resolved_pos_id:
            try:
                await asyncio.sleep(1.5)
                positions = self.mcp.list_positions(balance_id=self.balance_id) or []
                for p in positions:
                    p_oid = str(p.get("order_id") or "")
                    p_sym = str(p.get("instrument_id") or p.get("active") or "")
                    if p_oid == order_id_str or (not p_oid and self.instrument_id in p_sym):
                        resolved_pos_id = str(p.get("id") or p.get("position_id") or "")
                        if resolved_pos_id:
                            break
            except Exception:
                pass

        track_id = resolved_pos_id or order_id_str
        self.active_trade = {
            "id": track_id,
            "order_id": order_id_str,
            "position_id": resolved_pos_id or None,
            "symbol": self.symbol,
            "side": side,
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "lots": trade_lots,
            "opened_at": time.time(),
        }
        try:
            self.ledger.record_open(
                position_id=track_id,
                symbol=self.symbol,
                side=side,
                lots=trade_lots,
                entry=entry,
                sl=sl,
                tp=tp,
                strategy="Gushtec",
            )
        except Exception:
            pass

        await self.notify_text(
            f"🥇 **GUSHTEC GOLD · {side} EXECUTED**\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"• **Entry:** `{entry:.2f}`  (`{trade_lots:.2f}L`)\n"
            f"• **Stop Loss:** `{sl:.2f}`\n"
            f"• **Take Profit:** `{tp:.2f}`  (`1:{self.rr_ratio:.1f} RR`)"
        )

    async def _manage_active_trade(self):
        if not self.active_trade:
            return
        pos_id = self.active_trade["id"]
        order_id = str(self.active_trade.get("order_id") or pos_id)
        positions = self.mcp.list_positions(balance_id=self.balance_id)
        if positions is None:
            return
        still_open = any(
            str(p.get("id") or "") in (pos_id, order_id)
            or str(p.get("position_id") or "") in (pos_id, order_id)
            or str(p.get("order_id") or "") == order_id
            for p in positions
        )
        if still_open:
            return

        # Position closed — settle PnL from history
        pnl_usd = 0.0
        reason = "closed"
        exit_px = 0.0
        try:
            hist = self.mcp.get_trade_history(balance_id=self.balance_id, limit=20) or []
            for h in hist:
                h_ids = {
                    str(h.get("id") or ""),
                    str(h.get("position_id") or ""),
                    str(h.get("order_id") or ""),
                }
                if pos_id in h_ids or order_id in h_ids:
                    pnl_usd = float(h.get("pnl") or h.get("profit") or 0.0)
                    reason = str(h.get("close_reason") or "closed")
                    exit_px = float(h.get("close_price") or h.get("exit_price") or 0.0)
                    break
        except Exception:
            pass

        if hasattr(self, "prop_guardian") and self.prop_guardian and pos_id not in self._seen_closed_ids:
            self._seen_closed_ids.add(pos_id)
            try:
                await self.prop_guardian.on_trade_closed(
                    symbol=self.symbol,
                    pnl_usd=pnl_usd,
                    side=self.active_trade["side"],
                    lots=self.active_trade["lots"],
                    reason=reason,
                )
            except Exception as e:
                logger.error(f"[GushtecEngine] PropFirm settlement error: {e}")

        try:
            self.ledger.record_close(
                position_id=pos_id,
                pnl=pnl_usd,
                exit_reason=reason,
                strategy_fallback="Gushtec",
            )
        except Exception:
            pass

        outcome = "WIN" if pnl_usd > 0.01 else ("LOSS" if pnl_usd < -0.01 else "BREAKEVEN")
        icon = "🟢" if pnl_usd > 0.01 else ("🔴" if pnl_usd < -0.01 else "⚪")
        exit_str = f" → `{exit_px:.2f}`" if exit_px else ""
        await self.notify_text(
            f"{icon} **GUSHTEC GOLD · {self.active_trade['side']} CLOSED ({outcome})**\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"• **PnL:** `{'+' if pnl_usd >= 0 else ''}${pnl_usd:.2f}`\n"
            f"• **Entry:** `{self.active_trade['entry']:.2f}`{exit_str}\n"
            f"• **Reason:** `{reason}`"
        )

        self.active_trade = None

    async def run_loop(self):
        logger.info(f"🥇 [GushtecEngine] Activated on {self.symbol} (5M FVG + Rejection Close | 1:{self.rr_ratio:.1f} RR)")
        while True:
            try:
                await self._evaluate_cycle()
            except Exception as e:
                if "Rate limited" in str(e):
                    logger.warning(f"⚠️ [GushtecEngine] Rate limited, retrying in 30s")
                    await asyncio.sleep(5)
                else:
                    logger.error(f"[GushtecEngine] Loop error: {e}")
            await asyncio.sleep(25)
