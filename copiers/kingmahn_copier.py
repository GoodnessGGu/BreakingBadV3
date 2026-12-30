"""
copiers/kingmahn_copier.py - Kingmahn's Tribe (The Tribe Archives) Signal Copier
Direct Gold (XAUUSD) signal parsing with Split-Order partial profit-taking,
milestone profit trailing (+30/+50/+100/+150 pips), and channel Breakeven / Scale-Out commands.
"""

import re
import time
import logging
import asyncio
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List
from copiers.base_copier import BaseCopier
from clients.forex_mcp_client import IQForexMCPClient
from gsheet_logger import gsheet_logger

logger = logging.getLogger("KingmahnCopier")

KINGMAHN_DEFAULT_CHANNEL = -1003552447402
GOLD_ASSET_ID   = 74
GOLD_INSTRUMENT = "mcfd.74"

class KingmahnParser:
    REJECT_KEYWORDS = [
        "performance", "archives", "testimonials", "investment",
        "starting with the amount", "im only interested", "hello panel",
        "book your ea", "serious clients", "giveaway"
    ]

    @staticmethod
    def parse_signal(text: str) -> Optional[Dict[str, Any]]:
        clean = text.strip()
        lower = clean.lower()

        # Reject pure commentary / promo chat
        if any(k in lower for k in KingmahnParser.REJECT_KEYWORDS) and not any(k in lower for k in ["buy gold", "sell gold", "gold buy", "gold sell"]):
            return None

        # Determine side
        side = None
        if re.search(r'\b(?:buy\s+gold|gold\s+buy)\b', lower) or (re.search(r'\bbuy\b', lower) and "gold" in lower):
            side = "BUY"
        elif re.search(r'\b(?:sell\s+gold|gold\s+sell)\b', lower) or (re.search(r'\bsell\b', lower) and "gold" in lower):
            side = "SELL"

        if not side:
            return None

        # Stop Loss
        sl_m = re.search(r'(?:stoploss|stop\s*loss|sl)[^\d\n\r]*([0-9]{4}(?:\.[0-9]+)?)', lower)
        if not sl_m:
            return None
        sl = float(sl_m.group(1))

        # Entry Range (@ 4316.00- 4323.00 or 4316 - 4323)
        ent_m = re.search(r'(?:@|entry|zone)?[^\d\n\r]*([0-9]{4}(?:\.[0-9]+)?)\s*[-\u2013\u2014]\s*([0-9]{4}(?:\.[0-9]+)?)', clean)
        emin, emax = None, None
        if ent_m:
            a, b = float(ent_m.group(1)), float(ent_m.group(2))
            emin, emax = min(a, b), max(a, b)

        # Take Profit levels (Take Profit 1: 4314.00, TP2: 4312.00, TP3: Open)
        tp1_m = re.search(r'(?:take\s*profit\s*1|tp\s*1)[^\d\n\r]*([0-9]{4}(?:\.[0-9]+)?)', lower)
        tp2_m = re.search(r'(?:take\s*profit\s*2|tp\s*2)[^\d\n\r]*([0-9]{4}(?:\.[0-9]+)?)', lower)
        tp3_m = re.search(r'(?:take\s*profit\s*3|tp\s*3)[^\d\n\r]*([0-9]{4}(?:\.[0-9]+)?)', lower)

        tp1 = float(tp1_m.group(1)) if tp1_m else None
        tp2 = float(tp2_m.group(1)) if tp2_m else None
        tp3 = float(tp3_m.group(1)) if tp3_m else None

        if not tp1:
            tp_all = re.findall(r'(?:take\s*profit|tp)[^\d\n\r]*([0-9]{4}(?:\.[0-9]+)?)', lower)
            if tp_all:
                tps = [float(x) for x in tp_all]
                tp1 = tps[0] if len(tps) > 0 else None
                tp2 = tps[1] if len(tps) > 1 else None

        return {
            "type": "SIGNAL",
            "side": side,
            "sl": sl,
            "tp1": tp1,
            "tp2": tp2,
            "tp3": tp3,
            "entry_min": emin,
            "entry_max": emax,
            "raw": text
        }

    @staticmethod
    def parse_instruction(text: str) -> Optional[Dict[str, Any]]:
        lower = text.lower()
        if any(k in lower for k in [
            "move sl to be", "set breakeven", "scale out 50%", "paid and protected",
            "switch to risk-free mode", "set stops to be", "secure your profits",
            "secure those gains", "hold with breakeven", "lock profit"
        ]):
            return {"type": "BREAKEVEN"}
        return None

class KingmahnCopier(BaseCopier):
    def __init__(self, mcp_client: IQForexMCPClient, channel_id: int = KINGMAHN_DEFAULT_CHANNEL,
                 lots: float = 1.0, leverage: int = 100, max_slippage: float = 4.0,
                 poll_interval: int = 15, enabled: bool = True):
        super().__init__("KingmahnTribe", channel_id, enabled)
        self.mcp = mcp_client
        self.lots = lots
        self.leverage = leverage
        self.max_slippage = max_slippage
        self.poll_interval = poll_interval

        self.balance_id: Optional[int] = None
        self.account_type = "training"
        self.open_positions: Dict[int, Dict] = {}
        self.processed_msg_ids = set()

    def set_balance(self, balance_id: int, account_type: str = "training"):
        self.balance_id = balance_id
        self.account_type = account_type

    def set_lots(self, lots: float):
        self.lots = max(0.01, round(float(lots), 2))
        logger.info(f"📊 [KingmahnTribe] Lot size set to: {self.lots}")

    def set_leverage(self, leverage: int):
        self.leverage = int(leverage)
        logger.info(f"⚡ [KingmahnTribe] Leverage set to: {self.leverage}x")

    def get_market_price(self) -> Dict[str, float]:
        try:
            candles = self.mcp.get_candles(asset_id=GOLD_ASSET_ID, size=60, count=2)
            if candles and len(candles) > 0:
                px = float(candles[-1].get("close", 0.0))
                if px > 0:
                    return {"buy": px, "sell": px, "mid": px}
        except Exception:
            pass

        try:
            p = self.mcp.calculate_order_size(
                asset_id=GOLD_ASSET_ID, balance_currency="USD",
                lots=max(1.0, self.lots), leverage=self.leverage
            )
            if isinstance(p, dict) and "buy_price" in p:
                buy = float(p.get("buy_price", 0.0))
                sell = float(p.get("sell_price", 0.0))
                return {"buy": buy, "sell": sell, "mid": (buy + sell) / 2}
        except Exception:
            pass
        return {"buy": 0.0, "sell": 0.0, "mid": 0.0}

    async def execute_signal(self, sig: Dict[str, Any], approved: bool = False):
        prices = self.get_market_price()
        side = sig["side"]
        exec_price = prices["buy"] if side == "BUY" else prices["sell"]

        if exec_price <= 0:
            logger.error("❌ [KingmahnTribe] Could not fetch market price.")
            return

        # Check for conflicting opposite position on Gold
        try:
            positions = self.mcp.list_positions(balance_id=self.balance_id)
            opp_side = "short" if side == "BUY" else "long"
            opp_pos = next((p for p in positions if p.get("asset_id") == GOLD_ASSET_ID and p.get("type", "").lower() == opp_side), None)
            if opp_pos:
                pos_id = opp_pos.get("position_id") or opp_pos.get("id")
                logger.warning(f"⚠️ [KingmahnTribe] Skipped {side} — An active {opp_side.upper()} position (#{pos_id}) already exists on Gold.")
                await self.notify(f"⚠️ [Gold Swing] Skipped {side} — Opposing {opp_side.upper()} position #{pos_id} already active on Gold.")
                return
        except Exception as e:
            logger.warning(f"[KingmahnTribe] Error checking open positions: {e}")

        # Slippage check against entry range if provided
        emin = sig.get("entry_min")
        emax = sig.get("entry_max")
        if emin and emax:
            if side == "BUY" and exec_price > (emax + self.max_slippage):
                logger.warning(f"⚠️ [KingmahnTribe] Market price {exec_price:.2f} slipped too far above entry max {emax:.2f}")
                await self.notify(f"⚠️ [Gold Swing] Skipped BUY — Price {exec_price:.2f} slipped > {self.max_slippage} above max entry {emax:.2f}")
                return
            elif side == "SELL" and exec_price < (emin - self.max_slippage):
                logger.warning(f"⚠️ [KingmahnTribe] Market price {exec_price:.2f} slipped too far below entry min {emin:.2f}")
                await self.notify(f"⚠️ [Gold Swing] Skipped SELL — Price {exec_price:.2f} slipped > {self.max_slippage} below min entry {emin:.2f}")
                return

        sl = sig["sl"]
        tp1 = sig.get("tp1") or round(exec_price + 4.50 if side == "BUY" else exec_price - 4.50, 2)
        tp2 = sig.get("tp2") or round(exec_price + abs(exec_price - sl) * 2.0, 2)

        orders_to_place = []
        # Respect broker min_quantity (1.0 for Gold CFD on IQ Option)
        min_qty = 1.0
        try:
            inst = self.mcp.get_instruments(GOLD_ASSET_ID)
            if inst and isinstance(inst, dict) and "instruments" in inst and len(inst["instruments"]) > 0:
                min_qty = float(inst["instruments"][0].get("min_quantity", 1.0))
        except Exception:
            min_qty = 1.0

        if self.lots >= (min_qty * 2.0):
            lot1 = round(self.lots / 2, 2)
            lot2 = round(self.lots - lot1, 2)
        else:
            # Enforce min_qty per leg so partial TP can always execute on broker
            lot1 = min_qty
            lot2 = min_qty

        orders_to_place.append({
            "tag": "TP1 Scalper (50%)",
            "lots": lot1,
            "sl": sl,
            "tp": tp1,
            "is_tp1": True
        })
        orders_to_place.append({
            "tag": "Macro Runner (50%)",
            "lots": lot2,
            "sl": sl,
            "tp": tp2,
            "is_tp1": False
        })

        range_desc = f"{emin:.2f} – {emax:.2f}" if emin and emax else f"~{exec_price:.2f}"
        plan_desc = "\n".join([f"  • {o['tag']}: `{o['lots']}`L | TP: `{o['tp']:.2f}`" for o in orders_to_place])
        msg = (
            f"⚡ **[KINGMAHN SIGNAL] {side} @ ~{exec_price:.2f}**\n\n"
            f"• Entry : `{exec_price:.2f}` (Range: `{range_desc}`)\n"
            f"• SL    : `{sl:.2f}`\n"
            f"• Orders:\n{plan_desc}"
        )
        await self.notify(msg)

        # Prop Firm Guardian Gatekeeper
        if getattr(self, "prop_guardian", None) and self.prop_guardian.is_enabled:
            open_pos = self.mcp.list_positions(balance_id=self.balance_id) or []
            allowed, reason, rec_lots = self.prop_guardian.can_execute_trade("XAUUSD", len(open_pos))
            if not allowed:
                logger.warning(f"🛡️ [PropFirm Guard] Kingmahn trade rejected: {reason}")
                await self.notify(f"🛡️ **[PROP FIRM GUARD] Gold Trade Skipped**\n\nReason: {reason}")
                return

        if not approved:
            summary = (
                f"Asset: `XAUUSD` | Side: `{side}`\n"
                f"SL: `{sig.get('sl', 0):.2f}`"
            )
            allowed = await self.check_execution_approval(
                summary,
                lambda s=sig: self.execute_signal(s, approved=True),
            )
            if not allowed:
                return

        for o in orders_to_place:
            res = self.mcp.place_market_order(
                side=side.lower(),
                balance_id=self.balance_id,
                instrument_id=GOLD_INSTRUMENT,
                asset_id=GOLD_ASSET_ID,
                lots=o["lots"],
                leverage=self.leverage,
                stop_loss=o["sl"],
                take_profit=o["tp"],
                is_margin_isolated=True,
                keep_position_open=False
            )

            if "order_id" in res:
                order_id = res["order_id"]
                logger.info(f"✅ [KingmahnTribe] {o['tag']} placed! ID: #{order_id}")
                self.open_positions[order_id] = {
                    "order_id": order_id,
                    "position_id": None,
                    "tag": o["tag"],
                    "is_tp1": o["is_tp1"],
                    "lots": o["lots"],
                    "side": side,
                    "entry_price": exec_price,
                    "sl": o["sl"],
                    "initial_sl": o["sl"],
                    "tp": o["tp"],
                    "moved_to_be": False,
                    "trailing_stage": 0,
                    "opened_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                await self.notify(f"✅ **[GOLD SWING EXECUTED] #{order_id} {side} {o['lots']}L @ {exec_price:.2f}**")
                asyncio.create_task(self._monitor_position(order_id))
            else:
                logger.error(f"❌ [KingmahnTribe] {o['tag']} failed: {res}")
                await self.notify(f"❌ **[GOLD SWING FAILED] {o['tag']}**: {res.get('error', res)}")

    async def trigger_manual_breakeven(self, reason: str = "Channel Broadcast"):
        """Shifts all active Kingmahn positions to Breakeven."""
        if not self.open_positions:
            logger.debug("[KingmahnTribe] No active positions open to apply Breakeven. Ignoring.")
            return

        prices = self.get_market_price()
        mid = prices.get("mid", 0.0)

        for order_id, pos in list(self.open_positions.items()):
            pos_id = pos.get("position_id")
            if not pos_id:
                pos["pending_be"] = True
                continue
            if pos.get("moved_to_be"):
                continue

            side = pos["side"]
            entry = pos["entry_price"]

            # Require at least +8.0 pips ($0.80 on Gold) profit distance before moving SL to BE
            profit_dist = (mid - entry) if side == "BUY" else (entry - mid)
            if mid > 0 and profit_dist < 0.80:
                logger.info(f"⏳ [KingmahnTribe] Position #{pos_id} profit distance (${profit_dist:.2f} / {profit_dist*10:.1f} pips) < $0.80 (8 pips). Arming pending BE.")
                pos["pending_be"] = True
                continue

            # +0.25 buffer covers broker spread/commissions while staying clear of market price
            be_buf = 0.25
            be_level = round(entry + be_buf if side == "BUY" else entry - be_buf, 2)

            # Ensure distance to current price is at least 0.50 to avoid immediate broker stopout / stop-level rejection
            dist_to_market = abs(mid - be_level)
            if dist_to_market < 0.50:
                logger.info(f"⏳ [KingmahnTribe] Distance to market price (${dist_to_market:.2f}) too close to new SL. Waiting for profit expansion.")
                pos["pending_be"] = True
                continue

            logger.info(f"🛡️ [Kingmahn BREAKEVEN] ({reason}) Moving SL to {be_level} for #{pos_id}")
            res = self.mcp.change_position_stop_loss(position_id=pos_id, level=be_level, balance_id=self.balance_id, endpoint="cfd")
            if not res.get("error"):
                pos["sl"] = be_level
                pos["moved_to_be"] = True
                pos["pending_be"] = False
                pos["trailing_stage"] = max(pos.get("trailing_stage", 0), 2)
                await self.notify(
                    f"🛡️ **[BREAKEVEN ACTIVATED] #{pos_id} ({side})**\n\n"
                    f"• Trigger: {reason}\n"
                    f"• Trade is now Risk-Free! SL shifted to: `{be_level:.2f}`"
                )
            else:
                logger.warning(f"⚠️ [KingmahnTribe] Failed to set BE on #{pos_id}: {res.get('error')}. Retrying when price progresses.")
                pos["pending_be"] = True

    async def _monitor_position(self, order_id: int):
        """Monitors active Kingmahn trade with pip milestone scaling, breakeven, and profit trailing."""
        await asyncio.sleep(5)
        pos = self.open_positions.get(order_id)
        if not pos:
            return

        resolved = False
        for _ in range(8):
            if pos.get("position_id"):
                resolved = True
                break
            try:
                positions = self.mcp.list_positions(balance_id=self.balance_id)
                assigned_pos_ids = {p.get("position_id") for oid, p in self.open_positions.items() if oid != order_id and p.get("position_id")}
                for p in positions:
                    if p.get("asset_id") == GOLD_ASSET_ID:
                        p_id = p.get("position_id") or p.get("id")
                        if p_id in assigned_pos_ids:
                            continue
                        p_tp = float(p.get("take_profit", 0) or p.get("tp", 0) or 0)
                        if p_tp > 0 and abs(p_tp - pos["tp"]) < 0.2:
                            pos["position_id"] = p_id
                            resolved = True
                            break
                        elif not pos.get("position_id"):
                            pos["position_id"] = p_id
                            resolved = True
            except Exception as e:
                logger.warning(f"[KingmahnTribe] Position lookup error: {e}")
            if not pos.get("position_id"):
                await asyncio.sleep(4)

        if not resolved or not pos.get("position_id"):
            logger.warning(f"⚠️ [KingmahnTribe] Order #{order_id} failed to map to an active position. Pruning from tracking.")
            self.open_positions.pop(order_id, None)
            return

        pos_id = pos.get("position_id")
        side = pos["side"]
        entry = pos["entry_price"]
        sl = pos["initial_sl"]
        tp = pos.get("tp")
        risk_dist = abs(entry - sl)
        tag = pos.get("tag", "Standard")

        # Firmly attach SL and TP if not already bound by broker
        if pos_id:
            try:
                if sl and sl > 0:
                    self.mcp.change_position_stop_loss(position_id=pos_id, level=sl, endpoint="cfd")
                if tp and tp > 0:
                    self.mcp.change_position_take_profit(position_id=pos_id, level=tp, endpoint="cfd")
            except Exception as e:
                logger.warning(f"[KingmahnTribe] Notice setting post-fill SL/TP on #{pos_id}: {e}")

        logger.info(f"🛡️ [KingmahnTribe] Monitoring position #{pos_id or order_id} ({tag}) with milestone trailing & Breakeven.")

        # If a breakeven instruction was received before position_id resolved, execute immediately
        if pos.get("pending_be") and not pos.get("moved_to_be"):
            logger.info(f"⚡ [KingmahnTribe] Executing pending Breakeven for newly resolved position #{pos_id}")
            await self.trigger_manual_breakeven("Pending Channel BE")

        while order_id in self.open_positions:
            await asyncio.sleep(self.poll_interval)
            try:
                open_positions = self.mcp.list_positions(balance_id=self.balance_id)
                if open_positions is None:
                    logger.warning(f"⚠️ [KingmahnTribe] list_positions failed (rate-limited / error) - keeping position #{pos_id or order_id} active")
                    continue
                is_still_open = False
                if pos_id:
                    is_still_open = any(str(p.get("position_id") or p.get("id")) == str(pos_id) for p in open_positions)
                else:
                    is_still_open = any(p.get("asset_id") == GOLD_ASSET_ID for p in open_positions)
            except Exception as e:
                logger.warning(f"[KingmahnTribe] Error listing positions: {e}")
                continue

            if not is_still_open:
                logger.info(f"📊 [KingmahnTribe] Position #{pos_id or order_id} ({tag}) closed! Resolving settlement...")
                is_tp1 = pos.get("is_tp1", False)
                await self._log_trade_closure(order_id)
                self.open_positions.pop(order_id, None)

                # IF TP1 SCALPER CLOSED: Automatically move runner(s) to Breakeven
                if is_tp1:
                    for sibling_oid, sibling_pos in list(self.open_positions.items()):
                        if not sibling_pos.get("is_tp1") and not sibling_pos.get("moved_to_be"):
                            logger.info(f"🏆 [Kingmahn TP1 Banked] Moving sibling Runner #{sibling_pos.get('position_id') or sibling_oid} to Breakeven!")
                            sibling_pos["pending_be"] = True
                            await self.trigger_manual_breakeven("TP1 Scalper Closed — Shift Runner to Breakeven")
                break

            # Check if pending channel breakeven can now be satisfied
            if pos.get("pending_be") and not pos.get("moved_to_be"):
                await self.trigger_manual_breakeven("Pending Channel BE")

            if pos_id:
                prices = self.get_market_price()
                mid = prices["mid"]
                if mid > 0:
                    gain = (mid - entry) if side == "BUY" else (entry - mid)
                    gain_pips = gain * 10.0
                    stage = pos.get("trailing_stage", 0)

                    # Stage 1: +30 Pips ($3.00) -> Cut risk by 50%
                    if gain_pips >= 30.0 and stage < 1:
                        half_risk_sl = round(entry - (risk_dist * 0.5) if side == "BUY" else entry + (risk_dist * 0.5), 2)
                        res = self.mcp.change_position_stop_loss(position_id=pos_id, level=half_risk_sl, endpoint="cfd")
                        if not res.get("error"):
                            pos["sl"] = half_risk_sl
                            pos["trailing_stage"] = 1
                            logger.info(f"🛡️ [Kingmahn +30 Pips] Risk cut 50% on #{pos_id}! SL: {half_risk_sl}")
                            await self.notify(
                                f"🛡️ **[RISK DEFENSE +30 PIPS] #{pos_id} ({tag})**\n\n"
                                f"• Risk reduced by 50% | New SL: `{half_risk_sl:.2f}`"
                            )

                    # Stage 2: +50 Pips ($5.00) or 1.0R -> Move to Breakeven (+0.25 buffer)
                    if (gain_pips >= 50.0 or gain >= risk_dist) and stage < 2:
                        be_buf = 0.25
                        be_level = round(entry + be_buf if side == "BUY" else entry - be_buf, 2)
                        res = self.mcp.change_position_stop_loss(position_id=pos_id, level=be_level, endpoint="cfd")
                        if not res.get("error"):
                            pos["sl"] = be_level
                            pos["moved_to_be"] = True
                            pos["trailing_stage"] = 2
                            logger.info(f"🛡️ [Kingmahn +50 Pips / 1R] Breakeven activated on #{pos_id}! SL: {be_level}")
                            await self.notify(
                                f"🛡️ **[BREAKEVEN +50 PIPS] #{pos_id} ({tag})**\n\n"
                                f"• Trade is now Risk-Free! SL shifted to: `{be_level:.2f}`"
                            )

                    # Stage 3: +100 Pips ($10.00) -> Lock in +50 Pips profit
                    if gain_pips >= 100.0 and stage < 3:
                        lock_50 = round(entry + 5.00 if side == "BUY" else entry - 5.00, 2)
                        res = self.mcp.change_position_stop_loss(position_id=pos_id, level=lock_50)
                        if not res.get("error"):
                            pos["sl"] = lock_50
                            pos["trailing_stage"] = 3
                            logger.info(f"💰 [Kingmahn +100 Pips] Secured +50 Pips on #{pos_id}! SL: {lock_50}")
                            await self.notify(
                                f"🔒 **[PROFIT LOCK +100 PIPS] #{pos_id} ({tag})**\n\n"
                                f"• Secured +50 Pips profit! New SL: `{lock_50:.2f}`"
                            )

                    # Stage 4: +150 Pips ($15.00) -> Lock in +100 Pips profit
                    if gain_pips >= 150.0 and stage < 4:
                        lock_100 = round(entry + 10.00 if side == "BUY" else entry - 10.00, 2)
                        res = self.mcp.change_position_stop_loss(position_id=pos_id, level=lock_100)
                        if not res.get("error"):
                            pos["sl"] = lock_100
                            pos["trailing_stage"] = 4
                            logger.info(f"💰 [Kingmahn +150 Pips] Secured +100 Pips on #{pos_id}! SL: {lock_100}")
                            await self.notify(
                                f"🔒 **[PROFIT LOCK +150 PIPS] #{pos_id} ({tag})**\n\n"
                                f"• Secured +100 Pips profit! New SL: `{lock_100:.2f}`"
                            )

                    # Stage 5: +200+ Pips ($20.00+) -> Dynamic 60 Pip Trailing Stop
                    if gain_pips >= 200.0:
                        trail_sl = round(mid - 6.00 if side == "BUY" else mid + 6.00, 2)
                        current_sl = pos.get("sl", sl)
                        should_update = (trail_sl > current_sl + 0.80) if side == "BUY" else (trail_sl < current_sl - 0.80)
                        if should_update:
                            res = self.mcp.change_position_stop_loss(position_id=pos_id, level=trail_sl)
                            if not res.get("error"):
                                pos["sl"] = trail_sl
                                pos["trailing_stage"] = 5
                                logger.info(f"🎯 [Kingmahn Trailing Stop] Trailing SL updated to {trail_sl:.2f} on #{pos_id}")

    async def _log_trade_closure(self, order_id: int, reason_override: Optional[str] = None):
        pos = self.open_positions.get(order_id, {})
        pos_id = pos.get("position_id")
        tag = pos.get("tag", "Standard")
        side = pos.get("side", "BUY")
        lots = pos.get("lots", self.lots)
        entry_px = pos.get("entry_price", 0.0)
        tp = pos.get("tp", 0.0)
        sl = pos.get("sl", 0.0)

        pnl = 0.0
        exit_px = 0.0
        reason = reason_override or "closed"

        for attempt in range(3):
            try:
                history = self.mcp.get_trade_history(balance_id=self.balance_id, limit=15) or []
                matched = next(
                    (h for h in history if 
                     (pos_id and str(h.get("position_id")) == str(pos_id)) or
                     (pos_id and str(h.get("order_id")) == str(pos_id)) or
                     (pos_id and str(h.get("id")) == str(pos_id)) or
                     (str(h.get("order_id")) == str(order_id)) or
                     (not pos_id and h.get("asset_id") == GOLD_ASSET_ID)),
                    None
                )
                if matched:
                    pnl = float(matched.get("pnl", 0.0))
                    exit_px = float(matched.get("close_price", matched.get("exit_price", 0.0)))
                    reason = reason_override or matched.get("close_reason", reason)
                    break
            except Exception as e:
                logger.warning(f"[KingmahnTribe] Trade history lookup error (attempt {attempt+1}): {e}")
            if attempt < 2:
                await asyncio.sleep(0.8)

        if exit_px == 0.0:
            prices = self.get_market_price()
            exit_px = prices.get("mid", entry_px)

        pnl_str = f"+${pnl:.2f}" if pnl >= 0 else f"-${abs(pnl):.2f}"
        if pnl > 0:
            header_line = f"🏆 [GOLD SWING WON] {tag} {pnl_str}"
        elif pnl == 0:
            header_line = f"🛡️ [BREAKEVEN ACTIVATED] {tag} $0.00"
        else:
            header_line = f"❌ [GOLD SWING CLOSED] {tag} {pnl_str}"

        # 1. Dispatch Telegram Settlement Notification IMMEDIATELY
        await self.notify(
            f"{header_line}\n\n"
            f"• Side: {side} ({lots} Lots)\n"
            f"• Entry: {entry_px:.2f}\n"
            f"• Exit: {exit_px:.2f}\n"
            f"• Net PnL: {pnl_str}\n"
            f"• Reason: {reason}"
        )

        # 2. Async non-blocking Google Sheets log in background
        try:
            bal = self.mcp.get_training_balance() if self.account_type == "training" else self.mcp.get_real_balance()
            eq = bal.get("equity", 0.0) if bal else 0.0
            trade_payload = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "asset": f"Kingmahn Tribe Gold ({tag})",
                "side": side,
                "lots": lots,
                "entry_price": entry_px,
                "stop_loss": sl,
                "take_profit": tp,
                "exit_price": exit_px,
                "pnl": pnl,
                "pips": round(abs(exit_px - entry_px) * 10, 1) if exit_px else 0.0,
                "risk_reward": "Kingmahn Tribe Signal",
                "exit_reason": reason,
                "position_id": pos_id or order_id,
                "balance_equity": eq
            }
            asyncio.create_task(asyncio.to_thread(gsheet_logger.log_forex_margin_trade, trade_payload))
        except Exception as e:
            logger.warning(f"[KingmahnTribe] GSheet background dispatch error: {e}")

    async def handle_message(self, text: str, message_id: int, event: Any = None, msg_date: Any = None, is_startup_scan: bool = False):
        if not self.is_enabled:
            return
        if message_id in self.processed_msg_ids:
            return
        self.processed_msg_ids.add(message_id)

        # 1. Check message freshness for instant market execution
        if msg_date:
            try:
                now_utc = datetime.now(timezone.utc)
                msg_utc = msg_date if msg_date.tzinfo else msg_date.replace(tzinfo=timezone.utc)
                age_sec = (now_utc - msg_utc).total_seconds()
                if age_sec > 300:
                    logger.info(f"⏰ [KingmahnTribe] Skipped historical signal #{message_id} ({int(age_sec)}s old during lookback)")
                    return
            except Exception as e:
                logger.warning(f"[KingmahnTribe] Error checking message date: {e}")

        # 2. Check for Breakeven instructions
        inst = KingmahnParser.parse_instruction(text)
        if inst and inst["type"] == "BREAKEVEN":
            logger.info("📢 [KingmahnTribe] Received Secure Profit / Breakeven command from channel!")
            await self.trigger_manual_breakeven(reason="Channel Broadcast")
            return

        # 3. Check for trade signal
        sig = KingmahnParser.parse_signal(text)
        if sig and sig.get("type") == "SIGNAL":
            logger.info(f"🎯 [KingmahnTribe] New signal parsed: {sig['side']} | SL: {sig['sl']} | TP1: {sig['tp1']} | TP2: {sig['tp2']}")
            await self.execute_signal(sig)

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "enabled": self.is_enabled,
            "channel_id": self.channel_id,
            "open_positions_count": len(self.open_positions)
        }
