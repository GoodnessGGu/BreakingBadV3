"""
copiers/academia_copier.py - Academia do Trader Blitz Options Copier

Parses daily scheduled signal lists and live signal alerts from the
"Academia do Trader⚡" Telegram channel (Portuguese / BRT UTC-3 format)
and executes them as Blitz Options via IQBlitzMCPClient with smart
Martingale management (G1 cap, >=82% payout gate, cross-trade recovery).
"""

import re
import logging
import asyncio
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
import pytz

from clients.blitz_mcp_client import IQBlitzMCPClient
from copiers.polycarp_copier import PolycarpCopier, PolycarpSignalParser

logger = logging.getLogger("AcademiaCopier")

CURRENCIES = r"(?:EUR|USD|GBP|JPY|AUD|NZD|CAD|CHF|THB|BRL|TRY|PLN|IDR|SAR|VND|MXN|COP)"

# Matches formats like:
#   09:35 ⬆️ USDCAD CALL 5m
#   09:30 🔴 GBPUSD PUT 5m
#   08:40 AUDUSD PUT
#   • 09:00 - USD/CAD - CALL (M5)
SIGNAL_LINE_RE = re.compile(
    rf"(?:^|\s)(\d{{1,2}}:\d{{2}})(?:[\s\W_]*?)"
    rf"({CURRENCIES}\s*/?\s*{CURRENCIES})"
    rf"(?:[\s\W_]*?(\(?OTC\)?))?"
    rf"(?:[\s\W_]*?M?(\d{{1,2}})\s*(?:m|min)\b)?"
    rf"[\s\W_]*?"
    rf"(CALL|PUT|COMPRA|VENDA|BUY|SELL)\b"
    rf"(?:[\s\W_]*?M?(\d{{1,2}})\s*(?:m|min)\b)?",
    re.IGNORECASE,
)


class AcademiaSignalParser:
    TZ_BRT = pytz.timezone("America/Sao_Paulo")

    @staticmethod
    def is_result_recap(text: str) -> bool:
        upper = text.upper()
        return (
            "RESULTADO" in upper
            or "ASSERTIVIDADE" in upper
            or "WIN-G" in upper
            or "✅" in text
            or "❌" in text
        )

    @staticmethod
    def is_signal_list_header(text: str) -> bool:
        upper = text.upper()
        times = re.findall(r"\b\d{1,2}:\d{2}\b", text)
        return ("SINAIS" in upper or "LISTA" in upper) or len(times) >= 2

    @staticmethod
    def parse_signal_list(
        text: str,
        expiry_mins: int = 5,
        default_tz: str = "America/Sao_Paulo",
    ) -> List[Dict[str, Any]]:
        if not text or AcademiaSignalParser.is_result_recap(text):
            return []

        try:
            tz = pytz.timezone(default_tz)
        except Exception:
            tz = AcademiaSignalParser.TZ_BRT
        now_tz = datetime.now(tz)

        # Optional explicit date header like 📅 30/12/2026 or 30/12
        base_date = now_tz.date()
        date_m = re.search(r"(\d{2})/(\d{2})(?:/(\d{4}))?", text)
        if date_m:
            try:
                day = int(date_m.group(1))
                month = int(date_m.group(2))
                year = int(date_m.group(3)) if date_m.group(3) else now_tz.year
                base_date = datetime(year, month, day).date()
            except ValueError:
                pass

        # Header timeframe override (e.g., M5, M1, M15, 5 min)
        default_exp = expiry_mins
        tf_m = re.search(r"\bM(\d{1,2})\b|\b(\d{1,2})\s*(?:min|minutos?)\b", text, re.IGNORECASE)
        if tf_m:
            tf_val = int(tf_m.group(1) or tf_m.group(2))
            if tf_val in (1, 2, 3, 5, 15):
                default_exp = tf_val

        parsed: List[Dict[str, Any]] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            m = SIGNAL_LINE_RE.search(line)
            if not m:
                continue

            hhmm = m.group(1)
            hr, mn = [int(x) for x in hhmm.split(":")]
            if hr > 23 or mn > 59:
                continue

            raw_pair = re.sub(r"[^A-Z]", "", m.group(2).upper())
            if len(raw_pair) != 6:
                continue
            otc = bool(m.group(3)) or ("OTC" in line.upper())
            pair = f"{raw_pair[:3]}/{raw_pair[3:]} (OTC)" if otc else f"{raw_pair[:3]}/{raw_pair[3:]}"

            line_exp = default_exp
            exp_group = m.group(4) or m.group(6)
            if exp_group and int(exp_group) in (1, 2, 3, 5, 15):
                line_exp = int(exp_group)

            raw_dir = m.group(5).upper()
            direction = "call" if raw_dir in ("CALL", "COMPRA", "BUY") else "put"

            try:
                entry_dt = tz.localize(
                    datetime(base_date.year, base_date.month, base_date.day, hr, mn, 0)
                )
            except Exception:
                continue

            # If no explicit date header and time is >12h behind, assume next day
            if not date_m and (now_tz - entry_dt).total_seconds() > 43200:
                entry_dt += timedelta(days=1)

            parsed.append({
                "pair": pair,
                "direction": direction,
                "expiry_mins": line_exp,
                "expiry_secs": line_exp * 60,
                "entry_time": entry_dt,
                "raw": line,
            })
        return parsed


class AcademiaCopier(PolycarpCopier):
    def __init__(
        self,
        blitz_mcp: IQBlitzMCPClient,
        channel_id: int = 0,
        stake_amount: float = 2.0,
        max_gales: int = 1,
        martingale_multiplier: float = 2.2,
        min_recovery_payout: int = 82,
        enabled: bool = True,
        channel_title_match: str = "Academia do Trader",
    ):
        super().__init__(
            blitz_mcp=blitz_mcp,
            channel_id=channel_id,
            stake_amount=stake_amount,
            max_gales=max_gales,
            martingale_multiplier=martingale_multiplier,
            enabled=enabled,
        )
        self.name = "AcademiaDoTrader"
        self.channel_title_match = channel_title_match
        self.min_recovery_payout = int(min_recovery_payout)
        self.pending_recovery_units: int = 0
        self.scheduled_keys: set = set()
        self._scheduled_tasks: List[asyncio.Task] = []

    async def handle_message(
        self,
        text: str,
        message_id: int,
        event: Any = None,
        msg_date: Any = None,
        is_startup_scan: bool = False,
    ):
        if not self.is_enabled:
            return
        if message_id in self.processed_msg_ids:
            return
        self.processed_msg_ids.add(message_id)

        if AcademiaSignalParser.is_result_recap(text):
            return

        # 1. Batch signal list (e.g. "⚡ SINAIS IQ OPTION M5 – 30/12/2026")
        signals = AcademiaSignalParser.parse_signal_list(text)
        if signals:
            now_utc = datetime.now(pytz.UTC)
            queued = 0
            upcoming: List[Dict[str, Any]] = []
            for sig in signals:
                entry_utc = sig["entry_time"].astimezone(pytz.UTC)
                delay = (entry_utc - now_utc).total_seconds()
                if delay < -60 or delay > 86400:
                    continue
                dedup_key = f"{sig['pair']}|{sig['direction']}|{entry_utc.strftime('%Y-%m-%d %H:%M')}"
                if dedup_key in self.scheduled_keys:
                    continue
                self.scheduled_keys.add(dedup_key)
                queued += 1
                upcoming.append(sig)
                self._scheduled_tasks.append(
                    asyncio.create_task(self._wait_and_execute(sig, delay))
                )

            if queued > 0:
                first_sig = upcoming[0]
                logger.info(
                    f"📅 [Academia] Queued {queued}/{len(signals)} scheduled "
                    f"{first_sig['expiry_mins']}m signals (first @ {first_sig['entry_time'].strftime('%H:%M BRT')})"
                )
                await self.notify(
                    f"📅 **[ACADEMIA DO TRADER] Queued {queued} Signals**\n"
                    f"• Expiry: `{first_sig['expiry_mins']}m` | Base Stake: `${self.stake_amount:.2f}`\n"
                    f"• Smart Martingale: `G{self.max_gales} cap` + `≥{self.min_recovery_payout}%` payout gate\n"
                    f"• Next Entry: `{first_sig['entry_time'].strftime('%H:%M BRT')}` ({first_sig['pair']} {first_sig['direction'].upper()})"
                )
            else:
                logger.info(f"📅 [Academia] Parsed {len(signals)} signals in list, all already expired (>60s past).")
            return

        # Prevent multi-line lists from falling through into single-signal immediate execution!
        if AcademiaSignalParser.is_signal_list_header(text):
            logger.warning(f"⚠️ [Academia] Detected signal list header but parsed 0 lines. Sample: {text[:250]!r}")
            return

        # 2. Fallback: single live signal alert (do not execute old startup messages)
        if is_startup_scan:
            return
        if PolycarpSignalParser.is_signal_message(text):
            sig = PolycarpSignalParser.parse_signal(text, default_tz="America/Sao_Paulo")
            if sig:
                logger.info(f"📨 [Academia] Live Signal: {sig['pair']} {sig['direction'].upper()} ({sig['expiry_mins']}m)")
                asyncio.create_task(self.schedule_and_execute(sig, gale_level=0))

    async def _wait_and_execute(self, sig: Dict[str, Any], delay: float):
        if delay > 0:
            await asyncio.sleep(delay)
        if not self.is_enabled:
            return
        exec_sig = dict(sig)
        exec_sig["entry_time"] = None
        await self.schedule_and_execute(exec_sig, gale_level=0)

    async def schedule_and_execute(self, sig: Dict[str, Any], gale_level: int = 0, approved: bool = False):
        pair = sig["pair"]
        direction = sig["direction"]
        expiry_secs = int(sig.get("expiry_secs") or 300)

        # Smart stake: apply cross-trade recovery step (+50% per pending unit, capped at 2 units) on fresh G0
        if gale_level == 0 and self.pending_recovery_units > 0:
            boost = 1.0 + 0.5 * min(2, self.pending_recovery_units)
            stake = round(self.stake_amount * boost, 2)
        else:
            stake = round(self.stake_amount * (self.martingale_multiplier ** gale_level), 2)

        asset = self.blitz.find_asset(pair)
        if not asset:
            logger.error(f"❌ [Academia] Asset not found in Blitz MCP for '{pair}'")
            return

        asset_id = asset.get("asset_id")
        profit_percent = int(asset.get("profit_percent", 80) or 80)
        is_open = asset.get("is_open", False)
        avail_expirations = asset.get("expiration_sizes_seconds") or [300]

        if not is_open:
            logger.warning(f"⚠️ [Academia] Asset {pair} (ID: {asset_id}) is currently CLOSED.")
            return

        # Payout gate on Martingale recovery steps
        if gale_level > 0 and profit_percent < self.min_recovery_payout:
            self.pending_recovery_units = min(3, self.pending_recovery_units + 1)
            logger.info(
                f"🛡️ [Academia] Skipping Gale {gale_level} on {pair}: payout {profit_percent}% < {self.min_recovery_payout}%. "
                f"Carrying recovery to next 82%+ signal."
            )
            await self.notify(
                f"🛡️ **[ACADEMIA SMART GUARD] Gale {gale_level} Deferred**\n"
                f"• `{pair}` payout `{profit_percent}%` < `{self.min_recovery_payout}%`.\n"
                f"• Carrying recovery step to next high-payout signal."
            )
            return

        chosen_exp = expiry_secs if expiry_secs in avail_expirations else min(avail_expirations, key=lambda x: abs(x - expiry_secs))

        if gale_level == 0 and not approved:
            summary = (
                f"Asset: `{pair}` ({asset.get('name')})\n"
                f"Direction: `{direction.upper()}`\n"
                f"Stake: `${stake:.2f}` · Payout: `{profit_percent}%` · Expiry: `{chosen_exp}s`"
            )
            exec_sig = dict(sig)
            exec_sig["entry_time"] = None
            allowed = await self.check_execution_approval(
                summary,
                lambda s=exec_sig: self.schedule_and_execute(s, gale_level=0, approved=True),
            )
            if not allowed:
                return

        gale_tag = f" [Gale {gale_level}]" if gale_level > 0 else ""
        logger.info(f"🚀 [Academia] Executing {pair} {direction.upper()} ${stake:.2f} ({chosen_exp}s){gale_tag}")
        res = self.blitz.place_trade(
            balance_id=self.balance_id,
            asset_id=asset_id,
            direction=direction,
            amount=stake,
            profit_percent=profit_percent,
            expiration_size=chosen_exp,
        )
        if "position_id" in res:
            pos_id = res["position_id"]
            self.open_trades[pos_id] = {
                "position_id": pos_id,
                "asset_id": asset_id,
                "pair": pair,
                "direction": direction,
                "amount": stake,
                "profit_percent": profit_percent,
                "expiration_size": chosen_exp,
                "gale_level": gale_level,
                "sig": sig,
            }
            await self.notify(
                f"✅ **[ACADEMIA OPENED] #{pos_id} {pair} {direction.upper()}{gale_tag}**\n"
                f"• Stake: `${stake:.2f}` · Payout: `{profit_percent}%` · Expiry: `{chosen_exp}s`"
            )
            asyncio.create_task(self._monitor_academia_settlement(pos_id, chosen_exp, gale_level))
        else:
            logger.error(f"❌ [Academia] Trade failed: {res}")

    async def _monitor_academia_settlement(self, pos_id: int, exp_secs: int, gale_level: int = 0):
        await asyncio.sleep(exp_secs + 4)
        trade = None
        for _ in range(3):
            try:
                history = self.blitz.get_trade_history(limit=15, use_cache=False)
                trade = next((h for h in history if h.get("position_id") == pos_id), None)
                if trade:
                    break
            except Exception:
                pass
            await asyncio.sleep(2)

        info = self.open_trades.pop(pos_id, {})
        pair = info.get("pair", "Blitz")
        direction = info.get("direction", "call")
        sig = info.get("sig", {"pair": pair, "direction": direction, "expiry_secs": exp_secs, "expiry_mins": exp_secs // 60})
        if not trade:
            return

        res_str = str(trade.get("result", "")).lower()
        profit = float(trade.get("profit", 0.0))
        is_win = (res_str == "win" or profit > 0)
        gale_label = f" (Gale {gale_level})" if gale_level > 0 else ""

        if is_win:
            self.pending_recovery_units = max(0, self.pending_recovery_units - 1)
            await self.notify(
                f"🏆 **[ACADEMIA WIN{gale_label}] +${profit:.2f}**\n"
                f"• `{pair}` `{direction.upper()}` (`#{pos_id}`)"
            )
        elif gale_level < self.max_gales:
            next_gale = gale_level + 1
            await self.notify(
                f"🔄 **[ACADEMIA RECOVERY — G{next_gale}/{self.max_gales}]**\n"
                f"• Loss on `{pair}`{gale_label} (`-${abs(profit):.2f}`), evaluating Gale {next_gale}..."
            )
            asyncio.create_task(self.schedule_and_execute(sig, gale_level=next_gale, approved=True))
        else:
            self.pending_recovery_units = min(3, self.pending_recovery_units + 1)
            await self.notify(
                f"🛡️ **[ACADEMIA G{self.max_gales} CAP HIT] {pair}**\n"
                f"• Stopped same-candle Martingale after G{self.max_gales} (`-${abs(profit):.2f}`).\n"
                f"• Deferring recovery (+50% step) to next fresh signal."
            )
