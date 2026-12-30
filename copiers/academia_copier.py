"""
copiers/academia_copier.py - Academia do Trader Blitz Options Copier

Parses daily scheduled signal lists and live signal alerts from the
"Academia do Trader⚡" Telegram channel (Portuguese / BRT UTC-3 format)
and executes them as 5-minute Blitz Options via IQBlitzMCPClient.
"""

import os
import re
import logging
import asyncio
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
import pytz

from clients.blitz_mcp_client import IQBlitzMCPClient
from copiers.polycarp_copier import PolycarpCopier, PolycarpSignalParser

logger = logging.getLogger("AcademiaCopier")

SIGNAL_LINE_RE = re.compile(
    r'^\s*(?:[\U0001F300-\U0001FAFF\u2600-\u27BF]\s*)?'
    r'(\d{1,2}):(\d{2})\s+'
    r'([A-Z]{6}|[A-Z]{3}/[A-Z]{3})\s*'
    r'(\(?OTC\)?)?\s+'
    r'(CALL|PUT|COMPRA|VENDA|BUY|SELL)\b',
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
        date_m = re.search(r'(\d{2})/(\d{2})(?:/(\d{4}))?', text)
        if date_m:
            try:
                day = int(date_m.group(1))
                month = int(date_m.group(2))
                year = int(date_m.group(3)) if date_m.group(3) else now_tz.year
                base_date = datetime(year, month, day).date()
            except ValueError:
                pass

        # Optional timeframe override in header (e.g., M5, M1, 5 min)
        tf_m = re.search(r'\bM(\d{1,2})\b|(\d{1,2})\s*(?:min|m)\b', text, re.IGNORECASE)
        if tf_m:
            tf_val = int(tf_m.group(1) or tf_m.group(2))
            if tf_val in (1, 2, 3, 5, 15):
                expiry_mins = tf_val

        parsed: List[Dict[str, Any]] = []
        for line in text.splitlines():
            m = SIGNAL_LINE_RE.match(line.strip())
            if not m:
                continue
            hr, mn = int(m.group(1)), int(m.group(2))
            raw_pair = m.group(3).upper().replace("/", "")
            otc = bool(m.group(4)) or ("OTC" in line.upper())
            raw_dir = m.group(5).upper()

            if len(raw_pair) != 6:
                continue
            pair = f"{raw_pair[:3]}/{raw_pair[3:]} (OTC)" if otc else f"{raw_pair[:3]}/{raw_pair[3:]}"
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
                "expiry_mins": expiry_mins,
                "expiry_secs": expiry_mins * 60,
                "entry_time": entry_dt,
                "raw": line.strip(),
            })
        return parsed


class AcademiaCopier(PolycarpCopier):
    def __init__(
        self,
        blitz_mcp: IQBlitzMCPClient,
        channel_id: int = 0,
        stake_amount: float = 2.0,
        max_gales: int = 2,
        martingale_multiplier: float = 2.2,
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

        # 1. Batch signal list (e.g. "08:40 AUDUSD PUT")
        signals = AcademiaSignalParser.parse_signal_list(text)
        if signals:
            now_utc = datetime.now(pytz.UTC)
            queued = 0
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
                self._scheduled_tasks.append(
                    asyncio.create_task(self._wait_and_execute(sig, delay))
                )

            if queued > 0:
                logger.info(f"📅 [Academia] Queued {queued}/{len(signals)} scheduled 5m signals")
                await self.notify(
                    f"📅 **[ACADEMIA DO TRADER] Queued {queued} Signals**\n"
                    f"• Stake: `${self.stake_amount:.2f}` | Max Gales: `{self.max_gales}`\n"
                    f"• Next Entry: `{signals[0]['entry_time'].strftime('%H:%M BRT')}` ({signals[0]['pair']})"
                )
            return

        # 2. Fallback: single live signal alert (do not execute old startup messages)
        if is_startup_scan:
            return
        if PolycarpSignalParser.is_signal_message(text):
            sig = PolycarpSignalParser.parse_signal(text, default_tz="America/Sao_Paulo")
            if sig:
                logger.info(f"📨 [Academia] Live Signal: {sig['pair']} {sig['direction'].upper()}")
                asyncio.create_task(self.schedule_and_execute(sig, gale_level=0))

    async def _wait_and_execute(self, sig: Dict[str, Any], delay: float):
        if delay > 0:
            await asyncio.sleep(delay)
        if not self.is_enabled:
            return
        # Clear entry_time so PolycarpCopier.schedule_and_execute fires immediately on time
        exec_sig = dict(sig)
        exec_sig["entry_time"] = None
        await self.schedule_and_execute(exec_sig, gale_level=0)
