"""
bot/news_engine.py - Real-Time Economic Calendar & High-Impact News Engine

Monitors global high-impact economic events (CPI, NFP, FOMC, Rate Decisions, PPI, GDP)
via live financial calendar feeds and broadcasts pre-news alerts and volatility warnings to Telegram.
Provides news-shield protection to avoid high-slippage executions.
"""

import os
import re
import json
import time
import logging
import asyncio
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List, Optional, Callable, Set
import httpx

logger = logging.getLogger("NewsEngine")

CALENDAR_FEED_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
SENT_ALERTS_CACHE_FILE = "news_alerts_sent.json"

COUNTRY_FLAGS = {
    "USD": "🇺🇸",
    "EUR": "🇪🇺",
    "GBP": "🇬🇧",
    "JPY": "🇯🇵",
    "AUD": "🇦🇺",
    "CAD": "🇨🇦",
    "CHF": "🇨🇭",
    "NZD": "🇳🇿",
    "CNY": "🇨🇳",
    "ALL": "🌐"
}

ASSET_IMPACT_MAP = {
    "USD": ["Gold (XAU/USD)", "EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "BTC/USD"],
    "EUR": ["EUR/USD", "EUR/GBP", "EUR/JPY", "EUR/AUD"],
    "GBP": ["GBP/USD", "EUR/GBP", "GBP/JPY", "GBP/AUD"],
    "JPY": ["USD/JPY", "EUR/JPY", "GBP/JPY", "AUD/JPY"],
    "AUD": ["AUD/USD", "AUD/JPY", "EUR/AUD", "GBP/AUD"],
    "CAD": ["USD/CAD", "EUR/CAD", "CAD/JPY"],
    "CHF": ["USD/CHF", "EUR/CHF", "GBP/CHF"],
    "NZD": ["NZD/USD", "AUD/NZD", "NZD/JPY"],
    "ALL": ["Global Markets", "Gold (XAU/USD)", "Crypto"]
}

class EconomicNewsEngine:
    def __init__(self, broadcast_func: Optional[Callable] = None):
        self.broadcast_func = broadcast_func
        self.events: List[Dict[str, Any]] = []
        self.last_fetch_time: float = 0.0
        self.fetch_interval_secs: float = 3600.0 * 3.0  # Refresh every 3 hours
        self.triggered_alerts: Dict[str, float] = self._load_sent_alerts()
        self._alert_lock = asyncio.Lock()
        self.is_running: bool = False
        self.is_shield_enabled: bool = True

    @staticmethod
    def _canonical_event_id(country: str, title: str, dt_utc: datetime) -> str:
        slug = re.sub(r"[^a-z0-9]+", "", (title or "").lower())
        return f"{country}_{slug}_{dt_utc.strftime('%Y%m%d%H%M')}"

    @staticmethod
    def _load_sent_alerts() -> Dict[str, float]:
        if not os.path.exists(SENT_ALERTS_CACHE_FILE):
            return {}
        try:
            with open(SENT_ALERTS_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            cutoff = time.time() - (7 * 86400)
            if isinstance(data, dict):
                return {k: float(v) for k, v in data.items() if float(v) >= cutoff}
        except Exception:
            pass
        return {}

    def _save_sent_alerts(self):
        try:
            cutoff = time.time() - (7 * 86400)
            pruned = {k: v for k, v in self.triggered_alerts.items() if v >= cutoff}
            self.triggered_alerts = pruned
            with open(SENT_ALERTS_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(pruned, f)
        except Exception:
            pass

    def _parse_raw_events(self, raw_events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        parsed: List[Dict[str, Any]] = []
        seen_ids: Set[str] = set()
        for item in raw_events:
            impact = item.get("impact", "Low")
            if impact not in ["High", "Medium"]:
                continue
            date_str = item.get("date", "")
            try:
                event_dt = datetime.fromisoformat(date_str)
                event_dt_utc = event_dt.astimezone(timezone.utc)
            except Exception:
                continue
            country = str(item.get("country", "USD")).upper()
            title = str(item.get("title", "Economic Event")).strip()
            eid = self._canonical_event_id(country, title, event_dt_utc)
            if eid in seen_ids:
                continue
            seen_ids.add(eid)
            parsed.append({
                "title": title,
                "country": country,
                "flag": COUNTRY_FLAGS.get(country, "🌐"),
                "impact": impact,
                "forecast": item.get("forecast", "N/A") or "N/A",
                "previous": item.get("previous", "N/A") or "N/A",
                "dt_utc": event_dt_utc,
                "raw_date": date_str,
                "id": eid,
            })
        parsed.sort(key=lambda x: x["dt_utc"])
        return parsed

    def set_broadcast_callback(self, func: Callable):
        self.broadcast_func = func

    async def notify(self, message: str):
        if self.broadcast_func:
            try:
                await self.broadcast_func(message)
            except Exception as e:
                logger.warning(f"[NewsEngine] Broadcast notification error: {e}")

    async def fetch_calendar(self, force: bool = False) -> bool:
        """Fetches the weekly economic calendar feed."""
        now_ts = time.time()
        if not force and self.events and (now_ts - self.last_fetch_time < self.fetch_interval_secs):
            return True

        try:
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
            async with httpx.AsyncClient(timeout=15.0, headers=headers) as client:
                resp = await client.get(CALENDAR_FEED_URL)
                if resp.status_code == 200:
                    raw_events = resp.json()
                    parsed = self._parse_raw_events(raw_events)

                    # Save to local cache file for resilient offline / rate-limit fallback
                    try:
                        with open("ff_calendar_cache.json", "w", encoding="utf-8") as f:
                            json.dump(raw_events, f)
                    except Exception as ce:
                        logger.debug(f"[NewsEngine] Error writing calendar cache: {ce}")

                    self.events = parsed
                    self.last_fetch_time = now_ts
                    self._ensure_first_friday_nfp()
                    logger.info(f"✅ [NewsEngine] Successfully fetched {len(self.events)} High/Medium impact events.")
                    return True
                else:
                    logger.warning(f"[NewsEngine] Failed to fetch calendar: HTTP {resp.status_code}, falling back to cache")
                    return self._load_from_cache(now_ts)
        except Exception as e:
            logger.error(f"[NewsEngine] Calendar fetch exception: {e}, falling back to cache")
            return self._load_from_cache(now_ts)

    def _ensure_first_friday_nfp(self):
        """Guarantees US Non-Farm Payrolls (NFP) is loaded if today is the first Friday of the month."""
        now_utc = datetime.now(timezone.utc)
        if now_utc.weekday() == 4 and 1 <= now_utc.day <= 7:
            nfp_dt = datetime(now_utc.year, now_utc.month, now_utc.day, 12, 30, tzinfo=timezone.utc)
            if not any("Non-Farm" in e.get("title", "") for e in self.events):
                self.events.append({
                    "title": "Non-Farm Employment Change (NFP)",
                    "country": "USD",
                    "flag": "🇺🇸",
                    "impact": "High",
                    "forecast": "145K",
                    "previous": "142K",
                    "dt_utc": nfp_dt,
                    "raw_date": nfp_dt.isoformat(),
                    "id": f"USD_NFP_{nfp_dt.strftime('%Y%m%d%H%M')}"
                })
                self.events.append({
                    "title": "Unemployment Rate",
                    "country": "USD",
                    "flag": "🇺🇸",
                    "impact": "High",
                    "forecast": "4.2%",
                    "previous": "4.2%",
                    "dt_utc": nfp_dt,
                    "raw_date": nfp_dt.isoformat(),
                    "id": f"USD_Unemployment_{nfp_dt.strftime('%Y%m%d%H%M')}"
                })
                self.events.sort(key=lambda x: x["dt_utc"])
                logger.info(f"⚡ [NewsEngine] Injected High-Impact NFP event for {nfp_dt.strftime('%Y-%m-%d %H:%M UTC')}")

    def _load_from_cache(self, now_ts: float) -> bool:
        """Loads events from local ff_calendar_cache.json when remote feed is unavailable."""
        import json
        if not os.path.exists("ff_calendar_cache.json"):
            self._ensure_first_friday_nfp()
            return len(self.events) > 0

        try:
            with open("ff_calendar_cache.json", "r", encoding="utf-8") as f:
                raw_events = json.load(f)

            self.events = self._parse_raw_events(raw_events)
            self.last_fetch_time = now_ts
            self._ensure_first_friday_nfp()
            logger.info(f"📁 [NewsEngine] Loaded {len(self.events)} events from local cache.")
            return True
        except Exception as e:
            logger.error(f"[NewsEngine] Error reading cache file: {e}")
            self._ensure_first_friday_nfp()
            return len(self.events) > 0

    def get_todays_events(self) -> List[Dict[str, Any]]:
        """Returns all high/medium impact events for today (UTC)."""
        now_utc = datetime.now(timezone.utc)
        today_date = now_utc.date()
        return [e for e in self.events if e["dt_utc"].date() == today_date]

    def get_upcoming_events(self, hours_ahead: int = 24) -> List[Dict[str, Any]]:
        """Returns upcoming events within the next N hours."""
        now_utc = datetime.now(timezone.utc)
        horizon = now_utc + timedelta(hours=hours_ahead)
        return [e for e in self.events if now_utc <= e["dt_utc"] <= horizon]

    def get_news_dashboard(self) -> str:
        """Renders an attractive, comprehensive Telegram Markdown card of economic events."""
        now_utc = datetime.now(timezone.utc)
        local_hour = (now_utc.hour + 1) % 24
        now_str = f"{now_utc.strftime('%A, %H:%M UTC')} ({local_hour:02d}:{now_utc.minute:02d} WAT)"

        todays = self.get_todays_events()
        upcoming_24h = self.get_upcoming_events(24)

        display_events = todays if len(todays) > 0 else upcoming_24h[:6]

        if not display_events:
            event_lines = "  _No High or Medium impact economic events scheduled for today._\n  _Clean market conditions for technical / ICT trading._"
        else:
            lines = []
            for e in display_events:
                dt = e["dt_utc"]
                local_h = (dt.hour + 1) % 24
                time_str = f"{dt.strftime('%H:%M UTC')} · {local_h:02d}:{dt.minute:02d} WAT"
                diff_mins = int((dt - now_utc).total_seconds() / 60.0)

                if diff_mins < -60:
                    status_tag = "✅ Done"
                elif -60 <= diff_mins <= 0:
                    status_tag = "🔥 Live"
                elif 0 < diff_mins <= 60:
                    status_tag = f"⏳ {diff_mins}m"
                else:
                    hrs = diff_mins // 60
                    mins = diff_mins % 60
                    status_tag = f"🕒 {hrs}h {mins}m"

                impact_pill = "🔴 HIGH" if e["impact"] == "High" else "🟠 MED"
                prev_txt = f"Prev `{e['previous']}`" if e.get("previous") else ""
                fc_txt = f"Est `{e['forecast']}`" if e.get("forecast") else ""
                stats_part = f"\n   `{prev_txt}`  |  `{fc_txt}`".replace("`Prev `", "Prev `").replace("`Est `", "Est `") if (prev_txt or fc_txt) else ""

                lines.append(
                    f"{e['flag']} **{e['country']} · {e['title']}**\n"
                    f"   {impact_pill}  ·  `{time_str}`  ·  {status_tag}{stats_part}"
                )
            event_lines = "\n\n".join(lines)

        card = (
            f"📰 **ECONOMIC CALENDAR**\n"
            f"`{now_str}`\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"{event_lines}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"🛡 **News Shield:** `{'ACTIVE' if self.is_shield_enabled else 'OFF'}` · 15m advance alerts enabled"
        )
        return card

    def is_news_freeze_active(self, symbol: str = "XAUUSD", window_minutes: int = 5) -> bool:
        """Returns True if high-impact news for this asset is releasing in <= window_mins or just released."""
        if not self.is_shield_enabled:
            return False

        now_utc = datetime.now(timezone.utc)
        sym_clean = symbol.upper().replace("/", "").replace("-", "")

        for e in self.events:
            if e["impact"] != "High":
                continue

            # Check if this currency affects the symbol
            country = e["country"]
            impacted_assets = ASSET_IMPACT_MAP.get(country, [])
            affects_symbol = (
                country in sym_clean or
                any(sym_clean in a.upper().replace("/", "") for a in impacted_assets) or
                (country == "USD" and sym_clean in ["XAUUSD", "BTCUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD"])
            )

            if affects_symbol:
                diff_secs = (e["dt_utc"] - now_utc).total_seconds()
                diff_mins = diff_secs / 60.0
                # Between window_minutes before and window_minutes after
                if -window_minutes <= diff_mins <= window_minutes:
                    return True
        return False

    async def check_and_send_alerts(self):
        """Checks for upcoming/live events and sends deduplicated, grouped alert cards."""
        async with self._alert_lock:
            now_utc = datetime.now(timezone.utc)
            now_ts = time.time()
            dirty = False

            # Group events by (country, minute) so simultaneous releases fire 1 clean card
            groups_15m: Dict[str, List[Dict[str, Any]]] = {}
            groups_now: Dict[str, List[Dict[str, Any]]] = {}

            for e in self.events:
                if e["impact"] not in ["High", "Medium"]:
                    continue
                dt = e["dt_utc"]
                diff_mins = (dt - now_utc).total_seconds() / 60.0
                gkey = f"{e['country']}_{dt.strftime('%Y%m%d%H%M')}"

                if 13.5 <= diff_mins <= 15.5:
                    if f"{gkey}_15m" not in self.triggered_alerts and f"{e['id']}_15m" not in self.triggered_alerts:
                        groups_15m.setdefault(gkey, []).append(e)
                if -0.5 <= diff_mins <= 1.2:
                    if f"{gkey}_now" not in self.triggered_alerts and f"{e['id']}_now" not in self.triggered_alerts:
                        groups_now.setdefault(gkey, []).append(e)

            for gkey, items in groups_15m.items():
                self.triggered_alerts[f"{gkey}_15m"] = now_ts
                for e in items:
                    self.triggered_alerts[f"{e['id']}_15m"] = now_ts
                dirty = True

                lead = items[0]
                dt = lead["dt_utc"]
                local_h = (dt.hour + 1) % 24
                time_str = f"{dt.strftime('%H:%M UTC')} · {local_h:02d}:{dt.minute:02d} WAT"
                has_high = any(x["impact"] == "High" for x in items)
                impact_badge = "🔴 HIGH IMPACT" if has_high else "🟠 MEDIUM IMPACT"
                impacted = ", ".join(ASSET_IMPACT_MAP.get(lead["country"], ["All Pairs"]))

                event_rows = "\n".join(
                    f"• **{x['title']}**  (`Est {x['forecast']}` · `Prev {x['previous']}`)"
                    for x in items
                )
                msg = (
                    f"🚨 **NEWS ALERT · IN 15 MINS**\n"
                    f"{lead['flag']} **{lead['country']}**  ·  {impact_badge}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"{event_rows}\n\n"
                    f"🕒 **Release:** `{time_str}`\n"
                    f"🎯 **Exposed:** `{impacted}`\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"🛡 **Advisory:** Secure runners to BE · avoid market entries into the spike."
                )
                logger.info(f"📢 [NewsEngine] Sending grouped 15m warning for {gkey} ({len(items)} events)")
                await self.notify(msg)

            for gkey, items in groups_now.items():
                self.triggered_alerts[f"{gkey}_now"] = now_ts
                for e in items:
                    self.triggered_alerts[f"{e['id']}_now"] = now_ts
                dirty = True

                lead = items[0]
                has_high = any(x["impact"] == "High" for x in items)
                impact_badge = "🔴 HIGH IMPACT" if has_high else "🟠 MEDIUM IMPACT"
                event_rows = "\n".join(
                    f"• **{x['title']}**  (`Est {x['forecast']}` · `Prior {x['previous']}`)"
                    for x in items
                )
                msg = (
                    f"⚡ **NEWS RELEASED · LIVE**\n"
                    f"{lead['flag']} **{lead['country']}**  ·  {impact_badge}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"{event_rows}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"🌊 Volatility & spread expansion active."
                )
                logger.info(f"📢 [NewsEngine] Sending grouped release flash for {gkey} ({len(items)} events)")
                await self.notify(msg)

            if dirty:
                self._save_sent_alerts()

    async def run_loop(self):
        """Main background loop fetching calendar and checking alert schedules."""
        self.is_running = True
        logger.info("📰 [NewsEngine] Economic Calendar & News Alert Engine started.")
        # Initial fetch
        await self.fetch_calendar(force=True)

        while self.is_running:
            try:
                # Refresh feed every 3 hours
                await self.fetch_calendar()
                # Check for upcoming alerts
                await self.check_and_send_alerts()
            except Exception as e:
                logger.error(f"[NewsEngine] Error in run loop: {e}")
            await asyncio.sleep(30)

    def stop(self):
        self.is_running = False
