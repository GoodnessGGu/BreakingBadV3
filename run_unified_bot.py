"""
run_unified_bot.py - Master Launcher for BreakingBad V3 Unified Bot

Launches concurrently in ONE unified process:
  1. Telegram Bot Control Center (@WalterAWbot)
  2. Multi-Channel Telethon Listener:
     - CallistoFx Live (Dual-zone BUY/SELL with candle confirmation)
     - Gold Pips Hunter (Direct XAU/Gold signals + Breakeven + CloseAll)
     - Polycarp VIP Room (5m Blitz Options execution on IQ Option MCP)
  3. Multi-Instrument Autonomous ICT / SMC Strategy Engine (15M sweep + FVG + Breakeven)

Completely eliminates SQLite session file locking and process conflicts.
"""

import os
import sys
import time
import signal
import logging
import asyncio
import argparse
from dotenv import load_dotenv

sys.path.append(os.getcwd())
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
load_dotenv()

from clients.forex_mcp_client import IQForexMCPClient
import re
from clients.blitz_mcp_client import IQBlitzMCPClient
from copiers.callisto_copier import CallistoCopier
from copiers.gold_pips_copier import GoldPipsCopier
from copiers.gsociety_copier import GSocietyCopier
from copiers.kingmahn_copier import KingmahnCopier
from copiers.polycarp_copier import PolycarpCopier
from copiers.academia_copier import AcademiaCopier
from copiers.channel_manager import ChannelManager
from strategies.ict_engine import ICTStrategyEngine
from strategies.news_straddle_engine import NewsStraddleEngine
from strategies.crt_engine import CRTStrategyEngine
from strategies.snd_engine import SNDStrategyEngine
from strategies.trendline_engine import TrendlineStrategyEngine
from strategies.gushtec_engine import GushtecGoldEngine
from bot.telegram_controller import TelegramTradingBot
from bot.telemetry_server import TelemetryServer

class SensitiveTokenFilter(logging.Filter):
    """Redacts Telegram bot tokens and bearer credentials from all log outputs."""
    def filter(self, record):
        if isinstance(record.msg, str):
            record.msg = re.sub(r'bot\d+:[A-Za-z0-9_-]+', 'bot[REDACTED_TOKEN]', record.msg)
            record.msg = re.sub(r'(Bearer\s+)[A-Za-z0-9_\-\.]{20,}', r'\1[REDACTED_TOKEN]', record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {k: (re.sub(r'bot\d+:[A-Za-z0-9_-]+', 'bot[REDACTED_TOKEN]', v) if isinstance(v, str) else v) for k, v in record.args.items()}
            elif isinstance(record.args, tuple):
                record.args = tuple(re.sub(r'bot\d+:[A-Za-z0-9_-]+', 'bot[REDACTED_TOKEN]', str(a)) if isinstance(a, str) else a for a in record.args)
        return True

# Dual-handler logging: INFO/WARNING -> stdout, ERROR -> stderr (prevents Railway marking all logs as error)
_log_formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

class _StdoutFilter(logging.Filter):
    """Filter records to only allow levels strictly below ERROR."""
    def filter(self, record):
        return record.levelno < logging.ERROR

_stdout_handler = logging.StreamHandler(sys.stdout)
_stdout_handler.setLevel(logging.INFO)
_stdout_handler.addFilter(_StdoutFilter())
_stdout_handler.setFormatter(_log_formatter)

_stderr_handler = logging.StreamHandler(sys.stderr)
_stderr_handler.setLevel(logging.ERROR)
_stderr_handler.setFormatter(_log_formatter)

logging.root.setLevel(logging.INFO)
logging.root.handlers = [_stdout_handler, _stderr_handler]

# Silence third-party HTTP libraries that log outgoing URLs containing bot tokens
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("telegram").setLevel(logging.WARNING)
logging.getLogger("telegram.ext").setLevel(logging.WARNING)

# Attach redaction filter to all active log handlers
for handler in logging.root.handlers:
    handler.addFilter(SensitiveTokenFilter())

logger = logging.getLogger("MasterLauncher")

async def main():
    parser = argparse.ArgumentParser(description="BreakingBad V3 Master Bot Launcher")
    parser.add_argument("--account", default=os.getenv("ACCOUNT_TYPE", "training"), choices=["training", "regular"])
    parser.add_argument("--lots", type=float, default=float(os.getenv("DEFAULT_LOTS", "2.0")))
    parser.add_argument("--leverage", type=int, default=int(os.getenv("DEFAULT_LEVERAGE", "100")))
    parser.add_argument("--blitz-stake", type=float, default=float(os.getenv("BLITZ_STAKE", "2.0")))
    parser.add_argument("--enable-polycarp", action="store_true", default=os.getenv("ENABLE_POLYCARP", "false").lower() == "true")
    parser.add_argument("--enable-academia", action="store_true", default=os.getenv("ENABLE_ACADEMIA", "true").lower() == "true")
    parser.add_argument("--enable-snd", action="store_true", default=os.getenv("ENABLE_SND", "false").lower() == "true")
    parser.add_argument("--enable-trendline", action="store_true", default=os.getenv("ENABLE_TRENDLINE", "false").lower() == "true")
    parser.add_argument("--enable-crt", action="store_true", default=os.getenv("ENABLE_CRT", "false").lower() == "true")
    parser.add_argument("--trendline-symbol", default=os.getenv("TRENDLINE_SYMBOL", "XAUUSD"))
    parser.add_argument("--ict-symbol", default=os.getenv("ICT_SYMBOL", "XAUUSD"))
    parser.add_argument("--gold-pips-tp", type=int, default=int(os.getenv("GOLD_PIPS_TP", "2")), choices=[1, 2, 3])
    parser.add_argument("--lookback-mins", type=int, default=int(os.getenv("LOOKBACK_MINS", "240")))
    args = parser.parse_args()

    token = os.getenv("TELEGRAM_TOKEN")
    admin_id = os.getenv("ADMIN_ID") or 6420777416

    if not token:
        logger.error("❌ Missing TELEGRAM_TOKEN in .env")
        return

    logger.info("=" * 65)
    logger.info("🚀 INITIALIZING BREAKINGBAD V3 TRADING ECOSYSTEM")
    logger.info("=" * 65)

    # 1. Initialize MCP Clients
    forex_mcp = IQForexMCPClient(base_url="https://marginal-cfd.mcp.iqoption.com")
    blitz_mcp = IQBlitzMCPClient(base_url="https://blitz-options.mcp.iqoption.com")

    logger.info("Connecting to IQ Option Marginal CFD MCP...")
    if not forex_mcp.initialize():
        logger.error("Failed to initialize Forex/CFD MCP Client. Check IQ_AI_TOKEN.")
        return

    logger.info("Connecting to IQ Option Blitz Options MCP...")
    if not blitz_mcp.initialize():
        logger.warning("Failed to initialize Blitz MCP Client. Polycarp copier will be disabled.")

    # 2. Query Balances
    fx_bal = forex_mcp.get_training_balance() if args.account == "training" else forex_mcp.get_real_balance()
    fx_bid = fx_bal.get("balance_id") if fx_bal else None
    logger.info(f"Connected Forex/CFD Balance ID: {fx_bid} | Equity: ${fx_bal.get('equity', 0.0):.2f}")

    blitz_bal = blitz_mcp.get_training_balance() if args.account == "training" else blitz_mcp.get_real_balance()
    blitz_bid = blitz_bal.get("balance_id") if blitz_bal else None
    logger.info(f"Connected Blitz Balance ID: {blitz_bid} | Amount: ${blitz_bal.get('amount', 0.0):.2f}")

    # 3. Create Copiers
    callisto = CallistoCopier(
        mcp_client=forex_mcp,
        lots=args.lots,
        leverage=args.leverage
    )
    callisto.set_balance(fx_bid, args.account)

    gold_pips = GoldPipsCopier(
        mcp_client=forex_mcp,
        lots=args.lots,
        leverage=args.leverage,
        tp_target=args.gold_pips_tp
    )
    gold_pips.set_balance(fx_bid, args.account)
    gold_pips.is_enabled = False

    gsociety = GSocietyCopier(
        mcp_client=forex_mcp,
        lots=args.lots,
        leverage=args.leverage
    )
    gsociety.set_balance(fx_bid, args.account)
    gsociety.is_enabled = False

    kingmahn = KingmahnCopier(
        mcp_client=forex_mcp,
        lots=args.lots,
        leverage=args.leverage
    )
    kingmahn.set_balance(fx_bid, args.account)
    kingmahn.is_enabled = False

    polycarp = PolycarpCopier(
        blitz_mcp=blitz_mcp,
        channel_id=-1002551711564,
        stake_amount=args.blitz_stake,
        enabled=args.enable_polycarp
    )
    polycarp.set_balance(blitz_bid, args.account)
    polycarp.is_enabled = False

    academia_cid = int(os.getenv("ACADEMIA_CHANNEL_ID", "0") or "0")
    academia = AcademiaCopier(
        blitz_mcp=blitz_mcp,
        channel_id=academia_cid,
        stake_amount=args.blitz_stake,
        max_gales=int(os.getenv("ACADEMIA_MAX_GALES", "2")),
        enabled=args.enable_academia,
    )
    academia.set_balance(blitz_bid, args.account)

    # 4. Register in Channel Manager
    channel_mgr = ChannelManager(
        session_name="user_desktop_session",
        lookback_mins=args.lookback_mins
    )
    channel_mgr.register_copier(callisto)
    channel_mgr.register_copier(gold_pips)
    channel_mgr.register_copier(gsociety)
    channel_mgr.register_copier(kingmahn)
    channel_mgr.register_copier(polycarp)
    channel_mgr.register_copier(academia)

    # 5. Create ICT Strategy Engine (Dedicated to Gold & Silver)
    ict_engine = ICTStrategyEngine(
        mcp_client=forex_mcp,
        symbol=args.ict_symbol,
        account_type=args.account,
        lots=args.lots,
        leverage=args.leverage,
        rr_ratio=2.0
    )
    ict_engine.set_balance(fx_bid, args.account)

    # 6. Create CRT Strategy Engine (Dedicated to EURUSD — BTCUSD disabled due to high DD)
    crt_engine = CRTStrategyEngine(
        mcp_client=forex_mcp,
        symbols=["EURUSD"],
        account_type=args.account,
        lots=args.lots,
        leverage=args.leverage
    )
    crt_engine.set_balance(fx_bid, args.account)
    if not args.enable_crt:
        crt_engine.is_enabled = False

    # 7. Create SND Strategy Engine (Autonomous Config E on NZDUSD, USDJPY, AUDUSD, USDCAD)
    snd_engine = SNDStrategyEngine(
        mcp_client=forex_mcp,
        symbols=["NZDUSD", "USDJPY", "AUDUSD", "USDCAD"],
        account_type=args.account,
        lots=args.lots,
        leverage=args.leverage,
        enabled=args.enable_snd
    )
    snd_engine.set_balance(fx_bid, args.account)

    # 8. Create Trendline Strategy Engine (15M 3rd Touch Bounce on Gold & NAS100)
    trendline_engine = TrendlineStrategyEngine(
        mcp_client=forex_mcp,
        symbol=args.trendline_symbol,
        account_type=args.account,
        lots=args.lots,
        leverage=args.leverage
    )
    trendline_engine.set_balance(fx_bid, args.account)
    if not args.enable_trendline:
        trendline_engine.is_enabled = False

    # 8b. Create Gushtec Gold Strategy Engine (15M FVG + Rejection Close, 1:2 RR)
    gushtec_engine = GushtecGoldEngine(
        mcp_client=forex_mcp,
        account_type=args.account,
        lots=args.lots,
        leverage=args.leverage,
        rr_ratio=2.0,
        fvg_threshold=0.0,
        enabled=True,
    )
    gushtec_engine.set_balance(fx_bid, args.account)

    # 9. Create Telegram Bot Controller
    tg_bot = TelegramTradingBot(
        token=token,
        admin_id=admin_id,
        channel_mgr=channel_mgr,
        ict_engine=ict_engine,
        forex_mcp=forex_mcp,
        blitz_mcp=blitz_mcp,
        lots=args.lots,
        leverage=args.leverage,
        blitz_stake=args.blitz_stake,
        crt_engine=crt_engine,
        snd_engine=snd_engine,
        trendline_engine=trendline_engine,
        gushtec_engine=gushtec_engine,
    )
    tg_bot.account_type = args.account
    if tg_bot.straddle_engine:
        tg_bot.straddle_engine.set_balance(fx_bid, args.account)

    # Eagerly wire notification callbacks before starting event loops
    channel_mgr.set_notification_callback(tg_bot.broadcast_alert)
    channel_mgr.set_photo_notification_callback(tg_bot.broadcast_photo)
    channel_mgr.set_approval_callback(tg_bot.request_signal_approval)
    ict_engine.set_notification_callback(tg_bot.broadcast_alert)
    ict_engine.set_photo_notification_callback(tg_bot.broadcast_photo)
    crt_engine.set_notification_callback(tg_bot.broadcast_alert)
    crt_engine.set_photo_notification_callback(tg_bot.broadcast_photo)
    snd_engine.set_notification_callback(tg_bot.broadcast_alert)
    snd_engine.set_photo_notification_callback(tg_bot.broadcast_photo)
    trendline_engine.set_notification_callback(tg_bot.broadcast_alert)
    trendline_engine.set_photo_notification_callback(tg_bot.broadcast_photo)
    gushtec_engine.set_notification_callback(tg_bot.broadcast_alert)
    gushtec_engine.set_photo_notification_callback(tg_bot.broadcast_photo)
    if tg_bot.straddle_engine:
        tg_bot.straddle_engine.set_notification_callback(tg_bot.broadcast_alert)
        tg_bot.straddle_engine.set_photo_notification_callback(tg_bot.broadcast_photo)

    # 10. Create Read-Only Telemetry Server (Railway PORT /ws/live + /health)
    telemetry_server = TelemetryServer(
        forex_mcp=forex_mcp,
        channel_mgr=channel_mgr,
        ict_engine=ict_engine,
        crt_engine=crt_engine,
        snd_engine=snd_engine,
        trendline_engine=trendline_engine,
        gushtec_engine=gushtec_engine,
        tg_bot=tg_bot,
        account_type=args.account,
    )
    tg_bot.telemetry_server = telemetry_server

    # 11. Start Concurrent Execution
    logger.info("=" * 65)
    logger.info("🟢 ALL MODULES INITIALIZED — STARTING MASTER EVENT LOOP")
    logger.info("=" * 65)

    try:
        await asyncio.gather(
            tg_bot.start(),
            channel_mgr.start(),
            ict_engine.run_loop(),
            crt_engine.run_loop(),
            snd_engine.run_loop(),
            trendline_engine.run_loop(),
            gushtec_engine.run_loop(),
            telemetry_server.start(),
        )
    except (asyncio.CancelledError, KeyboardInterrupt):
        logger.info("Shutting down master bot...")
    finally:
        await telemetry_server.stop()
        await tg_bot.stop()
        await channel_mgr.stop()
        logger.info("All components stopped.")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nShutdown complete.")
