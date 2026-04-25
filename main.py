# Main entry point for the Telegram bot and trading logic
# ─────────────────────────────────────────────────────────
# Configuration loaded from environment variables
# ─────────────────────────────────────────────────────────

import os
import logging
import asyncio
from datetime import datetime

from telegram import ReplyKeyboardMarkup, KeyboardButton, InlineKeyboardButton, InlineKeyboardMarkup
from trading_logic import TradingBot
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

DEFAULT_TICKER = os.getenv("DEFAULT_TICKER", "BBCA.JK")


# ──────────────────────────────────────────────────────────────────────── #
# Persistent Bot Instance for Caching
bot = TradingBot()
SUBSCRIBERS = set() # Simple in-memory subscriber list

def _get_market_note(ticker: str) -> str:
    """Check if market for given ticker is likely open."""
    now = datetime.now()
    is_indo = ticker.upper().endswith(".JK")
    
    if is_indo:
        # IDX: Mon-Fri, Session 1: 09:00-12:00, Session 2: 13:30-16:00
        if now.weekday() >= 5:
            return "⚠️ *Pasar IDX Tutup (Akhir Pekan)*"
        h_m = now.hour * 100 + now.minute
        if h_m < 900:
            return "⚠️ *Pasar IDX Belum Buka (Pre-Opening)*"
        if 1200 < h_m < 1330:
            return "⚠️ *Pasar IDX Istirahat (Sesi 1 Selesai)*"
        if h_m > 1600:
            return "⚠️ *Pasar IDX Tutup (Sesi 2 Selesai)*"
        return "✅ *Pasar IDX Open (Sesi Aktif)*"
    else:
        # US (NYSE/NASDAQ) approx WIB: 21:30 - 04:00 (next day)
        # Weekends
        if now.weekday() >= 5:
            return "⚠️ *Pasar US Tutup (Akhir Pekan)*"
        
        # Simple WIB time check for US market
        h_m = now.hour * 100 + now.minute
        # US open 21:30 WIB to 04:00 WIB
        if (h_m >= 2130) or (h_m < 400):
            return "✅ *Pasar US Open (Sesi Aktif)*"
        return "⚠️ *Pasar US Tutup (Buka Jam 21:30 WIB)*"

def _format_plan(plan: dict) -> str:
    """Format a trade plan dict into a readable message string."""
    if "error" in plan:
        return f"❌ Error: {plan['error']}"

    # Accuracy section (only if available)
    acc = plan.get("accuracy_report")
    acc_text = ""
    if acc:
        if "error" in acc:
            acc_text = f"\n📈 Accuracy: ⚠️ {acc['error']}"
        else:
            best_acc = acc.get("best_accuracy")
            overall = acc.get("overall_accuracy", 0)
            thresholds = acc.get("thresholds", {})
            thr_text = "/".join(f"{v:.2f}" for v in thresholds.values()) if thresholds else "N/A"
            best_line = f"{best_acc * 100:.1f}%" if best_acc else "N/A"
            acc_text = f"\n📈 Accuracy: Overall {overall * 100:.1f}% | Best {best_line} | Thr: {thr_text}"

    tp_text = "N/A" if plan.get("tp") is None else f"{plan['tp']:.2f}"
    sl_text = "N/A" if plan.get("sl") is None else f"{plan['sl']:.2f}"

    signal_emoji = {"Buy": "🟢🟢", "Watchlist": "🟡", "Hindari (Downtrend)": "🔴", "Wait & See": "⚪"}.get(plan.get("signal"), "⚪")
    
    # Friendly Scalping Info
    regime_map = {
        "trending": "TREN KUAT",
        "mean-reverting": "JENUH (BALIK ARAH)",
        "random": "ARUS ACAK (WAIT)"
    }
    friendly_regime = regime_map.get(plan.get("regime", "random"), "TIDAK JELAS")
    hurst = plan.get("hurst", 0.5)
    model_type = str(plan.get('model_type', 'N/A')).replace("_", " ").title()
    agreement_star = "⭐" if "STRONG AGREEMENT" in model_type.upper() else ""
    market_note = _get_market_note(plan.get('ticker', ''))

    return (
        f"🚀 *SCALPER Saham* — {plan.get('ticker', 'Unknown')}\n"
        f"───────────────────\n"
        f"Status  : {market_note}\n"
        f"Grade: {model_type} {agreement_star}\n"
        f"Kondisi : {friendly_regime}\n"
        f"Sinyal  : {signal_emoji} *{plan.get('signal', 'N/A')}*\n"
        f"───────────────────\n"
        f"Harga Saat Ini : {plan.get('entry', 0):.2f}\n"
        f"Target Profit  : {tp_text}\n"
        f"Batas Rugi (SL): {sl_text}\n"
        f"───────────────────\n"
        f"Keyakinan: {plan['confidence'] * 100:.2f}%\n"
        f"💡 *Saran:* {plan.get('outlook', 'Menunggu data...')}"
        f"{acc_text}\n"
        f"───────────────────\n"
        f"_Ketik /accuracy untuk laporan detail atau gunakan menu di bawah_"
    )



def _parse_ticker(args) -> str:
    """Extract and sanitize ticker from command arguments."""
    import re
    if args:
        # Remove emojis and keep only alphanumeric + dots
        candidate = re.sub(r'[^A-Z0-9.]', '', args[0].upper())
        if candidate:
            return candidate
    return DEFAULT_TICKER


# ──────────────────────────────────────────────────────────────────────── #
#  TELEGRAM HANDLERS                                                        #
# ──────────────────────────────────────────────────────────────────────── #

async def start(update, context) -> None:
    del context
    if update.message:
        # Create persistent menu (Separated Indo & US)
        keyboard = [
            [KeyboardButton("🇮🇩 SCAN_IHSG"), KeyboardButton("🔎 SCAN_LQ45")],
            [KeyboardButton("🇺🇸 SCAN_NASDAQ"), KeyboardButton("🚀 Cek Sinyal AAPL")],
            [KeyboardButton("🚀 Cek Sinyal BBCA.JK"), KeyboardButton("📈 Akurasi BBCA.JK")],
            [KeyboardButton("❓ Bantuan")]
        ]
        reply_markup = ReplyKeyboardMarkup(keyboard, resize_keyboard=True)
        
        SUBSCRIBERS.add(update.effective_chat.id)
        
        await update.message.reply_text(
            "👋 Halo! Selamat datang di *Premium Stock Scalper*.\n\n"
            "Sekarang fitur sudah dipisah untuk memudahkan kamu:\n\n"
            "🇮🇩 *Pasar Indonesia (IHSG):*\n"
            "Gunakan tombol `SCAN_IHSG` atau `SCAN_LQ45`.\n\n"
            "🇺🇸 *Pasar Amerika (US/NASDAQ):*\n"
            "Gunakan tombol `SCAN_NASDAQ` atau ketik kode saham US (misal: `AAPL`, `TSLA`).\n\n"
            "💡 *Tips:* Sinyal Grade A otomatis akan dikirimkan ke sini jika terdeteksi.",
            reply_markup=reply_markup,
            parse_mode="Markdown",
        )


async def signal(update, context) -> None:
    if not update.message:
        return
    ticker = _parse_ticker(context.args)
    await update.message.reply_text(f"⏳ Fetching signal for *{ticker}*...", parse_mode="Markdown")

    plan = bot.get_trade_plan(ticker=ticker)
    
    # Add Inline Buttons for better UX
    keyboard = [
        [
            InlineKeyboardButton("🔄 Update", callback_data=f"sig_{ticker}"),
            InlineKeyboardButton("📈 Akurasi", callback_data=f"acc_{ticker}")
        ]
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)

    await update.message.reply_text(
        _format_plan(plan), 
        parse_mode="Markdown",
        reply_markup=reply_markup
    )


async def accuracy(update, context) -> None:
    if not update.message:
        return
    ticker = _parse_ticker(context.args)
    await update.message.reply_text(f"⏳ Evaluating accuracy for *{ticker}*...", parse_mode="Markdown")

    result = bot.test_accuracy(ticker=ticker)
    await update.message.reply_text(f"📈 *{ticker}* Accuracy:\n{result}", parse_mode="Markdown")


async def help_command(update, context) -> None:
    """Send a detailed help message."""
    help_text = (
        "📖 *PANDUAN PENGGUNAAN BOT*\n"
        "───────────────────\n\n"
        "🌟 *Arti Grade Sinyal:*\n"
        "• *Grade A (⭐⭐⭐)*: Sinyal akurasi tinggi (>85%). Sangat direkomendasikan.\n"
        "• *Grade B (⭐⭐)*: Sinyal seimbang (75-85%). Layak untuk trading harian/scalping.\n"
        "• *Grade C (⭐)*: Sinyal agresif (65-75%). Risiko lebih tinggi.\n"
        "• *Wait & See*: Kondisi pasar tidak menentu, sebaiknya menunggu.\n\n"
        "📊 *Indikator:*\n"
        "• *TP (Target Profit)*: Harga ideal untuk mengambil keuntungan.\n"
        "• *SL (Stop Loss)*: Batas kerugian yang disarankan.\n"
        "• *Keyakinan*: Kekuatan probabilitas berdasarkan gabungan AI & Quant.\n\n"
        "🇮🇩 *Fitur Scanner (Mode Scalping 5 Menit):*\n"
        "• *Rekomendasi LQ45*: Men-scan 15 saham paling likuid di timeframe 5m.\n"
        "• *Seluruh IHSG*: Men-scan 600+ saham menggunakan saringan 2-tahap (butuh waktu ~1 menit).\n\n"
        "⌨️ *Daftar Perintah:*\n"
        "/signal [TICKER] - Cek sinyal saham tertentu\n"
        "/rekomendasi - Cari saham terbaik saat ini\n"
        "/accuracy [TICKER] - Cek laporan akurasi model\n"
    )
    await update.message.reply_text(help_text, parse_mode="Markdown")


async def rekomendasi(update, context, override_mode=None) -> None:
    if not update.message:
        return
    
    # DEBUG LOG
    logger.debug(f"rekomendasi triggered. override_mode={override_mode}, context.args={context.args}, msg_text={update.message.text}")
    
    # Detect mode: priority to override_mode, then context.args, then message text
    text_upper = update.message.text.upper() if update.message.text else ""
    
    mode = override_mode
    if not mode:
        if context.args and "LQ45" in context.args[0].upper():
            mode = "lq45"
        elif "SCAN_LQ45" in text_upper:
            mode = "lq45"
        elif "SEMUA" in text_upper or "IHSG" in text_upper or "SCAN_IHSG" in text_upper:
            mode = "all"
        elif "NASDAQ" in text_upper or "SCAN_NASDAQ" in text_upper or "US" in text_upper:
            mode = "us"
        else:
            mode = "lq45"

    logger.info(f"Rekomendasi triggered with mode: {mode} (text: {update.message.text})")

    if mode == "lq45":
        msg_text = "🔎 *Sedang mencari peluang Scalping di pasar LQ45...*"
    elif mode == "all":
        msg_text = "🔭 *Sedang mencari peluang Scalping di SELURUH IHSG...*"
    else:
        msg_text = "🇺🇸 *Sedang mencari peluang Scalping di saham Populer NASDAQ...*"

    status_msg = await update.message.reply_text(
        f"{msg_text}\nMohon tunggu sebentar...",
        parse_mode="Markdown"
    )

    async def update_status(text):
        try:
            await status_msg.edit_text(f"{msg_text}\n{text}", parse_mode="Markdown")
        except: pass

    try:
        # Scan Top picks
        if mode == "us":
            picks = await asyncio.to_thread(bot.scan_us_market, progress_callback=update_status)
        else:
            picks = await asyncio.to_thread(bot.scan_indonesia_market, mode=mode, progress_callback=update_status)
        
        if not picks:
            await status_msg.edit_text(
                "😔 Sayang sekali, belum ada sinyal kuat saat ini.\n"
                "Silakan coba lagi beberapa saat lagi.",
                parse_mode="Markdown"
            )
            return

        if mode == "us":
            title = "🇺🇸 *TOP REKOMENDASI NASDAQ*"
        else:
            title = "🏆 *TOP REKOMENDASI LQ45*" if mode == "lq45" else "🌎 *TOP REKOMENDASI IHSG*"
        
        now_str = datetime.now().strftime("%H:%M:%S WIB")
        report = f"{title}\n"
        report += f"🕒 _Update: {now_str}_\n"
        report += "───────────────────\n\n"
        for i, p in enumerate(picks, 1):
            emoji = "🟢" if p['signal'] == "Buy" else "🟡"
            status_text = "Strong Buy" if p['signal'] == "Buy" else "Watchlist"
            report += (
                f"{i}. *{p['ticker']}* ({p['model_type']})\n"
                f"   Sinyal: {emoji} {status_text} | Conf: {p['confidence']*100:.1f}%\n"
                f"   Target: {p['tp']:.2f} | Entry: {p['entry']:.2f}\n\n"
            )
        report += "───────────────────\n"
        report += "💡 _Klik tombol di bawah atau /signal [TICKER] untuk detail._"
        
        # Add quick access buttons for the top 2 picks
        keyboard = []
        if picks:
            row = []
            for p in picks[:3]: # Show up to 3 buttons
                row.append(InlineKeyboardButton(f"🚀 {p['ticker']}", callback_data=f"sig_{p['ticker']}"))
            keyboard.append(row)
        
        reply_markup = InlineKeyboardMarkup(keyboard)
        await status_msg.edit_text(report, parse_mode="Markdown", reply_markup=reply_markup)
    except Exception as e:
        await status_msg.edit_text(f"❌ Terjadi kesalahan saat scanning: {e}")


async def handle_message(update, context) -> None:
    """Handle text from the menu buttons."""
    text = update.message.text or ""
    logger.debug(f"handle_message received text: '{text}'")
    
    if "BBCA" in text and "Sinyal" in text:
        context.args = ["BBCA.JK"]
        await signal(update, context)
    elif "AAPL" in text and "Sinyal" in text:
        context.args = ["AAPL"]
        await signal(update, context)
    elif "SCAN_LQ45" in text:
        await rekomendasi(update, context, override_mode="lq45")
    elif "SCAN_IHSG" in text or "SCAN_SEMUA" in text:
        await rekomendasi(update, context, override_mode="all")
    elif "SCAN_NASDAQ" in text or "SCAN_US" in text:
        await rekomendasi(update, context, override_mode="us")
    elif "BBCA" in text and "Akurasi" in text:
        context.args = ["BBCA.JK"]
        await accuracy(update, context)
    elif "Bantuan" in text or "❓" in text:
        await help_command(update, context)
    else:
        # Fallback: maybe it's just a ticker?
        if len(text) <= 10:
            context.args = [text]
            await signal(update, context)


async def background_alert_task(context) -> None:
    """Periodically scan for Grade A signals and alert subscribers."""
    if not SUBSCRIBERS:
        return
        
    logger.info("Running proactive background scan...")
    try:
        # Scan LQ45 for speed
        picks = await asyncio.to_thread(bot.scan_indonesia_market, mode="lq45")
        
        # Filter for Grade A
        strong_picks = [p for p in picks if p.get("grade") == "A" and p.get("signal") == "Buy"]
        
        if strong_picks:
            logger.info(f"Found {len(strong_picks)} strong signals. Alerting {len(SUBSCRIBERS)} subscribers.")
            for chat_id in SUBSCRIBERS:
                for pick in strong_picks:
                    try:
                        alert_text = "🚨 *ALERT: SINYAL GRADE A DETECTED!*\n\n" + _format_plan(pick)
                        await context.bot.send_message(chat_id=chat_id, text=alert_text, parse_mode="Markdown")
                    except Exception as e:
                        logger.error(f"Failed to send alert to {chat_id}: {e}")
    except Exception as e:
        logger.error(f"Background task error: {e}")


# ──────────────────────────────────────────────────────────────────────── #
#  RUN MODES                                                                #
# ──────────────────────────────────────────────────────────────────────── #

def run_local_mode(ticker: str = None) -> None:
    """Run a local demo without Telegram."""
    if not ticker:
        ticker_input = input(f"Masukkan ticker (default {DEFAULT_TICKER}): ").strip()
        ticker = ticker_input.upper() if ticker_input else DEFAULT_TICKER
        
    print(f"\n🔍 Fetching trade plan for {ticker} ...\n")
    bot  = TradingBot()
    plan = bot.get_trade_plan(ticker=ticker)

    if "error" in plan:
        print(f"Error: {plan['error']}")
        return

    acc     = plan["accuracy_report"]
    tp_text = "N/A" if plan["tp"] is None else f"{plan['tp']:.2f}"
    sl_text = "N/A" if plan["sl"] is None else f"{plan['sl']:.2f}"

    print(f"Ticker    : {plan['ticker']}")
    print(f"Model     : {plan['model_type']}")
    print(f"Signal    : {plan['signal']}")
    print(f"Entry     : {plan['entry']:.2f}")
    print(f"TP        : {tp_text}")
    print(f"SL        : {sl_text}")
    print(f"Confidence: {plan['confidence'] * 100:.2f}%")

    if "error" in acc:
        print(f"Accuracy  : {acc['error']}")
        return

    print(f"\n── Accuracy Report ──────────────────────────────")
    print(f"Overall Accuracy    : {acc['overall_accuracy'] * 100:.2f}%")
    print(f"Best Accuracy       : {acc.get('best_accuracy', 0) * 100:.2f}%")
    thresholds = acc.get('thresholds', {})
    for tier, thr in thresholds.items():
        print(f"  {tier:>12} threshold : {thr:.2f}")
    print(f"Target 90% Reached  : {'YES ✅' if acc['target_accuracy_90_reached'] else 'NO ❌'}")


def run_telegram_mode(token: str) -> None:
    """Run Telegram bot mode."""
    from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters

    application = ApplicationBuilder().token(token).build()
    application.add_handler(CommandHandler("start",      start))
    application.add_handler(CommandHandler("help",       help_command))
    application.add_handler(CommandHandler("signal",     signal))
    application.add_handler(CommandHandler("accuracy",   accuracy))
    application.add_handler(CommandHandler("rekomendasi", rekomendasi))
    
    # Handle Callback Queries (Inline Buttons)
    from telegram.ext import CallbackQueryHandler
    async def button_callback(update, context):
        query = update.callback_query
        await query.answer()
        data = query.data
        
        if data.startswith("sig_"):
            ticker = data.split("_")[1]
            context.args = [ticker]
            # Create a mock update to reuse the signal handler
            query.message.text = f"/signal {ticker}"
            await signal(query, context)
        elif data.startswith("acc_"):
            ticker = data.split("_")[1]
            context.args = [ticker]
            await accuracy(query, context)

    application.add_handler(CallbackQueryHandler(button_callback))
    
    # Handle menu button clicks (text messages that are not commands)
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    # Add background job (every 30 minutes)
    application.job_queue.run_repeating(background_alert_task, interval=1800, first=10)

    logger.info("Bot is running. Press Ctrl+C to stop.")
    application.run_polling()


# ──────────────────────────────────────────────────────────────────────── #
#  ENTRY POINT                                                              #
# ──────────────────────────────────────────────────────────────────────── #

def main():
    # Priority: environment variable > hardcoded variable above
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()

    if not token:
        logger.info("No TELEGRAM_BOT_TOKEN found — running in local demo mode.")
        run_local_mode()
        return

    logger.info("Telegram token detected — starting bot.")
    run_telegram_mode(token)


if __name__ == "__main__":
    main()