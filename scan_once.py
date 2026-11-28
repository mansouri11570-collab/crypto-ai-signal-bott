"""One-shot Bybit USDT perpetual market scanner.
Public market data only. Sends Telegram alerts; never places orders.
Designed for GitHub Actions scheduled/manual runs.
"""
import os
import time
import math
import logging
from datetime import datetime, timezone

import ccxt
import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
MAX_SYMBOLS = int(os.getenv("MAX_SYMBOLS", "40"))
MIN_QUOTE_VOLUME = float(os.getenv("MIN_QUOTE_VOLUME", "10000000"))
TIMEFRAMES = ["1h", "4h", "1d"]
EXCHANGE = None


def telegram_send(text):
    if not TOKEN or not CHAT_ID:
        logging.warning("Telegram credentials missing; message not sent.")
        return

    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    response = requests.post(
        url,
        json={
            "chat_id": CHAT_ID,
            "text": text,
            "disable_web_page_preview": True,
        },
        timeout=25,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram API error: {payload}")


def make_exchange():
    exchange = ccxt.bybit({
        "enableRateLimit": True,
        "timeout": 30000,
        "options": {"defaultType": "swap"},
    })
    exchange.load_markets()
    logging.info("Markets loaded: %d", len(exchange.markets))
    return exchange


def quote_volume(ticker):
    if not ticker:
        return 0.0
    value = ticker.get("quoteVolume")
    if value is None:
        value = (ticker.get("info") or {}).get("turnover24h", 0)
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def get_symbols(exchange):
    tickers = exchange.fetch_tickers()
    ranked = []

    for symbol, market in exchange.markets.items():
        if not (
            market.get("active")
            and market.get("swap")
            and market.get("quote") == "USDT"
            and market.get("settle") == "USDT"
            and market.get("linear") is True
        ):
            continue

        volume = quote_volume(tickers.get(symbol))
        if volume >= MIN_QUOTE_VOLUME:
            ranked.append((symbol, volume))

    ranked.sort(key=lambda item: item[1], reverse=True)
    symbols = [symbol for symbol, _ in ranked[:MAX_SYMBOLS]]
    logging.info("Selected %d symbols for scan.", len(symbols))
    return symbols


def get_indicators(symbol, timeframe):
    candles = EXCHANGE.fetch_ohlcv(symbol, timeframe=timeframe, limit=230)
    if len(candles) < 205:
        return None

    df = pd.DataFrame(
        candles,
        columns=["timestamp", "open", "high", "low", "close", "volume"],
    )
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - 100 / (1 + rs)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.ewm(alpha=1 / 14, adjust=False).mean()

    # Evaluate the last fully closed candle, not the live candle.
    idx = -2
    vals = [
        close.iloc[idx], ema20.iloc[idx], ema50.iloc[idx],
        ema200.iloc[idx], rsi.iloc[idx], macd.iloc[idx],
        macd_signal.iloc[idx], atr.iloc[idx],
    ]
    if any(pd.isna(v) for v in vals):
        return None

    price, e20, e50, e200, rsi_value, macd_value, signal_value, atr_value = map(float, vals)

    score = (
        (1 if price > e20 else -1)
        + (1 if e20 > e50 else -1)
        + (1 if e50 > e200 else -1)
        + (1 if macd_value > signal_value else -1)
        + (1 if rsi_value > 55 else (-1 if rsi_value < 45 else 0))
    )

    return {"price": price, "atr": atr_value, "rsi": rsi_value, "score": score}


def analyze(symbol):
    data = {}
    for timeframe in TIMEFRAMES:
        try:
            result = get_indicators(symbol, timeframe)
            if result is None:
                return None
            data[timeframe] = result
            time.sleep(EXCHANGE.rateLimit / 1000)
        except Exception as exc:
            logging.warning("%s %s failed: %s", symbol, timeframe, exc)
            return None

    total_score = sum(data[tf]["score"] for tf in TIMEFRAMES)

    if all(data[tf]["score"] >= 2 for tf in TIMEFRAMES) and total_score >= 8:
        side = "LONG"
    elif all(data[tf]["score"] <= -2 for tf in TIMEFRAMES) and total_score <= -8:
        side = "SHORT"
    else:
        return None

    entry = data["1h"]["price"]
    atr = data["1h"]["atr"]
    if not math.isfinite(atr) or atr <= 0:
        return None

    if side == "LONG":
        stop = entry - 1.5 * atr
        target1 = entry + 1.5 * atr
        target2 = entry + 3 * atr
    else:
        stop = entry + 1.5 * atr
        target1 = entry - 1.5 * atr
        target2 = entry - 3 * atr

    return side, entry, stop, target1, target2, data, total_score


def main():
    global EXCHANGE
    EXCHANGE = make_exchange()
    symbols = get_symbols(EXCHANGE)
    signals = []

    for index, symbol in enumerate(symbols, start=1):
        logging.info("[%d/%d] %s", index, len(symbols), symbol)
        result = analyze(symbol)
        if result:
            signals.append((symbol, result))
            logging.info("Signal: %s", symbol)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    if not signals:
        telegram_send(
            "BYBIT ONE-TIME SCAN\n"
            f"{now}\n\n"
            "No strong aligned LONG/SHORT setup found.\n"
            "No trade is a valid result."
        )
        logging.info("No signals.")
        return

    for symbol, result in signals:
        side, entry, stop, target1, target2, data, score = result
        message = (
            f"{side} SIGNAL — BYBIT\n{symbol}\n\n"
            f"Entry reference: {entry:.8g}\n"
            f"Stop Loss: {stop:.8g}\n"
            f"Target 1: {target1:.8g}\n"
            f"Target 2: {target2:.8g}\n\n"
            f"RSI 1h/4h/1d: {data['1h']['rsi']:.1f} / "
            f"{data['4h']['rsi']:.1f} / {data['1d']['rsi']:.1f}\n"
            f"Scores 1h/4h/1d: {data['1h']['score']} / "
            f"{data['4h']['score']} / {data['1d']['score']}\n"
            f"Total score: {score}\n\n{now}\n"
            "Signal only. No orders placed. Futures are high risk."
        )
        telegram_send(message)
        time.sleep(1)

    logging.info("Scan complete. Alerts sent: %d", len(signals))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logging.exception("Scanner failed.")
        # If Telegram is configured, send a brief diagnostic.
        try:
            telegram_send(
                "BYBIT SCANNER FAILED\\n"
                f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\\n\\n"
                f"Error: {type(exc).__name__}: {exc}\\n\\n"
                "If this is a 403 / CloudFront country block, the runner's network "
                "is not allowed to access Bybit. Changing scanner code alone will "
                "not resolve that restriction."
            )
        except Exception as telegram_exc:
            logging.error("Could not send Telegram diagnostic: %s", telegram_exc)
        raise
