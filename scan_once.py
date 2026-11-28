"""Public-data crypto futures signal scanner. Sends alerts only; never places orders."""
import os
import time
import math
import logging
from datetime import datetime, timezone

import ccxt
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
MAX_SYMBOLS = int(os.getenv("MAX_SYMBOLS", "40"))
MIN_QUOTE_VOLUME = float(os.getenv("MIN_QUOTE_VOLUME", "10000000"))
TIMEFRAMES = ["1h", "4h", "1d"]


def telegram_send(text):
    if not TOKEN or not CHAT_ID:
        raise RuntimeError("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in GitHub Actions secrets.")
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    r = requests.post(url, json={"chat_id": CHAT_ID, "text": text, "disable_web_page_preview": True}, timeout=25)
    r.raise_for_status()
    data = r.json()
    if not data.get("ok"):
        raise RuntimeError(f"Telegram API error: {data}")


def make_exchange():
    ex = ccxt.binanceusdm({"enableRateLimit": True, "timeout": 30000, "options": {"defaultType": "future"}})
    ex.load_markets()
    return ex


def get_symbols(ex):
    tickers = ex.fetch_tickers()
    items = []
    for symbol, market in ex.markets.items():
        if not market.get("active") or not market.get("swap") or market.get("quote") != "USDT":
            continue
        ticker = tickers.get(symbol) or {}
        qv = ticker.get("quoteVolume")
        if qv is None:
            info = ticker.get("info") or {}
            try:
                qv = float(info.get("quoteVolume", 0))
            except (TypeError, ValueError):
                qv = 0
        try:
            qv = float(qv or 0)
        except (TypeError, ValueError):
            qv = 0
        if qv >= MIN_QUOTE_VOLUME:
            items.append((symbol, qv))
    items.sort(key=lambda x: x[1], reverse=True)
    return [s for s, _ in items[:MAX_SYMBOLS]]


def indicators(symbol, timeframe):
    # Uses public Binance USD-M futures candles only; no account/API key needed.
    raw = EXCHANGE.fetch_ohlcv(symbol, timeframe=timeframe, limit=230)
    if len(raw) < 205:
        return None
    df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
    close = df.close.astype(float)
    high = df.high.astype(float)
    low = df.low.astype(float)
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    prev_close = close.shift(1)
    tr = pd.concat([(high-low), (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    i = -2  # last fully closed candle; avoids using a still-forming candle
    vals = [close.iloc[i], ema20.iloc[i], ema50.iloc[i], ema200.iloc[i], rsi.iloc[i], macd.iloc[i], signal.iloc[i], atr.iloc[i]]
    if any(pd.isna(v) for v in vals):
        return None
    price, e20, e50, e200, rv, mv, sv, av = map(float, vals)
    score = 0
    score += 1 if price > e20 else -1
    score += 1 if e20 > e50 else -1
    score += 1 if e50 > e200 else -1
    score += 1 if mv > sv else -1
    score += 1 if rv > 55 else (-1 if rv < 45 else 0)
    return {"price": price, "atr": av, "rsi": rv, "score": score}


def analyze(symbol):
    data = {}
    for tf in TIMEFRAMES:
        try:
            d = indicators(symbol, tf)
            if d is None:
                return None
            data[tf] = d
            time.sleep(EXCHANGE.rateLimit / 1000)
        except Exception as e:
            logging.warning("%s %s: %s", symbol, tf, e)
            return None
    total = sum(data[tf]["score"] for tf in TIMEFRAMES)
    # Require broad agreement; otherwise avoid forcing a trade.
    if all(data[tf]["score"] >= 2 for tf in TIMEFRAMES) and total >= 8:
        side = "LONG"
    elif all(data[tf]["score"] <= -2 for tf in TIMEFRAMES) and total <= -8:
        side = "SHORT"
    else:
        return None
    d = data["1h"]
    entry, atr = d["price"], d["atr"]
    if not math.isfinite(atr) or atr <= 0:
        return None
    if side == "LONG":
        stop, t1, t2 = entry - 1.5*atr, entry + 1.5*atr, entry + 3*atr
    else:
        stop, t1, t2 = entry + 1.5*atr, entry - 1.5*atr, entry - 3*atr
    return (side, entry, stop, t1, t2, data)


def main():
    global EXCHANGE
    EXCHANGE = make_exchange()
    symbols = get_symbols(EXCHANGE)
    logging.info("Scanning %d USDT perpetual markets", len(symbols))
    found = []
    for n, symbol in enumerate(symbols, 1):
        logging.info("[%d/%d] %s", n, len(symbols), symbol)
        result = analyze(symbol)
        if result:
            found.append((symbol, result))
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if not found:
        telegram_send(f"Crypto futures scanner\n{stamp}\nNo strong aligned LONG/SHORT setup found. No trade is a valid signal.")
        return
    # Telegram message size guard; send one message per signal.
    for symbol, (side, entry, stop, t1, t2, data) in found:
        msg = (
            f"{side} signal — {symbol}\n"
            f"Entry reference: {entry:.8g}\nStop (ATR-based): {stop:.8g}\n"
            f"Target 1: {t1:.8g}\nTarget 2: {t2:.8g}\n"
            f"RSI 1h: {data['1h']['rsi']:.1f} | 4h: {data['4h']['rsi']:.1f} | 1d: {data['1d']['rsi']:.1f}\n"
            f"Trend scores 1h/4h/1d: {data['1h']['score']}/{data['4h']['score']}/{data['1d']['score']}\n"
            f"{stamp}\nSignal only; not financial advice. Futures are high risk. Verify before acting."
        )
        telegram_send(msg)
        time.sleep(1)


if __name__ == "__main__":
    main()
