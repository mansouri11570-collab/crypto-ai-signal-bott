import os
import time
import logging
import requests
import pandas as pd

from datetime import datetime, timezone

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

BASE_URL = "https://api1.tabdeal.org"

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

MAX_SYMBOLS = int(os.getenv("MAX_SYMBOLS", "40"))
MIN_VOLUME = float(os.getenv("MIN_QUOTE_VOLUME", "10000000"))

TIMEFRAMES = ["1h", "4h", "1d"]

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json"
})


# -----------------------------
# Telegram
# -----------------------------

def send_telegram(message):

    if not TOKEN or not CHAT_ID:
        logging.error("Telegram token or chat ID missing")
        return

    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"

    response = requests.post(
        url,
        json={
            "chat_id": CHAT_ID,
            "text": message[:4000],
            "disable_web_page_preview": True
        },
        timeout=30
    )

    if not response.ok:
        logging.error(
            "Telegram error %s: %s",
            response.status_code,
            response.text
        )
        return

    logging.info("Telegram message sent successfully")


# -----------------------------
# Public API request
# -----------------------------

def api_get(endpoint, params=None):

    url = BASE_URL + endpoint

    response = SESSION.get(
        url,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


# -----------------------------
# Get leverage market symbols
# -----------------------------

def get_symbols():

    logging.info("Loading Tabdeal leverage markets...")

    data = api_get(
        "/r/fapi/v1/exchangeInfo"
    )

    markets = data.get("symbols", [])

    symbols = []

    for market in markets:

        if market.get("status") != "TRADING":
            continue

        if market.get("quoteAsset") != "USDT":
            continue

        symbol = market.get("symbol")

        if symbol:
            symbols.append(symbol)

    symbols = sorted(set(symbols))

    logging.info(
        "Found %d active USDT markets.",
        len(symbols)
    )

    return symbols[:MAX_SYMBOLS]


# -----------------------------
# Get OHLCV candles
# -----------------------------

def get_candles(symbol, timeframe):

    data = api_get(
        "/r/fapi/v1/klines",
        params={
            "symbol": symbol,
            "interval": timeframe,
            "limit": 230
        }
    )

    if not isinstance(data, list):
        raise RuntimeError(
            f"Invalid candle response for {symbol}"
        )

    if len(data) < 205:
        return None

    df = pd.DataFrame(
        data,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "extra"
        ]
    )

    return df


# -----------------------------
# Technical indicators
# -----------------------------

def calculate_indicators(symbol, timeframe):

    df = get_candles(symbol, timeframe)

    if df is None:
        return None

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    ema20 = close.ewm(
        span=20,
        adjust=False
    ).mean()

    ema50 = close.ewm(
        span=50,
        adjust=False
    ).mean()

    ema200 = close.ewm(
        span=200,
        adjust=False
    ).mean()

    # RSI

    delta = close.diff()

    gain = delta.clip(
        lower=0
    ).ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    loss = (-delta.clip(
        upper=0
    )).ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    rs = gain / loss.replace(
        0,
        float("nan")
    )

    rsi = 100 - (100 / (1 + rs))

    # MACD

    ema12 = close.ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False
    ).mean()

    macd = ema12 - ema26

    signal = macd.ewm(
        span=9,
        adjust=False
    ).mean()

    # ATR

    previous_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    atr = tr.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    # Last closed candle

    i = -2

    values = [
        close.iloc[i],
        ema20.iloc[i],
        ema50.iloc[i],
        ema200.iloc[i],
        rsi.iloc[i],
        macd.iloc[i],
        signal.iloc[i],
        atr.iloc[i]
    ]

    if any(pd.isna(v) for v in values):
        return None

    (
        price,
        e20,
        e50,
        e200,
        rsi_value,
        macd_value,
        signal_value,
        atr_value
    ) = map(float, values)

    score = 0

    score += 1 if price > e20 else -1
    score += 1 if e20 > e50 else -1
    score += 1 if e50 > e200 else -1
    score += 1 if macd_value > signal_value else -1

    score += (
        1 if rsi_value > 55
        else -1 if rsi_value < 45
        else 0
    )

    return {
        "price": price,
        "atr": atr_value,
        "rsi": rsi_value,
        "score": score
    }


# -----------------------------
# Analyze each coin
# -----------------------------

def analyze(symbol):

    data = {}

    for timeframe in TIMEFRAMES:

        try:

            result = calculate_indicators(
                symbol,
                timeframe
            )

            if result is None:
                return None

            data[timeframe] = result

            time.sleep(0.3)

        except Exception as error:

            logging.warning(
                "%s %s: %s",
                symbol,
                timeframe,
                error
            )

            return None

    total = sum(
        data[tf]["score"]
        for tf in TIMEFRAMES
    )

    # LONG

    if (
        all(data[tf]["score"] >= 2
            for tf in TIMEFRAMES)
        and total >= 8
    ):

        side = "LONG"

    # SHORT

    elif (
        all(data[tf]["score"] <= -2
            for tf in TIMEFRAMES)
        and total <= -8
    ):

        side = "SHORT"

    else:
        return None

    entry = data["1h"]["price"]
    atr = data["1h"]["atr"]

    if atr <= 0:
        return None

    if side == "LONG":

        stop = entry - (1.5 * atr)

        target1 = entry + (1.5 * atr)

        target2 = entry + (3 * atr)

    else:

        stop = entry + (1.5 * atr)

        target1 = entry - (1.5 * atr)

        target2 = entry - (3 * atr)

    return (
        side,
        entry,
        stop,
        target1,
        target2,
        data,
        total
    )


# -----------------------------
# Main scanner
# -----------------------------

def main():

    logging.info(
        "TABDEAL SCANNER STARTED"
    )

    symbols = get_symbols()

    signals = []

    for index, symbol in enumerate(
        symbols,
        start=1
    ):

        logging.info(
            "[%d/%d] %s",
            index,
            len(symbols),
            symbol
        )

        result = analyze(symbol)

        if result:

            signals.append(
                (symbol, result)
            )

            logging.info(
                "SIGNAL FOUND: %s",
                symbol
            )

    timestamp = datetime.now(
        timezone.utc
    ).strftime(
        "%Y-%m-%d %H:%M UTC"
    )

    # No signals

    if not signals:

        send_telegram(
            "TABDEAL SCANNER\n"
            f"{timestamp}\n\n"
            "No strong setup found.\n"
            "No trade is a valid result."
        )

        logging.info(
            "No signals found."
        )

        return

    # Send signals

    for symbol, result in signals:

        (
            side,
            entry,
            stop,
            target1,
            target2,
            data,
            total
        ) = result

        message = (
            f"{side} SIGNAL - TABDEAL\n"
            f"{symbol}\n\n"

            f"Entry: {entry:.8g}\n"
            f"Stop Loss: {stop:.8g}\n"
            f"Target 1: {target1:.8g}\n"
            f"Target 2: {target2:.8g}\n\n"

            f"RSI 1h: {data['1h']['rsi']:.1f}\n"
            f"RSI 4h: {data['4h']['rsi']:.1f}\n"
            f"RSI 1d: {data['1d']['rsi']:.1f}\n\n"

            f"Score 1h/4h/1d: "
            f"{data['1h']['score']}/"
            f"{data['4h']['score']}/"
            f"{data['1d']['score']}\n"

            f"Total Score: {total}\n\n"

            f"{timestamp}\n"
            "Signal only. No orders placed.\n"
            "High risk. Use your own judgment."
        )

        send_telegram(message)

        time.sleep(1)

    logging.info(
        "Scan completed. Signals: %d",
        len(signals)
    )


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        logging.exception(
            "Scanner failed."
        )

        try:

            send_telegram(
                "TABDEAL SCANNER ERROR\n\n"
                f"{type(error).__name__}\n"
                f"{error}"
            )

        except Exception:
            pass

        raise
