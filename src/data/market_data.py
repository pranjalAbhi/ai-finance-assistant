
from threading import Lock
from time import monotonic
from urllib.parse import quote

import yfinance as yf


CACHE_TTL_SECONDS = 300

_cache: dict[str, tuple[float, dict]] = {}
_cache_lock = Lock()


INDEX_SYMBOLS = {
    "NIFTY": "^NSEI",
    "NIFTY 50": "^NSEI",
    "NIFTY50": "^NSEI",
    "SENSEX": "^BSESN",
    "BANK NIFTY": "^NSEBANK",
    "NIFTY BANK": "^NSEBANK",
    "S&P 500": "^GSPC",
    "NASDAQ": "^IXIC",
    "DOW JONES": "^DJI",
}


def normalize_ticker(
    symbol: str,
    market_region: str = "IN",
) -> str:
    symbol = symbol.strip().upper()

    if symbol in INDEX_SYMBOLS:
        return INDEX_SYMBOLS[symbol]

    if market_region == "IN":
        if not symbol.startswith("^") and "." not in symbol:
            return f"{symbol}.NS"

    return symbol


def get_market_snapshot(
    symbol: str,
    market_region: str = "IN",
) -> dict:
    """
    Retrieve the latest available daily market data.

    Yahoo Finance data is not guaranteed to be real-time.
    Cache duration: five minutes.
    """

    ticker = normalize_ticker(symbol, market_region)

    with _cache_lock:
        cached = _cache.get(ticker)

        if cached:
            timestamp, snapshot = cached

            if monotonic() - timestamp < CACHE_TTL_SECONDS:
                return snapshot.copy()

    history = yf.Ticker(ticker).history(
        period="1mo",
        interval="1d",
        auto_adjust=False,
        timeout=10,
    )

    if history.empty or "Close" not in history:
        raise ValueError(f"No market data available for {ticker}")

    closes = history["Close"].dropna()

    if closes.empty:
        raise ValueError(f"No valid closing prices for {ticker}")

    latest_close = float(closes.iloc[-1])

    previous_close = (
        float(closes.iloc[-2])
        if len(closes) >= 2
        else None
    )

    first_close = float(closes.iloc[0])

    daily_change = None
    daily_change_percent = None

    if previous_close is not None and previous_close != 0:
        daily_change = latest_close - previous_close

        daily_change_percent = (
            daily_change / previous_close
        ) * 100

    period_change_percent = None

    if first_close != 0:
        period_change_percent = (
            (latest_close - first_close) / first_close
        ) * 100

    as_of = history.index[-1].isoformat()

    snapshot = {
        "symbol": ticker,
        "latest_close": round(latest_close, 4),
        "previous_close": (
            round(previous_close, 4)
            if previous_close is not None
            else None
        ),
        "daily_change": (
            round(daily_change, 4)
            if daily_change is not None
            else None
        ),
        "daily_change_percent": (
            round(daily_change_percent, 4)
            if daily_change_percent is not None
            else None
        ),
        "one_month_change_percent": (
            round(period_change_percent, 4)
            if period_change_percent is not None
            else None
        ),
        "as_of": as_of,
        "interval": "1d",
        "provider": "Yahoo Finance via yfinance",
        "source_url": (
            "https://finance.yahoo.com/quote/"
            + quote(ticker, safe="")
        ),
        "data_note": (
            "Latest available daily closing bar; "
            "not guaranteed real-time."
        ),
    }

    with _cache_lock:
        _cache[ticker] = (monotonic(), snapshot)

    return snapshot.copy()
