import pytest

from src.data.market_data import normalize_ticker


@pytest.mark.parametrize(
    ("symbol", "region", "expected"),
    [
        ("NVDA", "US", "NVDA"),
        ("AAPL", "US", "AAPL"),
        ("MSFT", "US", "MSFT"),
        ("RELIANCE", "IN", "RELIANCE.NS"),
        ("TCS", "IN", "TCS.NS"),
        ("NIFTY 50", "IN", "^NSEI"),
        ("SENSEX", "IN", "^BSESN"),
    ],
)
def test_normalize_ticker(symbol, region, expected):
    assert normalize_ticker(symbol, region) == expected