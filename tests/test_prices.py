import pytest

from finrag.tools.prices import PriceDataError, parse_chart

IST = 19800


def payload(adj=None):
    ind = {"quote": [{"open": [100, 102, None], "high": [105, 106, None], "low": [99, 101, None],
                      "close": [104, 105, None], "volume": [1000, 1200, None]}]}
    if adj is not None:
        ind["adjclose"] = [{"adjclose": adj}]
    # 2026-11-24 and 2026-11-25 market open (03:45 UTC), plus a half-formed bar with no close
    return {"chart": {"result": [{"meta": {"gmtoffset": IST}, "timestamp": [1795491900, 1795578300, 1795664700],
                                  "indicators": ind}], "error": None}}


def test_parse_drops_empty_bars_and_uses_local_dates():
    df = parse_chart(payload())
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(df) == 2 and df["Close"].tolist() == [104, 105]
    assert str(df.index[0].date()) == "2026-11-24"


def test_adjusted_close_scales_ohlc():
    df = parse_chart(payload(adj=[52, 105, None]))
    assert df["Close"].iloc[0] == pytest.approx(52) and df["Open"].iloc[0] == pytest.approx(50)


def test_errors_are_explicit():
    with pytest.raises(PriceDataError, match="Not Found"):
        parse_chart({"chart": {"result": None, "error": {"code": "Not Found", "description": "No data found"}}})
    with pytest.raises(PriceDataError):
        parse_chart({})
