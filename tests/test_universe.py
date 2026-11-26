from finrag.universe import Company, Universe

U = Universe(
    [
        Company("TCS", "TCS.NS", "Tata Consultancy Services", aliases=("TCS", "Tata Consultancy")),
        Company("INFY", "INFY.NS", "Infosys", aliases=("Infosys", "Infy")),
        Company("LT", "LT.NS", "Larsen & Toubro", aliases=("L&T", "LT", "Larsen and Toubro")),
        Company("HDFCBANK", "HDFCBANK.NS", "HDFC Bank", aliases=("HDFC Bank",)),
        Company("ITC", "ITC.NS", "ITC", aliases=("ITC",)),
    ]
)


def test_find_in_text_order_and_aliases():
    assert U.find_in_text("Compare Infy and TCS margins") == ["INFY", "TCS"]
    assert U.find_in_text("What did L&T report?") == ["LT"]


def test_short_aliases_are_case_sensitive():
    assert U.find_in_text("it is what it is, nothing about itc") == []
    assert U.find_in_text("ITC results") == ["ITC"]


def test_resolve_exact_and_fuzzy():
    assert U.resolve("hdfc bank") == "HDFCBANK"
    assert U.resolve("Infosys Ltd") == "INFY"
    assert U.resolve("Larsen and Tubro") == "LT"      # typo -> fuzzy match
    assert U.resolve("Zentrix Labs") is None


def test_bundled_universe_loads():
    u = Universe.load()
    assert u.get("TCS").yf_symbol == "TCS.NS"
    assert u.get("HDFCBANK").financial is True
