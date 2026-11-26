"""
Research dashboard.

    streamlit run app/dashboard.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from finrag.config import DISCLAIMER, VARIANTS  # noqa: E402

st.set_page_config(page_title="FinCRAG stock research", page_icon="📑", layout="wide")

VERDICT_TEXT = {
    "correct": "Answered from filings that passed grading",
    "ambiguous": "Filings were partly relevant, so trusted web sources were added",
    "incorrect": "No indexed filing fit, so the answer uses trusted web sources",
    "skipped": "Grading is off in this pipeline variant",
    "tools_only": "Answered from computed financial data",
    "no_evidence": "No reliable evidence found",
}
VARIANT_HELP = (
    "fin_crag is the full pipeline. generic_crag approximates the original CRAG (binary grading, "
    "open web). vanilla is retrieval + generation only. Switch to compare answers live."
)


# ------------------------------------------------------------------ loading
@st.cache_resource(show_spinner="Loading models and the document index…")
def base_pipeline():
    from finrag.factory import build_pipeline

    return build_pipeline()


@st.cache_resource
def pipeline_for(variant: str):
    base = base_pipeline()
    return base if variant == base.config.name else base.with_config(VARIANTS[variant])


@st.cache_data(ttl=3600, show_spinner=False)
def fundamentals(ticker: str):
    return base_pipeline().tools.fundamentals(ticker)


@st.cache_data(ttl=3600, show_spinner=False)
def prices_with_indicators(ticker: str) -> pd.DataFrame:
    from finrag.tools.technicals import add_indicators

    return add_indicators(base_pipeline().tools.market.prices(ticker, "2y"))


try:
    pipe = base_pipeline()
except FileNotFoundError as exc:
    st.error(f"The document index is missing. {exc}")
    st.markdown("Add PDFs to `data/raw/` (see README › Data collection), then run `python -m finrag.ingestion.ingest`.")
    st.stop()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("FinCRAG")
    company = st.selectbox("Company", pipe.universe.all(), format_func=lambda c: f"{c.name} ({c.ticker})")
    variant = st.radio("Pipeline", list(VARIANTS), index=list(VARIANTS).index("fin_crag"), help=VARIANT_HELP)
    show_trace = st.toggle("Show how each answer was produced", value=True)
    if pipe.web is None:
        st.info("Web fallback is off. Set TAVILY_API_KEY to enable it.")
    st.caption(DISCLAIMER)

ticker = company.ticker
tab_ask, tab_fin, tab_tech, tab_report = st.tabs(["Ask", "Financials", "Price and technicals", "Research report"])


# ------------------------------------------------------------------ ask
def render_answer(r) -> None:
    st.markdown(r.answer)
    st.caption(f"{VERDICT_TEXT.get(r.verdict, r.verdict)}. Took {r.latency_s}s and {r.llm_calls} LLM calls.")
    if r.unverified_numbers:
        st.warning(
            "These numbers could not be matched to the sources and should be checked: "
            + ", ".join(r.unverified_numbers)
        )
    if r.citations:
        with st.expander(f"Sources ({len(r.citations)})"):
            for c in r.citations:
                st.markdown(f"**[{c.id}]** {c.label}" + (f" — [link]({c.url})" if c.url else ""))
    if show_trace:
        with st.expander("How this answer was produced"):
            st.code("\n".join(r.trace), language=None)
            if r.grades:
                st.dataframe(pd.DataFrame(r.grades), hide_index=True, use_container_width=True)


with tab_ask:
    history = st.session_state.setdefault("history", [])
    if not history:
        st.write(f"Ask anything about {company.name}'s filings, financials or share price. Try:")
        examples = [
            f"What drove {company.name}'s profit change in the latest fiscal year?",
            f"What are the major risks {company.name} discloses?",
            f"How has {company.name}'s share price performed over the past year?",
        ]
        for i, ex in enumerate(examples):
            if st.button(ex, key=f"ex{i}"):
                st.session_state["pending"] = ex
                st.rerun()
    for item in history:
        with st.chat_message("user"):
            st.markdown(item.question)
        with st.chat_message("assistant"):
            render_answer(item)

    question = st.chat_input(f"Ask about {company.name}…") or st.session_state.pop("pending", None)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Reading filings…"):
                try:
                    result = pipeline_for(variant).ask(question, ticker_hint=ticker)
                except Exception as exc:
                    st.error(f"The question could not be answered: {exc}")
                    st.stop()
            render_answer(result)
        history.append(result)
        st.rerun()

# ------------------------------------------------------------------ financials
with tab_fin:
    with st.spinner("Computing ratios…"):
        f = fundamentals(ticker)
    if f.error:
        st.error(f"Financial data is unavailable for {ticker}: {f.error}")
    else:
        st.markdown(f.content)
        st.caption(f.source)
        df = pd.DataFrame(f.data["ratios"]).set_index("fiscal_year").tail(4)
        df.index = [f"FY{y % 100:02d}" for y in df.index]
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            for col, name in [("revenue_cr", "Revenue"), ("net_income_cr", "Net profit")]:
                if col in df:
                    fig.add_bar(x=df.index, y=df[col], name=name)
            fig.update_layout(title="Revenue and net profit (₹ crore)", barmode="group", height=360, margin=dict(t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = go.Figure()
            for col, name in [("operating_margin_pct", "Operating margin"), ("net_margin_pct", "Net margin"), ("roe_pct", "ROE")]:
                if col in df and df[col].notna().any():
                    fig.add_scatter(x=df.index, y=df[col], name=name, mode="lines+markers")
            fig.update_layout(title="Profitability (%)", height=360, margin=dict(t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ technicals
with tab_tech:
    try:
        with st.spinner("Loading prices…"):
            px = prices_with_indicators(ticker)
        t = base_pipeline().tools.technicals(ticker)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
        fig.add_candlestick(x=px.index, open=px.Open, high=px.High, low=px.Low, close=px.Close, name="Price", row=1, col=1)
        for col in ("SMA50", "SMA200"):
            fig.add_scatter(x=px.index, y=px[col], name=col, mode="lines", line=dict(width=1.4), row=1, col=1)
        fig.add_scatter(x=px.index, y=px.RSI14, name="RSI(14)", mode="lines", row=2, col=1)
        for level in (30, 70):
            fig.add_hline(y=level, line_dash="dot", line_width=1, row=2, col=1)
        fig.update_layout(height=620, xaxis_rangeslider_visible=False, margin=dict(t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)
        if not t.error:
            st.markdown(t.content)
            st.caption(t.source + ". Descriptive only, not a trading signal.")
    except Exception as exc:
        st.error(f"Price data is unavailable for {ticker}: {exc}")

# ------------------------------------------------------------------ report
with tab_report:
    st.write(
        f"Builds a sourced research report on {company.name}: financials, valuation, technicals, "
        "business overview, performance drivers, risks, outlook, announcements and news. "
        "It runs about a dozen pipeline queries, so expect a minute or two."
    )
    include_news = st.checkbox("Include recent news", value=pipe.web is not None, disabled=pipe.web is None)
    if st.button("Generate report", type="primary"):
        from finrag.report import generate_report

        with st.spinner(f"Researching {company.name}…"):
            try:
                md = generate_report(pipe, ticker, include_news=include_news).to_markdown()
                st.session_state[f"report_{ticker}"] = md
            except Exception as exc:
                st.error(f"The report could not be generated: {exc}")
    md = st.session_state.get(f"report_{ticker}")
    if md:
        st.download_button("Download report (.md)", md, file_name=f"{ticker}_research_report.md")
        st.markdown(md)
