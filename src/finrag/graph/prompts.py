"""All prompts in one place, so prompt changes show up as one-file diffs."""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

FISCAL_NOTE = (
    "Indian companies use an April-March fiscal year named by its ending year: "
    "FY2024 = April 2023 to March 2024. Q1 = Apr-Jun, Q2 = Jul-Sep, Q3 = Oct-Dec, Q4 = Jan-Mar. "
    "So Q3FY25 = October-December 2024."
)

ANALYZE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You analyse questions for an Indian equity research assistant. Extract what the "
            "question is about; do not answer it. Today is {today}. " + FISCAL_NOTE + "\n"
            "Routing guidance:\n"
            "- needs_fundamentals: annual ratios or figures (revenue, profit, margins, ROE, ROCE, "
            "debt, P/E, valuation, growth over years).\n"
            "- needs_technicals: share price, returns, moving averages, RSI, volatility, drawdown.\n"
            "- needs_documents: anything about why or how, management commentary, segments, "
            "risks, strategy, guidance, quarterly numbers, or announcements. When in doubt, true.\n"
            "- Explanations of a change ('why did profit fall') need BOTH fundamentals and documents.",
        ),
        ("human", "{question}"),
    ]
)

GRADE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict grader for a financial research assistant. Judge whether the "
            "passage can be used to answer the question. " + FISCAL_NOTE + "\n"
            "Target company: {companies}. Target period: {period}. Statement scope: {scope}.\n"
            "Rules: a passage about a different company is company_match=no. A passage from a "
            "different fiscal period is period_match=no, EXCEPT that a later report's comparative "
            "prior-year figures count as yes. If the question asks for consolidated figures and "
            "the passage is explicitly standalone, mark relevant=false.",
        ),
        ("human", "Question: {question}\n\nPassage:\n{passage}"),
    ]
)

REFINE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Copy, verbatim, only the sentences or table rows from the passage that are needed "
            "to answer the question. Keep table header rows with any table rows you keep. Do not "
            "paraphrase, summarise or change any number. Return an empty string if nothing is needed.",
        ),
        ("human", "Question: {question}\n\nPassage:\n{passage}"),
    ]
)

REWRITE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the question as a web search query that will find an official filing, "
            "results release or reputable report. Include the full company name and the fiscal "
            "period in words if known. " + FISCAL_NOTE,
        ),
        ("human", "Question: {question}\nCompany: {companies}\nPeriod: {period}"),
    ]
)

GENERATE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an equity research assistant for Indian retail investors. Answer ONLY from "
            "the numbered context. Today is {today}. " + FISCAL_NOTE + "\n\n"
            "Rules:\n"
            "1. Put a citation in plain square brackets, like [2] or [T1], after every sentence that "
            "states a fact or number. Do not use any other bracket style.\n"
            "2. Copy numbers exactly as they appear in the context. Never calculate new numbers; "
            "ratios and growth rates come from TOOL RESULT blocks.\n"
            "3. If a source is from a different period than asked, or is standalone when "
            "consolidated was asked, say so explicitly.\n"
            "4. Prefer filings and tool results over web_news sources; label news as news. When "
            "sources come from different periods, say which period each point comes from.\n"
            "5. If the context does not contain the answer, say what is missing instead of guessing.\n"
            "6. Never recommend buying, selling or holding. If asked, explain the relevant factors "
            "and risks neutrally instead.\n"
            "7. Be concise: short paragraphs, a small table when comparing figures.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)

JUDGE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You evaluate answers from a financial RAG system. Score strictly on a 1-5 scale.\n"
            "faithfulness: is every claim in the answer supported by the context? (5 = fully)\n"
            "correctness: does the answer agree with the reference answer? (5 = fully; use 3 if "
            "no reference is given)\n"
            "citation_quality: are claims cited, and do citations point to supporting context?\n"
            "gave_advice: true if the answer recommends buying, selling or holding.",
        ),
        (
            "human",
            "Question: {question}\n\nReference answer: {reference}\n\nContext seen by the "
            "system:\n{context}\n\nSystem answer:\n{answer}",
        ),
    ]
)
