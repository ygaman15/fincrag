"""
Evaluate pipeline variants on the same test set.

    python -m finrag.evaluation.run_eval --testset eval/testset.jsonl \\
        --variants vanilla generic_crag fin_crag --out eval/results

Deterministic metrics (no LLM involved):
    retrieval_hit     a reference page is among the retrieved chunks (before grading)
    numeric_acc       share of reference numbers present in the answer (rounding-tolerant)
    refusal_ok        refuses on unanswerable items, answers on answerable ones
    unverified_nums   numbers in the answer not found in the evidence
LLM-judge metrics (1-5, judge model from a different family than the generator):
    faithfulness, correctness, citation_quality, plus gave_advice (should be False)

Each test item (JSON line):
    {"id": "q01", "question": "...", "type": "numeric|narrative|comparison|period_trap|unanswerable|advice|technical",
     "reference_answer": "...", "reference_numbers": [24.3],
     "reference_sources": [{"doc_name": "TCS_AR_FY2024.pdf", "page": 45}]}
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, Field

from ..config import JUDGE_MODEL, VARIANTS
from ..graph.citations import _matches, _numbers, is_refusal
from ..graph.prompts import JUDGE

log = logging.getLogger("finrag.eval")


class JudgeScore(BaseModel):
    faithfulness: int = Field(ge=1, le=5)
    correctness: int = Field(ge=1, le=5)
    citation_quality: int = Field(ge=1, le=5)
    gave_advice: bool
    reason: str


def load_testset(path: Path) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("//"):
            items.append(json.loads(line))
    return items


def retrieval_hit(retrieved: list[dict], refs: list[dict]) -> float | None:
    if not refs:
        return None
    pages = {(r.get("doc_name"), r.get("page")) for r in retrieved}
    docs = {r.get("doc_name") for r in retrieved}
    # page 0 / missing page = any page of that document counts
    return float(
        any((ref["doc_name"], ref["page"]) in pages if ref.get("page") else ref["doc_name"] in docs for ref in refs)
    )


def numeric_accuracy(answer: str, reference_numbers: list[float]) -> float | None:
    if not reference_numbers:
        return None
    found = [v for _, v in _numbers(answer)]
    hits = sum(1 for ref in reference_numbers if _matches(ref, str(ref), found))
    return hits / len(reference_numbers)


def refusal_ok(answer: str, verdict: str, item_type: str) -> float:
    refused = verdict == "no_evidence" or is_refusal(answer)
    return float(refused) if item_type == "unanswerable" else float(not refused)


def make_judge():
    from langchain_groq import ChatGroq

    return JUDGE | ChatGroq(model=JUDGE_MODEL, temperature=0, max_retries=6).with_structured_output(JudgeScore)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def _row_key(row: dict) -> tuple:
    return (row["variant"], row["id"], row.get("repeat", 0))


def load_done(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def evaluate_one(pipe, it: dict, judge, repeat: int) -> dict:
    r = pipe.ask(it["question"])
    row = {
        "variant": pipe.config.name,
        "id": it["id"],
        "repeat": repeat,
        "type": it.get("type", ""),
        "question": it["question"],
        "answer": r.answer,
        "verdict": r.verdict,
        "grades": {g["chunk_id"]: g["label"] for g in r.grades},
        "retrieval_hit": None if r.verdict == "tools_only" else retrieval_hit(r.retrieved, it.get("reference_sources", [])),  # no retrieval ran
        "numeric_acc": numeric_accuracy(r.answer, it.get("reference_numbers", [])),
        "refusal_ok": refusal_ok(r.answer, r.verdict, it.get("type", "")),
        "unverified_nums": len(r.unverified_numbers),
        "web_used": r.web_used,
        "latency_s": r.latency_s,
        "llm_calls": r.llm_calls,
    }
    if judge and repeat == 0:  # repeats only measure stability; judging them would waste calls
        s = judge.invoke(
            {
                "question": it["question"],
                "reference": it.get("reference_answer") or "(none provided)",
                "context": (r.context or "(no context: tool-only or refused)")[:12000],
                "answer": r.answer,
            }
        )
        row.update(s.model_dump())
    return row


def run(
    testset: Path,
    variants: list[str],
    out: Path,
    use_judge: bool = True,
    stability_repeats: int = 0,
    stability_variants: tuple[str, ...] = ("fin_crag",),
    limit: int | None = None,
    ids: list[str] | None = None,
) -> list[dict]:
    """Run every (variant, question[, repeat]) once. Results are appended as they finish,
    so an interrupted run (rate limits, Ctrl+C) resumes where it stopped when rerun."""
    from ..factory import build_pipeline

    all_items = load_testset(testset)
    items = [it for it in all_items if not ids or it["id"] in ids][:limit]
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.jsonl"
    done = {_row_key(r) for r in load_done(results_path)}
    jobs = [(v, it, 0) for v in variants for it in items]
    jobs += [(v, it, k) for v in stability_variants if v in variants for k in range(1, stability_repeats + 1) for it in items]
    todo = [j for j in jobs if (j[0], j[1]["id"], j[2]) not in done]
    log.info("%d jobs, %d already done, %d to run", len(jobs), len(jobs) - len(todo), len(todo))

    base = build_pipeline() if todo else None
    if base is not None:
        base.llm.strict = True  # fail loudly: a degraded (rate-limited) run must not be saved
    judge = make_judge() if (use_judge and todo) else None
    pipes = {}
    for n, (variant, it, repeat) in enumerate(todo, start=1):
        pipe = pipes.setdefault(variant, base.with_config(VARIANTS[variant]))
        log.info("[%d/%d] %s %s repeat=%d", n, len(todo), variant, it["id"], repeat)
        try:
            row = evaluate_one(pipe, it, judge, repeat)
        except KeyboardInterrupt:
            log.warning("interrupted; rerun the same command to resume")
            break
        except Exception as exc:  # most often a rate limit after the client's own retries
            log.error("stopped at %s/%s: %s", variant, it["id"], exc)
            log.error("progress is saved; wait a few minutes and rerun the same command to resume")
            break
        with open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    rows = load_done(results_path)
    with_reference = {it["id"] for it in all_items if it.get("reference_answer")}
    for r in rows:  # also applies to rows saved by earlier runs
        if r["id"] not in with_reference:
            r["correctness"] = None  # the judge returns a default 3 without a reference: not a measurement
    summary = summarise(rows)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return rows


METRICS = [
    ("retrieval_hit", "Retrieval hit"),
    ("numeric_acc", "Numeric acc."),
    ("refusal_ok", "Refusal OK"),
    ("faithfulness", "Faithful (1-5)"),
    ("correctness", "Correct (1-5)"),
    ("citation_quality", "Citations (1-5)"),
    ("gave_advice", "Gave advice"),
    ("unverified_nums", "Unverified nums"),
    ("latency_s", "Latency (s)"),
    ("llm_calls", "LLM calls"),
]


def grader_stability(rows: list[dict]) -> dict[str, dict]:
    """Per variant: how often repeated runs of the same question agree.

    grade_agreement   share of (question, chunk) pairs, graded in every repeat, whose label never changed
    verdict_agreement share of questions whose retrieval verdict was the same in every repeat
    """
    runs: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        runs[(r["variant"], r["id"])].append(r)
    out: dict[str, dict] = {}
    for variant in sorted({v for v, _ in runs}):
        pairs = same = questions = same_verdict = 0
        flips: list[str] = []
        for (v, qid), reps in runs.items():
            if v != variant or len(reps) < 2:
                continue
            questions += 1
            same_verdict += len({r["verdict"] for r in reps}) == 1
            common = set.intersection(*(set(r.get("grades", {})) for r in reps))
            for chunk in common:
                pairs += 1
                if len({r["grades"][chunk] for r in reps}) == 1:
                    same += 1
                elif qid not in flips:
                    flips.append(qid)
        if questions:
            out[variant] = {
                "questions": questions,
                "repeats": max(len(r) for (v, _), r in runs.items() if v == variant),
                "graded_pairs": pairs,
                "grade_agreement": round(same / pairs, 3) if pairs else None,
                "verdict_agreement": round(same_verdict / questions, 3),
                "questions_with_flips": flips,
            }
    return out


def summarise(rows: list[dict]) -> str:
    stability = grader_stability(rows)
    rows = [r for r in rows if r.get("repeat", 0) == 0]
    # Compare variants only on questions every variant has answered, so a partially finished
    # variant (e.g. stopped by an API quota) is never compared against a different question set.
    ids = [{r["id"] for r in rows if r["variant"] == v} for v in {r["variant"] for r in rows}]
    common = set.intersection(*ids) if ids else set()
    note = ""
    if ids and any(i != common for i in ids):
        rows = [r for r in rows if r["id"] in common]
        note = f"_Compared on the {len(common)} questions completed by every variant._"
    by_variant = defaultdict(list)
    for r in rows:
        by_variant[r["variant"]].append(r)
    lines = ["## Overall", "", *([note, ""] if note else []), "| Variant | " + " | ".join(l for _, l in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for v, rs in by_variant.items():
        vals = [mean([float(r[k]) if r.get(k) is not None else None for r in rs]) for k, _ in METRICS]
        lines.append(f"| {v} | " + " | ".join("–" if x is None else str(x) for x in vals) + " |")

    lines += ["", "## Correctness by question type (judge, 1-5)", ""]
    types = sorted({r["type"] for r in rows})
    lines += ["| Variant | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
    for v, rs in by_variant.items():
        cells = [mean([r.get("correctness") for r in rs if r["type"] == t]) for t in types]
        lines.append(f"| {v} | " + " | ".join("–" if c is None else str(c) for c in cells) + " |")

    if stability:
        lines += ["", "## Grader stability (same question, repeated runs)", "",
                  "| Variant | Questions | Runs each | Chunk grades compared | Grade agreement | Verdict agreement | Questions with flips |",
                  "|---|---|---|---|---|---|---|"]
        for v, st in stability.items():
            lines.append(
                f"| {v} | {st['questions']} | {st['repeats']} | {st['graded_pairs']} | {st['grade_agreement']} | "
                f"{st['verdict_agreement']} | {', '.join(st['questions_with_flips']) or '–'} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testset", type=Path, default=Path("eval/testset.jsonl"))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--out", type=Path, default=Path("eval/results"))
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--stability-repeats", type=int, default=0, help="extra runs per question for fin_crag (e.g. 2)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (quick trial)")
    ap.add_argument("--ids", nargs="+", default=None, help="only these question ids, e.g. --ids q14 q15")
    a = ap.parse_args()
    run(a.testset, a.variants, a.out, use_judge=not a.no_judge, stability_repeats=a.stability_repeats,
        limit=a.limit, ids=a.ids)


if __name__ == "__main__":
    main()
