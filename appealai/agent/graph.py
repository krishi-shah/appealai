"""classify -> plan -> retrieve -> draft -> verify (-> draft once more on failure) -> finalize."""

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from appealai.agent import prompts
from appealai.agent.budget import Budget, trim
from appealai.agent.evidence import EvidenceStore, Kind
from appealai.agent.llm import ChatClient, DraftError
from appealai.agent.schemas import AppealLetter, Problem, VerificationReport, letter_schema
from appealai.agent.verify import verify
from appealai.ingest.demo_denials import requested_service
from appealai.ingest.findings_splitter import sentences
from appealai.retrieval.search import Hit
from appealai.tracing import tracer

MAX_DRAFTS = 2
MAX_CRITERIA = 5
# Policy passages without criterion ids (HICRIC) are cited as P evidence but not checked as criteria.
MAX_POLICY_PASSAGES = 3
EVIDENCE_SOURCES = ["guideline", "pubmed", "fda_label", "regulation"]


class Retriever(Protocol):
    def search(self, query: str, *, source_types: list[str] | None = None, k: int = 8) -> list[Hit]: ...
    def won_cases(
        self, case_facts: str, *, k: int = 3, exclude_keys: frozenset[str] = frozenset()
    ) -> list[Hit]: ...


class Classifier(Protocol):
    def predict(self, case_facts: str) -> dict[str, Any]: ...


@dataclass
class Deps:
    llm: ChatClient
    retriever: Retriever
    classifier: Classifier | None = None
    criterion_min_score: float = 0.0


class Citation(BaseModel):
    evidence_id: str
    kind: str
    text: str
    source: dict[str, Any]


class AppealResult(BaseModel):
    letter_text: str
    letter: AppealLetter | None
    citations: list[Citation]
    verification: VerificationReport
    unresolved: list[str]
    review_type: str
    overturn_probability: float | None
    drafts: int
    error: str | None = None
    timings: dict[str, float]


class State(TypedDict, total=False):
    denial_letter: str
    case_summary: str
    review_type: str
    overturn_probability: float | None
    query: str
    criteria: dict[str, str]
    policies: list[Hit]
    exclude_keys: list[str]
    store: EvidenceStore
    letter: AppealLetter | None
    report: VerificationReport
    problems: list[str]
    drafts: int
    error: str | None
    timings: dict[str, float]


def guess_review_type(denial_letter: str) -> str:
    """Fallback when no classifier is loaded: read the plan's stated reason."""
    text = denial_letter.lower()
    if re.search(r"experimental|investigational", text):
        return "experimental"
    if re.search(r"\burgent|emergen", text):
        return "urgent_care"
    return "medical_necessity"


def _timed(name: str, fn):  # type: ignore[no-untyped-def]
    def run(state: State) -> dict[str, Any]:
        started = time.perf_counter()
        with tracer.start_as_current_span(f"appeal.{name}"):
            out = fn(state)
        timings = dict(state.get("timings", {}))
        timings[name] = timings.get(name, 0.0) + time.perf_counter() - started
        return {**out, "timings": timings}

    return run


def policy_query(case_summary: str) -> str:
    """The coverage policy search query: the requested service, else the start of the summary."""
    first = sentences(case_summary)[0] if case_summary.strip() else ""
    return requested_service(first) or case_summary[:300]


def evidence_query(query: str, review_type: str) -> str:
    """The medical evidence search query: the policy query plus the review type's wording."""
    return f"{query} {prompts.REVIEW_TYPE_TEXT[review_type]}"


def make_nodes(deps: Deps) -> dict[str, Any]:
    """The graph's steps, also used on their own to build training examples."""

    def classify(state: State) -> dict[str, Any]:
        if deps.classifier:
            out = deps.classifier.predict(state["case_summary"])
            return {
                "review_type": out["review_type"],
                "overturn_probability": out.get("overturn_probability"),
            }
        return {"review_type": guess_review_type(state["denial_letter"]), "overturn_probability": None}

    def plan(state: State) -> dict[str, Any]:
        query = policy_query(state["case_summary"])
        hits = deps.retriever.search(query, source_types=["coverage_policy"], k=8)
        relevant = [h for h in hits if h.score >= deps.criterion_min_score]
        criteria = {h.criterion_id: h.text for h in relevant if h.criterion_id}
        policies = [h for h in relevant if not h.criterion_id][:MAX_POLICY_PASSAGES]
        return {
            "query": query,
            "criteria": dict(list(criteria.items())[:MAX_CRITERIA]),
            "policies": policies,
        }

    def retrieve(state: State) -> dict[str, Any]:
        store = EvidenceStore()
        for s in sentences(state["case_summary"]):
            store.add("R", s, {"from": "case_summary"})
        frame = prompts.draft_messages(state["review_type"], store, list(state["criteria"]))
        budget = Budget(used=sum(len(m["content"]) for m in frame))
        for s in sentences(state["denial_letter"]):
            if re.search(
                r"because|not medically|experimental|investigational|not (considered )?urgent|unable to approve",
                s,
                re.I,
            ) and budget.take(s):
                store.add("R", s, {"from": "denial_letter"})
        for cid, text in state["criteria"].items():
            text = trim(text)
            if budget.take(text):
                store.add("P", text, {"criterion_id": cid}, criterion_id=cid)
        for h in state.get("policies", []):
            text = trim(h.text)
            if budget.take(text):
                store.add("P", text, {"chunk_id": h.chunk_id, "header": h.header, "url": h.url})
        query = evidence_query(state["query"], state["review_type"])
        evidence = deps.retriever.search(query, source_types=EVIDENCE_SOURCES, k=6)
        exclude = frozenset(state.get("exclude_keys", []))
        won = [
            h
            for h in deps.retriever.won_cases(state["case_summary"], k=3, exclude_keys=exclude)
            if h.chunk_id not in exclude
        ]
        # Alternate E and W in rank order so a tight budget keeps the best of each.
        ranked: list[tuple[Kind, Hit]] = []
        for i in range(max(len(evidence), len(won))):
            ranked += [("E", h) for h in evidence[i : i + 1]] + [("W", h) for h in won[i : i + 1]]
        for kind, h in ranked:
            text = trim(h.text)
            if budget.take(text):
                store.add(kind, text, {"chunk_id": h.chunk_id, "header": h.header, "url": h.url})
        return {"store": store}

    def draft(state: State) -> dict[str, Any]:
        messages = prompts.draft_messages(state["review_type"], state["store"], list(state["criteria"]))
        if state.get("problems"):
            messages.append(prompts.retry_message(state["problems"]))
        try:
            bounded = letter_schema(list(state["store"].items), list(state["criteria"]))
            letter = deps.llm.structured(messages, AppealLetter, json_schema=bounded)
            error = None
        except DraftError as e:
            letter, error = None, str(e)
        return {"letter": letter, "drafts": state.get("drafts", 0) + 1, "error": error}

    def check(state: State) -> dict[str, Any]:
        required = list(state["criteria"])
        letter = state.get("letter")
        if letter is None:
            report = VerificationReport(
                passed=False,
                problems=[
                    Problem(
                        code="empty_letter",
                        message=f"The output was not a valid letter ({state.get('error')}).",
                    )
                ],
                criteria_required=required,
                criteria_covered=[],
            )
        else:
            report = verify(letter, state["store"], required)
        return {"report": report, "problems": [p.message for p in report.problems]}

    return {"classify": classify, "plan": plan, "retrieve": retrieve, "draft": draft, "verify": check}


def prepare_evidence(
    denial_letter: str,
    case_summary: str,
    review_type: str,
    deps: Deps,
    exclude_keys: frozenset[str] = frozenset(),
) -> State:
    """Plan and retrieve as the graph does, for a known review type, without drafting."""
    nodes = make_nodes(deps)
    state: State = {
        "denial_letter": denial_letter,
        "case_summary": case_summary,
        "review_type": review_type,
        "exclude_keys": sorted(exclude_keys),
    }
    state.update(nodes["plan"](state))  # type: ignore[typeddict-item]
    state.update(nodes["retrieve"](state))  # type: ignore[typeddict-item]
    return state


def build_graph(deps: Deps):  # type: ignore[no-untyped-def]
    def after_check(state: State) -> str:
        return "draft" if not state["report"].passed and state["drafts"] < MAX_DRAFTS else "end"

    g = StateGraph(State)
    for name, fn in make_nodes(deps).items():
        g.add_node(name, _timed(name, fn))
    g.add_edge(START, "classify")
    g.add_edge("classify", "plan")
    g.add_edge("plan", "retrieve")
    g.add_edge("retrieve", "draft")
    g.add_edge("draft", "verify")
    g.add_conditional_edges("verify", after_check, {"draft": "draft", "end": END})
    return g.compile()


def render_letter(letter: AppealLetter) -> str:
    body = [
        " ".join(f"{c.text} [{', '.join(c.evidence_ids)}]" for c in p.claims)
        for p in letter.paragraphs
        if p.claims
    ]
    return "\n\n".join(["To the Appeals Department,", *body, "Sincerely,"])


def finalize(state: State) -> AppealResult:
    store, report, letter = state["store"], state["report"], state.get("letter")
    unresolved = [
        f"Criterion {cid} could not be supported from the evidence: {state['criteria'][cid]}"
        for cid in report.criteria_required
        if cid not in report.criteria_covered
    ]
    if not state["criteria"]:
        unresolved.append(
            "No coverage policy criteria matched this request, so policy requirements were not checked."
        )
    cited = sorted({e for c in letter.claims() for e in c.evidence_ids} if letter else set())
    citations = [
        Citation(evidence_id=e, kind=ev.kind, text=ev.text, source=ev.source)
        for e in cited
        if (ev := store.get(e))
    ]
    error = None
    if letter is None:
        error = (
            f"The model could not produce a valid letter after {state['drafts']} tries: {state.get('error')}"
        )
    return AppealResult(
        letter_text=render_letter(letter) if letter else "",
        letter=letter,
        citations=citations,
        verification=report,
        unresolved=unresolved,
        review_type=state["review_type"],
        overturn_probability=state.get("overturn_probability"),
        drafts=state["drafts"],
        error=error,
        timings=state.get("timings", {}),
    )


def run_appeal(denial_letter: str, case_summary: str, deps: Deps) -> AppealResult:
    state = build_graph(deps).invoke({"denial_letter": denial_letter, "case_summary": case_summary})
    return finalize(state)  # type: ignore[arg-type]


def stream_appeal(denial_letter: str, case_summary: str, deps: Deps) -> Iterator[str | AppealResult]:
    """Yields each step name as it finishes, then the result."""
    state: dict[str, Any] = {"denial_letter": denial_letter, "case_summary": case_summary}
    for update in build_graph(deps).stream(state, stream_mode="updates"):
        for step, changes in update.items():
            state.update(changes or {})
            yield step
    yield finalize(state)  # type: ignore[arg-type]
