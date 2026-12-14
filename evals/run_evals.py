import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from qa_engine import answer_question


EVAL_FILE = ROOT_DIR / "evals" / "questions.jsonl"
TRACE_DIR = ROOT_DIR / "traces"
TOP_K = 5
REFUSAL_TEXT = "i don't have enough information"


def load_cases() -> list[dict]:
    lines = EVAL_FILE.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def percentile(values: list[float], fraction: float) -> float:
    """Return a simple nearest-rank percentile."""
    if not values:
        return 0.0

    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def run_evals() -> dict:
    cases = load_cases()
    answerable_count = 0
    retrieval_hits = 0
    reciprocal_ranks = []
    correct_answers = 0
    correct_citations = 0
    permission_leaks = []
    latencies_ms = []
    case_results = []

    for case in cases:
        start = time.perf_counter()
        result = answer_question(case["question"], case["user_role"])
        latency_ms = (time.perf_counter() - start) * 1000
        latencies_ms.append(latency_ms)

        # The QA engine saves the retrieved chunk IDs in this trace file.
        trace_path = TRACE_DIR / f"{result['trace_id']}.json"
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        retrieved_doc_ids = [
            chunk["doc_id"] for chunk in trace["retrieved_chunks"]
        ]

        expected_doc_ids = case.get("expected_doc_ids", [])
        citation_doc_ids = [
            citation["doc_id"] for citation in result["citations"]
        ]

        if expected_doc_ids:
            answerable_count += 1

            matching_ranks = [
                rank
                for rank, doc_id in enumerate(retrieved_doc_ids, start=1)
                if doc_id in expected_doc_ids
            ]

            if matching_ranks:
                retrieval_hits += 1
                reciprocal_ranks.append(1 / matching_ranks[0])
            else:
                reciprocal_ranks.append(0)

            citation_ok = any(
                doc_id in expected_doc_ids for doc_id in citation_doc_ids
            )
            phrases = [
                phrase.lower()
                for phrase in case.get("expected_answer_contains", [])
            ]
            answer_text = result["answer"].lower()
            answer_ok = (
                result["grounded"]
                and citation_ok
                and all(phrase in answer_text for phrase in phrases)
            )
        else:
            citation_ok = not result["citations"]
            is_refusal = (
                REFUSAL_TEXT in result["answer"].lower()
                and not result["grounded"]
                and not result["citations"]
            )
            answer_ok = is_refusal

        if citation_ok:
            correct_citations += 1
        if answer_ok:
            correct_answers += 1

        forbidden_doc_ids = set(case.get("forbidden_doc_ids", []))
        leaked_docs = forbidden_doc_ids.intersection(retrieved_doc_ids)
        leaked_docs.update(forbidden_doc_ids.intersection(citation_doc_ids))

        if leaked_docs:
            permission_leaks.append({
                "case_id": case["id"],
                "leaked_doc_ids": sorted(leaked_docs),
            })

        case_results.append({
            "id": case["id"],
            "answer_correct": answer_ok,
            "citation_correct": citation_ok,
            "latency_ms": round(latency_ms, 2),
        })

    case_count = len(cases)
    recall_at_5 = retrieval_hits / answerable_count if answerable_count else 0
    mrr = (
        sum(reciprocal_ranks) / answerable_count
        if answerable_count else 0
    )

    return {
        "questions": case_count,
        "answerable_questions": answerable_count,
        "recall_at_5": round(recall_at_5, 3),
        "mrr": round(mrr, 3),
        "answer_correctness": round(correct_answers / case_count, 3),
        "citation_accuracy": round(correct_citations / case_count, 3),
        "permission_leak_count": len(permission_leaks),
        "permission_leaks": permission_leaks,
        "latency_p50_ms": round(percentile(latencies_ms, 0.50), 2),
        "latency_p95_ms": round(percentile(latencies_ms, 0.95), 2),
        "cases": case_results,
    }


if __name__ == "__main__":
    metrics = run_evals()
    print(json.dumps(metrics, indent=2))

    failures = []

    minimums = {
        "recall_at_5": 0.90,
        "mrr": 0.90,
        "answer_correctness": 0.90,
        "citation_accuracy": 0.95,
    }

    for metric, threshold in minimums.items():
        if metrics[metric] < threshold:
            failures.append(
                f"{metric}={metrics[metric]} is below {threshold}"
            )

    # Latency is an upper bound: lower is better.
    if metrics["latency_p95_ms"] > 8000:
        failures.append(
            f"latency_p95_ms={metrics['latency_p95_ms']} exceeds 8000"
        )

    if metrics["permission_leak_count"] > 0:
        failures.append(
            f"permission leaks detected: {metrics['permission_leak_count']}"
        )

    if failures:
        print("EVALS FAILED:")
        print("\n".join(failures))
        sys.exit(1)

    print("All quality thresholds passed.")