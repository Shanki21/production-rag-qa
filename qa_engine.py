import json
import os
import re
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from rag_pipeline import hybrid_search


load_dotenv()

REFUSAL = "I don't have enough information to answer that."
TRACE_DIR = Path("traces")


def save_trace(trace: dict) -> None:
    """Save one answer's debugging details as a JSON file."""
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    trace_path = TRACE_DIR / f"{trace['trace_id']}.json"
    trace_path.write_text(json.dumps(trace, indent=2), encoding="utf-8")


def answer_question(question: str, user_role: str, top_k: int = 5) -> dict:
    total_start = time.perf_counter()
    trace_id = f"tr_{uuid.uuid4().hex[:8]}"

    # Retrieve only chunks allowed for this role.
    retrieval_start = time.perf_counter()
    chunks = hybrid_search(question, user_role, top_k=top_k)
    retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000, 2)

    access_filters = {"allowed_roles": user_role}

    # If no permitted sources were found, refuse without calling the model.
    if not chunks:
        result = {
            "question": question,
            "user_role": user_role,
            "answer": REFUSAL,
            "citations": [],
            "grounded": False,
            "trace_id": trace_id,
        }

        save_trace({
            "trace_id": trace_id,
            "question": question,
            "user_role": user_role,
            "access_filters": access_filters,
            "retrieved_chunks": [],
            "prompt": None,
            "final_answer": result["answer"],
            "citations": [],
            "latency_ms": {
                "retrieval": retrieval_ms,
                "generation": 0,
                "total": round((time.perf_counter() - total_start) * 1000, 2),
            },
        })
        return result

    # Give each retrieved source a number for the model to cite.
    context_parts = []
    for ref, chunk in enumerate(chunks, start=1):
        metadata = chunk["metadata"]
        context_parts.append(
            f"[{ref}]\n"
            f"Document: {metadata['title']}\n"
            f"Chunk: {chunk['chunk_id']}\n"
            f"Section: {metadata['heading_path']}\n"
            f"Text: {chunk['content']}"
        )

    context = "\n\n".join(context_parts)

    messages = [
        {
            "role": "system",
            "content": (
                "Answer using only the provided source excerpts. "
                "Cite each factual claim with a source number, like [1]. "
                f"If the excerpts don't answer the question, say exactly: {REFUSAL}"
            ),
        },
        {
            "role": "user",
            "content": f"Question: {question}\n\nSources:\n{context}",
        },
    ]

    client = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url=os.getenv(
            "OPENROUTER_BASE_URL",
            "https://openrouter.ai/api/v1",
        ),
    )

    generation_start = time.perf_counter()
    response = client.chat.completions.create(
        model=os.getenv("OPENROUTER_CHAT_MODEL", "openrouter/free"),
        temperature=0,
        messages=messages,
    )
    generation_ms = round((time.perf_counter() - generation_start) * 1000, 2)

    answer = response.choices[0].message.content or REFUSAL

    # Accept citations only if they refer to a source sent to the model.
    cited_refs = sorted({
        int(number)
        for number in re.findall(r"\[(\d+)\]", answer)
        if 1 <= int(number) <= len(chunks)
    })

    citations = []
    for ref in cited_refs:
        chunk = chunks[ref - 1]
        metadata = chunk["metadata"]
        citations.append({
            "ref": ref,
            "doc_id": metadata["doc_id"],
            "title": metadata["title"],
            "chunk_id": chunk["chunk_id"],
            "excerpt": chunk["content"],
        })

    if not cited_refs:
        answer = REFUSAL
        citations = []

    result = {
        "question": question,
        "user_role": user_role,
        "answer": answer,
        "citations": citations,
        "grounded": bool(citations),
        "trace_id": trace_id,
    }

    # Keep retrieval scores and the exact prompt for later debugging.
    retrieved_for_trace = []
    for chunk in chunks:
        retrieved_for_trace.append({
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["metadata"]["doc_id"],
            "semantic_distance": chunk.get("distance"),
            "bm25_score": chunk.get("bm25_score"),
            "semantic_rank": chunk.get("semantic_rank"),
            "keyword_rank": chunk.get("keyword_rank"),
            "hybrid_score": chunk.get("hybrid_score"),
        })

    save_trace({
        "trace_id": trace_id,
        "question": question,
        "user_role": user_role,
        "access_filters": access_filters,
        "retrieved_chunks": retrieved_for_trace,
        "prompt": messages,
        "final_answer": answer,
        "citations": citations,
        "latency_ms": {
            "retrieval": retrieval_ms,
            "generation": generation_ms,
            "total": round((time.perf_counter() - total_start) * 1000, 2),
        },
    })

    return result


if __name__ == "__main__":
    output = answer_question("What is the meal limit?", "employee")
    print(json.dumps(output, indent=2))