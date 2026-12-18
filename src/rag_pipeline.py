"""Ask one question from Python or via python -m src.rag_pipeline."""

import argparse
import json
from time import perf_counter

from src import config
from src.generator import create_client, generate_answer
from src.retriever import retrieve


def run_pipeline(question: str, top_k: int = config.TOP_K, *, retrieve_only=False, resources=None) -> dict:
    question = question.strip()
    if not question or top_k < 1:
        raise ValueError("Provide a non-empty question and a positive top_k.")
    client = None if retrieve_only else create_client()
    try:
        start = perf_counter()
        chunks = retrieve(question, top_k, resources=resources)
        result = {
            "question": question,
            "retrieval_time_ms": round((perf_counter() - start) * 1000, 2),
            "retrieved_chunks": chunks,
        }
        if client is not None:
            start = perf_counter()
            answer, sources = generate_answer(question, chunks, client)
            result.update(
                answer=answer,
                sources=sources,
                generation_time_ms=round((perf_counter() - start) * 1000, 2),
            )
        return result
    finally:
        if client is not None:
            client.close()


def main():
    parser = argparse.ArgumentParser(description="Ask a question about the indexed documents.")
    parser.add_argument("question", help="Question enclosed in quotes")
    parser.add_argument("--top-k", type=int, default=config.TOP_K, help="Number of chunks")
    parser.add_argument("--retrieve-only", action="store_true", help="Skip Groq generation")
    args = parser.parse_args()
    try:
        result = run_pipeline(args.question, args.top_k, retrieve_only=args.retrieve_only)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
