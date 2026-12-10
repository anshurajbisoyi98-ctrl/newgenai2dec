"""Evaluate retrieval and answers against the bundled generative AI guide."""

import argparse
from collections import Counter
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Sequence

from embed import embed_texts
from load import load_documents
from rag import generate_answer
from retrieve import retrieve
from split import Chunk, split_documents


@dataclass(frozen=True)
class EvaluationCase:
    question: str
    reference_answer: str
    relevant_chunk: str


EVALUATION_CASES = (
    EvaluationCase(
        question="How does a large language model generate text?",
        reference_answer=(
            "It predicts likely next tokens using the prompt and the text it has "
            "already generated. A token can be a whole word, part of a word, or "
            "punctuation."
        ),
        relevant_chunk=(
            "It generates text by predicting likely next tokens from the prompt "
            "and the text it has already produced."
        ),
    ),
    EvaluationCase(
        question="What are the four steps in a RAG workflow?",
        reference_answer=(
            "Load documents and split them into passages; embed the passages; "
            "embed the question and retrieve similar passages; then give the "
            "question and retrieved passages to a language model to generate "
            "an answer."
        ),
        relevant_chunk=(
            "1. Load documents and divide their text into smaller passages."
        ),
    ),
    EvaluationCase(
        question="What should someone do before relying on an important AI output?",
        reference_answer=(
            "Check it against reliable sources, especially for medical, legal, "
            "financial, or safety decisions, and verify any cited passages."
        ),
        relevant_chunk=(
            "Review important outputs against reliable sources, especially "
            "before using them for medical, legal, financial, or safety decisions."
        ),
    ),
)

DEFAULT_DOCUMENTS = Path(__file__).parent / "documents"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def token_f1(answer: str, reference_answer: str) -> float:
    """Return lexical token F1 for an answer and its reference."""
    answer_tokens = Counter(TOKEN_PATTERN.findall(answer.casefold()))
    reference_tokens = Counter(TOKEN_PATTERN.findall(reference_answer.casefold()))
    shared_tokens = sum((answer_tokens & reference_tokens).values())
    if not answer_tokens or not reference_tokens:
        return float(not answer_tokens and not reference_tokens)

    precision = shared_tokens / sum(answer_tokens.values())
    recall = shared_tokens / sum(reference_tokens.values())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def groundedness_score(answer: str, passages: Sequence[Chunk]) -> float:
    """Return the fraction of answer tokens also present in retrieved passages."""
    answer_tokens = Counter(TOKEN_PATTERN.findall(answer.casefold()))
    if not answer_tokens or not passages:
        return 0.0
    evidence_tokens = Counter(
        TOKEN_PATTERN.findall(
            " ".join(passage.text for passage in passages).casefold()
        )
    )
    supported_tokens = sum((answer_tokens & evidence_tokens).values())
    return supported_tokens / sum(answer_tokens.values())


def contains_relevant_chunk(passages: Sequence[Chunk], relevant_chunk: str) -> bool:
    """Check whether retrieved text contains the expected evidence excerpt."""
    return relevant_chunk_rank(passages, relevant_chunk) is not None


def relevant_chunk_rank(
    ranked_passages: Sequence[Chunk], relevant_chunk: str
) -> int | None:
    """Return the one-based rank of the first passage containing expected evidence."""
    expected = " ".join(relevant_chunk.split()).casefold()
    for rank, passage in enumerate(ranked_passages, start=1):
        if expected in " ".join(passage.text.split()).casefold():
            return rank
    return None


def evaluate(
    api_key: str,
    top_k: int = 1,
    min_token_f1: float = 0.5,
    min_groundedness: float = 0.5,
    model: str = "gemini-4-hydrogen",
    embedding_model: str = "gemini-embedding-001",
    base_url: str = DEFAULT_BASE_URL,
) -> int:
    """Run retrieval and answer checks, returning a process-style result code."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not 0 <= min_token_f1 <= 1:
        raise ValueError("--min-token-f1 must be between 0 and 1")
    if not 0 <= min_groundedness <= 1:
        raise ValueError("--min-groundedness must be between 0 and 1")

    documents = load_documents(DEFAULT_DOCUMENTS)
    chunks = split_documents(documents)
    if not chunks:
        raise ValueError(f"no supported document text found in {DEFAULT_DOCUMENTS}")

    for case in EVALUATION_CASES:
        if not contains_relevant_chunk(chunks, case.relevant_chunk):
            raise ValueError(
                f"reference excerpt for question {case.question!r} "
                "is not present in the bundled documents"
            )

    chunk_embeddings = embed_texts(
        [chunk.text for chunk in chunks],
        api_key,
        model=embedding_model,
        base_url=base_url,
    )
    question_embeddings = embed_texts(
        [case.question for case in EVALUATION_CASES],
        api_key,
        model=embedding_model,
        base_url=base_url,
    )

    ranks: list[int | None] = []
    hits: list[bool] = []
    reciprocal_ranks: list[float] = []
    groundedness_scores: list[float] = []
    correctness_scores: list[float] = []
    response_times: list[float] = []
    passed = 0
    for index, (case, question_embedding) in enumerate(
        zip(EVALUATION_CASES, question_embeddings), start=1
    ):
        ranked_passages = retrieve(
            question_embedding, chunks, chunk_embeddings, top_k=len(chunks)
        )
        rank = relevant_chunk_rank(ranked_passages, case.relevant_chunk)
        passages = ranked_passages[:top_k]
        retrieval_hit = rank is not None and rank <= top_k
        reciprocal_rank = 1 / rank if rank is not None else 0.0
        start_time = perf_counter()
        answer = generate_answer(
            case.question,
            passages,
            api_key,
            model=model,
            base_url=base_url,
        )
        response_time = perf_counter() - start_time
        groundedness = groundedness_score(answer, passages)
        correctness = token_f1(answer, case.reference_answer)
        ranks.append(rank)
        hits.append(retrieval_hit)
        reciprocal_ranks.append(reciprocal_rank)
        groundedness_scores.append(groundedness)
        correctness_scores.append(correctness)
        response_times.append(response_time)
        case_passed = (
            retrieval_hit
            and groundedness >= min_groundedness
            and correctness >= min_token_f1
        )
        passed += case_passed

        print(f"\n{index}. {case.question}")
        print(f"Reference answer: {case.reference_answer}")
        print(f"Generated answer: {answer}")
        print("Retrieved context:")
        for context_rank, passage in enumerate(passages, start=1):
            print(f"  Rank {context_rank} | Source: {passage.source}")
            print(f"  {passage.text}")
        print(f"Relevant context rank: {rank if rank is not None else 'not found'}")
        print(f"Hit@{top_k}: {'yes' if retrieval_hit else 'no'}")
        print(f"Reciprocal rank: {reciprocal_rank:.2f}")
        print(
            f"Groundedness token coverage: {groundedness:.2f} "
            f"(minimum {min_groundedness:.2f})"
        )
        print(f"Correctness token F1: {correctness:.2f} (minimum {min_token_f1:.2f})")
        print(f"Generation response time: {response_time:.2f}s")
        print(f"Result: {'PASS' if case_passed else 'FAIL'}")

    print(f"\nPassed {passed}/{len(EVALUATION_CASES)} evaluation cases.")
    case_count = len(EVALUATION_CASES)
    print(f"Hit rate: {sum(hits)}/{case_count} ({sum(hits) / case_count:.0%})")
    print(f"Mean reciprocal rank (MRR): {sum(reciprocal_ranks) / case_count:.2f}")
    print(
        "Average groundedness token coverage: "
        f"{sum(groundedness_scores) / case_count:.2f}"
    )
    print(f"Average correctness token F1: {sum(correctness_scores) / case_count:.2f}")
    print(f"Average generation response time: {sum(response_times) / case_count:.2f}s")
    print(
        "Metric arrays (same question order): "
        + json.dumps(
            {
                "questions": [case.question for case in EVALUATION_CASES],
                "ranks": ranks,
                "hits": hits,
                "reciprocal_ranks": [
                    round(score, 4) for score in reciprocal_ranks
                ],
                "groundedness": [round(score, 4) for score in groundedness_scores],
                "correctness": [round(score, 4) for score in correctness_scores],
                "response_times_seconds": [
                    round(seconds, 4) for seconds in response_times
                ],
            }
        )
    )
    return 0 if passed == len(EVALUATION_CASES) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the sample RAG document against three reference questions."
    )
    parser.add_argument("--top-k", type=int, default=1, help="passages retrieved per question")
    parser.add_argument(
        "--min-token-f1",
        type=float,
        default=0.5,
        help="minimum correctness token F1 score for an answer to pass",
    )
    parser.add_argument(
        "--min-groundedness",
        type=float,
        default=0.5,
        help="minimum answer-token coverage in retrieved passages",
    )
    args = parser.parse_args(argv)

    try:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("set GEMINI_API_KEY to run the Gemini-backed evaluation")
        return evaluate(
            api_key=api_key,
            top_k=args.top_k,
            min_token_f1=args.min_token_f1,
            min_groundedness=args.min_groundedness,
            model=os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen"),
            embedding_model=os.environ.get(
                "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
            ),
            base_url=os.environ.get("GEMINI_BASE_URL", DEFAULT_BASE_URL),
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
