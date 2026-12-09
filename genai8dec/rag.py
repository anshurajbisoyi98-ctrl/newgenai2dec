"""A small retrieval-augmented question-answering CLI."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from embed import embed_texts
from load import load_documents
from retrieve import retrieve
from split import Chunk, split_documents


def generate_answer(
    question: str,
    passages: list[Chunk],
    api_key: str,
    history: list[dict[str, object]] | None = None,
    model: str = "gemini-4-hydrogen",
    base_url: str = "https://generativelanguage.googleapis.com/v1beta",
) -> str:
    """Generate a conversational answer using Gemini and optional retrieved context."""
    endpoint = base_url.rstrip("/")
    endpoint += f"/models/{model}:generateContent"

    context = "\n\n".join(
        f"[{index}] Source: {passage.source}\n{passage.text}"
        for index, passage in enumerate(passages, start=1)
    )
    payload = {
        "systemInstruction": {
            "parts": [
                {
                    "text": (
                        "Be a helpful conversational assistant. When document excerpts "
                        "are provided, use them to answer document-specific questions, "
                        "cite relevant excerpts by their bracketed number, and say when "
                        "the excerpts do not contain the requested information. Do not "
                        "invent facts about the documents. You may answer general "
                        "questions normally when no document context is relevant."
                    )
                }
            ]
        },
        "contents": [
            *(history or []),
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            f"Relevant document excerpts:\n{context}\n\n"
                            if context
                            else ""
                        )
                        + question
                    }
                ],
            },
        ],
        "generationConfig": {"temperature": 0.2},
    }
    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"generation request failed ({error.code}): {details}") from error
    except URLError as error:
        raise RuntimeError(f"could not reach the generation endpoint: {error.reason}") from error

    try:
        parts = result["candidates"][0]["content"]["parts"]
        answer = "\n".join(part["text"] for part in parts if "text" in part).strip()
        if not answer:
            raise ValueError("response contains no answer text")
        return answer
    except (KeyError, IndexError, TypeError, AttributeError, ValueError) as error:
        raise RuntimeError("generation endpoint returned an unexpected response") from error


def run_chat(
    chunks: list[Chunk],
    chunk_embeddings: list[list[float]],
    api_key: str,
    model: str,
    embedding_model: str,
    base_url: str,
    top_k: int = 4,
    history_turns: int = 10,
    initial_question: str | None = None,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
) -> None:
    """Run an interactive chat, retrieving document context for each user turn."""
    if history_turns < 1:
        raise ValueError("history_turns must be positive")
    input_fn = input_fn or input
    output_fn = output_fn or print
    history: list[dict[str, object]] = []

    output_fn("Chat ready. Type /help for commands or /exit to quit.")
    question = initial_question
    while True:
        try:
            if question is None:
                question = input_fn("You: ")
        except (EOFError, KeyboardInterrupt):
            output_fn("\nGoodbye!")
            return

        question = question.strip()
        if not question:
            question = None
            continue
        command = question.lower()
        if command in {"/exit", "/quit", "exit", "quit"}:
            output_fn("Goodbye!")
            return
        if command == "/help":
            output_fn("Commands: /help, /clear, /exit")
            question = None
            continue
        if command == "/clear":
            history.clear()
            output_fn("Conversation history cleared.")
            question = None
            continue

        try:
            passages = []
            if chunks:
                previous_questions = [
                    part["text"]
                    for turn in history
                    if turn.get("role") == "user"
                    for part in turn.get("parts", [])
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                ][-2:]
                retrieval_query = " ".join([*previous_questions, question])
                query_embedding = embed_texts(
                    [retrieval_query],
                    api_key,
                    model=embedding_model,
                    base_url=base_url,
                )[0]
                passages = retrieve(
                    query_embedding, chunks, chunk_embeddings, top_k=top_k
                )
            answer = generate_answer(
                question,
                passages,
                api_key,
                history=                history[-2 * history_turns :],
                model=model,
                base_url=base_url,
            )
        except (RuntimeError, ValueError) as error:
            output_fn(f"Error: {error}")
            question = None
            continue

        output_fn(f"Assistant: {answer}")
        if passages:
            source_lines = [
                f"[{index}] {passage.source}"
                for index, passage in enumerate(passages, start=1)
            ]
            output_fn("Sources:\n" + "\n".join(source_lines))
        history.extend(
            [
                {
                    "role": "user",
                    "parts": [{"text": question}],
                },
                {
                    "role": "model",
                    "parts": [{"text": answer}],
                },
            ]
        )
        history[:] = history[-2 * history_turns :]
        question = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chat with Gemini, optionally grounded in local documents."
    )
    parser.add_argument(
        "documents",
        type=Path,
        nargs="?",
        help="optional document file or directory for retrieval-augmented chat",
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="optional first message; otherwise start chatting interactively",
    )
    parser.add_argument("--top-k", type=int, default=4, help="number of passages to retrieve")
    parser.add_argument(
        "--history-turns",
        type=int,
        default=10,
        help="number of recent conversation turns to send to Gemini",
    )
    args = parser.parse_args(argv)

    try:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("set GEMINI_API_KEY to use Gemini embeddings and generation")
        if args.history_turns < 1:
            raise ValueError("--history-turns must be at least 1")
        if args.top_k < 1:
            raise ValueError("--top-k must be at least 1")

        base_url = os.environ.get(
            "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
        )
        chunks = []
        chunk_embeddings = []
        if args.documents:
            documents = load_documents(args.documents)
            chunks = split_documents(documents)
            if chunks:
                embedding_model = os.environ.get(
                    "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
                )
                chunk_embeddings = embed_texts(
                    [chunk.text for chunk in chunks],
                    api_key,
                    model=embedding_model,
                    base_url=base_url,
                )
                print(f"Loaded {len(chunks)} document passages.")
            else:
                print("No supported document text found; starting general chat.")

        embedding_model = os.environ.get(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
        )
        run_chat(
            chunks=chunks,
            chunk_embeddings=chunk_embeddings,
            api_key=api_key,
            model=os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen"),
            embedding_model=embedding_model,
            base_url=base_url,
            top_k=args.top_k,
            history_turns=args.history_turns,
            initial_question=args.question,
        )
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
