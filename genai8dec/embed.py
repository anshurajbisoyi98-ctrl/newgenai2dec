"""Create text embeddings through the Gemini API."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BATCH_SIZE = 100


def embed_texts(
    texts: list[str],
    api_key: str,
    model: str = "gemini-embedding-001",
    base_url: str = "https://generativelanguage.googleapis.com/v1beta",
) -> list[list[float]]:
    """Return one embedding vector per input text, preserving input order."""
    if not texts:
        return []

    endpoint = base_url.rstrip("/")
    endpoint += f"/models/{model}:batchEmbedContents"
    embeddings = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        payload = {
            "requests": [
                {
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": text}]},
                }
                for text in batch
            ]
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
            raise RuntimeError(
                f"embedding request failed ({error.code}): {details}"
            ) from error
        except URLError as error:
            raise RuntimeError(
                f"could not reach the embedding endpoint: {error.reason}"
            ) from error

        try:
            entries = result["embeddings"]
            if len(entries) != len(batch):
                raise ValueError("embedding count does not match input count")
            batch_embeddings = [entry["values"] for entry in entries]
            if any(
                not isinstance(vector, list)
                or any(not isinstance(value, (int, float)) for value in vector)
                for vector in batch_embeddings
            ):
                raise ValueError("embedding vector must be a list")
            embeddings.extend(batch_embeddings)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise RuntimeError(
                "embedding endpoint returned an unexpected response"
            ) from error
    return embeddings
