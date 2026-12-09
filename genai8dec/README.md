# Basic RAG

A conversational terminal chatbot powered by Google's Gemini API. It can chat
normally or retrieve relevant passages from local PDF and text documents for
grounded answers. PDF text must be embedded in the PDF; scanned PDFs need OCR
before use.

## Modules

- `load.py` reads supported local files (`.pdf`, `.txt`, `.md`, `.rst`).
- `split.py` divides loaded text into overlapping chunks.
- `embed.py` creates vectors through Gemini's batch embedding API.
- `retrieve.py` selects the passages closest to the question embedding.
- `rag.py` runs the interactive chatbot and manages conversation history.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
read -s GEMINI_API_KEY && export GEMINI_API_KEY
```

Paste your key when prompted (input is hidden), then press Enter.

## Start chatting

Start a general conversation:

```sh
python rag.py
```

To ground answers in your own documents, put `.pdf`, `.txt`, `.md`, or `.rst`
files in a folder and pass its path:

```sh
python rag.py ./documents
```

You can also pass a first message after the document path:

```sh
python rag.py ./documents "What does the policy say about refunds?"
```

The chatbot continues interactively after answering. Use `/help` to see
available commands, `/clear` to clear conversation history, and `/exit` to
quit. Pass one supported file instead of a folder to use a single document.
`--history-turns` controls how many recent exchanges are sent to Gemini (default
10), and `--top-k` controls how many document passages are retrieved (default
4). Set `GEMINI_MODEL` to change the answer model or
`GEMINI_EMBEDDING_MODEL` to change the embedding model. The defaults are
`gemini-4-hydrogen` and `gemini-embedding-001`. `GEMINI_BASE_URL` can override
the Gemini API base URL; it defaults to
`https://generativelanguage.googleapis.com/v1beta`.

Keep the API key in the `GEMINI_API_KEY` environment variable rather than
placing it in source code. The project uses Python's standard library for API
requests; `requirements.txt` contains only the PDF reader dependency.

## Tests

```sh
python -m unittest
```
