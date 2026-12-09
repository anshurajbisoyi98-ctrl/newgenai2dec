import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import embed
import rag
from load import load_documents
from retrieve import retrieve
from split import Chunk, chunk_text, split_documents


class RagTests(unittest.TestCase):
    def test_main_reports_missing_gemini_api_key(self):
        with tempfile.TemporaryDirectory() as directory:
            document_path = Path(directory) / "notes.txt"
            document_path.write_text("Gemini retrieval example", encoding="utf-8")
            error_output = io.StringIO()

            with patch.dict("os.environ", {}, clear=True), redirect_stderr(error_output):
                result = rag.main([str(document_path), "What is this?"])

        self.assertEqual(result, 1)
        self.assertIn("set GEMINI_API_KEY", error_output.getvalue())

    def test_chunk_text_overlaps_and_validates_sizes(self):
        chunks = chunk_text("one two three four five", chunk_words=3, overlap_words=1)

        self.assertEqual(chunks, ["one two three", "three four five"])
        with self.assertRaises(ValueError):
            chunk_text("text", chunk_words=2, overlap_words=2)

    def test_load_documents_reads_supported_text_files_recursively(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "nested").mkdir()
            (root / "nested" / "notes.md").write_text("alpha beta", encoding="utf-8")
            (root / "ignored.csv").write_text("not loaded", encoding="utf-8")

            documents = load_documents(root)

        self.assertEqual(documents, [("nested/notes.md", "alpha beta")])

    def test_split_documents_preserves_source_labels(self):
        chunks = split_documents(
            [("guide.txt", "one two three four")],
            chunk_words=2,
            overlap_words=0,
        )

        self.assertEqual(
            chunks,
            [Chunk("guide.txt", "one two"), Chunk("guide.txt", "three four")],
        )

    def test_retrieve_ranks_by_cosine_similarity(self):
        chunks = [Chunk("unrelated.txt", "Other topic"), Chunk("relevant.txt", "Relevant")]
        embeddings = [[0.0, 1.0], [0.8, 0.6]]

        results = retrieve([1.0, 0.0], chunks, embeddings, top_k=1)

        self.assertEqual(results, [chunks[1]])
        with self.assertRaises(ValueError):
            retrieve([1.0], chunks, embeddings, top_k=1)

    def test_embed_texts_sends_inputs_and_preserves_input_order(self):
        response = io.BytesIO(
            json.dumps(
                {
                    "embeddings": [
                        {"values": [1.0, 0.0]},
                        {"values": [0.2, 0.8]},
                    ]
                }
            ).encode("utf-8")
        )

        with patch.object(embed, "urlopen", return_value=response) as open_url:
            vectors = embed.embed_texts(
                ["question", "document"],
                "test-key",
                base_url="https://example.test/v1beta",
            )

        request = open_url.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(
            request.full_url,
            "https://example.test/v1beta/models/gemini-embedding-001:batchEmbedContents",
        )
        self.assertEqual(request.get_header("X-goog-api-key"), "test-key")
        self.assertEqual(
            [entry["content"]["parts"][0]["text"] for entry in payload["requests"]],
            ["question", "document"],
        )
        self.assertEqual(vectors, [[1.0, 0.0], [0.2, 0.8]])

    def test_embed_texts_splits_large_input_into_api_sized_batches(self):
        batch_response = lambda: io.BytesIO(
            json.dumps(
                {"embeddings": [{"values": [1.0]} for _ in range(embed.BATCH_SIZE)]}
            ).encode("utf-8")
        )
        final_response = io.BytesIO(
            json.dumps({"embeddings": [{"values": [0.5]}]}).encode("utf-8")
        )
        texts = [f"chunk {index}" for index in range(embed.BATCH_SIZE + 1)]

        with patch.object(
            embed,
            "urlopen",
            side_effect=[batch_response(), final_response],
        ) as open_url:
            vectors = embed.embed_texts(texts, "test-key")

        self.assertEqual(open_url.call_count, 2)
        first_payload = json.loads(open_url.call_args_list[0].args[0].data)
        second_payload = json.loads(open_url.call_args_list[1].args[0].data)
        self.assertEqual(len(first_payload["requests"]), embed.BATCH_SIZE)
        self.assertEqual(len(second_payload["requests"]), 1)
        self.assertEqual(len(vectors), len(texts))

    def test_generate_answer_sends_context_and_reads_gemini_response(self):
        response = io.BytesIO(
            json.dumps(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"text": "The answer is in the docs. [1]"}]
                            }
                        }
                    ]
                }
            ).encode("utf-8")
        )
        passage = Chunk("guide.md", "The guide covers the answer.")

        with patch.object(rag, "urlopen", return_value=response) as open_url:
            answer = rag.generate_answer(
                "What does the guide cover?",
                [passage],
                "test-key",
                base_url="https://example.test/v1beta",
            )

        request = open_url.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(
            request.full_url,
            "https://example.test/v1beta/models/gemini-4-hydrogen:generateContent",
        )
        self.assertEqual(request.get_header("X-goog-api-key"), "test-key")
        self.assertIn(
            "The guide covers the answer.",
            payload["contents"][0]["parts"][0]["text"],
        )
        self.assertEqual(answer, "The answer is in the docs. [1]")

    def test_generate_answer_includes_conversation_history(self):
        response = io.BytesIO(
            json.dumps(
                {
                    "candidates": [
                        {"content": {"parts": [{"text": "It is blue."}]}}
                    ]
                }
            ).encode("utf-8")
        )
        history = [
            {"role": "user", "parts": [{"text": "What color is the sky?"}]},
            {"role": "model", "parts": [{"text": "The sky is blue."}]},
        ]

        with patch.object(rag, "urlopen", return_value=response) as open_url:
            rag.generate_answer(
                "Why?",
                [],
                "test-key",
                history=history,
                base_url="https://example.test/v1beta",
            )

        payload = json.loads(open_url.call_args.args[0].data)
        self.assertEqual(payload["contents"][:2], history)
        self.assertEqual(
            payload["contents"][2],
            {"role": "user", "parts": [{"text": "Why?"}]},
        )

    def test_chat_loop_keeps_history_and_clear_command_resets_it(self):
        user_inputs = iter(["hello", "follow-up", "/clear", "fresh start", "/exit"])
        output = []

        with patch.object(rag, "generate_answer", side_effect=["first", "second", "third"]) as answer:
            rag.run_chat(
                chunks=[],
                chunk_embeddings=[],
                api_key="test-key",
                model="test-model",
                embedding_model="test-embedding-model",
                base_url="https://example.test/v1beta",
                input_fn=lambda _prompt: next(user_inputs),
                output_fn=output.append,
            )

        self.assertEqual(answer.call_args_list[0].kwargs["history"], [])
        self.assertEqual(
            answer.call_args_list[1].kwargs["history"],
            [
                {"role": "user", "parts": [{"text": "hello"}]},
                {"role": "model", "parts": [{"text": "first"}]},
            ],
        )
        self.assertEqual(answer.call_args_list[2].kwargs["history"], [])
        self.assertIn("Conversation history cleared.", output)
        self.assertIn("Assistant: third", output)


if __name__ == "__main__":
    unittest.main()
