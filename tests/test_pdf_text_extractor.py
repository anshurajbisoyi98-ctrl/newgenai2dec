import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import pdf_text_extractor


class PdfTextExtractorTests(unittest.TestCase):
    def test_extracts_text_for_each_page_and_reports_page_count(self):
        pages = [
            unittest.mock.Mock(extract_text=lambda: "First page"),
            unittest.mock.Mock(extract_text=lambda: "Second page"),
        ]
        reader = unittest.mock.Mock(pages=pages)
        output = io.StringIO()

        with patch.object(pdf_text_extractor, "PdfReader", return_value=reader) as factory:
            pdf_text_extractor.extract_pdf_text(Path("document.pdf"), output)

        factory.assert_called_once_with("document.pdf")
        self.assertEqual(
            output.getvalue(),
            "Page count: 2\n\n--- Page 1 ---\nFirst page\n"
            "\n--- Page 2 ---\nSecond page\n",
        )

    def test_main_reports_nonexistent_path(self):
        error_output = io.StringIO()

        with redirect_stderr(error_output), self.assertRaises(SystemExit) as exit_info:
            pdf_text_extractor.main(["missing.pdf"])

        self.assertEqual(exit_info.exception.code, 2)
        self.assertIn("not a file: missing.pdf", error_output.getvalue())


if __name__ == "__main__":
    unittest.main()
