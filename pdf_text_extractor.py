"""Extract and print text from each page of a PDF."""

import argparse
import sys
from pathlib import Path
from typing import TextIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError


def extract_pdf_text(pdf_path: Path, output: TextIO | None = None) -> None:
    """Print a PDF's page count and extracted text, one page at a time."""
    if output is None:
        output = sys.stdout

    reader = PdfReader(str(pdf_path))
    print(f"Page count: {len(reader.pages)}", file=output)

    for page_number, page in enumerate(reader.pages, start=1):
        print(f"\n--- Page {page_number} ---", file=output)
        print(page.extract_text() or "", file=output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract and print text from each page of a PDF."
    )
    parser.add_argument("pdf_path", type=Path, help="path to the PDF file")
    args = parser.parse_args(argv)

    if not args.pdf_path.is_file():
        parser.error(f"not a file: {args.pdf_path}")

    try:
        extract_pdf_text(args.pdf_path)
    except (OSError, PdfReadError) as error:
        print(f"error: could not read PDF '{args.pdf_path}': {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
