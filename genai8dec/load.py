"""Load text from supported local document files."""

from pathlib import Path

from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".md", ".pdf", ".rst", ".txt"}


def _read_document(path: Path) -> list[tuple[str, str]]:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return [
            (f"{path} (page {page_number})", page.extract_text() or "")
            for page_number, page in enumerate(reader.pages, start=1)
        ]
    return [(str(path), path.read_text(encoding="utf-8"))]


def load_documents(documents_path: Path) -> list[tuple[str, str]]:
    """Load supported files from a path as (source, text) pairs."""
    if documents_path.is_file():
        if documents_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"unsupported document type: {documents_path.suffix}")
        files = [documents_path]
        root = documents_path.parent
    elif documents_path.is_dir():
        files = sorted(
            path
            for path in documents_path.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        root = documents_path
    else:
        raise ValueError(f"not a file or directory: {documents_path}")

    documents = []
    for file_path in files:
        for source, text in _read_document(file_path):
            source_suffix = source[len(str(file_path)) :]
            documents.append((f"{file_path.relative_to(root)}{source_suffix}", text))
    return documents
