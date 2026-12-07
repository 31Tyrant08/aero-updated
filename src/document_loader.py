"""Loading utilities for local text and PDF documents."""

from pathlib import Path
import warnings

from pypdf import PdfReader


class DocumentLoadError(RuntimeError):
    """Raised when no usable documents can be loaded."""


def _load_pdf_pages(path: Path) -> list[tuple[str, str]]:
    """Extract non-empty pages from a PDF with 'filename.pdf (p. N)' provenance."""
    try:
        reader = PdfReader(str(path))
    except Exception as error:
        raise DocumentLoadError(f"Could not read PDF {path.name}: {error}") from error

    if reader.is_encrypted:
        raise DocumentLoadError(f"PDF {path.name} is password-protected")

    try:
        pages: list[tuple[str, str]] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((f"{path.name} (p. {page_num})", text))
    except Exception as error:
        raise DocumentLoadError(f"Could not read PDF {path.name}: {error}") from error

    if not pages:
        raise DocumentLoadError(f"No extractable text found in PDF {path.name}")
    return pages


def load_text_documents(data_directory: Path) -> list[tuple[str, str]]:
    """Return (filename, content) pairs for non-empty .txt files."""
    if not data_directory.is_dir():
        raise DocumentLoadError(f"Data directory not found: {data_directory}")

    documents: list[tuple[str, str]] = []
    for path in sorted(data_directory.glob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError as error:
            raise DocumentLoadError(f"Could not read {path.name}: {error}") from error
        if text:
            documents.append((path.name, text))

    if not documents:
        raise DocumentLoadError(f"No non-empty .txt files found in {data_directory}")
    return documents


def load_documents(data_directory: Path) -> list[tuple[str, str]]:
    """Return (source, content) pairs for top-level .txt and .pdf files."""
    if not data_directory.is_dir():
        raise DocumentLoadError(f"Data directory not found: {data_directory}")

    documents: list[tuple[str, str]] = []
    skipped_reasons: list[str] = []
    for path in sorted(data_directory.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".txt":
            try:
                text = path.read_text(encoding="utf-8").strip()
            except OSError as error:
                reason = f"Could not read {path.name}: {error}"
                warnings.warn(f"Skipping {path.name}: {reason}", UserWarning, stacklevel=2)
                skipped_reasons.append(reason)
                continue
            if text:
                documents.append((path.name, text))
        elif suffix == ".pdf":
            try:
                documents.extend(_load_pdf_pages(path))
            except DocumentLoadError as error:
                warnings.warn(f"Skipping {path.name}: {error}", UserWarning, stacklevel=2)
                skipped_reasons.append(str(error))

    if not documents:
        if skipped_reasons:
            raise DocumentLoadError(
                f"No usable .txt or .pdf documents found in {data_directory}: "
                + "; ".join(skipped_reasons)
            )
        raise DocumentLoadError(
            f"No non-empty .txt or .pdf files found in {data_directory}"
        )
    return documents
