"""Tests for TXT and PDF document loading and provenance."""

import io
from pathlib import Path
import sys
import tempfile
import unittest
import warnings

from pypdf import PdfReader, PdfWriter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.document_loader import DocumentLoadError, load_documents, load_text_documents


def _build_pdf_bytes(page_texts: list[str]) -> bytes:
    """Build a minimal valid multi-page PDF with extractable ASCII text."""
    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    page_obj_nums: list[int] = []
    next_obj = 4
    page_entries: list[tuple[int, int, bytes]] = []
    for text in page_texts:
        page_num = next_obj
        content_num = next_obj + 1
        next_obj += 2
        page_obj_nums.append(page_num)
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = (
            f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
            if text
            else b""
        )
        page_entries.append((page_num, content_num, stream))

    kids = " ".join(f"{n} 0 R" for n in page_obj_nums).encode("ascii")
    objects.append(b"<< /Type /Pages /Kids [ " + kids + b" ] /Count " + str(len(page_obj_nums)).encode("ascii") + b" >>")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for _page_num, content_num, stream in page_entries:
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {content_num} 0 R >>".encode("ascii")
        )
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


class DocumentLoaderTest(unittest.TestCase):
    def test_txt_only_ingestion_and_backward_compatible_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "alpha.txt").write_text("Alpha document text.", encoding="utf-8")
            (root / "empty.txt").write_text("   \n", encoding="utf-8")
            nested = root / "nested"
            nested.mkdir()
            (nested / "ignored.txt").write_text("Should not be scanned.", encoding="utf-8")

            docs = load_documents(root)
            legacy_docs = load_text_documents(root)

        self.assertEqual(docs, [("alpha.txt", "Alpha document text.")])
        self.assertEqual(legacy_docs, docs)

    def test_pdf_only_ingestion_multiple_pages_and_blank_page_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            pdf_bytes = _build_pdf_bytes(["First page content.", "", "Third page content."])
            (root / "report.pdf").write_bytes(pdf_bytes)

            docs = load_documents(root)

        self.assertEqual(
            docs,
            [
                ("report.pdf (p. 1)", "First page content."),
                ("report.pdf (p. 3)", "Third page content."),
            ],
        )

    def test_mixed_txt_and_pdf_ingestion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "notes.txt").write_text("Plain text notes.", encoding="utf-8")
            (root / "brief.pdf").write_bytes(_build_pdf_bytes(["PDF summary page."]))

            docs = load_documents(root)

        self.assertEqual(
            docs,
            [
                ("brief.pdf (p. 1)", "PDF summary page."),
                ("notes.txt", "Plain text notes."),
            ],
        )

    def test_invalid_pdf_raises_document_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "corrupt.pdf").write_bytes(b"not a valid pdf file")

            with self.assertRaises(DocumentLoadError) as ctx:
                load_documents(root)

        self.assertIn("corrupt.pdf", str(ctx.exception))

    def test_pdf_with_no_extractable_text_raises_document_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            writer = PdfWriter()
            writer.add_blank_page(width=612, height=792)
            with (root / "blank.pdf").open("wb") as handle:
                writer.write(handle)

            with self.assertRaises(DocumentLoadError) as ctx:
                load_documents(root)

        self.assertIn("No extractable text found in PDF blank.pdf", str(ctx.exception))

    def test_nonexistent_directory_raises_document_load_error(self) -> None:
        missing = Path(tempfile.gettempdir()) / "aero_nonexistent_dir_xyz_123"
        with self.assertRaises(DocumentLoadError) as ctx:
            load_documents(missing)
        self.assertIn("Data directory not found", str(ctx.exception))

    def _write_encrypted_pdf(self, path: Path, text: str = "Secret content.") -> None:
        reader = PdfReader(io.BytesIO(_build_pdf_bytes([text])))
        writer = PdfWriter()
        writer.append_pages_from_reader(reader)
        writer.encrypt("secret123")
        with path.open("wb") as handle:
            writer.write(handle)

    def _write_blank_pdf(self, path: Path) -> None:
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        with path.open("wb") as handle:
            writer.write(handle)

    def test_corrupt_pdf_alongside_valid_txt_warns_and_keeps_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "corrupt.pdf").write_bytes(b"not a valid pdf")
            (root / "valid.txt").write_text("Surviving text.", encoding="utf-8")

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                docs = load_documents(root)

        self.assertEqual(docs, [("valid.txt", "Surviving text.")])
        self.assertEqual(len(caught), 1)
        self.assertIn("corrupt.pdf", str(caught[0].message))
        self.assertIn("Could not read PDF", str(caught[0].message))

    def test_encrypted_pdf_detected_and_skipped_when_valid_txt_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            self._write_encrypted_pdf(root / "locked.pdf")
            (root / "valid.txt").write_text("Readable text.", encoding="utf-8")

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                docs = load_documents(root)

        self.assertEqual(docs, [("valid.txt", "Readable text.")])
        self.assertEqual(len(caught), 1)
        self.assertIn("locked.pdf", str(caught[0].message))
        self.assertIn("password-protected", str(caught[0].message))

    def test_blank_pdf_alongside_valid_txt_warns_and_keeps_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            self._write_blank_pdf(root / "blank.pdf")
            (root / "valid.txt").write_text("Valid content.", encoding="utf-8")

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                docs = load_documents(root)

        self.assertEqual(docs, [("valid.txt", "Valid content.")])
        self.assertEqual(len(caught), 1)
        self.assertIn("blank.pdf", str(caught[0].message))
        self.assertIn("No extractable text", str(caught[0].message))

    def test_multiple_invalid_pdfs_and_one_valid_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a_corrupt.pdf").write_bytes(b"bad")
            self._write_encrypted_pdf(root / "b_locked.pdf")
            self._write_blank_pdf(root / "c_blank.pdf")
            (root / "d_valid.pdf").write_bytes(
                _build_pdf_bytes(["Valid page one.", "Valid page two."])
            )

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                docs = load_documents(root)

        self.assertEqual(
            docs,
            [
                ("d_valid.pdf (p. 1)", "Valid page one."),
                ("d_valid.pdf (p. 2)", "Valid page two."),
            ],
        )
        self.assertEqual(len(caught), 3)
        msg_text = "\n".join(str(w.message) for w in caught)
        self.assertIn("a_corrupt.pdf", msg_text)
        self.assertIn("b_locked.pdf", msg_text)
        self.assertIn("c_blank.pdf", msg_text)

    def test_all_invalid_documents_raises_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "bad.pdf").write_bytes(b"bad")
            self._write_encrypted_pdf(root / "locked.pdf")

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with self.assertRaises(DocumentLoadError) as ctx:
                    load_documents(root)

        self.assertEqual(len(caught), 2)
        err = str(ctx.exception)
        self.assertIn("No usable .txt or .pdf documents found", err)
        self.assertIn("bad.pdf", err)
        self.assertIn("password-protected", err)


if __name__ == "__main__":
    unittest.main()
