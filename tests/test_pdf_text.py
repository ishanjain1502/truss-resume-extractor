import io

from model.pdf_text import MIN_TEXT_CHARS, extract_text_from_pdf_bytes


def _make_pdf_with_text(text: str) -> bytes:
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def test_extracts_embedded_text():
    pdf = _make_pdf_with_text("Alice Engineer Python Django")
    out = extract_text_from_pdf_bytes(pdf)
    assert "Alice" in out
    assert "Python" in out


def test_empty_pdf_returns_short_or_empty():
    import fitz

    doc = fitz.open()
    doc.new_page()
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    out = extract_text_from_pdf_bytes(buf.getvalue())
    assert len(out.strip()) < MIN_TEXT_CHARS
