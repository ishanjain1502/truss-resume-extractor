"""Generate sample PDF from mid_backend.txt for smoke tests."""

from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
TEXT_PATH = ROOT / "data" / "samples" / "mid_backend.txt"
PDF_PATH = ROOT / "data" / "samples" / "mid_backend.pdf"


def main() -> None:
    text = TEXT_PATH.read_text(encoding="utf-8")
    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for line in text.splitlines():
        page.insert_text((72, y), line)
        y += 16
    doc.save(PDF_PATH)
    doc.close()
    print(f"Wrote {PDF_PATH}")


if __name__ == "__main__":
    main()
