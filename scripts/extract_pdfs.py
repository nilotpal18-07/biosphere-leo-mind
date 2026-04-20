from pathlib import Path
import re

import fitz
from pypdf import PdfReader

RAW_DIR = Path("data/papers/raw")
OUT_DIR = Path("data/papers/notes")

OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_text_from_pdf(pdf_path: Path) -> str:
    text: list[str] = []

    try:
        # Primary extractor: PyMuPDF (fitz)
        with fitz.open(str(pdf_path)) as doc:
            for page in doc:
                page_text = page.get_text("text").strip()
                if page_text:
                    text.append(page_text)
    except Exception:
        # Fallback extractor: pypdf
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            try:
                page_text = (page.extract_text() or "").strip()
            except Exception:
                page_text = ""
            if page_text:
                text.append(page_text)

    return "\n".join(text)


def clean_text(text: str) -> str:
    # join words split by line-break hyphenation
    text = text.replace("-\n", "")
    # normalize whitespace
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{2,}", "\n", text)
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    # drop trailing references section when present
    ref_match = re.search(r"\b(References|ACKNOWLEDGMENTS|Acknowledgments)\b", text)
    if ref_match:
        text = text[: ref_match.start()].strip()
    return text


def process_all_pdfs() -> None:
    pdf_files = list(RAW_DIR.rglob("*.pdf"))

    print(f"Found {len(pdf_files)} PDFs")

    for pdf in pdf_files:
        print(f"Processing: {pdf.name}")

        text = extract_text_from_pdf(pdf)
        text = clean_text(text)

        out_file = OUT_DIR / f"{pdf.stem}.md"
        out_file.write_text(text, encoding="utf-8")

    print("Done!")


if __name__ == "__main__":
    process_all_pdfs()
