
from pathlib import Path
from typing import TypedDict

import pymupdf


from html.parser import HTMLParser
from html import unescape


class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self.skip_depth += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"} and self.skip_depth:
            self.skip_depth -= 1

    def handle_data(self, data):
        if not self.skip_depth:
            text = data.strip()
            if text:
                self.parts.append(text)


def extract_html_text(html: str) -> str:
    parser = TextExtractor()
    parser.feed(html)
    return unescape(" ".join(parser.parts))

class LoadedDocument(TypedDict):
    document_id: str
    title: str
    text: str
    source: str
    file_type: str


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".html", ".htm"}


def load_document(file_path: str | Path) -> LoadedDocument:
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported document format: {path.suffix}"
        )

    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as pdf:
            text = "\n".join(
                page.get_text("text")
                for page in pdf
            )

    elif path.suffix.lower() in {".html", ".htm"}:
        html = path.read_text(encoding="utf-8")
        text = extract_html_text(html)
    else:
        text = path.read_text(encoding="utf-8")



    text = text.strip()

    if not text:
        raise ValueError(f"No extractable text found in {path}")

    return {
        "document_id": path.stem,
        "title": path.stem.replace("_", " ").title(),
        "text": text,
        "source": str(path),
        "file_type": path.suffix.lower().lstrip("."),
    }


def load_documents(directory: str | Path) -> list[LoadedDocument]:
    root = Path(directory)

    if not root.is_dir():
        raise NotADirectoryError(f"Directory not found: {root}")

    documents = []

    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            documents.append(load_document(path))

    return documents
