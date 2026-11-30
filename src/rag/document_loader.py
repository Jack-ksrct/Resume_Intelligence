import re
from pathlib import Path


BULLET_RE = re.compile(r"\s*[\ufffd\u2022\u25cf\u25aa\u25e6]\s*")
FOOTER_RE = re.compile(r"^www\..*powered by\s*$", re.IGNORECASE)


def normalize_pdf_text(text):
    """Restore line structure lost by PDF bullet and non-breaking-space glyphs."""
    clean = str(text or "").replace("\xa0", " ")
    clean = BULLET_RE.sub("\n", clean)
    clean = re.sub(r"[ \t]+\n", "\n", clean)
    lines = [line.strip() for line in clean.splitlines()]
    lines = [line for line in lines if line and not FOOTER_RE.match(line)]
    return "\n".join(lines)


def load_document(path):
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader

        docs = PyPDFLoader(str(path)).load()
        text = normalize_pdf_text("\n".join(item.page_content for item in docs))
        from langchain_core.documents import Document

        return [Document(page_content=text, metadata={"source": str(path)})]
    if suffix == ".docx":
        from langchain_community.document_loaders import Docx2txtLoader
        from docx import Document
        from langchain_core.documents import Document as LCDoc

        loaded = Docx2txtLoader(str(path)).load()
        doc = Document(str(path))
        table_blocks = [" | ".join(c.text.strip() for c in row.cells) for table in doc.tables for row in table.rows]
        text = loaded[0].page_content + (("\n" + "\n".join(table_blocks)) if table_blocks else "")
        return [LCDoc(page_content=text, metadata={"source": str(path)})]
    raise ValueError("Only PDF and DOCX resumes are supported")
