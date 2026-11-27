from pathlib import Path
def load_document(path):
    suffix=Path(path).suffix.lower()
    if suffix==".pdf":
        from langchain_community.document_loaders import PyPDFLoader
        return PyPDFLoader(str(path)).load()
    if suffix==".docx":
        from langchain_community.document_loaders import Docx2txtLoader
        from docx import Document
        from langchain_core.documents import Document as LCDoc
        loaded=Docx2txtLoader(str(path)).load()
        doc=Document(str(path))
        table_blocks=[" | ".join(c.text.strip() for c in row.cells) for table in doc.tables for row in table.rows]
        text=loaded[0].page_content+(("\n"+"\n".join(table_blocks)) if table_blocks else "")
        return [LCDoc(page_content=text,metadata={"source":str(path)})]
    raise ValueError("Only PDF and DOCX resumes are supported")
