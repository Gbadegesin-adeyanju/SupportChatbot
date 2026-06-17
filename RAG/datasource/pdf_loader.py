from __future__ import annotations
from pathlib import Path
import logging
from config import config
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class PDFLoader:
    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size = config.rag.chunk_overlap,
            chunk_overlap= config.rag.chunk_overlap,
            separators=["\n\n", "\n", ". ", ", ", " ", ""],
            length_function=len,
        )


    def load(self, pdf_path: str | Path) -> list[Document]:
        path = Path(pdf_path)

        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")
        
        logger.info(f"Loading PDF: {path.name}")

        #one document per page
        raw_docs = PyPDFLoader(str(path)).load()

        #chunk documents
        chunks = self.splitter.split_documents(raw_docs)
        logger.info(f"{len(raw_docs)}pages -> {len(chunks)} chunks")
        return chunks
    
    def load_directory(self, directory: str | Path) -> list[Document]:
        directory = Path(directory)
        all_docs: list[Document] = []

        pdf_files = list(directory.rglob("*.pdf"))
        if not pdf_files:
            logger.warning(f"No PDF files found in {directory}")
            return all_docs
        
        for pdf_file in pdf_files:
            try:
                all_docs.extend(self.load(pdf_file))

            except Exception as e:
                logger.error(f"Failed to load{pdf_file.name}: {e}")
        logger.info(f"total PDF chunks loaded: {len(all_docs)}")
        return all_docs