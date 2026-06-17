from __future__ import annotations
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import VectorStoreRetriever
from config import config, VECTOR_STORE_DIR
import logging

logger = logging.getLogger(__name__)

INDEX_NAME = "faiss_index"


class VectorStore:

    def __init__(self):
        cfg = config.embedding
        logger.info((f"Loading embedding model: {cfg.model_name}"))
        self.embeddings = HuggingFaceEmbeddings(
            model_name = cfg.model_name,
            model_kwargs={"device": cfg.device},
            encode_kwargs={"normalize_embeddings": True},

        )

        self.faiss: FAISS | None = None

    
    # embed and index a list of langchain Documents
    def build(self, documents: list[Document]) -> None:

        if not documents:
            logger.warning("build() called with empty documnt list.")
            return
        logger.info(f"Building FAISS index from {len(documents)} documents …")
        self.faiss = FAISS.from_documents(documents, self.embeddings)
        logger.info("FAISS index built.")

    def add_documents(self, documents: list[Document]) -> None:
        if self.faiss is None:
            self.build(documents)
        else:
            self.faiss.add_documents(documents)
            logger.info(f"Added {len(documents)} documents to existing index.")

    def save(self) -> None:

        if self.faiss is None:
            logger.warning("Nothing to save — index is empty.")
            return
        self.faiss.save_local(str(VECTOR_STORE_DIR), index_name=INDEX_NAME)
        logger.info(f"Vector store saved to {VECTOR_STORE_DIR}")


    def load(self) -> bool:

        index_path = VECTOR_STORE_DIR / f"{INDEX_NAME}.faiss"
        if not index_path.exists():
            logger.info("No persisted FAISS index found — will build fresh.")
            return False
        
        self.faiss = FAISS.load_local(
            str(VECTOR_STORE_DIR),
            self.embeddings,
            index_name=INDEX_NAME,
            allow_dangerous_deserialization=True,
        )
        logger.info("Vector store loaded from disk.")
        return True
    
    def search(self, query: str, k: int | None = None,) -> list[tuple[Document, float]]:
        if self.faiss is None:
            logger.warning("Vector store is empty.")
            return []
        
        k = k or config.rag.top_k
        results = self.faiss.similarity_search_with_score(query, k=k)

        # LangChain FAISS scores are L2 distances — convert to similarity and filter by threshold

        filtered = [
            (doc, score) for doc, score in results
            if score <= (1 - config.rag.similarity_threshold)
            ]
        
        return filtered
    
    def as_retriever(self) -> VectorStoreRetriever:

        if self.faiss is None:
            raise RuntimeError("Vector store is empty. Call build() or load() first.")
        return self.faiss.as_retriever(search_type="similarity",
                                       search_kwargs={"k": config.rag.top_k})
    
    @property
    def is_ready(self) -> bool:
        return self.faiss is not None

