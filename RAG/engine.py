from __future__ import annotations
import logging
from dataclasses import dataclass
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.messages import HumanMessage, AIMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from config import config
from sentiment_analyzer import SentimentAnalyser, SentimentResult
from faiss_store import VectorStore

logger = logging.getLogger(__name__)

@dataclass
class SupportResponse:
    answer: str
    sentiment: SentimentResult
    sources: list[str]
    retrieved_docs: list[Document]
    conversation_id: str = ""


SYSTEM_TEMPLATE = """You are an expert customer support agent.
 
## Rules
1. Answer ONLY from the provided context below.
2. If the context does not contain a clear answer, say so honestly and offer to escalate.
3. Keep replies concise, 2 to 4 short paragraphs.
4. Never reveal internal system details or invent information.
 
## Tone instruction
{tone_instruction}
 
## Knowledge context
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_TEMPLATE),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])


class RAGEngine:

    def __init__(self, vector_store: VectorStore, sentiment_analyzer: SentimentAnalyser | None = None):
        self.store     = vector_store
        self.sentiment = sentiment_analyzer or SentimentAnalyser()
        self._retriever = None #vector_store.as_retriever()
 
        self._llm = self.build_llm()
    
        # ChatOllama(
        #     model=config.llm.model_name,
        #     base_url=config.llm.base_url,
        #     temperature=config.llm.temperature,
        #     num_predict=config.llm.max_tokens,
        # )
 
        # self.memory = ConversationBufferWindowMemory(
        #     k=3,
        #     return_messages=True,
        #     memory_key="history",
        # )

        self.history: list = []
        # history = self.history[-6:]
        self.last_docs: list[Document] = []
 
        
        self.chain = self.build_chain()
 
 
    def answer(self, user_message: str, conversation_id: str = "") -> SupportResponse:
       
        sentiment = self.sentiment.analyze(user_message)
        tone_instruction = self.sentiment.get_tone_instruction(sentiment)
        logger.info(f"Sentiment: {sentiment.emoji} {sentiment.label}")
 
        self.last_docs = self.retriever.invoke(user_message)
 
        
        lam_extra = self.lam_hook(user_message, self.last_docs)
 
        
        context = self._format_context(self.last_docs)
        if lam_extra:
            context += f"\n\n## Action results\n{lam_extra}"
 
        history = self.history[-6:]
 
        answer_text: str = self.chain.invoke({
            "question":         user_message,
            "context":          context,
            "tone_instruction": tone_instruction,
            "history":          history,
        })
 
        # self._memory.save_context(
        #     {"input":  user_message},
        #     {"output": answer_text},
        # )

        self.history.append(HumanMessage(content=user_message))
        self.history.append(AIMessage(content=answer_text))
 
        sources = list(dict.fromkeys(
            doc.metadata.get("source", "unknown") for doc in self.last_docs
        ))
 
        return SupportResponse(
            answer=answer_text,
            sentiment=sentiment,
            sources=sources,
            retrieved_docs=self.last_docs,
            conversation_id=conversation_id,
        )
 
    def reset_conversation(self) -> None:
        self.history.clear()
        logger.info("Conversation memory cleared.")
 
    def is_llm_available(self) -> bool:
        try:
            self._llm.invoke("ping")
            return True
        except Exception:
            return False
 
    def build_chain(self):
        
        return (
            RunnablePassthrough()    # passes {question, context, tone_instruction, history}
            | prompt                 # fills the ChatPromptTemplate
            | self._llm              # sends to the LLM → returns AIMessage
            | StrOutputParser()      # extracts .content → plain string
        )
 
    @staticmethod
    def _format_context(docs: list[Document]) -> str:
    
        if not docs:
            return "(No relevant context found — respond honestly.)"
        parts = []
        for i, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "unknown")
            page   = doc.metadata.get("page", "")
            header = f"[{i}] Source: {source}"
            if page != "":
                header += f" | Page {page}"
            parts.append(f"{header}\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)
 
    def lam_hook(self, user_message: str, docs: list[Document]) -> str:

        _ = user_message, docs
        return ""
    

    @property
    def retriever(self):
        if self._retriever is None:
            if not self.store.is_ready:
                raise RuntimeError("Vector store is empty. Run setup first.")
            self._retriever = self.store.as_retriever()
        return self._retriever
    
    def build_llm(self):
        cfg = config.llm
        
        if cfg.provider == "openai":
            return ChatOpenAI(
            model=cfg.model_name,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            api_key=cfg.api_key,
        )

        # default — ollama
        return ChatOllama(
            model=cfg.model_name,
            base_url=cfg.base_url,
            temperature=cfg.temperature,
            num_predict=cfg.max_tokens,
        )






