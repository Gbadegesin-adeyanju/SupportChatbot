from __future__ import annotations
import json
import logging
from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from config import config
# from datasource.db_loader import DatabaseLoader
from datasource.pdf_loader import PDFLoader
from engine import RAGEngine
from sentiment_analyzer import SentimentAnalyser
from faiss_store import VectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

def boot_engine() -> RAGEngine:
    store = VectorStore()
    if not store.load():
        logger.info("No index found — building from data sources …")
        docs = []
        # db = DatabaseLoader()
        # db.seed_demo_data()
        # docs.extend(db.load())
        # if not store.is_ready:
        #     raise RuntimeError("Vector store is still empty after indexing. "
        #                        "Check that your DB tables exist and data/pdfs/ folder is accessible."
                            # )
        pdf_dir = Path("data/pdfs")
        if pdf_dir.exists():
            docs.extend(PDFLoader().load_directory(pdf_dir))
        if docs:
            store.build(docs)
            store.save()
    return RAGEngine(store, sentiment_analyzer=SentimentAnalyser())


engine = boot_engine()


app = FastAPI(title="Customer Support ChatBot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


class ChatResponse(BaseModel):
    answer: str
    sentiment_label: str
    sentiment_score: float
    sentiment_emoji: str
    tone: str
    sources: list[str]


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    # chat interface
    html_path = Path(__file__).parent / "static" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    response = engine.answer(req.message, conversation_id=req.session_id)
    return ChatResponse(
        answer=response.answer,
        sentiment_label=response.sentiment.label,
        sentiment_score=response.sentiment.score,
        sentiment_emoji=response.sentiment.emoji,
        tone=response.sentiment.tone,
        sources=response.sources,
    )


@app.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket):
    """
    WebSocket endpoint — streams the LLM response token by token.

    Protocol
    --------
    Client → server :  JSON { "message": "...", "session_id": "..." }
    Server → client :  multiple JSON frames:
        { "type": "sentiment", "label": "...", "emoji": "...", "tone": "..." }
        { "type": "token",     "text": "..." }   ← one per LLM token
        { "type": "done",      "sources": [...] }
        { "type": "error",     "text": "..." }
    """
    await websocket.accept()
    logger.info("WebSocket connection opened.")

    try:
        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)
            user_message = data.get("message", "").strip()
            session_id   = data.get("session_id", "default")

            if not user_message:
                continue
            sentiment = engine.sentiment.analyze(user_message)
            await websocket.send_text(json.dumps({
                "type":  "sentiment",
                "label": sentiment.label,
                "score": sentiment.score,
                "emoji": sentiment.emoji,
                "tone":  sentiment.tone,
            }))

            sources: list[str] = []
            try:
                full_response, sources = await stream_response(
                    websocket, user_message, sentiment, session_id
                )
                # # Save to memory after full response
                # engine.history[-6:].save_context(
                #     {"input": user_message},
                #     {"output": full_response},
                # )
            except Exception as exc:
                logger.error(f"Streaming error: {exc}")
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "text": "Something went wrong generating a response.",
                }))
                continue

            # 3 — Done
            await websocket.send_text(json.dumps({
                "type":    "done",
                "sources": sources,
            }))

    except WebSocketDisconnect:
        logger.info("WebSocket connection closed.")


async def stream_response(websocket, user_message, sentiment, session_id):

    
    docs = engine.retriever.invoke(user_message)
    sources = list(dict.fromkeys(
        doc.metadata.get("source", "unknown") for doc in docs
    ))
    context = engine._format_context(docs)
    tone_instruction = engine.sentiment.get_tone_instruction(sentiment)
    history = engine.history[-6:]

    # Build filled prompt
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", """You are an expert customer support agent.

## Rules
1. Answer ONLY from the provided context.
2. If context doesn't contain the answer, say so honestly and offer to escalate.
3. Keep replies concise, 2 to 4 short paragraphs.

## Tone instruction
{tone_instruction}

## Knowledge context
{context}"""),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}"),
    ])

    filled = prompt_template.format_messages(
        tone_instruction=tone_instruction,
        context=context,
        history=history,
        question=user_message,
    )

    # Stream tokens
    full_text = ""
    async for chunk in engine._llm.astream(filled):
        token = chunk.content
        if token:
            full_text += token
            await websocket.send_text(json.dumps({
                "type": "token",
                "text": token,
            }))

    return full_text, sources


@app.post("/reset")
async def reset():
    
    engine.reset_conversation()
    return {"status": "ok", "message": "Conversation reset."}


@app.get("/health")
async def health():
    
    return {
        "status":        "ok",
        "model":         config.llm.model,
        "embedding":     config.embedding.model_name,
        "vector_store":  engine.store.is_ready,
    }