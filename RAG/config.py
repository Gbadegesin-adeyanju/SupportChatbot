from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"


DATA_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class EmbeddingConfig:
    model_name: str = "all-MiniLM-L6-v2"
    device: str = "cpu" # change to cuda if GPU is available


# @dataclass
# class LLMConfig:
#     provider: str = "ollama"
#     model_name: str = "mistral"
#     base_url: str = "http://localhost:11434"
#     temperature: float = 0.3
#     max_tokens: int = 1024

@dataclass
class LLMConfig:
    provider = "openai"
    model_name: str = "gpt-5"
    base_url: str = ""
    temperature: float = 0.3
    max_tokens: int = 1024
    api_key = os.getenv("OPENAI_API_KEY")

@dataclass
class RAGConfig:
    top_k: int = 5
    chunk_size: int = 500
    chunk_overlap: int = 50
    max_tokens: int = 1024
    similarity_threshold: float = 0.7

@dataclass
class SentimentConfig:
    model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    tone_map: dict = field(default_factory=lambda:{
        "negative": "empathetic_and_apologetic",
        "neutral": "professional_and_clear",
        "positive": "friendly_and_ethusiastic",
    })

@dataclass
class DatabaseConfig:
    url: str = f"sqlite:///{DATA_DIR}/support.db"
    knowledge_tables: list = field(default_factory=lambda:[
        "faqs", "product_info", "policies",
    ])

@dataclass
class AppConfig:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    sentiment: SentimentConfig = field(default_factory=SentimentConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)



config=AppConfig()
