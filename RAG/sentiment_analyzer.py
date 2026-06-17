from __future__ import annotations
import logging
from dataclasses import dataclass
from transformers import pipeline
from config import config

logger = logging.getLogger(__name__)


@dataclass
class SentimentResult:
    label: str
    score: float
    tone: str
    emoji: str

    @property
    def is_negative(self) -> bool:
        return self.label == "negative"
    

    @property
    def is_negative(self) -> bool:
        return self.label == "negative"
    
TONE_INSTRUCTIONS: dict[str, str] = {
    "empathetic_and_apologetic": (
        "The user seems frustrated or upset. Lead with genuine empathy and acknowledgment "
        "before providing the solution. Use a warm, apologetic, reassuring tone."
    ),
    "professional_and_clear": (
        "The user's message is neutral. Be professional, concise, and accurate. "
        "Deliver the information efficiently without unnecessary filler."
    ),
    "friendly_and_enthusiastic": (
        "The user seems happy or positive. Match their energy — be warm, friendly, "
        "and encouraging while remaining helpful and accurate."
    ),}
    
EMOJI_MAP   = {"negative": "😟", "neutral": "😐", "positive": "😊"}
    
LABEL_NORMALISER = {
    "label_0": "negative", "neg": "negative", "NEGATIVE": "negative", "LABEL_0": "negative",
    "label_1": "neutral",  "neu": "neutral",  "NEUTRAL":  "neutral",  "LABEL_1": "neutral",
    "label_2": "positive", "pos": "positive", "POSITIVE": "positive", "LABEL_2": "positive",
    }


class SentimentAnalyser:

    def __init__(self):
        cfg = config.sentiment
        logger.info(f"Loading sentiment model: {cfg.model_name}")
        self.pipe = pipeline(\
            "sentiment-analysis", 
            model=cfg.model_name,
            top_k=None,
            truncation=True,
            max_length=512,
        )

        self.tone_map = cfg.tone_map
        logger.info("Sentiment model ready.")

    def analyze(self, text: str) -> SentimentResult:

        if not text.strip():
            return self.default()
        
        raw: list[dict] = self.pipe(text)[0]
        best = max(raw, key= lambda x: x["score"])
        label = LABEL_NORMALISER.get(best["label"], best["label"].lower())
        tone = self.tone_map.get(label, "professional_and_clear")
        result = SentimentResult(
            label=label,
            score=round(best["score"], 4),
            tone=tone,
            emoji=EMOJI_MAP.get(label, "😐"),
        )
        logger.debug(f"Sentiment: {result.emoji} {label} ({result.score:.0%}) → {tone}")
        return result
    
    def get_tone_instruction(self, result: SentimentResult) -> str:
        return TONE_INSTRUCTIONS.get(result.tone, TONE_INSTRUCTIONS["professional_and_clear"])
    
    @staticmethod
    def default() -> SentimentResult:
        return SentimentResult(label="neutral", score=1.0, tone="professional_and_clear", emoji="😐")