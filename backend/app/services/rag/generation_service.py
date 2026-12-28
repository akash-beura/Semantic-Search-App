import os
import ollama
from dotenv import load_dotenv
from app.schemas.llm import ChatMessage

load_dotenv()

GENERATION_MODEL = os.getenv("GENERATION_MODEL", "qwen2.5:7b")

def generate_response(messages: list[ChatMessage],
                      temperature: float = 0.2,
                      top_p: float = 0.9,
                      top_k: int = 40) -> str:
    if not messages:
        raise ValueError("Messages cannot be empty")

    if not 0.0 <= temperature <= 2.0:
        raise ValueError("Temperature must be between 0 and 2")

    if not 0.0 < top_p <= 1.0:
        raise ValueError("Top-P must be greater than 0 and at most 1")

    if top_k < 1:
        raise ValueError("Top-K must be at least 1")

    response = ollama.chat(
        model=GENERATION_MODEL,
        messages=[
            message.model_dump()
            for message in messages
        ],
        options={
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        },
        stream=False
    )
    return response.message.content