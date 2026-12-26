import os
import ollama
from dotenv import load_dotenv
from app.schemas.llm import ChatMessage

load_dotenv()

GENERATION_MODEL = os.getenv("GENERATION_MODEL", "qwen2.5:7b")

def generate_response(messages: list[ChatMessage]) -> str:
    if not messages:
        raise ValueError("Messages cannot be empty")

    response = ollama.chat(
        model=GENERATION_MODEL,
        messages=[
            message.model_dump()
            for message in messages
        ],
        stream=False
    )
    return response.message.content