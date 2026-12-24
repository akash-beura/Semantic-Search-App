from transformers import AutoTokenizer
from functools import lru_cache

TOKENIZER_NAME = "Qwen/Qwen2.5-7B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

@lru_cache(maxsize=1)
def count_tokens(text: str) -> int:
    if not text:
        return 0
    tokens = tokenizer.encode(text, add_special_tokens=False)
    return len(tokens)