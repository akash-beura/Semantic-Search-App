
import re

def clean_text(text: str) -> str:

    # Step 1: Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Step 2: Remove excessive spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Step 3: Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Step 4: Remove leading and trailing whitespace
    text = text.strip()

    return text
