from pathlib import Path

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt"
}

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

CHUNK_SIZE = 1024 * 1024  # 1 MB

ALLOWED_MIME_TYPES = {
    ".pdf": {
        "application/pdf"
    },
    ".docx": {
        "application/vnd.openxmlformats-officedocument."
        "wordprocessingml.document"
    },
    ".txt": {
        "text/plain"
    }
}