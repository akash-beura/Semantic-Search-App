from pathlib import Path
from app.schemas.documents import ExtractedRecord


def extract_text_from_txt(file_path: str) -> list[ExtractedRecord]:
    path = Path(file_path)
    try:
        with path.open(
            mode="r",
            encoding="utf-8"
        ) as file:
            content = file.read()

        return [ExtractedRecord(
            page_number=None,
            text=content,
            has_text=bool(content.strip())
        )]

    except UnicodeDecodeError as exc:
        raise ValueError(
            "TXT file contains unsupported character encoding."
        ) from exc
