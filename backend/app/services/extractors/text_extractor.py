from pathlib import Path
from app.schemas.documents import ExtractedPage


def extract_text_from_txt(file_path: str) -> list[ExtractedPage]:
    path = Path(file_path)
    try:
        with path.open(
            mode="r",
            encoding="utf-8"
        ) as file:
            content = file.read()

        return [ExtractedPage(
            page_number=None,
            text=content,
            has_text=bool(content.strip())
        )]

    except UnicodeDecodeError as exc:
        raise ValueError(
            "TXT file contains unsupported character encoding."
        ) from exc
