from app.services.extractors.pdf_extractor import extract_text_from_pdf
from app.services.extractors.docx_extractor import extract_text_from_docx
from app.services.extractors.text_extractor import extract_text_from_txt
from app.schemas.documents import ExtractedRecord


def extract_document(file_path: str, extension: str) -> list[ExtractedRecord]:
    extension = extension.lower()
    if extension == ".pdf":
        return extract_text_from_pdf(file_path)
    elif extension == ".docx":
        return extract_text_from_docx(file_path)
    elif extension == ".txt":
        return extract_text_from_txt(file_path)
    else:
        raise ValueError(
            f"Unsupported file extension: {extension}"
        )
