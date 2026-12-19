import pymupdf
from app.exceptions.pdf_exceptions import (
    InvalidPDFError,
    PasswordProtectedPDFError,
    EmptyPDFError,
)
from app.schemas.documents import ExtractedRecord

def extract_text_from_pdf(file_path: str) -> list[ExtractedRecord]:

    try:
        with pymupdf.open(file_path) as document:
            if document.is_encrypted:
                raise PasswordProtectedPDFError(
                        "Password-protected PDFs are not supported."
                    )

            if document.page_count == 0:
                raise EmptyPDFError(
                    "PDF has zero pages"
                )
            extracted_pages = []
            
            for page_no, page in enumerate(document, start=1):
                text = page.get_text("text").strip()
                extracted_pages.append(ExtractedRecord(
                    page_number=page_no,
                    text=text,
                    has_text=bool(text)
                ))
            return extracted_pages
    except (
        PasswordProtectedPDFError,
        EmptyPDFError
    ):
        raise
    except Exception as exc:
        raise InvalidPDFError(
            "An unexpected error occurred while processing the PDF."
        ) from exc
