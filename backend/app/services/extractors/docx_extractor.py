from docx import Document
from app.schemas.documents import ExtractedRecord


def extract_text_from_docx(file_path: str) -> list[ExtractedRecord]:
    document = Document(file_path)
    extracted_content = []
    # Extract paragraphs
    process_paragraph(document, extracted_content)
    # Extract tables
    process_tables(document, extracted_content)
    return [
        ExtractedRecord(
            page_number=None,
            text="\n".join(extracted_content),
            has_text=bool(extracted_content)
        )
    ]

def process_tables(document, extracted_content):
    for table in document.tables:
        for row in table.rows:
            row_content = []
            for cell in row.cells:
                cell_text = cell.text.strip()
                if cell_text:
                    row_content.append(cell_text)
            if row_content:
                extracted_content.append(
                    " | ".join(row_content)
                )

def process_paragraph(document, extracted_content):
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            extracted_content.append(text)
