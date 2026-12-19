from app.exceptions.extraction_exceptions import DocumentExtractionError


class PDFExtractionError(DocumentExtractionError):
    """Base exception for PDF extraction errors."""


class InvalidPDFError(PDFExtractionError):
    """Raised when the PDF is invalid or corrupted."""


class PasswordProtectedPDFError(PDFExtractionError):
    """Raised when the PDF requires a password."""


class EmptyPDFError(PDFExtractionError):
    """Raised when the PDF contains no pages."""