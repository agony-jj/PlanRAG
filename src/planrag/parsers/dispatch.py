"""One format-independent entry point for the four supported resource types."""
from pathlib import Path

from .base import detect_format
from .docx_parser import DOCXParser
from .image_parser import ImageParser
from .pdf_parser import PDFParser
from .pptx_parser import PPTXParser


def parse_resource(path,*,settings=None,ocr_client=None,native_only=False):
    path=Path(path)
    kind=detect_format(path)
    if kind=="docx":
        return DOCXParser(settings,ocr_client).parse(path,include_ocr=not native_only)
    if kind=="pdf":
        return PDFParser(settings,ocr_client).parse(path,include_ocr=not native_only)
    if kind=="pptx":
        return PPTXParser(settings,ocr_client).parse(path,include_render=not native_only,include_ocr=not native_only)
    return ImageParser(settings,ocr_client,tasks=() if native_only else ("text_location",)).parse(path)
