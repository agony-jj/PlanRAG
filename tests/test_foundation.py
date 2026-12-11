"""Offline contract tests, runnable with unittest or pytest."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pydantic import ValidationError
from planrag.config import MissingAPIKeyError, Settings
from planrag.parsers import BaseParser, ParseError, UnsupportedFormatError, detect_format, stable_id
from planrag.parsers.docx_parser import DOCXParser
from planrag.parsers.pdf_parser import PDFParser
from planrag.parsers.pptx_parser import PPTXParser
from planrag.parsers.image_parser import ImageParser
from planrag.schemas.parsing import (
    Asset, BoundingBox, Content, DocxLocation, ImageLocation, ParsedBlock,
    ParsedResource, ParsedUnit, PDFLocation, PPTXLocation, ResourceInfo,
    ParseIssue, Provenance, StageResult, TableCell, TextFragment, UnitRelation,
)


def sample(fmt="docx"):
    locations = {
        "docx": DocxLocation(xml_path="/w:document/w:body/w:tbl[1]", table_index=0),
        "pptx": PPTXLocation(slide_number=1),
        "pdf": PDFLocation(page_number=1),
        "image": ImageLocation(image_id="a1"),
    }
    loc = locations[fmt]
    resource = ResourceInfo(resource_id="r1", source_path=Path("sample"), format=fmt, sha256="a" * 64)
    asset = Asset(asset_id="a1", path=Path("figure.png"), media_type="image/png", location=loc)
    unit = ParsedUnit(unit_id="u1", resource_id="r1", resource_version=1, order=0,
                      location=loc, status="success", content=Content(asset_refs=["a1"]))
    return ParsedResource(resource=resource, parser_version="test-1", units=[unit],
                          assets=[asset], status="success")


class ConfigTests(unittest.TestCase):
    def test_no_keys_required_and_not_serialized(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings()
            self.assertEqual(settings.ocr_model, "qwen-vl-ocr")
            with self.assertRaisesRegex(MissingAPIKeyError, "DASHSCOPE_API_KEY"):
                settings.require_api_key("dashscope")
            with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test-secret"}):
                secret = settings.require_api_key("dashscope")
                self.assertEqual(secret.get_secret_value(), "test-secret")
                self.assertNotIn("test-secret", repr(secret))
                self.assertNotIn("test-secret", settings.model_dump_json())
                self.assertNotIn("test-secret", repr(settings))

    def test_env_only_no_dotenv_even_explicit(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=True):
            file = Path(folder) / ".env"
            file.write_text("DASHSCOPE_API_KEY=file-secret\nPLANRAG_OCR_MODEL=from-file\n")
            settings = Settings(_env_file=file)
            self.assertEqual(settings.ocr_model, "qwen-vl-ocr")
            with self.assertRaises(MissingAPIKeyError):
                settings.require_api_key("dashscope")

    def test_env_configuration_and_invalid_limits(self):
        with patch.dict(os.environ, {"PLANRAG_MAX_RETRIES": "2", "DEEPSEEK_API_KEY": "  "}, clear=True):
            self.assertEqual(Settings().max_retries, 2)
            with self.assertRaises(MissingAPIKeyError):
                Settings().require_api_key("deepseek")
        with self.assertRaises(ValidationError):
            Settings(request_timeout_seconds=0)


class SchemaTests(unittest.TestCase):
    def test_all_formats_round_trip_and_unknown_metadata(self):
        for fmt in ("docx", "pptx", "pdf", "image"):
            with self.subTest(fmt=fmt):
                value = sample(fmt)
                self.assertEqual(ParsedResource.model_validate_json(value.model_dump_json()), value)
                self.assertIsNone(value.units[0].metadata.grade)
                self.assertEqual(value.units[0].metadata.knowledge_ids, [])

    def test_cross_page_unit_and_separate_ocr_evidence(self):
        value = sample("pdf")
        value.units[0].additional_locations.append(PDFLocation(page_number=2))
        value.units[0].content.fragments = [
            TextFragment(text="native", provenance=Provenance(method="native", engine="pymupdf"),
                         location=PDFLocation(page_number=1)),
            TextFragment(text="ocr", provenance=Provenance(method="ocr", engine="dashscope", model="qwen-vl-ocr"),
                         location=ImageLocation(image_id="a1")),
        ]
        result = ParsedResource.model_validate_json(value.model_dump_json())
        self.assertEqual(result.units[0].additional_locations[0].page_number, 2)
        self.assertIsNone(result.units[0].content.fragments[1].provenance.confidence)

    def test_table_hierarchy_and_merges_round_trip(self):
        value = sample()
        loc = value.units[0].location
        value.units[0].blocks = [
            ParsedBlock(block_id="table", order=0, kind="table", location=loc, status="success",
                        cells=[TableCell(row_index=0, column_index=0, column_span=3,
                                         content=Content(text="教学过程"), location=loc)]),
            ParsedBlock(block_id="p", order=1, parent_block_id="table", kind="paragraph",
                        location=loc, status="success"),
        ]
        result = ParsedResource.model_validate_json(value.model_dump_json())
        self.assertEqual(result.units[0].blocks[0].cells[0].column_span, 3)

    def test_invalid_coordinates_and_indices(self):
        for coords in ({"x0": 10, "y0": 0, "x1": 5, "y1": 5},
                       {"x0": 0, "y0": 0, "x1": 101, "y1": 5}):
            with self.assertRaises(ValidationError):
                BoundingBox(**coords, space="pixel", canvas_width=100, canvas_height=100)
        with self.assertRaises(ValidationError):
            PDFLocation(page_number=0)
        with self.assertRaises(ValidationError):
            PPTXLocation(slide_number=True)
        with self.assertRaises(ValidationError):
            DocxLocation(xml_path="/body", row_index=0)

    def test_dangling_references_and_versions_rejected(self):
        for mutation in (
            lambda d: d["units"][0].update(resource_version=2),
            lambda d: d["units"][0]["content"].update(asset_refs=["missing"]),
            lambda d: d["units"].append(d["units"][0]),
            lambda d: d.update(relations=[dict(from_unit_id="u1", to_unit_id="missing", relation="next_step", evidence="order")]),
        ):
            data = sample().model_dump(mode="json")
            mutation(data)
            with self.assertRaises(ValidationError):
                ParsedResource.model_validate(data)

    def test_cycles_and_incomplete_success_rejected(self):
        value = sample()
        loc = value.units[0].location
        value.units[0].blocks = [ParsedBlock(block_id="b", parent_block_id="b", order=0,
                                             kind="paragraph", location=loc, status="success")]
        with self.assertRaises(ValidationError):
            ParsedResource.model_validate_json(value.model_dump_json())
        value = sample()
        value.units[0].status = "failed"
        with self.assertRaises(ValidationError):
            ParsedResource.model_validate_json(value.model_dump_json())

    def test_partial_failure_preserves_successful_unit(self):
        value = sample()
        value.status = "partial"
        value.stages = [StageResult(stage="ocr", status="failed", issues=[
            ParseIssue(code="ocr_timeout", message="OCR timed out", stage="ocr", retryable=True)])]
        result = ParsedResource.model_validate_json(value.model_dump_json())
        self.assertEqual(result.units[0].status, "success")
        self.assertTrue(result.stages[0].issues[0].retryable)


class ParserContractTests(unittest.TestCase):
    def test_supported_extensions(self):
        self.assertEqual(detect_format(Path("X.DOCX")), "docx")
        self.assertEqual(detect_format(Path("X.JPEG")), "image")
        for ext in (".doc", ".ppt", ".mp4"):
            with self.assertRaises(UnsupportedFormatError):
                detect_format(Path("x" + ext))

    def test_base_parser_is_abstract(self):
        with self.assertRaises(TypeError):
            BaseParser()

    def test_native_contract_without_credentials_and_stable_ids(self):
        class NativeTestParser(BaseParser):
            format = "docx"
            def parse(self, path, *, resource_id=None, resource_version=1):
                info = self.prepare_resource(path, resource_id=resource_id, resource_version=resource_version)
                # Contract double only: no real DOCX parsing performed here.
                return ParsedResource(resource=info, parser_version="test", status="pending")

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=True):
            path = Path(folder) / "input.docx"
            path.write_bytes(b"contract fixture")
            parser = NativeTestParser()
            first = parser.parse(path).resource
            second = parser.parse(path).resource
            self.assertEqual(first, second)
            path.write_bytes(b"changed")
            changed = parser.parse(path, resource_id=first.resource_id, resource_version=2).resource
            self.assertEqual(first.resource_id, changed.resource_id)
            self.assertNotEqual(first.sha256, changed.sha256)
            self.assertEqual(stable_id("r", 1, "unit", "slide1"), stable_id("r", 1, "unit", "slide1"))
            self.assertNotEqual(stable_id("r", 1, "unit", "slide1"), stable_id("r", 2, "unit", "slide1"))
            with self.assertRaises(ParseError):
                parser.parse(Path(folder))


if __name__ == "__main__":
    unittest.main()
