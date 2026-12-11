"""Context assembly acceptance with known expected provenance and boundaries."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from planrag.schemas.annotation import AnnotationPayload, TeachingDocument
from planrag.schemas.context import AnnotationContext, ContextPolicy
from planrag.schemas.parsing import (
    Content, DocxLocation, ImageLocation, MetadataEvidence, ParsedBlock, ParsedUnit,
    Provenance, TableCell, TeachingMetadata, TextFragment,
)
from planrag.services.annotation_context import ContextBuildError, build_annotation_context
from planrag.context_cli import main as context_main
from test_foundation import sample


def fixture(fmt="docx"):
    r = sample(fmt)
    u = r.units[0]
    u.content.text = "设计意图：引出蒸发。"
    u.content.fragments = [TextFragment(text=u.content.text, location=u.location,
        provenance=Provenance(method="ocr" if fmt == "image" else "native", engine="fixture"))]
    return r


def build(r=None, **kwargs):
    return build_annotation_context(r or fixture(), "u1", parse_result_ref="data/parsed.json", **kwargs)


def annotation(context):
    source = next(s for s in context.sources if s.scope == "target")
    return AnnotationPayload.model_validate({
        "page_content": context.page_content, "knowledge_labels": ["蒸发"],
        "knowledge_structure": {"organization_patterns": [], "description": None, "outline": [], "evidence_ids": []},
        "metadata": {"subject": None, "grade": None, "resource_type": None,
                     "teaching_role": None, "teaching_method": None},
        "evidence": [{"evidence_id": "e1", "source_id": source.source_id,
                      "quote": "蒸发", "field": "knowledge_labels", "value": "蒸发"}]})


class AnnotationContextTests(unittest.TestCase):
    def test_four_formats_roundtrip_and_exact_body(self):
        for fmt in ("docx", "pdf", "pptx", "image"):
            with self.subTest(fmt=fmt):
                r = fixture(fmt)
                ctx = build(r)
                self.assertEqual(ctx.page_content, r.units[0].content.text)
                self.assertEqual(AnnotationContext.model_validate_json(ctx.model_dump_json()), ctx)
                self.assertTrue(ctx.sources[0].source_id.startswith("ctx_"))
                self.assertEqual(ctx.document_source.source_format, fmt)

    def test_stable_ids_fingerprint_and_no_input_mutation(self):
        r = fixture()
        before = r.model_dump_json()
        a, b = build(r), build(r)
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(a.sources, b.sources)
        r.parser_version = "changed"
        self.assertNotEqual(a.fingerprint, build(r).fingerprint)
        r.parser_version = "test-1"
        self.assertEqual(before, r.model_dump_json())
        r.units[0].content.text += "改变"
        self.assertNotEqual(a.fingerprint, build(r).fingerprint)

    def test_candidate_title_heading_and_notes_stay_out_of_body(self):
        r = fixture("pptx"); u = r.units[0]
        u.metadata = TeachingMetadata(title="五年级数学", title_source="layout_candidate")
        loc = u.location.model_copy(update={"part": "notes"})
        u.blocks.append(ParsedBlock(block_id="notes", order=0, kind="notes", location=loc,
                                    content=Content(text="教师提示：讨论蒸发。"), status="success"))
        ctx = build(r)
        self.assertNotIn("教师提示", ctx.page_content)
        self.assertTrue(any(s.role == "notes" and s.scope == "unit_context" for s in ctx.sources))
        title = next(s for s in ctx.sources if s.role == "title")
        self.assertEqual(title.trust, "candidate")
        self.assertNotIn("grade", ctx.known_metadata)

    def test_table_headers_cells_and_no_descendant_duplicates(self):
        r = fixture(); u = r.units[0]
        loc = DocxLocation(xml_path="/table", table_index=0, row_index=0, column_index=0)
        header = TableCell(row_index=0, column_index=0, column_span=2, is_header=True,
                           content=Content(text="教师活动"), location=loc)
        cell = TableCell(row_index=1, column_index=0, content=Content(text="引出蒸发"), location=loc)
        u.blocks = [ParsedBlock(block_id="t", order=0, kind="table", location=loc, cells=[header, cell], status="success"),
                    ParsedBlock(block_id="p", order=1, kind="paragraph", parent_block_id="t", location=loc,
                                content=Content(text="引出蒸发"), status="success")]
        u.content.text = "教师活动\n引出蒸发"
        ctx = build(r)
        table_sources = [s for s in ctx.sources if s.table_id]
        self.assertEqual(len(table_sources), 2)
        self.assertEqual(table_sources[0].role, "table_header")
        self.assertEqual(table_sources[0].column_span, 2)
        self.assertEqual(table_sources[1].row_index, 1)
        self.assertFalse(any(s.block_id == "p" for s in ctx.sources))

    def test_trusted_metadata_inherits_but_global_role_does_not(self):
        r = fixture()
        r.resource.metadata = TeachingMetadata(subject="科学", teaching_role="练习", evidence=[
            MetadataEvidence(field="subject", text="学科：科学", source="user"),
            MetadataEvidence(field="teaching_role", text="练习", source="user")])
        ctx = build(r)
        self.assertEqual(ctx.known_metadata["subject"].value, "科学")
        self.assertNotIn("teaching_role", ctx.known_metadata)
        self.assertTrue(any(s.kind == "trusted_metadata" for s in ctx.sources))

    def test_untrusted_model_metadata_and_filename_not_inferred(self):
        r = fixture()
        r.resource.source_path = Path("五年级数学教案.docx")
        r.resource.metadata = TeachingMetadata(grade="五年级", subject="数学", evidence=[
            MetadataEvidence(field="grade", text="五年级", source="model")])
        ctx = build(r)
        self.assertEqual(ctx.known_metadata, {})
        self.assertNotIn("五年级数学教案", ctx.to_model_json())
        self.assertIn("untrusted_metadata_ignored:resource.grade", ctx.warnings)

    def test_conflicting_metadata_not_silently_resolved(self):
        r = fixture()
        r.resource.metadata = TeachingMetadata(grade="五年级", evidence=[MetadataEvidence(field="grade", text="五年级", source="user")])
        r.units[0].metadata = TeachingMetadata(grade="六年级", evidence=[MetadataEvidence(field="grade", text="六年级", source="document")])
        ctx = build(r)
        self.assertNotIn("grade", ctx.known_metadata)
        self.assertIn("metadata_conflict:grade", ctx.warnings)

    def test_ocr_fragment_preserves_image_local_coordinates_and_docx_placement(self):
        r = fixture()
        u = r.units[0]
        image_loc = ImageLocation(image_id="a1")
        u.blocks = [ParsedBlock(block_id="ocr", order=0, kind="paragraph", location=u.location,
             status="success", content=Content(text=u.content.text, fragments=[TextFragment(
                 text=u.content.text, location=image_loc, provenance=Provenance(method="ocr", engine="fixture"))]))]
        ctx = build(r)
        self.assertEqual(ctx.sources[0].kind, "ocr")
        self.assertEqual(ctx.sources[0].location.format, "docx")
        self.assertEqual(ctx.sources[0].fragment_location.format, "image")
        self.assertEqual(ctx.document_source.evidence_sources[0].location.format, "docx")

    def test_neighbor_opt_in_and_not_citable(self):
        r = fixture(); u = r.units[0]
        other = ParsedUnit(unit_id="u2", resource_id="r1", resource_version=1, order=1,
                           location=u.location, content=Content(text="蒸发，六年级内容"), status="success")
        r.units.append(other)
        self.assertFalse(any(s.scope == "neighbor" for s in build(r).sources))
        ctx = build(r, policy=ContextPolicy(neighbor_window=1))
        neighbor = next(s for s in ctx.sources if s.scope == "neighbor")
        self.assertFalse(neighbor.can_cite)
        result = annotation(ctx)
        result.evidence[0].source_id = neighbor.source_id
        with self.assertRaises(ValueError):
            ctx.validate_annotation(result)

    def test_target_limits_fail_without_truncation(self):
        with self.assertRaises(ContextBuildError):
            build(policy=ContextPolicy(max_target_chars=1))
        r = fixture(); r.units[0].content.text = "蒸发" * 2000
        with self.assertRaises(ContextBuildError):
            build(r, policy=ContextPolicy(max_input_chars=1000))

    def test_optional_context_budget_is_deterministic(self):
        r = fixture(); r.units[0].content.context = "辅助内容" * 5000
        policy = ContextPolicy(max_input_chars=4000)
        ctx = build(r, policy=policy)
        self.assertLessEqual(len(ctx.to_model_json()), 4000)
        self.assertTrue(ctx.omitted_source_ids)
        self.assertIn("optional_context_omitted", ctx.warnings)
        self.assertEqual(ctx.fingerprint, build(r, policy=policy).fingerprint)
        self.assertEqual(ctx.page_content, r.units[0].content.text)

    def test_failed_empty_unknown_targets_rejected(self):
        for state in ("failed", "pending"):
            r = fixture(); r.units[0].status = state; r.status = "partial"
            with self.assertRaises(ContextBuildError):
                build(r)
        r = fixture(); r.units[0].content.text = "  "
        with self.assertRaises(ContextBuildError):
            build(r)
        with self.assertRaises(ContextBuildError):
            build_annotation_context(fixture(), "missing", parse_result_ref="x")

    def test_mixed_provenance_and_generated_descriptions_separated(self):
        r = fixture(); u = r.units[0]
        u.content.text = "蒸发\n图像描述：水面上有蒸汽"
        u.content.fragments = [TextFragment(text="蒸发", location=u.location, provenance=Provenance(method="ocr", engine="x")),
            TextFragment(text="图像描述：水面上有蒸汽", location=u.location, provenance=Provenance(method="generated_description", engine="x"))]
        ctx = build(r)
        self.assertEqual({s.kind for s in ctx.sources}, {"ocr", "generated_description"})

    def test_annotation_validation_is_independent_of_document_conversion(self):
        ctx = build()
        result = ctx.validate_annotation(annotation(ctx))
        self.assertIsInstance(result, AnnotationPayload)
        doc = TeachingDocument.from_annotation(result, ctx.document_source, original_content=ctx.page_content)
        self.assertNotIn("evidence", doc.to_document().metadata)
        result.evidence[0].quote = "不存在"
        with self.assertRaises(ValueError):
            ctx.validate_annotation(result)

    def test_known_metadata_cannot_be_overwritten_and_candidate_cannot_justify_grade(self):
        r = fixture(); r.units[0].metadata = TeachingMetadata(subject="科学", evidence=[
            MetadataEvidence(field="subject", text="科学", source="user")])
        ctx = build(r)
        with self.assertRaises(ValueError):
            ctx.validate_annotation(annotation(ctx))
        r = fixture(); r.units[0].metadata = TeachingMetadata(title="五年级", title_source="layout_candidate")
        ctx = build(r); a = annotation(ctx)
        a.metadata.grade = "五年级"
        title = next(s for s in ctx.sources if s.role == "title")
        a.evidence.append(a.evidence[0].model_copy(update={"evidence_id": "e2", "source_id": title.source_id,
                            "quote": "五年级", "field": "metadata.grade", "value": "五年级"}))
        with self.assertRaises(ValueError):
            ctx.validate_annotation(a)

    def test_mapping_tampering_rejected(self):
        ctx = build(); data = ctx.model_dump()
        data["document_source"]["evidence_sources"][0]["text"] = "篡改"
        with self.assertRaises(ValueError):
            AnnotationContext.model_validate(data)

    def test_short_fragment_does_not_break_long_fragment_coverage(self):
        r = fixture(); u = r.units[0]
        u.content.text = "蒸发\n引出蒸发"
        u.content.fragments = []
        u.blocks = [ParsedBlock(block_id=f"b{i}", order=i, kind="paragraph", location=u.location,
                                content=Content(text=text), status="success")
                    for i, text in enumerate(["蒸发", "引出蒸发"])]
        ctx = build(r)
        self.assertNotIn("target_text_not_fully_mapped", ctx.warnings)
        self.assertEqual(len(ctx.sources), 2)

    def test_cli_isolates_empty_unit_and_exports_prompt_and_local_mapping(self):
        r = fixture(); u = r.units[0]
        r.units.append(ParsedUnit(unit_id="../bad", resource_id="r1", resource_version=1,
                                 order=1, location=u.location, status="success"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "parsed.json"
            path.write_text(r.model_dump_json(), encoding="utf-8")
            out = Path(folder) / "out"
            self.assertEqual(context_main([str(path), "--output-dir", str(out)]), 1)
            self.assertEqual(len(list(out.glob("*.input.json"))), 1)
            self.assertEqual(len(list(out.glob("*.context.json"))), 1)
            self.assertFalse((Path(folder) / "bad").exists())


if __name__ == "__main__":
    unittest.main()
