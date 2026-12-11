"""Offline annotation contracts; no model calls or API keys."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pydantic import ValidationError
from planrag.schemas.annotation import (
    AnnotationPayload, DocumentSource, KnowledgeBinding, TeachingDocument,
)


def payload():
    return {
        "page_content": "设计意图：引出蒸发。",
        "knowledge_labels": ["蒸发"],
        "metadata": {"teaching_role": None, "teaching_method": None,
                     "subject": None, "grade": None, "resource_type": None},
        "knowledge_structure": {
            "organization_patterns": ["直接陈述"], "description": "直接说明教学设计意图。",
            "outline": ["设计意图"], "evidence_ids": ["s1"],
        },
        "evidence": [{"evidence_id": "e1", "source_id": "b1", "quote": "引出蒸发",
                      "field": "knowledge_labels", "value": "蒸发"},
                     {"evidence_id":"s1", "source_id":"b1", "quote":"设计意图：引出蒸发。",
                      "field":"knowledge_structure", "value":"直接说明教学设计意图"}],
    }


def source():
    return DocumentSource(
        resource_id="r1", resource_version=1, unit_id="u1", source_path="教学资料.docx",
        source_format="docx", source_sha256="a" * 64,
        location={"format": "docx", "xml_path": "/w:document/w:body/w:p[1]"},
        parse_result_ref="data/parsed.json",
        evidence_sources=[{"source_id": "b1", "kind": "native", "text": "设计意图：引出蒸发。"}],
    )


def build(data=None, origin=None):
    data = data or payload()
    return TeachingDocument.from_annotation(
        AnnotationPayload.model_validate(data), origin or source(), original_content=payload()["page_content"])


class AnnotationSchemaTests(unittest.TestCase):
    def test_document_roundtrip_keeps_text_metadata_and_unknown_grade(self):
        result = build()
        document = result.to_document()
        self.assertEqual(document.page_content, payload()["page_content"])
        self.assertEqual(set(result.model_dump()), {"page_content", "metadata"})
        self.assertNotIn("page_content", document.metadata)
        self.assertIsNone(document.metadata["grade"])
        self.assertEqual(TeachingDocument.from_document(document), result)
        self.assertEqual(TeachingDocument.model_validate_json(result.model_dump_json()), result)
        self.assertEqual(set(document.metadata), {"resource_id", "unit_id", "knowledge_labels", "knowledge_structure",
            "subject", "grade", "resource_type", "teaching_role", "teaching_method"})

    def test_missing_field_extra_field_and_invalid_enum_fail(self):
        variants = []
        missing = payload(); del missing["metadata"]["grade"]; variants.append(missing)
        extra = payload(); extra["api_key"] = "never-save"; variants.append(extra)
        invalid = payload(); invalid["metadata"]["teaching_role"] = "问题导入"; variants.append(invalid)
        for variant in variants:
            with self.subTest(variant=variant), self.assertRaises(ValidationError):
                AnnotationPayload.model_validate(variant)

    def test_nonempty_tag_requires_matching_evidence(self):
        for field, value in [("grade", "五年级"), ("subject", "科学"), ("knowledge_labels", ["汽化"])]:
            data = payload()
            if field == "knowledge_labels":
                data[field] = value
            else:
                data["metadata"][field] = value
            with self.subTest(field=field), self.assertRaises(ValidationError):
                AnnotationPayload.model_validate(data)

    def test_fake_source_and_quote_rejected_when_binding(self):
        for field, value in [("source_id", "missing"), ("quote", "原文没有这句话")]:
            data = payload(); data["evidence"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                build(data)

    def test_model_rewrite_and_whitespace_only_content_rejected(self):
        data = payload(); data["page_content"] = "蒸发的定义是……"
        with self.assertRaises(ValueError):
            build(data)
        data["page_content"] = "  \n"
        with self.assertRaises(ValidationError):
            AnnotationPayload.model_validate(data)

    def test_duplicate_and_dangling_references_rejected(self):
        variants = []
        duplicate = payload(); duplicate["evidence"] *= 2; variants.append(duplicate)
        labels = payload(); labels["knowledge_labels"] *= 2; variants.append(labels)
        concept = payload(); concept["knowledge_structure"]["evidence_ids"] = ["missing"]; variants.append(concept)
        relation = payload(); relation["knowledge_structure"]["relations"] = [
            {"from_label": "蒸发", "to_label": "汽化", "relation": "part_of", "evidence_ids": ["e1"]}]; variants.append(relation)
        for data in variants:
            with self.subTest(data=data), self.assertRaises(ValidationError):
                AnnotationPayload.model_validate(data)

    def test_empty_annotations_allowed_for_insufficient_information(self):
        data = payload(); data.update(knowledge_labels=[], knowledge_structure={"organization_patterns": [], "description": None, "outline": [], "evidence_ids": []}, evidence=[])
        self.assertEqual(build(data).metadata.knowledge_labels, [])

    def test_source_format_and_duplicate_source_rejected(self):
        data = source().model_dump(); data["source_format"] = "pdf"
        with self.assertRaises(ValidationError):
            DocumentSource.model_validate(data)
        data = source().model_dump(); data["evidence_sources"] *= 2
        with self.assertRaises(ValidationError):
            DocumentSource.model_validate(data)

    def test_normalization_id_requires_confirmation(self):
        for data in [{"label": "蒸发", "knowledge_id": "K1"}, {"label": "蒸发", "status": "confirmed"}]:
            with self.assertRaises(ValidationError):
                KnowledgeBinding.model_validate(data)
        self.assertEqual(KnowledgeBinding(label="蒸发", status="confirmed", knowledge_id="K1").knowledge_id, "K1")

    def test_organization_preserved_and_evidence_removed(self):
        data = payload()
        result = build(data)
        self.assertEqual(result.metadata.knowledge_structure.organization_patterns, ["直接陈述"])
        self.assertEqual(result.metadata.knowledge_structure.outline, ["设计意图"])
        self.assertNotIn("evidence_ids", result.to_document().metadata["knowledge_structure"])
        self.assertEqual(data["knowledge_structure"]["evidence_ids"], ["s1"])

    def test_structure_cannot_borrow_label_evidence(self):
        data = payload(); data["knowledge_structure"]["evidence_ids"] = ["e1"]
        with self.assertRaises(ValidationError): AnnotationPayload.model_validate(data)

    def test_structure_needs_description_and_evidence(self):
        for field,value in [("description",None),("evidence_ids",[]),
                            ("organization_patterns",["直接陈述","直接陈述"])]:
            data=payload();data["knowledge_structure"][field]=value
            with self.assertRaises(ValidationError):AnnotationPayload.model_validate(data)

    def test_legacy_concept_structure_rejected(self):
        data=payload();data["knowledge_structure"]={"concepts":[],"relations":[]}
        with self.assertRaises(ValidationError):AnnotationPayload.model_validate(data)

    def test_restored_document_is_validated(self):
        doc = build().to_document()
        doc.metadata = copy.deepcopy(doc.metadata)
        doc.metadata["knowledge_structure"]["organization_patterns"] = ["不存在的模式"]
        with self.assertRaises(ValidationError):
            TeachingDocument.from_document(doc)

    def test_grouped_payload_has_exactly_five_top_level_fields(self):
        data = payload()
        result = AnnotationPayload.model_validate(data).model_dump()
        self.assertEqual(set(result), {
            "page_content", "knowledge_labels", "knowledge_structure", "metadata", "evidence"})
        self.assertEqual(set(result["metadata"]), {
            "teaching_role", "teaching_method", "subject", "grade", "resource_type"})
        data["subject"] = None
        with self.assertRaises(ValidationError):
            AnnotationPayload.model_validate(data)

    def test_nested_metadata_evidence_is_checked_then_projected(self):
        data = payload()
        data["metadata"]["subject"] = "科学"
        data["evidence"].append({"evidence_id": "e2", "source_id": "m1", "quote": "科学",
                                 "field": "metadata.subject", "value": "科学"})
        origin = source().model_dump()
        origin["evidence_sources"].append({"source_id": "m1", "kind": "trusted_metadata", "text": "学科：科学"})
        doc = build(data, DocumentSource.model_validate(origin)).to_document()
        self.assertIsInstance(doc.metadata, dict)
        self.assertEqual(doc.metadata["subject"], "科学")
        self.assertNotIn("metadata", doc.metadata)
        data["evidence"][-1]["value"] = "数学"
        with self.assertRaises(ValidationError):
            AnnotationPayload.model_validate(data)

    def test_document_contains_no_evidence_at_any_depth(self):
        data = payload()
        result = build(data)
        def inspect(value):
            if isinstance(value, dict):
                self.assertFalse({"evidence", "evidence_ids", "evidence_sources"} & set(value))
                for item in value.values():
                    inspect(item)
            elif isinstance(value, list):
                for item in value:
                    inspect(item)
        inspect(result.model_dump())
        inspect(result.to_document().model_dump())
        self.assertIn("evidence", data)
        self.assertEqual(data["knowledge_structure"]["evidence_ids"], ["s1"])

    def test_stored_contract_rejects_accidental_evidence_persistence(self):
        for field, value in [("evidence", payload()["evidence"]), ("evidence_sources", [])]:
            doc = build().to_document()
            doc.metadata[field] = value
            with self.subTest(field=field), self.assertRaises(ValidationError):
                TeachingDocument.from_document(doc)
        doc = build().to_document()
        doc.metadata["knowledge_structure"]["evidence_ids"] = ["e1"]
        with self.assertRaises(ValidationError):
            TeachingDocument.from_document(doc)


if __name__ == "__main__":
    unittest.main()
