"""Stage-two acceptance fixtures: generated OOXML with known expected content."""
import os
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.style import WD_STYLE_TYPE
from lxml import etree
from PIL import Image

from planrag.config import Settings
from planrag.parsers.base import ParseError, UnsupportedFormatError
from planrag.parsers.docx_parser import DOCXParser, NS
from planrag.schemas.parsing import ParsedResource


def edit_package(path, transform):
    with ZipFile(path) as z:
        entries = {name: z.read(name) for name in z.namelist()}
    transform(entries)
    with ZipFile(path, "w") as z:
        for name, blob in entries.items():
            z.writestr(name, blob)


class DOCXAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.path = self.folder / "lesson.docx"
        self.parser = DOCXParser(Settings(data_dir=self.folder / "data"))

    def parse(self, doc):
        doc.save(self.path)
        return self.parser.parse(self.path)

    def test_body_order_heading_paths_and_no_inferred_grade(self):
        doc = Document()
        doc.add_heading("教学过程", 1)
        doc.add_heading("课堂导入", 2)
        doc.add_paragraph("展示湿毛巾。")
        table = doc.add_table(rows=1, cols=2)
        table.cell(0, 0).text, table.cell(0, 1).text = "教师活动", "学生活动"
        doc.add_paragraph("讨论为什么会变干。")
        doc.add_heading("实验探究", 2)
        doc.add_paragraph("比较不同条件下的蒸发。")
        result = self.parse(doc)
        self.assertEqual(result.status, "success")
        unit = result.units[1]
        self.assertEqual(unit.location.heading_path, ["教学过程", "课堂导入"])
        self.assertEqual([b.kind for b in unit.blocks if b.parent_block_id is None],
                         ["heading", "paragraph", "table", "paragraph"])
        self.assertEqual(unit.content.text.count("教师活动"), 1)
        self.assertIsNone(unit.metadata.grade)
        self.assertIsNone(unit.metadata.teaching_role)
        self.assertEqual(result.units[2].location.heading_path, ["教学过程", "实验探究"])

    def test_table_header_horizontal_vertical_merges_and_teaching_columns(self):
        doc = Document()
        table = doc.add_table(rows=4, cols=3)
        table.rows[0].cells[0].merge(table.rows[0].cells[2]).text = "教学过程"
        table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for cell, text in zip(table.rows[1].cells, ["教师活动", "学生活动", "设计意图"]):
            cell.text = text
        table.cell(2, 0).merge(table.cell(3, 0)).text = "展示湿毛巾"
        table.cell(2, 1).text, table.cell(2, 2).text = "观察并提问", "联系生活经验"
        table.cell(3, 1).text, table.cell(3, 2).text = "讨论", "形成猜想"
        result = self.parse(doc)
        block = result.units[0].blocks[0]
        self.assertEqual(block.cells[0].column_span, 3)
        self.assertTrue(block.cells[0].is_header)
        merged = next(c for c in block.cells if (c.row_index, c.column_index) == (2, 0))
        self.assertEqual(merged.row_span, 2)
        self.assertEqual(block.content.text.count("展示湿毛巾"), 1)
        self.assertEqual(next(c.content.text for c in block.cells if (c.row_index, c.column_index) == (2, 2)), "联系生活经验")

    def test_nested_table_and_cell_paragraph_order(self):
        doc = Document()
        cell = doc.add_table(rows=1, cols=1).cell(0, 0)
        cell.paragraphs[0].text = "嵌套前"
        cell.add_table(rows=1, cols=1).cell(0, 0).text = "内层活动"
        cell.add_paragraph("嵌套后")
        result = self.parse(doc)
        tables = [b for b in result.units[0].blocks if b.kind == "table"]
        self.assertEqual(len(tables), 2)
        self.assertEqual(tables[1].parent_block_id, tables[0].block_id)
        self.assertLess(result.units[0].content.text.index("嵌套前"), result.units[0].content.text.index("内层活动"))
        self.assertEqual(result.units[0].content.text.count("内层活动"), 1)

    def test_inherited_heading_and_list_metadata(self):
        doc = Document()
        style = doc.styles.add_style("CustomTeachingHeading", WD_STYLE_TYPE.PARAGRAPH)
        style.base_style = doc.styles["Heading 2"]
        doc.add_paragraph("实验步骤", style=style)
        doc.add_paragraph("观察", style="List Bullet")
        result = self.parse(doc)
        blocks = result.units[0].blocks
        self.assertEqual(blocks[0].heading_level, 2)
        self.assertEqual(blocks[1].kind, "list")
        self.assertEqual(blocks[1].list_format, "bullet")
        self.assertIsNotNone(blocks[1].list_id)

    def test_hyperlink_tabs_and_breaks(self):
        doc = Document()
        p = doc.add_paragraph("链接：")
        link = OxmlElement("w:hyperlink")
        run, text = OxmlElement("w:r"), OxmlElement("w:t")
        text.text = "教学资源"
        run.append(text)
        link.append(run)
        p._p.append(link)
        p.add_run("\t第二行\n第三行")
        self.assertEqual(self.parse(doc).units[0].content.text, "链接：教学资源\t第二行\n第三行")

    def test_revision_accepted_view_and_comment_provenance(self):
        doc = Document()
        p = doc.add_paragraph("采用")
        for kind, value in [("del", "旧活动"), ("ins", "新活动")]:
            change = OxmlElement("w:" + kind)
            change.set(qn("w:id"), "1" if kind == "del" else "2")
            change.set(qn("w:author"), "教师甲")
            run, text = OxmlElement("w:r"), OxmlElement("w:delText" if kind == "del" else "w:t")
            text.text = value
            run.append(text)
            change.append(run)
            p._p.append(change)
        ref = OxmlElement("w:commentReference")
        ref.set(qn("w:id"), "7")
        p.add_run()._r.append(ref)
        doc.save(self.path)
        def add_comment(entries):
            entries["word/comments.xml"] = ('<w:comments xmlns:w="' + NS["w"] + '"><w:comment w:id="7" w:author="教师乙"><w:p><w:r><w:t>注意安全</w:t></w:r></w:p></w:comment></w:comments>').encode()
        edit_package(self.path, add_comment)
        result = self.parser.parse(self.path)
        self.assertEqual(result.units[0].content.text, "采用新活动")
        annotations = [b for b in result.units[0].blocks if b.kind in ("revision", "comment")]
        self.assertEqual([b.content.text for b in annotations], ["旧活动", "新活动", "注意安全"])
        self.assertEqual(annotations[-1].additional_locations[0].part, "word/comments.xml")

    def test_picture_only_document_no_api_and_asset_bytes(self):
        doc = Document()
        image = BytesIO()
        Image.new("RGB", (32, 24), "white").save(image, format="PNG")
        image.seek(0)
        doc.add_picture(image)
        doc.save(self.path)
        with patch.dict(os.environ, {}, clear=True):
            result = self.parser.parse(self.path)
        self.assertEqual(result.status, "success")
        self.assertEqual(len(result.assets), 1)
        self.assertEqual((result.assets[0].width, result.assets[0].height), (32, 24))
        self.assertEqual(result.assets[0].path.read_bytes(), image.getvalue())
        self.assertEqual(result.stages[1].status, "skipped")

    def test_stable_repeat_version_and_reused_parser(self):
        doc = Document()
        doc.add_paragraph("蒸发")
        first = self.parse(doc)
        second = self.parser.parse(self.path)
        self.assertEqual(first.model_dump_json(), second.model_dump_json())
        third = self.parser.parse(self.path, resource_version=2)
        self.assertNotEqual(first.units[0].unit_id, third.units[0].unit_id)
        other = Document()
        other.add_paragraph("另一个文件")
        self.assertEqual(self.parse(other).units[0].content.text, "另一个文件")

    def test_missing_image_is_partial_not_lost_text(self):
        doc = Document()
        doc.add_paragraph("保留正文")
        image = BytesIO()
        Image.new("RGB", (2, 2)).save(image, format="PNG")
        image.seek(0)
        doc.add_picture(image)
        doc.save(self.path)
        def remove_image(entries):
            for name in list(entries):
                if name.startswith("word/media/"):
                    del entries[name]
        edit_package(self.path, remove_image)
        result = self.parser.parse(self.path)
        self.assertEqual(result.status, "partial")
        self.assertIn("保留正文", result.units[0].content.text)
        self.assertEqual(result.issues[0].code, "missing_image")

    def test_source_paths_resolve_and_json_round_trip(self):
        doc = Document()
        doc.add_heading("导入", 1)
        doc.add_table(rows=1, cols=2).cell(0, 1).text = "活动"
        result = self.parse(doc)
        with ZipFile(self.path) as package:
            root = etree.fromstring(package.read("word/document.xml"))
        for unit in result.units:
            for block in unit.blocks:
                self.assertEqual(len(root.xpath(block.location.xml_path, namespaces=NS)), 1)
        self.assertEqual(ParsedResource.model_validate_json(result.model_dump_json()), result)

    def test_empty_and_invalid_input(self):
        self.assertEqual(self.parse(Document()).status, "failed")
        self.path.write_text("not a zip")
        with self.assertRaises(ParseError):
            self.parser.parse(self.path)
        with self.assertRaises(ParseError):
            self.parser.parse(self.folder / "missing.docx")
        wrong = self.folder / "wrong.doc"
        wrong.write_text("legacy")
        with self.assertRaises(UnsupportedFormatError):
            self.parser.parse(wrong)

    def test_unsupported_auxiliary_content_is_reported(self):
        doc = Document()
        doc.add_paragraph("正文")
        doc.sections[0].header.paragraphs[0].text = "页眉"
        result = self.parse(doc)
        self.assertEqual(result.status, "partial")
        self.assertTrue(any(i.code == "auxiliary_part" for i in result.issues))

    def test_content_control_and_block_revisions(self):
        doc = Document()
        original = doc.add_paragraph("内容控件里的活动")._p
        body = original.getparent()
        sdt, content = OxmlElement("w:sdt"), OxmlElement("w:sdtContent")
        body.remove(original)
        content.append(original)
        sdt.append(content)
        body.insert(0, sdt)
        for kind, value in [("del", "删除的段落"), ("ins", "插入的段落")]:
            wrapper = OxmlElement("w:" + kind)
            p, run, text = OxmlElement("w:p"), OxmlElement("w:r"), OxmlElement("w:t")
            text.text = value
            run.append(text)
            p.append(run)
            wrapper.append(p)
            body.insert(len(body)-1, wrapper)
        result = self.parse(doc)
        text = result.units[0].content.text
        self.assertIn("内容控件里的活动", text)
        self.assertNotIn("删除的段落", text)
        self.assertEqual(text.count("插入的段落"), 1)
        self.assertEqual(len([b for b in result.units[0].blocks if b.kind == "revision"]), 2)

    def test_attachment_write_failure_preserves_body(self):
        doc = Document()
        doc.add_paragraph("仍然保留")
        image = BytesIO()
        Image.new("RGB", (2, 2)).save(image, format="PNG")
        image.seek(0)
        doc.add_picture(image)
        blocked = self.folder / "blocked"
        blocked.write_text("not a directory")
        self.parser = DOCXParser(Settings(data_dir=blocked))
        result = self.parse(doc)
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.units[0].content.text, "仍然保留")
        self.assertEqual(result.issues[0].code, "asset_write")

    def test_repeated_image_placements_share_file_not_ids(self):
        doc = Document()
        image = BytesIO()
        Image.new("RGB", (2, 2)).save(image, format="PNG")
        for _ in range(2):
            image.seek(0)
            doc.add_picture(image)
        result = self.parse(doc)
        self.assertEqual(len(result.assets), 2)
        self.assertNotEqual(result.assets[0].asset_id, result.assets[1].asset_id)
        self.assertEqual(result.assets[0].path, result.assets[1].path)


if __name__ == "__main__":
    unittest.main()
