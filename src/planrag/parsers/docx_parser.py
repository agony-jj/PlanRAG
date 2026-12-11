"""Ordered OOXML extraction; accepted revisions form the readable body."""

import mimetypes
import posixpath
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from lxml import etree
from PIL import Image, UnidentifiedImageError

from planrag.schemas.parsing import (
    Asset, Content, DocxLocation, ParsedBlock, ParsedResource, ParsedUnit,
    ParseIssue, Provenance, StageResult, TableCell, TextFragment, TextStyle,
)
from .base import BaseParser, ParseError, stable_id

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
      "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
      "v": "urn:schemas-microsoft-com:vml"}


def tag(name):
    prefix, local = name.split(":")
    return f"{{{NS[prefix]}}}{local}"


def val(node, name, default=None):
    found = node.find(name, NS)
    return found.get(tag("w:val"), default) if found is not None else default


def accepted_text(node):
    if node.tag == tag("w:del"):
        return ""
    if node.tag in (tag("w:t"), tag("m:t")):
        return node.text or ""
    if node.tag == tag("w:tab"):
        return "\t"
    if node.tag in (tag("w:br"), tag("w:cr")):
        return "\n"
    return "".join(accepted_text(c) for c in node)


class DOCXParser(BaseParser):
    format = "docx"

    def parse(self, path: Path, *, resource_id=None, resource_version=1, include_ocr=False) -> ParsedResource:
        info = self.prepare_resource(path, resource_id=resource_id, resource_version=resource_version)
        try:
            with ZipFile(info.source_path) as package:
                result = _Reader(info, package, self.settings.data_dir).read()
        except (BadZipFile, etree.XMLSyntaxError, KeyError):
            raise ParseError("Invalid or incomplete DOCX OOXML package") from None
        if include_ocr:
            from .docx_ocr import enrich_images
            return enrich_images(result, self.settings, self.ocr_client)
        return result


class _Reader:
    """Per-call state so the same parser may safely parse multiple documents."""
    def __init__(self, info, package, data_dir):
        self.info, self.package = info, package
        self.asset_dir = Path(data_dir) / "assets" / sha256(info.resource_id.encode()).hexdigest() / str(info.resource_version)
        self.root = self.xml("word/document.xml")
        self.styles = {s.get(tag("w:styleId")): s for s in self.optional_xml("word/styles.xml")}
        self.numbering = self.optional_xml("word/numbering.xml")
        self.comments = {c.get(tag("w:id")): c for c in self.optional_xml("word/comments.xml")}
        self.rels = {r.get("Id"): r for r in self.optional_xml("word/_rels/document.xml.rels")}
        self.paragraphs = {p: n for n, p in enumerate(self.root.iter(tag("w:p")))}
        self.tables = {t: n for n, t in enumerate(self.root.iter(tag("w:tbl")))}
        self.headings, self.units, self.assets, self.issues = [], [], [], []
        self.current = None

    def xml(self, name):
        return etree.fromstring(self.package.read(name), etree.XMLParser(resolve_entities=False, no_network=True))

    def optional_xml(self, name):
        return self.xml(name) if name in self.package.namelist() else etree.Element("empty")

    def ident(self, kind, key):
        return stable_id(self.info.resource_id, self.info.resource_version, kind, key)

    def location(self, node, cell=None, part="word/document.xml"):
        return DocxLocation(xml_path=node.getroottree().getpath(node), part=part,
            heading_path=[text for _, text in self.headings],
            paragraph_index=self.paragraphs.get(node), **(cell or {}))

    def content(self, text, location, refs=()):
        return Content(text=text, asset_refs=list(refs), fragments=[TextFragment(text=text,
            location=location, provenance=Provenance(method="native", engine="ooxml"))] if text else [])

    def issue(self, code, message, location=None):
        issue = ParseIssue(code=code, message=message, location=location,
                           stage="native", severity="warning")
        self.issues.append(issue)
        if self.current is not None:
            self.current.issues.append(issue)

    def style_chain(self, p):
        style_id = val(p, "w:pPr/w:pStyle")
        seen, chain = set(), []
        while style_id and style_id not in seen and style_id in self.styles:
            seen.add(style_id)
            style = self.styles[style_id]
            chain.append(style)
            style_id = val(style, "w:basedOn")
        return chain

    def paragraph_properties(self, p):
        chain = [p, *self.style_chain(p)]
        def inherited(path, default=None):
            return next((val(s, path) for s in chain if val(s, path) is not None), default)
        outline = inherited("w:pPr/w:outlineLvl")
        # outlineLvl=9 explicitly marks body text and overrides a heading style.
        level = int(outline) + 1 if outline is not None and int(outline) < 9 else None
        if outline is None:
            for style in chain[1:]:
                match = re.fullmatch(r"(?:heading\s*|标题\s*)([1-9])", val(style, "w:name", ""), re.I)
                if match:
                    level = int(match[1])
                    break
        num_id, ilvl = inherited("w:pPr/w:numPr/w:numId"), inherited("w:pPr/w:numPr/w:ilvl", "0")
        marker = fmt = None
        if num_id and num_id != "0":
            for num in self.numbering.findall("w:num", NS):
                if num.get(tag("w:numId")) == num_id:
                    levels = self.numbering.xpath("w:abstractNum[@w:abstractNumId=$id]/w:lvl[@w:ilvl=$level]",
                        namespaces=NS, id=val(num, "w:abstractNumId"), level=ilvl)
                    if levels:
                        marker, fmt = val(levels[0], "w:lvlText"), val(levels[0], "w:numFmt")
        return level, num_id if num_id != "0" else None, int(ilvl), marker, fmt

    def new_unit(self, node):
        loc = self.location(node)
        self.current = ParsedUnit(unit_id=self.ident("unit", loc.xml_path), resource_id=self.info.resource_id,
            resource_version=self.info.resource_version, order=len(self.units), location=loc, status="success")
        self.units.append(self.current)

    def block(self, node, kind, text="", parent=None, cell=None, **kwargs):
        loc = self.location(node, cell)
        block = ParsedBlock(block_id=self.ident("block", loc.xml_path), order=len(self.current.blocks),
            parent_block_id=parent, kind=kind, content=self.content(text, loc), location=loc, status="success", **kwargs)
        self.current.blocks.append(block)
        return block

    def paragraph(self, p, parent=None, cell=None):
        text = accepted_text(p)
        level, num_id, ilvl, marker, fmt = self.paragraph_properties(p)
        if parent is None and level and text.strip():
            self.headings = [(n, title) for n, title in self.headings if n < level]
            self.headings.append((level, text.strip()))
            self.new_unit(p)
        if self.current is None:
            self.new_unit(p)
        block = self.block(p, "heading" if level else "list" if num_id else "paragraph", text, parent, cell,
            heading_level=level, list_id=num_id, list_level=ilvl if num_id else None, list_marker=marker, list_format=fmt)
        run = p.find("w:r/w:rPr", NS)
        if run is not None:
            def toggle(name):
                elem = run.find(name, NS)
                return None if elem is None else elem.get(tag("w:val"), "1") not in ("0", "false", "off")
            font, size = run.find("w:rFonts", NS), val(run, "w:sz")
            block.style = TextStyle(font_name=(font.get(tag("w:eastAsia")) or font.get(tag("w:ascii"))) if font is not None else None,
                font_size=float(size)/2 if size and float(size) > 0 else None,
                bold=toggle("w:b"), italic=toggle("w:i"), color=val(run, "w:color"))
        for node in p.iter():
            if any(a.tag == tag("w:del") for a in node.iterancestors()):
                continue
            if node.tag in (tag("a:blip"), tag("v:imagedata")):
                self.image(node, block, cell)
            elif node.tag in (tag("w:ins"), tag("w:del")):
                revision_text = "".join(node.itertext()) if node.tag == tag("w:del") else accepted_text(node)
                self.block(node, "revision", revision_text, block.block_id, cell,
                    revision_type="delete" if node.tag == tag("w:del") else "insert",
                    annotation_id=node.get(tag("w:id")), author=node.get(tag("w:author")))
            elif node.tag == tag("w:commentReference"):
                cid = node.get(tag("w:id"))
                comment = self.comments.get(cid)
                if comment is None:
                    self.issue("missing_comment", "批注引用不存在。", block.location)
                else:
                    annotation = self.block(node, "comment", "\n".join(accepted_text(cp) for cp in comment.findall("w:p", NS)),
                        block.block_id, cell, annotation_id=cid, author=comment.get(tag("w:author")))
                    annotation.additional_locations.append(self.location(comment, part="word/comments.xml"))
            elif node.tag == tag("m:oMath"):
                self.block(node, "formula", accepted_text(node), block.block_id, cell)
        if p.find(".//w:txbxContent", NS) is not None:
            self.issue("textbox_layout", "文本框文字已提取，但浮动版面关系未恢复。", block.location)
        return block

    def image(self, node, paragraph, cell):
        rid = node.get(tag("r:embed")) or node.get(tag("r:id")) or node.get(tag("r:link"))
        rel, loc = self.rels.get(rid), self.location(node, cell)
        if rel is None or rel.get("TargetMode") == "External":
            self.issue("image_relationship", "图片关系缺失或为外部链接，未下载。", loc)
            return
        target = rel.get("Target", "")
        target = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("word", target))
        if target not in self.package.namelist():
            self.issue("missing_image", "内嵌图片内容缺失。", loc)
            return
        blob = self.package.read(target)
        asset_id = self.ident("asset", loc.xml_path)
        path = self.asset_dir / (sha256(blob).hexdigest() + Path(target).suffix.lower())
        width = height = None
        try:
            with Image.open(BytesIO(blob)) as image:
                width, height = image.size
        except (UnidentifiedImageError, OSError):
            self.issue("image_dimensions", "图片已保留，当前无法读取其像素尺寸。", loc)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(blob)
        except OSError:
            self.issue("asset_write", "图片附件写入失败，请检查数据目录。", loc)
            return
        self.assets.append(Asset(asset_id=asset_id, path=path.resolve(), location=loc,
            media_type=mimetypes.guess_type(target)[0] or "application/octet-stream", width=width, height=height))
        image_block = self.block(node, "image", parent=paragraph.block_id, cell=cell)
        image_block.content.asset_refs.append(asset_id)
        paragraph.content.asset_refs.append(asset_id)

    def table(self, table, parent=None, outer_cell=None):
        if self.current is None:
            self.new_unit(table)
        block = self.block(table, "table", parent=parent, cell=outer_cell)
        active = {}
        for row_index, row in enumerate(table.findall("w:tr", NS)):
            column = int(val(row, "w:trPr/w:gridBefore", "0"))
            continued = {}
            header_node = row.find("w:trPr/w:tblHeader", NS)
            header = header_node is not None and header_node.get(tag("w:val"), "1") not in ("0", "false", "off")
            for tc in row.findall("w:tc", NS):
                span = int(val(tc, "w:tcPr/w:gridSpan", "1"))
                merge = tc.find("w:tcPr/w:vMerge", NS)
                cell_loc = dict(table_index=self.tables[table], row_index=row_index, column_index=column)
                if merge is not None and merge.get(tag("w:val"), "continue") == "continue" and column in active:
                    anchor = active[column]
                    anchor.row_span += 1
                    continued[column] = anchor
                else:
                    if merge is not None and merge.get(tag("w:val"), "continue") == "continue":
                        self.issue("orphan_vertical_merge", "纵向合并单元格缺少起始单元格。", self.location(tc, cell_loc))
                    anchor = TableCell(row_index=row_index, column_index=column, column_span=span,
                        is_header=header, location=self.location(tc, cell_loc))
                    block.cells.append(anchor)
                    start = len(self.current.blocks)
                    self.walk(tc, parent=block.block_id, cell=cell_loc)
                    children = self.current.blocks[start:]
                    roots = [b for b in children if b.parent_block_id == block.block_id]
                    anchor.content = self.content("\n".join(b.content.text for b in roots if b.content.text), anchor.location,
                        list(dict.fromkeys(ref for b in children for ref in b.content.asset_refs)))
                    if merge is not None:
                        continued[column] = anchor
                column += span
            active = continued
        block.content = self.content("\n".join(c.content.text for c in block.cells if c.content.text), block.location,
            list(dict.fromkeys(ref for c in block.cells for ref in c.content.asset_refs)))
        return block

    def walk(self, container, parent=None, cell=None):
        for node in container:
            if node.tag == tag("w:p"):
                self.paragraph(node, parent, cell)
            elif node.tag == tag("w:tbl"):
                self.table(node, parent, cell)
            elif node.tag in (tag("w:sdt"), tag("w:sdtContent"), tag("w:customXml")):
                self.walk(node, parent, cell)
            elif node.tag in (tag("w:ins"), tag("w:del")):
                if node.tag == tag("w:ins"):
                    self.walk(node, parent, cell)
                if self.current is None:
                    self.new_unit(node)
                text = accepted_text(node) if node.tag == tag("w:ins") else "".join(node.itertext())
                self.block(node, "revision", text, parent, cell,
                    revision_type="insert" if node.tag == tag("w:ins") else "delete",
                    annotation_id=node.get(tag("w:id")), author=node.get(tag("w:author")))
            elif node.tag == tag("w:altChunk"):
                self.issue("unsupported_altchunk", "外部嵌入文档尚未解析。", self.location(node, cell))

    def read(self):
        body = self.root.find("w:body", NS)
        if body is None:
            raise ParseError("DOCX body is missing")
        self.walk(body)
        for name in self.package.namelist():
            if re.fullmatch(r"word/(?:header\d+|footer\d+|footnotes|endnotes)\.xml", name):
                if accepted_text(self.xml(name)).strip():
                    self.issue("auxiliary_part", "页眉、页脚或脚注尾注未纳入正文教学单元。")
                    break
        meaningful = False
        for unit in self.units:
            roots = [b for b in unit.blocks if b.parent_block_id is None and b.kind not in ("revision", "comment")]
            unit.content = self.content("\n".join(b.content.text for b in roots if b.content.text), unit.location,
                list(dict.fromkeys(ref for b in unit.blocks for ref in b.content.asset_refs)))
            unit.content.context = " / ".join(unit.location.heading_path)
            meaningful |= bool(unit.content.text.strip() or unit.content.asset_refs)
            unit.status = "partial" if unit.issues else "success"
            unit.stages = [StageResult(stage="native", status=unit.status, issues=unit.issues)]
        if not meaningful:
            self.issue("empty_document", "未提取到有效正文或内嵌图片。")
        status = "failed" if not meaningful else "partial" if self.issues else "success"
        result = ParsedResource(resource=self.info, parser_version="docx-0.2.0", units=self.units,
            assets=self.assets, status=status, issues=self.issues,
            stages=[StageResult(stage="native", status=status, issues=self.issues), StageResult(stage="ocr", status="skipped")])
        return ParsedResource.model_validate_json(result.model_dump_json())
