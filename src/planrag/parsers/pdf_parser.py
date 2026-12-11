"""Native PDF extraction plus page/region OCR in unrotated crop-page points."""
from collections import Counter
from pathlib import Path

import pymupdf as fitz

from planrag.schemas.parsing import (Asset, BoundingBox, Content, PDFLocation, PDFPageInfo,
    ParsedBlock, ParsedResource, ParsedUnit, ParseIssue, Provenance, StageResult,
    TableCell, TextFragment, TextStyle)
from planrag.services.dashscope_ocr import DashScopeOCRClient
from planrag.services.geometry import map_box
from .base import BaseParser, ParseError, stable_id
from .pdf_layout import CONTINUED, duplicate_ocr, reading_order, role


class PDFParser(BaseParser):
    format = "pdf"

    def parse(self,path:Path,*,resource_id=None,resource_version=1,include_ocr=True):
        info=self.prepare_resource(path,resource_id=resource_id,resource_version=resource_version)
        try:
            document=fitz.open(info.source_path)
        except (fitz.FileDataError,fitz.EmptyFileError,RuntimeError):
            raise ParseError("Invalid or empty PDF") from None
        with document:
            if not document.is_pdf or document.needs_pass:
                raise ParseError("Input must be an unlocked PDF")
            return _PDFReader(info,document,self.settings,self.ocr_client,include_ocr).read()


class _PDFReader:
    def __init__(self,info,document,settings,client,include_ocr):
        self.info,self.doc,self.settings=info,document,settings
        self.client=client if client is not None else DashScopeOCRClient(settings)
        self.include_ocr=include_ocr
        self.folder=settings.data_dir / "pdf" / info.sha256
        self.units,self.assets,self.pages,self.issues=[],[],[],[]
        self.current=None
        self.heading_path=[]

    def ident(self,kind,key):
        return stable_id(self.info.resource_id,self.info.resource_version,kind,key)

    def bbox(self,rect,page):
        rect=fitz.Rect(rect)&page.rect
        if rect.is_empty:
            return None
        return BoundingBox(x0=rect.x0,y0=rect.y0,x1=rect.x1,y1=rect.y1,space="point",
                           canvas_width=page.rect.width,canvas_height=page.rect.height)

    def loc(self,page,rect=None):
        box=self.bbox(rect,page) if rect is not None else None
        return PDFLocation(page_number=page.number+1,heading_path=list(self.heading_path),bounding_boxes=[box] if box else [])

    def content(self,text,loc):
        return Content(text=text,fragments=[TextFragment(text=text,location=loc,
            provenance=Provenance(method="native",engine="pymupdf"))] if text else [])

    def block(self,page,key,kind,text="",rect=None,**kwargs):
        loc=self.loc(page,rect)
        return ParsedBlock(block_id=self.ident("block",f"p{page.number}:{key}"),order=0,kind=kind,
                           content=self.content(text,loc),location=loc,status="success",**kwargs)

    def issue(self,page,code,message,stage="native",retryable=False):
        issue=ParseIssue(code=code,message=message,stage=stage,location=self.loc(page),retryable=retryable)
        self.issues.append(issue)
        return issue

    def extract(self,page):
        data=page.get_text("dict")
        spans=[s for b in data["blocks"] if b["type"]==0 for line in b["lines"] for s in line["spans"] if s["text"].strip()]
        sizes=Counter()
        for span in spans:
            sizes[round(span["size"],1)]+=len(span["text"].strip())
        common=sizes.most_common(1)
        baseline=common[0][0] if common else 11
        blocks=[]
        image_regions=[]
        for bi,raw in enumerate(data["blocks"]):
            if raw["type"]==0:
                for li,line in enumerate(raw["lines"]):
                    text="".join(s["text"] for s in line["spans"]).strip()
                    if not text:
                        continue
                    first=line["spans"][0]
                    heading=max(s["size"] for s in line["spans"])>=max(14,baseline*1.3) and len(text)<=100 and role(text) is None
                    blocks.append(self.block(page,f"text{bi}.{li}","heading" if heading else "paragraph",text,line["bbox"],
                        heading_level=1 if heading else None,
                        style=TextStyle(font_name=first["font"],font_size=first["size"],bold=bool(first["flags"]&16),
                                        italic=bool(first["flags"]&2),color=f"#{first['color']:06x}")))
            elif raw["type"]==1:
                rect=fitz.Rect(raw["bbox"])&page.rect
                if rect.is_empty:
                    continue
                image_regions.append(rect)
                aid=self.ident("asset",f"p{page.number}:image{bi}")
                path=self.folder/f"p{page.number+1}-image{bi}.{raw['ext']}"
                try:
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(raw["image"])
                    transform=raw["transform"]
                    a,b,c,d,e,f=transform
                    self.assets.append(Asset(asset_id=aid,path=path.resolve(),media_type="image/"+raw["ext"],
                        location=self.loc(page,rect),width=raw["width"],height=raw["height"],
                        to_source_affine=(a/raw["width"],b/raw["width"],c/raw["height"],d/raw["height"],e,f)))
                    block=self.block(page,f"image{bi}","image",rect=rect)
                    block.content.asset_refs.append(aid)
                    blocks.append(block)
                except OSError:
                    self.issue(page,"pdf_image_write","PDF 内嵌图片保存失败。")
        # Rule-based tables are candidates, not model-confirmed table understanding.
        try:
            tables=page.find_tables().tables
            for ti,table in enumerate(tables):
                tblock=self.block(page,f"table{ti}","table",rect=table.bbox)
                for ri,row in enumerate(table.rows):
                    for ci,rect in enumerate(row.cells):
                        if rect is None:
                            continue
                        loc=self.loc(page,rect)
                        text=page.get_textbox(rect).strip()
                        # Compute spans against the table's logical grid boundaries.
                        xs=sorted(set(round(r[0],2) for r in table.cells if r)|{round(table.bbox[2],2)})
                        ys=sorted(set(round(r[1],2) for r in table.cells if r)|{round(table.bbox[3],2)})
                        cs=max(1,sum(rect[0]-.1<=x<rect[2]-.1 for x in xs))
                        rs=max(1,sum(rect[1]-.1<=y<rect[3]-.1 for y in ys))
                        tblock.cells.append(TableCell(row_index=ri,column_index=ci,row_span=rs,column_span=cs,
                            is_header=ri==0 and not table.header.external,content=self.content(text,loc),location=loc))
                if tblock.cells:
                    tblock.content=self.content("\n".join(c.content.text for c in tblock.cells if c.content.text),tblock.location)
                    blocks=[b for b in blocks if b.kind=="image" or not self.inside(b.location,table.bbox)]
                    blocks.append(tblock)
        except (ValueError,RuntimeError,AttributeError):
            self.issue(page,"pdf_tables","表格候选检测失败，已保留原生文本。")
        return blocks,image_regions

    @staticmethod
    def inside(loc,rect):
        return any(rect[0]<= (b.x0+b.x1)/2 <=rect[2] and rect[1]<= (b.y0+b.y1)/2 <=rect[3] for b in loc.bounding_boxes)

    def ocr(self,page,rect,index,native):
        rect=fitz.Rect(rect)&page.rect
        scale=self.settings.pdf_render_dpi/72
        estimate=rect.width*rect.height*scale*scale
        if estimate>self.settings.ocr_max_pixels:
            self.issue(page,"pdf_render_limit","OCR 区域超过像素限制，请降低 PDF_RENDER_DPI 或裁切。","render")
            return [],[]
        path=self.folder/f"p{page.number+1}-region{index}-{self.settings.pdf_render_dpi}dpi.png"
        try:
            pix=page.get_pixmap(matrix=fitz.Matrix(scale,scale),clip=rect,alpha=False)
            path.parent.mkdir(parents=True,exist_ok=True)
            pix.save(path)
        except (RuntimeError,OSError,ValueError):
            self.issue(page,"pdf_render_failed","PDF 区域渲染失败。","render",True)
            return [],[]
        aid=self.ident("asset",f"p{page.number}:region{index}:{self.settings.pdf_render_dpi}")
        affine=(1/scale,0,0,1/scale,pix.x/scale,pix.y/scale)
        self.assets.append(Asset(asset_id=aid,path=path.resolve(),media_type="image/png",location=self.loc(page,rect),
            width=pix.width,height=pix.height,to_source_affine=affine))
        result=self.client.recognize(path,image_id=aid,task="text_location").model_copy(deep=True)
        for issue in result.issues:
            issue.location=self.loc(page,rect)
            self.issues.append(issue)
        kept=[]
        for bi,block in enumerate(result.blocks):
            block.block_id=self.ident("block",f"p{page.number}:ocr{index}.{bi}")
            block.parent_block_id=None
            def mapped(loc):
                from planrag.schemas.parsing import ImageLocation
                if not isinstance(loc,ImageLocation) or loc.image_id!=aid:
                    raise ParseError("OCR returned an unrelated PDF image location")
                return PDFLocation(page_number=page.number+1,heading_path=list(self.heading_path),
                    bounding_boxes=[map_box(b,affine,page.rect.width,page.rect.height,"point") for b in loc.bounding_boxes])
            block.location=mapped(block.location)
            block.additional_locations=[mapped(l) for l in block.additional_locations]
            for fragment in block.content.fragments:
                fragment.location=mapped(fragment.location)
            for cell in block.cells:
                cell.location=mapped(cell.location)
                for fragment in cell.content.fragments:
                    fragment.location=mapped(fragment.location)
            if not duplicate_ocr(block,native+kept):
                kept.append(block)
        return kept,[result.raw_response_ref] if result.raw_response_ref else []

    def new_unit(self,block,kind):
        self.current=ParsedUnit(unit_id=self.ident("unit",block.block_id),resource_id=self.info.resource_id,
            resource_version=self.info.resource_version,order=len(self.units),unit_type=kind,
            location=block.location.model_copy(deep=True),status="success")
        self.units.append(self.current)

    def group(self,blocks,page,page_issues):
        ordered=reading_order(blocks,page.rect.width)
        # Without an explicit continuation marker, never merge a page boundary.
        previous=self.current
        self.current=None
        first_text=next((b.content.text for b in ordered if b.content.text.strip()),"")
        if previous is not None and CONTINUED.match(first_text) and self.settings.pdf_merge_explicit_continuations:
            self.current=previous
            self.current.additional_locations.append(self.loc(page))
        for block in ordered:
            text=block.content.text
            block.location.heading_path=list(self.heading_path)
            block.semantic_role=role(text)
            if block.kind=="heading":
                self.heading_path=[text]
                block.location.heading_path=list(self.heading_path)
                self.new_unit(block,"section")
            elif block.semantic_role=="question_stem":
                self.new_unit(block,"question")
            elif self.current is None:
                if previous is not None and text and CONTINUED.match(text) and self.settings.pdf_merge_explicit_continuations:
                    self.current=previous
                    self.current.additional_locations.append(self.loc(page))
                else:
                    self.new_unit(block,"page")
                    if previous is not None and previous.unit_type=="question" and text and block.semantic_role in ("option","answer","explanation"):
                        page_issues.append(self.issue(page,"pdf_continuation_uncertain","疑似跨页题目，缺少明确续页标记，已保留独立单元。","structure"))
            block.location.heading_path=list(self.heading_path)
            for fragment in block.content.fragments:
                fragment.location.heading_path=list(self.heading_path)
            for cell in block.cells:
                cell.location.heading_path=list(self.heading_path)
            block.order=len(self.current.blocks)
            self.current.blocks.append(block)
        if not ordered:
            sentinel=self.block(page,"empty","paragraph")
            self.new_unit(sentinel,"page")
            self.current.blocks.append(sentinel)
        for unit in self.units:
            if any(b.location.page_number==page.number+1 for b in unit.blocks):
                unit.issues.extend(i for i in page_issues if i not in unit.issues)

    def read(self):
        for page in self.doc:
            start=len(self.issues)
            rotation=page.rotation
            page.set_rotation(0)
            try:
                blocks,images=self.extract(page)
                native=[b for b in blocks if b.content.text.strip()]
                chars=sum(len(b.content.text.strip()) for b in native)
                kind="mixed" if chars and images else "native" if chars else "scanned" if images else "vector" if page.get_drawings() else "blank"
                regions=([page.rect] if kind in ("scanned","vector") else images if kind=="mixed" else [])
                # Overlapping raster placements should not trigger duplicate OCR requests.
                unique=[]
                for r in regions:
                    if not any((r&u).get_area()>=.95*min(r.get_area(),u.get_area()) for u in unique):
                        unique.append(r)
                page_info=PDFPageInfo(page_number=page.number+1,width=page.rect.width,height=page.rect.height,
                    rotation=rotation,cropbox=tuple(page.cropbox),page_type=kind,native_text_chars=chars,
                    ocr_regions=[self.bbox(r,page) for r in unique])
                self.pages.append(page_info)
                raw_refs=[]
                if unique and self.include_ocr:
                    for ri,rect in enumerate(unique):
                        extra,refs=self.ocr(page,rect,ri,native)
                        blocks.extend(extra)
                        raw_refs.extend(refs)
                elif unique:
                    self.issue(page,"pdf_ocr_skipped","本页包含需识别的视觉区域，OCR 已显式关闭。","ocr")
                issues=self.issues[start:]
                self.group(blocks,page,issues)
                for unit in self.units:
                    if any(b.location.page_number==page.number+1 for b in unit.blocks):
                        unit.stages.extend([StageResult(stage="native",status="success"),
                            StageResult(stage="ocr",status="partial" if issues and unique else "success" if unique and self.include_ocr else "skipped",
                                artifact_refs=raw_refs,issues=[i for i in issues if i.stage=="ocr"])])
            except (RuntimeError,OSError,ValueError) as exc:
                # Isolate page-level errors; keep all previously extracted pages.
                issue=self.issue(page,"pdf_page_failed","该页解析失败，其他页面结果已保留。")
                sentinel=self.block(page,"failure","paragraph")
                self.new_unit(sentinel,"page")
                self.current.status="failed"
                self.current.issues.append(issue)
                self.current.stages=[StageResult(stage="native",status="failed",issues=[issue])]
                if not any(p.page_number==page.number+1 for p in self.pages):
                    self.pages.append(PDFPageInfo(page_number=page.number+1,width=page.rect.width,height=page.rect.height,
                        rotation=rotation,cropbox=tuple(page.cropbox),page_type="unknown",native_text_chars=0))
            finally:
                page.set_rotation(rotation)
        for unit in self.units:
            unit.content=Content(text="\n".join(b.content.text for b in unit.blocks if b.kind!="image" and b.content.text),
                fragments=[f for b in unit.blocks for f in b.content.fragments],
                asset_refs=list(dict.fromkeys(a for b in unit.blocks for a in b.content.asset_refs)))
            if unit.status!="failed":
                unit.status="partial" if unit.issues else "success"
            unit.content.context=" / ".join(unit.blocks[0].location.heading_path) if unit.blocks else ""
        if not self.units:
            raise ParseError("PDF has no pages")
        status="failed" if all(u.status=="failed" for u in self.units) else "partial" if self.issues else "success"
        ocr_stages=[s for u in self.units for s in u.stages if s.stage=="ocr"]
        ocr_status="partial" if any(s.status=="partial" for s in ocr_stages) else "success" if any(s.status=="success" for s in ocr_stages) else "skipped"
        result=ParsedResource(resource=self.info,parser_version="pdf-0.4.0",units=self.units,assets=self.assets,pages=self.pages,
            status=status,issues=self.issues,stages=[StageResult(stage="native",status="partial" if any(i.stage=="native" for i in self.issues) else "success"),
                StageResult(stage="ocr",status=ocr_status,issues=[i for i in self.issues if i.stage=="ocr"])])
        return ParsedResource.model_validate_json(result.model_dump_json())
