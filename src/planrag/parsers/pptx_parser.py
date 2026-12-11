"""Native slide objects and optional rendered-page OCR. One slide per unit."""
from pathlib import Path
from zipfile import BadZipFile
import unicodedata
import re

import numpy as np
from PIL import Image
from lxml import etree
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.exc import PackageNotFoundError

from planrag.schemas.parsing import (Asset,BoundingBox,ChartData,ChartSeries,Content,PPTXLocation,
    ParsedBlock,ParsedResource,ParsedUnit,ParseIssue,Provenance,StageResult,TableCell,TextFragment,
    TextStyle,TeachingMetadata)
from planrag.services.dashscope_ocr import DashScopeOCRClient
from planrag.services.geometry import map_box
from planrag.services.slide_geometry import shape_matrix,group_matrix,rect,scale,translate
from planrag.services.slide_renderer import LibreOfficeRenderer,RenderError
from .base import BaseParser,ParseError,stable_id


class PPTXParser(BaseParser):
    format="pptx"

    def __init__(self,settings=None,ocr_client=None,*,renderer=None):
        super().__init__(settings,ocr_client)
        self.renderer=renderer if renderer is not None else LibreOfficeRenderer(self.settings)

    def parse(self,path:Path,*,resource_id=None,resource_version=1,include_render=True,include_ocr=True):
        if include_ocr and not include_render:
            raise ValueError("Rendered-page OCR requires include_render=True")
        info=self.prepare_resource(path,resource_id=resource_id,resource_version=resource_version)
        try:
            presentation=Presentation(info.source_path)
        except (BadZipFile,PackageNotFoundError,KeyError,ValueError,etree.XMLSyntaxError):
            raise ParseError("Invalid or incomplete PPTX package") from None
        return _SlideReader(info,presentation,self.settings,self.ocr_client,self.renderer).read(include_render,include_ocr)


class _SlideReader:
    def __init__(self,info,presentation,settings,client,renderer):
        self.info,self.prs,self.settings=info,presentation,settings
        self.client=client if client is not None else DashScopeOCRClient(settings)
        self.renderer=renderer
        self.width,self.height=int(presentation.slide_width),int(presentation.slide_height)
        self.folder=settings.data_dir/"pptx"/info.sha256
        self.units,self.assets,self.issues=[],[],[]
        self.title_id=None

    def ident(self,kind,key):
        return stable_id(self.info.resource_id,self.info.resource_version,kind,key)

    def location(self,slide,shape=None,matrix=None,part="slide",node=None):
        boxes=[]
        if matrix is not None:
            x0,y0,x1,y1=rect(matrix)
            x0,y0,x1,y1=max(0,x0),max(0,y0),min(self.width,x1),min(self.height,y1)
            if x1>x0 and y1>y0:
                boxes=[BoundingBox(x0=x0,y0=y0,x1=x1,y1=y1,space="emu",canvas_width=self.width,canvas_height=self.height)]
        element=node if node is not None else shape._element if shape is not None else None
        return PPTXLocation(slide_number=slide,shape_id=str(shape.shape_id) if shape is not None else None,
            xml_path=element.getroottree().getpath(element) if element is not None else None,
            part=part,bounding_boxes=boxes)

    def content(self,text,loc):
        return Content(text=text,fragments=[TextFragment(text=text,location=loc,
            provenance=Provenance(method="native",engine="python-pptx"))] if text else [])

    def issue(self,unit,code,message,stage="native"):
        issue=ParseIssue(code=code,message=message,stage=stage,location=unit.location)
        self.issues.append(issue)
        unit.issues.append(issue)
        return issue

    def block(self,unit,key,kind,loc,text="",parent=None,**kwargs):
        block=ParsedBlock(block_id=self.ident("block",f"s{unit.order}:{key}"),order=len(unit.blocks),
            kind=kind,location=loc,content=self.content(text,loc),parent_block_id=parent,status="success",**kwargs)
        unit.blocks.append(block)
        return block

    def shapes(self,unit,shapes,parent_matrix,parent_id=None,prefix=""):
        for zi,shape in enumerate(shapes):
            key=prefix+str(shape.shape_id)
            try:
                matrix=shape_matrix(shape,parent_matrix)
                loc=self.location(unit.order+1,shape,matrix)
                args={"shape_name":shape.name,"z_order":zi}
                if shape.shape_type==MSO_SHAPE_TYPE.GROUP:
                    group=self.block(unit,key,"group",loc,parent=parent_id,**args)
                    self.shapes(unit,shape.shapes,group_matrix(shape,parent_matrix),group.block_id,key+"/")
                elif shape.has_table:
                    table=self.block(unit,key,"table",loc,parent=parent_id,**args)
                    widths=[c.width for c in shape.table.columns]
                    heights=[r.height for r in shape.table.rows]
                    for ri,row in enumerate(shape.table.rows):
                        for ci,cell in enumerate(row.cells):
                            if cell.is_spanned:
                                continue
                            cm=matrix@translate(sum(widths[:ci])/shape.width,sum(heights[:ri])/shape.height)@scale(
                                sum(widths[ci:ci+cell.span_width])/shape.width,sum(heights[ri:ri+cell.span_height])/shape.height)
                            cloc=self.location(unit.order+1,shape,cm,node=cell._tc)
                            table.cells.append(TableCell(row_index=ri,column_index=ci,row_span=cell.span_height,column_span=cell.span_width,
                                is_header=bool(shape.table.first_row and ri==0),content=self.content(cell.text,cloc),location=cloc))
                    table.content=self.content("\n".join(c.content.text for c in table.cells if c.content.text),loc)
                elif shape.has_chart:
                    chart=shape.chart
                    title=chart.chart_title.text_frame.text if chart.has_title and chart.chart_title.has_text_frame else None
                    data=ChartData(chart_type=str(chart.chart_type),title=title)
                    try:
                        data.categories=[str(c.label) for c in chart.plots[0].categories]
                    except (AttributeError,ValueError):
                        pass
                    for series in chart.series:
                        data.series.append(ChartSeries(name=series.name,values=list(series.values),
                            x_values=list(series.x_values) if hasattr(series,"x_values") else []))
                    text="\n".join([t for t in [title,", ".join(data.categories),
                        *(f"{s.name}: "+", ".join(str(v) for v in s.values) for s in data.series)] if t])
                    self.block(unit,key,"chart",loc,text,parent_id,chart=data,**args)
                elif shape.shape_type==MSO_SHAPE_TYPE.PICTURE:
                    image=shape.image
                    aid=self.ident("asset",f"s{unit.order}:{key}")
                    path=self.folder/"images"/(image.sha1+"."+image.ext)
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(image.blob)
                    width,height=image.size
                    cropw=1-shape.crop_left-shape.crop_right
                    croph=1-shape.crop_top-shape.crop_bottom
                    if cropw<=0 or croph<=0:
                        raise ValueError("Invalid picture crop")
                    image_matrix=matrix@scale(1/cropw,1/croph)@translate(-shape.crop_left,-shape.crop_top)@scale(1/width,1/height)
                    self.assets.append(Asset(asset_id=aid,path=path.resolve(),media_type=image.content_type,
                        location=loc,width=width,height=height,to_source_affine=(image_matrix[0,0],image_matrix[1,0],
                            image_matrix[0,1],image_matrix[1,1],image_matrix[0,2],image_matrix[1,2])))
                    block=self.block(unit,key,"image",loc,parent=parent_id,**args)
                    block.content.asset_refs.append(aid)
                elif shape.has_text_frame:
                    title=shape.shape_id==self.title_id
                    for pi,p in enumerate(shape.text_frame.paragraphs):
                        text=p.text
                        if not text.strip():
                            continue
                        ploc=self.location(unit.order+1,shape,matrix,node=p._p)
                        b=self.block(unit,f"{key}:p{pi}","heading" if title else "list" if p.level else "paragraph",
                            ploc,text,parent_id,heading_level=1 if title else None,list_level=p.level,**args)
                        if p.runs:
                            font=p.runs[0].font
                            b.style=TextStyle(font_name=font.name,font_size=font.size.pt if font.size else None,
                                bold=font.bold,italic=font.italic)
                else:
                    self.block(unit,key,"shape",loc,parent=parent_id,**args)
                    if shape.shape_type in (MSO_SHAPE_TYPE.EMBEDDED_OLE_OBJECT,MSO_SHAPE_TYPE.LINKED_OLE_OBJECT) or shape._element.xpath(".//a:graphicData"):
                        self.issue(unit,"pptx_unsupported_object","部分嵌入对象或 SmartArt 未恢复原生内容，请检查页面渲染。")
            except (OSError,ValueError,KeyError,AttributeError,TypeError):
                self.issue(unit,"pptx_shape_failed","该对象部分原生内容提取失败，其他对象仍保留。")

    def supplement(self,unit,path):
        with Image.open(path) as image:
            width,height=image.size
        aid=self.ident("asset",f"s{unit.order}:render")
        affine=(self.width/width,0,0,self.height/height,0,0)
        self.assets.append(Asset(asset_id=aid,path=Path(path).resolve(),media_type="image/png",location=unit.location,
                                width=width,height=height,to_source_affine=affine))
        unit.content.asset_refs.append(aid)
        result=self.client.recognize(path,image_id=aid,task="text_location").model_copy(deep=True)
        for issue in result.issues:
            issue.location=unit.location
            unit.issues.append(issue)
            self.issues.append(issue)
        native=[b for b in unit.blocks if b.location.part=="slide" and b.content.text]
        def normalized(text):
            return "".join(unicodedata.normalize("NFKC",text).split()).casefold()
        def mapped(location):
            from planrag.schemas.parsing import ImageLocation
            if not isinstance(location,ImageLocation) or location.image_id!=aid:
                raise ValueError("OCR location does not belong to rendered slide")
            return PPTXLocation(slide_number=unit.order+1,bounding_boxes=[map_box(b,affine,self.width,self.height,"emu") for b in location.bounding_boxes])
        for bi,block in enumerate(result.blocks):
            block.block_id=self.ident("block",f"s{unit.order}:ocr{bi}")
            block.order=len(unit.blocks)
            block.parent_block_id=None
            block.location=mapped(block.location)
            for fragment in block.content.fragments:
                fragment.location=mapped(fragment.location)
            # Native objects remain authoritative; matching line inside a native shape is duplicate.
            duplicate=False
            for old in native:
                texts=[normalized(line) for line in old.content.text.splitlines()]
                candidate=normalized(block.content.text)
                # OCR wraps a long native paragraph into shorter visual lines. Match
                # exact substrings only; retain mismatching recognition as evidence.
                if candidate not in texts and not (len(candidate)>=2 and candidate in normalized(old.content.text)):
                    continue
                for a in block.location.bounding_boxes:
                    for b in old.location.bounding_boxes:
                        area=(a.x1-a.x0)*(a.y1-a.y0)
                        inter=max(0,min(a.x1,b.x1)-max(a.x0,b.x0))*max(0,min(a.y1,b.y1)-max(a.y0,b.y0))
                        if area>0 and inter/area>=.5:
                            duplicate=True
            if not duplicate:
                unit.blocks.append(block)
        unit.stages.append(StageResult(stage="ocr",status=result.status,issues=result.issues,
            artifact_refs=[result.raw_response_ref] if result.raw_response_ref else []))

    def read(self,include_render,include_ocr):
        for si,slide in enumerate(self.prs.slides):
            loc=PPTXLocation(slide_number=si+1,package_part=str(slide.part.partname),slide_hidden=slide._element.get("show")=="0")
            title_shape=slide.shapes.title
            title_source="placeholder" if title_shape is not None else None
            if title_shape is None:
                def first_line(shape):
                    return next((line.strip() for line in shape.text.splitlines() if line.strip()),"")
                def font_size(shape):
                    return max((run.font.size.pt for p in shape.text_frame.paragraphs[:1] for run in p.runs if run.font.size),default=0)
                candidates=[shape for shape in slide.shapes if shape.has_text_frame and shape.text.strip()
                    and len(first_line(shape))<=20 and shape.top<self.height*.4
                    and not re.search(r"[?？=÷≈]",first_line(shape))
                    and not re.match(r"^(?:\d|[一二三四五六七八九十]+[、.])",first_line(shape))]
                if candidates:
                    title_shape=min(candidates,key=lambda shape:(-font_size(shape),shape.top,shape.left))
                    title_source="layout_candidate"
            title=(next((line.strip() for line in title_shape.text.splitlines() if line.strip()),None)
                if title_source=="layout_candidate" else title_shape.text.strip()) if title_shape is not None else None
            self.title_id=title_shape.shape_id if title_shape is not None else None
            unit=ParsedUnit(unit_id=self.ident("unit",f"slide:{slide.slide_id}"),resource_id=self.info.resource_id,
                resource_version=self.info.resource_version,order=si,unit_type="slide",location=loc,status="success",
                metadata=TeachingMetadata(title=title,title_source=title_source,resource_type="课件"))
            self.units.append(unit)
            self.shapes(unit,slide.shapes,np.eye(3))
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                text=slide.notes_slide.notes_text_frame.text.strip()
                if text:
                    nloc=PPTXLocation(slide_number=si+1,part="notes",package_part=str(slide.notes_slide.part.partname))
                    self.block(unit,"notes","notes",nloc,text)
            unit.stages.append(StageResult(stage="native",status="partial" if unit.issues else "success",issues=list(unit.issues)))
        if not self.units:
            raise ParseError("PPTX contains no slides")
        rendered=[]
        render_issue=None
        if include_render:
            try:
                rendered=self.renderer.render(self.info.source_path,self.folder/"render",len(self.units))
                if len(rendered)!=len(self.units):
                    raise RenderError("Rendered slide count mismatch")
                for path in rendered:
                    with Image.open(path) as image:
                        if abs((image.width/image.height)/(self.width/self.height)-1)>.01:
                            raise RenderError("Rendered slide aspect ratio mismatch")
            except (RenderError,OSError):
                render_issue="PPTX 页面渲染失败，请检查 LibreOffice 路径与转换环境。"
        for index,unit in enumerate(self.units):
            if render_issue:
                issue=self.issue(unit,"pptx_render_failed",render_issue,"render")
                unit.stages.append(StageResult(stage="render",status="failed",issues=[issue]))
                unit.stages.append(StageResult(stage="ocr",status="skipped"))
            elif include_render:
                unit.stages.append(StageResult(stage="render",status="success",artifact_refs=[str(rendered[index])]))
                if include_ocr:
                    try:
                        self.supplement(unit,rendered[index])
                    except (OSError,ValueError):
                        issue=self.issue(unit,"pptx_ocr_mapping","页面 OCR 或位置映射失败，已保留原生内容。","ocr")
                        unit.stages.append(StageResult(stage="ocr",status="failed",issues=[issue]))
                else:
                    unit.stages.append(StageResult(stage="ocr",status="skipped"))
            else:
                unit.stages.extend([StageResult(stage="render",status="skipped"),StageResult(stage="ocr",status="skipped")])
            refs=list(dict.fromkeys([*unit.content.asset_refs,*(a for b in unit.blocks for a in b.content.asset_refs)]))
            unit.content=Content(text="\n".join(b.content.text for b in unit.blocks if b.kind!="notes" and b.content.text),
                context="\n".join(b.content.text for b in unit.blocks if b.kind=="notes"),
                fragments=[f for b in unit.blocks for f in b.content.fragments],asset_refs=refs)
            unit.status="partial" if unit.issues else "success"
        stages=[StageResult(stage=stage,status="partial" if any(s.status in ("partial","failed") for u in self.units for s in u.stages if s.stage==stage)
            else "success" if any(s.status=="success" for u in self.units for s in u.stages if s.stage==stage) else "skipped") for stage in ("native","render","ocr")]
        result=ParsedResource(resource=self.info,parser_version="pptx-0.5.1",units=self.units,assets=self.assets,
            status="partial" if self.issues else "success",stages=stages,issues=self.issues)
        return ParsedResource.model_validate_json(result.model_dump_json())
