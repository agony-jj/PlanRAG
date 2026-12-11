"""Stage-five acceptance with generated presentations and injected render/OCR."""
import io
import os
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from PIL import Image
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from planrag.config import Settings
from planrag.parsers import PPTXParser,ParseError
from planrag.schemas.parsing import (BoundingBox,Content,ImageLocation,ParsedBlock,ParsedResource,
    ParseIssue,Provenance,TextFragment)
from planrag.services.ocr_client import OCRResult
from planrag.services.slide_renderer import LibreOfficeRenderer,RenderError


class FakeRenderer:
    def __init__(self,failed=False,mismatch=False):
        self.failed,self.mismatch=failed,mismatch
    def render(self,source,output_dir,slide_count):
        if self.failed:
            raise RenderError("injected")
        output_dir.mkdir(parents=True,exist_ok=True)
        paths=[]
        for index in range(slide_count-int(self.mismatch)):
            path=output_dir/f"slide-{index+1}.png"
            Image.new("RGB",(1000,750),"white").save(path)
            paths.append(path)
        return paths


class FakeOCR:
    def __init__(self,text="Image-only text",failed=False,box=(100,100,300,140)):
        self.text,self.failed,self.box=text,failed,box
        self.calls=[]
    def recognize(self,path,*,image_id,task="text_location"):
        self.calls.append(path)
        loc=ImageLocation(image_id=image_id,bounding_boxes=[BoundingBox(x0=self.box[0],y0=self.box[1],x1=self.box[2],y1=self.box[3],
            space="pixel",canvas_width=1000,canvas_height=750)])
        if self.failed:
            return OCRResult(model="test",task=task,status="failed",issues=[ParseIssue(code="test_ocr_failed",message="simulated",stage="ocr")])
        block=ParsedBlock(block_id="test",order=0,kind="paragraph",location=loc,status="success",content=Content(text=self.text,
            fragments=[TextFragment(text=self.text,location=loc,provenance=Provenance(method="ocr",engine="test"))]))
        return OCRResult(model="test",task=task,status="success",blocks=[block])


class PPTXAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        self.path=self.folder/"lesson.pptx"
        self.settings=Settings(data_dir=self.folder/"data")

    def parse(self,prs,*,client=None,renderer=None,native=True):
        prs.save(self.path)
        return PPTXParser(self.settings,client,renderer=renderer).parse(self.path,include_render=not native,include_ocr=not native)

    def test_slide_order_titles_notes_and_unknown_teaching_metadata(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text="蒸发"
        slide.placeholders[1].text="湿毛巾为什么会变干？"
        slide.notes_slide.notes_text_frame.text="请学生联系生活经验。"
        prs.slides.add_slide(prs.slide_layouts[6])
        with patch.dict(os.environ,{},clear=True):
            result=self.parse(prs)
        self.assertEqual(len(result.units),2)
        self.assertEqual(result.units[0].metadata.title,"蒸发")
        self.assertEqual(result.units[1].location.slide_number,2)
        self.assertNotIn("请学生",result.units[0].content.text)
        self.assertIn("生活经验",result.units[0].content.context)
        self.assertIsNone(result.units[0].metadata.grade)
        self.assertIsNone(result.units[0].metadata.teaching_role)
        self.assertEqual(result.status,"success")

    def test_shape_id_coordinates_and_font(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        shape=slide.shapes.add_textbox(Inches(1),Inches(1),Inches(3),Inches(1))
        run=shape.text_frame.paragraphs[0].add_run()
        run.text="Native text"
        run.font.size=Pt(24)
        run.font.bold=True
        result=self.parse(prs)
        b=result.units[0].blocks[0]
        self.assertEqual(b.location.shape_id,str(shape.shape_id))
        self.assertAlmostEqual(b.location.bounding_boxes[0].x0,Inches(1))
        self.assertEqual(b.style.font_size,24)
        self.assertTrue(b.style.bold)

    def test_table_merged_cells_and_native_text_not_duplicated(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        table=slide.shapes.add_table(3,3,Inches(1),Inches(1),Inches(6),Inches(3)).table
        table.cell(0,0).merge(table.cell(0,2))
        table.cell(0,0).text="教学过程"
        table.cell(1,0).merge(table.cell(2,0))
        table.cell(1,0).text="教师活动"
        table.cell(1,1).text="学生活动"
        table.cell(1,2).text="设计意图"
        result=self.parse(prs)
        cells=result.units[0].blocks[0].cells
        self.assertEqual(cells[0].column_span,3)
        self.assertEqual(cells[1].row_span,2)
        self.assertEqual(result.units[0].content.text.count("教师活动"),1)

    def test_chart_preserves_categories_series_values(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        data=CategoryChartData()
        data.categories=["A","B"]
        data.add_series("Temperature",[20,30])
        slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED,Inches(1),Inches(1),Inches(6),Inches(4),data)
        result=self.parse(prs)
        self.assertEqual(result.status,"success")
        chart=result.units[0].blocks[0].chart
        self.assertEqual(chart.categories,["A","B"])
        self.assertEqual(chart.series[0].values,[20,30])

    def test_image_bytes_and_source_placement(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        stream=io.BytesIO()
        Image.new("RGB",(40,20),"red").save(stream,"PNG")
        stream.seek(0)
        slide.shapes.add_picture(stream,Inches(1),Inches(2),width=Inches(3))
        result=self.parse(prs)
        asset=result.assets[0]
        self.assertEqual(asset.path.read_bytes(),stream.getvalue())
        self.assertEqual((asset.width,asset.height),(40,20))
        self.assertEqual(asset.location.bounding_boxes[0].y0,Inches(2))

    def test_scaled_group_parent_and_coordinates(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        group=slide.shapes.add_group_shape()
        child=group.shapes.add_textbox(Inches(1),Inches(1),Inches(2),Inches(1))
        child.text="Grouped"
        group.left=Inches(2)
        group.top=Inches(3)
        group.width=Inches(4)
        group.height=Inches(2)
        result=self.parse(prs)
        parent,b=result.units[0].blocks
        self.assertEqual(b.parent_block_id,parent.block_id)
        box=b.location.bounding_boxes[0]
        self.assertAlmostEqual(box.x0,Inches(2))
        self.assertAlmostEqual(box.y0,Inches(3))
        self.assertAlmostEqual(box.x1,Inches(6))

    def test_shape_rotation_preserves_enclosing_box(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        shape=slide.shapes.add_textbox(Inches(2),Inches(2),Inches(2),Inches(1))
        shape.text="Rotated"
        shape.rotation=90
        box=self.parse(prs).units[0].blocks[0].location.bounding_boxes[0]
        self.assertAlmostEqual(box.x1-box.x0,Inches(1))
        self.assertAlmostEqual(box.y1-box.y0,Inches(2))

    def test_rendered_ocr_mapped_to_slide_emu(self):
        prs=Presentation()
        prs.slides.add_slide(prs.slide_layouts[6])
        client=FakeOCR()
        result=self.parse(prs,client=client,renderer=FakeRenderer(),native=False)
        self.assertEqual(result.status,"success")
        box=result.units[0].blocks[0].location.bounding_boxes[0]
        self.assertAlmostEqual(box.x0,prs.slide_width*.1)
        self.assertAlmostEqual(box.y0,prs.slide_height*100/750)
        self.assertEqual(result.units[0].blocks[0].content.fragments[0].location.format,"pptx")

    def test_matching_native_text_not_repeated_by_ocr(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        slide.shapes.add_textbox(Inches(1),Inches(1),Inches(3),Inches(1)).text="Native text"
        result=self.parse(prs,client=FakeOCR("Native text",box=(110,110,200,130)),renderer=FakeRenderer(),native=False)
        self.assertEqual(result.units[0].content.text.count("Native text"),1)

    def test_render_failure_preserves_native(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        slide.shapes.add_textbox(0,0,Inches(2),Inches(1)).text="Still here"
        result=self.parse(prs,renderer=FakeRenderer(failed=True),native=False)
        self.assertEqual(result.status,"partial")
        self.assertEqual(result.units[0].content.text,"Still here")
        self.assertEqual(result.issues[0].code,"pptx_render_failed")

    def test_render_count_mismatch_is_not_mapped_to_wrong_slide(self):
        prs=Presentation()
        prs.slides.add_slide(prs.slide_layouts[6])
        client=FakeOCR()
        result=self.parse(prs,client=client,renderer=FakeRenderer(mismatch=True),native=False)
        self.assertEqual(result.status,"partial")
        self.assertEqual(client.calls,[])

    def test_ocr_failure_keeps_native(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        slide.shapes.add_textbox(0,0,Inches(2),Inches(1)).text="Native"
        result=self.parse(prs,client=FakeOCR(failed=True),renderer=FakeRenderer(),native=False)
        self.assertEqual(result.status,"partial")
        self.assertEqual(result.units[0].content.text,"Native")

    def test_repeat_version_and_round_trip(self):
        prs=Presentation()
        prs.slides.add_slide(prs.slide_layouts[6])
        first=self.parse(prs)
        parser=PPTXParser(self.settings)
        second=parser.parse(self.path,include_render=False,include_ocr=False)
        third=parser.parse(self.path,include_render=False,include_ocr=False,resource_version=2)
        self.assertEqual(first.model_dump_json(),second.model_dump_json())
        self.assertNotEqual(first.units[0].unit_id,third.units[0].unit_id)
        self.assertEqual(ParsedResource.model_validate_json(first.model_dump_json()),first)

    def test_invalid_or_empty_presentation(self):
        self.path.write_text("not a pptx")
        with self.assertRaises(ParseError):
            PPTXParser(self.settings).parse(self.path)
        with self.assertRaises(ParseError):
            self.parse(Presentation())

    def test_hidden_slide_and_duplicate_title_text(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[0])
        slide.shapes.title.text="Same text"
        slide.shapes.add_textbox(Inches(1),Inches(5),Inches(3),Inches(1)).text="Same text"
        slide._element.set("show","0")
        result=self.parse(prs)
        self.assertTrue(result.units[0].location.slide_hidden)
        self.assertEqual(len([b for b in result.units[0].blocks if b.kind=="heading"]),1)

    def test_cropped_picture_affine_is_preserved(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        stream=io.BytesIO()
        Image.new("RGB",(100,100)).save(stream,"PNG")
        stream.seek(0)
        picture=slide.shapes.add_picture(stream,Inches(2),Inches(2),Inches(2),Inches(2))
        picture.crop_left=.25
        picture.crop_right=.25
        result=self.parse(prs)
        a,b,c,d,e,f=result.assets[0].to_source_affine
        self.assertAlmostEqual(a*25+e,Inches(2))
        self.assertAlmostEqual(a*75+e,Inches(4))

    def test_render_aspect_mismatch_is_rejected(self):
        prs=Presentation()
        prs.slides.add_slide(prs.slide_layouts[6])
        class WrongAspect(FakeRenderer):
            def render(self,*args):
                paths=super().render(*args)
                Image.new("RGB",(1000,1000)).save(paths[0])
                return paths
        client=FakeOCR()
        result=self.parse(prs,client=client,renderer=WrongAspect(),native=False)
        self.assertEqual(result.status,"partial")
        self.assertEqual(client.calls,[])

    def test_render_only_does_not_call_ocr(self):
        prs=Presentation()
        prs.slides.add_slide(prs.slide_layouts[6])
        prs.save(self.path)
        client=FakeOCR()
        result=PPTXParser(self.settings,client,renderer=FakeRenderer()).parse(self.path,include_ocr=False)
        self.assertEqual(result.status,"success")
        self.assertEqual(client.calls,[])
        self.assertEqual(result.units[0].stages[-1].status,"skipped")

    def test_bad_asset_directory_keeps_other_shapes(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        slide.shapes.add_textbox(0,0,Inches(2),Inches(1)).text="Keep text"
        stream=io.BytesIO()
        Image.new("RGB",(10,10)).save(stream,"PNG")
        stream.seek(0)
        slide.shapes.add_picture(stream,Inches(2),Inches(2))
        blocked=self.folder/"blocked"
        blocked.write_text("not a directory")
        self.settings=Settings(data_dir=blocked)
        result=self.parse(prs)
        self.assertEqual(result.status,"partial")
        self.assertEqual(result.units[0].content.text,"Keep text")

    def test_ocr_wrapped_lines_inside_native_paragraph_are_not_repeated(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        slide.shapes.add_textbox(Inches(1),Inches(1),Inches(6),Inches(2)).text="A long native paragraph, wrapped visually onto two lines."
        result=self.parse(prs,client=FakeOCR("paragraph， wrapped visually",box=(110,110,250,130)),renderer=FakeRenderer(),native=False)
        self.assertEqual(len([b for b in result.units[0].blocks if any(f.provenance.method=="ocr" for f in b.content.fragments)]),0)

    def test_layout_title_is_explicitly_marked_as_candidate(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        slide.shapes.add_textbox(Inches(1),Inches(.2),Inches(7),Inches(1)).text="Visible heading"
        result=self.parse(prs)
        self.assertEqual(result.units[0].metadata.title,"Visible heading")
        self.assertEqual(result.units[0].metadata.title_source,"layout_candidate")

    def test_layout_candidate_does_not_promote_a_question(self):
        prs=Presentation()
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        slide.shapes.add_textbox(Inches(1),Inches(1),Inches(7),Inches(1)).text="How many apples?"
        self.assertIsNone(self.parse(prs).units[0].metadata.title)


class RendererAcceptanceTests(unittest.TestCase):
    def test_missing_executable_is_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            renderer=LibreOfficeRenderer(Settings(libreoffice_path=Path(folder)/"missing.exe"))
            with self.assertRaises(RenderError):
                renderer.executable()

    def test_conversion_timeout_becomes_render_error(self):
        with tempfile.TemporaryDirectory() as folder:
            renderer=LibreOfficeRenderer()
            with patch.object(renderer,"executable",return_value=Path("soffice.exe")),patch("subprocess.run",side_effect=subprocess.TimeoutExpired("soffice",1)):
                with self.assertRaises(RenderError):
                    renderer.render(Path(folder)/"source.pptx",Path(folder)/"out",1)

    def test_success_exit_without_pdf_is_not_success(self):
        with tempfile.TemporaryDirectory() as folder:
            renderer=LibreOfficeRenderer()
            with patch.object(renderer,"executable",return_value=Path("soffice.exe")),patch("subprocess.run",return_value=subprocess.CompletedProcess([],0)):
                with self.assertRaises(RenderError):
                    renderer.render(Path(folder)/"source.pptx",Path(folder)/"out",1)

    def test_command_and_pdf_to_png_mapping(self):
        import pymupdf as fitz
        with tempfile.TemporaryDirectory() as folder:
            renderer=LibreOfficeRenderer()
            commands=[]
            def convert(command,**kwargs):
                commands.append(command)
                out=Path(command[command.index("--outdir")+1])
                doc=fitz.open()
                doc.new_page(width=720,height=540)
                doc.save(out/"source.pdf")
                doc.close()
                return subprocess.CompletedProcess(command,0)
            with patch.object(renderer,"executable",return_value=Path("soffice.exe")),patch("subprocess.run",side_effect=convert):
                paths=renderer.render(Path(folder)/"source.pptx",Path(folder)/"out",1)
            self.assertEqual(len(paths),1)
            self.assertTrue(paths[0].is_file())
            self.assertIn("--headless",commands[0])
            self.assertTrue(any("UserInstallation=" in a for a in commands[0]))
            self.assertTrue(any("ExportHiddenSlides" in a for a in commands[0]))


if __name__=="__main__":
    unittest.main()
