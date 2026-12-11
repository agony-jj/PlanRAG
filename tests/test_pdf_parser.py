"""Stage-four acceptance with PDFs of known layout and injectable OCR."""
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import pymupdf as fitz
from PIL import Image,ImageDraw
from planrag.config import Settings
from planrag.parsers import PDFParser,ParseError
from planrag.parsers.pdf_layout import duplicate_ocr,reading_order
from planrag.parsers.pdf_parser import _PDFReader
from planrag.schemas.parsing import (BoundingBox,Content,ImageLocation,PDFLocation,ParsedBlock,
    ParsedResource,ParseIssue,Provenance,TextFragment)
from planrag.services.ocr_client import OCRResult


def raster():
    image=Image.new("RGB",(600,200),"white")
    ImageDraw.Draw(image).text((30,40),"EVAPORATION\nWet towel becomes dry.",fill="black")
    stream=io.BytesIO()
    image.save(stream,"PNG")
    return stream.getvalue()


class FakeOCR:
    def __init__(self,text="Scanned content",failed=False):
        self.calls=[]
        self.text,self.failed=text,failed

    def recognize(self,image_path,*,image_id,task="text_location"):
        with Image.open(image_path) as im:
            width,height=im.size
        self.calls.append((width,height,image_id))
        loc=ImageLocation(image_id=image_id,bounding_boxes=[BoundingBox(x0=20,y0=20,x1=100,y1=40,
                space="pixel",canvas_width=width,canvas_height=height)])
        if self.failed:
            return OCRResult(model="test",task=task,status="failed",issues=[ParseIssue(code="ocr_test_failure",
                message="Simulated failure",stage="ocr",location=loc,retryable=True)])
        block=ParsedBlock(block_id="fake",order=0,kind="paragraph",location=loc,status="success",
            content=Content(text=self.text,fragments=[TextFragment(text=self.text,location=loc,
                provenance=Provenance(method="ocr",engine="test"))]))
        return OCRResult(model="test",task=task,status="success",blocks=[block])


class PDFAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        self.path=self.folder/"lesson.pdf"
        self.settings=Settings(data_dir=self.folder/"data")

    def save_parse(self,doc,ocr=None,**kwargs):
        doc.save(self.path)
        doc.close()
        return PDFParser(self.settings,ocr).parse(self.path,**kwargs)

    def test_native_text_fonts_heading_and_offline(self):
        doc=fitz.open()
        page=doc.new_page(width=400,height=300)
        page.insert_text((40,40),"EVAPORATION",fontsize=18)
        page.insert_text((40,80),"Wet towel becomes dry.",fontsize=11)
        with patch.dict(os.environ,{},clear=True):
            result=self.save_parse(doc)
        self.assertEqual(result.status,"success")
        self.assertEqual(result.pages[0].page_type,"native")
        self.assertEqual(result.units[0].unit_type,"section")
        self.assertEqual(result.units[0].location.heading_path,["EVAPORATION"])
        block=result.units[0].blocks[1]
        self.assertEqual(block.style.font_size,11)
        self.assertEqual(block.location.bounding_boxes[0].space,"point")

    def test_scanned_page_requests_ocr_and_scales_pixel_coordinates(self):
        doc=fitz.open()
        page=doc.new_page(width=400,height=300)
        page.insert_image(page.rect,stream=raster())
        client=FakeOCR()
        result=self.save_parse(doc,client)
        self.assertEqual(result.pages[0].page_type,"scanned")
        self.assertEqual(len(client.calls),1)
        self.assertEqual(client.calls[0][:2],(800,600))
        block=next(b for b in result.units[0].blocks if b.content.text)
        box=block.location.bounding_boxes[0]
        self.assertEqual((box.x0,box.y0,box.x1,box.y1),(10,10,50,20))
        self.assertEqual(block.content.fragments[0].location.format,"pdf")
        self.assertIn("Scanned content",result.units[0].content.text)

    def test_mixed_page_crops_images_preserves_native_text(self):
        doc=fitz.open()
        page=doc.new_page(width=400,height=300)
        page.insert_text((30,30),"Native introduction")
        page.insert_image(fitz.Rect(100,100,300,200),stream=raster(),keep_proportion=False)
        client=FakeOCR()
        result=self.save_parse(doc,client)
        self.assertEqual(result.pages[0].page_type,"mixed")
        self.assertEqual(client.calls[0][:2],(400,200))
        body="\n".join(u.content.text for u in result.units)
        self.assertEqual(body.count("Native introduction"),1)
        self.assertEqual(body.count("Scanned content"),1)
        ocr=next(b for u in result.units for b in u.blocks if b.content.text=="Scanned content")
        self.assertEqual(ocr.location.bounding_boxes[0].x0,110)
        self.assertEqual(ocr.location.bounding_boxes[0].y0,110)

    def test_scan_no_ocr_returns_partial_with_original_image(self):
        doc=fitz.open()
        page=doc.new_page()
        page.insert_image(page.rect,stream=raster())
        result=self.save_parse(doc,include_ocr=False)
        self.assertEqual(result.status,"partial")
        self.assertTrue(result.assets)
        self.assertTrue(all(a.path.exists() for a in result.assets))
        self.assertTrue(any(i.code=="pdf_ocr_skipped" for i in result.issues))

    def test_ocr_failure_preserves_native_and_other_pages(self):
        doc=fitz.open()
        doc.new_page().insert_text((40,40),"Good page")
        page=doc.new_page()
        page.insert_image(page.rect,stream=raster())
        result=self.save_parse(doc,FakeOCR(failed=True))
        self.assertEqual(result.status,"partial")
        self.assertIn("Good page",result.units[0].content.text)
        self.assertTrue(any(i.code=="ocr_test_failure" for i in result.issues))

    def test_blank_page_does_not_call_ocr(self):
        doc=fitz.open()
        doc.new_page()
        client=FakeOCR()
        result=self.save_parse(doc,client)
        self.assertEqual(result.pages[0].page_type,"blank")
        self.assertEqual(result.status,"success")
        self.assertEqual(client.calls,[])

    def test_vector_only_page_routes_to_ocr(self):
        doc=fitz.open()
        doc.new_page().draw_rect(fitz.Rect(50,50,100,100))
        client=FakeOCR()
        result=self.save_parse(doc,client)
        self.assertEqual(result.pages[0].page_type,"vector")
        self.assertEqual(len(client.calls),1)

    def test_two_columns_read_down_left_before_right(self):
        doc=fitz.open()
        page=doc.new_page(width=600,height=500)
        # Deliberately insert the right column first in the PDF content stream.
        for x,y,text in [(340,80,"Right one"),(340,110,"Right two"),(40,80,"Left one"),(40,110,"Left two")]:
            page.insert_text((x,y),text,fontsize=11)
        result=self.save_parse(doc)
        self.assertEqual(result.units[0].content.text,"Left one\nLeft two\nRight one\nRight two")

    def test_question_options_answer_and_figure_grouping(self):
        doc=fitz.open()
        page=doc.new_page(width=400,height=400)
        for y,text in [(40,"1. Why does a towel dry?"),(70,"A. Evaporation"),(100,"B. Freezing")]:
            page.insert_text((30,y),text)
        page.insert_image(fitz.Rect(30,130,130,170),stream=raster(),keep_proportion=False)
        page.insert_text((30,200),"Answer: A")
        result=self.save_parse(doc,FakeOCR(text=""))
        question=next(u for u in result.units if u.unit_type=="question")
        self.assertEqual([b.semantic_role for b in question.blocks if b.content.text],
                         ["question_stem","option","option","answer"])
        self.assertTrue(any(b.kind=="image" for b in question.blocks))

    def test_explicit_cross_page_continuation_preserves_both_pages(self):
        doc=fitz.open()
        doc.new_page().insert_text((40,40),"1. Explain evaporation")
        page=doc.new_page()
        page.insert_text((40,40),"(continued)")
        page.insert_text((40,70),"A. The liquid surface")
        result=self.save_parse(doc)
        self.assertEqual(len(result.units),1)
        self.assertEqual(result.units[0].additional_locations[0].page_number,2)
        self.assertEqual({b.location.page_number for b in result.units[0].blocks},{1,2})

    def test_uncertain_cross_page_question_not_silently_merged(self):
        doc=fitz.open()
        doc.new_page().insert_text((40,40),"1. Explain evaporation")
        doc.new_page().insert_text((40,40),"A. The liquid surface")
        result=self.save_parse(doc)
        self.assertEqual(len(result.units),2)
        self.assertEqual(result.status,"partial")
        self.assertTrue(any(i.code=="pdf_continuation_uncertain" for i in result.issues))

    def test_table_candidate_cells_replace_duplicate_lines(self):
        doc=fitz.open()
        page=doc.new_page(width=400,height=400)
        for x in (40,160,280):
            page.draw_line((x,40),(x,140))
        for y in (40,90,140):
            page.draw_line((40,y),(280,y))
        for x,y,text in [(50,70,"Teacher"),(170,70,"Student"),(50,120,"Show towel"),(170,120,"Observe")]:
            page.insert_text((x,y),text)
        result=self.save_parse(doc)
        table=next(b for u in result.units for b in u.blocks if b.kind=="table")
        self.assertEqual(len(table.cells),4)
        self.assertEqual(result.units[0].content.text.count("Show towel"),1)
        self.assertEqual(table.cells[2].location.page_number,1)

    def test_rotated_page_uses_unrotated_page_coordinates(self):
        doc=fitz.open()
        page=doc.new_page(width=400,height=300)
        page.insert_image(page.rect,stream=raster())
        page.set_rotation(90)
        client=FakeOCR()
        result=self.save_parse(doc,client)
        self.assertEqual(result.pages[0].rotation,90)
        self.assertEqual((result.pages[0].width,result.pages[0].height),(400,300))
        self.assertEqual(client.calls[0][:2],(800,600))

    def test_cropbox_origin_and_source_bounds(self):
        doc=fitz.open()
        page=doc.new_page(width=500,height=500)
        page.insert_text((100,120),"Cropped text")
        page.set_cropbox(fitz.Rect(50,50,450,450))
        result=self.save_parse(doc)
        self.assertEqual(result.pages[0].width,400)
        box=result.units[0].blocks[0].location.bounding_boxes[0]
        self.assertAlmostEqual(box.x0,50)
        self.assertLessEqual(box.x1,400)

    def test_duplicate_requires_both_text_and_spatial_overlap(self):
        loc=PDFLocation(page_number=1,bounding_boxes=[BoundingBox(x0=10,y0=10,x1=100,y1=30,space="point",canvas_width=400,canvas_height=300)])
        a=ParsedBlock(block_id="a",order=0,kind="paragraph",location=loc,content=Content(text="Wet towel"))
        b=a.model_copy(deep=True)
        b.block_id="b"
        self.assertTrue(duplicate_ocr(b,[a]))
        b.location.bounding_boxes[0].y0=100
        b.location.bounding_boxes[0].y1=120
        self.assertFalse(duplicate_ocr(b,[a]))

    def test_page_failure_isolated(self):
        doc=fitz.open()
        doc.new_page().insert_text((40,40),"First")
        doc.new_page().insert_text((40,40),"Second")
        original=_PDFReader.extract
        def extract(reader,page):
            if page.number==0:
                raise RuntimeError("injected page failure")
            return original(reader,page)
        with patch.object(_PDFReader,"extract",extract):
            result=self.save_parse(doc)
        self.assertEqual(result.status,"partial")
        self.assertIn("Second",result.units[-1].content.text)
        self.assertEqual(result.units[0].status,"failed")
        self.assertEqual(len(result.pages),2)

    def test_stable_repeat_versions_and_json(self):
        doc=fitz.open()
        doc.new_page().insert_text((40,40),"Stable")
        first=self.save_parse(doc)
        second=PDFParser(self.settings).parse(self.path)
        self.assertEqual(first.model_dump_json(),second.model_dump_json())
        third=PDFParser(self.settings).parse(self.path,resource_version=2)
        self.assertNotEqual(first.units[0].unit_id,third.units[0].unit_id)
        self.assertEqual(ParsedResource.model_validate_json(first.model_dump_json()),first)

    def test_invalid_and_encrypted_pdf(self):
        self.path.write_text("invalid")
        with self.assertRaises(ParseError):
            PDFParser(self.settings).parse(self.path)
        doc=fitz.open()
        doc.new_page()
        doc.save(self.path,encryption=fitz.PDF_ENCRYPT_AES_256,owner_pw="owner",user_pw="secret")
        doc.close()
        with self.assertRaises(ParseError):
            PDFParser(self.settings).parse(self.path)

    def test_render_limit_is_explicit(self):
        self.settings=self.settings.model_copy(update={"ocr_max_pixels":3072})
        doc=fitz.open()
        page=doc.new_page()
        page.insert_image(page.rect,stream=raster())
        client=FakeOCR()
        result=self.save_parse(doc,client)
        self.assertEqual(result.status,"partial")
        self.assertTrue(any(i.code=="pdf_render_limit" for i in result.issues))
        self.assertEqual(client.calls,[])

    def test_chinese_native_text_and_question_section_context(self):
        doc=fitz.open()
        page=doc.new_page()
        page.insert_text((30,40),"教学过程",fontname="china-s",fontsize=20)
        page.insert_text((30,80),"1. 蒸发发生在液体的什么位置？",fontname="china-s",fontsize=11)
        page.insert_text((30,110),"答案：液体表面",fontname="china-s",fontsize=11)
        result=self.save_parse(doc)
        question=next(u for u in result.units if u.unit_type=="question")
        self.assertIn("蒸发",question.content.text)
        self.assertEqual(question.location.heading_path,["教学过程"])
        self.assertEqual(question.blocks[-1].semantic_role,"answer")

    def test_overlaid_native_and_ocr_text_deduplicated_in_pipeline(self):
        doc=fitz.open()
        page=doc.new_page(width=400,height=300)
        page.insert_image(fitz.Rect(20,20,300,100),stream=raster(),keep_proportion=False)
        page.insert_text((40,60),"Overlay",fontsize=11)
        raw=next(b for b in page.get_text("dict")["blocks"] if b["type"]==0)
        target=raw["lines"][0]["bbox"]
        class OverlayOCR(FakeOCR):
            def recognize(self,image_path,*,image_id,task="text_location"):
                result=super().recognize(image_path,image_id=image_id,task=task)
                w,h=self.calls[-1][:2]
                box=BoundingBox(x0=(target[0]-20)*2,y0=(target[1]-20)*2,
                    x1=(target[2]-20)*2,y1=(target[3]-20)*2,space="pixel",canvas_width=w,canvas_height=h)
                result.blocks[0].location.bounding_boxes=[box]
                return result
        result=self.save_parse(doc,OverlayOCR("Overlay"))
        self.assertEqual(result.units[0].content.text.count("Overlay"),1)


if __name__=="__main__":
    unittest.main()
