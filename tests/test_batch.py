"""Stage-six dispatch, batch isolation, outputs and OCR usage audit."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from docx import Document
from PIL import Image
from pptx import Presentation
import pymupdf
from planrag.config import Settings
from planrag.parse_cli import run_batch
from planrag.parsers.dispatch import parse_resource
from planrag.parsers.base import UnsupportedFormatError
from planrag.services.ocr_audit import AuditedOCRClient
from planrag.services.ocr_client import OCRResult


class BatchAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.settings=Settings(data_dir=self.root/"artifacts")

    def test_four_formats_same_stem_have_independent_outputs(self):
        doc=Document()
        doc.add_paragraph("Teaching text")
        doc.save(self.root/"lesson.docx")
        pdf=pymupdf.open()
        pdf.new_page().insert_text((30,40),"Native PDF")
        pdf.save(self.root/"lesson.pdf")
        pdf.close()
        Image.new("RGB",(80,80)).save(self.root/"lesson.png")
        prs=Presentation()
        prs.slides.add_slide(prs.slide_layouts[6])
        prs.save(self.root/"lesson.pptx")
        paths=[self.root/("lesson"+ext) for ext in (".docx",".pdf",".png",".pptx")]
        result=run_batch(paths,self.root/"results",settings=self.settings,native_only=True)
        self.assertTrue(all(r["status"]=="success" for r in result["resources"]))
        self.assertEqual(len({r["result"] for r in result["resources"]}),4)
        self.assertEqual(result["ocr_calls"],[])
        for row in result["resources"]:
            self.assertTrue(Path(row["readable"]).exists())
        self.assertEqual(json.loads((self.root/"results/manifest.json").read_text()),result)

    def test_bad_input_does_not_abort_next_resource(self):
        bad=self.root/"bad.docx"
        bad.write_text("invalid")
        image=self.root/"good.png"
        Image.new("RGB",(80,80)).save(image)
        result=run_batch([bad,image],self.root/"results",settings=self.settings,native_only=True)
        self.assertEqual([r["status"] for r in result["resources"]],["failed","success"])
        self.assertIn("error_type",result["resources"][0])

    def test_same_basename_in_different_directories_does_not_overwrite(self):
        paths=[]
        for name in ("a","b"):
            folder=self.root/name
            folder.mkdir()
            path=folder/"lesson.png"
            Image.new("RGB",(80,80)).save(path)
            paths.append(path)
        result=run_batch(paths,self.root/"results",settings=self.settings,native_only=True)
        self.assertEqual(len({r["result"] for r in result["resources"]}),2)

    def test_unsupported_extension_has_no_silent_fallback(self):
        with self.assertRaises(UnsupportedFormatError):
            parse_resource(self.root/"legacy.ppt",settings=self.settings)

    def test_audit_extracts_usage_from_cache_wrapper(self):
        artifact=self.root/"cache.json"
        artifact.write_text(json.dumps({"signature":{},"response":{"usage":{"input_tokens":12,"output_tokens":8}}}))
        class Client:
            def recognize(self,*args,**kwargs):
                return OCRResult(model="test",task="text_location",status="success",cache_hit=True,raw_response_ref=str(artifact))
        client=AuditedOCRClient(Client())
        client.recognize(self.root/"image.png",image_id="a")
        self.assertEqual(client.calls[0]["usage"]["input_tokens"],12)
        self.assertTrue(client.calls[0]["cache_hit"])

    def test_raw_exception_not_exposed_in_manifest(self):
        with patch("planrag.parse_cli.parse_resource",side_effect=RuntimeError("secret must not appear")):
            result=run_batch([self.root/"x.png"],self.root/"results",settings=self.settings)
        self.assertNotIn("secret must not appear",json.dumps(result))


if __name__=="__main__":
    unittest.main()
