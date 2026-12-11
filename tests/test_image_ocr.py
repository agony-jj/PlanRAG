"""Stage-three offline acceptance against provider-shaped HTTP responses."""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import httpx
from PIL import Image
from planrag.config import Settings
from planrag.parsers import ImageParser, ParseError
from planrag.schemas.parsing import ParsedResource
from planrag.services.dashscope_ocr import DashScopeOCRClient
from planrag.services.geometry import exif_to_original, map_box, rotated_box


def response(words=None, text=None, finish="stop"):
    content = {"text": text} if text is not None else {"ocr_result":{"words_info":words if words is not None else [
        {"text":"蒸发", "rotate_rect":[50,30,40,10,0]}]}}
    return {"model":"qwen-vl-ocr-test", "output":{"choices":[{"finish_reason":finish,
        "message":{"content":[content]}}]}}


class OCRAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.image = self.folder / "image.png"
        Image.new("RGB", (200,100), "white").save(self.image)
        self.settings = Settings(data_dir=self.folder / "data", dashscope_base_url="https://ocr.test/api/v1")
        self.env = patch.dict(os.environ, {"DASHSCOPE_API_KEY":"fake-test-key"}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.requests = []

    def client(self, data=None, status=200):
        def handler(req):
            self.requests.append(req)
            return httpx.Response(status, json=data if data is not None else response())
        return DashScopeOCRClient(self.settings, transport=httpx.MockTransport(handler), sleep=lambda _: None)

    def test_native_payload_authorization_and_location(self):
        result = self.client().recognize(self.image, image_id="a")
        req = self.requests[0]
        body = json.loads(req.content)
        self.assertEqual(req.headers["Authorization"], "Bearer fake-test-key")
        self.assertTrue(str(req.url).endswith("/api/v1/services/aigc/multimodal-generation/generation"))
        self.assertEqual(body["parameters"]["ocr_options"]["task"], "advanced_recognition")
        self.assertTrue(body["input"]["messages"][0]["content"][0]["image"].startswith("data:image/png;base64,"))
        self.assertFalse(body["input"]["messages"][0]["content"][0]["enable_rotate"])
        box = result.blocks[0].location.bounding_boxes[0]
        self.assertEqual((box.x0,box.y0,box.x1,box.y1), (30,25,70,35))
        self.assertIsNone(result.blocks[0].content.fragments[0].provenance.confidence)

    def test_raw_response_and_cache_do_not_contain_credentials_or_upload(self):
        result = self.client().recognize(self.image, image_id="a")
        self.assertEqual(json.loads(Path(result.raw_response_ref).read_text(encoding="utf-8")), response())
        for path in self.settings.data_dir.rglob("*.json"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("fake-test-key", text)
            self.assertNotIn("data:image", text)
            self.assertNotIn("Authorization", text)

    def test_cache_rebinds_ids_without_key_or_http(self):
        client = self.client()
        first = client.recognize(self.image, image_id="first")
        os.environ.pop("DASHSCOPE_API_KEY")
        second = client.recognize(self.image, image_id="second")
        self.assertTrue(second.cache_hit)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(second.blocks[0].location.image_id, "second")
        self.assertNotEqual(first.blocks[0].block_id, second.blocks[0].block_id)

    def test_cache_separates_model_task_endpoint_and_image(self):
        self.client().recognize(self.image, image_id="a")
        for change in ({"ocr_model":"other"}, {"dashscope_base_url":"https://other.test/api/v1"}):
            client = self.client()
            client.settings = self.settings.model_copy(update=change)
            self.assertFalse(client.recognize(self.image, image_id="a").cache_hit)
        self.client(response(text="正文")).recognize(self.image, image_id="a", task="text")
        Image.new("RGB", (200,100), "black").save(self.image)
        self.assertFalse(self.client().recognize(self.image, image_id="a").cache_hit)
        self.assertEqual(len(self.requests), 5)

    def test_cache_corruption_refetches(self):
        client = self.client()
        client.recognize(self.image, image_id="a")
        next((self.settings.data_dir / "ocr-cache").glob("*.json")).write_text("broken")
        self.assertFalse(client.recognize(self.image, image_id="a").cache_hit)
        self.assertEqual(len(self.requests), 2)

    def test_timeout_retry_budget_and_no_exception_secret(self):
        calls = []
        def handler(req):
            calls.append(req)
            raise httpx.ReadTimeout("fake-test-key must never be logged")
        client = DashScopeOCRClient(self.settings, transport=httpx.MockTransport(handler), sleep=lambda _:None)
        result = client.recognize(self.image, image_id="a")
        self.assertEqual(len(calls), 2)
        self.assertEqual(result.status, "failed")
        self.assertTrue(result.issues[0].retryable)
        self.assertNotIn("fake-test-key", result.model_dump_json())

    def test_429_and_503_retry_then_succeed(self):
        for status in (429,503):
            with self.subTest(status=status):
                settings = self.settings.model_copy(update={"ocr_cache_enabled":False})
                calls = []
                def handler(req):
                    calls.append(req)
                    return httpx.Response(status if len(calls) == 1 else 200, json=response())
                result = DashScopeOCRClient(settings, transport=httpx.MockTransport(handler), sleep=lambda _:None).recognize(self.image,image_id="a")
                self.assertEqual(result.status,"success")
                self.assertEqual(len(calls),2)

    def test_401_does_not_retry_or_save_error_body(self):
        result = self.client({"message":"fake-test-key"},401).recognize(self.image,image_id="a")
        self.assertEqual(len(self.requests),1)
        self.assertFalse(result.issues[0].retryable)
        self.assertNotIn("fake-test-key",result.model_dump_json())
        self.assertFalse(list(self.settings.data_dir.rglob("*.json")))

    def test_missing_key_and_endpoint_are_structured_failures(self):
        os.environ.pop("DASHSCOPE_API_KEY")
        client = self.client()
        self.assertEqual(client.recognize(self.image,image_id="a").issues[0].code,"ocr_key_missing")
        client.settings = self.settings.model_copy(update={"dashscope_base_url":None})
        self.assertEqual(client.recognize(self.image,image_id="a").issues[0].code,"ocr_endpoint_missing")
        self.assertEqual(len(self.requests),0)

    def test_malformed_and_truncated_responses_are_not_cached(self):
        for data in ({}, response(text="coordinates are absent"), response(finish="length")):
            result = self.client(data).recognize(self.image,image_id="a")
            self.assertEqual(result.status,"failed")
        self.assertFalse(list((self.settings.data_dir / "ocr-cache").glob("*.json")))

    def test_invalid_box_keeps_text_and_marks_partial(self):
        result = self.client(response(words=[{"text":"保留", "rotate_rect":[-100,-100,10,10,0]}])).recognize(self.image,image_id="a")
        self.assertEqual(result.status,"partial")
        self.assertEqual(result.blocks[0].content.text,"保留")
        self.assertEqual(result.blocks[0].location.bounding_boxes,[])

    def test_confidence_preserved_only_when_supplied(self):
        result = self.client(response(words=[{"text":"蒸发","rotate_rect":[50,30,10,10,0],"confidence":0.8}])).recognize(self.image,image_id="a")
        self.assertEqual(result.blocks[0].content.fragments[0].provenance.confidence,0.8)

    def test_table_html_to_merged_cells(self):
        data = response(text='<table><tr><th colspan="2">教学活动</th></tr><tr><td rowspan="2">教师</td><td>学生</td></tr><tr><td>讨论</td></tr></table>')
        result = self.client(data).recognize(self.image,image_id="a",task="table")
        cells = result.blocks[0].cells
        self.assertEqual(cells[0].column_span,2)
        self.assertTrue(cells[0].is_header)
        self.assertEqual(cells[1].row_span,2)
        self.assertEqual((cells[-1].row_index,cells[-1].column_index),(2,1))
        self.assertEqual(result.blocks[0].location.bounding_boxes,[])

    def test_formula_and_plain_text_tasks(self):
        client = self.client(response(text="$$E=mc^2$$"))
        result = client.recognize(self.image,image_id="a",task="formula")
        self.assertEqual(result.blocks[0].kind,"formula")
        self.assertEqual(result.blocks[0].content.text,"$$E=mc^2$$")
        result = self.client(response(text="正文")).recognize(self.image,image_id="a",task="text")
        self.assertEqual(result.blocks[0].content.text,"正文")
        self.assertEqual(json.loads(self.requests[-1].content)["parameters"]["ocr_options"]["task"],"text_recognition")

    def test_image_limits_and_invalid_input(self):
        client = self.client()
        client.settings = self.settings.model_copy(update={"ocr_max_bytes":1})
        self.assertEqual(client.recognize(self.image,image_id="a").issues[0].code,"ocr_image_limit")
        self.image.write_text("not an image")
        self.assertEqual(self.client().recognize(self.image,image_id="a").issues[0].code,"ocr_image_invalid")

    def test_rotated_and_affine_geometry(self):
        box = rotated_box([50,30,40,10,90],200,100)
        self.assertAlmostEqual(box.x0,45)
        self.assertAlmostEqual(box.y0,10)
        mapped = map_box(box,(2,0,0,2,10,5),500,300,space="point")
        self.assertAlmostEqual(mapped.x0,100)
        self.assertAlmostEqual(mapped.y0,25)
        self.assertEqual(mapped.space,"point")

    def test_image_parser_full_pipeline_and_json(self):
        result = ImageParser(self.settings,self.client()).parse(self.image)
        self.assertEqual(result.status,"success")
        self.assertEqual(result.units[0].content.text,"蒸发")
        self.assertEqual(len(result.assets),1)
        self.assertEqual(result.assets[0].path.read_bytes(),self.image.read_bytes())
        self.assertIsNone(result.units[0].metadata.grade)
        self.assertEqual(ParsedResource.model_validate_json(result.model_dump_json()),result)

    def test_missing_ocr_config_retains_image(self):
        settings = self.settings.model_copy(update={"dashscope_base_url":None})
        result = ImageParser(settings).parse(self.image)
        self.assertEqual(result.status,"partial")
        self.assertTrue(result.assets[0].path.exists())
        self.assertEqual(result.stages[0].status,"success")
        self.assertEqual(result.stages[1].status,"failed")

    def test_empty_success_and_explicit_no_ocr(self):
        result = ImageParser(self.settings,self.client(response(words=[]))).parse(self.image)
        self.assertEqual(result.status,"success")
        self.assertEqual(result.units[0].content.text,"")
        result = ImageParser(self.settings,tasks=()).parse(self.image)
        self.assertEqual(result.status,"success")
        self.assertEqual(result.stages[1].status,"skipped")

    def test_exif_orientation_is_mapped_back_to_original(self):
        image = self.folder / "oriented.jpg"
        exif = Image.Exif()
        exif[274]=6
        Image.new("RGB",(200,100),"white").save(image,exif=exif)
        result = ImageParser(self.settings,self.client(response(words=[{"text":"字","rotate_rect":[20,40,10,20,0]}]))).parse(image)
        box = result.units[0].blocks[0].location.bounding_boxes[0]
        self.assertEqual((box.x0,box.y0,box.x1,box.y1),(30,75,50,85))
        self.assertEqual((box.canvas_width,box.canvas_height),(200,100))

    def test_parser_rejects_corrupted_images(self):
        self.image.write_bytes(b"invalid")
        with self.assertRaises(ParseError):
            ImageParser(self.settings).parse(self.image)

    def test_cache_disabled_makes_a_new_request(self):
        client = self.client()
        client.settings = self.settings.model_copy(update={"ocr_cache_enabled":False})
        for _ in range(2):
            self.assertFalse(client.recognize(self.image,image_id="a").cache_hit)
        self.assertEqual(len(self.requests),2)

    def test_multiple_tasks_keep_representations_without_duplicate_body(self):
        def handler(req):
            task = json.loads(req.content)["parameters"]["ocr_options"]["task"]
            return httpx.Response(200,json=response() if task == "advanced_recognition" else response(text="蒸发"))
        client = DashScopeOCRClient(self.settings,transport=httpx.MockTransport(handler))
        result = ImageParser(self.settings,client,tasks=("text_location","text")).parse(self.image)
        self.assertEqual(result.units[0].content.text,"蒸发")
        self.assertEqual(len(result.units[0].blocks),2)
        self.assertNotEqual(result.units[0].blocks[0].block_id,result.units[0].blocks[1].block_id)

    def test_invalid_word_schema_is_a_structured_failure(self):
        result = self.client(response(words=["not a word object"])).recognize(self.image,image_id="a")
        self.assertEqual(result.status,"failed")
        self.assertTrue(Path(result.raw_response_ref).exists())

    def test_response_storage_failure_is_structured(self):
        with patch("planrag.services.dashscope_ocr.write_json",side_effect=OSError("disk error")):
            result = self.client().recognize(self.image,image_id="a")
        self.assertEqual(result.issues[0].code,"ocr_storage_error")

    def test_cache_write_failure_keeps_successful_recognition(self):
        from planrag.services.dashscope_ocr import write_json
        def storage(path,value):
            if path.parent.name == "ocr-cache":
                raise OSError("cache unavailable")
            write_json(path,value)
        with patch("planrag.services.dashscope_ocr.write_json",side_effect=storage):
            result = self.client().recognize(self.image,image_id="a")
        self.assertEqual(result.status,"partial")
        self.assertEqual(result.blocks[0].content.text,"蒸发")

    def test_all_exif_orientations_fit_original_frame(self):
        for orientation in range(1,9):
            w,h = (100,200) if orientation >= 5 else (200,100)
            box = rotated_box([w/2,h/2,w,h,0],w,h)
            mapped = map_box(box,exif_to_original(orientation,200,100),200,100)
            self.assertEqual((mapped.x0,mapped.y0,mapped.x1,mapped.y1),(0,0,200,100))

    def test_docx_optional_ocr_preserves_original_and_image_provenance(self):
        from docx import Document
        from planrag.parsers import DOCXParser
        doc = Document()
        doc.add_paragraph("原生内容")
        doc.add_picture(str(self.image))
        path = self.folder / "lesson.docx"
        doc.save(path)
        result = DOCXParser(self.settings,self.client()).parse(path,include_ocr=True)
        self.assertEqual(result.status,"success")
        self.assertIn("原生内容",result.units[0].content.text)
        self.assertIn("蒸发",result.units[0].content.text)
        fragments = [f for f in result.units[0].content.fragments if f.provenance.method == "ocr"]
        self.assertEqual(fragments[0].location.image_id,result.assets[0].asset_id)
        self.assertEqual(ParsedResource.model_validate_json(result.model_dump_json()),result)

    def test_docx_ocr_failure_does_not_discard_native_text(self):
        from docx import Document
        from planrag.parsers import DOCXParser
        doc = Document()
        doc.add_paragraph("保留正文")
        doc.add_picture(str(self.image))
        path = self.folder / "lesson.docx"
        doc.save(path)
        result = DOCXParser(self.settings,self.client(status=401)).parse(path,include_ocr=True)
        self.assertEqual(result.status,"partial")
        self.assertEqual(result.units[0].content.text,"保留正文")


if __name__ == "__main__":
    unittest.main()
