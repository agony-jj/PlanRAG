"""DashScope native multimodal HTTP API, with content-addressed response cache."""
import base64
import json
import time
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import httpx
from lxml import etree, html
from PIL import Image, UnidentifiedImageError

from planrag.config import MissingAPIKeyError, Settings
from planrag.schemas.parsing import Content, ImageLocation, ParsedBlock, ParseIssue, Provenance, TableCell, TextFragment
from .geometry import rotated_box
from .ocr_client import OCRResult, OCRTask

TASKS = {"text":"text_recognition", "text_location":"advanced_recognition",
         "table":"table_parsing", "formula":"formula_recognition"}
ADAPTER_VERSION = "dashscope-ocr-1"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as f:
            temp = Path(f.name)
            json.dump(value, f, ensure_ascii=False, allow_nan=False)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


class DashScopeOCRClient:
    def __init__(self, settings=None, *, transport=None, sleep=time.sleep):
        self.settings = settings or Settings()
        self.transport, self.sleep = transport, sleep

    def recognize(self, image_path: Path, *, image_id: str, task: OCRTask = "text_location") -> OCRResult:
        if task not in TASKS:
            raise ValueError("Unsupported OCR task")
        def failure(code, message, retryable=False, raw=None):
            return OCRResult(model=self.settings.ocr_model, task=task, status="failed", raw_response_ref=raw,
                issues=[ParseIssue(code=code, message=message, stage="ocr", retryable=retryable,
                                   location=ImageLocation(image_id=image_id))])
        try:
            if Path(image_path).stat().st_size > self.settings.ocr_max_bytes:
                return failure("ocr_image_limit", "图片文件超过上传限制。")
            with Image.open(image_path) as image:
                image.load()
                width, height = image.size
                if width*height > self.settings.ocr_max_pixels:
                    return failure("ocr_image_limit", "图片像素超过当前 OCR 配置限制，请先裁切。")
                buffer = BytesIO()
                # Strip EXIF to keep the exact pixel coordinate system of this input.
                normalized = image.convert("RGB")
                normalized.info.clear()
                normalized.save(buffer, "PNG")
            blob = buffer.getvalue()
            if len(blob) > self.settings.ocr_max_bytes:
                return failure("ocr_image_limit", "标准化图片超过上传限制。")
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
            return failure("ocr_image_invalid", "无法读取 OCR 图片。")
        endpoint = self.settings.dashscope_base_url
        parts = urlsplit(endpoint or "")
        if (parts.scheme != "https" or not parts.hostname or parts.username or parts.password
                or parts.query or parts.fragment or not parts.path.rstrip("/").endswith("/api/v1")):
            return failure("ocr_endpoint_missing", "请配置以 /api/v1 结尾的 HTTPS 百炼原生 API 地址。")
        parameters = {"ocr_options":{"task":TASKS[task]}}
        signature = {"image_sha256":sha256(blob).hexdigest(), "model":self.settings.ocr_model,
            "task":task, "endpoint":endpoint, "parameters":parameters, "adapter":ADAPTER_VERSION,
            "min_pixels":3072, "max_pixels":self.settings.ocr_max_pixels, "enable_rotate":False}
        key = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        cache = self.settings.data_dir / "ocr-cache" / (key + ".json")
        if self.settings.ocr_cache_enabled and cache.exists():
            try:
                saved = json.loads(cache.read_text(encoding="utf-8"))
                if saved["signature"] != signature:
                    raise ValueError("Cache signature mismatch")
                result = self.decode(saved["response"], image_id, task, width, height, str(cache.resolve()))
                if result.status == "success":
                    result.cache_hit = True
                    return result
            except (OSError, ValueError, KeyError, TypeError, IndexError, etree.LxmlError):
                pass  # Re-fetch corrupted or incompatible cache; never cache failures.
        try:
            api_key = self.settings.require_api_key("dashscope").get_secret_value()
        except MissingAPIKeyError:
            return failure("ocr_key_missing", "请在当前终端设置 DASHSCOPE_API_KEY。")
        payload = {"model":self.settings.ocr_model, "input":{"messages":[{"role":"user", "content":[{
            "image":"data:image/png;base64,"+base64.b64encode(blob).decode(), "min_pixels":3072,
            "max_pixels":self.settings.ocr_max_pixels, "enable_rotate":False}]}]}, "parameters":parameters}
        response = None
        with httpx.Client(transport=self.transport, timeout=self.settings.request_timeout_seconds,
                          follow_redirects=False) as client:
            for attempt in range(self.settings.max_retries+1):
                try:
                    response = client.post(endpoint.rstrip("/")+"/services/aigc/multimodal-generation/generation",
                        headers={"Authorization":"Bearer "+api_key}, json=payload)
                    retry = response.status_code in (408, 429) or response.status_code >= 500
                    if retry and attempt < self.settings.max_retries:
                        self.sleep(min(2**attempt, 4))
                        continue
                    if not response.is_success:
                        return failure("ocr_http_error", f"OCR 服务 HTTP 状态 {response.status_code}。", retry)
                    break
                except httpx.TransportError:
                    if attempt < self.settings.max_retries:
                        self.sleep(min(2**attempt, 4))
                        continue
                    return failure("ocr_transport_error", "OCR 网络连接失败或超时。", True)
        raw_ref = None
        try:
            data = response.json()
            raw = self.settings.data_dir / "ocr-responses" / (key + ".json")
            # Only successful HTTP response JSON, never request headers, payload or errors.
            write_json(raw, data)
            raw_ref = str(raw.resolve())
            result = self.decode(data, image_id, task, width, height, str(raw.resolve()))
            if result.status == "success" and self.settings.ocr_cache_enabled:
                try:
                    write_json(cache, {"signature":signature, "response":data})
                except OSError:
                    result.status = "partial"
                    result.issues.append(ParseIssue(code="ocr_cache_write", message="识别已完成，但缓存保存失败。", stage="ocr"))
            return result
        except OSError:
            return failure("ocr_storage_error", "OCR 响应存储失败，请检查数据目录。")
        except (ValueError, KeyError, TypeError, IndexError, etree.LxmlError):
            return failure("ocr_response_invalid", "OCR 响应结构不完整或无法解析。", raw=raw_ref)

    def decode(self, data, image_id, task, width, height, raw):
        choice = data["output"]["choices"][0]
        if not isinstance(choice, dict):
            raise ValueError("Invalid choice")
        if choice.get("finish_reason") != "stop":
            raise ValueError("Incomplete OCR response")
        items = choice["message"]["content"]
        if not isinstance(items, list) or not items:
            raise ValueError("Missing OCR content")
        blocks, issues = [], []
        def content(text, loc):
            return Content(text=text, fragments=[TextFragment(text=text, location=loc,
                provenance=Provenance(method="ocr", engine="dashscope", model=self.settings.ocr_model,
                model_version=data.get("model"), task=TASKS[task], raw_response_ref=raw))] if text else [])
        def block(text, kind, boxes=()):
            loc = ImageLocation(image_id=image_id, bounding_boxes=list(boxes))
            bid = "block_"+sha256(f"{image_id}:{task}:{len(blocks)}".encode()).hexdigest()
            b = ParsedBlock(block_id=bid, order=len(blocks), kind=kind, location=loc,
                            content=content(text, loc), status="success")
            blocks.append(b)
            return b
        if task == "text_location":
            found = False
            for item in items:
                if "ocr_result" not in item:
                    continue
                words = item["ocr_result"]["words_info"]
                if not isinstance(words, list):
                    raise ValueError("Invalid words_info")
                found = True
                for word in words:
                    if not isinstance(word, dict) or not isinstance(word.get("text"), str):
                        raise ValueError("Invalid OCR text")
                    try:
                        box = rotated_box(word["rotate_rect"], width, height)
                    except (ValueError, TypeError, KeyError):
                        issues.append(ParseIssue(code="ocr_geometry_invalid", message="部分文字坐标无效，已保留文字。", stage="ocr"))
                        box = None
                    b = block(word["text"], "paragraph", [box] if box else [])
                    confidence = word.get("confidence")
                    if confidence is not None and b.content.fragments:
                        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
                            raise ValueError("Invalid confidence")
                        b.content.fragments[0].provenance.confidence = confidence
            if not found:
                raise ValueError("Missing positional OCR result")
        else:
            text_items = [item["text"] for item in items if "text" in item]
            if not text_items or not all(isinstance(t, str) for t in text_items):
                raise ValueError("Missing text output")
            text = "\n".join(text_items).strip()
            if text.startswith("```"):
                lines = text.splitlines()
                if len(lines) >= 2 and lines[-1].strip() == "```":
                    text = "\n".join(lines[1:-1])
            if task == "table" and text:
                root = html.fragment_fromstring(text, create_parent="div")
                tables = root.xpath(".//table")
                if not tables:
                    raise ValueError("Missing HTML table")
                for table in tables:
                    b = block(html.tostring(table, encoding="unicode"), "table")
                    occupied = set()
                    for ri, row in enumerate(table.xpath("./tr|./thead/tr|./tbody/tr|./tfoot/tr")):
                        col = 0
                        for cell in row.xpath("./td|./th"):
                            while (ri,col) in occupied:
                                col += 1
                            rs, cs = int(cell.get("rowspan", "1")), int(cell.get("colspan", "1"))
                            if not 1 <= rs <= 1000 or not 1 <= cs <= 1000:
                                raise ValueError("Invalid table span")
                            occupied.update((r,c) for r in range(ri,ri+rs) for c in range(col,col+cs))
                            b.cells.append(TableCell(row_index=ri, column_index=col, row_span=rs, column_span=cs,
                                is_header=cell.tag == "th", content=content(cell.text_content(), b.location), location=b.location))
                            col += cs
            elif text:
                block(text, "formula" if task == "formula" else "paragraph")
        return OCRResult(model=self.settings.ocr_model, task=task, status="partial" if issues else "success",
                         blocks=blocks, issues=issues, raw_response_ref=raw)
