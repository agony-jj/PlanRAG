"""Non-secret OCR call metadata; usage is read only from returned artifacts."""
import json
import time
from pathlib import Path


class AuditedOCRClient:
    def __init__(self,delegate,*,progress=None):
        self.delegate,self.progress=delegate,progress
        self.calls=[]

    def recognize(self,image_path,*,image_id,task="text_location"):
        started=time.perf_counter()
        result=self.delegate.recognize(image_path,image_id=image_id,task=task)
        usage=None
        if result.raw_response_ref:
            try:
                raw=json.loads(Path(result.raw_response_ref).read_text(encoding="utf-8"))
                usage=raw.get("response",raw).get("usage")
            except (OSError,ValueError,AttributeError):
                pass
        record={"image_id":image_id,"task":task,"model":result.model,"status":result.status,
            "cache_hit":result.cache_hit,"seconds":round(time.perf_counter()-started,3),
            "usage":usage,"raw_response_ref":result.raw_response_ref,"issues":[i.code for i in result.issues]}
        self.calls.append(record)
        if self.progress is not None:
            self.progress(record)
        return result
