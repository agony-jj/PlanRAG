"""Batch resource extraction; each input has independent result and error status."""
import argparse
import json
import time
from pathlib import Path

from planrag.config import Settings
from planrag.parsers.dispatch import parse_resource
from planrag.services.dashscope_ocr import DashScopeOCRClient,write_json
from planrag.services.ocr_audit import AuditedOCRClient


def run_batch(paths,output_dir,*,settings=None,native_only=False,ocr_client=None,progress=None):
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    settings=settings or Settings()
    audit=AuditedOCRClient(ocr_client if ocr_client is not None else DashScopeOCRClient(settings),progress=progress)
    manifest={"native_only":native_only,"resources":[],"ocr_calls":[]}
    names=set()
    for path in paths:
        path=Path(path).resolve()
        started=time.perf_counter()
        begin=len(audit.calls)
        # Full filename prevents DOCX/PDF/PNG/PPTX with identical stems overwriting.
        name=path.name
        if name in names:
            from hashlib import sha256
            name=sha256(str(path).encode()).hexdigest()[:12]+"-"+name
        names.add(name)
        row={"source":str(path),"status":"failed"}
        try:
            result=parse_resource(path,settings=settings,ocr_client=audit,native_only=native_only)
            target=output_dir/(name+".json")
            write_json(target,result.model_dump(mode="json"))
            lines=[]
            for unit in result.units:
                lines.extend([f"UNIT {unit.order} {unit.unit_id} [{unit.status}]",
                    json.dumps(unit.location.model_dump(mode="json"),ensure_ascii=False),unit.content.text,
                    "CONTEXT: "+unit.content.context,""])
            readable=output_dir/(name+".txt")
            readable.write_text("\n".join(lines),encoding="utf-8")
            row.update(status=result.status,result=str(target.resolve()),readable=str(readable.resolve()),
                units=len(result.units),blocks=sum(len(u.blocks) for u in result.units),assets=len(result.assets),
                text_chars=sum(len(u.content.text) for u in result.units),
                issues=[i.model_dump(mode="json") for i in result.issues],
                page_types=[p.page_type for p in result.pages])
        except Exception as exc:
            # Batch isolation: never expose raw exception messages containing service details.
            row["error_type"]=type(exc).__name__
        row["seconds"]=round(time.perf_counter()-started,3)
        row["ocr_call_start"],row["ocr_call_end"]=begin,len(audit.calls)
        manifest["resources"].append(row)
        manifest["ocr_calls"]=audit.calls
        write_json(output_dir/"manifest.json",manifest)
        if progress:
            progress({"source":path.name,"status":row["status"],"units":row.get("units",0)})
    return manifest


def main():
    cli=argparse.ArgumentParser(description="Batch parse DOCX/PDF/PPTX/PNG/JPEG")
    cli.add_argument("inputs",nargs="+",type=Path)
    cli.add_argument("--output-dir",type=Path,required=True)
    cli.add_argument("--native-only",action="store_true")
    cli.add_argument("--ocr-endpoint",help="Native /api/v1 base URL, not an API key")
    args=cli.parse_args()
    kwargs={"data_dir":args.output_dir/"artifacts"}
    if args.ocr_endpoint:
        kwargs["dashscope_base_url"]=args.ocr_endpoint
    def progress(row):
        print(json.dumps(row,ensure_ascii=True),flush=True)
    result=run_batch(args.inputs,args.output_dir,settings=Settings(**kwargs),native_only=args.native_only,progress=progress)
    return 0 if all(r["status"]=="success" for r in result["resources"]) else 2


if __name__=="__main__":
    raise SystemExit(main())
