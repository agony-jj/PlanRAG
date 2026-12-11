"""Upload local teaching resources and resume previous upload tasks."""
import argparse
from contextlib import redirect_stdout
import json
import sys
from pathlib import Path

from planrag.services.upload_batch import upload_many
from planrag.services.upload_resume import resume_upload
from planrag.services.upload_run import UploadRecordingError
from planrag.cli_defaults import DEFAULT_DATABASE, DEFAULT_UPLOADS


def main(argv=None, *, service_options=None):
    parser = argparse.ArgumentParser(prog='python -m planrag')
    commands = parser.add_subparsers(dest='command', required=True)
    upload = commands.add_parser('upload', help='Parse, annotate, embed and store resources')
    upload.add_argument('inputs', nargs='*', type=Path)
    upload.add_argument('--db', type=Path)
    upload.add_argument('--output-root', type=Path)
    upload.add_argument('--recursive', action='store_true')
    upload.add_argument('--resume', type=Path, help='Previous run directory; original writer must have stopped')
    upload.add_argument('--native-only', action='store_true', help='Disable OCR/slide rendering; annotation/embedding still use APIs')
    upload.add_argument('--no-cache', action='store_true', help='Bypass upload artifact cache, keeping DB vector validation')
    upload.add_argument('--quiet', action='store_true', help='Only print final JSON, without stderr progress')
    args = parser.parse_args(argv)
    if args.resume:
        if args.inputs or args.db or args.output_root or args.recursive:
            parser.error('--resume cannot be combined with inputs, --db, --output-root or --recursive')
    elif not args.inputs:
        parser.error('upload requires input files/directories')
    options = dict(service_options or {})
    options.update(native_only=args.native_only, use_cache=not args.no_cache)
    if not args.quiet:
        options['progress'] = lambda event: print(json.dumps(event, ensure_ascii=True), file=sys.stderr, flush=True)
    try:
        # Keep third-party parser notices out of machine-readable stdout.
        with redirect_stdout(sys.stderr):
            if args.resume:
                run = resume_upload(args.resume, **options)
                output_root = args.resume.resolve().parent
            else:
                output_root = (args.output_root or DEFAULT_UPLOADS).resolve()
                run = upload_many(args.inputs, database_path=args.db or DEFAULT_DATABASE, output_root=output_root,
                                  recursive=args.recursive, **options)
        directory = output_root / run.run_id
        failed = []
        for resource in run.resources:
            for stage in resource.stages:
                if stage.status == 'failed':
                    failed.append(dict(input_id=resource.input_id, stage=stage.name,
                                       error_code=stage.error_code, message=stage.error_message))
        result = dict(status=run.status, run_id=run.run_id, run_directory=str(directory),
                      database_path=run.database_path, summary=run.summary, failures=failed,
                      log=str(directory / 'execution.log'), manifest=str(directory / 'run.json'))
        code = 0 if run.status == 'success' else 2
    except KeyboardInterrupt:
        result, code = dict(status='interrupted', error_code='interrupted',
                            message='执行已中断；检查输出目录中的 run.json，再使用 --resume。'), 130
    except Exception as exc:
        # No raw exception text or server response is printed.
        error = ('recording_failed' if isinstance(exc, UploadRecordingError) else
                 'invalid_input' if isinstance(exc, (ValueError, FileNotFoundError)) else 'execution_failed')
        result, code = dict(status='failed', error_code=error,
                            message='执行未完成；检查输入、权限及任务日志。'), 1
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
