"""Injectable slide renderer; LibreOffice isolated profiles and temporary outputs."""
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import pymupdf

from planrag.config import Settings


class RenderError(RuntimeError):
    pass


class SlideRenderer(Protocol):
    def render(self,source:Path,output_dir:Path,slide_count:int)->list[Path]: ...


class LibreOfficeRenderer:
    def __init__(self,settings=None):
        self.settings=settings or Settings()

    def executable(self):
        configured=self.settings.libreoffice_path
        if configured is not None:
            if not configured.is_file():
                raise RenderError("Configured LibreOffice executable does not exist")
            return configured.resolve()
        found=shutil.which("soffice")
        if found:
            return Path(found)
        for folder in (os.environ.get("ProgramFiles"),os.environ.get("ProgramFiles(x86)")):
            path=Path(folder or "C:/Program Files")/"LibreOffice/program/soffice.exe"
            if path.is_file():
                return path
        raise RenderError("LibreOffice missing; install it or set PLANRAG_LIBREOFFICE_PATH")

    def render(self,source,output_dir,slide_count):
        exe=self.executable()
        output_dir=Path(output_dir)
        output_dir.mkdir(parents=True,exist_ok=True)
        try:
            # Windows may retain profile locks briefly after soffice exits. A cleanup
            # failure must not invalidate an already checked PDF and its page images.
            # LibreOffice creates deeply nested profile paths. Keep these outside
            # hashed per-run artifacts, both for Windows path limits and caching.
            temporary_root = Path.cwd() / 'data' / '.lo-work'
            temporary_root.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix="lo-",dir=temporary_root,ignore_cleanup_errors=True) as work:
                work=Path(work)
                profile=work/"profile"
                # No shell interpolation, no shared user profile, no visible UI.
                command=[str(exe),f"-env:UserInstallation={profile.resolve().as_uri()}","--headless","--nologo",
                    "--nodefault","--norestore","--convert-to",
                    'pdf:impress_pdf_Export:{"ExportHiddenSlides":{"type":"boolean","value":"true"}}',
                    "--outdir",str(work.resolve()),str(Path(source).resolve())]
                completed=subprocess.run(command,capture_output=True,timeout=self.settings.pptx_render_timeout_seconds,
                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                pdf=work/(Path(source).stem+".pdf")
                if completed.returncode or not pdf.is_file():
                    raise RenderError("LibreOffice conversion did not produce a PDF")
                paths=[]
                with pymupdf.open(pdf) as doc:
                    if len(doc)!=slide_count:
                        raise RenderError("Rendered page count differs from slide count")
                    for index,page in enumerate(doc):
                        scale=self.settings.pptx_render_dpi/72
                        if page.rect.width*page.rect.height*scale*scale>self.settings.ocr_max_pixels:
                            raise RenderError("Slide rendering exceeds configured OCR pixel limit")
                        path=output_dir/f"slide-{index+1}.png"
                        page.get_pixmap(matrix=pymupdf.Matrix(scale,scale),alpha=False).save(path)
                        paths.append(path.resolve())
                shutil.copyfile(pdf,output_dir/"rendered.pdf")
                return paths
        except (OSError,subprocess.TimeoutExpired,RuntimeError,ValueError) as exc:
            if isinstance(exc,RenderError):
                raise
            raise RenderError("PPTX conversion or rendering failed or timed out") from None
