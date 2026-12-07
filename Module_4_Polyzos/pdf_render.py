"""Rasterize PDF pages without reading symbolic music or PDF text."""
#AI-generated code (ChatGPT): macOS PDF-to-image rendering helper.
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def render_pdf(pdf, output, first=1, last=0, dpi=240):
    pdf, output = Path(pdf).resolve(), Path(output).resolve()
    if not pdf.is_file() or first < 1 or (last and last < first) or dpi <= 0:
        raise ValueError("Invalid PDF or page range")
    output.mkdir(parents=True, exist_ok=True)
    try:
        import fitz
    except ImportError:
        fitz = None
    if fitz is not None:
        with fitz.open(pdf) as doc:
            end = min(last or len(doc), len(doc))
            if first > end:
                raise ValueError("Page range is empty")
            for number in range(first, end + 1):
                doc[number - 1].get_pixmap(dpi=dpi, alpha=False).save(
                    output / f"page_{number:03d}.png"
                )
    elif shutil.which("pdftoppm"):
        command = ["pdftoppm", "-png", "-r", str(dpi), "-f", str(first)]
        if last:
            command += ["-l", str(last)]
        subprocess.run(command + [str(pdf), str(output / "page")], check=True)
        for path in output.glob("page-*.png"):
            number = int(path.stem.split("-")[-1])
            path.rename(output / f"page_{number:03d}.png")
    elif sys.platform == "darwin" and shutil.which("swift"):
        script = Path(__file__).with_name("render_pdf.swift")
        cache = Path(tempfile.gettempdir()) / "pianovision_swift_module_cache"
        cache.mkdir(exist_ok=True)
        subprocess.run(
            [
                "swift",
                "-module-cache-path",
                str(cache),
                str(script),
                str(pdf),
                str(output),
                str(first),
                str(last),
                str(dpi),
            ],
            check=True,
        )
    else:
        raise RuntimeError("Install PyMuPDF or Poppler, or use macOS PDFKit")
    return sorted(
        p
        for p in output.glob("page_*.png")
        if int(p.stem.split("_")[-1]) >= first
        and (not last or int(p.stem.split("_")[-1]) <= last)
    )
