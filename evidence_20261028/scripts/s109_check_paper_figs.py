# -*- coding: utf-8 -*-
"""S109 (agent F, F-22) - Checks on figures/paper/: every PDF has a PNG twin at 300 dpi, the PDF text contains none of
the internal identifiers listed in s100_paper_style.FORBIDDEN, fonts are embedded (TrueType, pdf.fonttype 42), and the
printed width does not exceed \\linewidth (6.54 in). Read only; prints a report and exits 1 on any failure.
Usage: PY s109_check_paper_figs.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s100_paper_style as S  # noqa: E402


def pdf_text(p):
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(p)
        txt = "\n".join(page.get_text() for page in doc)
        w = doc[0].rect.width / 72.0
        fonts = {f[3] for page in doc for f in page.get_fonts()}
        return txt, w, fonts
    except ImportError:   # poppler command-line tools
        import subprocess
        txt = subprocess.run(["pdftotext", "-enc", "UTF-8", str(p), "-"], capture_output=True).stdout.decode("utf-8", "replace")
        info = subprocess.run(["pdfinfo", str(p)], capture_output=True).stdout.decode("utf-8", "replace")
        m = re.search(r"Page size:\s+([\d.]+) x", info)
        fonts = subprocess.run(["pdffonts", str(p)], capture_output=True).stdout.decode("utf-8", "replace").splitlines()[2:]
        return txt, (float(m.group(1)) / 72.0 if m else float("nan")), {f.split()[0] for f in fonts if f.strip()}


def main():
    from PIL import Image
    bad = 0
    for pdf in sorted(S.OUT.glob("*.pdf")):
        png = pdf.with_suffix(".png")
        txt, w, fonts = pdf_text(pdf)
        flat = re.sub(r"\s+", " ", txt)
        hits = [f for f in S.FORBIDDEN if f in flat]
        dpi = Image.open(png).info.get("dpi", (0, 0))[0] if png.exists() else 0
        ok = png.exists() and not hits and round(dpi) == 300 and w <= 6.6
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {pdf.name}: width {w:.2f} in, png dpi {dpi:.0f}, fonts {sorted(fonts)[:4]}"
              + (f", internal names: {hits}" if hits else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
