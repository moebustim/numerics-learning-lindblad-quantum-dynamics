"""Export the plotter's coloured SVGs as vector PDFs for LaTeX.

Optional paper-authoring tool; requires Python 3 and an installed Chrome/Edge.
No Python packages are needed. Julia remains the only figure-data/plot builder.
Run from the repository root: python scripts/export_paper_figures.py
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ("improved_gapped_n9_support", "improved_combined_coefficients")


def find_browser(explicit):
    candidates = [explicit] if explicit else [
        shutil.which("chromium"), shutil.which("chromium-browser"),
        shutil.which("google-chrome"), shutil.which("msedge"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    raise RuntimeError("Install Chromium, Chrome or Edge, or pass --browser=PATH.")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="reproduced/paper_figures")
    parser.add_argument("--browser", help="Path to a Chromium-compatible browser executable")
    parser.add_argument("--julia", default="julia", help="Julia executable (not a shell command)")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    generated = (ROOT / "reproduced").resolve()
    if output == generated or generated not in output.parents:
        raise ValueError("PDF export must be in a subdirectory of reproduced/.")
    output.mkdir(parents=True, exist_ok=True)
    browser = find_browser(args.browser)
    # The root plotter verifies all inputs and writes its own separate manifests.
    subprocess.run([args.julia, "--startup-file=no", str(ROOT / "plotter.jl"), str(output)],
                   cwd=ROOT, check=True)
    records = []
    for name in FIGURES:
        svg_path = output / (name + ".svg")
        pdf_path = output / (name + ".pdf")
        if pdf_path.is_symlink() or pdf_path.resolve().parent != output:
            raise ValueError("PDF destination redirects outside the export folder.")
        svg = svg_path.read_text(encoding="utf-8")
        size = re.search(r'<svg[^>]*\bwidth="(\d+)"[^>]*\bheight="(\d+)"', svg)
        if not size:
            raise ValueError("Expected the repository plotter's explicit SVG dimensions.")
        width, height = map(int, size.groups())
        # Isolated temporary browser profile: never access a personal browser session.
        with tempfile.TemporaryDirectory(prefix="lindblad-figure-") as scratch:
            scratch = Path(scratch)
            html = scratch / "figure.html"
            html.write_text(
                '<!doctype html><html><head><meta charset="utf-8"><style>'
                f'@page{{size:{width}px {height}px;margin:0}}'
                f'html,body{{margin:0;padding:0;width:{width}px;height:{height}px;}}'
                'svg{display:block;}*{print-color-adjust:exact;-webkit-print-color-adjust:exact;}'
                '</style></head><body>' + svg + '</body></html>', encoding="utf-8")
            temporary_pdf = scratch / "figure.pdf"
            command = [browser, "--headless", "--disable-gpu", "--disable-extensions",
                       "--disable-background-networking", "--no-first-run",
                       "--no-default-browser-check", "--no-pdf-header-footer",
                       "--user-data-dir=" + str(scratch / "profile"),
                       "--print-to-pdf=" + str(temporary_pdf), html.as_uri()]
            subprocess.run(command, check=True, capture_output=True, timeout=60)
            if not temporary_pdf.is_file() or not temporary_pdf.read_bytes().startswith(b"%PDF-"):
                raise RuntimeError("Browser did not produce a PDF.")
            # Atomic replacement prevents an interrupted export leaving a partial figure.
            staging = output / (name + ".pdf.partial")
            if staging.is_symlink() or staging.resolve().parent != output:
                raise ValueError("Staging path redirects outside the export folder.")
            shutil.copyfile(temporary_pdf, staging)
            os.replace(staging, pdf_path)
        records.append({"svg": svg_path.name, "svg_sha256": checksum(svg_path),
                        "pdf": pdf_path.name, "pdf_sha256": checksum(pdf_path)})
        print(pdf_path)
    receipt = output / "paper_pdf_manifest.json"
    if receipt.is_symlink() or receipt.resolve().parent != output:
        raise ValueError("Receipt path redirects outside the export folder.")
    receipt.write_text(json.dumps({"schema_version": 1, "renderer": Path(browser).name,
                                  "note": "PDF metadata/font versions may vary; SVGs are deterministic.",
                                  "files": records}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
