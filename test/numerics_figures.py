"""Verify the frozen inventory and render all seven plots in a fresh directory."""

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import numerics_figures as plots  # noqa: E402


def check_inventory():
    data = Path(plots.D.DATA)
    files = tomllib.loads((data / "manifest.toml").read_text(encoding="utf-8"))["files"]
    hashes = {}
    for entry in files:
        name = entry["path"]
        path = data / name
        assert name not in hashes, f"Duplicate entry for {name}"
        assert path.stat().st_size == entry["bytes"], f"Wrong size for {name}"
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert hashes[name] == entry["sha256"], f"Checksum mismatch for {name}"
        if path.suffix == ".tsv":
            with path.open(encoding="utf-8", newline="") as stream:
                rows = csv.reader(stream, delimiter="\t")
                assert next(rows) == entry["columns"], f"Wrong columns for {name}"
                count = sum(1 for _ in rows)
                assert count == entry["rows"], f"{name}: found {count} rows, expected {entry['rows']}"
    expected = {p.name for p in data.iterdir() if p.suffix in {".tsv", ".json"}}
    assert hashes.keys() == expected, f"Inventory mismatch: {hashes.keys() ^ expected}"
    return hashes


def check_figures(out, hashes):
    plots.OUT = str(out)
    plots.main()
    figures = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["figures"]
    references = (ROOT / "figure-pdf.sha256").read_text(encoding="utf-8").splitlines()
    expected = {Path(path).stem: digest for digest, path in (line.split() for line in references)}
    for name in ("fig_components", "fig_tails", "fig_transfer"):
        pdf = ROOT / "figures" / "robustness" / f"{name}.pdf"
        assert hashlib.sha256(pdf.read_bytes()).hexdigest() == expected[name], pdf
    assert len(expected) == 7 and figures.keys() == expected.keys(), f"Unexpected plots: {list(figures)}"
    for name, figure in figures.items():
        for ext, signature in (("pdf", b"%PDF-"), ("png", b"\x89PNG\r\n\x1a\n")):
            filename = f"{name}.{ext}"
            assert figure[ext] == f"figures/numerics/{filename}", filename
            with (out / filename).open("rb") as stream:
                assert stream.read(len(signature)) == signature, filename
        inputs = figure["inputs"]
        assert inputs, f"No inputs recorded for {name}"
        for item in inputs:
            assert item["sha256"] == hashes[item["table"]], (name, item)
    # This table is read indirectly by sizes(), and used to be missing from the list.
    assert "summary_coef_grid.tsv" in {i["table"] for i in figures["fig_components"]["inputs"]}


if __name__ == "__main__":
    inventory = check_inventory()
    with tempfile.TemporaryDirectory() as directory:
        check_figures(Path(directory), inventory)
    print(f"Verified {len(inventory)} input files and rendered all 7 figures as PDF and PNG.")
