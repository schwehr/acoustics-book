"""Offline verification suite for Underwater Acoustics tooling, data, and code examples."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from append_ledger import load_ledger  # noqa: E402
from merge_bib import parse_bib_entries  # noqa: E402
from validate_book import check_latex_glyph_safety  # noqa: E402


def test_ledger_valid_jsonl() -> None:
    entries = load_ledger(ROOT / "LEDGER.md")
    assert len(entries) >= 4
    assert entries[0]["type"] == "user_prompt"
    assert [e["seq"] for e in entries] == list(range(1, len(entries) + 1))


def test_gcmd_index_snapshot_present() -> None:
    index_path = ROOT / "data" / "gcmd" / "index.json"
    assert index_path.exists(), "Run scripts/fetch_gcmd_kms.py to build data/gcmd/index.json"
    data = json.loads(index_path.read_text(encoding="utf-8"))
    schemes = data["schemes"]
    assert "sciencekeywords" in schemes
    assert "instruments" in schemes
    assert "platforms" in schemes
    assert sum(len(v) for v in schemes.values()) > 10000
    assert data["viewer_base"] == "https://gkv-keyword.earthdatacloud.nasa.gov/scheme"


def test_merge_bib_parser() -> None:
    sample = (
        "% Comment line\n"
        "@book{urick1983,\n"
        "  author = {Urick, Robert J.},\n"
        "  title = {Principles of Underwater Sound},\n"
        "  year = {1983}\n"
        "}\n"
    )
    entries = parse_bib_entries(sample, Path("sample.bib"))
    assert len(entries) == 1
    assert entries[0][0] == "urick1983"


def test_latex_glyph_safety_lint() -> None:
    bad_mu = check_latex_glyph_safety(Path("x.qmd"), r"Pressure is $1\,\mathrm{\mu Pa}$.")
    assert len(bad_mu) == 1
    bad_unicode = check_latex_glyph_safety(Path("x.qmd"), "Sound speed uses ρ and c.")
    assert len(bad_unicode) == 1
    good = check_latex_glyph_safety(
        Path("x.qmd"),
        "Pressure is $1\\,\\mu\\mathrm{Pa}$ and density is $\\rho$.\n```\nρ = 1025 # ok in code\n```\n",
    )
    assert good == []
