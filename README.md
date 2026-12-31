# Underwater Acoustics

**Physics, Systems, Marine Bioacoustics, Subsea Geophysics, and Quiet Platforms**

An open academic reference book built with [Quarto](https://quarto.org/) (HTML and LuaLaTeX PDF), reproducible offline Python code (`numpy`, `scipy`, `matplotlib`), verified primary references, live NASA Global Change Master Directory (GCMD) Keyword Management Service (KMS) v25.5 deep links, a continuous defect and keyword-gap log (`BUGS.md`), a strict JSONL audit log (`LEDGER.md`), and multi-model adversarial reviews at every stage.

## Author

Kurt Schwehr

## Repository Layout

- `index.qmd`, `chapters/`, `appendices/` — Quarto book source documents (26 planned documents across Parts 0–VI and Appendices A–E)
- `bib/` and `references.bib` — Per-chapter BibTeX sources compiled via `python3 scripts/merge_bib.py`
- `code/` and `figures/` — Reproducible offline Python scripts and generated publication-grade PNG figures
- `data/gcmd/` — Live NASA GCMD KMS v25.5 CSV snapshot, `index.json`, and underwater-acoustics `audit_report.json`
- `scripts/` — Governance, GCMD lookup/fetch, BibTeX merge, and automated validation tooling
- `tests/` — Offline `pytest` verification suite
- `reviews/` — Multi-model adversarial review reports for every construction stage
- `LEDGER.md` — Append-only JSONL audit log of prompts, decisions, reviews, verifications, and commits
- `BUGS.md` — Verified defects in GCMD keywords, proposed new GCMD keywords, Wikipedia entries, primary sources, and software/datasets

## Quick Commands

```bash
# Validate LEDGER.md JSONL integrity
jq -e . LEDGER.md > /dev/null && python3 scripts/append_ledger.py --validate-only

# Lookup verified NASA GCMD KMS links
python3 scripts/gcmd_lookup.py --scheme sciencekeywords "acoustic"

# Merge BibTeX files
python3 scripts/merge_bib.py

# Run offline tests
pytest -v

# Validate stage (e.g., 0b, 1, ..., all)
python3 scripts/validate_book.py --stage 0b --check-urls

# Render HTML and PDF
quarto render
```
