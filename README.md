# Underwater Acoustics

**Physics, Systems, Marine Bioacoustics, Subsea Geophysics, and Quiet Platforms**

An open, beginner-to-expert academic reference book built with [Quarto](https://quarto.org/) (HTML and LuaLaTeX PDF), reproducible offline Python scripts (`numpy`, `scipy`, `matplotlib`), verified primary references, live NASA Global Change Master Directory (GCMD) Keyword Management Service (KMS) v25.5 deep links, a continuous defect and keyword-gap log (`BUGS.md`), a strict JSONL audit log (`LEDGER.md`), and dual-model read-only adversarial reviews at every construction stage.

- **Online Book (GitHub Pages):** <https://schwehr.github.io/acoustics-book/>
- **Source Repository:** <https://github.com/schwehr/acoustics-book>

## Author

Kurt Schwehr

## Edition Metrics (Verified Snapshot)

| Metric | Count |
|:---|---:|
| Source documents (`index.qmd` + Ch. 00–19 + App. A–E + `references.qmd`) | 27 (26 content + References) |
| Rendered PDF (`_book/underwater-acoustics.pdf`) | 714 pages (~18.1 MB) |
| Unique BibTeX references (`references.bib`, 25 `bib/*.bib` files) | 597 (528 verified DOIs, 0 duplicates) |
| Verified NASA GCMD KMS v25.5 deep links (26 content docs) | 2,031 occurrences / 304 unique concepts |
| Glossary & acronym entries (Appendix E) | 650 entries (650 GCMD, 650 Wiki, 288 Wikt) + 43 symbol rows |
| Offline runnable Python scripts (`code/*.py`) / figures (`figures/*.png`) | 19 scripts / 21 figures |
| Offline unit & invariant tests (`pytest -v`) | 23 tests |
| Logged defects & gaps in `BUGS.md` | 120 items (35 GCMD, 36 proposed, 22 Wiki, 24 primary, 3 SW) |
| Multi-model adversarial review reports (`reviews/*.md`) | 10 (Stages 0–9) |

## Book Structure

- **Front Matter:** Preface (`index.qmd`) and **Part 0:** Introduction (`Ch. 00`)
- **Part I — Physics of Underwater Sound:** Wave Equation (`Ch. 01`), Sound Speed & Oceanography (`Ch. 02`), Propagation, Attenuation, Scattering & Ambient Noise (`Ch. 03`)
- **Part II — Transducers, Arrays, and Sonar Engineering:** Transducers, Hydrophones & Calibration (`Ch. 04`), Sonar Equations, Detection & Array Processing (`Ch. 05`)
- **Part III — Active Mapping, Fisheries, and Subsea Navigation Systems:** SBES & MBES (`Ch. 06`), Sidescan, Interferometric, SAS & Imaging Sonars (`Ch. 07`), Fisheries Acoustics (EK60/EK80) & ADCPs (`Ch. 08`), Acoustic Positioning, Navigation & Communications (`Ch. 09`)
- **Part IV — Subsea Geophysics, Seismology, and Earthquakes:** Sub-Bottom Profilers & Chirp Seismic (`Ch. 10`), Multichannel Seismic (`Ch. 11`), OBH & OBS (`Ch. 12`), Submarine Earthquakes, T-Phases & Localization (`Ch. 13`)
- **Part V — Marine Bioacoustics, Anthropogenic Noise, and Mitigation:** Marine Bioacoustics (`Ch. 14`), Anthropogenic Noise Impacts & Mitigation (`Ch. 15`)
- **Part VI — Quiet Platforms, Standards, Open Software, and History:** Sonar Platform Design (`Ch. 16`), Ship Noise Standards & Quieting (`Ch. 17`), Open-Source Software, Data Formats & Kaggle ML (`Ch. 18`), Key People, Companies, Institutions & Chronology (`Ch. 19`)
- **Back Matter:** References (`references.qmd`) and **Appendices A–E:** Sonar Equations & Decibel Reference (`A`), Acoustic Systems Master Comparison Tables (`B`), DIY Hydrophone & Field Experiments (`C`), Code Reproducibility & NASA GCMD KMS v25.5 Master Index (`D`), Glossary, Symbols & Acronyms (`E`)

## Repository Layout

- `index.qmd`, `chapters/`, `appendices/`, `references.qmd` — Quarto book source documents
- `bib/` and `references.bib` — Per-chapter/appendix BibTeX sources compiled via `python3 scripts/merge_bib.py`
- `code/` and `figures/` — Reproducible offline Python scripts and generated PNG figures
- `data/gcmd/` — Gitignored local NASA GCMD KMS v25.5 snapshot (`11` CSVs and compiled `index.json`, `14,130` concepts), fetched on demand via `python3 scripts/fetch_gcmd_kms.py`
- `scripts/` — Governance, GCMD lookup/fetch, BibTeX merge, and automated validation tooling
- `tests/` — Offline `pytest` physics, invariant, and LaTeX glyph-safety test suite
- `reviews/` — Dual-model adversarial review logs for every stage
- `LEDGER.md` — Append-only JSONL audit log of prompts, decisions, reviews, verifications, and commits
- `BUGS.md` — Verified defects in GCMD keywords, proposed new GCMD keywords, Wikipedia entries, primary sources, and software/datasets
- `AGENTS.md` — Operational governance rules for contributors and AI agents
- `.github/workflows/pages.yml` — Automated CI check, HTML + LuaLaTeX PDF build, and GitHub Pages deployment

## Reproducibility & Quick Commands

```bash
# Fetch NASA GCMD KMS CSVs and build data/gcmd/index.json (gitignored)
python3 scripts/fetch_gcmd_kms.py

# Validate LEDGER.md JSONL integrity
jq -e . LEDGER.md > /dev/null && python3 scripts/append_ledger.py --validate-only

# Lookup verified NASA GCMD KMS v25.5 links
python3 scripts/gcmd_lookup.py --scheme sciencekeywords "acoustic"

# Check / merge BibTeX files
python3 scripts/merge_bib.py --check
python3 scripts/merge_bib.py

# Run offline physics, invariant, and LaTeX glyph-safety tests
pytest -v

# Run full book quality gate (add --check-urls to verify DOIs/URLs/oEmbeds live)
python3 scripts/validate_book.py --stage all --check-urls

# Build HTML (_book/index.html) and LuaLaTeX PDF (_book/underwater-acoustics.pdf)
quarto render
```
