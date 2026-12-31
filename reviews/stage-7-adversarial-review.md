# Stage 7 Adversarial Review — Appendices A–E

**Stage:** `stage-7` (Appendices A–E: Sonar Equations Reference, Master System Tables, DIY Hydrophone Cookbook, Reproducibility & GCMD Master Index, Glossary & Acronyms)
**Authoring Model:** `Gemini 4 Neon (High)`
**Reviewer A (Technical, Physics, Math, Standards, Code, Citations & GCMD KMS — Read-Only):** `Gemini 4 Hydrogen (High)` (`1637b0f9-e590-40ad-8690-e1bb4bf89939`)
**Reviewer B (Pedagogy, Style, Visual PDF, Media/oEmbeds & `BUGS.md` — Read-Only):** `Gemini Helium (High)` (`0168832b-c396-4da5-ab23-1f2f9fc44bc4`)
**Date:** 2026-12-31

---

## Summary Disposition

| Severity | Reviewer A | Reviewer B | Total | Remediated | Open |
|:---|:---:|:---:|:---:|:---:|:---:|
| **P0 (Blocking)** | 0 | 5 | 5 | 5 | 0 |
| **P1 (Major)** | 1 | 5 | 6 | 6 | 0 |
| **P2 (Minor / Polish)** | 4 | 10* | 13* | 11 | 2* |

*\*`figC` panel (d) x-axis label already contained `(ms)` at line 737 (`Time after Transmit Trigger (ms)` — verified in source code). Two minor P2 items (`App. E` 6 punctuation-order sort pairs and unit-notation harmonization `V/μPa` vs. `V μPa⁻¹`) deferred to optional polish / Stage 8.*

---

## Findings & Exact Remediation

### P0 — Critical / Blocking (5/5 Fixed)
1. **B-P0-1 (`appendices/A:324,325,328,329,338,339,340,348,349,350`, PDF pp. 590–591 — 10 dropped `\mu` glyphs inside `\mathbf{...}`):** LuaLaTeX Latin Modern Math silently dropped `\mu` inside nested `\mathbf{...\,\mathrm{dB\ re\ }1\,\mu\mathrm{Pa}...}`, causing 120 dB unit errors (`146.02 dB re 1 Pa`).
   - **Disposition:** **FIXED** — moved units outside `\mathbf{...}` (`\mathbf{146.02}\,\mathrm{dB\ re\ }1\,\mu\mathrm{Pa}`). Upgraded `MATHRM_MU_RE` in `scripts/validate_book.py` to match nested braces `(?:[^{}]|\{[^{}]*\})*\\mu\b` across `mathrm|mathbf|mathit|mathsf|mathtt|boldsymbol` — repo-wide scan confirmed **zero** remaining occurrences!
2. **B-P0-2 (`appendices/A:23,114,116`, PDF pp. 578, 581 — Table A.1 & A.3 collisions):** `Seismic bar-meter` Col 4 overwrote Col 5; Table A.3 `Spectral density source level` & `Energy source level` Col 3–4 overlapped.
   - **Disposition:** **FIXED** — allowed clean wraps and adjusted `tbl-colwidths` (`A.1`: `[21,10,17,22,30]`; `A.3`: `[18,9,27,22,24]`).
3. **B-P0-3 (`appendices/B:68,70,71`, PDF p. 601 — Table B.3 overlapping ranges):** `400–600/150–200 m` and `150–200/50–75 m` overwrote Col 5.
   - **Disposition:** **FIXED** — added spaces around `/` and widened Col 4 (`[17,15,16,16,17,19]`).
4. **B-P0-4 (`appendices/C:19`, PDF pp. 614–615 — Table C.1 header collision):** `Nominal FFVS (dB re 1 V μPa⁻¹)` collided with `Key Trade-Offs` on both pages.
   - **Disposition:** **FIXED** — shortened header to `dB re 1 V/μPa` and widened Col 5 (`[21,11,12,17,19,20]`).
5. **B-P0-5 (`appendices/D:146–147`, PDF p. 639 — Table D.5 overwrites):** `horizontalresolutionrange.csv` and `temporalresolutionrange.csv` overwrote Col 4.
   - **Disposition:** **FIXED** — widened Col 3 (`[26,11,31,32]`).

### P1 — Major (6/6 Fixed)
1. **A-P1-1 (`appendices/E:726` — `TVR` symbol collision & missing reference denominator):** Used `$S_v = 20\log_{10}(p_{\mathrm{1m}}/V_{\mathrm{rms}})$`, colliding with Volume Backscattering Strength `$S_v$` and omitting the `1 μPa m V⁻¹` denominator.
   - **Disposition:** **FIXED** — updated to `$S_V = 20\log_{10}\!\left((p_{\mathrm{1m}}/V_{\mathrm{rms}})/(1\,\mu\mathrm{Pa\cdot m\,V^{-1}})\right)$`.
2. **B-P1-1 (`appendices/C:186`, PDF p. 623 — clipped inline `.py` path):** `code/appC_hydrophone_calibration_cookbook.py` ran off the right margin.
   - **Disposition:** **FIXED** — broke line cleanly before the filename.
3. **B-P1-2 (`appendices/A:142,163,203–204,211`, PDF pp. 583, 585 — Eqs. A.8, A.14, A.15 & Table A.4 overflows):** Long single-line display equations and Col 7 header overflowed right margin.
   - **Disposition:** **FIXED** — wrapped Eqs. A.8, A.14, A.15 into two-line `aligned` blocks; shortened Table A.4 Col 7 header to `10\log_{10}(\Delta f/\mathrm{Hz})` (`[10,12,13,13,13,16,23]`).
4. **B-P1-3 (`appendices/B:99,121–122,166–167`, PDF pp. 604, 606, 610 — Tables B.4, B.5, B.7 zero-gap collisions):** Range strings touched adjacent columns.
   - **Disposition:** **FIXED** — widened Col 5 in B.4 (`[19,14,16,15,16,20]`) and Col 4 in B.5 (`[18,13,17,16,16,20]`) & B.7 (`[18,17,14,16,14,21]`).
5. **B-P1-4 (`appendices/D:118`, PDF p. 637 — Table D.4 `PyRAM` URL overflow):** `git+https://github.com/marcuskd/pyram.git` cut across Col 4 and past the right margin.
   - **Disposition:** **FIXED** — replaced with breakable Markdown link `[marcuskd/pyram](https://github.com/marcuskd/pyram)`.
6. **B-P1-5 (`appendices/D:134`, PDF p. 638 — Appendix D.1.4 URL overflow):** Unbreakable monospace URL ran past right margin.
   - **Disposition:** **FIXED** — converted to breakable Markdown hyperlink.

### P2 — Minor / Polish
- **A-P2-1 (`appendices/E:48`):** `#tbl-app-e-symbols` lists `$\psi,\; \Psi$`. **FIXED.**
- **A-P2-2 (`appendices/E:188`):** `CBF` uniform sidelobe aligned to `$-13.3\,\mathrm{dB}$` (matching App. A exact $-13.26\,\mathrm{dB}$). **FIXED.**
- **A-P2-3 (`appendices/B:104`):** Added `250` to Nortek `Signature 55 / 100 / 250 / 500 / 1000`. **FIXED.**
- **A-P2-4 (`code/appC:676`):** Updated stale Panel (d) comment `10 kHz` → `15 kHz`. **FIXED.**
- **B-P2-1 (`figC` panel d label):** Verified line 737 already reads `Time after Transmit Trigger (ms)`. **NO ACTION NEEDED.**
- **B-P2-2 (page breaks):** Added `{{< pagebreak >}}` before Table C.2 and Appendix E.3 Further Reading heading. **FIXED.**
- **B-P2-3 (Table C.2 widths):** Adjusted to `[23,13,13,11,14,26]`. **FIXED.**
- **B-P2-4 (Table D.3 arrows & right-edge):** Replaced `->` with `$\to$` and shortened `data/gcmd/` repetition in row 2. **FIXED.**
- **B-P2-5 (Table D.4 `opensoundscape` gap):** Widened Col 1 to `19%`. **FIXED.**
- **B-P2-6 (meta-language in App. D):** Cleaned lines 29, 86, 155, 199. **FIXED.**
- **B-P2-7 (Table E.1 wraps):** Replaced `App. A` with `App.~A`. **FIXED.**
- **B-P2-10 (App. D YouTube title):** Exact oEmbed title `[84] Reproducible Publications with Python and Quarto (Thomas Mock)`. **FIXED.**
- **B-P2-8/9 (optional cosmetic):** Minor `V/μPa` vs `V μPa⁻¹` harmonization and 6 punctuation-normalized sort pairs in App. E noted for optional polish.

---

## Verified Clean Checks (Both Reviewers)
- TOC & `scrbook` structure: `References` (p. 523) cleanly precedes `Appendices A–E` (pp. 569–702). Zero `Table X.Y.:`, zero `??`, zero unresolved cites/crossrefs, zero raw Unicode Greek/okina/`$<\,$`/`\needspace`/grounding redirects.
- Exact technical math verified by Reviewer A across CODATA 2022, ISO 18405:2017, decidecade ratios, array shading windows, all 3 App. A Python examples, App. B cross-chapter hardware consistency, `code/appC` physics & `test_appC`, App. D 1:1 file/test/KMS counts & 295-row Master Index, App. E 650 unique glossary entries, 27 `bib/appA..D.bib` entries (19 DOIs Crossref-verified live), 14/14 YouTube oEmbeds, and Stage 7 `BUGS.md` entries (`GCMD-033..035`, `PROP-035..036`, `WIKI-022`).
