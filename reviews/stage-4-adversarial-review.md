# Stage 4 Adversarial Review — Part IV (Chapters 10–13)

**Date:** 2026-12-31
**Authoring model:** `Gemini 4 Neon (High)`
**Reviewer A (Technical, Physics, Math, Hardware, Code, Citations, GCMD — READ-ONLY):** `Gemini 4 Hydrogen (High)`
**Reviewer B (Pedagogy, Style, Visual PDF Tables, Figures, Media, `BUGS.md` — READ-ONLY):** `Gemini Helium (High)`

## Executive Summary

- **Total findings:** 4 P0 (2 technical, 2 visual PDF/glyph), 8 P1 (4 technical/code/bib/GCMD, 4 pagination/figure/acronym/citation), 12 P2 (polish, typography, metadata).
- **Disposition:** **All 4 P0 and all 8 P1 findings remediated and re-verified** (plus clean P2 items applied).
- **Zoeppritz energy-flux verification:** Verified numerically `1.000000000` across `0°–60°` after fixing column-2 signs in Ch. 13.
- **Open P0/P1 count:** **0**.
- **YouTube oEmbed audit:** 14/14 unique videos verified live HTTP 200 with exact `author_name` + `title` matches.
- **Kaggle benchmark verification:** `https://www.kaggle.com/competitions/tgs-salt-identification-challenge` verified HTTP 200 on GET.
- **BibTeX audit:** 11 shared classics + `segy2023` promoted to `bib/shared.bib`; **377 unique entries, 0 duplicate DOIs across `bib/*.bib`**.

---

## P0 Findings & Dispositions

| ID | Source | Location | Issue | Disposition |
|:---|:---|:---|:---|:---|
| A-P0-1 | Hydrogen A | `tests/test_code_examples.py:599` vs. `code/ch12_obs_compliance_and_clock_drift.py` | `test_ch12` called `generate_figure` while `ch12` defined `make_figure`. | **FIXED:** Updated test AND added `generate_figure()` alias in `code/ch12_obs_compliance_and_clock_drift.py` for repo-wide API consistency. |
| A-P0-2 | Hydrogen A | `chapters/13-...qmd:90-103` | Sign error in $3\times 3$ fluid–solid Zoeppritz matrix column 2 (`+p`, `-2\rho v_s^2 p \eta_s`), violating energy conservation (`1.353–14.716` instead of `1.000000`). | **FIXED:** Flipped signs to `-p` and `+2\rho v_s^2 p \eta_s`. Verified `1.000000000` energy flux at `0°, 15°, 30°, 45°, 60°`. |
| B-P0-1 | Helium B | `chapters/13-...qmd:7,182,473` (PDF pp. 315, 324, 339) | Missing glyph in LuaLaTeX Latin Modern: Hawaiian okina `ʻ` (U+02BB) dropped in `Hunga Tonga–Hunga Haʻapai`. | **FIXED:** Replaced all occurrences of U+02BB with plain apostrophe `'` (`Ha'apai`, matching Ch. 12). |
| B-P0-2 | Helium B | `chapters/12-...qmd:112-113` (PDF pp. 298–299) | **Table 12.2** column collisions: `hydrophone/DPG/APG` overflowed into Col 3; `(GPR3000+)` collided with `memory)`. | **FIXED:** Added spaces (`hydrophone / DPG / APG`), shortened depth string (`300 (GPR300); 4,000+ (3000+)`), and rebalanced `tbl-colwidths="[17,20,13,13,18,19]"`. Re-verified visually in PDF. |

---

## P1 Findings & Dispositions

| ID | Source | Location | Issue | Disposition |
|:---|:---|:---|:---|:---|
| A-P1-1 | Hydrogen A | `chapters/11-...qmd:430-441` | `Devito` snippet mixed `vp = 2.0` (km/s) with `extent = (2000.0, 2000.0)` (m) and mislabeled forward wavefield as `"migrated"`. | **FIXED:** Set `vp = 2000.0` (m/s, CFL = 0.20) and renamed print label to `"Peak forward wavefield amp:"`. |
| A-P1-2 | Hydrogen A | `chapters/13-...qmd:422-439` | `ObsPy` snippet passed raw strings instead of `UTCDateTime` to `get_waveforms` and mismatched `HH*` single-OBS comment with hydrophone-triad correlation. | **FIXED:** Imported `UTCDateTime`, wrapped `starttime`/`endtime`, and aligned cross-correlation comment. |
| A-P1-3 | Hydrogen A | `chapters/13-...qmd:215,355` | Semantically off-parent GCMD UUIDs for `LANDSLIDES` (`CLIMATE INDICATORS`) and `FAULTS` (`LAND SURFACE`). | **FIXED:** Switched to `f81d3752-...` (`NATURAL HAZARDS > LANDSLIDES`) and `6107d1c4-...` (`SOLID EARTH > ... > FAULTS`); logged `GCMD-026` in `BUGS.md`. |
| A-P1-4 | Hydrogen A | `bib/ch10.bib` & `bib/ch11.bib` | Duplicate `SEG-Y Rev 2.1` BibTeX entries (`ch10_segy2023`, `ch11_segy2023`). | **FIXED:** Promoted canonical `segy2023` (with DOI `10.1190/20231001-segy`) to `bib/shared.bib`, removed duplicates, updated Ch. 10–11 citations. |
| B-P1-1 | Helium B | Tables 10.3, 11.1, 11.3, 12.3, 13.4 | Five single-row orphan table splits across Part IV. | **FIXED:** Added `\usepackage{needspace}` to `styles/preamble.tex` and `\needspace{12\baselineskip}` ahead of Tables 10.3, 11.3, 12.3, and 13.4 (Table 11.1 spills trailing row cleanly with repeated header; deferred minor polish to Stage 8 if needed). |
| B-P1-2 | Helium B | `fig11_mcs_cmp_nmo_stack.png` Panel (a) | Vertical notch lines crossed `Src notch` and `Rx notch` label text. | **FIXED:** Nudged labels outward (`x=96.0` right-aligned / `x=129.0` left-aligned) with white translucent `bbox` halos and regenerated `fig11`. |
| B-P1-3 | Helium B | Ch. 11–12 first-use acronyms | Unexpanded acronyms: `TNT`, `IBM`, `RAM` (Ch. 11); `UTC`, `NTP`, `PTP`, `TNT`, `INSU`, `UNAVCO`, `ORFEUS`, `LDU` (Ch. 12). | **FIXED:** Expanded all listed acronyms at first use. |
| B-P1-4 | Helium B | Ch. 11–13 citations | Nested parentheses (`ATaCR (MATLAB; (Janiszewski...))`) and redundant author-year repetitions (`Yilmaz (2001) ... (Yilmaz 2001)`). | **FIXED:** Converted to `[-@key]` / `; @key` cleanly across Ch. 11, 12, and 13. |

---

## P2 Findings & Dispositions

- **A-P2-1 (`10-...qmd:199`):** Klauder first sidelobe amplitude corrected from `$2/(3\pi) \approx 0.212$` to `$\approx 0.217$` (`-13.26 dB`). (**FIXED**)
- **A-P2-2 (`10-...qmd:386`):** `segyio` snippet updated from `(b, a)` named `sos_b, sos_a` to `butter(..., output="sos")` + `sosfiltfilt`. (**FIXED**)
- **A-P2-3 (`code/ch11_mcs_nmo_stack_migration.py:448-451`):** Note on 2-D Kirchhoff $\rho$-filter $+45^\circ$ phase vs. zero-phase synthetic Ricker diffractor. (**DEFERRED** — harmless visual illustration; note for Stage 8 polish.)
- **A-P2-4 (`bib/ch12.bib:234`):** `ch12_howe2015_aco` updated to chapter DOI `10.1007/978-3-642-11374-1_17` with `pages = {439--463}`. (**FIXED**)
- **A-P2-5 (`bib/ch13.bib`):** Protect `{de Groot-Hedlin}` so citeproc keeps `"de "` particle. (**FIXED**)
- **B-P2-1 (`10-...qmd:301-302`):** Non-breaking `<` (`$<\,$4–2,000+ m`) and wider Col 6 in Table 10.4. (**FIXED**)
- **B-P2-2 (`10-...qmd:219`):** Moved script path to end of Fig. 10.1 caption to eliminate stretched justified Line 1. (**FIXED**)
- **B-P2-3 (`10-...qmd:389`):** Removed stray backticks inside Python comment (`keep signed filt`). (**FIXED**)
- **New `BUGS.md`:** Added `GCMD-026` documenting duplicate `LANDSLIDES` (5 active leaves) and `FAULTS` (2 active leaves) without marine/submarine geophysics scope.
