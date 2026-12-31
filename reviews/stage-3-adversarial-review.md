# Stage 3 Adversarial Review — Part III (Chapters 6–9)

**Date:** 2026-12-31
**Authoring model:** `Gemini 4 Neon (High)`
**Reviewer A (Technical, Physics, Math, Hardware, Code, Citations, GCMD — READ-ONLY):** `Gemini 4 Hydrogen (High)`
**Reviewer B (Pedagogy, Style, Visual PDF Tables, Figures, Media, `BUGS.md` — READ-ONLY):** `Gemini Helium (High)`

## Executive Summary

- **Total findings:** 4 P0 (2 technical, 2 visual PDF collisions), 7 P1 (3 technical/numerical, 4 visual/acronym/figure), 12 P2 (polish, terminology, rounding, typography).
- **Disposition:** **All 4 P0 and all 7 P1 findings remediated and re-verified** (plus 11 of 12 P2 items applied; 1 non-triggered latent SSP edge case in `code/ch06_mbes_raytracing_and_patchtest.py::_trace_for_time` logged below as deferred).
- **Open P0/P1 count:** **0**.
- **YouTube oEmbed audit:** 14/14 videos verified live with 100% exact `author_name` matches across authoritative institutional/vendor channels.
- **BibTeX audit:** 0 duplicate keys and 0 duplicate DOIs across `bib/`. `simmonds2005`, `lurton2000`, and `lamarche2018` promoted to `bib/shared.bib`.
- **Stage 3 `BUGS.md` entries verified:** `GCMD-018..021`, `PROP-022..025`, `WIKI-008..011`, `SRC-011..014` (all UUIDs/absences verified against `data/gcmd/index.json`).

---

## P0 Findings & Dispositions

| ID | Source | Location | Issue | Disposition |
|:---|:---|:---|:---|:---|
| A-P0-1 | Hydrogen A | `chapters/06-...qmd:196-200` | Lurton–Augustin Quality Factor missing leading minus sign (`log10(sigma/z)` instead of `-log10(sigma/z)`) and invalid `\text{or equivalently}` linking dimensionless `QF` to timing std dev `\hat{\sigma}_t` (s). | **FIXED:** Added leading minus sign (`-\log_{10}(\hat{\sigma}_{z,\mathrm{det}}/z) = \log_{10}(z/\hat{\sigma}_{z,\mathrm{det}})`), clarified `0.1% -> QF = +3.0`, and linked `\hat{\sigma}_t` via `where \hat{\sigma}_{z,\mathrm{det}} follows from`. |
| A-P0-2 | Hydrogen A | `chapters/06-...qmd:400-405` | Non-executed `MB-System` snippet passed `-F` twice to `mbgrid` (`-F-1 ... -F5`), passed `-G1` (field delimiter) to `mblist`, and labeled `A` (amplitude) as `beam_angle_deg`. | **FIXED:** Removed duplicate `-F5` from `mbgrid`, removed `-G1` from `mblist`, corrected comment to `amplitude` (noting `-OXYZG` for angle), and wrapped lines to `<= 74` chars. |
| B-P0-1 | Helium B | `chapters/08-...qmd:339,342,343,345` (PDF pp. 207–208) | **Table 8.2** multi-row column text collision: unbreakable math-mode frequency lists overflowed into `Beam Geometry` column. | **FIXED:** Converted frequency lists to breakable plain text (`75, 150, 300, 600, 1200`) and adjusted `tbl-colwidths="[21,18,17,12,32]"`. Re-verified visually in rendered PDF. |
| B-P0-2 | Helium B | `chapters/07-...qmd:247-248` (PDF p. 182) | **Table 7.3** column text collision: unbreakable `frequency/bandwidth` inside `[Archival gap: ...]` overlapped `Image & Bathymetry Resolution` (`frequency/bandwidthtery`, `frequency/bandwidthk`). | **FIXED:** Replaced `frequency/bandwidth` with `frequency and bandwidth` and widened column 3 (`tbl-colwidths="[17,18,20,18,12,15]"`). Re-verified visually in rendered PDF. |

---

## P1 Findings & Dispositions

| ID | Source | Location | Issue | Disposition |
|:---|:---|:---|:---|:---|
| A-P1-1 | Hydrogen A | `chapters/08-...qmd:28-36` | Self-canceling split-beam angle offset `\theta_0`: added in `@eq-ch08-split-beam-angle` and subtracted in `@eq-ch08-beam-comp`. | **FIXED:** Removed `+\theta_{0}` from `@eq-ch08-split-beam-angle` (raw off-axis angle) so offset subtraction happens once in `@eq-ch08-beam-comp` per ICES CRR 326. |
| A-P1-2 | Hydrogen A | `chapters/06-...qmd:296` | Incorrect Special Order breach angle (`53 deg` vs. exact `57.3 deg`) and overstated `+6 m/s` frown breaching Order 1a/1b (`+0.8113 m` vs. `0.8201 m` limit). | **FIXED:** Numerically verified via `ch06.trace_mbes_swath` and updated text to `beyond 57.3° (≈ 58°)` with explicit edge values (`-0.84 m` breaches Order 1a/1b; `+0.81 m` sits just inside). |
| A-P1-3 | Hydrogen A | `chapters/09-...qmd:210` vs. Ch. 8 | Unexplained ADCP/DVL error-velocity scaling discrepancy (`4\cos\theta_b` in Ch. 9 vs. `2\sqrt{2}\sin\theta_b` in Ch. 8). | **FIXED:** Aligned `@eq-ch09-janus-matrix` denominator to `2\sqrt{2}\sin\theta_b` with cross-reference to Ch. 8 `@eq-ch08-janus-matrix` and Brokloff (1994). |
| B-P1-1 | Helium B | Ch. 6–9 ecosystem snippets (PDF pp. 165, 186, 201, 208, 229) | Right-margin overflow in all 5 non-executed code snippets (`>78` chars per line). | **FIXED:** Wrapped all 5 code blocks (`MB-System`, `pyxtf`, `echopype`, `mhkit.dolfyn`, `arlpy`) to `<= 72` chars per line. |
| B-P1-2 | Helium B | `Table 6.3` (PDF pp. 157–158), `Table 8.1` (PDF pp. 193–194) | Orphan single-row table splits (Table 8.1 trailing row lacked repeated header on p. 194). | **FIXED:** Tightened headers and `tbl-colwidths` on Table 6.3 and Table 8.1; re-checked in rendered PDF. |
| B-P1-3 | Helium B | Ch. 6–9 first-use acronyms | Unexpanded acronyms on first use: `ENL`, `IFREMER` (Ch. 6); `CHIRP`, `SACLANTCEN` (Ch. 7); `RDI` (Ch. 8); Fig. 9.1 caption (`FH-FSK`, `DSSS`, `S2C`, `PSK`, `DFE`, `OFDM`, `RF`), `ADCP`, `RDI`, `WHOI`, `PLL` (Ch. 9). | **FIXED:** Expanded all listed acronyms at first occurrence and rewrote Fig. 9.1 caption to use plain descriptive phrases referencing Section 9.5. |
| B-P1-4 | Helium B | `fig09_lbl_usbl_gdop_and_janus.png` + caption (PDF p. 218) | Stretched full-justified caption around script path; Panel (a) `GDOP 11.0` label clipped at right border and low-contrast gold `HDOP`; Panel (c) annotation box text slightly small. | **FIXED:** Moved script path to end of caption; repositioned Panel (a) `GDOP 11.0` label inside `(1.02, 0.65)`, darkened `HDOP` contours/labels to `#b5651d`, bumped Panel (a)/(c) font sizes (`8.0`/`8.4`), and regenerated PNG. |

---

## P2 Findings & Dispositions

- **A-P2-1 (`06-...qmd:191`):** Baseline decorrelation deep dive updated to van Cittert–Zernike `\operatorname{sinc}` form consistent with Ch. 7. (**FIXED**)
- **A-P2-2 (`06-...qmd:107,172,255`):** `13.3×` -> `13.2×` (`sec^3(65°)=13.248`); `6 m vertical uncertainty` -> `6 m peak-to-peak vertical footprint span (±3 m half-width)`; yaw patch test clarified same-heading vs. reciprocal-heading straddling. (**FIXED**)
- **A-P2-3 (`07-...qmd:177`):** `Vernier triad of baselines` -> `Vernier triad of staves forming two baselines`. (**FIXED**)
- **A-P2-4 (`08-...qmd:127`):** Reported unrounded `s_v = 2.536e-5 m^-1`, `s_A = 10,930 m^2 nmi^-2` alongside note that rounded `s_v = 2.535e-5` gives `10,926`. (**FIXED**)
- **A-P2-5 (`code/ch06_mbes_raytracing_and_patchtest.py:192-204`):** `_trace_for_time` upward-refracting `g > 0` layer-exit edge case (not triggered by the Ch. 6 SSP where `g <= 0`). (**DEFERRED** — documented for Stage 8 polish if needed.)
- **A-P2-6 (`code/ch09_usbl_lbl_and_acomms.py:209`):** Docstring corrected from `Trust Region Reflective` to `MINPACK Levenberg-Marquardt`. (**FIXED**)
- **A-P2-7 (`bib/ch06.bib:107`):** Added missing `"of"` in `ch06_fonseca2007` title. (**FIXED**)
- **A-P2-8 (`09-...qmd:388`):** Replaced `FR/IFREMER/CERSAT` with `FR/IFREMER/SISMER` (`a7c2e216-db6b-4d39-9852-6dff5f6aba2e`). (**FIXED**)
- **B-P2-1 (`09-...qmd:35`):** `Unmanned Surface Vehicle` -> `Uncrewed Surface Vehicle`. (**FIXED**)
- **B-P2-2 (`styles/preamble.tex`):** Added `\KOMAoptions{numbers=noendperiod}` to eliminate `Table 6.1.:` double punctuation globally across the PDF. (**FIXED** — verify in re-render.)
- **B-P2-3 (`fig08_ek60_sphere_and_adcp_janus.png` Panel b):** Added subtle white translucent halo behind `Equal-range arc R = H` label and darkened text color `#7a2f00`. (**FIXED**)
- **B-P2-4 (`07-...qmd:384`):** `Garry Kozak` -> `Gary Kozak` matching YouTube oEmbed title. (**FIXED**)
- **B-P2-5 (Ch. 6 & Ch. 8/9 M&A notes):** Added Saab 2011 acquisition of QPS (Ch. 6) and Teledyne 2005 acquisition of RDI (Ch. 8 & Ch. 9). (**FIXED**)
