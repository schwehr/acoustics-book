# Stage 5 Adversarial Review — Part V (Chapters 14–15)

**Date:** 2026-12-31
**Authoring model:** `Gemini 4 Neon (High)`
**Reviewer A (Technical, Physics, Math, Standards, Code, Citations, GCMD — READ-ONLY):** `Gemini 4 Hydrogen (High)`
**Reviewer B (Pedagogy, Style, Visual PDF Tables, Figures, Media, `BUGS.md` — READ-ONLY):** `Gemini Helium (High)`

## Executive Summary

- **Total findings:** 1 P0 (visual PDF header collision in Table 15.2), 7 P1 (3 technical/code/GCMD, 4 layout/citation/figure), 15 P2 (minor polish, typography, metadata).
- **Disposition:** **100% of P0 and P1 findings remediated and re-verified** (plus clean P2 items applied).
- **Open P0/P1 count:** **0**.
- **Authoritative standards verified directly:** NOAA Tech. Memo. **NMFS-OPR-71** v3.0 (Oct 2024 PDF), **Southall et al. (2019)** + errata (`10.1578/AM.45.5.2019.569`), **Popper et al. (2014)**, **BSH** piling limit (`160 dB SEL_05 / 190 dB L_pk at 750 m`).
- **Media & Kaggle audit:** 29/29 Wikipedia links HTTP 200, 2/2 Kaggle Whale Challenge URLs HTTP 200, 8/8 YouTube oEmbed links HTTP 200 with exact `author_name` matches.
- **BibTeX audit:** 7 shared classics promoted to `bib/shared.bib`; **476 unique entries, 0 duplicate DOIs across `bib/*.bib`**.

---

## P0 Findings & Dispositions

| ID | Source | Location | Issue | Disposition |
|:---|:---|:---|:---|:---|
| B-P0-1 | Helium B | `chapters/15-...qmd:223` (PDF p. 381) | **Table 15.2** severe header collision: `SouthallSouthall(2019)` overlapped and `NOAA` crowded adjacent columns (`tbl-colwidths="[18,7,6,...]"` too narrow). | **FIXED:** Shortened column headers to `S19` / `N24` (defined in caption) and rebalanced `tbl-colwidths="[20,7,6,9,9,9,7,6,9,9,9]"`. Visually re-verified clean in PDF. |

---

## P1 Findings & Dispositions

| ID | Source | Location | Issue | Disposition |
|:---|:---|:---|:---|:---|
| A-P1-1 | Hydrogen A | `chapters/15-...qmd:169` | Outdated NOAA (2024) VHF generalized hearing range (`275 Hz–160 kHz` instead of `200 Hz–165 kHz` per NMFS-OPR-71 Table ES1/ES3). | **FIXED:** Updated to `$200\,\mathrm{Hz}\text{--}165\,\mathrm{kHz}$` noting expansion from Southall 2019 / NOAA 2018. |
| A-P1-2 | Hydrogen A | `chapters/15-...qmd:437-475` | Non-executed snippet advertised `pypam` without using it, imported unused `NOAA_2024_PARAMS`, and used stdlib-colliding `from code.ch15_... import`. | **FIXED:** Framed as `scipy` + Ch. 15 module workflow (noting `pypam`/`PAMGuide`), removed unused `NOAA_2024_PARAMS`, used `sys.path.insert(0, "code")`, and handled multi-channel WAVs. |
| A-P1-3 | Hydrogen A | `chapters/15-...qmd:348` | GCMD semantic mismatch: `ACOUSTIC VELOCITY` (sound speed) tagged on Particle Motion subsection. | **FIXED:** Replaced with `ACOUSTIC ATTENUATION/TRANSMISSION` (`025c1e31-1a97-4a30-a887-0b9a5127fd4d`). |
| B-P1-1 | Helium B | Ch. 14–15 Further Reading & prose | Doubled-author narrative citations (`Elemans et al. [@ch14_elemans2024]`, `Popper et al. [@ch15_popper2014]`, etc.). | **FIXED:** Converted narrative citations to suppress-author `[-@key]` across Ch. 14 & Ch. 15 Further Reading and Ch. 15 Popper prose. |
| B-P1-2 | Helium B | `Table 14.1` (PDF p. 344) | `Typi- / cal` awkward break and tight Col 2/3 gutter. | **FIXED:** Shortened header to `Source Level` and widened Col 2/3 (`tbl-colwidths="[15,16,18,26,25]"`). |
| B-P1-3 | Helium B | `Table 15.3` & `Table 15.6` (PDF pp. 383–384, 397–398) | Near-orphan 2-row table splits. | **FIXED:** Placed Quarto native `{{< pagebreak >}}` before `Table 15.3` and `Table 15.6` (and removed redundant `(\mathrm{dB})` from `Table 15.3` headers, already defined in caption) so both render cleanly intact on single pages. |
| B-P1-4 | Helium B | `fig15_southall_weighting_and_exposure.png` Panel (b) | Orange exposure curve crossed `"TTS"` in `"LF TTS Onset (168 dB)"`. | **FIXED:** Added white translucent `bbox` behind label and regenerated PNG. |

---

## P2 Findings & Dispositions

- **A-P2-1 (`14-...qmd:60`):** Distinguished weaker forward-leakage $p_0$ pulse from dominant forward-reflected $p_1$ pulse and internal reverberations $p_2, p_3, \dots$ in sperm whale bent-horn clicks. (**FIXED**)
- **A-P2-2 (`bib/ch15.bib:36`):** Added verified DOI `10.1578/AM.45.5.2019.569` to `ch15_southall2019errata`. (**FIXED**)
- **A-P2-3 (`code/ch14_bioacoustics_spectrogram_and_detector.py:331`):** Unused `band_mask` variable (**DEFERRED** — minor cleanup in Stage 8).
- **A-P2-4 (`15-...qmd:220`):** Added footnote documenting Southall (2019) Table 5 `PCA` constant `C = 1.50 dB` vs. analytical `1.26 dB`. (**FIXED**)
- **A-P2-5 (`15-...qmd:171`):** Capitalized `Weddell`. (**FIXED**)
- **B-P2-6 (`15-...qmd:367`):** Defined `Interm = Intermediate` in `Table 15.4` caption. (**FIXED**)
- **New `BUGS.md`:** Added `SRC-021` (truncated Crossref page range on `10.1578/AM.33.4.2007.411`) and extended `SRC-020` with `PCA` `1.50` vs. `1.2565 dB`.
- **Minor deferred polish (Stage 8):** Backticks inside Ch. 14 `opensoundscape`/`ketos` comments and `Table 14.2` `[Archival gap: ...]` parens; Ch. 14 orphaned Wikipedia subheading; `WIKI-017` URL slugs.
