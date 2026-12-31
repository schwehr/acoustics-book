# Stage 2 Multi-Model Adversarial Review (Part II: Chapters 4–5)

**Date:** December 31, 2026  
**Models Used:**
- **Authors:** `Gemini 4 Neon (High)`
- **Adversarial Reviewer A (Technical, Physics, Math, Hardware, Standards, Code, Citations & GCMD KMS):** `Gemini 4 Hydrogen (High)` (READ-ONLY)
- **Adversarial Reviewer B (Pedagogy, Completeness, Style, LaTeX/PDF Visual Safety, Media & `BUGS.md`):** `Gemini Helium (High)` (READ-ONLY)

**Summary Counts (Deduplicated):** **1 P0** · **7 P1** · **10 P2** (plus `GCMD-017` and `SRC-009..010` added to `BUGS.md`).

---

## P0 Findings & Dispositions

| ID | Source | Finding | Disposition |
|:---|:---|:---|:---|
| S2-P0-1 | Rev B | PDF `Table 4.1` column collisions (`Terfenol-D`, `Galfenol`, and `PMN-PT` overlapped adjacent columns on PDF p. 95). | **FIXED**: Moved inline units into column header/caption, widened cols 2 & 4 (`[18,14,11,13,13,8,23]`), and re-rendered. |

---

## P1 Findings & Dispositions

| ID | Source | Finding | Disposition |
|:---|:---|:---|:---|
| S2-P1-1 | Rev A | Ch. 5 Worked Example 1 stated `$R_{\max} \approx 13.5\,\mathrm{km}$` (exact root is **`13.7 km`**) and `"nearly 24 dB"` below noise-limited curve at `2 km` (exact gap is **`27.8 dB`, "nearly 28 dB"**). | **FIXED** in Ch. 5 L110. |
| S2-P1-2 | Rev B | Ch. 5 missing blank line before `- Active` collapsed both Worked Example 1 bullets inline. | **FIXED** in Ch. 5. |
| S2-P1-3 | Rev B | Ch. 5 Eq. (5.10) wrapped its equation number onto a separate line below. | **FIXED**: Split into two-line `aligned` block. |
| S2-P1-4 | Rev B | Ch. 5 `Table 5.5` tight gutter on `Sonobuoys` row (`10 Hz–10 kHz` nearly touched `Patrol`). | **FIXED**: Rebalanced `tbl-colwidths="[18,10,16,15,21,20]"`. |
| S2-P1-5 | Rev B | Unexpanded acronyms / undefined symbols (`ppm`, `MBES`, `k_opt`, `X_1`, `\omega_0`, `Z_c` mechanical vs specific, `Dstl`/`DSTL`). | **FIXED** across Ch. 4 and Ch. 5. |
| S2-P1-6 | Rev B | Ch. 5 `Further Reading` omitted Wikipedia notes for `Passive Sonar Spectral Analysis` (`WIKI-007`) and `Key People, Companies, and Research Institutions`. | **FIXED**: Added `WIKI-007` note + `Spectrogram` and `Kongsberg Maritime`/`NRL` links. |
| S2-P1-7 | Rev B | Minor `Table 4.2` orphan row on PDF p. 98 (noted after `Table 4.1` compaction; monitor in Stage 8 print polish). | **ACKNOWLEDGED / DEFERRED** to Stage 8 pagination pass. |

---

## P2 Findings & Dispositions

- **Ch. 4:** Corrected PVDF `d_h` sign convention (`|d_h| ≈ 15–20`); distinguished lossless $f_p = 34.86\,\mathrm{kHz}$ from lossy $|Z|_{\max}$ peak $f_n = 35.24\,\mathrm{kHz}$; clarified KLM mechanical $Z_c$ and normalized `sinc`; clarified NRL USRD detachment hosted at NUWC Newport; fixed nested parens around `Butler and Sherman (2016) / Sherman and Butler (2007)`. **FIXED.**
- **Ch. 5:** Added $e^{-i\omega t}$ vs $e^{+j\omega t}$ sign-convention note on ULA steering vector; clarified Albersheim auxiliary variable `B` vs bandwidth; glossed Hilbert transform and squared vs linear envelope; widened `Table 5.4` col 5 (`No (pseudospectrum)`); fixed nested parens in `Table 5.6`. **FIXED.**
- **`BUGS.md`:** Added `GCMD-017` (`SONOBUOYS`/`SOSUS`/`CALIBRATION`/blank `Long_Name`) and `SRC-009..010` (Crossref `Woollett 1968` & `Taylor 1955` errors). **FIXED.**
