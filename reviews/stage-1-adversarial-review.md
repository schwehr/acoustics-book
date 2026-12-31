# Stage 1 Multi-Model Adversarial Review (Part I: Chapters 1–3)

**Date:** December 31, 2026  
**Models Used:**
- **Authors:** `Gemini 4 Neon (High)`
- **Adversarial Reviewer A (Technical, Physics, Math, Code, Citations & GCMD KMS):** `Gemini 4 Hydrogen (High)` (READ-ONLY)
- **Adversarial Reviewer B (Pedagogy, Completeness, Style, LaTeX/PDF Safety, Media & `BUGS.md`):** `Gemini Helium (High)` (READ-ONLY)

**Summary Counts (Deduplicated):** **5 P0** · **10 P1** · **13 P2** (plus `SRC-005` added to `BUGS.md`).

---

## P0 Findings & Dispositions

| ID | Source | Finding | Disposition |
|:---|:---|:---|:---|
| S1-P0-1 | Rev B | PDF Table 2.1 header collision (`∂c/∂S` unit string overlaps `∂c/∂z`). | **FIXED**: Moved derivative units to caption and rebalanced `tbl-colwidths`. |
| S1-P0-2 | Rev B | PDF Table 2.2 row collision (`Mackenzie` accuracy overlaps `9-term deep fit`). | **FIXED**: Moved `m s⁻¹` into header, abbreviated IPTS-48, rebalanced `tbl-colwidths`. |
| S1-P0-3 | Rev B | PDF Table 2.3 triple-column collision across CTD/SVP/MVP rows. | **FIXED**: Moved units into headers, condensed cells, added SI `m s⁻¹` equivalents for knots. |
| S1-P0-4 | Rev B | PDF Table 3.2 header collision (`Hz⁻¹` collides into `Signatures`). | **FIXED**: Shortened header to `Level (dB PSD)` with full ISO 18405 unit in caption and widened column. |
| S1-P0-5 | Rev A & B | 13 foundational references duplicated under chapter-prefixed keys across `bib/index.bib` and `bib/ch00..03.bib` (causing spurious `Jensen et al. 2011d`, `Ainslie 2010d`, `Wenz 1962b`, plus Lurton ISBN mismatch). | **FIXED**: Extracted 13 canonical entries into `bib/shared.bib`, removed duplicates (98 → 78 unique entries), harmonized Lurton print ISBN `978-3-540-78480-7`, and rewrote citations across `index.qmd` and Ch. 0–3. |

---

## P1 Findings & Dispositions

| ID | Source | Finding | Disposition |
|:---|:---|:---|:---|
| S1-P1-1 | Rev A | `arlpy.uwapm.compute_transmission_loss()` returns complex pressure DataFrame, not dB TL. | **FIXED**: Added `tloss_db = -20.0 * np.log10(np.abs(tloss))` in Ch. 3 snippet. |
| S1-P1-2 | Rev A | Ch. 3 `@tbl-ch03-people` wrote `George R. Garrison` instead of **`Gerald R. Garrison`**. | **FIXED** in Ch. 3. |
| S1-P1-3 | Rev A | Ch. 2 Wood's equation prose stated `359 m/s` at $\chi = 10^{-3}$ ($P_0 = 101{,}325\,\mathrm{Pa}$); exact value is **`361 m/s`**. | **FIXED** in Ch. 2. |
| S1-P1-4 | Rev B | Unexpanded acronyms in Ch. 3 Table 3.1 (`FEM`, `SEM`, `FDTD`, `RAM`, `OASES`). | **FIXED** in Table 3.1 and caption. |
| S1-P1-5 | Rev B | Unexplained `Np` (neper) unit in Ch. 1 L414. | **FIXED** with plain-language definition ($1\,\mathrm{Np} \approx 8.686\,\mathrm{dB}$). |
| S1-P1-6 | Rev B | Undefined symbol $\mu_{\mathrm{rel}}$ in Ch. 2 TEOS-10 identity. | **FIXED** with definition and mass-fraction units. |
| S1-P1-7 | Rev B | Steep jargon jumps in Ch. 1 §§1.1.2/1.4.2/1.4.3 (`Fourier synthesis`, shear waves/traction, `tortuosity`). | **FIXED** with intuitive lead-ins and glosses. |
| S1-P1-8 | Rev B | Missing glosses for `Sturm–Liouville` and `Bragg` scattering in Ch. 3. | **FIXED** in Table 3.1 caption and §3.4.1 (with Minnaert cross-ref to Ch. 2). |
| S1-P1-9 | Rev B | Missing explicit SI units for $I_r$/$\Pi$ (Ch. 1 L154) and $\kappa_{\mathrm{ray}}$ (Ch. 2 L307). | **FIXED**. |
| S1-P1-10 | Rev B | Ch. 3 omitted commercial acoustic modeling/monitoring firms. | **FIXED**: Added commercial industry paragraph (HLS Research, JASCO Applied Sciences, BMT, TNO, COMSOL). |

---

## P2 Findings & Dispositions

- **Ch. 1:** Expanded `TOPAS`; replaced `AMBIENT NOISE` / `TOTAL AMBIENT NOISE` GCMD tags on ISO 18405 sections with `ACOUSTIC VELOCITY` / `OCEAN PRESSURE`. **FIXED.**
- **Ch. 2:** Added `Wayne D. Wilson` to Key People; removed dead-code overwritten `T_arc` lines in `code/ch02_sound_speed_equations.py`. **FIXED.**
- **Ch. 3:** Updated `f_2 = 75.9 kHz` (from `76.0`), harmonized seawater impedance to `1.54e6` / `~3,700×`, clarified `Johnson–Nyquist (fluctuation–dissipation) theorem`, replaced `BIOLOGICAL AMBIENT NOISE` GCMD tag on anthropogenic shipping section with `PHYSICAL AMBIENT NOISE`. **FIXED.**
- **`BUGS.md`:** Added `SRC-005` (`leroy2009` erratum page-range typo `2774--2783` vs `2774--2782`). **FIXED.**
- **Deferred optional visual polish:** `fig02` Panel (a) legend slight curve pass-behind and minor Table 1.2/3.1 hyphenation polish (tracked for Stage 8 final visual pass).
