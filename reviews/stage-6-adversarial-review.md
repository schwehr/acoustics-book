# Stage 6 Adversarial Review — Part VI (Chapters 16–19)

**Stage:** `stage-6` (Part VI: Quiet Platforms, Ship Noise Standards, Open Software / Kaggle ML, and People/Chronology)
**Authoring Model:** `Gemini 4 Neon (High)`
**Reviewer A (Technical, Physics, Math, Standards, Code, Citations & GCMD KMS — Read-Only):** `Gemini 4 Hydrogen (High)` (`d6fe6c88-4060-4e7f-8e77-986c9410bf8a`)
**Reviewer B (Pedagogy, Style, Visual PDF, Media/Kaggle & `BUGS.md` — Read-Only):** `Gemini Helium (High)` (`f07f7566-011b-4007-8579-3747a1b17ee2`)
**Date:** 2026-12-31

---

## Summary Disposition

| Severity | Reviewer A | Reviewer B | Total | Remediated | Open |
|:---|:---:|:---:|:---:|:---:|:---:|
| **P0 (Blocking)** | 1 | 1 | 2 | 2 | 0 |
| **P1 (Major)** | 4 | 6 | 10 | 10 | 0 |
| **P2 (Minor / Polish)** | 3 | 6 | 9 | 8 | 1* |

*\*One minor P2 (`fig18` Panel a rounded vs. unrounded `ΔAUC` note + page-break orphan GCMD tokens / hyphenation polish) noted below for Stage 8 polish pass.*

---

## Findings & Exact Remediation

### P0 — Critical / Blocking (2/2 Fixed)
1. **A-P0-1 (`tests/test_code_examples.py` `test_ch16` API mismatch):** Test referenced guessed dict/function names (`c_ms`, `rho_kgm3`, `platform_self_noise_psd`, `bubble_sweepdown_attenuation_db_per_m`).
   - **Disposition:** **FIXED** — updated to actual API (`c_p`, `rho`, `platform_self_noise_psd_db`, `bubble_layer_attenuation_db_per_m`); `pytest -v` passes 22/22.
2. **B-P0-1 (`chapters/17:20`, PDF p. 434 — dropped `\mu` inside `\mathbf{...}`):** `\mathbf{186.9\,\mathrm{dB\ re\ }1\,\mu\mathrm{Pa\,m}}` rendered in LuaLaTeX Latin Modern Math as `186.9 dB re 1 Pa m` (120 dB unit error!). Repo-wide regex scan confirmed zero other `\mathbf|mathit|mathsf|mathtt|boldsymbol` containing `\mu`.
   - **Disposition:** **FIXED** — changed to `**$L_S \approx 170.9 + 16.0 = 186.9\,\mathrm{dB\ re\ }1\,\mu\mathrm{Pa\,m}$**`.

### P1 — Major (10/10 Fixed)
1. **A-P1-1 (`chapters/07:342` — Martin Klein birth year contradiction):** Ch. 7 said `(b. 1939)` vs. Ch. 19 `(b. 1941)` (verified April 5, 1941).
   - **Disposition:** **FIXED** — updated `chapters/07` to `(b. 1941)`.
2. **A-P1-2 (`chapters/06:429` — QPS/Saab acquisition year contradiction):** Ch. 6 said `in 2011` vs. Ch. 19 `in 2012`.
   - **Disposition:** **FIXED** — updated `chapters/06` to `in 2012`.
3. **A-P1-3 (`chapters/16:195,234,364` — Acoustic-window TL arithmetic):** Verified directly via `code/ch16_platform_self_noise_and_window.py`: `Steel_10mm` @ 12 kHz is **`6.70 dB` one-way / `13.40 dB` two-way** (not `8.7 / 17.4 dB`); `Ti_4mm` @ 100 kHz is **`11.24 dB` one-way / `22.48 dB` two-way** (not `10.7 / 21.4 dB`).
   - **Disposition:** **FIXED** — updated lines 195, 234, and 364 (`>6.7\,\mathrm{dB}` above 12 kHz).
4. **A-P1-4 (`chapters/17:177,409` — ISO 17208-2 rational correction arithmetic):** Verified in Python for $d_s = 6.0\,\mathrm{m}$: $15\,\mathrm{Hz}$ ($kd_s = 0.3770$) gives **`+8.48 dB` (`+8.5 dB`)**, $10\,\mathrm{Hz}$ ($kd_s = 0.2513$) gives **`+12.00 dB` (`+12.0 dB`)** (was `+8.4 / +11.8 dB`).
   - **Disposition:** **FIXED** — updated lines 177 and 409.
5. **B-P1-1 (`chapters/16:368`, PDF p. 430 — clipped `.py` filename overflow):** Inline monospace `` `code/ch16_platform_self_noise_and_window.py` `` protruded off the right margin.
   - **Disposition:** **FIXED** — shortened lead-in so filename wraps cleanly to its own line inside the margin.
6. **B-P1-2 (`chapters/17:130,140`, PDF pp. 440–441 — Table 17.1 header collision):** Col 5 `(dB re 1 μPa m)` collided with Col 6 `Primary Acoustic Drivers` on both pages.
   - **Disposition:** **FIXED** — shortened Col 5 header to `Monopole $L_S$ ($\mathrm{dB}$)` (reference unit already stated in caption) and widened Col 5 to `18%` (`[17,10,10,15,18,30]`).
7. **B-P1-3 (`chapters/16:163,166,172`, PDF pp. 415–416 — Table 16.2 right-edge overflow):** Monospace `[Archival gap: ... documentation]` overflowed past right rule.
   - **Disposition:** **FIXED** — rendered italic proportional text and widened Col 6 to `21%` (`[15,13,19,16,16,21]`).
8. **B-P1-4 (`chapters/16:343,346,348,352`, PDF pp. 427–428 — Table 16.4 Col 3–5 collisions):** `6–12 months` touched `PAM`; tight spacing on HUGIN/Autosub rows.
   - **Disposition:** **FIXED** — compact units (`3–6 km`, `1.5–6 km`, `2–3 mo`, `6–12 mo`) and widened Cols 3–4 (`[15,15,16,14,18,22]`).
9. **B-P1-5 (`chapters/18:73,78,80`, PDF pp. 469–470 — Table 18.3 overflow & collision):** `OSOceanAcoustics)` overflowed right edge; `(pyRSKtools)` touched Col 5.
   - **Disposition:** **FIXED** — removed redundant `(formerly OSOceanAcoustics)` (kept in prose line 82) and adjusted widths to `[16,35,12,16,21]`.
10. **B-P1-6 (`chapters/17:242,442–445`, PDF pp. 448, 459 — doubled author-year citations):** `Ronald B. Mitson (Mitson 1995)` and Further Reading `[@key]` doubles.
    - **Disposition:** **FIXED** — converted named-author citations to `[-@key]`.

### P2 — Minor / Polish
- **A-P2-1 (`chapters/16:17`):** Clarified `NL_amb` as `"omnidirectional ocean ambient noise spectral level"` (since `-DI` is explicit). **FIXED.**
- **A-P2-2 (`chapters/19:259,279,323,325,338,352`):** Added `MEPC.1/Circ.906` issuance `August 2023; Rev.1 November 2024` consistency notes. **FIXED.**
- **A-P2-3 (`BUGS.md:44`, `GCMD-032`):** Expanded truncated UUIDs verified from `scripts/gcmd_lookup.py`: `NO/MF/IMR` → `dbecea67-e94d-4b75-a329-3886252894ed`; `NO/NMDC/IMR` → `8c0f4a9c-b503-4943-89a7-d2d0e4d40a0c`. **FIXED.**
- **B-P2-2 (meta-language leaks):** Cleaned `chapters/18:133` (`≤ 72 characters`), `chapters/18:280` (`verified live HTTP 200 on GET` → `links verified December 2026`), and `chapters/19:247` (`proposed for BUGS.md` → `logged under PROP-034 in BUGS.md`). **FIXED.**
- **B-P2-3 (`fig16` Panel b legend & caption math):** Adjusted `ax1.legend` fontsize/anchor in `code/ch16_platform_self_noise_and_window.py` to keep the Buoyancy Glider trace clear; converted `fig16` caption ASCII (`rho-c`, `beta_v`, `1e-6`) to math mode. **FIXED.** *(Deferred minor note on `fig18` Panel a rounded vs. unrounded `ΔAUC` display to Stage 8.)*
- **B-P2-4 (minor eq/table wraps):** Tightened Eq. 16.3 spacing to keep `(16.3)` on one line; shortened Table 18.9 Col 5 header `Test Accuracy` → `Acc.`. **FIXED.** *(Minor hyphenation & GCMD line page-break tuning deferred to Stage 8.)*
- **B-P2-5 (first-use acronyms):** Expanded `Glass-Reinforced Plastic (GRP)` (`ch16:196`), `Det Norske Veritas (DNV)` (`ch17:7`), `High Precision Acoustic Positioning (HiPAP)` (`ch19:164`), and `Intruder Detection Sonar (IDS)` (`ch19:178`). **FIXED.**
- **B-P2-6 (Ch. 19 date nuances):** Added `orig. 1827` to Colladon & Sturm (`ch19:300`) and `Ed. 6.0.0, 2020; Ed. 6.1.0, 2022` to IHO S-44 (`ch19:336`). **FIXED.**

---

## Verified Clean Checks (Both Reviewers)
- GCMD KMS v25.5: 100% leaf coverage across Ch. 16–19, 0 missing/invalid UUIDs, explicit homonym warnings (`IS/IMO`, `TGS`).
- Live URL checks: 16/16 YouTube oEmbed OK (exact `author_name` + year); 6/6 Kaggle URLs HTTP 200 live; 0 grounding redirects; 0 secrets.
- Bibliography: 570 unique entries across 21 `.bib` files, 0 duplicate DOIs.
- Code & pytest: `code/ch16`–`ch18` run offline; `pytest -v` 22/22 pass; all non-executed snippets fit within PDF code-box margins (`<= 72` chars).
- Cross-chapter M&A & historical consistency verified across Kongsberg Discovery/Maritime, Exail, Viridien/CGG, TGS–PGS, Earth Sciences NZ, General Oceans/Klein, QPS/Saab, Martin Klein, and Seabed 2030.
