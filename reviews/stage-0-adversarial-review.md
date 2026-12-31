# Stage 0b Multi-Model Adversarial Review (Preface, Ch. 00, KMS v25.5 & Governance Tooling)

**Date:** December 31, 2026  
**Models Used:**
- **Author:** `Gemini 4 Neon (High)`
- **Adversarial Reviewer A (Technical, Physics, GCMD KMS, Citations, Validator & Build):** `Gemini 4 Hydrogen (High)` (READ-ONLY)
- **Adversarial Reviewer B (Pedagogy, Completeness, Academic Style, LaTeX/PDF Safety, Media & `BUGS.md`):** `Gemini Helium (High)` (READ-ONLY)

**Summary Counts (Deduplicated):** **3 P0** · **9 P1** · **12 P2** (plus `GCMD-011` added to `BUGS.md`).

---

## P0 Findings & Dispositions

| ID | Source | Finding | Disposition |
|:---|:---|:---|:---|
| S0-P0-1 | Rev B | Quarto numbered `chapters/00-introduction-the-acoustic-ocean.qmd` as **Chapter 1** in HTML/PDF, creating an off-by-one mismatch against all prose references (`Ch. 00`, `Ch. 01–19`). | **FIXED**: Marked `# Introduction: The Acoustic Ocean {.unnumbered}` so `Ch. 01`–`Ch. 19` render as `1`–`19` cleanly. |
| S0-P0-2 | Rev A & B | `BUGS.md` `GCMD-003` truncated UUID `1e2a4882-d1e9-4e1a-a2a5-efc4491` (31 chars instead of 36) and omitted `MAMMALS >`. | **FIXED**: Corrected to `1e2a4882-d1e9-4e1a-a2a5-efc449133bf5` (`MAMMALS > CETACEANS > TOOTHED WHALES`). |
| S0-P0-3 | Rev A | `BUGS.md` `GCMD-009` falsely claimed `ARP` and `AZFP` have blank `Long_Name` strings. | **FIXED**: Removed `ARP`/`AZFP`, added `AIRGUN ARRAYS` and `SEISMIC REFLECTION PROFILERS`, and listed verified UUIDs for every entry. |

---

## P1 Findings & Dispositions

| ID | Source | Finding | Disposition |
|:---|:---|:---|:---|
| S0-P1-1 | Rev B | Unexpanded acronyms on first use (`dB`, `NASA GCMD`, `UUID` in `index.qmd`; `GPS L1`, `lidar`, `NASA GCMD`, `NetCDF`, `TGS` in Ch. 00). | **FIXED** across `index.qmd` and Ch. 00. |
| S0-P1-2 | Rev B | Beginner-to-expert ramp too steep in `index.qmd` L3 and Ch. 00 Section 1 (jargon before intuition). | **FIXED**: Added plain-language intuitive lead-ins and brief glosses (`1/e`, `dB`, `ionic relaxation`, `refraction`, `pH`). |
| S0-P1-3 | Rev B & A | Ch. 00 `Verified Wikipedia Companions` mislabeled Section 4 as `Observatories & Hydrophones` and left Cross-Cutting Themes unmapped. | **FIXED**: Re-mapped `Hydrophone` and `Ocean-bottom seismometer` to Taxonomy and added `Autonomous underwater vehicle`, `Cavitation`, `NetCDF`, `Spectrogram` to Cross-Cutting Themes. |
| S0-P1-4 | Rev B | PDF `Table 1.2` had colliding columns with zero horizontal gutter on pp. 17–18. | **FIXED**: Added explicit `{tbl-colwidths="[...]"}` directives to Ch. 00 tables and `index.qmd` roadmap table. |
| S0-P1-5 | Rev B | Rendered PDF bibliography ran inline with no `References` heading. | **FIXED**: Added `references.qmd` (`# References {.unnumbered}` + `::: {#refs} :::`) to `_quarto.yml`. |
| S0-P1-6 | Rev B | `index.qmd` roadmap did not surface per-part key people & companies, `seq=2` added topics, or `AGENTS.md`. | **FIXED**: Expanded `@tbl-roadmap`, noted offline vs. ecosystem snippet policy, and referenced `AGENTS.md`. |
| S0-P1-7 | Rev B | `Mansometry` (`dcYO-NmSHZE`) is an AI-generated edutainment channel; duplicate SOFAR coverage. | **FIXED**: Replaced with verified institutional videos **`EVNautilus`** (`tpbfKf0dan8`, 2023) and **`noaaBroll`** (`8ijaPa-9MDs`, 2016). |
| S0-P1-8 | Rev A | `scripts/fetch_gcmd_kms.py` used naive substring matching (`"IRIS"` matched `"AVIRIS"`). | **FIXED**: Switched to word-boundary regexes scoped appropriately by scheme. |
| S0-P1-9 | Rev A | `scripts/validate_book.py` lacked DataCite DOI fallback, YAML/tilde handling in glyph lint, and secret scanning on `LEDGER.md`/`AGENTS.md`/`_quarto.yml`. | **FIXED** in `scripts/validate_book.py`. |

---

## P2 Findings & Dispositions

- **Ch. 00 & `index.qmd`:** Aligned `a = 0.0127 m^-1` (`0.055 dB m^-1`); tightened `"more than six orders of magnitude"` for VLF vs. 100 Hz; disambiguated `Janus` ADCP geometry vs. `NATO JANUS` comms standard; clarified active biosonar vs. passive monitoring of vocalizations; clarified scientific array formats (`NetCDF`, `HDF5`) vs. cloud-native `Zarr`; softened informal phrases (`"hand-waving"`, `"most transparent"`); broke dense standards sentence into clean bullets. **FIXED.**
- **`BUGS.md`:** Corrected `IS/IMO` label (`GCMD-008`), added scheme to `GCMD-001`, noted sample UUIDs in `GCMD-010`, and added `GCMD-011` (`LADCP` misplaced, sounder split, `ECHO SOUNDERS` dup long name, `ELECTRICIAL` typo). **FIXED.**
