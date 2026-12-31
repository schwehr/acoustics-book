# AGENTS.md — Operational Governance for *Underwater Acoustics*

This repository contains the academic reference book ***Underwater Acoustics: Physics, Systems, Marine Bioacoustics, Subsea Geophysics, and Quiet Platforms***, covering the full breadth of passive and active underwater acoustics from beginner intuition to expert engineering, mathematics, hardware, modeling, software, Kaggle benchmarks, NASA GCMD KMS v25.5 verification snapshots, `BUGS.md`, and multi-model adversarial review logs.

Every AI agent and contributor operating in this repository **MUST** obey the following rules.

---

## 1. Mandatory `LEDGER.md` JSONL Protocol

`LEDGER.md` is an append-only **JSON Lines (`.jsonl`)** audit log recording every prompt, deep topic analysis, architectural decision, subagent prompt, primary-source research verification, draft, adversarial review, remediation, verification, and git commit.

### Format Rules
1. **Strict JSONL only**: Every non-empty line in `LEDGER.md` MUST be a single valid JSON object on one line. Do **not** add Markdown headings, prose, or code fences (` ``` `) to `LEDGER.md`.
2. **Required schema** for every entry:
   ```json
   {"seq":1,"timestamp":"2026-12-31T09:00:00Z","stage":"stage-0a","type":"user_prompt","actor":"user","model":"human","summary":"...","details":{}}
   ```
   - `seq` (int): Strictly contiguous `1, 2, 3, ...`.
   - `timestamp` (str): ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
   - `stage` (str): Construction stage (`stage-0a`, `stage-0b`, `stage-1`, ..., `stage-8`).
   - `type` (str): One of `user_prompt`, `decision`, `topic_analysis`, `subagent_prompt`, `research`, `draft`, `adversarial_review`, `remediation`, `verification`, `commit`.
   - `actor` (str): `user`, `coordinator`, or the subagent role name.
   - `model` (str): Exact model identifier used (e.g., `human`, `Gemini 4 Neon (High)`, `Gemini 4 Hydrogen (High)`, `Gemini Helium (High)`). Never log generic placeholders like `"agent"` or `"coordinator"` for `draft`, `adversarial_review`, or `remediation` entries.
   - `summary` (str): Concise one-line description.
   - `details` (object): Structured metadata (files touched, findings count, verification metrics, commit message).
3. **Single-writer rule**: Parallel subagents MUST NOT edit `LEDGER.md`, `BUGS.md`, `references.bib`, or `_quarto.yml` directly. Only the coordinator appends to `LEDGER.md` via:
   ```bash
   python3 scripts/append_ledger.py --stage <stage> --type <type> --actor <actor> --model <model> --summary "<summary>" --details '<json>'
   ```
4. **Validation**: Before every commit, validate `LEDGER.md` with:
   ```bash
   jq -e . LEDGER.md > /dev/null && python3 scripts/append_ledger.py --validate-only
   ```

---

## 2. Multi-Model Adversarial Review Requirement

1. **No self-review**: No stage may be reviewed solely by the model that drafted it.
2. **At least two distinct LLM models per stage**: Every stage (`stage-0b` through `stage-8`) must undergo parallel, **read-only** adversarial review by at least two subagents running on **different** LLM models from the author:
   - **Authoring model**: `Gemini 4 Neon (High)`
   - **Reviewer A (Technical, Physics, Math, Hardware, Standards, Code, Citations & GCMD KMS Adversary)**: `Gemini 4 Hydrogen (High)` (READ-ONLY)
   - **Reviewer B (Pedagogy, Completeness, Academic Style, LaTeX/PDF Safety, Media/Kaggle & `BUGS.md` Adversary)**: `Gemini Helium (High)` (READ-ONLY)
3. **Review artifacts**: Consolidated findings and dispositions are written by the coordinator to `reviews/stage-<N>-adversarial-review.md` and logged in `LEDGER.md`.
4. **Blocking severity rule**: All **P0** (critical factual/math/build/broken-link/invalid-GCMD-UUID errors) and **P1** (major omissions, unexplained jargon, missing subsection GCMD keywords, or structural inconsistencies) findings MUST be remediated and re-verified before committing the stage.

---

## 3. NASA GCMD Keywords Per Subsection (KMS v25.5 Verified)

1. The NASA GCMD Keyword Viewer at `https://gkv-keyword.earthdatacloud.nasa.gov/` is a React SPA whose valid deep-link pattern is:
   `https://gkv-keyword.earthdatacloud.nasa.gov/scheme/<scheme>/<uuid>`
   Because the SPA returns HTTP 200 for *every* path, HTTP 200 alone does not prove validity.
2. All GCMD `(scheme, uuid)` pairs MUST be queried from the live KMS v25.5 snapshot in `data/gcmd/index.json` (run `python3 scripts/fetch_gcmd_kms.py` first if `data/gcmd/index.json` is not yet present locally; `data/gcmd/` is gitignored) using:
   ```bash
   python3 scripts/gcmd_lookup.py --scheme <scheme> "<regex>"
   ```
   Never invent, guess, or recall GCMD UUIDs from memory.
3. Every leaf content section/subsection (every `###` subsection, and every `##` section without `###` children, excluding `## Further Reading, Wikipedia, and Video Resources`) in every chapter (Ch. 00–19) and Appendices A–D MUST end with:
   ```markdown
   **NASA GCMD Keywords:** [LABEL 1](https://gkv-keyword.earthdatacloud.nasa.gov/scheme/<scheme>/<uuid>) · [LABEL 2](https://gkv-keyword.earthdatacloud.nasa.gov/scheme/<scheme>/<uuid>) · [LABEL 3](https://gkv-keyword.earthdatacloud.nasa.gov/scheme/<scheme>/<uuid>)
   ```
   Include at least **2** (typically 3–6) verified GKV links per leaf section/subsection.
4. `scripts/validate_book.py` enforces both presence and exact `(scheme, uuid)` membership in `data/gcmd/index.json`.

---

## 4. Mandatory `BUGS.md` Logging

Whenever research, authoring, code testing, or adversarial review uncovers a verified defect, discrepancy, deprecation, or gap in:
1. **NASA GCMD Keywords & Infrastructure** (misclassifications, Unicode typos, stale viewer URLs, duplicate/missing entries),
2. **Proposed New Keywords to Add to NASA GCMD** (verified absent from `data/gcmd/index.json`),
3. **Wikipedia Entries** (factual errors, outdated claims, missing distinctions vs. primary literature),
4. **Primary & Agency Source Material** (errata, dead/moved URLs, conflicting specs across manuals/standards), or
5. **Software, Cloud Catalogs & Datasets** (bugs, API quirks, format ambiguities, deprecated repositories),

subagents report them with exact URLs/UUIDs/evidence to the coordinator, who records them in the corresponding section of `BUGS.md`.

---

## 5. Primary References, Pedagogy, Epistemic Standards, and LaTeX/PDF Safety

1. **Authoritative primary sources**: Cite peer-reviewed papers, foundational textbooks (Urick, Kinsler & Frey, Jensen et al., Lurton, Medwin & Clay, Simmonds & MacLennan, Jackson & Richardson, Au & Hastings, Yilmaz, Sheriff & Geldart, Ainslie, Burdic), and standards (ISO 18405:2017, ISO 17208-1/2/3, ANSI/ASA S1.20 & S12.64, IEC 60565, ICES CRR 209, DNV Silent Class, IMO MEPC.1/Circ.833 & Circ.906, IHO S-44 6th Ed., NATO ANEP-87 JANUS, NOAA/NMFS 2018 & 2024 Acoustic Guidance, Southall et al. 2019). **Never** cite Wikipedia, blogs, or secondary news sites as primary evidence.
2. **Epistemic honesty & archival gaps**: Never fabricate specifications or DOIs. If a proprietary detail is absent from public primary documentation, write `[Archival gap: not reported in public primary documentation]`.
3. **Beginner-to-expert pedagogy**: Open every major technical domain with a jargon-free, first-principles primer before equations or hardware specs. Place heavy mathematical derivations in `::: {.callout-note collapse="true"}` ("Mathematical Deep Dive") callouts. Expand every acronym on first use per chapter, define every equation symbol with SI units (and ISO 18405 reference units, e.g., $\mathrm{dB\ re\ } 1\,\mu\mathrm{Pa}$) immediately beneath each equation, and register terms in Appendix E.
4. **LaTeX PDF glyph-drop prevention**: Never write `\mathrm{\mu ...}` (LuaLaTeX Latin Modern drops `\mu` inside `\mathrm{}`). Always write `\,\mu\mathrm{Pa}`, `\,\mu\mathrm{m}`, `\,\mu\mathrm{s}`. Never place raw Unicode Greek letters (`μ`, `ρ`, `θ`, `λ`, `Δ`, `Ω`, `α`, `β`, `γ`, `σ`, `ω`, `φ`, `π`) outside fenced code blocks; use LaTeX math mode. Escape literal currency dollar signs (`\$` or write `USD ...`). Escape `%` and `&` outside math/tables.
5. **Zero grounding redirect URLs**: Never write `vertexaisearch.cloud.google.com/grounding-api-redirect/...` into any file. Always resolve and cite canonical URLs.
6. **Every chapter/appendix media block**: `index.qmd`, every chapter (Ch. 00–19), and Appendices A–D MUST end with `## Further Reading, Wikipedia, and Video Resources` containing:
   - At least **2 scholarly primary citations** (`[@key]`),
   - **Section-mapped verified `https://en.wikipedia.org/wiki/...` links** (**3+** for Ch. 01–19, **2+** for `index.qmd`, Ch. 00, App. A–D), and
   - At least **1** (target 2–3) verified `https://www.youtube.com/watch?v=...` link (verified via YouTube oEmbed, annotated with exact oEmbed `author_name` and year).
7. **Bibliography workflow**: Authors write per-chapter BibTeX files in `bib/chXX.bib` (or `bib/appX.bib`). Only the coordinator runs `python3 scripts/merge_bib.py` to compile `references.bib`.

---

## 6. Code, Data, and Security Hygiene

1. **Offline-runnable examples**: All executable scripts in `code/` MUST use only Python stdlib + `numpy` + `scipy` + `matplotlib`, run cleanly offline, generate PNG figure(s) in `figures/`, and pass physics/invariant unit tests in `tests/test_code_examples.py` via `pytest -v`.
2. **Ecosystem snippets**: For external libraries not installed in the base environment (`gsw`, `arlpy`, `echopype`, `obspy`, `segyio`, `dolfyn`, `opensoundscape`, `ketos`, `PyRAM`, `MB-System`, `Devito`), include idiomatic, API-accurate examples in non-executed fenced code blocks clearly labeled with install requirements.
3. **Secret hygiene**: Never commit real or example AWS access keys (`AKIA...`), Google API keys (`AIza...`), or OAuth tokens (`ya29...`).
4. **Incremental `_quarto.yml`**: Only list chapters and appendices in `_quarto.yml` that already exist on disk.

---

## 7. Commit Discipline

Commit at every logical stage (`stage-0a`, `stage-0b`, `stage-1`, ..., `stage-8`) only after:
1. Merging bibliographies (`python3 scripts/merge_bib.py`),
2. Running `python3 scripts/validate_book.py --stage <N> --check-urls`,
3. Running `pytest -v`,
4. Completing and remediating the dual-model adversarial review (zero open P0/P1),
5. Rendering HTML + PDF cleanly (`quarto render`), and
6. Recording stage events in `LEDGER.md` and validating with `jq -e . LEDGER.md > /dev/null && python3 scripts/append_ledger.py --validate-only`.
