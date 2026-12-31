# BUGS.md — Verified Defects, Discrepancies, and Proposed NASA GCMD Additions

This document logs verified issues discovered during the research, authoring, code testing, and multi-model adversarial review of ***Underwater Acoustics: Physics, Systems, Marine Bioacoustics, Subsea Geophysics, and Quiet Platforms***. All entries are anchored to verifiable evidence (full UUIDs, URLs, API responses, software versions, or primary standards/documents) as of December 31, 2026.

*Snapshot reference:* NASA GCMD Keyword Management System (KMS) **Keyword Version 25.5** (scheme revision fetched via `https://cmr.earthdata.nasa.gov/kms/`).

---

## 1. NASA GCMD Keyword & Infrastructure Defects

| ID | Scheme | UUID / Endpoint | Defect Description | Evidence / Observed Value | Suggested Fix |
|:---|:---|:---|:---|:---|:---|
| GCMD-001 | Infrastructure (Redirect) | `https://gcmd.earthdata.nasa.gov/KeywordViewer/scheme/<scheme>/<uuid>` | **Path-stripping HTTP 301 redirect**: Legacy viewer deep links issue `301 Moved Permanently` to `https://gkv-keyword.earthdatacloud.nasa.gov/`, dropping `/scheme/<scheme>/<uuid>`. | Verified via `curl -sSI` on `80d79c7e-6c64-4ada-bfcc-4093969758a5` (Dec 31, 2026): `HTTP/1.0 301 Moved Permanently` → `Location: https://gkv-keyword.earthdatacloud.nasa.gov/`. | Preserve request URI path in redirect rule (`301` to `https://gkv-keyword.earthdatacloud.nasa.gov/scheme/<scheme>/<uuid>`). |
| GCMD-002 | Infrastructure (KMS API) | `https://cmr.earthdata.nasa.gov/kms/concepts/concept_scheme/sciencekeywords?format=json` | **Stale legacy viewer URL emitted by KMS API**: JSON `"viewer"` field emits `https://gcmd.earthdata.nasa.gov/KeywordViewer/scheme/all` rather than the active `gkv-keyword.earthdatacloud.nasa.gov` SPA host. | Observed via live `curl` to KMS API (`keywordVersion: 25.5`, Dec 31, 2026). | Update KMS serializers to emit `https://gkv-keyword.earthdatacloud.nasa.gov/scheme/...`. |

---

## 2. Proposed New Keywords to Add to NASA GCMD

*To be populated from the live KMS v25.5 underwater-acoustics coverage audit in Stage 0b and expanded in Stages 1–7.*

| ID | Proposed Scheme | Proposed Hierarchy | Proposed Short_Name / Term | Proposed Long_Name | Rationale & Primary Reference |
|:---|:---|:---|:---|:---|:---|

---

## 3. Wikipedia Entry Issues

*Verified factual errors, outdated technical claims, or missing distinctions relative to primary literature and standards.*

| ID | Wikipedia Page / URL | Issue Description | Primary Reference Counter-Evidence | Status |
|:---|:---|:---|:---|:---|

---

## 4. Primary & Agency Source Material Issues

*Errata, dead/moved URLs, conflicting specifications across manuals, handbooks, or standards.*

| ID | Source / URL / Document | Issue Description | Evidence / Observed Value | Notes |
|:---|:---|:---|:---|:---|

---

## 5. Software, Cloud Catalog & Dataset Issues

*Verified bugs, API quirks, format ambiguities, deprecated buckets/endpoints, or dataset discrepancies.*

| ID | Software / Format / Dataset | Version / Endpoint | Issue Description | Workaround / Notes |
|:---|:---|:---|:---|:---|
