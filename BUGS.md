# BUGS.md — Verified Defects, Discrepancies, and Proposed NASA GCMD Additions

This document logs verified issues discovered during the research, authoring, code testing, and multi-model adversarial review of ***Underwater Acoustics: Physics, Systems, Marine Bioacoustics, Subsea Geophysics, and Quiet Platforms***. All entries are anchored to verifiable evidence (full UUIDs, URLs, API responses, software versions, or primary standards/documents) as of December 31, 2026.

*Snapshot reference:* NASA GCMD Keyword Management System (KMS) **Keyword Version 25.5** (scheme revision fetched via `https://cmr.earthdata.nasa.gov/kms/`).

---

## 1. NASA GCMD Keyword & Infrastructure Defects

| ID | Scheme | UUID / Endpoint | Defect Description | Evidence / Observed Value | Suggested Fix |
|:---|:---|:---|:---|:---|:---|
| GCMD-001 | Infrastructure (Redirect) | `https://gcmd.earthdata.nasa.gov/KeywordViewer/scheme/<scheme>/<uuid>` | **Path-stripping HTTP 301 redirect**: Legacy viewer deep links issue `301 Moved Permanently` to `https://gkv-keyword.earthdatacloud.nasa.gov/`, dropping `/scheme/<scheme>/<uuid>`. | Verified via `curl -sSI` on `sciencekeywords/80d79c7e-6c64-4ada-bfcc-4093969758a5` (Dec 31, 2026): `HTTP/1.0 301 Moved Permanently` → `Location: https://gkv-keyword.earthdatacloud.nasa.gov/`. | Preserve request URI path in redirect rule (`301` to `https://gkv-keyword.earthdatacloud.nasa.gov/scheme/<scheme>/<uuid>`). |
| GCMD-002 | Infrastructure (KMS API) | `https://cmr.earthdata.nasa.gov/kms/concepts/concept_scheme/sciencekeywords?format=json` | **Stale legacy viewer URL emitted by KMS API**: JSON `"viewer"` field emits `https://gcmd.earthdata.nasa.gov/KeywordViewer/scheme/all` rather than the active `gkv-keyword.earthdatacloud.nasa.gov` SPA host. | Observed via live `curl` to KMS API (`keywordVersion: 25.5`, Dec 31, 2026). | Update KMS serializers to emit `https://gkv-keyword.earthdatacloud.nasa.gov/scheme/...`. |
| GCMD-003 | `sciencekeywords` | `557e8ffd-807d-41b7-9cd3-ccc3f2690cf5` | **Taxonomic misclassification**: `DOLPHINS` is placed under `MARINE MAMMALS > DOLPHINS` instead of `MAMMALS > CETACEANS > TOOTHED WHALES` (`1e2a4882-d1e9-4e1a-a2a5-efc449133bf5`). | Verified in `data/gcmd/sciencekeywords.csv` (KMS v25.5). | Reparent `DOLPHINS` under `MAMMALS > CETACEANS > TOOTHED WHALES` (Odontoceti). |
| GCMD-004 | `instruments` | `0a63da59-87bd-4294-a51f-0f21baf20429` | **Physics misclassification**: `ACOUSTIC RADAR` (acoustic SODAR) is filed under `Active Remote Sensing > Profilers/Sounders > Radar Sounders` alongside electromagnetic radars. | Verified in `data/gcmd/instruments.csv` (KMS v25.5). | Move under `Acoustic Sounders` and cross-reference `SODAR`. |
| GCMD-005 | `instruments` | `ba25756b-6326-4746-a20d-63db582a5f3f`, `7ef0c3e6-1012-411a-b166-482fb35bb1dd`, `b56d53ea-511f-486f-b917-26000794ab51` | **Duplicate `ACOUSTIC SOUNDERS` concepts**: Title Case `Acoustic Sounders` and ALL CAPS `ACOUSTIC SOUNDERS` duplicate each other under `Earth Remote Sensing Instruments > Active Remote Sensing > Profilers/Sounders > Acoustic Sounders`, plus a third `Acoustic Sounders` under `In Situ/Laboratory Instruments`. | Verified in `data/gcmd/audit_report.json` (KMS v25.5). | Consolidate duplicate leaves and document active remote vs. in situ acoustic scopes. |
| GCMD-006 | `instruments` | `465e0298-da06-4bd8-bc57-b167a5253793`, `c00aa734-d7e6-405a-b346-d439a25d0cef` | **Near-duplicate multibeam entries without standard name**: `MBES` (`"Multibeam Mapping System"`) and `MSBS` (`"Multibeam Swath Bathymetry System"`) coexist as siblings under `Acoustic Sounders`; neither uses the standard hydrographic name `"Multibeam Echo Sounder"`. | Verified in `data/gcmd/instruments.csv` (KMS v25.5). | Merge/cross-reference `MSBS` into `MBES` with standard `Long_Name="Multibeam Echo Sounder"`. |
| GCMD-007 | `instruments` | `11572015-20da-4642-a3d9-af2ac25393a8`, `8adf0af6-f62f-4559-a17b-d9d7cb1bba14` | **Passive sensors misfiled under `Acoustic Sounders`**: Both `GEOPHONES` (ground/seafloor particle-velocity sensors) and `HYDROPHONES` (passive pressure transducers) sit under `Profilers/Sounders > Acoustic Sounders` rather than a passive acoustic/seismic sensor category. | Verified in `data/gcmd/instruments.csv` (KMS v25.5). | Reparent `GEOPHONES` alongside `Seismometers` and create a passive `Acoustic Sensors/Hydrophones` category. |
| GCMD-008 | `instruments`, `providers` | `8f368c9f-5dd7-42f6-8cd1-086c23ef6cdd`, `8ab7b279-982f-41a8-876b-cfa120d066ec` | **Severe acronym collisions**: `HARP` maps exclusively to `"HIAPER Airborne Radiation Package"` (missing Scripps's **High-frequency Acoustic Recording Package**), and `IS/IMO` is the only `IMO` provider (`"ICELANDIC METEOROLOGICAL OFFICE"`, missing the **International Maritime Organization**). | Verified in `data/gcmd/index.json` (KMS v25.5). | Add disambiguated `HARP (Bioacoustics)` and `UN/IMO` concepts. |
| GCMD-009 | `instruments` | `c08fcc42-c060-4634-9ea8-1f5bf1a34c62`, `d9adb8d7-d64b-46ba-b8a2-4f4b46305e6f`, `8adf0af6-f62f-4559-a17b-d9d7cb1bba14`, `11572015-20da-4642-a3d9-af2ac25393a8`, `b15d263b-6c51-4005-ba45-bfd2958fcd7d`, `ed6cf3ed-3323-4946-9dd7-897581cc0a38`, `dca86e5d-e95d-4159-a552-5a83a515abd4`, `aac114f4-64ec-4117-9a4c-b7babe53f24a`, `46f6b588-fe2f-4091-97dc-5f6fea3343fe`, `424afb3c-b8d2-444d-b884-27e002a10374`, `db06e3f6-e765-4498-a292-9efeb2ad4c4f` | **Empty `Long_Name` fields**: `SIDE-SCAN SONAR`, `UPWARD LOOKING SONAR`, `HYDROPHONES`, `GEOPHONES`, `ACOUSTIC RECEIVERS`, `ACOUSTIC TAGS`, `SEISMOGRAPHS`, `SEISMOMETERS` (leaf and parent), `AIRGUN ARRAYS`, and `SEISMIC REFLECTION PROFILERS` carry blank `Long_Name` strings. *(Note: `ARP` and `AZFP` are properly populated.)* | Verified in `data/gcmd/index.json` (KMS v25.5). | Populate standardized `Long_Name` expansions. |
| GCMD-010 | `providers` | `2ce7b9c3-440a-4e96-a548-d783bbc3f05a`, `024cba86-f22e-4884-a481-7b33a672cf7c`, `c15add1c-9c47-480a-b861-9dfb2b4c68f3` *(sample; 12 total listed)* | **Obsolete non-HTTPS provider URLs**: Key acoustic research centers (`WHOI/AOPE/OAL`, `UNH/CCOM-JHC`, `UHI/SOEST/OCEAN/JASADCP`, `COLUMBIA/LDEO`, `MBARI`, `FR/IFREMER/CERSAT`, `JP/JAMSTEC`, `U-SOTON/NOC`, `NO/IMR`, `NZ/NIWA`, `IRIS`, `DOC/NOAA/NOS/OCS/HSD`) list `http://` URLs instead of HTTPS. | Verified in `data/gcmd/providers.csv` (KMS v25.5). | Update provider URLs to active HTTPS endpoints. |
| GCMD-011 | `instruments`, `sciencekeywords` | `66f76605-67ef-4e76-9d96-7f1e2f9eeb80`, `9b547aa7-4980-42dc-9f6b-4d35e2cc625c`, `10040ca6-3809-4679-a41e-6a6efbb25ae8`, `abd86f50-fc17-4020-a6ac-f0066fc5f7ec` | **Misplaced `LADCP`, inconsistent sounder split & spelling typo**: `LADCP` sits outside `Acoustic Sounders` (while `ADCP` sits inside it); `SONAR`, `MBES`, and `SIDE-SCAN SONAR` sit under `In Situ/Laboratory Instruments` while `ECHO SOUNDERS` (which also duplicates its `Short_Name` in `Long_Name`) and `IES` sit under `Earth Remote Sensing Instruments`; `sciencekeywords` contains `"ELECTRICIAL"` typo under `METAMORPHIC ROCK PHYSICAL/OPTICAL PROPERTIES`. | Verified in `data/gcmd/index.json` (KMS v25.5, Stage 0b Review A). | Reparent `LADCP` beside `ADCP`, unify active acoustic sounder hierarchy, populate `ECHO SOUNDERS` long name, and fix `"ELECTRICIAL"` to `"ELECTRICAL"`. |

---

## 2. Proposed New Keywords to Add to NASA GCMD

*Verified absent from NASA GCMD KMS v25.5 snapshot (`data/gcmd/index.json`, fetched December 31, 2026).*

| ID | Proposed Scheme | Proposed Hierarchy | Proposed Short_Name / Term | Proposed Long_Name | Rationale & Primary Reference |
|:---|:---|:---|:---|:---|:---|
| PROP-001 | `sciencekeywords` | EARTH SCIENCE > OCEANS > OCEAN ACOUSTICS | `SOFAR CHANNEL` | Sound Fixing and Ranging (Deep Sound) Channel | Core basin-scale acoustic waveguide; zero hits in KMS v25.5. |
| PROP-002 | `sciencekeywords` | EARTH SCIENCE > OCEANS > OCEAN ACOUSTICS | `REVERBERATION` | Surface, Volume, and Bottom Reverberation | Fundamental active-sonar interference term (Urick 1983; ISO 18405:2017). |
| PROP-003 | `sciencekeywords` | EARTH SCIENCE > OCEANS > OCEAN ACOUSTICS | `BIOACOUSTICS`, `ECHOLOCATION` | Marine Bioacoustics & Odontocete Biosonar | Zero hits in KMS v25.5 despite `CETACEANS` and `BIOLOGICAL AMBIENT NOISE`. |
| PROP-004 | `sciencekeywords` | EARTH SCIENCE > OCEANS > OCEAN ACOUSTICS > AMBIENT NOISE | `ANTHROPOGENIC NOISE`, `SHIP NOISE`, `CAVITATION` | Underwater Anthropogenic Noise, Vessel Radiated Noise & Propeller Cavitation | Central to IMO MEPC.1/Circ.906, ISO 17208, DNV Silent Class, EU MSFD D11. |
| PROP-005 | `sciencekeywords` | EARTH SCIENCE > SOLID EARTH > TECTONICS > EARTHQUAKES | `T-PHASE`, `SEISMICITY` | Hydroacoustic Tertiary (T) Phase & Submarine Seismicity | Core mechanism coupling submarine earthquakes into SOFAR channel (Okal 2008). |
| PROP-006 | `sciencekeywords` | EARTH SCIENCE > OCEANS > OCEAN WAVES / BIOLOGICAL CLASSIFICATION | `INTERNAL WAVES`, `PINNIPEDS`, `SNAPPING SHRIMP`, `PARTICLE MOTION` | Ocean Internal Waves, Pinnipeds, Alpheidae Shrimp, Acoustic Particle Motion | Essential ocean-acoustics & hearing-mechanism terms absent from KMS v25.5. |
| PROP-007 | `instruments` | In Situ/Laboratory Instruments > Profilers/Sounders > Acoustic Sounders | `SBES`, `SAS`, `EK60`, `EK80` | Single-Beam Echo Sounder, Synthetic Aperture Sonar, Simrad EK60/EK80 Scientific Echo Sounders | Major active mapping and fisheries sonar classes absent from KMS v25.5. |
| PROP-008 | `instruments` | In Situ/Laboratory Instruments > Profilers/Sounders > Acoustic Sounders | `DVL`, `USBL`, `LBL`, `SBL`, `ACOUSTIC MODEM` | Doppler Velocity Log, Ultra-Short/Long/Short-Baseline Positioning, Underwater Acoustic Modem | Core subsea navigation and NATO ANEP-87 JANUS comms instruments absent. |
| PROP-009 | `instruments` | In Situ/Laboratory Instruments > Magnetic/Motion Sensors / Acoustic Sensors | `OBS`, `OBH`, `HARP (Bioacoustics)`, `SoundTrap`, `MARU`, `DTAG` | Ocean Bottom Seismometer/Hydrophone & Passive Acoustic Recording Packages | Foundational marine seismology & bioacoustic PAM hardware absent. |
| PROP-010 | `instruments` | In Situ/Laboratory Instruments > Profilers/Sounders | `CHIRP`, `SBP`, `PARAMETRIC SBP`, `SVP`, `STREAMER` | Chirp/Parametric Sub-bottom Profilers, Sound Velocity Profiler, Seismic Streamer | Essential marine geophysics and sound-speed instrumentation absent. |
| PROP-011 | `platforms` | Water-based Platforms > Uncrewed Vehicles / Observatories | `Slocum`, `Spray`, `HUGIN`, `REMUS`, `USV`, `CTBTO IMS`, `OOI`, `ONC`, `DONET`, `S-net`, `R/V Marcus G. Langseth`, `R/V Neil Armstrong` | Autonomous Underwater Gliders, Flagship AUVs, Uncrewed Surface Vessels, Cabled/Hydroacoustic Observatories & Research Vessels | Core ocean acoustics platforms absent from KMS v25.5. |
| PROP-012 | `DataFormat` | (flat scheme) | `XTF`, `KMALL`, `.all`, `s7k`, `GSF`, `BAG`, `SONAR-netCDF4`, `StationXML`, `FLAC` | Standard Bathymetric, Fisheries, Seismic & Passive Acoustic Data Formats | Only `SEG-Y`, `miniSEED`, `WAV`, `NetCDF`, `HDF5`, `Zarr`, `GeoTIFF` exist. |
| PROP-013 | `providers` | MULTINATIONAL / ACADEMIC / STANDARDS | `UN/IMO`, `UN/IHO`, `CTBTO`, `ISO`, `DNV`, `APL-UW`, `FFI` | International Maritime Org., International Hydrographic Org., CTBTO, ISO, DNV, APL-UW, FFI | Major treaty, standards, and acoustics-research authorities absent. |

---

## 3. Wikipedia Entry Issues

*Verified factual errors, outdated technical claims, or missing distinctions relative to primary literature and standards.*

| ID | Wikipedia Page / URL | Issue Description | Primary Reference Counter-Evidence | Status |
|:---|:---|:---|:---|:---|
| WIKI-001 | `https://en.wikipedia.org/wiki/Underwater_acoustics` | Lead claims underwater acoustics spans only `10 Hz–1 MHz` and propagation below `10 Hz` is *"usually not possible without penetrating deep into the seabed,"* while `>1 MHz` is *"rarely used."* | Deep-ocean hydroacoustic T-phases propagate thousands of km in the water column/SOFAR channel at `1–10 Hz` (Okal 2008, `10.1016/S0065-2687(07)49001-X`); imaging acoustic cameras (DIDSON/ARIS, `1.1–3.0 MHz`) and high-frequency ADCPs/DVLs (`1.2–2.4 MHz`) are routinely used at `1–30 m` ranges. | Logged (Stage 0b) |
| WIKI-002 | `https://en.wikipedia.org/wiki/ISO_18405` (and missing pages `Marine_bioacoustics`, `Sub-bottom_profiler`) | `ISO_18405` redirects to `Underwater_acoustics` with no standalone entry; `Marine_bioacoustics` and `Sub-bottom_profiler` return HTTP 404 on English Wikipedia (covered only partially in `Bioacoustics` and `Reflection_seismology`). | Live HTTP checks during Stage 0b authoring (Dec 31, 2026); ISO 18405:2017 is the primary international terminology standard. | Logged (Stage 0b) |

---

## 4. Primary & Agency Source Material Issues

*Errata, dead/moved URLs, conflicting specifications across manuals, handbooks, or standards.*

| ID | Source / URL / Document | Issue Description | Evidence / Observed Value | Notes |
|:---|:---|:---|:---|:---|
| SRC-001 | Crossref DOI `10.1017/CBO9780511666926` (Munk, Worcester, & Wunsch 1995) | Misspelled book title registered in Crossref metadata: `"Ocean Acoustic Tomograpthy"` (extra `t`). | Observed via Crossref Works API (`https://api.crossref.org/works/10.1017/CBO9780511666926`, Dec 31, 2026). | Book BibTeX uses correct spelling *Ocean Acoustic Tomography*. |
| SRC-002 | Crossref DOIs `10.1016/B978-0-12-487570-8.X5000-4` (Medwin & Clay 1998) & `10.1002/9780470995303` (Simmonds & MacLennan 2005) | Empty `author: []` metadata array returned by Crossref Works API, breaking automated DOI-to-BibTeX importers. | Observed via Crossref Works API (Dec 31, 2026). | Authors manually verified and populated in `bib/ch00.bib`. |

---

## 5. Software, Cloud Catalog & Dataset Issues

*Verified bugs, API quirks, format ambiguities, deprecated buckets/endpoints, or dataset discrepancies.*

| ID | Software / Format / Dataset | Version / Endpoint | Issue Description | Workaround / Notes |
|:---|:---|:---|:---|:---|
