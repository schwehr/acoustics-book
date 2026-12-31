#!/usr/bin/env python3
"""Fetch NASA GCMD KMS CSV snapshots into gitignored data/gcmd/, build index.json, and optionally audit coverage (--audit)."""

from __future__ import annotations

import argparse
import csv
import datetime
import io
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://cmr.earthdata.nasa.gov/kms/concepts/concept_scheme/{scheme}?format=csv"
SCHEMES = [
    "sciencekeywords",
    "platforms",
    "instruments",
    "providers",
    "projects",
    "locations",
    "horizontalresolutionrange",
    "temporalresolutionrange",
    "ProjectionName",
    "DataFormat",
    "rucontenttype",
]

HEADERS = {"User-Agent": "underwater-acoustics-book/1.0 (academic reference verifier)"}


def fetch_csv(scheme: str, timeout: int = 60, retries: int = 3) -> str:
    url = BASE_URL.format(scheme=scheme)
    req = urllib.request.Request(url, headers=HEADERS)
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    assert last_exc is not None
    raise last_exc


def parse_kms_csv(text: str) -> tuple[dict[str, str], list[str], list[dict[str, str]]]:
    lines = text.splitlines()
    if len(lines) < 2:
        raise ValueError("KMS CSV response too short")
    meta_reader = csv.reader(io.StringIO(lines[0]))
    meta_row = next(meta_reader, [])
    meta: dict[str, str] = {}
    for item in meta_row:
        if ":" in item:
            k, v = item.split(":", 1)
            meta[k.strip()] = v.strip()

    reader = csv.DictReader(io.StringIO("\n".join(lines[1:])))
    fieldnames = list(reader.fieldnames or [])
    rows = list(reader)
    return meta, fieldnames, rows


def build_index(
    out_dir: Path,
    schemes: list[str] | None = None,
    csv_only: bool = False,
    timeout: int = 60,
    retries: int = 3,
) -> dict | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    target_schemes = list(schemes) if schemes is not None else list(SCHEMES)
    fetch_ts = datetime.datetime.now(datetime.timezone.utc).replace(
        microsecond=0
    ).isoformat().replace("+00:00", "Z")

    index_schemes: dict[str, dict[str, dict[str, str]]] = {}
    scheme_meta: dict[str, dict] = {}
    keyword_version = None
    total_csv_bytes = 0

    for scheme in target_schemes:
        print(f"Fetching GCMD KMS scheme: {scheme} ...", flush=True)
        raw = fetch_csv(scheme, timeout=timeout, retries=retries)
        csv_path = out_dir / f"{scheme}.csv"
        csv_path.write_text(raw, encoding="utf-8")
        total_csv_bytes += csv_path.stat().st_size

        if csv_only:
            print(f"  -> saved {csv_path} ({csv_path.stat().st_size} bytes)")
            continue

        meta, fieldnames, rows = parse_kms_csv(raw)
        if not keyword_version and "Keyword Version" in meta:
            keyword_version = meta["Keyword Version"]

        uuid_col = next((c for c in fieldnames if c.lower() == "uuid"), None)
        if not uuid_col:
            raise ValueError(f"Scheme {scheme}: no UUID column found in {fieldnames}")

        non_uuid_cols = [c for c in fieldnames if c != uuid_col]
        entries: dict[str, dict[str, str]] = {}
        for row in rows:
            uid = (row.get(uuid_col) or "").strip()
            if not uid:
                continue
            parts = [(row.get(c) or "").strip() for c in non_uuid_cols]
            non_empty = [p for p in parts if p]
            short_name = (row.get("Short_Name") or "").strip() if "Short_Name" in row else ""
            long_name = (row.get("Long_Name") or "").strip() if "Long_Name" in row else ""

            if short_name:
                label = short_name
            elif non_empty:
                label = non_empty[-1]
            else:
                label = uid

            path_parts = []
            for c in non_uuid_cols:
                val = (row.get(c) or "").strip()
                if not val:
                    continue
                if c == "Long_Name" and short_name:
                    continue
                path_parts.append(val)
            full_path = " > ".join(path_parts) if path_parts else label

            entries[uid] = {
                "label": label,
                "short_name": short_name,
                "long_name": long_name,
                "full_path": full_path,
            }

        index_schemes[scheme] = entries
        scheme_meta[scheme] = {
            "count": len(entries),
            "headers": fieldnames,
            "meta": meta,
        }
        print(f"  -> {len(entries)} concepts ({meta.get('Keyword Version', '?')})")

    if csv_only:
        print(
            f"Downloaded {len(target_schemes)} CSV file(s) to {out_dir} "
            f"({total_csv_bytes} bytes total)"
        )
        return None

    payload = {
        "keyword_version": keyword_version or "unknown",
        "fetch_timestamp": fetch_ts,
        "viewer_base": "https://gkv-keyword.earthdatacloud.nasa.gov/scheme",
        "source_api": "https://cmr.earthdata.nasa.gov/kms/concepts/concept_scheme/{scheme}?format=csv",
        "scheme_meta": scheme_meta,
        "schemes": index_schemes,
    }
    index_path = out_dir / "index.json"
    index_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {index_path} ({sum(len(v) for v in index_schemes.values())} total concepts)")
    return payload


def audit_acoustics_coverage(payload: dict) -> dict:
    """Audit KMS snapshot for underwater-acoustics defects, taxonomy bugs, and missing terms."""
    schemes = payload["schemes"]
    defects: list[dict] = []

    acoustic_rx = re.compile(
        r"\b(?:ACOUSTIC|SONAR|HYDROPHONE|SEISM\w*|BATHYM\w*|ADCP|ECHO SOUNDERS?|EK60|EK80|"
        r"MULTIBEAM|SIDESCAN|SIDE-SCAN|SUB-?BOTTOM|WHALES?|DOLPHINS?|CETACEANS?|AUVS?|GLIDERS?|"
        r"SOFAR|T-PHASE|CHIRP|AIRGUNS?|NOISE|TSUNAMIS?|WHOI|NOAA|CTBTO|ICES|IHO|JAMSTEC|"
        r"IFREMER|GEOMAR|MBARI|WOODS HOLE|SCRIPPS|LDEO|EARTHSCOPE|SEG-?Y|MINISEED|XTF|KMALL)\b",
        re.I,
    )
    provider_only_rx = re.compile(r"\b(?:SIO|NOC|IRIS)\b", re.I)

    for scheme in ("sciencekeywords", "platforms", "instruments", "providers", "DataFormat"):
        for uid, entry in schemes.get(scheme, {}).items():
            for field in ("short_name", "long_name", "label"):
                val = entry.get(field, "")
                if val and (val != val.strip() or any(ch in val for ch in ("\u2013", "\u2014"))):
                    fp = entry["full_path"]
                    if acoustic_rx.search(fp) or (scheme == "providers" and provider_only_rx.search(fp)):
                        defects.append({
                            "scheme": scheme,
                            "uuid": uid,
                            "field": field,
                            "value": repr(val),
                            "full_path": fp,
                        })

    def has_match(scheme: str, pattern: str) -> list[tuple[str, str]]:
        rx = re.compile(pattern, re.I)
        out = []
        for uid, entry in schemes.get(scheme, {}).items():
            if rx.search(entry["short_name"]) or rx.search(entry["label"]) or rx.search(entry["full_path"]):
                out.append((uid, entry["full_path"]))
        return out

    # Known taxonomic anomalies to check explicitly
    taxonomic_checks: list[dict] = []
    dolphins = has_match("sciencekeywords", r"\bDOLPHINS\b")
    for uid, path in dolphins:
        if "CETACEANS" not in path.upper():
            taxonomic_checks.append({
                "check": "DOLPHINS split from CETACEANS",
                "scheme": "sciencekeywords",
                "uuid": uid,
                "full_path": path,
            })
    acoustic_radar = has_match("instruments", r"\bACOUSTIC RADAR\b")
    for uid, path in acoustic_radar:
        if "RADAR SOUNDERS" in path.upper():
            taxonomic_checks.append({
                "check": "ACOUSTIC RADAR misclassified under Radar Sounders",
                "scheme": "instruments",
                "uuid": uid,
                "full_path": path,
            })
    acoustic_sounders = has_match("instruments", r"^ACOUSTIC SOUNDERS$")
    if len(acoustic_sounders) > 1:
        taxonomic_checks.append({
            "check": "Duplicate ACOUSTIC SOUNDERS concepts",
            "scheme": "instruments",
            "matches": acoustic_sounders,
        })

    check_items = {
        "sciencekeywords": [
            r"OCEAN ACOUSTICS", r"ACOUSTIC VELOCITY", r"SOUND VELOCITY", r"AMBIENT NOISE",
            r"ACOUSTIC REFLECTIVITY", r"ACOUSTIC SCATTERING", r"ATTENUATION", r"ABSORPTION",
            r"REVERBERATION", r"SOFAR", r"DEEP SOUND CHANNEL", r"BIOACOUSTICS",
            r"ECHOLOCATION", r"ANTHROPOGENIC NOISE", r"UNDERWATER NOISE", r"SHIP NOISE",
            r"CAVITATION", r"BATHYMETRY", r"SUB-BOTTOM PROFILE", r"SEISMIC PROFILE",
            r"EARTHQUAKES", r"T-PHASE", r"SEISMICITY", r"TSUNAMI", r"CETACEANS",
            r"BALEEN WHALES", r"TOOTHED WHALES", r"PINNIPEDS", r"FISH", r"ZOOPLANKTON",
            r"SNAPPING SHRIMP", r"PARTICLE MOTION", r"OCEAN ACIDIFICATION",
            r"INTERNAL WAVES", r"THERMOCLINE", r"HALOCLINE",
        ],
        "instruments": [
            r"\bSONAR\b", r"\bMULTIBEAM\b", r"\bMBES\b", r"\bSBES\b", r"\bSIDESCAN\b",
            r"SIDE-?SCAN", r"\bSAS\b", r"SYNTHETIC APERTURE SONAR",
            r"\bEK60\b", r"\bEK80\b", r"\bECHO SOUNDERS?\b", r"\bADCP\b",
            r"DOPPLER CURRENT PROFILER", r"\bDVL\b", r"\bUSBL\b", r"\bLBL\b", r"\bSBL\b",
            r"\bHYDROPHONES?\b", r"\bOBS\b", r"\bOBH\b", r"OCEAN BOTTOM SEISMOMETER",
            r"OCEAN BOTTOM HYDROPHONE", r"\bSEISMOMETERS?\b", r"\bGEOPHONES?\b",
            r"\bAIRGUN\b", r"\bSTREAMER\b", r"\bCHIRP\b", r"SUB-?BOTTOM PROFILER",
            r"PARAMETRIC", r"\bCTD\b", r"\bXBT\b", r"\bSVP\b", r"SOUND VELOCITY PROFILER",
            r"\bDTAG\b", r"\bSOUNDTRAP\b", r"\bHARP\b", r"\bMARU\b", r"\bACOUSTIC MODEM\b",
        ],
        "platforms": [
            r"\bAUVS?\b", r"\bGLIDERS?\b", r"\bSEAGLIDER\b", r"\bSLOCUM\b", r"\bSPRAY\b",
            r"\bHUGIN\b", r"\bREMUS\b", r"\bUSVS?\b", r"Wave Glider", r"\bSAILDRONE\b",
            r"\bFDSN\b", r"\bCTBTO\b", r"\bOOI\b", r"\bONC\b", r"\bDONET\b", r"\bS-NET\b",
            r"\bARGO\b", r"R/V", r"LANGSETH", r"NEIL ARMSTRONG", r"OKEANOS",
        ],
        "DataFormat": [
            r"\bSEG-?Y\b", r"\bXTF\b", r"\bKMALL\b", r"\.ALL\b", r"\bGSF\b", r"\bBAG\b",
            r"SONAR-?NETCDF4?", r"\bMINISEED\b", r"\bSTATIONXML\b", r"\bWAV\b", r"\bFLAC\b",
            r"\bS7K\b", r"\bNetCDF\b", r"\bHDF5\b", r"\bZarr\b", r"\bGeoTIFF\b",
        ],
        "providers": [
            r"\bICES\b", r"\bIHO\b", r"\bCTBTO\b", r"\bIMO\b", r"\bISO\b", r"\bDNV\b",
            r"\bWHOI\b", r"\bWOODS HOLE\b", r"\bSCRIPPS\b", r"\bLDEO\b", r"\bAPL-?UW\b",
            r"\bMBARI\b", r"\bIFREMER\b", r"\bJAMSTEC\b", r"\bNOC\b", r"\bGEOMAR\b",
            r"\bIMR\b", r"\bFFI\b", r"\bNIWA\b", r"\bIRIS\b", r"\bEARTHSCOPE\b", r"\bNOAA\b",
        ],
    }

    coverage: dict[str, dict[str, list[str]]] = {}
    for scheme, patterns in check_items.items():
        found_list = []
        missing_list = []
        for pat in patterns:
            matches = has_match(scheme, pat)
            if matches:
                found_list.append(f"{pat} -> {len(matches)} match(es): {matches[0][1][:85]}")
            else:
                missing_list.append(pat)
        coverage[scheme] = {"found": found_list, "missing": missing_list}

    return {
        "formatting_defects": defects,
        "taxonomic_checks": taxonomic_checks,
        "coverage": coverage,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch NASA GCMD KMS CSV snapshots into gitignored data/gcmd/ "
            "and build index.json (coverage audit is opt-in via --audit)."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/gcmd"),
        help="Output directory for CSV snapshots and index.json (default: data/gcmd)",
    )
    parser.add_argument(
        "--schemes",
        nargs="+",
        choices=SCHEMES,
        default=SCHEMES,
        help="One or more KMS concept schemes to fetch (default: all 11 schemes)",
    )
    parser.add_argument(
        "--csv-only",
        action="store_true",
        help="Download only the CSV files and skip building index.json or audit",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Also run acoustics coverage audit and write audit_report.json",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Per-request HTTP timeout in seconds (default: 60)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Maximum HTTP fetch attempts per scheme with exponential backoff (default: 3)",
    )
    args = parser.parse_args()

    payload = build_index(
        args.out_dir,
        schemes=args.schemes,
        csv_only=args.csv_only,
        timeout=args.timeout,
        retries=args.retries,
    )
    if args.csv_only or not args.audit:
        return 0

    assert payload is not None
    report = audit_acoustics_coverage(payload)
    audit_path = args.out_dir / "audit_report.json"
    audit_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nAudit report written to {audit_path}")
    print(f"Formatting defects found: {len(report['formatting_defects'])}")
    print(f"Taxonomic checks flagged: {len(report['taxonomic_checks'])}")
    for tc in report["taxonomic_checks"]:
        print(f"  - {tc['check']}")
    for scheme, cov in report["coverage"].items():
        print(f"  [{scheme}] found={len(cov['found'])}, missing={len(cov['missing'])}")
        if cov["missing"]:
            print(f"    missing: {', '.join(cov['missing'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
