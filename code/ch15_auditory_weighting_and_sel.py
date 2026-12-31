#!/usr/bin/env python3
"""Chapter 15 computational demonstrations: Anthropogenic noise, auditory weighting,
cumulative sound exposure level (SEL), and acoustic masking.

Generates one publication-quality three-panel figure in ``figures/``:
``fig15_southall_weighting_and_exposure.png``:
  (a) Marine mammal auditory frequency-weighting functions W(f) from 10 Hz to 300 kHz
      for all six underwater functional hearing groups (LF, HF, VHF, SI, PCW/PW, OCW/OW),
      comparing NOAA/NMFS (2024, Version 3.0 / Navy Phase 4, b = 5) solid curves against
      Southall et al. (2019, b = 2) dashed curves, with shaded industrial source bands.
  (b) Cumulative LF-weighted Sound Exposure Level (L_E,LF,cum) versus number of sequential
      offshore wind monopile hammer strikes (N = 1 to 5000) at 750 m range, comparing
      unmitigated piling against Double Big Bubble Curtain (DBBC, -15 dB) and combined
      DBBC + Hydro Sound Damper (HSD, -18 dB) with NOAA 2024 / Southall 2019 LF impulsive
      TTS (168 dB) and AUD INJ / PTS (183 dB) onset criteria.
  (c) Acoustic masking Listening Space Reduction (LSR, % 2-D horizontal area lost) versus
      ambient noise elevation Delta NL (0 to 25 dB) across cylindrical (10 log10 r),
      practical shallow-water (15 log10 r), and spherical (20 log10 r) spreading laws.

Uses only Python stdlib + numpy + scipy + matplotlib (fully offline).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Exact published Southall et al. (2019) Table 5 & Tables 6-7 underwater parameters
# (Aquatic Mammals 45(2):125-232; f1, f2 in kHz; C in dB; SEL in dB re 1 uPa^2 s;
# PK in dB re 1 uPa).
SOUTHALL_2019_PARAMS: dict[str, dict[str, float]] = {
    "LF": {
        "a": 1.0,
        "b": 2.0,
        "f1_khz": 0.20,
        "f2_khz": 19.0,
        "C_db": 0.13,
        "nonimp_tts_sel": 179.0,
        "nonimp_inj_sel": 199.0,
        "imp_tts_sel": 168.0,
        "imp_inj_sel": 183.0,
        "imp_tts_pk": 213.0,
        "imp_inj_pk": 219.0,
    },
    "HF": {
        "a": 1.6,
        "b": 2.0,
        "f1_khz": 8.8,
        "f2_khz": 110.0,
        "C_db": 1.20,
        "nonimp_tts_sel": 178.0,
        "nonimp_inj_sel": 198.0,
        "imp_tts_sel": 170.0,
        "imp_inj_sel": 185.0,
        "imp_tts_pk": 224.0,
        "imp_inj_pk": 230.0,
    },
    "VHF": {
        "a": 1.8,
        "b": 2.0,
        "f1_khz": 12.0,
        "f2_khz": 140.0,
        "C_db": 1.36,
        "nonimp_tts_sel": 153.0,
        "nonimp_inj_sel": 173.0,
        "imp_tts_sel": 140.0,
        "imp_inj_sel": 155.0,
        "imp_tts_pk": 196.0,
        "imp_inj_pk": 202.0,
    },
    "SI": {
        "a": 1.8,
        "b": 2.0,
        "f1_khz": 4.3,
        "f2_khz": 25.0,
        "C_db": 2.62,
        "nonimp_tts_sel": 186.0,
        "nonimp_inj_sel": 206.0,
        "imp_tts_sel": 175.0,
        "imp_inj_sel": 190.0,
        "imp_tts_pk": 220.0,
        "imp_inj_pk": 226.0,
    },
    "PCW": {
        "a": 1.0,
        "b": 2.0,
        "f1_khz": 1.9,
        "f2_khz": 30.0,
        "C_db": 0.75,
        "nonimp_tts_sel": 181.0,
        "nonimp_inj_sel": 201.0,
        "imp_tts_sel": 170.0,
        "imp_inj_sel": 185.0,
        "imp_tts_pk": 212.0,
        "imp_inj_pk": 218.0,
    },
    "OCW": {
        "a": 2.0,
        "b": 2.0,
        "f1_khz": 0.94,
        "f2_khz": 25.0,
        "C_db": 0.64,
        "nonimp_tts_sel": 199.0,
        "nonimp_inj_sel": 219.0,
        "imp_tts_sel": 188.0,
        "imp_inj_sel": 203.0,
        "imp_tts_pk": 226.0,
        "imp_inj_pk": 232.0,
    },
}

# Exact published NOAA/NMFS (Oct 2024) Version 3.0 (NOAA Tech Memo NMFS-OPR-71,
# Tables ES2, ES3, 5, 6, A.8, A.9; Finneran 2024 Navy Phase 4) underwater parameters.
# Group aliases: PW == PCW, OW == OCW. SI is included in Appendix A (Finneran 2024).
NOAA_2024_PARAMS: dict[str, dict[str, float]] = {
    "LF": {
        "a": 0.99,
        "b": 5.0,
        "f1_khz": 0.168,
        "f2_khz": 26.6,
        "C_db": 0.12,
        "nonimp_tts_sel": 177.0,
        "nonimp_inj_sel": 197.0,
        "imp_tts_sel": 168.0,
        "imp_inj_sel": 183.0,
        "imp_tts_pk": 216.0,
        "imp_inj_pk": 222.0,
    },
    "HF": {
        "a": 1.55,
        "b": 5.0,
        "f1_khz": 1.73,
        "f2_khz": 129.0,
        "C_db": 0.32,
        "nonimp_tts_sel": 181.0,
        "nonimp_inj_sel": 201.0,
        "imp_tts_sel": 178.0,
        "imp_inj_sel": 193.0,
        "imp_tts_pk": 224.0,
        "imp_inj_pk": 230.0,
    },
    "VHF": {
        "a": 2.23,
        "b": 5.0,
        "f1_khz": 5.93,
        "f2_khz": 186.0,
        "C_db": 0.91,
        "nonimp_tts_sel": 161.0,
        "nonimp_inj_sel": 181.0,
        "imp_tts_sel": 144.0,
        "imp_inj_sel": 159.0,
        "imp_tts_pk": 196.0,
        "imp_inj_pk": 202.0,
    },
    "SI": {
        "a": 1.66,
        "b": 5.0,
        "f1_khz": 5.91,
        "f2_khz": 37.6,
        "C_db": 3.61,
        "nonimp_tts_sel": 180.0,
        "nonimp_inj_sel": 200.0,
        "imp_tts_sel": 171.0,
        "imp_inj_sel": 186.0,
        "imp_tts_pk": 219.0,
        "imp_inj_pk": 225.0,
    },
    "PCW": {
        "a": 1.63,
        "b": 5.0,
        "f1_khz": 0.81,
        "f2_khz": 68.3,
        "C_db": 0.29,
        "nonimp_tts_sel": 175.0,
        "nonimp_inj_sel": 195.0,
        "imp_tts_sel": 168.0,
        "imp_inj_sel": 183.0,
        "imp_tts_pk": 217.0,
        "imp_inj_pk": 223.0,
    },
    "OCW": {
        "a": 1.58,
        "b": 5.0,
        "f1_khz": 2.53,
        "f2_khz": 43.8,
        "C_db": 1.37,  # Note: exact analytical normalization is 1.3643 dB (see NMFS-OPR-71 footnote)
        "nonimp_tts_sel": 179.0,
        "nonimp_inj_sel": 199.0,
        "imp_tts_sel": 170.0,
        "imp_inj_sel": 185.0,
        "imp_tts_pk": 224.0,
        "imp_inj_pk": 230.0,
    },
}

_GROUP_ALIASES: dict[str, str] = {
    "PW": "PCW",
    "OW": "OCW",
}


def _maybe_scalar(val: np.ndarray, inputs: tuple[Any, ...]) -> float | np.ndarray:
    """Return Python float if all inputs were scalars, else float ndarray."""
    if all(np.isscalar(x) for x in inputs):
        return float(np.asarray(val).item())
    return np.asarray(val, dtype=float)


def _resolve_params(group: str, standard: str) -> dict[str, float]:
    """Look up parameter dictionary for a hearing group and standard."""
    std_key = standard.lower().strip()
    if std_key in {"noaa2024", "nmfs2024", "phase4"}:
        table = NOAA_2024_PARAMS
    elif std_key in {"southall2019", "noaa2018", "phase3"}:
        table = SOUTHALL_2019_PARAMS
    else:
        raise ValueError(f"Unknown standard {standard!r}; use 'noaa2024' or 'southall2019'.")

    g = group.upper().strip()
    g = _GROUP_ALIASES.get(g, g)
    if g not in table:
        raise ValueError(f"Unknown hearing group {group!r}; valid: {sorted(table)}.")
    return table[g]


def exact_weighting_peak(
    a: float,
    b: float,
    f1_khz: float,
    f2_khz: float,
) -> tuple[float, float]:
    """Return exact peak frequency f_max (kHz) and gain offset C (dB) so max W(f) == 0 dB.

    Setting dW/df = 0 for u = (f / f1)^2 and alpha = (f1 / f2)^2 yields the quadratic:
        b * alpha * u^2 + (b - a) * alpha * u - a = 0
    whose unique positive root determines f_max and C = -10 log10(H(f_max)).
    """
    if a <= 0.0 or b <= 0.0 or f1_khz <= 0.0 or f2_khz <= 0.0:
        raise ValueError("a, b, f1_khz, and f2_khz must all be positive.")
    alpha = (f1_khz / f2_khz) ** 2
    # Quadratic: A*u^2 + B*u - a = 0
    qa = b * alpha
    qb = (b - a) * alpha
    disc = qb**2 + 4.0 * qa * a
    u_max = (-qb + np.sqrt(disc)) / (2.0 * qa)
    f_max_khz = float(f1_khz * np.sqrt(u_max))
    log_h = (
        a * np.log10(u_max)
        - a * np.log10(1.0 + u_max)
        - b * np.log10(1.0 + (f_max_khz / f2_khz) ** 2)
    )
    c_exact_db = float(-10.0 * log_h)
    return f_max_khz, c_exact_db


def auditory_weighting_db(
    freq_khz: float | np.ndarray,
    group: str,
    standard: str = "noaa2024",
) -> float | np.ndarray:
    """Evaluate marine mammal auditory weighting function W(f) in dB.

    Implements Southall et al. (2019) / NOAA NMFS-OPR-71 (2024) Eq. (1):
        W(f) = C + 10 log10[ (f/f1)^(2a) / ((1 + (f/f1)^2)^a * (1 + (f/f2)^2)^b) ]

    Parameters
    ----------
    freq_khz : float or ndarray
        Acoustic frequency in kHz (must be strictly positive).
    group : str
        Functional hearing group: 'LF', 'HF', 'VHF', 'SI', 'PCW' (or 'PW'), 'OCW' (or 'OW').
    standard : str, default 'noaa2024'
        'noaa2024' (NOAA Tech Memo NMFS-OPR-71 v3.0 / Navy Phase 4) or 'southall2019'.

    Returns
    -------
    float or ndarray
        Auditory weighting amplitude W(f) in dB (0 dB at peak susceptibility).
    """
    f = np.asarray(freq_khz, dtype=float)
    if np.any(f <= 0.0):
        raise ValueError("freq_khz must be strictly positive.")
    p = _resolve_params(group, standard)
    u1 = (f / p["f1_khz"]) ** 2
    u2 = (f / p["f2_khz"]) ** 2
    # Evaluate in log-space to avoid floating-point overflow for high b (b = 5)
    w_db = p["C_db"] + 10.0 * (
        p["a"] * np.log10(u1)
        - p["a"] * np.log10(1.0 + u1)
        - p["b"] * np.log10(1.0 + u2)
    )
    return _maybe_scalar(w_db, (freq_khz,))


def cumulative_sel_db(
    single_strike_sel_db: float | np.ndarray,
    n_strikes: int | float | np.ndarray,
    attenuation_db: float = 0.0,
) -> float | np.ndarray:
    """Compute cumulative Sound Exposure Level L_E,cum (dB re 1 uPa^2 s) under equal-energy sum.

    For N identical strikes each of single-strike SEL L_E,ss attenuated by Delta L_mit >= 0:
        L_E,cum(N) = (L_E,ss - Delta L_mit) + 10 * log10(N)
    """
    ss = np.asarray(single_strike_sel_db, dtype=float)
    n = np.asarray(n_strikes, dtype=float)
    if np.any(n < 1.0):
        raise ValueError("n_strikes must be >= 1.")
    if attenuation_db < 0.0:
        raise ValueError("attenuation_db must be non-negative (positive = noise reduction).")
    val = (ss - attenuation_db) + 10.0 * np.log10(n)
    return _maybe_scalar(val, (single_strike_sel_db, n_strikes))


def cumulative_sel_sequence_db(strike_sels_db: np.ndarray) -> np.ndarray:
    """Compute running cumulative SEL (dB re 1 uPa^2 s) for time-varying strike energies."""
    sels = np.asarray(strike_sels_db, dtype=float)
    if sels.ndim != 1 or sels.size == 0:
        raise ValueError("strike_sels_db must be a non-empty 1-D array.")
    linear_e = 10.0 ** (sels / 10.0)
    return 10.0 * np.log10(np.cumsum(linear_e))


def strikes_to_threshold(
    single_strike_sel_db: float,
    threshold_sel_db: float,
    attenuation_db: float = 0.0,
) -> float:
    """Compute the number of strikes N_crit needed to reach threshold_sel_db."""
    if attenuation_db < 0.0:
        raise ValueError("attenuation_db must be non-negative.")
    eff_ss = single_strike_sel_db - attenuation_db
    return float(10.0 ** ((threshold_sel_db - eff_ss) / 10.0))


def signal_kurtosis(pressure_pa: np.ndarray) -> float:
    """Compute Pearson kurtosis beta = E[(p - mu)^4] / sigma^4 (Gaussian = 3.0)."""
    x = np.asarray(pressure_pa, dtype=float)
    if x.size < 4:
        raise ValueError("pressure_pa must contain at least 4 samples.")
    xm = x - np.mean(x)
    var = float(np.mean(xm**2))
    if var <= 0.0:
        raise ValueError("pressure_pa must have non-zero variance.")
    m4 = float(np.mean(xm**4))
    return float(m4 / (var**2))


def listening_space_reduction_pct(
    delta_nl_db: float | np.ndarray,
    spreading_coeff: float = 15.0,
    dimension: int = 2,
) -> float | np.ndarray:
    """Compute Listening Space Reduction (LSR, %) from an ambient noise increase Delta NL (dB).

    Under geometric spreading TL(r) = N_sp * log10(r), an elevation Delta NL >= 0 reduces
    detection range by r_new / r_0 = 10^(-Delta NL / N_sp). In d spatial dimensions
    (d = 1: range, d = 2: horizontal area, d = 3: 3-D volume):
        LSR(%) = 100 * (1 - 10^(-d * Delta NL / N_sp))
    """
    dnl = np.asarray(delta_nl_db, dtype=float)
    if np.any(dnl < 0.0):
        raise ValueError("delta_nl_db must be non-negative.")
    if spreading_coeff <= 0.0:
        raise ValueError("spreading_coeff must be positive.")
    if dimension not in {1, 2, 3}:
        raise ValueError("dimension must be 1, 2, or 3.")
    lsr = 100.0 * (1.0 - 10.0 ** (-dimension * dnl / spreading_coeff))
    return _maybe_scalar(lsr, (delta_nl_db,))


def weighted_broadband_sel_db(
    freqs_hz: np.ndarray,
    esd_upa2_s_per_hz: np.ndarray,
    group: str,
    standard: str = "noaa2024",
) -> tuple[float, float]:
    """Integrate an energy spectral density to return (unweighted_sel_db, weighted_sel_db).

    Parameters
    ----------
    freqs_hz : ndarray
        Strictly positive monotonically increasing frequency grid in Hz.
    esd_upa2_s_per_hz : ndarray
        One-sided acoustic energy spectral density in uPa^2 s / Hz (non-negative).
    group : str
        Functional hearing group for weighting.
    standard : str
        'noaa2024' or 'southall2019'.
    """
    f = np.asarray(freqs_hz, dtype=float)
    e = np.asarray(esd_upa2_s_per_hz, dtype=float)
    if f.ndim != 1 or f.size < 2 or np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0):
        raise ValueError("freqs_hz must be a strictly increasing positive 1-D array.")
    if e.shape != f.shape or np.any(e < 0.0):
        raise ValueError("esd_upa2_s_per_hz must be non-negative and match freqs_hz.")
    w_db = np.asarray(auditory_weighting_db(f / 1000.0, group, standard=standard), dtype=float)
    w_lin = 10.0 ** (w_db / 10.0)
    unweighted_e = float(np.trapezoid(e, f))
    weighted_e = float(np.trapezoid(e * w_lin, f))
    if unweighted_e <= 0.0 or weighted_e <= 0.0:
        raise ValueError("Integrated energy must be positive.")
    return float(10.0 * np.log10(unweighted_e)), float(10.0 * np.log10(weighted_e))


def generate_figure(out_path: str | Path) -> Path:
    """Generate the three-panel Chapter 15 figure and save to ``out_path``."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "axes.titlesize": 9.8,
            "axes.labelsize": 8.8,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "axes.linewidth": 0.85,
        }
    )

    # Colorblind-safe Okabe-Ito palette
    colors = {
        "LF": "#0072B2",   # blue
        "HF": "#D55E00",   # vermilion
        "VHF": "#CC79A7",  # reddish purple
        "SI": "#009E73",   # bluish green
        "PCW": "#E69F00",  # orange
        "OCW": "#333333",  # charcoal
    }
    labels = {
        "LF": "LF (baleen whales)",
        "HF": "HF (dolphins / beaked)",
        "VHF": "VHF (porpoises)",
        "SI": "SI (sirenians)",
        "PCW": "PW / PCW (phocids)",
        "OCW": "OW / OCW (otariids)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.75), constrained_layout=True)

    # ------------------------------------------------------------------
    # Panel (a): All 6 Marine Mammal Auditory Weighting Functions W(f)
    # ------------------------------------------------------------------
    ax = axes[0]
    f_khz = np.logspace(-2.0, np.log10(300.0), 1200)  # 0.01 kHz (10 Hz) to 300 kHz

    # Subtle source frequency bands in background
    ax.axvspan(0.01, 0.30, color="#DCEBF7", alpha=0.55, zorder=0)
    ax.axvspan(0.08, 1.00, color="#FDE8D0", alpha=0.35, zorder=0)
    ax.axvspan(1.00, 10.0, color="#F5DCEF", alpha=0.35, zorder=0)
    ax.text(
        0.012, 3.2, "Shipping\n(10-300 Hz)", fontsize=6.5, color="#1F4E79",
        va="bottom", bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.78},
    )
    ax.text(
        0.14, 3.2, "Piling\n(0.08-1 kHz)", fontsize=6.5, color="#8A4B08",
        va="bottom", bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.78},
    )
    ax.text(
        1.45, 3.2, "MFA Sonar\n(1-10 kHz)", fontsize=6.5, color="#7A2E61",
        va="bottom", bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.78},
    )

    for grp in ("LF", "HF", "VHF", "SI", "PCW", "OCW"):
        w24 = auditory_weighting_db(f_khz, grp, standard="noaa2024")
        w19 = auditory_weighting_db(f_khz, grp, standard="southall2019")
        ax.semilogx(
            f_khz,
            w24,
            color=colors[grp],
            linewidth=2.0,
            label=labels[grp],
            zorder=4,
        )
        ax.semilogx(
            f_khz,
            w19,
            color=colors[grp],
            linewidth=1.1,
            linestyle="--",
            alpha=0.65,
            zorder=3,
        )

    ax.axhline(0.0, color="#666666", linewidth=0.7, linestyle=":", zorder=1)
    ax.set_xlim(0.01, 300.0)
    ax.set_ylim(-60.0, 10.5)
    ax.set_xticks([0.01, 0.1, 1.0, 10.0, 100.0])
    ax.set_xticklabels(["0.01\n(10 Hz)", "0.1\n(100 Hz)", "1", "10", "100"])
    ax.set_xlabel("Frequency, $f$ (kHz)")
    ax.set_ylabel("Auditory Weighting, $W(f)$ (dB)")
    ax.set_title("(a) Marine Mammal Weighting Functions\nSolid: NOAA (2024, v3.0) | Dashed: Southall (2019)")
    ax.grid(True, which="major", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=1, borderpad=0.35)

    # ------------------------------------------------------------------
    # Panel (b): Cumulative LF-Weighted SEL vs. Offshore Pile Strikes
    # ------------------------------------------------------------------
    ax = axes[1]
    n_strikes = np.unique(np.round(np.logspace(0, np.log10(5000), 600)).astype(int))
    ss_lf_unmit = 166.0  # Realistic LF-weighted single-strike SEL at 750 m (dB re 1 uPa^2 s)
    sel_unmit = cumulative_sel_db(ss_lf_unmit, n_strikes, attenuation_db=0.0)
    sel_dbbc = cumulative_sel_db(ss_lf_unmit, n_strikes, attenuation_db=15.0)
    sel_combo = cumulative_sel_db(ss_lf_unmit, n_strikes, attenuation_db=18.0)

    # Realistic 200-strike soft-start ramp-up (-10 dB to 0 dB) + DBBC (-15 dB)
    n_seq = np.arange(1, 5001)
    ramp_penalty = np.zeros_like(n_seq, dtype=float)
    ramp_penalty[:200] = np.linspace(10.0, 0.0, 200)
    sel_dbbc_soft = cumulative_sel_sequence_db((ss_lf_unmit - 15.0) - ramp_penalty)

    tts_lf = NOAA_2024_PARAMS["LF"]["imp_tts_sel"]  # 168 dB
    inj_lf = NOAA_2024_PARAMS["LF"]["imp_inj_sel"]  # 183 dB

    ax.axhspan(inj_lf, 208.0, color="#F9D6D5", alpha=0.42, zorder=0)
    ax.axhspan(tts_lf, inj_lf, color="#FEF2CC", alpha=0.38, zorder=0)
    ax.axhline(inj_lf, color="#B22222", linewidth=1.5, linestyle="--", zorder=2)
    ax.axhline(tts_lf, color="#B7791F", linewidth=1.3, linestyle="-.", zorder=2)

    ax.semilogx(
        n_strikes,
        sel_unmit,
        color="#D55E00",
        linewidth=2.2,
        label="Unmitigated ($L_{E,\\mathrm{LF,ss}} = 166$ dB)",
        zorder=4,
    )
    ax.semilogx(
        n_strikes,
        sel_dbbc,
        color="#0072B2",
        linewidth=2.2,
        label="DBBC (-15 dB, $L_{E,\\mathrm{LF,ss}} = 151$ dB)",
        zorder=4,
    )
    ax.semilogx(
        n_seq,
        sel_dbbc_soft,
        color="#56B4E9",
        linewidth=1.4,
        linestyle=":",
        label="DBBC + 200-strike soft-start",
        zorder=4,
    )
    ax.semilogx(
        n_strikes,
        sel_combo,
        color="#009E73",
        linewidth=2.0,
        label="DBBC + HSD (-18 dB, $148$ dB)",
        zorder=4,
    )

    n_inj_unmit = strikes_to_threshold(ss_lf_unmit, inj_lf, attenuation_db=0.0)
    n_inj_dbbc = strikes_to_threshold(ss_lf_unmit, inj_lf, attenuation_db=15.0)
    ax.scatter(
        [n_inj_unmit, n_inj_dbbc],
        [inj_lf, inj_lf],
        color=["#D55E00", "#0072B2"],
        edgecolor="white",
        s=52,
        zorder=6,
    )
    ax.annotate(
        f"Unmitigated AUD INJ\n$N = {int(round(n_inj_unmit))}$ strikes",
        xy=(n_inj_unmit, inj_lf),
        xytext=(2.4, 193.5),
        fontsize=7.5,
        color="#8F3200",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#D55E00", "lw": 0.6, "alpha": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 1.1},
    )
    ax.annotate(
        f"DBBC shifts AUD INJ to\n$N = {int(round(n_inj_dbbc)):,}$ strikes ($31.6\\times$)",
        xy=(n_inj_dbbc, inj_lf),
        xytext=(38.0, 199.0),
        fontsize=7.5,
        color="#004C77",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#0072B2", "lw": 0.6, "alpha": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 1.1},
    )
    ax.text(1.15, inj_lf + 0.9, "LF AUD INJ / PTS (183 dB)", fontsize=7.2, color="#8B1A1A", fontweight="bold")
    ax.text(
        1.15,
        tts_lf + 0.9,
        "LF TTS Onset (168 dB)",
        fontsize=7.2,
        color="#7D5200",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
    )

    ax.set_xlim(1, 5000)
    ax.set_ylim(144.0, 207.5)
    ax.set_xlabel("Cumulative Number of Pile-Driving Strikes, $N$")
    ax.set_ylabel("LF-Weighted $L_{E,\\mathrm{cum}}$ (dB re $1\\,\\mu\\mathrm{Pa}^2\\mathrm{s}$)")
    ax.set_title("(b) Cumulative Pile-Driving Exposure (750 m)\nEqual-Energy Sum (+3 dB per Doubling of $N$)")
    ax.grid(True, which="major", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, borderpad=0.35)

    # ------------------------------------------------------------------
    # Panel (c): Listening Space Reduction (LSR) vs. Masking Noise Delta NL
    # ------------------------------------------------------------------
    ax = axes[2]
    dnl = np.linspace(0.0, 25.0, 500)
    lsr_cyl = listening_space_reduction_pct(dnl, spreading_coeff=10.0, dimension=2)
    lsr_prac = listening_space_reduction_pct(dnl, spreading_coeff=15.0, dimension=2)
    lsr_sph = listening_space_reduction_pct(dnl, spreading_coeff=20.0, dimension=2)

    ax.plot(
        dnl,
        lsr_cyl,
        color="#D55E00",
        linewidth=2.2,
        label="Cylindrical duct ($10\\log_{10} r$)",
    )
    ax.plot(
        dnl,
        lsr_prac,
        color="#0072B2",
        linewidth=2.2,
        label="Practical shallow water ($15\\log_{10} r$)",
    )
    ax.plot(
        dnl,
        lsr_sph,
        color="#009E73",
        linewidth=2.2,
        label="Spherical deep water ($20\\log_{10} r$)",
    )

    # Highlight key masking benchmarks on practical spreading curve
    bench_x = [3.0, 6.0, 10.0]
    bench_y = [float(listening_space_reduction_pct(x, 15.0, 2)) for x in bench_x]
    ax.scatter(bench_x, bench_y, color="#0072B2", edgecolor="white", s=48, zorder=5)
    for bx, by, offset in [
        (3.0, bench_y[0], (6.2, 46.0)),
        (6.0, bench_y[1], (10.2, 66.0)),
        (10.0, bench_y[2], (13.8, 82.0)),
    ]:
        ax.annotate(
            f"+{int(bx)} dB $\\rightarrow$ {by:.0f}% area lost",
            xy=(bx, by),
            xytext=offset,
            fontsize=7.6,
            color="#004C77",
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 1.0},
        )

    ax.axhline(50.0, color="#666666", linewidth=0.8, linestyle=":", zorder=1)
    ax.axhline(90.0, color="#666666", linewidth=0.8, linestyle=":", zorder=1)
    ax.set_xlim(0.0, 25.0)
    ax.set_ylim(0.0, 103.0)
    ax.set_xlabel("Ambient Noise Elevation, $\\Delta NL$ (dB)")
    ax.set_ylabel("2-D Listening Space Reduction, LSR (%)")
    ax.set_title("(c) Acoustic Masking & Listening Space Loss\n2-D Communication Area Lost vs. Noise Rise")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, borderpad=0.35)

    fig.savefig(out, dpi=240, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out = repo_root / "figures" / "fig15_southall_weighting_and_exposure.png"
    generate_figure(out)
    print(f"Saved {out} ({out.stat().st_size} bytes)")
    # Print key numerical summary values for prose verification
    for std in ("southall2019", "noaa2024"):
        print(f"\n=== {std} peak frequencies and exact C ===")
        table = NOAA_2024_PARAMS if std == "noaa2024" else SOUTHALL_2019_PARAMS
        for g, p in table.items():
            fmax, c_ex = exact_weighting_peak(p["a"], p["b"], p["f1_khz"], p["f2_khz"])
            w_at_100hz = auditory_weighting_db(0.1, g, standard=std)
            w_at_3khz = auditory_weighting_db(3.0, g, standard=std)
            print(
                f"  {g:3s}: f_max={fmax:6.2f} kHz, C_pub={p['C_db']:.2f}, "
                f"C_exact={c_ex:.4f}, W(100Hz)={w_at_100hz:6.1f} dB, W(3kHz)={w_at_3khz:6.1f} dB"
            )
    for d in (3.0, 6.0, 10.0, 15.0):
        print(
            f"Delta NL = +{d:4.1f} dB -> LSR(cyl/prac/sph) = "
            f"{listening_space_reduction_pct(d, 10.0):.1f}% / "
            f"{listening_space_reduction_pct(d, 15.0):.1f}% / "
            f"{listening_space_reduction_pct(d, 20.0):.1f}%"
        )


if __name__ == "__main__":
    main()
