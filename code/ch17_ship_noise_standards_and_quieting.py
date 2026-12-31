#!/usr/bin/env python3
"""Chapter 17 computational demonstrations: Ship noise standards (ICES CRR 209 & DNV
SILENT), ISO 17208-2 Lloyd's mirror dipole-to-monopole correction, and Ross (1976)
vessel speed scaling with transit-integrated sound exposure level (SEL) trade-off.

Generates one publication-quality three-panel figure in ``figures/``:
``fig17_ices209_dnv_silent_and_speed.png``:
  (a) Vessel quieting criteria curves (1/3-octave band levels, 10 Hz to 100 kHz):
      ICES CRR 209 (11 kt, converted from 1 Hz spectral density to 1/3-octave band),
      DNV SILENT-R (Research), DNV SILENT-F (Fishery, Light Search), and DNV SILENT-E
      (Environmental, Quiet Cruise & Transit), contrasted against a representative
      unquieted large commercial container ship band (McKenna et al. 2012/2013).
  (b) ISO 17208-2:2019 Lloyd's mirror surface-image dipole-to-monopole correction
      Delta L_LM(f, d_s, theta) for nominal source depth d_s = 6.0 m (draught D = 8.6 m)
      and c = 1500 m/s: decidecade-averaged individual angles (15, 30, 45 deg), exact
      3-hydrophone power average, and ISO 17208-2 rational approximation converging to
      the -3.01 dB (-10 log10 2) incoherent high-frequency asymptote.
  (c) Ross (1976) speed scaling of broadband source level Delta L_S(V) and transit-
      integrated sound exposure level Delta L_E,transit(V) across 8 to 18 kt relative
      to V_0 = 15 kt (cavitation inception speed V_CIS = 10 kt), explicitly showing
      the +10 log10(V_0 / V) passage-duration penalty alongside net SEL savings at
      10% slow steaming (13.5 kt) and ECHO Haro Strait slowdown speed (11 kt).

Uses only Python stdlib + numpy + scipy + matplotlib (fully offline).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Base-10 decidecade (IEC 61260 / ISO 18405) bandwidth factor:
# G = 10^(1/20), bandwidth ratio Delta_f / f_c = G - 1/G = 0.230768...
DECIDECADE_HALF_RATIO: float = 10.0 ** (1.0 / 20.0)
DECIDECADE_BW_RATIO: float = DECIDECADE_HALF_RATIO - 1.0 / DECIDECADE_HALF_RATIO


def cavitation_number(
    p_ambient_pa: float,
    p_vapor_pa: float,
    rho_kg_m3: float,
    velocity_m_s: float,
) -> float:
    """Dimensionless cavitation number sigma = (p_0 - p_v) / (0.5 * rho * U^2)."""
    if velocity_m_s <= 0.0:
        raise ValueError("velocity_m_s must be strictly positive.")
    return float((p_ambient_pa - p_vapor_pa) / (0.5 * rho_kg_m3 * velocity_m_s**2))


def ices_209_1hz(freq_hz: np.ndarray | float) -> np.ndarray:
    """ICES CRR 209 (Mitson 1995) upper limit in 1 Hz bandwidth (dB re 1 uPa^2 m^2 / Hz)
    at 11 kt free-running speed across 1 Hz to 100 kHz.

      L_S,1Hz(f) = 135 - 1.66 * log10(f)          for 1 Hz <= f <= 1 kHz
      L_S,1Hz(f) = 130 - 22.0 * log10(f / 1000)   for 1 kHz < f <= 100 kHz
    """
    f = np.asarray(freq_hz, dtype=float)
    low = 135.0 - 1.66 * np.log10(f)
    high = 130.0 - 22.0 * np.log10(f / 1000.0)
    return np.where(f <= 1000.0, low, high)


def ices_209_third_octave(freq_hz: np.ndarray | float) -> np.ndarray:
    """ICES CRR 209 limit converted to 1/3-octave (decidecade) band level
    (dB re 1 uPa m) by adding 10*log10(Delta_f) = 10*log10(0.23077 * f).
    """
    f = np.asarray(freq_hz, dtype=float)
    return ices_209_1hz(f) + 10.0 * np.log10(DECIDECADE_BW_RATIO * f)


def dnv_silent_limit(freq_hz: np.ndarray | float, notation: str = "R") -> np.ndarray:
    """DNV SILENT class notation 1/3-octave band radiated noise limit curves
    (dB re 1 uPa m) from 10 Hz to 100 kHz (DNV Rules Pt. 6 Ch. 6 Sec. 3 / Pt. 6 Ch. 24).

    Supported ``notation`` keys:
      - ``"R"``: SILENT-R (Research, 11 kt)
      - ``"F_light"``: SILENT-F (Fishery, Light Search)
      - ``"F_heavy"``: SILENT-F (Fishery, Heavy Towing)
      - ``"E_quiet"``: SILENT-E (Environmental, Quiet Cruise)
      - ``"E_transit"``: SILENT-E (Environmental, Transit)
    """
    f = np.asarray(freq_hz, dtype=float)
    f_khz = f / 1000.0
    if notation == "R":
        seg1 = 171.8 - 22.5 * np.log10(f)
        seg2 = 128.7 + 8.3 * np.log10(f)
        seg3 = 153.6 - 12.0 * np.log10(f_khz)
        return np.where(f < 25.0, seg1, np.where(f <= 1000.0, seg2, seg3))
    if notation == "F_light":
        seg1 = 162.0 - 6.0 * np.log10(f)
        seg2 = 138.0 + 6.0 * np.log10(f)
        seg3 = 156.0 - 13.2 * np.log10(f_khz)
        return np.where(f < 100.0, seg1, np.where(f <= 1000.0, seg2, seg3))
    if notation == "F_heavy":
        seg1 = 178.0 - 8.0 * np.log10(f)
        seg2 = np.full_like(f, 162.0, dtype=float)
        seg3 = 162.0 - 15.0 * np.log10(f_khz)
        return np.where(f < 100.0, seg1, np.where(f <= 1000.0, seg2, seg3))
    if notation == "E_quiet":
        seg1 = 171.0 - 3.0 * np.log10(f)
        seg2 = 162.0 - 12.0 * np.log10(f_khz)
        return np.where(f <= 1000.0, seg1, seg2)
    if notation == "E_transit":
        seg1 = 183.0 - 5.0 * np.log10(f)
        seg2 = 168.0 - 12.0 * np.log10(f_khz)
        return np.where(f <= 1000.0, seg1, seg2)
    raise ValueError(f"Unsupported DNV SILENT notation: {notation!r}")


def lloyds_mirror_decidecade_factor(
    freq_hz: np.ndarray | float,
    source_depth_m: float,
    angle_deg: float,
    c_m_s: float = 1500.0,
) -> np.ndarray:
    """Exact analytical decidecade-band average of the coherent Lloyd's mirror
    squared-pressure factor F_LM = 4 * sin^2(k * d_s * sin(theta))
    = 2 * (1 - cos(2 * k * d_s * sin(theta))) over [f_c / G, f_c * G].
    """
    f = np.asarray(freq_hz, dtype=float)
    k = 2.0 * np.pi * f / c_m_s
    theta = np.deg2rad(angle_deg)
    a = 2.0 * k * source_depth_m * np.sin(theta)
    u1 = 1.0 / DECIDECADE_HALF_RATIO
    u2 = DECIDECADE_HALF_RATIO
    # Safe small-argument limit: 2*(1 - (sin(a*u2)-sin(a*u1))/(a*(u2-u1))) -> a^2*(u2^3-u1^3)/(3*(u2-u1))
    with np.errstate(divide="ignore", invalid="ignore"):
        sinc_term = (np.sin(a * u2) - np.sin(a * u1)) / (a * (u2 - u1))
    small_val = (a**2) * (u2**3 - u1**3) / (3.0 * (u2 - u1))
    return np.where(np.abs(a) < 1e-6, small_val, 2.0 * (1.0 - sinc_term))


def lloyds_mirror_decidecade_db(
    freq_hz: np.ndarray | float,
    source_depth_m: float,
    angle_deg: float,
    c_m_s: float = 1500.0,
) -> np.ndarray:
    """Dipole-to-monopole correction Delta L = -10*log10(F_LM_avg) (dB) such that
    L_S = L_RN + Delta L for a single hydrophone at depression angle ``angle_deg``.
    """
    factor = lloyds_mirror_decidecade_factor(freq_hz, source_depth_m, angle_deg, c_m_s)
    return -10.0 * np.log10(factor)


def iso17208_2_three_angle_exact_db(
    freq_hz: np.ndarray | float,
    source_depth_m: float,
    c_m_s: float = 1500.0,
) -> np.ndarray:
    """Exact 3-hydrophone power-averaged decidecade Lloyd's mirror correction (dB)
    for ISO 17208-1 nominal depression angles 15, 30, and 45 deg.
    """
    f15 = lloyds_mirror_decidecade_factor(freq_hz, source_depth_m, 15.0, c_m_s)
    f30 = lloyds_mirror_decidecade_factor(freq_hz, source_depth_m, 30.0, c_m_s)
    f45 = lloyds_mirror_decidecade_factor(freq_hz, source_depth_m, 45.0, c_m_s)
    return -10.0 * np.log10((f15 + f30 + f45) / 3.0)


def iso17208_2_correction_db(
    freq_hz: np.ndarray | float,
    source_depth_m: float,
    c_m_s: float = 1500.0,
) -> np.ndarray:
    """ISO 17208-2:2019 three-hydrophone (15, 30, 45 deg) rational dipole-to-monopole
    correction Delta L (dB), where L_S = L_RN + Delta L and d_s = 0.7 * draught:

      Delta L = -10 * log10( (2*(k*d_s)^4 + 14*(k*d_s)^2) / (14 + 2*(k*d_s)^2 + (k*d_s)^4) )
    """
    f = np.asarray(freq_hz, dtype=float)
    kd = (2.0 * np.pi * f / c_m_s) * source_depth_m
    kd2 = kd**2
    kd4 = kd2**2
    factor = (2.0 * kd4 + 14.0 * kd2) / (14.0 + 2.0 * kd2 + kd4)
    return -10.0 * np.log10(factor)


def ross_speed_scaling_db(
    speed_kt: np.ndarray | float,
    ref_speed_kt: float = 15.0,
    exponent: float = 5.0,
    cis_kt: float = 10.0,
    sub_cis_exponent: float = 2.0,
) -> np.ndarray:
    """Piecewise Ross (1976) broadband source-level change Delta L_S(V) relative to
    reference speed ``ref_speed_kt`` (in knots), transitioning at Cavitation Inception
    Speed ``cis_kt``:
      - Above V_CIS: 10 * exponent * log10(V / V_0)  (50--60 log10 V)
      - Below V_CIS: continuous slope 10 * sub_cis_exponent * log10(V / V_CIS)
    """
    v = np.asarray(speed_kt, dtype=float)
    if ref_speed_kt < cis_kt:
        raise ValueError("ref_speed_kt must be >= cis_kt for this piecewise scaling.")
    delta_at_cis = 10.0 * exponent * np.log10(cis_kt / ref_speed_kt)
    above = 10.0 * exponent * np.log10(v / ref_speed_kt)
    below = delta_at_cis + 10.0 * sub_cis_exponent * np.log10(v / cis_kt)
    return np.where(v >= cis_kt, above, below)


def transit_sel_delta_db(
    speed_kt: np.ndarray | float,
    ref_speed_kt: float = 15.0,
    exponent: float = 5.0,
    cis_kt: float = 10.0,
    sub_cis_exponent: float = 2.0,
) -> np.ndarray:
    """Net change in transit-integrated Sound Exposure Level (Delta L_E,transit, dB)
    for a fixed corridor length, combining source-level reduction with the
    +10*log10(V_0 / V) duration penalty of slower passage.
    """
    v = np.asarray(speed_kt, dtype=float)
    delta_sl = ross_speed_scaling_db(v, ref_speed_kt, exponent, cis_kt, sub_cis_exponent)
    duration_penalty = 10.0 * np.log10(ref_speed_kt / v)
    return delta_sl + duration_penalty


def representative_container_ship_third_octave(freq_hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Representative 1/3-octave monopole source-level envelope (lower/upper bounds,
    dB re 1 uPa m) for a large unquieted commercial container ship at 15--20 kt
    (synthesizing McKenna et al. 2012, 2013 & Gassmann et al. 2017 broadband shapes).
    """
    f = np.asarray(freq_hz, dtype=float)
    # Peak around 40-63 Hz (~176-184 dB in 1/3-oct), rolling off ~-10 dB/decade above 80 Hz
    # (equivalent to -20 dB/decade in 1 Hz PSD, typical of fully developed cavitation)
    # and rising +12 dB/decade from 10 to 50 Hz.
    f0 = 55.0
    shape = -10.0 * np.log10((f0 / f) ** 1.4 + (f / f0) ** 1.0)
    center = 181.0 + shape
    return center - 4.0, center + 4.0


def generate_figure(out_path: str | Path) -> dict[str, Any]:
    """Generate the three-panel Chapter 17 figure and return key diagnostic metrics."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # Colorblind-safe Okabe-Ito palette
    c_blue = "#0072B2"
    c_vermilion = "#D55E00"
    c_green = "#009E73"
    c_purple = "#CC79A7"
    c_amber = "#E69F00"
    c_sky = "#56B4E9"
    c_dark = "#1F2937"
    c_gray = "#6B7280"

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.25), dpi=240)
    fig.subplots_adjust(left=0.052, right=0.988, top=0.865, bottom=0.14, wspace=0.25)

    # =========================================================================
    # Panel (a): ICES CRR 209 vs DNV SILENT-R / SILENT-F / SILENT-E
    # =========================================================================
    ax0 = axes[0]
    f_std = np.logspace(1, 5, 600)
    ices_13 = ices_209_third_octave(f_std)
    dnv_r = dnv_silent_limit(f_std, "R")
    dnv_fl = dnv_silent_limit(f_std, "F_light")
    dnv_eq = dnv_silent_limit(f_std, "E_quiet")
    dnv_et = dnv_silent_limit(f_std, "E_transit")
    ship_lo, ship_hi = representative_container_ship_third_octave(f_std)

    ax0.fill_between(
        f_std,
        ship_lo,
        ship_hi,
        color=c_gray,
        alpha=0.20,
        label="Unquieted container ship (15–20 kt)",
    )
    ax0.plot(f_std, dnv_et, color=c_vermilion, lw=1.7, ls="-.", label="DNV SILENT-E (Transit)")
    ax0.plot(f_std, dnv_eq, color=c_amber, lw=1.9, ls="-", label="DNV SILENT-E (Quiet Cruise)")
    ax0.plot(f_std, dnv_fl, color=c_purple, lw=1.8, ls="-", label="DNV SILENT-F (Light Search)")
    ax0.plot(f_std, dnv_r, color=c_blue, lw=2.2, ls="-", label="DNV SILENT-R (Research, 11 kt)")
    ax0.plot(f_std, ices_13, color=c_dark, lw=1.7, ls="--", label="ICES CRR 209 (11 kt, 1/3-oct equiv.)")

    # Subtle biological / sonar frequency band highlights at bottom
    ax0.axvspan(15.0, 200.0, color=c_sky, alpha=0.09, zorder=0)
    ax0.axvspan(18000.0, 100000.0, color=c_green, alpha=0.09, zorder=0)
    ax0.text(55.0, 121.5, "Baleen whales\n& fish hearing", ha="center", va="bottom", fontsize=7.0, color="#0369A1")
    ax0.text(42000.0, 121.5, "Scientific\nsonars", ha="center", va="bottom", fontsize=7.0, color="#047857")

    ax0.annotate(
        "Sub-25 Hz relaxation\n(SILENT-R vs. ICES)",
        xy=(14.0, 146.0),
        xytext=(24.0, 129.0),
        fontsize=7.0,
        color=c_blue,
        arrowprops={"arrowstyle": "->", "color": c_blue, "lw": 0.9},
    )

    ax0.set_xscale("log")
    ax0.set_xlim(10.0, 1e5)
    ax0.set_ylim(120.0, 192.0)
    ax0.set_xlabel("1/3-Octave Center Frequency $f$ (Hz)")
    ax0.set_ylabel(r"1/3-Octave Source Level Limit (dB re $1\,\mu\mathrm{Pa\,m}$)")
    ax0.set_title("(a) ICES CRR 209 & DNV SILENT Limits")
    ax0.grid(True, which="major", ls=":", alpha=0.55)
    ax0.grid(True, which="minor", ls=":", alpha=0.22)
    ax0.legend(loc="upper right", frameon=True, framealpha=0.92)

    # =========================================================================
    # Panel (b): ISO 17208-2 Lloyd's Mirror Dipole-to-Monopole Correction
    # =========================================================================
    ax1 = axes[1]
    d_s = 6.0  # Nominal source depth (m) for draught D = 8.6 m (d_s = 0.7 * D)
    c_w = 1500.0
    f_lm = np.logspace(1.0, np.log10(2000.0), 500)
    dl_15 = lloyds_mirror_decidecade_db(f_lm, d_s, 15.0, c_w)
    dl_30 = lloyds_mirror_decidecade_db(f_lm, d_s, 30.0, c_w)
    dl_45 = lloyds_mirror_decidecade_db(f_lm, d_s, 45.0, c_w)
    dl_exact3 = iso17208_2_three_angle_exact_db(f_lm, d_s, c_w)
    dl_iso = iso17208_2_correction_db(f_lm, d_s, c_w)

    ax1.axhline(-3.0103, color=c_gray, lw=1.1, ls=":", label=r"High-$f$ asymptote ($-10\log_{10} 2 = -3.01$ dB)")
    ax1.axhline(0.0, color="#9CA3AF", lw=0.8, ls="-", alpha=0.6)
    ax1.plot(f_lm, dl_15, color=c_sky, lw=1.3, alpha=0.9, label=r"$\theta = 15^\circ$ (decidecade avg.)")
    ax1.plot(f_lm, dl_30, color=c_green, lw=1.3, alpha=0.9, label=r"$\theta = 30^\circ$ (decidecade avg.)")
    ax1.plot(f_lm, dl_45, color=c_purple, lw=1.3, alpha=0.9, label=r"$\theta = 45^\circ$ (decidecade avg.)")
    ax1.plot(f_lm, dl_exact3, color=c_dark, lw=1.8, ls="--", label="Exact 3-angle power average")
    ax1.plot(f_lm, dl_iso, color=c_vermilion, lw=2.3, ls="-", label="ISO 17208-2 rational fit")

    f_kd1 = c_w / (2.0 * np.pi * d_s)  # 39.79 Hz
    ax1.axvline(f_kd1, color=c_blue, lw=1.0, ls="--", alpha=0.75)
    ax1.text(
        f_kd1 * 1.12,
        15.8,
        f"$k d_s = 1$\n($f = {f_kd1:.1f}$ Hz)",
        fontsize=7.3,
        color=c_blue,
        va="top",
    )
    ax1.annotate(
        "Dipole cancellation:\n$L_S \\gg L_{\\mathrm{RN}}$\n(+20 dB/decade)",
        xy=(14.0, 8.5),
        xytext=(11.2, 20.0),
        fontsize=7.0,
        color=c_dark,
        arrowprops={"arrowstyle": "->", "color": c_dark, "lw": 0.9},
    )
    ax1.annotate(
        "1st constructive lobe\novershoot ($-4.1$ dB)",
        xy=(115.0, -4.05),
        xytext=(230.0, -8.5),
        fontsize=7.0,
        color=c_vermilion,
        arrowprops={"arrowstyle": "->", "color": c_vermilion, "lw": 0.9},
    )

    ax1.set_xscale("log")
    ax1.set_xlim(10.0, 2000.0)
    ax1.set_ylim(-9.5, 27.5)
    ax1.set_xlabel("Frequency $f$ (Hz)  [$d_s = 6.0$ m, $D = 8.6$ m]")
    ax1.set_ylabel(r"Correction $\Delta L_{\mathrm{LM}} = L_S - L_{\mathrm{RN}}$ (dB)")
    ax1.set_title("(b) ISO 17208-2 Lloyd's Mirror Correction")
    ax1.grid(True, which="major", ls=":", alpha=0.55)
    ax1.grid(True, which="minor", ls=":", alpha=0.22)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # =========================================================================
    # Panel (c): Ross (1976) Speed Scaling & Transit-Integrated SEL Trade-Off
    # =========================================================================
    ax2 = axes[2]
    v_kt = np.linspace(8.0, 18.0, 400)
    v0 = 15.0
    v_cis = 10.0

    dsl_m5 = ross_speed_scaling_db(v_kt, v0, exponent=5.0, cis_kt=v_cis, sub_cis_exponent=2.0)
    dsl_m6 = ross_speed_scaling_db(v_kt, v0, exponent=6.0, cis_kt=v_cis, sub_cis_exponent=2.0)
    dsel_m5 = transit_sel_delta_db(v_kt, v0, exponent=5.0, cis_kt=v_cis, sub_cis_exponent=2.0)
    dsel_m6 = transit_sel_delta_db(v_kt, v0, exponent=6.0, cis_kt=v_cis, sub_cis_exponent=2.0)
    dur_pen = 10.0 * np.log10(v0 / v_kt)

    ax2.axvspan(8.0, v_cis, color=c_green, alpha=0.08, zorder=0)
    ax2.axvline(v_cis, color=c_green, lw=1.1, ls="--", alpha=0.8)
    ax2.axvline(v0, color="#9CA3AF", lw=0.9, ls=":")
    ax2.axhline(0.0, color="#9CA3AF", lw=0.8, ls="-", alpha=0.6)

    ax2.plot(v_kt, dur_pen, color=c_gray, lw=1.5, ls=":", label=r"Transit duration penalty $+10\log_{10}(V_0/V)$")
    ax2.plot(v_kt, dsl_m5, color=c_blue, lw=2.1, ls="-", label=r"Source level $\Delta L_S$ ($50\log_{10} V$)")
    ax2.plot(v_kt, dsel_m5, color=c_vermilion, lw=2.1, ls="-", label=r"Transit SEL $\Delta L_E$ ($40\log_{10} V$ net)")
    ax2.plot(v_kt, dsl_m6, color=c_blue, lw=1.4, ls="--", label=r"Source level $\Delta L_S$ ($60\log_{10} V$)")
    ax2.plot(v_kt, dsel_m6, color=c_vermilion, lw=1.4, ls="--", label=r"Transit SEL $\Delta L_E$ ($50\log_{10} V$ net)")

    # Highlight ECHO Haro Strait target (11 kt) and 10% slow steaming (13.5 kt)
    sl_11_m5 = float(ross_speed_scaling_db(11.0, v0, 5.0, v_cis))
    sel_11_m5 = float(transit_sel_delta_db(11.0, v0, 5.0, v_cis))
    sl_135_m5 = float(ross_speed_scaling_db(13.5, v0, 5.0, v_cis))
    sel_135_m5 = float(transit_sel_delta_db(13.5, v0, 5.0, v_cis))

    ax2.scatter([11.0, 11.0], [sl_11_m5, sel_11_m5], color=[c_blue, c_vermilion], s=32, zorder=5)
    ax2.scatter([13.5, 13.5], [sl_135_m5, sel_135_m5], color=[c_blue, c_vermilion], s=26, zorder=5, marker="s")

    ax2.text(8.95, 5.4, "Sub-CIS\n(quiet)", ha="center", va="top", fontsize=7.2, color="#047857", fontweight="bold")
    ax2.annotate(
        f"ECHO 11 kt ($50\\log_{{10}} V$):\n$\\Delta L_S = {sl_11_m5:.1f}$ dB\n$\\Delta L_E = {sel_11_m5:.1f}$ dB",
        xy=(11.0, sel_11_m5),
        xytext=(8.22, -3.2),
        fontsize=6.9,
        color=c_dark,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#D1D5DB", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": c_vermilion, "lw": 0.95},
    )
    ax2.annotate(
        f"$-10\\%$ speed (13.5 kt):\n$\\Delta L_S = {sl_135_m5:.1f}$ dB, $\\Delta L_E = {sel_135_m5:.1f}$ dB",
        xy=(13.5, sl_135_m5),
        xytext=(10.35, 3.65),
        fontsize=6.9,
        color=c_dark,
        arrowprops={"arrowstyle": "->", "color": c_blue, "lw": 0.85},
    )

    ax2.set_xlim(8.0, 18.0)
    ax2.set_ylim(-14.5, 6.2)
    ax2.set_xlabel(r"Vessel Speed $V$ (knots)  [$V_0 = 15$ kt, $V_{\mathrm{CIS}} = 10$ kt]")
    ax2.set_ylabel("Level Change Relative to 15 kt (dB)")
    ax2.set_title("(c) Ross Speed Scaling & Transit SEL Trade-Off")
    ax2.grid(True, which="major", ls=":", alpha=0.55)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Ship Underwater Radiated Noise: Quieting Standards, Lloyd's Mirror Correction, and Speed-Reduction Trade-Offs",
        fontsize=11.5,
        fontweight="bold",
        y=0.965,
    )

    fig.savefig(out_file, dpi=240)
    plt.close(fig)

    max_iso_err = float(np.max(np.abs(dl_exact3 - dl_iso)))
    return {
        "figure_path": str(out_file),
        "ices_1khz_1hz_db": float(ices_209_1hz(1000.0)),
        "ices_1khz_third_oct_db": float(ices_209_third_octave(1000.0)),
        "dnv_r_1khz_db": float(dnv_silent_limit(1000.0, "R")),
        "dnv_e_quiet_1khz_db": float(dnv_silent_limit(1000.0, "E_quiet")),
        "dnv_e_transit_1khz_db": float(dnv_silent_limit(1000.0, "E_transit")),
        "iso17208_2_hf_limit_db": float(iso17208_2_correction_db(10000.0, d_s, c_w)),
        "iso17208_2_max_diff_vs_exact3_db": max_iso_err,
        "echo_11kt_sl_m5_db": sl_11_m5,
        "echo_11kt_sel_m5_db": sel_11_m5,
        "slow10pct_sl_m5_db": sl_135_m5,
        "slow10pct_sel_m5_db": sel_135_m5,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = root / "figures" / "fig17_ices209_dnv_silent_and_speed.png"
    summary = generate_figure(out)
    for k, v in summary.items():
        print(f"{k}: {v}")
