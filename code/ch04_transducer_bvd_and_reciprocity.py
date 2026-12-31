#!/usr/bin/env python3
"""Chapter 4: Butterworth-Van Dyke (BVD) transducer model, three-transducer reciprocity, and cavitation limits.

Generates figures/fig04_bvd_impedance_and_tvr.png using only Python stdlib,
NumPy, SciPy, and Matplotlib (runs completely offline).

Conventions:
- Electrical impedance Z(f) and admittance Y(f) follow the IEEE Std 176 /
  Sherman & Butler (2007) e^{+j omega t} circuit convention, where capacitive
  susceptance is +omega*C0 and inductive reactance is +omega*Lm. (Under the
  ocean-acoustics e^{-i omega t} convention used for wave fields in Ch. 1,
  complex conjugation applies: j <-> -i.)
- Acoustic reference pressure p_ref = 1e-6 Pa (ISO 18405:2017).
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import j1

ArrayLike = Union[float, np.ndarray]

# Physical constants (nominal seawater)
RHO_WATER_DEFAULT = 1025.0  # kg m^-3
C_WATER_DEFAULT = 1500.0  # m s^-1
G_ACCEL_DEFAULT = 9.80665  # m s^-2
P_ATM_PA = 101325.0  # Pa (1 standard atmosphere)
P_REF_WATER_PA = 1.0e-6  # 1 microPascal (ISO 18405:2017)

# Canonical 30 kHz PZT-4 underwater Tonpilz projector BVD parameters (water-loaded)
TONPILZ_C0_F = 8.0e-9  # Clamped capacitance: 8.0 nF
TONPILZ_CM_F = 2.8e-9  # Motional capacitance: 2.8 nF
TONPILZ_FS_HZ = 30000.0  # Series mechanical resonance: 30.0 kHz
TONPILZ_LM_H = 1.0 / ((2.0 * np.pi * TONPILZ_FS_HZ) ** 2 * TONPILZ_CM_F)  # ~10.051 mH
TONPILZ_RM_OHM = 210.0  # Water-loaded motional resistance: 210 Ohm (Qm ~= 9.0)
TONPILZ_ETA_EA = 0.70  # Electroacoustic efficiency at resonance
TONPILZ_HEAD_RADIUS_M = 0.025  # 50 mm diameter radiating head (ka = pi at 30 kHz)


def bvd_admittance_impedance(
    freq_hz: ArrayLike,
    C0: float,
    Rm: float,
    Lm: float,
    Cm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute complex electrical admittance Y(f) [S] and impedance Z(f) [Ohm] for the BVD circuit.

    Parameters
    ----------
    freq_hz : float or ndarray
        Frequency in Hz (strictly positive).
    C0 : float
        Clamped (blocked) dielectric capacitance in F.
    Rm : float
        Motional resistance (mechanical + acoustic radiation loss) in Ohm.
    Lm : float
        Motional inductance (effective mass) in H.
    Cm : float
        Motional capacitance (effective compliance) in F.

    Returns
    -------
    Y, Z : tuple of ndarray
        Complex admittance Y = G + jB in S and impedance Z = 1/Y in Ohm
        under the e^{+j omega t} circuit convention.
    """
    if C0 <= 0.0 or Rm <= 0.0 or Lm <= 0.0 or Cm <= 0.0:
        raise ValueError("BVD parameters C0, Rm, Lm, Cm must be strictly positive.")
    f = np.asarray(freq_hz, dtype=float)
    if np.any(f <= 0.0):
        raise ValueError("Frequency freq_hz must be strictly positive.")
    omega = 2.0 * np.pi * f
    z_m = Rm + 1j * (omega * Lm - 1.0 / (omega * Cm))
    y_m = 1.0 / z_m
    y_total = 1j * omega * C0 + y_m
    z_total = 1.0 / y_total
    return y_total, z_total


def bvd_resonance_frequencies(C0: float, Lm: float, Cm: float) -> dict[str, float]:
    """Compute lossless series resonance f_s, parallel antiresonance f_p, and coupling k_eff.

    Parameters
    ----------
    C0 : float
        Clamped capacitance in F.
    Lm : float
        Motional inductance in H.
    Cm : float
        Motional capacitance in F.

    Returns
    -------
    dict[str, float]
        Dictionary with keys:
        - f_s_hz: series (mechanical) resonance frequency in Hz
        - f_p_hz: parallel (antiresonance) frequency in Hz
        - k_eff: effective electromechanical coupling coefficient (dimensionless)
        - k_eff_sq: squared effective coupling coefficient (f_p^2 - f_s^2) / f_p^2
        - capacitance_ratio: C0 / Cm
    """
    if C0 <= 0.0 or Lm <= 0.0 or Cm <= 0.0:
        raise ValueError("C0, Lm, and Cm must be strictly positive.")
    f_s = 1.0 / (2.0 * np.pi * np.sqrt(Lm * Cm))
    f_p = f_s * np.sqrt(1.0 + Cm / C0)
    k_eff_sq = (f_p**2 - f_s**2) / (f_p**2)
    return {
        "f_s_hz": float(f_s),
        "f_p_hz": float(f_p),
        "k_eff": float(np.sqrt(k_eff_sq)),
        "k_eff_sq": float(k_eff_sq),
        "capacitance_ratio": float(C0 / Cm),
    }


def bvd_quality_factor(Rm: float, Lm: float, Cm: float) -> float:
    """Return dimensionless mechanical quality factor Q_m = (1/Rm) * sqrt(Lm / Cm)."""
    if Rm <= 0.0 or Lm <= 0.0 or Cm <= 0.0:
        raise ValueError("Rm, Lm, and Cm must be strictly positive.")
    return float((1.0 / Rm) * np.sqrt(Lm / Cm))


def baffled_piston_directivity(
    freq_hz: ArrayLike,
    radius_m: float,
    c_water: float = C_WATER_DEFAULT,
) -> np.ndarray:
    """Return on-axis directivity factor D(f) of a circular piston in a rigid infinite baffle.

    D(f) = (ka)^2 / (1 - 2 J1(2ka) / (2ka)), approaching 2 (3.01 dB) as ka -> 0.
    """
    if radius_m <= 0.0 or c_water <= 0.0:
        raise ValueError("radius_m and c_water must be strictly positive.")
    f = np.asarray(freq_hz, dtype=float)
    if np.any(f <= 0.0):
        raise ValueError("freq_hz must be strictly positive.")
    ka = 2.0 * np.pi * f * radius_m / c_water
    x = 2.0 * ka
    # Taylor-safe handling for small ka
    r1 = np.where(x > 1e-4, 1.0 - 2.0 * j1(x) / x, 0.5 * ka**2)
    return np.where(x > 1e-4, (ka**2) / r1, 2.0)


def tonpilz_tvr_db(
    freq_hz: ArrayLike,
    C0: float = TONPILZ_C0_F,
    Rm: float = TONPILZ_RM_OHM,
    Lm: float = TONPILZ_LM_H,
    Cm: float = TONPILZ_CM_F,
    eta_ea: float = TONPILZ_ETA_EA,
    radius_m: float = TONPILZ_HEAD_RADIUS_M,
    rho: float = RHO_WATER_DEFAULT,
    c_water: float = C_WATER_DEFAULT,
) -> np.ndarray:
    """Compute representative Transmitting Voltage Response (dB re 1 uPa m V^-1) from BVD power balance.

    Uses radiated acoustic power Pi_ac = eta_ea * G(f) * |V|^2 and baffled-piston
    directivity factor D(f):
        S_V(f) = sqrt(rho * c * D(f) * eta_ea * G(f) / (4 * pi))  [Pa m V^-1].
    """
    if not (0.0 < eta_ea <= 1.0):
        raise ValueError("Electroacoustic efficiency eta_ea must be in (0, 1].")
    if rho <= 0.0 or c_water <= 0.0:
        raise ValueError("rho and c_water must be strictly positive.")
    y_total, _ = bvd_admittance_impedance(freq_hz, C0, Rm, Lm, Cm)
    conductance = np.real(y_total)
    d_factor = baffled_piston_directivity(freq_hz, radius_m, c_water=c_water)
    s_v_pa_m_per_v = np.sqrt(rho * c_water * d_factor * eta_ea * conductance / (4.0 * np.pi))
    return 20.0 * np.log10(s_v_pa_m_per_v / P_REF_WATER_PA)


def reciprocity_parameter_spherical(
    freq_hz: ArrayLike,
    d_m: float,
    rho: float = RHO_WATER_DEFAULT,
) -> np.ndarray | float:
    """Compute the spherical-wave reciprocity parameter J_s = 2 * d / (rho * f) in m^4 s kg^-1 (m^3 Pa^-1 s^-1).

    Parameters
    ----------
    freq_hz : float or ndarray
        Acoustic frequency in Hz (strictly positive).
    d_m : float
        Acoustic center separation distance between transducers in m (strictly positive).
    rho : float, optional
        Water density in kg m^-3 (default 1025.0 kg m^-3).
    """
    if d_m <= 0.0 or rho <= 0.0:
        raise ValueError("Separation distance d_m and density rho must be strictly positive.")
    f = np.asarray(freq_hz, dtype=float)
    if np.any(f <= 0.0):
        raise ValueError("Frequency freq_hz must be strictly positive.")
    j_s = (2.0 * d_m) / (rho * f)
    return float(j_s) if np.ndim(freq_hz) == 0 else j_s


def three_transducer_ffvs(
    v_ab: ArrayLike,
    v_ac: ArrayLike,
    v_bc: ArrayLike,
    i_a: ArrayLike,
    i_b: ArrayLike,
    freq_hz: ArrayLike,
    d_m: float,
    rho: float = RHO_WATER_DEFAULT,
) -> dict[str, np.ndarray | float]:
    """Compute hydrophone C free-field voltage sensitivity (FFVS) by three-transducer reciprocity.

    Transducer A acts as projector, transducer B is a reciprocal auxiliary transducer,
    and transducer C is the hydrophone under calibration (IEC 60565-1:2020; ANSI/ASA S1.20-2012).
    All three pairwise measurements share separation d_m:
        Z_AB = |v_ab| / |i_a|,  Z_AC = |v_ac| / |i_a|,  Z_BC = |v_bc| / |i_b|
        M_C  = sqrt(J_s * Z_AC * Z_BC / Z_AB)   [V Pa^-1]

    Parameters
    ----------
    v_ab, v_ac, v_bc : float or ndarray (real or complex)
        Open-circuit receive voltages (V) for pairs A->B, A->C, and B->C.
    i_a, i_b : float or ndarray (real or complex)
        Projector drive currents (A) for transducer A and transducer B.
    freq_hz : float or ndarray
        Calibration frequency in Hz.
    d_m : float
        Transducer separation distance in m.
    rho : float, optional
        Water density in kg m^-3 (default 1025.0).

    Returns
    -------
    dict
        Keys: M_c_v_per_pa (V Pa^-1), M_c_db_re_1v_per_upa (dB re 1 V uPa^-1),
        J_s (m^3 Pa^-1 s^-1), Z_ab_ohm, Z_ac_ohm, Z_bc_ohm.
    """
    v_ab_mag = np.abs(np.asarray(v_ab))
    v_ac_mag = np.abs(np.asarray(v_ac))
    v_bc_mag = np.abs(np.asarray(v_bc))
    i_a_mag = np.abs(np.asarray(i_a))
    i_b_mag = np.abs(np.asarray(i_b))
    if np.any(v_ab_mag <= 0.0) or np.any(v_ac_mag <= 0.0) or np.any(v_bc_mag <= 0.0):
        raise ValueError("Measured voltages v_ab, v_ac, v_bc must have strictly positive magnitude.")
    if np.any(i_a_mag <= 0.0) or np.any(i_b_mag <= 0.0):
        raise ValueError("Drive currents i_a, i_b must have strictly positive magnitude.")

    z_ab = v_ab_mag / i_a_mag
    z_ac = v_ac_mag / i_a_mag
    z_bc = v_bc_mag / i_b_mag
    j_s = reciprocity_parameter_spherical(freq_hz, d_m, rho=rho)
    m_c = np.sqrt(j_s * z_ac * z_bc / z_ab)
    # 1 V / uPa = 1e6 V / Pa => M_dB = 20 log10(M_c / 1e6) = 20 log10(M_c) - 120
    m_c_db = 20.0 * np.log10(m_c * P_REF_WATER_PA)

    is_scalar = all(np.ndim(x) == 0 for x in (v_ab, v_ac, v_bc, i_a, i_b, freq_hz))
    if is_scalar:
        return {
            "M_c_v_per_pa": float(m_c),
            "M_c_db_re_1v_per_upa": float(m_c_db),
            "J_s": float(j_s),
            "Z_ab_ohm": float(z_ab),
            "Z_ac_ohm": float(z_ac),
            "Z_bc_ohm": float(z_bc),
        }
    return {
        "M_c_v_per_pa": m_c,
        "M_c_db_re_1v_per_upa": m_c_db,
        "J_s": j_s,
        "Z_ab_ohm": z_ab,
        "Z_ac_ohm": z_ac,
        "Z_bc_ohm": z_bc,
    }


def cavitation_threshold_intensity(
    depth_m: ArrayLike,
    f_khz: ArrayLike,
    pulse_ms: float = 10.0,
    rho: float = RHO_WATER_DEFAULT,
    c_water: float = C_WATER_DEFAULT,
) -> np.ndarray | float:
    """Empirical acoustic cavitation threshold intensity I_c in W cm^-2 (Urick 1983; Lurton 2010).

    Models median air-saturated seawater behavior:
    - Ambient hydrostatic pressure: P_amb(z) = P_atm + rho * g * z
    - Frequency-dependent tensile nucleation factor above ~10-20 kHz
    - Pulse-duration enhancement factor for short pulses (pulse_ms < ~10 ms)
    - Plane-wave intensity: I_c = P_c^2 / (2 * rho * c) converted from W m^-2 to W cm^-2.

    At z = 0 m, low frequency (f -> 1 kHz), and long CW pulse (pulse_ms -> inf),
    P_c -> 1 atm and I_c -> 0.334 W cm^-2 (~0.3 W cm^-2, Urick 1983 Sec. 4.4).

    Parameters
    ----------
    depth_m : float or ndarray
        Transducer submergence depth in m (>= 0).
    f_khz : float or ndarray
        Acoustic frequency in kHz (> 0).
    pulse_ms : float, optional
        Transmit pulse duration in ms (> 0, default 10.0 ms).
    rho : float, optional
        Seawater density in kg m^-3 (default 1025.0).
    c_water : float, optional
        Seawater sound speed in m s^-1 (default 1500.0).

    Returns
    -------
    float or ndarray
        Cavitation threshold intensity I_c in W cm^-2.
    """
    z = np.asarray(depth_m, dtype=float)
    f = np.asarray(f_khz, dtype=float)
    if np.any(z < 0.0):
        raise ValueError("depth_m must be non-negative.")
    if np.any(f <= 0.0):
        raise ValueError("f_khz must be strictly positive.")
    if pulse_ms <= 0.0 or rho <= 0.0 or c_water <= 0.0:
        raise ValueError("pulse_ms, rho, and c_water must be strictly positive.")

    # Hydrostatic pressure in atmospheres: 1 + rho*g*z / P_atm (~1 + z / 10.08)
    p_amb_atm = 1.0 + (rho * G_ACCEL_DEFAULT * z) / P_ATM_PA
    # Empirical frequency nucleation contribution matching Urick (1983) Fig. 4.14 median seawater:
    # flat below ~10 kHz (~1 atm), ~1.5 atm at 30 kHz, ~3.6 atm at 100 kHz, ~8.0 atm at 200 kHz.
    p_freq_atm = (f / 50.0) ** 1.4
    # Empirical short-pulse growth-time enhancement (Urick 1983 Fig. 4.16):
    # -> 1.0 as pulse_ms -> inf, ~1.16 at 10 ms, ~1.70 at 1 ms, ~2.10 at 0.5 ms.
    pulse_factor = 1.0 + 0.70 / (pulse_ms**0.65)

    p_c_pa = P_ATM_PA * (p_amb_atm + p_freq_atm) * pulse_factor
    i_c_w_per_m2 = (p_c_pa**2) / (2.0 * rho * c_water)
    i_c_w_per_cm2 = i_c_w_per_m2 * 1.0e-4

    is_scalar = np.ndim(depth_m) == 0 and np.ndim(f_khz) == 0
    return float(i_c_w_per_cm2) if is_scalar else i_c_w_per_cm2


def generate_figure(out_path: str | Path) -> Path:
    """Generate the 3-part Chapter 4 figure (BVD impedance/phase, admittance loop, TVR & cavitation)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )

    res = bvd_resonance_frequencies(TONPILZ_C0_F, TONPILZ_LM_H, TONPILZ_CM_F)
    f_s_khz = res["f_s_hz"] * 1e-3
    f_p_khz = res["f_p_hz"] * 1e-3
    k_eff = res["k_eff"]
    q_m = bvd_quality_factor(TONPILZ_RM_OHM, TONPILZ_LM_H, TONPILZ_CM_F)

    freq_hz = np.linspace(18000.0, 44000.0, 1200)
    freq_khz = freq_hz * 1e-3
    y_arr, z_arr = bvd_admittance_impedance(
        freq_hz, TONPILZ_C0_F, TONPILZ_RM_OHM, TONPILZ_LM_H, TONPILZ_CM_F
    )
    z_mag = np.abs(z_arr)
    z_phase_deg = np.rad2deg(np.angle(z_arr))
    g_ms = np.real(y_arr) * 1e3
    b_ms = np.imag(y_arr) * 1e3

    # Locate exact half-power frequencies (G = G_max / 2) for panel (b) annotations
    g_max_ms = 1e3 / TONPILZ_RM_OHM
    idx_fs = int(np.argmin(np.abs(freq_hz - res["f_s_hz"])))
    idx_fp = int(np.argmin(np.abs(freq_hz - res["f_p_hz"])))
    idx_f1 = int(np.argmin(np.abs(g_ms[:idx_fs] - 0.5 * g_max_ms)))
    idx_f2 = idx_fs + int(np.argmin(np.abs(g_ms[idx_fs:] - 0.5 * g_max_ms)))

    fig = plt.figure(figsize=(13.2, 8.8))
    outer = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.12, 1.0], wspace=0.26, hspace=0.33)

    # --- Panel (a): BVD Impedance Magnitude & Phase (stacked sub-axes) ---
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[1.2, 1.0], hspace=0.08)
    ax_zmag = fig.add_subplot(gs_a[0])
    ax_zphs = fig.add_subplot(gs_a[1], sharex=ax_zmag)

    ax_zmag.semilogy(freq_khz, z_mag, color="#1f77b4", linewidth=2.2, label=r"$|Z(f)|$")
    ax_zmag.axvline(f_s_khz, color="#2b8a78", linestyle="--", linewidth=1.25)
    ax_zmag.axvline(f_p_khz, color="#d95f02", linestyle="--", linewidth=1.25)
    ax_zmag.axvspan(f_s_khz, f_p_khz, color="#e6ab02", alpha=0.14)
    ax_zmag.scatter([f_s_khz, f_p_khz], [z_mag[idx_fs], z_mag[idx_fp]], color=["#2b8a78", "#d95f02"], s=34, zorder=5)

    ax_zmag.annotate(
        rf"$f_s = {f_s_khz:.1f}\,\mathrm{{kHz}}$" + "\n" + rf"$|Z| = {z_mag[idx_fs]:.0f}\,\Omega$",
        xy=(f_s_khz, z_mag[idx_fs]),
        xytext=(20.6, 175.0),
        fontsize=8.0,
        color="#1d6558",
        bbox={"boxstyle": "round,pad=0.20", "fc": "white", "ec": "#2b8a78", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": "#2b8a78", "lw": 1.0},
    )
    ax_zmag.annotate(
        rf"$f_p = {f_p_khz:.2f}\,\mathrm{{kHz}}$" + "\n" + rf"$|Z| = {z_mag[idx_fp]:.0f}\,\Omega$",
        xy=(f_p_khz, z_mag[idx_fp]),
        xytext=(36.8, 1700.0),
        fontsize=8.0,
        color="#a34600",
        bbox={"boxstyle": "round,pad=0.20", "fc": "white", "ec": "#d95f02", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 1.0},
    )
    ax_zmag.set_ylabel(r"Impedance $|Z(f)|$ ($\Omega$)")
    ax_zmag.set_ylim(130.0, 3600.0)
    ax_zmag.tick_params(axis="x", labelbottom=False)
    ax_zmag.set_title(
        rf"(a) BVD Impedance & Phase (30 kHz Tonpilz: $k_{{\mathrm{{eff}}}}={k_eff:.2f}$, $Q_m={q_m:.1f}$)",
        loc="left",
        fontweight="bold",
        pad=7,
    )

    ax_zphs.plot(freq_khz, z_phase_deg, color="#7b3294", linewidth=2.1)
    ax_zphs.axhline(0.0, color="#444444", linestyle=":", linewidth=1.1)
    ax_zphs.axvline(f_s_khz, color="#2b8a78", linestyle="--", linewidth=1.25)
    ax_zphs.axvline(f_p_khz, color="#d95f02", linestyle="--", linewidth=1.25)
    ax_zphs.axvspan(f_s_khz, f_p_khz, color="#e6ab02", alpha=0.14)
    ax_zphs.fill_between(freq_khz, 0.0, z_phase_deg, where=(z_phase_deg > 0.0), color="#e6ab02", alpha=0.28)
    ax_zphs.text(
        32.4,
        36.0,
        "Inductive\nregion",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#7a5700",
        fontweight="bold",
    )
    ax_zphs.text(
        18.6,
        -40.0,
        "Capacitive\n($-90^\\circ$ limit)",
        fontsize=7.6,
        color="#4a1e5c",
    )
    ax_zphs.set_xlabel("Frequency $f$ (kHz)")
    ax_zphs.set_ylabel(r"Phase $\angle Z$ (deg)")
    ax_zphs.set_xlim(18.0, 44.0)
    ax_zphs.set_ylim(-95.0, 68.0)
    ax_zphs.set_yticks([-90, -45, 0, 45])

    # --- Panel (b): Admittance Circle (G vs B Nyquist Plot) ---
    ax_adm = fig.add_subplot(outer[0, 1])
    b_clamped_ms = 2.0 * np.pi * freq_hz * TONPILZ_C0_F * 1e3

    ax_adm.plot(g_ms, b_ms, color="#1f77b4", linewidth=2.3, label=r"Total admittance $Y(f) = G + jB$")
    ax_adm.plot(
        np.zeros_like(b_clamped_ms),
        b_clamped_ms,
        color="#888888",
        linewidth=3.0,
        alpha=0.55,
        label=r"Clamped susceptance $\omega C_0$",
    )
    ax_adm.axhline(0.0, color="#444444", linestyle=":", linewidth=1.1)

    # Diameter chord at f_s
    b_c0_fs_ms = 2.0 * np.pi * res["f_s_hz"] * TONPILZ_C0_F * 1e3
    ax_adm.plot([0.0, g_max_ms], [b_c0_fs_ms, b_c0_fs_ms], color="#2b8a78", linestyle="--", linewidth=1.2)
    ax_adm.text(
        0.52 * g_max_ms,
        b_c0_fs_ms + 0.16,
        rf"Diameter $1/R_m = {g_max_ms:.2f}\,\mathrm{{mS}}$",
        ha="center",
        fontsize=7.9,
        color="#1d6558",
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.85},
    )

    # Highlight key points: f_1, f_s, f_2, f_p
    ax_adm.scatter(
        [g_ms[idx_fs], g_ms[idx_f1], g_ms[idx_f2], g_ms[idx_fp]],
        [b_ms[idx_fs], b_ms[idx_f1], b_ms[idx_f2], b_ms[idx_fp]],
        color=["#2b8a78", "#7b3294", "#7b3294", "#d95f02"],
        s=[44, 34, 34, 40],
        zorder=6,
    )
    ax_adm.annotate(
        rf"$f_s = {f_s_khz:.1f}\,\mathrm{{kHz}}$" + "\n" + r"($G_{\max}$)",
        xy=(g_ms[idx_fs], b_ms[idx_fs]),
        xytext=(3.55, 0.28),
        fontsize=7.9,
        color="#1d6558",
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#2b8a78", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": "#2b8a78", "lw": 1.0},
    )
    ax_adm.annotate(
        rf"$f_1 = {freq_khz[idx_f1]:.1f}\,\mathrm{{kHz}}$",
        xy=(g_ms[idx_f1], b_ms[idx_f1]),
        xytext=(0.75, 4.10),
        fontsize=7.9,
        color="#5b2270",
        arrowprops={"arrowstyle": "->", "color": "#7b3294", "lw": 1.0},
    )
    ax_adm.annotate(
        rf"$f_2 = {freq_khz[idx_f2]:.1f}\,\mathrm{{kHz}}$",
        xy=(g_ms[idx_f2], b_ms[idx_f2]),
        xytext=(2.85, -1.25),
        fontsize=7.9,
        color="#5b2270",
        arrowprops={"arrowstyle": "->", "color": "#7b3294", "lw": 1.0},
    )
    ax_adm.annotate(
        rf"$f_p = {f_p_khz:.2f}\,\mathrm{{kHz}}$",
        xy=(g_ms[idx_fp], b_ms[idx_fp]),
        xytext=(0.82, -1.15),
        fontsize=7.9,
        color="#a34600",
        arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 1.0},
    )

    # Mark clamped susceptance offset at f_s
    ax_adm.annotate(
        rf"$\omega_s C_0 = {b_c0_fs_ms:.2f}\,\mathrm{{mS}}$",
        xy=(0.03, b_c0_fs_ms),
        xytext=(0.45, 2.45),
        fontsize=7.8,
        color="#444444",
        bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "#888888", "alpha": 0.90},
        arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 1.0},
    )
    ax_adm.text(
        0.98,
        0.04,
        rf"$Q_m = \frac{{f_s}}{{f_2 - f_1}} \approx {f_s_khz / (freq_khz[idx_f2] - freq_khz[idx_f1]):.1f}$",
        transform=ax_adm.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#f8f9fa", "ec": "#bbbbbb", "alpha": 0.95},
    )
    ax_adm.set_xlabel("Conductance $G$ (mS)")
    ax_adm.set_ylabel("Susceptance $B$ (mS)")
    ax_adm.set_xlim(-0.25, 5.25)
    ax_adm.set_ylim(-1.60, 4.70)
    ax_adm.set_title("(b) Admittance Loop (Conductance–Susceptance Plane)", loc="left", fontweight="bold", pad=7)
    ax_adm.legend(loc="upper right", frameon=True, framealpha=0.94)

    # --- Panel (c1): Representative Tonpilz TVR vs Frequency ---
    ax_tvr = fig.add_subplot(outer[1, 0])
    freq_tvr_hz = np.linspace(15000.0, 50000.0, 1000)
    freq_tvr_khz = freq_tvr_hz * 1e-3
    tvr_arr = tonpilz_tvr_db(freq_tvr_hz)
    idx_tvr_pk = int(np.argmax(tvr_arr))
    tvr_pk = float(tvr_arr[idx_tvr_pk])
    f_tvr_pk_khz = float(freq_tvr_khz[idx_tvr_pk])

    # Compute -3 dB passband
    in_band = tvr_arr >= (tvr_pk - 3.0)
    f_lo_khz = float(freq_tvr_khz[in_band][0])
    f_hi_khz = float(freq_tvr_khz[in_band][-1])

    ax_tvr.plot(freq_tvr_khz, tvr_arr, color="#1f77b4", linewidth=2.3, label=r"Single-element Tonpilz TVR ($\eta_{\mathrm{ea}}=0.70$)")
    ax_tvr.axvline(f_s_khz, color="#2b8a78", linestyle="--", linewidth=1.2, label=rf"$f_s = {f_s_khz:.1f}\,\mathrm{{kHz}}$")
    ax_tvr.axhline(tvr_pk - 3.0, color="#7b3294", linestyle=":", linewidth=1.2, label=r"$-3\,\mathrm{dB}$ passband")
    ax_tvr.axvspan(f_lo_khz, f_hi_khz, color="#2b8a78", alpha=0.11)
    ax_tvr.scatter([f_tvr_pk_khz], [tvr_pk], color="#d95f02", s=40, zorder=5)

    ax_tvr.annotate(
        rf"Peak TVR $= {tvr_pk:.1f}\,\mathrm{{dB}}$" + "\n" + rf"at $f = {f_tvr_pk_khz:.1f}\,\mathrm{{kHz}}$" + "\n" + rf"($\Delta f_{{-3\mathrm{{dB}}}} = {f_hi_khz - f_lo_khz:.1f}\,\mathrm{{kHz}}$)",
        xy=(f_tvr_pk_khz, tvr_pk),
        xytext=(36.2, 149.2),
        fontsize=8.0,
        color="#333333",
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": "#d95f02", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 1.1},
    )
    ax_tvr.set_xlabel("Frequency $f$ (kHz)")
    ax_tvr.set_ylabel(r"TVR ($\mathrm{dB\ re\ }1\,\mu\mathrm{Pa\,m\,V^{-1}}$)")
    ax_tvr.set_xlim(15.0, 50.0)
    ax_tvr.set_ylim(135.0, 160.5)
    ax_tvr.set_title("(c1) Representative Tonpilz Transmitting Voltage Response", loc="left", fontweight="bold", pad=7)
    ax_tvr.legend(loc="lower left", frameon=True, framealpha=0.94)

    # --- Panel (c2): Cavitation Threshold Intensity vs Depth, Frequency & Pulse Duration ---
    ax_cav = fig.add_subplot(outer[1, 1])
    f_cav_khz = np.logspace(0.0, np.log10(200.0), 400)  # 1 kHz to 200 kHz
    depth_styles = [
        (0.0, "#1f77b4", "-", r"$z = 0\,\mathrm{m}$ (surface, $10\,\mathrm{ms}$)"),
        (10.0, "#2b8a78", "-", r"$z = 10\,\mathrm{m}$ ($2\,\mathrm{atm}$, $10\,\mathrm{ms}$)"),
        (30.0, "#d95f02", "-", r"$z = 30\,\mathrm{m}$ ($4\,\mathrm{atm}$, $10\,\mathrm{ms}$)"),
        (100.0, "#7b3294", "-", r"$z = 100\,\mathrm{m}$ ($11\,\mathrm{atm}$, $10\,\mathrm{ms}$)"),
    ]
    for z_m, col, ls, lbl in depth_styles:
        ic = cavitation_threshold_intensity(z_m, f_cav_khz, pulse_ms=10.0)
        ax_cav.loglog(f_cav_khz, ic, color=col, linestyle=ls, linewidth=2.1, label=lbl)

    ic_short = cavitation_threshold_intensity(0.0, f_cav_khz, pulse_ms=0.5)
    ax_cav.loglog(
        f_cav_khz,
        ic_short,
        color="#1f77b4",
        linestyle="--",
        linewidth=1.8,
        label=r"$z = 0\,\mathrm{m}$ (short pulse, $0.5\,\mathrm{ms}$)",
    )

    ax_cav.axhline(0.33, color="#666666", linestyle=":", linewidth=1.1)
    ax_cav.text(
        1.15,
        0.24,
        r"CW surface limit $\approx 0.33\,\mathrm{W\,cm^{-2}}$ ($P_c \approx 1\,\mathrm{atm}$)",
        fontsize=7.6,
        color="#444444",
    )
    ax_cav.set_xlabel("Frequency $f$ (kHz)")
    ax_cav.set_ylabel(r"Cavitation Threshold $I_c$ ($\mathrm{W\,cm^{-2}}$)")
    ax_cav.set_xlim(1.0, 200.0)
    ax_cav.set_ylim(0.18, 400.0)
    ax_cav.set_title("(c2) Cavitation Threshold vs. Depth, Frequency & Pulse", loc="left", fontweight="bold", pad=7)
    ax_cav.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.6)

    fig.savefig(out, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out = root / "figures" / "fig04_bvd_impedance_and_tvr.png"
    generate_figure(out)
    res = bvd_resonance_frequencies(TONPILZ_C0_F, TONPILZ_LM_H, TONPILZ_CM_F)
    qm = bvd_quality_factor(TONPILZ_RM_OHM, TONPILZ_LM_H, TONPILZ_CM_F)
    tvr_30 = float(tonpilz_tvr_db(TONPILZ_FS_HZ))
    # Worked three-transducer reciprocity example at f = 10 kHz, d = 1.0 m
    # True hydrophone sensitivity M_C = 1.0e-4 V/Pa (-200.0 dB re 1 V/uPa)
    # Auxiliary reciprocal transducer B: M_B = 5.0e-5 V/Pa => S_{I,B} = M_B / J_s(1m)
    # Projector A: S_{I,A} = 200 Pa m / A
    f_cal = 10000.0
    d_cal = 1.0
    js_1m = reciprocity_parameter_spherical(f_cal, d_cal)
    m_c_true = 1.0e-4
    m_b_true = 5.0e-5
    s_ib = m_b_true / js_1m
    s_ia = 200.0
    i_a = 0.50
    i_b = 0.50
    v_ab = (s_ia * i_a / d_cal) * m_b_true
    v_ac = (s_ia * i_a / d_cal) * m_c_true
    v_bc = (s_ib * i_b / d_cal) * m_c_true
    rec = three_transducer_ffvs(v_ab, v_ac, v_bc, i_a, i_b, f_cal, d_cal)
    ic_0_10 = cavitation_threshold_intensity(0.0, 10.0, pulse_ms=10.0)
    ic_30_10 = cavitation_threshold_intensity(30.0, 10.0, pulse_ms=10.0)

    print(f"Saved {out}")
    print(f"BVD resonance: f_s={res['f_s_hz']:.1f} Hz, f_p={res['f_p_hz']:.2f} Hz, k_eff={res['k_eff']:.4f}, Q_m={qm:.3f}")
    print(f"TVR at 30 kHz: {tvr_30:.2f} dB re 1 uPa m V^-1")
    print(f"Reciprocity check (10 kHz, 1 m): J_s={js_1m:.6e}, M_C={rec['M_c_v_per_pa']:.6e} V/Pa ({rec['M_c_db_re_1v_per_upa']:.2f} dB re 1 V/uPa)")
    print(f"Cavitation I_c (10 kHz, 10 ms): z=0 m -> {ic_0_10:.3f} W/cm^2, z=30 m -> {ic_30_10:.2f} W/cm^2")


if __name__ == "__main__":
    main()
