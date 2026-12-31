#!/usr/bin/env python3
"""Chapter 1: Wave equation fundamentals, Rayleigh reflection, ISO 18405 dB offsets, and nonlinear shock distance.

Generates figures/fig01_rayleigh_reflection_and_db.png using only Python stdlib,
NumPy, SciPy, and Matplotlib (runs completely offline).
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ArrayLike = Union[float, np.ndarray]

# Standard reference physical constants (seawater at ~10-20 deg C, 35 PSU; dry air at 20 deg C)
RHO_WATER_DEFAULT = 1025.0  # kg m^-3
C_WATER_DEFAULT = 1500.0  # m s^-1
RHO_AIR_DEFAULT = 1.21  # kg m^-3 (Kinsler et al. 2000, Table A.10, 20 deg C)
C_AIR_DEFAULT = 343.0  # m s^-1
P_REF_WATER_PA = 1.0e-6  # 1 microPascal (ISO 18405:2017)
P_REF_AIR_PA = 20.0e-6  # 20 microPascal (in-air reference)
BETA_SEAWATER_DEFAULT = 3.6  # 1 + B/(2A) with B/A ~= 5.2 for seawater


def acoustic_impedance(rho: float, c: float) -> float:
    """Return characteristic specific acoustic impedance Z = rho * c in Pa s m^-1 (rayls)."""
    if rho <= 0.0 or c <= 0.0:
        raise ValueError("Density rho and sound speed c must be strictly positive.")
    return float(rho * c)


def spherical_wave_impedance(
    rho: float, c: float, freq_hz: float, r_m: ArrayLike
) -> np.ndarray:
    """Return complex specific acoustic impedance Z(r) of an outgoing spherical wave (e^-iwt convention).

    Under p(r, t) = Re{(A / r) exp(i(kr - wt))}:
        Z(r) = rho * c * ( (kr)^2 / (1 + (kr)^2) - i * (kr) / (1 + (kr)^2) ).
    """
    if rho <= 0.0 or c <= 0.0 or freq_hz <= 0.0:
        raise ValueError("rho, c, and freq_hz must be strictly positive.")
    r_arr = np.asarray(r_m, dtype=float)
    if np.any(r_arr <= 0.0):
        raise ValueError("Range r_m must be strictly positive.")
    k = 2.0 * np.pi * freq_hz / c
    kr = k * r_arr
    z0 = acoustic_impedance(rho, c)
    return z0 * ((kr**2 - 1j * kr) / (1.0 + kr**2))


def pressure_to_spl_db(
    p_rms_pa: ArrayLike, p_ref_pa: float = P_REF_WATER_PA
) -> np.ndarray | float:
    """Convert RMS acoustic pressure (Pa) to Sound Pressure Level (dB re p_ref_pa)."""
    if p_ref_pa <= 0.0:
        raise ValueError("Reference pressure p_ref_pa must be strictly positive.")
    p_arr = np.asarray(p_rms_pa, dtype=float)
    if np.any(p_arr <= 0.0):
        raise ValueError("RMS pressure p_rms_pa must be strictly positive.")
    spl = 20.0 * np.log10(p_arr / p_ref_pa)
    return float(spl) if np.ndim(p_rms_pa) == 0 else spl


def air_water_spl_offset(
    rho_w: float = RHO_WATER_DEFAULT,
    c_w: float = C_WATER_DEFAULT,
    rho_a: float = RHO_AIR_DEFAULT,
    c_a: float = C_AIR_DEFAULT,
    p_ref_w: float = P_REF_WATER_PA,
    p_ref_a: float = P_REF_AIR_PA,
) -> dict[str, float]:
    """Compute the in-water vs. in-air SPL reference and equal-intensity offsets in dB.

    Returns a dictionary containing:
      - pressure_ref_db: 20 log10(p_ref_a / p_ref_w) (~26.02 dB)
      - impedance_db: 10 log10(Z_w / Z_a) (~35.69 dB)
      - equal_intensity_total_db: pressure_ref_db + impedance_db (~61.71 dB)
      - z_water, z_air: characteristic impedances in Pa s m^-1
    """
    if p_ref_w <= 0.0 or p_ref_a <= 0.0:
        raise ValueError("Reference pressures must be strictly positive.")
    z_w = acoustic_impedance(rho_w, c_w)
    z_a = acoustic_impedance(rho_a, c_a)
    pressure_ref_db = float(20.0 * np.log10(p_ref_a / p_ref_w))
    impedance_db = float(10.0 * np.log10(z_w / z_a))
    return {
        "pressure_ref_db": pressure_ref_db,
        "impedance_db": impedance_db,
        "equal_intensity_total_db": pressure_ref_db + impedance_db,
        "z_water": z_w,
        "z_air": z_a,
    }


def rayleigh_reflection_coeff(
    theta_i_rad: ArrayLike,
    rho1: float,
    c1: float,
    rho2: float,
    c2: float,
) -> np.ndarray:
    """Compute complex fluid-fluid Rayleigh pressure reflection coefficient R(theta_i).

    Uses the e^{-i omega t} time-harmonic convention so that beyond the critical angle
    (sin(theta_i) > c1 / c2), the transmitted vertical wavenumber has positive imaginary
    part (evanescent decay into medium 2), yielding phase(R) in [-pi, 0].

    Parameters
    ----------
    theta_i_rad : float or ndarray
        Incidence angle measured from the interface normal, in radians [0, pi/2].
    rho1, c1 : float
        Density (kg m^-3) and sound speed (m s^-1) of incident medium (e.g., seawater).
    rho2, c2 : float
        Density (kg m^-3) and sound speed (m s^-1) of transmitted medium (e.g., seabed/air).
    """
    if rho1 <= 0.0 or c1 <= 0.0 or rho2 <= 0.0 or c2 <= 0.0:
        raise ValueError("Densities and sound speeds must be strictly positive.")
    theta = np.asarray(theta_i_rad, dtype=float)
    m = rho2 / rho1
    n = c1 / c2
    cos_i = np.cos(theta)
    sin_i = np.sin(theta)
    radicand = n**2 - sin_i**2
    # Branch cut with Im(sqrt) >= 0 for physical evanescent decay under e^{-i omega t}
    sqrt_term = np.where(
        radicand >= 0.0,
        np.sqrt(np.maximum(radicand, 0.0)),
        1j * np.sqrt(np.maximum(-radicand, 0.0)),
    )
    return (m * cos_i - sqrt_term) / (m * cos_i + sqrt_term)


def critical_angle_rad(c1: float, c2: float) -> float | None:
    """Return critical incidence angle arcsin(c1 / c2) in radians if c2 > c1, else None."""
    if c1 <= 0.0 or c2 <= 0.0:
        raise ValueError("Sound speeds must be strictly positive.")
    if c2 <= c1:
        return None
    return float(np.arcsin(c1 / c2))


def intromission_angle_rad(
    rho1: float, c1: float, rho2: float, c2: float
) -> float | None:
    """Return angle of intromission (where R = 0) in radians if it exists, else None."""
    if rho1 <= 0.0 or c1 <= 0.0 or rho2 <= 0.0 or c2 <= 0.0:
        raise ValueError("Densities and sound speeds must be strictly positive.")
    m = rho2 / rho1
    n = c1 / c2
    denom = m**2 - 1.0
    if abs(denom) < 1e-12:
        return None
    sin2_int = (m**2 - n**2) / denom
    if 0.0 < sin2_int < 1.0:
        return float(np.arcsin(np.sqrt(sin2_int)))
    return None


def westervelt_shock_distance(
    freq_hz: ArrayLike,
    p_peak_pa: ArrayLike,
    rho0: float = RHO_WATER_DEFAULT,
    c0: float = C_WATER_DEFAULT,
    beta: float = BETA_SEAWATER_DEFAULT,
) -> np.ndarray | float:
    """Return lossless plane-wave shock formation distance x_s = rho0 * c0^3 / (beta * omega * P0) in meters."""
    if rho0 <= 0.0 or c0 <= 0.0 or beta <= 0.0:
        raise ValueError("rho0, c0, and beta must be strictly positive.")
    f_arr = np.asarray(freq_hz, dtype=float)
    p_arr = np.asarray(p_peak_pa, dtype=float)
    if np.any(f_arr <= 0.0) or np.any(p_arr <= 0.0):
        raise ValueError("freq_hz and p_peak_pa must be strictly positive.")
    omega = 2.0 * np.pi * f_arr
    x_s = (rho0 * c0**3) / (beta * omega * p_arr)
    if np.ndim(freq_hz) == 0 and np.ndim(p_peak_pa) == 0:
        return float(x_s)
    return x_s


def generate_figure(output_path: Path) -> None:
    """Render publication-grade multi-panel Chapter 1 figure."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.3,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )

    fig = plt.figure(figsize=(11.8, 6.4), dpi=250)
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.10, 1.0], height_ratios=[1.05, 0.88], wspace=0.30, hspace=0.10
    )
    ax_mag = fig.add_subplot(gs[0, 0])
    ax_phs = fig.add_subplot(gs[1, 0], sharex=ax_mag)
    ax_nl = fig.add_subplot(gs[:, 1])

    # --- Left panels: Rayleigh reflection magnitude and phase ---
    theta_deg = np.linspace(0.0, 90.0, 1801)
    theta_rad = np.deg2rad(theta_deg)

    # Medium 1: Seawater
    rho1, c1 = RHO_WATER_DEFAULT, C_WATER_DEFAULT
    # Three canonical boundaries
    cases = [
        {
            "label": r"Medium sand ($\rho_2=1950,\ c_2=1750$)",
            "rho2": 1950.0,
            "c2": 1750.0,
            "color": "#0b4f8c",
            "ls": "-",
            "lw": 2.2,
        },
        {
            "label": r"Abyssal silty clay ($\rho_2=1380,\ c_2=1455$)",
            "rho2": 1380.0,
            "c2": 1455.0,
            "color": "#c4451c",
            "ls": "-",
            "lw": 2.2,
        },
        {
            "label": r"Sea surface / air ($\rho_2=1.21,\ c_2=343$)",
            "rho2": RHO_AIR_DEFAULT,
            "c2": C_AIR_DEFAULT,
            "color": "#2b8a78",
            "ls": "--",
            "lw": 1.9,
        },
    ]

    for case in cases:
        r_coeff = rayleigh_reflection_coeff(
            theta_rad, rho1, c1, case["rho2"], case["c2"]
        )
        mag = np.abs(r_coeff)
        # Map negative real values cleanly to -180 deg under e^{-i omega t}
        phs_deg = np.rad2deg(np.angle(r_coeff))
        phs_deg = np.where(np.isclose(phs_deg, 180.0, atol=1e-6), -180.0, phs_deg)
        # Break line cleanly across instantaneous phase jump at intromission angle
        if case["c2"] < c1 and case["rho2"] > rho1:
            jump_idx = np.where(np.abs(np.diff(phs_deg)) > 90.0)[0]
            phs_plot = phs_deg.copy()
            for idx in jump_idx:
                phs_plot[idx] = np.nan
        else:
            phs_plot = phs_deg

        ax_mag.plot(
            theta_deg,
            mag,
            label=case["label"],
            color=case["color"],
            linestyle=case["ls"],
            linewidth=case["lw"],
        )
        ax_phs.plot(
            theta_deg,
            phs_plot,
            color=case["color"],
            linestyle=case["ls"],
            linewidth=case["lw"],
        )

    # Mark critical angle (sand) and angle of intromission (silty clay)
    theta_c = np.rad2deg(critical_angle_rad(c1, 1750.0))
    theta_int = np.rad2deg(intromission_angle_rad(rho1, c1, 1380.0, 1455.0))

    ax_mag.axvline(theta_c, color="#0b4f8c", linestyle=":", linewidth=1.2, alpha=0.8)
    ax_phs.axvline(theta_c, color="#0b4f8c", linestyle=":", linewidth=1.2, alpha=0.8)
    ax_mag.scatter([theta_c], [1.0], color="#0b4f8c", s=36, zorder=5)
    ax_mag.annotate(
        rf"Critical $\theta_c = {theta_c:.1f}^\circ$"
        + "\n"
        + rf"($\theta_{{g,c}} = {90.0 - theta_c:.1f}^\circ$)",
        xy=(theta_c, 1.0),
        xytext=(62.5, 0.72),
        fontsize=8.2,
        color="#0b4f8c",
        arrowprops={"arrowstyle": "->", "color": "#0b4f8c", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#0b4f8c", "alpha": 0.94},
    )

    ax_mag.axvline(theta_int, color="#c4451c", linestyle=":", linewidth=1.2, alpha=0.8)
    ax_phs.axvline(theta_int, color="#c4451c", linestyle=":", linewidth=1.2, alpha=0.8)
    ax_mag.scatter([theta_int], [0.0], color="#c4451c", s=36, zorder=5)
    ax_mag.annotate(
        rf"Intromission $\theta_{{\mathrm{{int}}}} = {theta_int:.1f}^\circ$"
        + "\n"
        + rf"($|R|=0;\ \theta_{{g,\mathrm{{int}}}} = {90.0 - theta_int:.1f}^\circ$)",
        xy=(theta_int, 0.0),
        xytext=(24.5, 0.21),
        fontsize=8.2,
        color="#c4451c",
        arrowprops={"arrowstyle": "->", "color": "#c4451c", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#c4451c", "alpha": 0.94},
    )

    ax_mag.set_xlim(0.0, 90.0)
    ax_mag.set_ylim(-0.05, 1.12)
    ax_mag.set_ylabel(r"Reflection Magnitude $|R(\theta_i)|$")
    ax_mag.set_title(
        r"(a) Fluid–Fluid Rayleigh Reflection Magnitude",
        loc="left",
        pad=32,
        fontsize=10.2,
        fontweight="bold",
    )
    ax_mag.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.94,
        bbox_to_anchor=(0.01, 0.92),
        fontsize=8.1,
    )
    ax_mag.tick_params(axis="x", labelbottom=False)

    # Secondary top x-axis on (a) for grazing angle
    ax_graz = ax_mag.twiny()
    ax_graz.set_xlim(90.0, 0.0)
    ax_graz.set_xticks([90, 75, 60, 45, 30, 15, 0])
    ax_graz.set_xlabel(r"Grazing Angle $\theta_g = 90^\circ - \theta_i$ (deg)", labelpad=5, fontsize=8.8)
    ax_graz.grid(False)

    ax_phs.set_ylim(-196.0, 18.0)
    ax_phs.set_yticks([-180, -135, -90, -45, 0])
    ax_phs.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax_phs.set_xlabel(r"Incidence Angle $\theta_i$ from Normal (deg)")
    ax_phs.set_ylabel(r"Phase $\phi = \arg R$ (deg)")
    ax_phs.text(
        2.2,
        -158.0,
        "Sea surface: $-180^\\circ$ inversion\n(Lloyd's mirror phase shift)",
        fontsize=8.0,
        color="#1e6b5d",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#2b8a78", "alpha": 0.90, "lw": 0.7},
    )
    ax_phs.text(
        2.2,
        -38.0,
        r"(b) Reflection Phase ($e^{-i\omega t}$)",
        fontsize=9.4,
        fontweight="bold",
        color="#222222",
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.85},
    )

    # --- Right panel (c): Nonlinear shock distance & in-water / in-air SPL scale ---
    offsets = air_water_spl_offset()
    total_offset = offsets["equal_intensity_total_db"]

    spl_water_db = np.linspace(180.0, 250.0, 400)
    p_rms_pa = P_REF_WATER_PA * 10.0 ** (spl_water_db / 20.0)
    p_peak_pa = np.sqrt(2.0) * p_rms_pa

    freqs_khz = [
        (10.0, "#1f77b4", "-"),
        (50.0, "#2b8a78", "-."),
        (100.0, "#d95f02", "-"),
        (300.0, "#7b3294", "--"),
    ]
    for f_khz, col, ls in freqs_khz:
        xs = westervelt_shock_distance(f_khz * 1e3, p_peak_pa)
        ax_nl.semilogy(
            spl_water_db,
            xs,
            color=col,
            linestyle=ls,
            linewidth=2.1,
            label=f"$f = {int(f_khz)}\\,\\mathrm{{kHz}}$",
        )

    ax_nl.axhline(1.0, color="#666666", linestyle=":", linewidth=1.15)
    ax_nl.text(
        211.5,
        1.25,
        r"$x_s = 1\,\mathrm{m}$ (near-transducer)",
        ha="center",
        fontsize=7.9,
        color="#444444",
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.88},
    )
    ax_nl.axhline(100.0, color="#666666", linestyle=":", linewidth=1.15)
    ax_nl.text(
        248.8,
        135.0,
        r"$x_s = 100\,\mathrm{m}$ (parametric)",
        ha="right",
        fontsize=7.9,
        color="#444444",
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.88},
    )

    # Highlight typical parametric primary / high-power active sonar operating band
    ax_nl.axvspan(225.0, 242.0, color="#d95f02", alpha=0.10)
    ax_nl.text(
        233.5,
        1.4e4,
        "High-power MBES &\nparametric SBP\nprimary band",
        ha="center",
        va="top",
        fontsize=8.1,
        color="#9c3d00",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#d95f02", "alpha": 0.90},
    )

    ax_nl.set_xlim(180.0, 250.0)
    ax_nl.set_ylim(0.1, 3.0e4)
    ax_nl.set_xlabel(r"Underwater Plane-Wave RMS SPL ($\mathrm{dB\ re\ } 1\,\mu\mathrm{Pa}$)")
    ax_nl.set_ylabel(r"Lossless Plane-Wave Shock Distance $x_s$ (m)")
    ax_nl.set_title(
        r"(c) Shock Distance ($\beta = 3.6$) & Air–Water Scale",
        loc="left",
        pad=32,
        fontsize=10.0,
        fontweight="bold",
    )
    ax_nl.legend(loc="lower left", frameon=True, framealpha=0.94, title="Sonar Frequency", title_fontsize=8.5)

    # Secondary top x-axis on (c) showing equal-intensity in-air SPL
    ax_air = ax_nl.twiny()
    ax_air.set_xlim(180.0 - total_offset, 250.0 - total_offset)
    ax_air.set_xlabel(
        rf"Equal-Intensity In-Air SPL ($\mathrm{{dB\ re\ }} 20\,\mu\mathrm{{Pa}}$; offset $= -{total_offset:.1f}\,\mathrm{{dB}}$)",
        labelpad=5,
        fontsize=8.6,
    )
    ax_air.grid(False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out = root / "figures" / "fig01_rayleigh_reflection_and_db.png"
    generate_figure(out)
    offsets = air_water_spl_offset()
    tc = np.rad2deg(critical_angle_rad(C_WATER_DEFAULT, 1750.0))
    tint = np.rad2deg(intromission_angle_rad(RHO_WATER_DEFAULT, C_WATER_DEFAULT, 1380.0, 1455.0))
    print(f"Saved {out}")
    print(f"Air-water offsets: {offsets}")
    print(f"Sand critical angle: {tc:.2f} deg (grazing {90.0 - tc:.2f} deg)")
    print(f"Silty clay intromission angle: {tint:.2f} deg (grazing {90.0 - tint:.2f} deg)")


if __name__ == "__main__":
    main()
