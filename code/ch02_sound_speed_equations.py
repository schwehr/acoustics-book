#!/usr/bin/env python3
"""Seawater sound-speed equations, ocean profiles, and bubbly-water physics (Chapter 2).

Implements standard empirical sound-speed formulations for seawater, the canonical
Munk (1974) sound-channel profile, and Wood's (1941) low-frequency bubbly-liquid
equation using only Python stdlib + NumPy + SciPy + Matplotlib.

References
----------
- Del Grosso, V. A. (1974). J. Acoust. Soc. Am. 56(4), 1084-1091.
- Medwin, H. (1975). J. Acoust. Soc. Am. 58(6), 1318-1319.
- Chen, C.-T., & Millero, F. J. (1977). J. Acoust. Soc. Am. 62(5), 1129-1135.
- Fofonoff, N. P., & Millard, R. C., Jr. (1983). UNESCO Tech. Pap. Mar. Sci. 44.
- Mackenzie, K. V. (1981). J. Acoust. Soc. Am. 70(3), 807-812.
- Saunders, P. M. (1981). J. Phys. Oceanogr. 11(4), 573-574.
- Leroy, C. C., Robinson, S. P., & Goldsmith, M. J. (2008). J. Acoust. Soc. Am. 124(5), 2774-2782.
- Munk, W. H. (1974). J. Acoust. Soc. Am. 55(2), 220-226.
- Wood, A. B. (1941). A Textbook of Sound (2nd ed.). G. Bell and Sons, London.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ArrayLike = Union[float, np.ndarray]


def depth_to_pressure_dbar(Z: ArrayLike, lat: float = 45.0) -> ArrayLike:
    """Convert geometric depth Z (m) to hydrostatic gauge pressure (dbar).

    Inverts the practical depth-pressure formula of Saunders (1981, JPO 11:573-574):
        Z = (1 - c1) * P - c2 * P^2
    where P is pressure in decibars, c1 = (5.92 + 5.25 * sin^2(lat)) * 1e-3,
    and c2 = 2.21e-6.

    Parameters
    ----------
    Z : float or np.ndarray
        Geometric depth below sea surface in meters (Z >= 0).
    lat : float, optional
        Geographic latitude in degrees (default 45.0).

    Returns
    -------
    float or np.ndarray
        Hydrostatic gauge pressure in decibars (1 dbar = 1e4 Pa = 0.1 bar).
    """
    z_arr = np.asarray(Z, dtype=float)
    lat_rad = np.deg2rad(lat)
    c1 = (5.92 + 5.25 * np.sin(lat_rad) ** 2) * 1.0e-3
    c2 = 2.21e-6
    disc = (1.0 - c1) ** 2 - 4.0 * c2 * z_arr
    p_dbar = ((1.0 - c1) - np.sqrt(disc)) / (2.0 * c2)
    return float(p_dbar) if np.ndim(Z) == 0 else p_dbar


def c_mackenzie(T: ArrayLike, S: ArrayLike, D: ArrayLike) -> ArrayLike:
    """Compute seawater sound speed (m/s) via Mackenzie (1981) nine-term equation.

    Validity: 2 <= T <= 30 deg C, 25 <= S <= 40 ppt/PSU, 0 <= D <= 8000 m.
    """
    T_a = np.asarray(T, dtype=float)
    S_a = np.asarray(S, dtype=float)
    D_a = np.asarray(D, dtype=float)
    s_diff = S_a - 35.0
    c = (
        1448.96
        + 4.591 * T_a
        - 5.304e-2 * T_a**2
        + 2.374e-4 * T_a**3
        + 1.340 * s_diff
        + 1.630e-2 * D_a
        + 1.675e-7 * D_a**2
        - 1.025e-2 * T_a * s_diff
        - 7.139e-13 * T_a * D_a**3
    )
    return float(c) if np.ndim(c) == 0 else c


def c_medwin(T: ArrayLike, S: ArrayLike, D: ArrayLike) -> ArrayLike:
    """Compute seawater sound speed (m/s) via Medwin (1975) simplified equation.

    Validity: 0 <= T <= 35 deg C, 0 <= S <= 45 ppt, 0 <= D <= 1000 m.
    """
    T_a = np.asarray(T, dtype=float)
    S_a = np.asarray(S, dtype=float)
    D_a = np.asarray(D, dtype=float)
    c = (
        1449.2
        + 4.6 * T_a
        - 0.055 * T_a**2
        + 0.00029 * T_a**3
        + (1.34 - 0.010 * T_a) * (S_a - 35.0)
        + 0.016 * D_a
    )
    return float(c) if np.ndim(c) == 0 else c


def c_leroy2008(
    T: ArrayLike, S: ArrayLike, Z: ArrayLike, lat: float = 45.0
) -> ArrayLike:
    """Compute seawater sound speed (m/s) via Leroy, Robinson, & Goldsmith (2008).

    14-term depth-and-latitude equation referenced to ITS-90 temperature scale.
    Validity: all open oceans and marginal seas (accuracy better than +/-0.2 m/s).
    """
    T_a = np.asarray(T, dtype=float)
    S_a = np.asarray(S, dtype=float)
    Z_a = np.asarray(Z, dtype=float)
    c = (
        1402.5
        + 5.0 * T_a
        - 5.44e-2 * T_a**2
        + 2.1e-4 * T_a**3
        + 1.33 * S_a
        - 1.23e-2 * S_a * T_a
        + 8.7e-5 * S_a * T_a**2
        + 1.56e-2 * Z_a
        + 2.55e-7 * Z_a**2
        - 7.3e-12 * Z_a**3
        + 1.2e-6 * Z_a * (lat - 45.0)
        - 9.5e-13 * T_a * Z_a**3
        + 3.0e-7 * T_a**2 * Z_a
        + 1.43e-5 * S_a * Z_a
    )
    return float(c) if np.ndim(c) == 0 else c


def c_delgrosso(T: ArrayLike, S: ArrayLike, P_kgcm2: ArrayLike) -> ArrayLike:
    """Compute seawater sound speed (m/s) via Del Grosso (1974) NRL II equation.

    Parameters
    ----------
    T : float or np.ndarray
        Temperature in deg C (IPTS-68; validity 0 to 30 deg C).
    S : float or np.ndarray
        Salinity in ppt/PSU (validity 30 to 40).
    P_kgcm2 : float or np.ndarray
        Gauge hydrostatic pressure in kg/cm^2 (1 kg/cm^2 = 0.980665 bar = 9.80665 dbar;
        validity 0 to 1000 kg/cm^2).
    """
    T_a = np.asarray(T, dtype=float)
    S_a = np.asarray(S, dtype=float)
    P_a = np.asarray(P_kgcm2, dtype=float)

    c000 = 1402.392
    dct = 5.012285 * T_a - 5.51184e-2 * T_a**2 + 2.21649e-4 * T_a**3
    dcs = 1.329530 * S_a + 1.288598e-4 * S_a**2
    dcp = 1.560592e-1 * P_a + 2.449993e-5 * P_a**2 - 8.833959e-9 * P_a**3
    dcstp = (
        -1.275936e-2 * T_a * S_a
        + 6.353509e-3 * T_a * P_a
        + 2.656174e-8 * T_a**2 * P_a**2
        - 1.593895e-6 * T_a * P_a**2
        + 5.222483e-10 * T_a * P_a**3
        - 4.383615e-7 * T_a**3 * P_a
        - 1.616745e-9 * S_a**2 * P_a**2
        + 9.688441e-5 * T_a**2 * S_a
        + 4.857614e-6 * S_a**2 * T_a * P_a
        - 3.406824e-4 * S_a * T_a * P_a
    )
    c = c000 + dct + dcs + dcp + dcstp
    return float(c) if np.ndim(c) == 0 else c


def c_chen_millero(T: ArrayLike, S: ArrayLike, P_bar: ArrayLike) -> ArrayLike:
    """Compute seawater sound speed (m/s) via Chen & Millero (1977) / UNESCO (1983).

    Implements Fofonoff & Millard (1983, UNESCO Tech. Pap. Mar. Sci. 44, pp. 46-48).
    Official check value: c(T=40, S=40, P_bar=1000) = 1731.995 m/s.

    Parameters
    ----------
    T : float or np.ndarray
        Temperature in deg C (IPTS-68; validity 0 to 40 deg C).
    S : float or np.ndarray
        Practical salinity (PSS-78; validity 0 to 40).
    P_bar : float or np.ndarray
        Gauge hydrostatic pressure in bar (1 bar = 10 dbar = 0.1 MPa; validity 0 to 1000 bar).
    """
    T_a = np.asarray(T, dtype=float)
    S_a = np.asarray(S, dtype=float)
    P_a = np.asarray(P_bar, dtype=float)

    c00, c01, c02, c03, c04, c05 = (
        1402.388,
        5.03711,
        -5.80852e-2,
        3.3420e-4,
        -1.47800e-6,
        3.1464e-9,
    )
    c10, c11, c12, c13, c14 = (
        0.153563,
        6.8982e-4,
        -8.1788e-6,
        1.3621e-7,
        -6.1185e-10,
    )
    c20, c21, c22, c23, c24 = (
        3.1260e-5,
        -1.7107e-6,
        2.5974e-8,
        -2.5335e-10,
        1.0405e-12,
    )
    c30, c31, c32 = -9.7729e-9, 3.8504e-10, -2.3643e-12

    a00, a01, a02, a03, a04 = 1.389, -1.262e-2, 7.164e-5, 2.006e-6, -3.21e-8
    a10, a11, a12, a13, a14 = (
        9.4742e-5,
        -1.2580e-5,
        -6.4885e-8,
        1.0507e-8,
        -2.0122e-10,
    )
    a20, a21, a22, a23 = -3.9064e-7, 9.1041e-9, -1.6002e-10, 7.988e-12
    a30, a31, a32 = 1.100e-10, 6.649e-12, -3.389e-13

    b00, b01, b10, b11 = -1.922e-2, -4.42e-5, 7.3637e-5, 1.7945e-7
    d00, d10 = 1.727e-3, -7.9836e-6

    cw = (
        c00 + T_a * (c01 + T_a * (c02 + T_a * (c03 + T_a * (c04 + T_a * c05))))
        + P_a
        * (
            c10 + T_a * (c11 + T_a * (c12 + T_a * (c13 + T_a * c14)))
            + P_a
            * (
                c20 + T_a * (c21 + T_a * (c22 + T_a * (c23 + T_a * c24)))
                + P_a * (c30 + T_a * (c31 + T_a * c32))
            )
        )
    )
    a_term = (
        a00 + T_a * (a01 + T_a * (a02 + T_a * (a03 + T_a * a04)))
        + P_a
        * (
            a10 + T_a * (a11 + T_a * (a12 + T_a * (a13 + T_a * a14)))
            + P_a
            * (
                a20 + T_a * (a21 + T_a * (a22 + T_a * a23))
                + P_a * (a30 + T_a * (a31 + T_a * a32))
            )
        )
    )
    b_term = b00 + b01 * T_a + P_a * (b10 + b11 * T_a)
    d_term = d00 + d10 * P_a

    c = cw + a_term * S_a + b_term * (S_a**1.5) + d_term * (S_a**2)
    return float(c) if np.ndim(c) == 0 else c


def munk_profile(
    z: ArrayLike,
    z_a: float = 1300.0,
    c_a: float = 1500.0,
    B: float = 1300.0,
    eps: float = 7.37e-3,
) -> ArrayLike:
    """Compute canonical Munk (1974) deep sound-channel speed profile (m/s).

    c(z) = c_a * [1 + eps * (z_tilde + exp(-z_tilde) - 1)],
    where z_tilde = 2 * (z - z_a) / B.
    """
    z_a_arr = np.asarray(z, dtype=float)
    z_tilde = 2.0 * (z_a_arr - z_a) / B
    c = c_a * (1.0 + eps * (z_tilde + np.exp(-z_tilde) - 1.0))
    return float(c) if np.ndim(z) == 0 else c


def wood_bubbly_sound_speed(
    void_fraction: ArrayLike,
    c_w: float = 1500.0,
    rho_w: float = 1025.0,
    P_pa: float = 101325.0,
    gamma: float = 1.4,
    rho_g0: float = 1.225,
) -> ArrayLike:
    """Compute low-frequency sound speed in bubbly seawater via Wood's (1941) equation.

    Valid well below the Minnaert bubble resonance frequency (f << f_0).

    Parameters
    ----------
    void_fraction : float or np.ndarray
        Gas volume fraction chi in [0, 1).
    c_w : float, optional
        Bubble-free seawater sound speed in m/s (default 1500.0).
    rho_w : float, optional
        Seawater density in kg/m^3 (default 1025.0).
    P_pa : float, optional
        Ambient static pressure in Pa (default 101325.0 Pa = 1 atm).
    gamma : float, optional
        Polytropic gas exponent (1.4 adiabatic, 1.0 isothermal; default 1.4).
    rho_g0 : float, optional
        Gas density at 1 atm (101325 Pa) in kg/m^3 (default 1.225).

    Returns
    -------
    float or np.ndarray
        Effective low-frequency sound speed in m/s.
    """
    chi = np.asarray(void_fraction, dtype=float)
    if np.any((chi < 0.0) | (chi >= 1.0)):
        raise ValueError("void_fraction must satisfy 0 <= chi < 1")
    rho_g = rho_g0 * (P_pa / 101325.0)
    kappa_w = 1.0 / (rho_w * c_w**2)
    kappa_g = 1.0 / (gamma * P_pa)
    rho_eff = (1.0 - chi) * rho_w + chi * rho_g
    kappa_eff = (1.0 - chi) * kappa_w + chi * kappa_g
    c_eff = 1.0 / np.sqrt(rho_eff * kappa_eff)
    return float(c_eff) if np.ndim(void_fraction) == 0 else c_eff


def _build_ocean_profiles(z: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Construct representative synthetic (T, S) profiles for 3 ocean regimes."""
    # 1. Mid-latitude / Subtropical Atlantic-like profile (with 50 m mixed layer)
    z_ml = 50.0
    T_mid = np.where(
        z <= z_ml,
        22.0,
        1.5 + (22.0 - 1.5) * np.exp(-(z - z_ml) / 480.0),
    )
    S_mid = 34.85 + 1.15 * np.exp(-z / 380.0) - 0.35 * np.exp(-((z - 900.0) / 350.0) ** 2)

    # 2. Mediterranean Sea profile (warm, hypersaline deep water below ~300 m)
    T_med = 13.1 + 10.9 * np.exp(-z / 70.0)
    S_med = 38.45 - 0.55 * np.exp(-z / 90.0)

    # 3. Arctic / Polar profile (cold fresh halocline over warmer Atlantic layer)
    # Deep Arctic bottom water settles near -0.8 deg C below 2000 m
    T_arc = -0.8 - 0.8 * np.exp(-z / 120.0) + 1.7 * np.exp(-((z - 380.0) / 260.0) ** 2)
    S_arc = 34.92 - 2.92 * np.exp(-z / 140.0)

    return {
        "midlat": (T_mid, S_mid),
        "med": (T_med, S_med),
        "arctic": (T_arc, S_arc),
    }


def generate_figure(out_path: Path) -> None:
    """Generate the 3-panel Chapter 2 summary figure."""
    z = np.linspace(0.0, 5000.0, 1001)
    profiles = _build_ocean_profiles(z)

    # Convert depths to pressures at representative latitudes
    p_dbar_mid = depth_to_pressure_dbar(z, lat=35.0)
    p_bar_mid = p_dbar_mid / 10.0
    p_kg_mid = p_bar_mid / 0.980665

    p_dbar_med = depth_to_pressure_dbar(z, lat=38.0)
    p_kg_med = (p_dbar_med / 10.0) / 0.980665

    p_dbar_arc = depth_to_pressure_dbar(z, lat=78.0)
    p_kg_arc = (p_dbar_arc / 10.0) / 0.980665

    T_mid, S_mid = profiles["midlat"]
    T_med, S_med = profiles["med"]
    T_arc, S_arc = profiles["arctic"]

    c_mid_dg = c_delgrosso(T_mid, S_mid, p_kg_mid)
    c_med_dg = c_delgrosso(T_med, S_med, p_kg_med)
    c_arc_dg = c_delgrosso(T_arc, S_arc, p_kg_arc)

    # Fit Munk axis to mid-latitude minimum for visual comparison
    idx_min = int(np.argmin(c_mid_dg))
    z_sofar = float(z[idx_min])
    c_sofar = float(c_mid_dg[idx_min])
    c_munk = munk_profile(z, z_a=z_sofar, c_a=c_sofar, B=1300.0, eps=7.37e-3)

    # Panel (b): Residuals relative to Del Grosso (1974) along mid-latitude profile
    # Apply IPTS-68 -> ITS-90 scaling T90 = T68 / 1.00024 for Leroy (2008)
    T_mid_90 = T_mid / 1.00024
    c_mid_cm = c_chen_millero(T_mid, S_mid, p_bar_mid)
    c_mid_mk = c_mackenzie(T_mid, S_mid, z)
    c_mid_lr = c_leroy2008(T_mid_90, S_mid, z, lat=35.0)
    c_mid_mw = c_medwin(T_mid, S_mid, z)

    res_cm = c_mid_cm - c_mid_dg
    res_mk = c_mid_mk - c_mid_dg
    res_lr = c_mid_lr - c_mid_dg
    res_mw = c_mid_mw - c_mid_dg

    # Panel (c): Wood's equation vs bubble void fraction
    chi = np.logspace(-6, -2, 400)
    c_wood_surf_ad = wood_bubbly_sound_speed(chi, P_pa=101325.0, gamma=1.4)
    c_wood_surf_iso = wood_bubbly_sound_speed(chi, P_pa=101325.0, gamma=1.0)
    c_wood_10m_ad = wood_bubbly_sound_speed(
        chi, P_pa=101325.0 + 1025.0 * 9.80665 * 10.0, gamma=1.4
    )

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.13, top=0.88, wspace=0.28)

    # --- Panel (a): Ocean Sound-Speed Profiles ---
    ax0 = axes[0]
    ax0.plot(c_mid_dg, z, color="#0072B2", lw=2.2, label="Mid-latitude (Atlantic-like)")
    ax0.plot(c_munk, z, color="#0072B2", lw=1.3, ls="--", alpha=0.75, label="Munk (1974) canonical")
    ax0.plot(c_med_dg, z, color="#D55E00", lw=2.0, label="Mediterranean (warm/salty)")
    ax0.plot(c_arc_dg, z, color="#009E73", lw=2.0, label="Arctic (upward-refracting)")

    # Highlight SOFAR axis on mid-latitude profile
    ax0.scatter([c_sofar], [z_sofar], color="#0072B2", s=38, zorder=5)
    ax0.annotate(
        f"SOFAR axis\n({z_sofar:.0f} m, {c_sofar:.0f} m/s)",
        xy=(c_sofar, z_sofar),
        xytext=(1518, 1650),
        fontsize=7.8,
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#0072B2", alpha=0.95),
    )
    ax0.annotate(
        "Mixed layer",
        xy=(c_mid_dg[4], 25),
        xytext=(1542, 420),
        fontsize=7.8,
        arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9),
    )
    ax0.annotate(
        "Main\nthermocline",
        xy=(c_mid_dg[90], 450),
        xytext=(1535, 900),
        fontsize=7.8,
        color="#005587",
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=0.9),
    )
    ax0.annotate(
        "Arctic surface\nminimum",
        xy=(c_arc_dg[0], 0),
        xytext=(1436, 980),
        fontsize=7.6,
        color="#006B4E",
        arrowprops=dict(arrowstyle="->", color="#009E73", lw=0.9),
    )
    ax0.annotate(
        "Deep adiabatic\nrise (~0.017 s$^{-1}$)",
        xy=(c_mid_dg[650], z[650]),
        xytext=(1436, 3350),
        fontsize=7.6,
        color="#222222",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
    )

    ax0.set_xlim(1432, 1595)
    ax0.set_ylim(5000, 0)
    ax0.set_xlabel("Sound speed $c$ (m s$^{-1}$)")
    ax0.set_ylabel("Depth $z$ (m)")
    ax0.set_title("(a) Ocean Sound-Speed Profiles")
    ax0.grid(True, ls=":", alpha=0.5)
    ax0.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), frameon=True, framealpha=0.95, fontsize=7.0)

    # --- Panel (b): Equation Residuals vs Del Grosso (1974) ---
    ax1 = axes[1]
    ax1.axvspan(-0.2, 0.2, color="#E6F0FA", alpha=0.8, label="$\\pm 0.2$ m s$^{-1}$ band")
    ax1.axvline(0.0, color="#222222", lw=1.0, ls="-")
    ax1.plot(res_cm, z, color="#CC79A7", lw=2.1, label="Chen & Millero (1977) / UNESCO")
    ax1.plot(res_mk, z, color="#E69F00", lw=1.9, label="Mackenzie (1981)")
    ax1.plot(res_lr, z, color="#009E73", lw=2.0, label="Leroy et al. (2008)")

    mask_mw_valid = z <= 1000.0
    ax1.plot(
        res_mw[mask_mw_valid],
        z[mask_mw_valid],
        color="#D55E00",
        lw=2.0,
        label="Medwin (1975) ($\\leq 1000$ m)",
    )
    ax1.plot(
        res_mw[~mask_mw_valid],
        z[~mask_mw_valid],
        color="#D55E00",
        lw=1.3,
        ls=":",
        label="Medwin (extrapolated $>1000$ m)",
    )
    ax1.axhline(1000.0, color="#D55E00", lw=0.9, ls="--", alpha=0.65)
    ax1.text(-2.38, 920, "Medwin 1000 m limit", fontsize=7.6, color="#B24A00")

    ax1.annotate(
        "Deep UNESCO bias\n(+0.65 m/s at 4-5 km)",
        xy=(res_cm[840], z[840]),
        xytext=(-1.65, 2750),
        fontsize=7.8,
        color="#8A3B6B",
        arrowprops=dict(arrowstyle="->", color="#CC79A7", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CC79A7", alpha=0.95),
    )

    ax1.set_xlim(-2.5, 1.1)
    ax1.set_ylim(5000, 0)
    ax1.set_xlabel("Residual $\\Delta c = c_{\\mathrm{eq}} - c_{\\mathrm{Del\\,Grosso}}$ (m s$^{-1}$)")
    ax1.set_ylabel("Depth $z$ (m)")
    ax1.set_title("(b) Equation Residuals vs. Del Grosso (1974)")
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.4)

    # --- Panel (c): Wood's Equation (Bubbly Seawater) ---
    ax2 = axes[2]
    ax2.semilogx(
        chi, c_wood_surf_ad, color="#0072B2", lw=2.2, label="Surface (1 atm), adiabatic ($\\gamma=1.4$)"
    )
    ax2.semilogx(
        chi, c_wood_surf_iso, color="#56B4E9", lw=1.9, ls="--", label="Surface (1 atm), isothermal ($\\gamma=1.0$)"
    )
    ax2.semilogx(
        chi, c_wood_10m_ad, color="#009E73", lw=2.0, ls="-.", label="10 m depth (~2 atm), adiabatic"
    )
    ax2.axhline(1500.0, color="#666666", lw=0.9, ls=":")
    ax2.axhline(343.0, color="#D55E00", lw=1.1, ls="--", alpha=0.8)
    ax2.text(1.3e-6, 375, "Pure air (~343 m s$^{-1}$)", fontsize=7.8, color="#B24A00")
    ax2.text(1.3e-6, 1535, "Bubble-free\n(1500 m s$^{-1}$)", fontsize=7.4, color="#555555", va="bottom")

    c_at_1e4 = float(wood_bubbly_sound_speed(1e-4, P_pa=101325.0, gamma=1.4))
    c_at_1e2 = float(wood_bubbly_sound_speed(1e-2, P_pa=101325.0, gamma=1.4))
    ax2.scatter([1e-4, 1e-2], [c_at_1e4, c_at_1e2], color="#0072B2", s=34, zorder=5)
    ax2.annotate(
        f"$\\chi = 10^{{-4}}$ (0.01% air):\n{c_at_1e4:.0f} m s$^{{-1}}$",
        xy=(1e-4, c_at_1e4),
        xytext=(2.2e-6, 840),
        fontsize=7.8,
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#0072B2", alpha=0.95),
    )
    ax2.annotate(
        f"$\\chi = 10^{{-2}}$:\n{c_at_1e2:.0f} m s$^{{-1}}$\n(< air!)",
        xy=(1e-2, c_at_1e2),
        xytext=(5.5e-4, 65),
        fontsize=7.8,
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#0072B2", alpha=0.95),
    )

    ax2.set_xlim(1e-6, 1e-2)
    ax2.set_ylim(0, 1740)
    ax2.set_xlabel("Gas bubble void fraction $\\chi$ (volume fraction)")
    ax2.set_ylabel("Effective sound speed $c_{\\mathrm{eff}}$ (m s$^{-1}$)")
    ax2.set_title("(c) Bubbly Seawater (Wood's Equation)")
    ax2.grid(True, which="both", ls=":", alpha=0.5)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.4)

    fig.suptitle(
        "Seawater Sound Speed: Stratification Regimes, Empirical Equations, and Bubble Dispersion",
        fontsize=12.0,
        fontweight="bold",
        y=0.96,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    """Verify published benchmark check values and generate Chapter 2 figure."""
    repo_root = Path(__file__).resolve().parent.parent
    out_fig = repo_root / "figures" / "fig02_sound_speed_profiles_and_equations.png"

    cm_check = c_chen_millero(40.0, 40.0, 1000.0)
    mk_check = c_mackenzie(25.0, 35.0, 1000.0)
    dg_0 = c_delgrosso(0.0, 35.0, 0.0)
    lr_0 = c_leroy2008(0.0, 35.0, 0.0, lat=45.0)
    mw_0 = c_medwin(0.0, 35.0, 0.0)
    wood_1e4 = wood_bubbly_sound_speed(1e-4)

    print(f"UNESCO (1983) / Chen-Millero check (T=40, S=40, P=1000 bar): {cm_check:.3f} m/s (ref: 1731.995)")
    print(f"Mackenzie (1981) check (T=25, S=35, D=1000 m):               {mk_check:.3f} m/s (ref: 1550.744)")
    print(f"Surface 0 C, 35 PSU: Del Grosso={dg_0:.3f}, Leroy={lr_0:.3f}, Medwin={mw_0:.3f} m/s")
    print(f"Wood's equation (chi=1e-4, 1 atm, gamma=1.4):                {wood_1e4:.1f} m/s")

    generate_figure(out_fig)
    print(f"Saved figure to {out_fig}")


if __name__ == "__main__":
    main()
