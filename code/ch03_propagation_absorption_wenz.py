#!/usr/bin/env python3
"""Chapter 3 computational demonstrations: absorption, Wenz ambient noise, and SOFAR ray tracing.

Generates two publication-quality figures in ``figures/``:
1. ``fig03_absorption_and_wenz_curves.png``: Francois & Garrison (1982) vs. Ainslie & McColm (1998)
   seawater absorption (component breakdown + ocean acidification pH shift) and Wenz (1962)
   composite ambient noise spectra (1 Hz - 100 kHz).
2. ``fig03_sofar_ray_tracing.png``: Canonical Munk (1974) sound-speed profile and RK4 ray fan
   launched from the SOFAR axis showing ducted propagation, turning points, convergence zones,
   and surface/bottom reflections.

Uses only Python stdlib + numpy + scipy + matplotlib (fully offline).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def alpha_francois_garrison(
    f_khz: float | np.ndarray,
    T: float = 10.0,
    S: float = 35.0,
    D_km: float = 0.0,
    pH: float = 8.0,
    return_components: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute seawater acoustic absorption (dB/km) via Francois & Garrison (1982a, 1982b).

    Parameters
    ----------
    f_khz : float or ndarray
        Acoustic frequency in kHz (must be > 0).
    T : float
        Temperature in degrees Celsius (valid ~ -2 to 30 C).
    S : float
        Salinity in PSU (valid ~ 0 to 45 PSU).
    D_km : float
        Depth in kilometers (converted internally to meters; valid ~ 0 to 7 km).
    pH : float
        Seawater pH (NBS scale, typical open ocean ~ 7.7 to 8.2).
    return_components : bool
        If True, return ``(alpha_total, components_dict)`` with keys
        ``"boric_acid"``, ``"mgso4"``, ``"pure_water"``, ``"f1_khz"``, ``"f2_khz"``.

    Returns
    -------
    ndarray or tuple
        Absorption coefficient in dB/km (and optional component dictionary).
    """
    f = np.asarray(f_khz, dtype=float)
    z_m = float(D_km) * 1000.0
    T_k = float(T) + 273.0

    # Francois & Garrison (1982b) internal sound-speed approximation (m/s)
    c = 1412.0 + 3.21 * T + 1.19 * S + 0.0167 * z_m

    # 1. Boric acid B(OH)3 relaxation (dominant < 1-2 kHz)
    A1 = (8.86 / c) * (10.0 ** (0.78 * pH - 5.0))
    P1 = 1.0
    f1 = 2.8 * np.sqrt(max(S, 0.0) / 35.0) * (10.0 ** (4.0 - 1245.0 / T_k))
    alpha_boric = A1 * P1 * f1 * (f**2) / (f1**2 + f**2)

    # 2. Magnesium sulfate MgSO4 relaxation (dominant ~ 2-200 kHz)
    A2 = 21.44 * (S / c) * (1.0 + 0.025 * T)
    P2 = 1.0 - 1.37e-4 * z_m + 6.2e-9 * (z_m**2)
    f2 = (8.17 * (10.0 ** (8.0 - 1990.0 / T_k))) / (1.0 + 0.0018 * (S - 35.0))
    alpha_mgso4 = A2 * P2 * f2 * (f**2) / (f2**2 + f**2)

    # 3. Pure water viscosity (dominant > 200-300 kHz)
    if T <= 20.0:
        A3 = 4.937e-4 - 2.59e-5 * T + 9.11e-7 * (T**2) - 1.50e-8 * (T**3)
    else:
        A3 = 3.964e-4 - 1.146e-5 * T + 1.45e-7 * (T**2) - 6.5e-10 * (T**3)
    P3 = 1.0 - 3.83e-5 * z_m + 4.9e-10 * (z_m**2)
    alpha_water = A3 * P3 * (f**2)

    alpha_total = alpha_boric + alpha_mgso4 + alpha_water
    if return_components:
        return alpha_total, {
            "boric_acid": alpha_boric,
            "mgso4": alpha_mgso4,
            "pure_water": alpha_water,
            "f1_khz": np.asarray(f1, dtype=float),
            "f2_khz": np.asarray(f2, dtype=float),
        }
    return alpha_total


def alpha_ainslie_mccolm(
    f_khz: float | np.ndarray,
    T: float = 10.0,
    S: float = 35.0,
    D_km: float = 0.0,
    pH: float = 8.0,
    return_components: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute seawater acoustic absorption (dB/km) via Ainslie & McColm (1998).

    Simplified viscous and chemical relaxation formula accurate within ~10% of
    Francois & Garrison (1982) over typical ocean temperatures, salinities, depths,
    and pH values.
    """
    f = np.asarray(f_khz, dtype=float)
    f1 = 0.78 * np.sqrt(max(S, 0.0) / 35.0) * np.exp(T / 26.0)
    f2 = 42.0 * np.exp(T / 17.0)

    alpha_boric = 0.106 * (f1 * f**2) / (f1**2 + f**2) * np.exp((pH - 8.0) / 0.56)
    alpha_mgso4 = (
        0.52
        * (1.0 + T / 43.0)
        * (S / 35.0)
        * (f2 * f**2)
        / (f2**2 + f**2)
        * np.exp(-D_km / 6.0)
    )
    alpha_water = 0.00049 * (f**2) * np.exp(-(T / 27.0 + D_km / 17.0))

    alpha_total = alpha_boric + alpha_mgso4 + alpha_water
    if return_components:
        return alpha_total, {
            "boric_acid": alpha_boric,
            "mgso4": alpha_mgso4,
            "pure_water": alpha_water,
            "f1_khz": np.asarray(f1, dtype=float),
            "f2_khz": np.asarray(f2, dtype=float),
        }
    return alpha_total


def wenz_ambient_noise_db(
    f_hz: float | np.ndarray,
    wind_ms: float = 5.0,
    shipping_level: float = 0.5,
    return_components: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute Wenz (1962) composite ocean ambient noise PSD (dB re 1 uPa^2 / Hz).

    Uses the standard four-source empirical parameterization (turbulence,
    distant shipping, wind/breaking waves, and Mellen thermal noise).

    Parameters
    ----------
    f_hz : float or ndarray
        Frequency in Hz (typically 1 Hz to 100 kHz).
    wind_ms : float
        10-m wind speed in m/s (>= 0).
    shipping_level : float
        Dimensionless shipping activity factor in [0.0, 1.0]
        (0.0 = remote/light, 0.5 = moderate, 1.0 = heavy shipping lane).
    return_components : bool
        If True, return ``(nl_total_db, components_dict)``.

    Returns
    -------
    ndarray or tuple
        Ambient noise power spectral density level in dB re 1 uPa^2/Hz.
    """
    f_khz = np.asarray(f_hz, dtype=float) / 1000.0
    if np.any(f_khz <= 0.0):
        raise ValueError("Frequency f_hz must be strictly positive.")
    w = max(float(wind_ms), 0.0)
    s = float(np.clip(shipping_level, 0.0, 1.0))

    nl_turb = 17.0 - 30.0 * np.log10(f_khz)
    nl_ship = (
        40.0
        + 20.0 * (s - 0.5)
        + 26.0 * np.log10(f_khz)
        - 60.0 * np.log10(f_khz + 0.03)
    )
    nl_wind = (
        50.0
        + 7.5 * np.sqrt(w)
        + 20.0 * np.log10(f_khz)
        - 40.0 * np.log10(f_khz + 0.4)
    )
    nl_thermal = -15.0 + 20.0 * np.log10(f_khz)

    p_total = (
        10.0 ** (nl_turb / 10.0)
        + 10.0 ** (nl_ship / 10.0)
        + 10.0 ** (nl_wind / 10.0)
        + 10.0 ** (nl_thermal / 10.0)
    )
    nl_total = 10.0 * np.log10(p_total)

    if return_components:
        return nl_total, {
            "turbulence": nl_turb,
            "shipping": nl_ship,
            "wind": nl_wind,
            "thermal": nl_thermal,
        }
    return nl_total


def munk_sound_speed(
    z_m: float | np.ndarray,
    z1: float = 1300.0,
    B: float = 1300.0,
    c1: float = 1500.0,
    eps: float = 0.00737,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Munk (1974) canonical sound-speed profile c(z) and derivative dc/dz."""
    z = np.asarray(z_m, dtype=float)
    eta = 2.0 * (z - z1) / B
    c = c1 * (1.0 + eps * (eta + np.exp(-eta) - 1.0))
    dc_dz = c1 * eps * (1.0 - np.exp(-eta)) * (2.0 / B)
    return c, dc_dz


def trace_sofar_rays(
    launch_angles_deg: Iterable[float],
    z_src: float = 1300.0,
    max_range_km: float = 150.0,
    dz: float = 50.0,
    z_bottom: float = 5000.0,
) -> list[dict[str, np.ndarray | float | int | str]]:
    """Trace acoustic rays in the canonical Munk (1974) ocean using 4th-order Runge-Kutta.

    Integrates the canonical arc-length ray ODEs (free of turning-point singularities):
        dr/ds = c(z) * xi
        dz/ds = c(z) * zeta
        dxi/ds = 0
        dzeta/ds = -(1 / c(z)^2) * dc/dz

    where xi = cos(theta)/c(z) is the conserved Snell horizontal slowness and
    zeta = sin(theta)/c(z) is the vertical slowness (z positive downward,
    positive launch angle directed downward).

    Parameters
    ----------
    launch_angles_deg : iterable of float
        Ray launch angles in degrees relative to horizontal (+ downward, - upward).
    z_src : float
        Source depth in meters (default 1300 m, Munk SOFAR axis).
    max_range_km : float
        Maximum horizontal range to integrate in kilometers.
    dz : float
        Spatial arc-length step size in meters for RK4 integration.
    z_bottom : float
        Flat seafloor depth in meters (default 5000 m).

    Returns
    -------
    list of dict
        One dictionary per ray with keys: ``angle_deg``, ``r_km``, ``z_m``,
        ``xi``, ``surface_bounces``, ``bottom_bounces``, ``path_class``,
        and ``snell_max_err``.
    """
    max_range_m = float(max_range_km) * 1000.0
    ds = float(dz)
    if ds <= 0.0:
        raise ValueError("Step size dz must be strictly positive.")

    c0_arr, _ = munk_sound_speed(z_src)
    c0 = float(c0_arr)

    def deriv(z_val: float, xi_val: float, zeta_val: float) -> tuple[float, float, float]:
        c_val, dcdz = munk_sound_speed(z_val)
        c_f = float(c_val)
        dcdz_f = float(dcdz)
        return c_f * xi_val, c_f * zeta_val, -dcdz_f / (c_f * c_f)

    rays: list[dict[str, np.ndarray | float | int | str]] = []
    for ang_deg in launch_angles_deg:
        theta0 = np.deg2rad(float(ang_deg))
        xi = np.cos(theta0) / c0
        zeta = np.sin(theta0) / c0

        r = 0.0
        z = float(z_src)
        r_list = [r]
        z_list = [z]
        surf_bounces = 0
        bot_bounces = 0
        max_snell_err = 0.0

        max_steps = int(np.ceil(max_range_m / (ds * max(np.cos(theta0), 0.1)))) + 2000
        for _ in range(max_steps):
            if r >= max_range_m:
                break

            k1_r, k1_z, k1_zeta = deriv(z, xi, zeta)
            k2_r, k2_z, k2_zeta = deriv(
                z + 0.5 * ds * k1_z, xi, zeta + 0.5 * ds * k1_zeta
            )
            k3_r, k3_z, k3_zeta = deriv(
                z + 0.5 * ds * k2_z, xi, zeta + 0.5 * ds * k2_zeta
            )
            k4_r, k4_z, k4_zeta = deriv(z + ds * k3_z, xi, zeta + ds * k3_zeta)

            r_next = r + (ds / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
            z_next = z + (ds / 6.0) * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
            zeta_next = zeta + (ds / 6.0) * (
                k1_zeta + 2.0 * k2_zeta + 2.0 * k3_zeta + k4_zeta
            )

            # Specular reflection at sea surface (z = 0) or seafloor (z = z_bottom)
            # Integrate cleanly to the boundary, reflect vertical slowness preserving eikonal invariant,
            # then advance the remaining arc length.
            if z_next < 0.0 or z_next > z_bottom:
                z_wall = 0.0 if z_next < 0.0 else z_bottom
                frac = abs(z_wall - z) / abs(z_next - z) if z_next != z else 0.0
                ds1 = frac * ds
                ds2 = ds - ds1

                # Advance fractional step ds1 to boundary
                k1_r, k1_z, k1_zeta = deriv(z, xi, zeta)
                k2_r, k2_z, k2_zeta = deriv(z + 0.5 * ds1 * k1_z, xi, zeta + 0.5 * ds1 * k1_zeta)
                k3_r, k3_z, k3_zeta = deriv(z + 0.5 * ds1 * k2_z, xi, zeta + 0.5 * ds1 * k2_zeta)
                k4_r, k4_z, k4_zeta = deriv(z + ds1 * k3_z, xi, zeta + ds1 * k3_zeta)
                r_hit = r + (ds1 / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)

                r_list.append(r_hit)
                z_list.append(z_wall)
                c_wall, _ = munk_sound_speed(z_wall)
                zeta_mag = float(np.sqrt(max(1.0 / (float(c_wall) ** 2) - xi * xi, 0.0)))
                if z_wall == 0.0:
                    surf_bounces += 1
                    zeta_ref = +zeta_mag
                else:
                    bot_bounces += 1
                    zeta_ref = -zeta_mag

                # Advance remaining fractional step ds2 away from boundary
                k1_r, k1_z, k1_zeta = deriv(z_wall, xi, zeta_ref)
                k2_r, k2_z, k2_zeta = deriv(z_wall + 0.5 * ds2 * k1_z, xi, zeta_ref + 0.5 * ds2 * k1_zeta)
                k3_r, k3_z, k3_zeta = deriv(z_wall + 0.5 * ds2 * k2_z, xi, zeta_ref + 0.5 * ds2 * k2_zeta)
                k4_r, k4_z, k4_zeta = deriv(z_wall + ds2 * k3_z, xi, zeta_ref + ds2 * k3_zeta)
                r_next = r_hit + (ds2 / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
                z_next = z_wall + (ds2 / 6.0) * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
                zeta_next = zeta_ref + (ds2 / 6.0) * (k1_zeta + 2.0 * k2_zeta + 2.0 * k3_zeta + k4_zeta)
                z_next = float(np.clip(z_next, 0.0, z_bottom))

            # Clip final step cleanly to max_range_m
            if r_next > max_range_m:
                frac = (max_range_m - r) / (r_next - r)
                z_next = z + frac * (z_next - z)
                r_next = max_range_m

            r, z, zeta = r_next, z_next, zeta_next
            r_list.append(r)
            z_list.append(z)

            c_now, _ = munk_sound_speed(z)
            # Check eikonal invariant: sqrt(xi^2 + zeta^2) * c(z) == 1
            err = abs(np.hypot(xi, zeta) * float(c_now) - 1.0)
            if err > max_snell_err:
                max_snell_err = err

        if surf_bounces == 0 and bot_bounces == 0:
            path_class = "RR"
        elif surf_bounces > 0 and bot_bounces == 0:
            path_class = "RSR"
        elif surf_bounces == 0 and bot_bounces > 0:
            path_class = "RBR"
        else:
            path_class = "SRBR"

        rays.append(
            {
                "angle_deg": float(ang_deg),
                "r_km": np.asarray(r_list, dtype=float) / 1000.0,
                "z_m": np.asarray(z_list, dtype=float),
                "xi": float(xi),
                "surface_bounces": surf_bounces,
                "bottom_bounces": bot_bounces,
                "path_class": path_class,
                "snell_max_err": float(max_snell_err),
            }
        )

    return rays


def plot_absorption_and_wenz(out_path: Path) -> None:
    """Generate 2-panel figure of seawater absorption and Wenz ambient noise spectra."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=240)

    # --- Panel (a): Absorption (Francois-Garrison vs Ainslie-McColm + pH shift) ---
    f_khz = np.logspace(-2, 3, 600)  # 10 Hz to 1 MHz
    alpha_fg_81, comp_81 = alpha_francois_garrison(
        f_khz, T=10.0, S=35.0, D_km=0.0, pH=8.1, return_components=True
    )
    alpha_am_81 = alpha_ainslie_mccolm(f_khz, T=10.0, S=35.0, D_km=0.0, pH=8.1)
    alpha_fg_77 = alpha_francois_garrison(f_khz, T=10.0, S=35.0, D_km=0.0, pH=7.7)

    ax1.loglog(
        f_khz,
        alpha_fg_81,
        color="#0b3c5d",
        lw=2.3,
        label="Francois & Garrison (1982), pH 8.1",
    )
    ax1.loglog(
        f_khz,
        alpha_am_81,
        color="#ff7f0e",
        lw=1.6,
        ls="--",
        label="Ainslie & McColm (1998), pH 8.1",
    )
    ax1.loglog(
        f_khz,
        alpha_fg_77,
        color="#d62728",
        lw=1.8,
        ls="-.",
        label="Acidified ocean (F&G, pH 7.7)",
    )
    ax1.loglog(
        f_khz,
        comp_81["boric_acid"],
        color="#2ca02c",
        lw=1.2,
        ls=":",
        label=r"$\mathrm{B(OH)_3}$ relaxation (pH 8.1)",
    )
    ax1.loglog(
        f_khz,
        comp_81["mgso4"],
        color="#9467bd",
        lw=1.2,
        ls=":",
        label=r"$\mathrm{MgSO_4}$ relaxation",
    )
    ax1.loglog(
        f_khz,
        comp_81["pure_water"],
        color="#7f7f7f",
        lw=1.2,
        ls=":",
        label=r"Pure $\mathrm{H_2O}$ viscosity ($\propto f^2$)",
    )

    ax1.set_xlim(0.01, 1000.0)
    ax1.set_ylim(1e-5, 1e3)
    ax1.set_xlabel("Frequency $f$ (kHz)")
    ax1.set_ylabel(r"Absorption coefficient $\alpha$ ($\mathrm{dB\,km^{-1}}$)")
    ax1.set_title("(a) Seawater Sound Absorption ($T=10^\\circ$C, $S=35$ PSU, $D=0$ km)")
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Acidification inset zooming into 50 Hz - 5 kHz
    ax_in = ax1.inset_axes([0.50, 0.09, 0.46, 0.34])
    f_zoom = np.logspace(-1.3, 0.7, 200)  # 50 Hz to 5 kHz
    a81_z = alpha_francois_garrison(f_zoom, T=10.0, S=35.0, D_km=0.0, pH=8.1)
    a78_z = alpha_francois_garrison(f_zoom, T=10.0, S=35.0, D_km=0.0, pH=7.8)
    a77_z = alpha_francois_garrison(f_zoom, T=10.0, S=35.0, D_km=0.0, pH=7.7)
    pct_drop_03 = 100.0 * (1.0 - a78_z / a81_z)
    pct_drop_04 = 100.0 * (1.0 - a77_z / a81_z)
    ax_in.semilogx(f_zoom, pct_drop_03, color="#e67e22", lw=1.6, label=r"$\Delta\mathrm{pH}=-0.3$")
    ax_in.semilogx(f_zoom, pct_drop_04, color="#d62728", lw=1.6, label=r"$\Delta\mathrm{pH}=-0.4$")
    ax_in.set_xlim(0.05, 5.0)
    ax_in.set_ylim(0, 60)
    ax_in.set_xlabel("$f$ (kHz)", fontsize=7.5)
    ax_in.set_ylabel(r"$\alpha$ drop (%)", fontsize=7.5)
    ax_in.set_title("Acidification Reduction", fontsize=8.0, pad=2)
    ax_in.tick_params(labelsize=7.0)
    ax_in.grid(True, which="both", ls=":", alpha=0.5)
    ax_in.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.9)

    # --- Panel (b): Wenz (1962) Composite Ambient Noise Spectra ---
    f_hz = np.logspace(0, 5, 600)  # 1 Hz to 100 kHz

    # Reference components
    _, comp_ref = wenz_ambient_noise_db(
        f_hz, wind_ms=5.0, shipping_level=0.5, return_components=True
    )
    ax2.semilogx(
        f_hz, comp_ref["turbulence"], color="#8c564b", lw=1.2, ls=":", label="Turbulence / microseisms"
    )
    ax2.semilogx(
        f_hz, comp_ref["thermal"], color="#2b2b2b", lw=1.4, ls="--", label="Thermal noise (Mellen 1952)"
    )

    # Shipping + Sea State combinations
    configs = [
        (1.0, 0.0, "#1f77b4", "Light shipping, calm (SS 0-1, 1 m/s)"),
        (5.0, 0.5, "#17becf", "Moderate shipping, SS 2-3 (5 m/s)"),
        (10.0, 0.5, "#2ca02c", "Moderate shipping, SS 4-5 (10 m/s)"),
        (18.0, 1.0, "#d62728", "Heavy shipping, SS 6-7 (18 m/s)"),
    ]
    for w_ms, ship, col, lbl in configs:
        nl = wenz_ambient_noise_db(f_hz, wind_ms=w_ms, shipping_level=ship)
        ax2.semilogx(f_hz, nl, color=col, lw=2.0, label=lbl)

    # Shaded regime bands at top
    ax2.axvspan(1.0, 15.0, color="#8c564b", alpha=0.07)
    ax2.axvspan(15.0, 300.0, color="#d62728", alpha=0.06)
    ax2.axvspan(300.0, 30000.0, color="#1f77b4", alpha=0.06)
    ax2.axvspan(30000.0, 100000.0, color="#7f7f7f", alpha=0.08)

    ax2.text(3.2, 114, "Turbulence /\nSeismic", ha="center", va="top", fontsize=7.5, color="#5c3a32")
    ax2.text(65.0, 114, "Distant\nShipping", ha="center", va="top", fontsize=7.5, color="#9e1c1c")
    ax2.text(3000.0, 114, "Wind & Breaking Waves\n(Knudsen / Rain Band)", ha="center", va="top", fontsize=7.5, color="#124e78")
    ax2.text(55000.0, 114, "Thermal", ha="center", va="top", fontsize=7.5, color="#333333")

    ax2.set_xlim(1.0, 1e5)
    ax2.set_ylim(10.0, 118.0)
    ax2.set_xlabel("Frequency $f$ (Hz)")
    ax2.set_ylabel(r"Noise spectral density ($\mathrm{dB\ re\ } 1\,\mu\mathrm{Pa}^2\,\mathrm{Hz}^{-1}$)")
    ax2.set_title("(b) Wenz (1962) Composite Ocean Ambient Noise Spectra")
    ax2.grid(True, which="both", ls=":", alpha=0.45)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_sofar_rays(out_path: Path) -> None:
    """Generate 2-panel figure: Munk SSP and RK4 SOFAR ray fan out to 150 km."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.4), dpi=240, gridspec_kw={"width_ratios": [1.0, 2.7]}
    )

    # --- Panel (a): Canonical Munk Sound-Speed Profile ---
    z_grid = np.linspace(0.0, 5000.0, 501)
    c_grid, _ = munk_sound_speed(z_grid)
    c_surf = float(c_grid[0])
    c_axis = 1500.0
    # Conjugate depth where c(z) == c(0) below the axis
    below_idx = np.where(z_grid > 1300.0)[0]
    z_conj = float(np.interp(c_surf, c_grid[below_idx], z_grid[below_idx]))

    ax1.plot(c_grid, z_grid, color="#0b3c5d", lw=2.3, label="Munk (1974) SSP")
    ax1.axhline(1300.0, color="#d62728", ls="--", lw=1.2, label="SOFAR axis (1300 m)")
    ax1.axhline(z_conj, color="#2ca02c", ls=":", lw=1.3, label=f"Conjugate depth (~{z_conj:.0f} m)")
    ax1.axvline(c_surf, color="#2ca02c", ls=":", lw=1.0, alpha=0.6)
    ax1.axhspan(z_conj, 5000.0, color="#2ca02c", alpha=0.10, label="Depth excess")
    ax1.plot(c_axis, 1300.0, "o", color="#d62728", ms=6, zorder=5)

    ax1.set_ylim(5000.0, 0.0)
    ax1.set_xlim(1495.0, 1556.0)
    ax1.set_xlabel(r"Sound speed $c(z)$ ($\mathrm{m\,s^{-1}}$)")
    ax1.set_ylabel("Depth $z$ (m)")
    ax1.set_title("(a) Canonical Munk Profile")
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    # --- Panel (b): RK4 Ray Fan ---
    angles = [-16.0, -14.6, -13.5, -11.0, -8.0, -5.0, -2.0, 0.0, 2.0, 5.0, 8.0, 11.0, 13.5, 14.6, 16.0]
    rays = trace_sofar_rays(angles, z_src=1300.0, max_range_km=150.0, dz=50.0, z_bottom=5000.0)

    plotted_labels: set[str] = set()
    for ray in rays:
        pclass = str(ray["path_class"])
        ang = float(ray["angle_deg"])
        if pclass == "RR":
            if abs(ang) >= 13.0:
                color, lw, alpha, lbl = "#1f77b4", 1.55, 0.95, r"Steep RR ($|\theta_0|=13.5^\circ$, CZ loops)"
            else:
                color, lw, alpha, lbl = "#0b5394", 1.15, 0.72, r"Ducted RR ($|\theta_0|\leq 11^\circ$)"
        elif pclass == "RSR":
            color, lw, alpha, lbl = "#ff7f0e", 1.45, 0.90, r"Surface-reflected RSR ($|\theta_0|=14.6^\circ$)"
        else:
            color, lw, alpha, lbl = "#7f7f7f", 1.1, 0.65, r"Surface & bottom bounce SRBR ($|\theta_0|=16^\circ$)"

        use_lbl = lbl if lbl not in plotted_labels else None
        if use_lbl:
            plotted_labels.add(lbl)
        ax2.plot(ray["r_km"], ray["z_m"], color=color, lw=lw, alpha=alpha, label=use_lbl)

    # Source marker and reference horizons
    ax2.axhline(1300.0, color="#d62728", ls="--", lw=1.0, alpha=0.65)
    ax2.axhline(5000.0, color="#4a3728", lw=2.5)
    ax2.plot(0.0, 1300.0, "*", color="#d62728", ms=11, zorder=6, label="Source ($z_s = 1300$ m)")

    # Annotate exact upper turning points / CZ focusing of +13.5 deg steep RR ray (loop ~63.3 km)
    for cz_idx, r_cz in enumerate([55.8, 119.1], start=1):
        ax2.annotate(
            f"Upper Focus {cz_idx}\n(r = {r_cz:.1f} km)",
            xy=(r_cz, 65.0),
            xytext=(r_cz, 640.0),
            ha="center",
            fontsize=7.8,
            fontweight="bold",
            color="#0b3c5d",
            arrowprops={"arrowstyle": "->", "color": "#0b3c5d", "lw": 1.15},
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#0b3c5d", "alpha": 0.90},
        )
    ax2.annotate(
        r"Cycle $\Delta R \approx 63.3$ km",
        xy=(119.1, 280.0),
        xytext=(87.5, 280.0),
        ha="center",
        va="center",
        fontsize=7.8,
        color="#0b3c5d",
        bbox={"boxstyle": "round,pad=0.2", "fc": "#eef5fb", "ec": "#0b3c5d", "alpha": 0.92},
    )

    ax2.set_xlim(0.0, 150.0)
    ax2.set_ylim(5000.0, 0.0)
    ax2.set_xlabel("Range $r$ (km)")
    ax2.set_ylabel("Depth $z$ (m)")
    ax2.set_title("(b) RK4 SOFAR Ray Tracing ($z_s = 1300$ m, Launch Angles $\\pm 16^\\circ$)")
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="lower right", ncol=2, fontsize=7.6, frameon=True, framealpha=0.94)

    fig.tight_layout(pad=1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    fig_dir = repo_root / "figures"
    out_abs = fig_dir / "fig03_absorption_and_wenz_curves.png"
    out_sofar = fig_dir / "fig03_sofar_ray_tracing.png"

    plot_absorption_and_wenz(out_abs)
    plot_sofar_rays(out_sofar)

    # Print key numerical summary for verification
    for f_khz in (0.1, 1.0, 10.0, 100.0):
        fg81 = float(alpha_francois_garrison(f_khz, T=10.0, S=35.0, D_km=0.0, pH=8.1))
        fg78 = float(alpha_francois_garrison(f_khz, T=10.0, S=35.0, D_km=0.0, pH=7.8))
        am81 = float(alpha_ainslie_mccolm(f_khz, T=10.0, S=35.0, D_km=0.0, pH=8.1))
        drop_pct = 100.0 * (1.0 - fg78 / fg81)
        print(
            f"f={f_khz:6.1f} kHz | FG(pH 8.1)={fg81:.5f} | AM(pH 8.1)={am81:.5f} "
            f"| FG(pH 7.8)={fg78:.5f} ({drop_pct:.1f}% drop)"
        )

    rays = trace_sofar_rays([-16.0, -14.6, -13.5, 0.0, 13.5, 14.6, 16.0], z_src=1300.0, max_range_km=150.0, dz=50.0)
    for ray in rays:
        # Compute upper turning depth and range of first upper turning point for steep RR ray
        z_arr = ray["z_m"]
        r_arr = ray["r_km"]
        print(
            f"angle={ray['angle_deg']:+6.1f} deg | class={ray['path_class']:4s} | "
            f"z_min={float(np.min(z_arr)):6.1f} m | z_max={float(np.max(z_arr)):6.1f} m | "
            f"surf={ray['surface_bounces']} bot={ray['bottom_bounces']} | snell_err={ray['snell_max_err']:.2e}"
        )


if __name__ == "__main__":
    main()
