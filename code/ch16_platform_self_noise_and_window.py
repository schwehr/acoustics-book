#!/usr/bin/env python3
"""Chapter 16 computational demonstrations: Acoustic window transmission loss,
platform self-noise vs. ocean ambient noise, and bubble-sweepdown attenuation.

Generates one publication-quality three-panel figure in ``figures/``:
``fig16_acoustic_window_and_self_noise.png``:
  (a) Exact normal-incidence three-layer fluid-plate-fluid acoustic window
      transmission loss (0.5 to 500 kHz) comparing rho-c-matched polyurethane
      (25 mm), glass-reinforced plastic / GRP (15 mm), titanium Ti-6Al-4V
      (4 mm), and structural steel (10 mm), illustrating thin-wall roll-off
      and Fabry-Perot half-wavelength transparency (h = n * lambda_p / 2).
  (b) Platform self-noise spectral density at a hull-mounted sonar array
      (10 Hz to 100 kHz) versus canonical Wenz (1962) Sea State 2 and Sea
      State 4 ambient noise curves, comparing a conventional research vessel
      at 6 kt (sub-cavitating) and 12 kt (cavitating), an ICES CRR 209
      quiet research vessel at 11 kt, and a buoyancy glider at 0.6 kt.
  (c) Two-way active-sonar bubble-sweepdown attenuation versus swept-down
      bubble-layer thickness (0 to 0.6 m) across void fractions beta_v from
      1e-6 to 1e-4 at 38 kHz (EK80) and 12 kHz (deep MBES), computed from
      the Commander & Prosperetti (1989) bubbly-liquid dispersion relation.

Uses only Python stdlib + numpy + scipy + matplotlib (fully offline).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Reference seawater acoustic parameters
RHO_WATER = 1025.0  # kg m^-3
C_WATER = 1500.0  # m s^-1
Z_WATER = RHO_WATER * C_WATER  # Pa s m^-1 (1.5375e6 Rayl = 1.5375 MRayl)

# Acoustic window material properties (density kg/m^3, longitudinal c_p m/s, thickness m)
WINDOW_MATERIALS: dict[str, dict[str, float | str]] = {
    "PU_25mm": {
        "label": "Polyurethane (25 mm, Z = 1.64 MRayl)",
        "rho": 1080.0,
        "c_p": 1520.0,
        "thickness_m": 0.025,
        "color": "#0072B2",
        "linestyle": "-",
    },
    "GRP_15mm": {
        "label": "GRP / Fiberglass (15 mm, Z = 5.0 MRayl)",
        "rho": 1850.0,
        "c_p": 2700.0,
        "thickness_m": 0.015,
        "color": "#009E73",
        "linestyle": "--",
    },
    "Ti_4mm": {
        "label": "Titanium Ti-6Al-4V (4 mm, Z = 27.0 MRayl)",
        "rho": 4430.0,
        "c_p": 6100.0,
        "thickness_m": 0.004,
        "color": "#E69F00",
        "linestyle": "-.",
    },
    "Steel_10mm": {
        "label": "Structural Steel (10 mm, Z = 46.3 MRayl)",
        "rho": 7850.0,
        "c_p": 5900.0,
        "thickness_m": 0.010,
        "color": "#D55E00",
        "linestyle": ":",
    },
}


def acoustic_window_transmission_coeff(
    freq_hz: np.ndarray | float,
    thickness_m: float,
    rho_plate: float,
    c_plate: float,
    z_fluid: float = Z_WATER,
) -> np.ndarray:
    """Exact normal-incidence intensity transmission coefficient T_I for a
    lossless homogeneous plate of thickness ``thickness_m`` immersed in a
    fluid of characteristic acoustic impedance ``z_fluid`` (Kinsler et al.,
    2000; Brekhovskikh, 1980).

    Parameters
    ----------
    freq_hz : array_like or float
        Acoustic frequency in Hz (must be > 0).
    thickness_m : float
        Plate thickness h in meters (must be >= 0).
    rho_plate : float
        Plate mass density in kg m^-3.
    c_plate : float
        Plate longitudinal sound speed in m s^-1.
    z_fluid : float, optional
        Surrounding fluid acoustic impedance rho_w * c_w in Pa s m^-1.

    Returns
    -------
    np.ndarray
        Dimensionless intensity transmission coefficient T_I in (0, 1].
    """
    f = np.asarray(freq_hz, dtype=float)
    z_plate = float(rho_plate) * float(c_plate)
    k_plate = 2.0 * np.pi * f / float(c_plate)
    impedance_term = 0.25 * (z_plate / z_fluid - z_fluid / z_plate) ** 2
    denom = 1.0 + impedance_term * np.sin(k_plate * float(thickness_m)) ** 2
    return 1.0 / denom


def acoustic_window_transmission_loss_db(
    freq_hz: np.ndarray | float,
    thickness_m: float,
    rho_plate: float,
    c_plate: float,
    z_fluid: float = Z_WATER,
    two_way: bool = False,
) -> np.ndarray:
    """Return one-way (or two-way) acoustic window transmission loss in dB (>= 0)."""
    ti = acoustic_window_transmission_coeff(
        freq_hz=freq_hz,
        thickness_m=thickness_m,
        rho_plate=rho_plate,
        c_plate=c_plate,
        z_fluid=z_fluid,
    )
    tl_one_way = -10.0 * np.log10(np.clip(ti, 1e-15, 1.0))
    return 2.0 * tl_one_way if two_way else tl_one_way


def half_wave_frequency_hz(thickness_m: float, c_plate: float, mode_n: int = 1) -> float:
    """Return the n-th Fabry-Perot half-wavelength transparency frequency f_n = n c_p / (2 h)."""
    return float(mode_n) * float(c_plate) / (2.0 * float(thickness_m))


def wenz_ambient_noise_psd_db(
    freq_hz: np.ndarray,
    sea_state: float = 2.0,
    shipping_level: float = 0.5,
) -> np.ndarray:
    """Canonical Wenz (1962) ocean ambient noise pressure spectral density
    (dB re 1 uPa^2 Hz^-1) combining turbulence, shipping, wind/wave Knudsen
    noise, and Mellen (1952) thermal noise.
    """
    f = np.asarray(freq_hz, dtype=float)
    f_khz = f / 1000.0

    # Low-frequency oceanic turbulence
    nl_turb = 17.0 - 30.0 * np.log10(np.maximum(f_khz, 1e-4))

    # Distant commercial shipping (shipping_level in [0, 1])
    nl_ship = (
        40.0
        + 20.0 * (shipping_level - 0.5)
        + 26.0 * np.log10(np.maximum(f_khz, 1e-4))
        - 60.0 * np.log10(np.maximum(f_khz, 1e-4) + 0.03)
    )

    # Surface wind / breaking wave noise mapped from Beaufort/WMO sea state
    # Approximate wind speed in m/s for SS0..SS6
    wind_ms = 1.5 + 2.2 * float(sea_state) ** 1.15
    nl_wind = (
        50.0
        + 7.5 * np.sqrt(wind_ms)
        + 20.0 * np.log10(np.maximum(f_khz, 1e-4))
        - 40.0 * np.log10(np.maximum(f_khz, 1e-4) + 0.4)
    )

    # Mellen (1952) thermal molecular agitation noise
    nl_therm = -15.0 + 20.0 * np.log10(np.maximum(f_khz, 1e-4))

    # Incoherent intensity sum
    p_sum = (
        10.0 ** (nl_turb / 10.0)
        + 10.0 ** (nl_ship / 10.0)
        + 10.0 ** (nl_wind / 10.0)
        + 10.0 ** (nl_therm / 10.0)
    )
    return 10.0 * np.log10(p_sum)


def platform_self_noise_psd_db(
    freq_hz: np.ndarray,
    speed_kt: float,
    platform_type: str = "conventional_rv",
) -> np.ndarray:
    """Parametric physics-based model of hull-mounted sonar platform self-noise
    pressure spectral density (dB re 1 uPa^2 Hz^-1) combining machinery,
    propeller cavitation (above inception speed U_cav), and turbulent boundary
    layer (TBL) flow noise (Ross, 1976; Mitson, 1995; Urick, 1983).

    Parameters
    ----------
    freq_hz : np.ndarray
        Frequency array in Hz.
    speed_kt : float
        Platform speed through water in knots.
    platform_type : {'conventional_rv', 'ices209_rv', 'glider'}
        Platform acoustic architecture.

    Returns
    -------
    np.ndarray
        Self-noise spectral density in dB re 1 uPa^2 Hz^-1.
    """
    f = np.asarray(freq_hz, dtype=float)
    f_khz = f / 1000.0
    u_ref = max(float(speed_kt), 0.1)

    if platform_type == "glider":
        # Buoyancy-driven glider (~0.6 kt, hydraulic pump off): minimal TBL +
        # tiny electronics floor; falls near/below SS2 above ~200 Hz.
        flow_db = 48.0 + 35.0 * np.log10(u_ref / 0.6) - 22.0 * np.log10(np.maximum(f / 50.0, 0.2))
        elec_db = np.full_like(f, 34.0) - 4.0 * np.log10(np.maximum(f_khz, 0.01))
        return 10.0 * np.log10(10.0 ** (flow_db / 10.0) + 10.0 ** (elec_db / 10.0))

    if platform_type == "ices209_rv":
        # ICES CRR 209 quiet research vessel (double-stage resiliently mounted
        # diesel-electric plant, cavitation-delayed fixed-pitch propeller with
        # U_cav ~ 11.5 kt, drop keel / hydrodynamic gondola)
        u_cav = 11.5
        mach_base = 76.0
        flow_base = 52.0
        cav_boost = 0.0 if u_ref <= u_cav else 45.0 * np.log10(u_ref / u_cav)
    elif platform_type == "conventional_rv":
        # Conventional research vessel / cargo-hull conversion (single-stage
        # mounts, controllable-pitch propeller cavitating above U_cav ~ 8.5 kt)
        u_cav = 8.5
        mach_base = 92.0
        flow_base = 60.0
        cav_boost = 0.0 if u_ref <= u_cav else 55.0 * np.log10(u_ref / u_cav)
    else:
        raise ValueError(f"Unsupported platform_type: {platform_type!r}")

    # 1. Structure-borne machinery noise (dominant 10 Hz - 1 kHz, rolls off -20 dB/dec)
    nl_mach = (
        mach_base
        + 15.0 * np.log10(u_ref / 6.0)
        - 22.0 * np.log10(1.0 + (f / 120.0) ** 1.15)
    )

    # 2. Propeller cavitation spectrum (peaked ~60-150 Hz, -18 dB/dec high-freq tail)
    if u_ref > u_cav:
        cav_peak = 88.0 + cav_boost
        nl_cav = (
            cav_peak
            + 12.0 * np.log10(f / 80.0)
            - 30.0 * np.log10(1.0 + (f / 120.0) ** 0.95)
        )
    else:
        # Sub-cavitating weak tip-vortex / wake floor
        nl_cav = np.full_like(f, -40.0)

    # 3. Turbulent boundary layer (TBL) flow noise at hydrophone face
    # Scales ~U^3 to U^4 (30-40 log10 U) after spatial averaging over finite array
    nl_tbl = (
        flow_base
        + 36.0 * np.log10(u_ref / 6.0)
        - 18.0 * np.log10(1.0 + (f / 800.0) ** 0.95)
    )

    p_total = (
        10.0 ** (nl_mach / 10.0)
        + 10.0 ** (nl_cav / 10.0)
        + 10.0 ** (nl_tbl / 10.0)
    )
    return 10.0 * np.log10(p_total)


def bubble_layer_attenuation_db_per_m(
    freq_hz: float,
    void_fraction: float,
    depth_m: float = 5.0,
    a_min_um: float = 15.0,
    a_max_um: float = 2000.0,
    power_slope: float = 3.5,
    n_bins: int = 500,
) -> float:
    """Compute one-way acoustic attenuation (dB m^-1) through a bubbly seawater
    layer of total air void fraction ``void_fraction`` using the linear
    Commander & Prosperetti (1989) bubbly-liquid dispersion relation.

    Bubble number density follows a power-law size distribution
    n(a) = A * a^(-power_slope) over [a_min_um, a_max_um], normalized so that
    integral (4/3 pi a^3 n(a) da) == void_fraction.

    Parameters
    ----------
    freq_hz : float
        Acoustic frequency in Hz.
    void_fraction : float
        Total gas volume fraction beta_v (dimensionless, >= 0).
    depth_m : float, optional
        Hydrostatic depth of the swept-down bubble layer in meters.
    a_min_um, a_max_um : float, optional
        Minimum and maximum bubble radii in micrometers.
    power_slope : float, optional
        Power-law exponent s in n(a) ~ a^(-s) (typically ~4 in breaking-wave
        oceanic plumes).
    n_bins : int, optional
        Logarithmic quadrature grid size over bubble radius.

    Returns
    -------
    float
        One-way acoustic attenuation alpha_b in dB m^-1 (>= 0).
    """
    if void_fraction <= 0.0:
        return 0.0

    omega = 2.0 * np.pi * float(freq_hz)
    p0 = 101325.0 + RHO_WATER * 9.80665 * float(depth_m)  # Pa
    gamma_air = 1.4  # ratio of specific heats for air
    mu_water = 1.15e-3  # dynamic viscosity of seawater at ~15 C (Pa s)
    d_thermal = 2.0e-5  # thermal diffusivity of air (m^2 s^-1)
    sigma_surf = 0.072  # surface tension (N m^-1)

    # Logarithmic grid over bubble radius a (m)
    a = np.geomspace(a_min_um * 1e-6, a_max_um * 1e-6, n_bins)
    unnorm_n = a ** (-float(power_slope))
    vol_integral = np.trapezoid((4.0 / 3.0) * np.pi * a**3 * unnorm_n, a)
    n_a = unnorm_n * (float(void_fraction) / vol_integral)

    # Prosperetti (1977) / Commander & Prosperetti (1989) complex thermal factor Phi
    chi = np.sqrt(1j * omega * a**2 / d_thermal)
    # Use tanh-safe formulation for large |chi|
    coth_chi = np.where(
        np.abs(chi) > 40.0,
        1.0 + 0.0j,
        np.cosh(chi) / np.sinh(chi),
    )
    phi_complex = (3.0 * gamma_air) / (
        1.0 - 3.0 * (gamma_air - 1.0) * 1j * (d_thermal / (omega * a**2)) * (chi * coth_chi - 1.0)
    )
    kappa_eff = np.real(phi_complex) / 3.0
    # Equilibrium pressure inside bubble including Laplace surface tension
    p_eq = p0 + 2.0 * sigma_surf / a
    omega0_sq = (p_eq / (RHO_WATER * a**2)) * (3.0 * kappa_eff - 2.0 * sigma_surf / (p_eq * a))

    # Damping coefficients b = b_rad + b_vis + b_th (s^-1)
    b_vis = 2.0 * mu_water / (RHO_WATER * a**2)
    b_th = (p_eq / (2.0 * RHO_WATER * omega * a**2)) * np.imag(phi_complex)
    b_rad = (omega**2 * a) / (2.0 * C_WATER)
    b_tot = b_vis + b_th + b_rad

    # Commander & Prosperetti (1989) effective complex wavenumber squared:
    # k_eff^2 = (omega / c_w)^2 + 4 pi omega^2 * int [a n(a) / (omega0^2 - omega^2 + 2 i b omega)] da
    integrand = (a * n_a) / (omega0_sq - omega**2 + 2.0j * b_tot * omega)
    integral_val = np.trapezoid(integrand, a)
    k_eff_sq = (omega / C_WATER) ** 2 + 4.0 * np.pi * omega**2 * integral_val
    k_eff = np.sqrt(k_eff_sq)
    # Positive attenuation rate in Np m^-1 (Im(k_eff) has negative sign here)
    alpha_np_per_m = abs(float(np.imag(k_eff)))
    return float(20.0 * np.log10(np.e) * alpha_np_per_m)


def bubble_two_way_attenuation_db(
    layer_thickness_m: np.ndarray | float,
    freq_hz: float,
    void_fraction: float,
    depth_m: float = 5.0,
) -> np.ndarray:
    """Two-way active-sonar bubble-sweepdown attenuation (dB) through a layer
    of thickness ``layer_thickness_m``.
    """
    alpha_one_way = bubble_layer_attenuation_db_per_m(
        freq_hz=freq_hz,
        void_fraction=void_fraction,
        depth_m=depth_m,
    )
    return 2.0 * alpha_one_way * np.asarray(layer_thickness_m, dtype=float)


def generate_figure(out_path: str | Path) -> dict[str, Any]:
    """Generate the three-panel Chapter 16 publication figure at 250 dpi."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "axes.titlesize": 9.6,
            "axes.labelsize": 8.8,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7), dpi=250)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.14, top=0.86, wspace=0.26)

    # ------------------------------------------------------------------
    # Panel (a): Acoustic Window Transmission Loss (0.5 - 500 kHz)
    # ------------------------------------------------------------------
    ax0 = axes[0]
    freqs_win_hz = np.geomspace(500.0, 500_000.0, 2500)
    freqs_win_khz = freqs_win_hz / 1000.0

    for key, spec in WINDOW_MATERIALS.items():
        tl_db = acoustic_window_transmission_loss_db(
            freq_hz=freqs_win_hz,
            thickness_m=float(spec["thickness_m"]),
            rho_plate=float(spec["rho"]),
            c_plate=float(spec["c_p"]),
        )
        ax0.plot(
            freqs_win_khz,
            tl_db,
            label=str(spec["label"]),
            color=str(spec["color"]),
            linestyle=str(spec["linestyle"]),
            linewidth=1.8 if key != "Steel_10mm" else 1.7,
        )

    # Highlight half-wavelength transparency frequencies for GRP (90 kHz) and Steel (295 kHz)
    f_grp_hw = half_wave_frequency_hz(0.015, 2700.0, 1) / 1000.0
    f_steel_hw = half_wave_frequency_hz(0.010, 5900.0, 1) / 1000.0
    ax0.scatter([f_grp_hw, f_steel_hw], [0.0, 0.0], color=["#009E73", "#D55E00"], s=32, zorder=5)
    ax0.annotate(
        r"GRP $h=\lambda_p/2$" + f"\n({f_grp_hw:.0f} kHz)",
        xy=(f_grp_hw, 0.25),
        xytext=(15.0, 14.5),
        fontsize=7.2,
        color="#006B4E",
        arrowprops={"arrowstyle": "->", "color": "#009E73", "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#009E73", "alpha": 0.94},
    )
    ax0.annotate(
        r"Steel $h=\lambda_p/2$" + f"\n({f_steel_hw:.0f} kHz)",
        xy=(f_steel_hw, 0.25),
        xytext=(19.0, 8.2),
        fontsize=7.2,
        color="#A04000",
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 0.9, "connectionstyle": "arc3,rad=-0.12"},
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#D55E00", "alpha": 0.94},
    )

    ax0.axhline(1.0, color="#666666", linestyle="--", linewidth=0.8, alpha=0.65)
    ax0.text(0.58, 1.35, "1 dB one-way budget", fontsize=7.0, color="#555555")

    ax0.set_xscale("log")
    ax0.set_xlim(0.5, 500.0)
    ax0.set_ylim(-0.5, 25.5)
    ax0.set_xlabel("Frequency (kHz)")
    ax0.set_ylabel("One-Way Transmission Loss (dB)")
    ax0.set_title("(a) 3-Layer Acoustic Window Transmission Loss")
    ax0.grid(True, which="both", linestyle=":", alpha=0.35)
    ax0.legend(loc="upper left", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (b): Platform Self-Noise vs. Wenz Ambient Noise
    # ------------------------------------------------------------------
    ax1 = axes[1]
    freqs_noise_hz = np.geomspace(10.0, 100_000.0, 600)

    wenz_ss2 = wenz_ambient_noise_psd_db(freqs_noise_hz, sea_state=2.0, shipping_level=0.35)
    wenz_ss4 = wenz_ambient_noise_psd_db(freqs_noise_hz, sea_state=4.0, shipping_level=0.50)
    rv_conv_12 = platform_self_noise_psd_db(freqs_noise_hz, speed_kt=12.0, platform_type="conventional_rv")
    rv_conv_6 = platform_self_noise_psd_db(freqs_noise_hz, speed_kt=6.0, platform_type="conventional_rv")
    rv_ices_11 = platform_self_noise_psd_db(freqs_noise_hz, speed_kt=11.0, platform_type="ices209_rv")
    glider_06 = platform_self_noise_psd_db(freqs_noise_hz, speed_kt=0.6, platform_type="glider")

    # Shaded survey sonar bands
    ax1.axvspan(10_000, 14_000, color="#CC79A7", alpha=0.14)
    ax1.axvspan(34_000, 42_000, color="#56B4E9", alpha=0.16)
    ax1.text(12_000, 109.0, "12 kHz\nMBES", ha="center", va="top", fontsize=6.8, color="#7A345C")
    ax1.text(38_000, 109.0, "38 kHz\nEK80", ha="center", va="top", fontsize=6.8, color="#005B8A")

    ax1.fill_between(freqs_noise_hz, wenz_ss2, wenz_ss4, color="#999999", alpha=0.18)
    ax1.plot(freqs_noise_hz, wenz_ss4, color="#4D4D4D", linestyle="--", linewidth=1.3, label="Wenz Ambient (SS4)")
    ax1.plot(freqs_noise_hz, wenz_ss2, color="#7F7F7F", linestyle=":", linewidth=1.3, label="Wenz Ambient (SS2)")

    ax1.plot(freqs_noise_hz, rv_conv_12, color="#D55E00", linestyle="-", linewidth=2.0, label="Conv. RV 12 kt (cavitating)")
    ax1.plot(freqs_noise_hz, rv_conv_6, color="#E69F00", linestyle="-.", linewidth=1.7, label="Conv. RV 6 kt (sub-cav.)")
    ax1.plot(freqs_noise_hz, rv_ices_11, color="#0072B2", linestyle="-", linewidth=1.9, label="ICES 209 Quiet RV (11 kt)")
    ax1.plot(freqs_noise_hz, glider_06, color="#009E73", linestyle="--", linewidth=1.8, label="Buoyancy Glider (0.6 kt)")

    ax1.set_xscale("log")
    ax1.set_xlim(10.0, 100_000.0)
    ax1.set_ylim(20.0, 112.0)
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel(r"Noise PSD ($\mathrm{dB\ re\ }1\,\mu\mathrm{Pa}^2\,\mathrm{Hz}^{-1}$)")
    ax1.set_title("(b) Platform Self-Noise vs. Wenz Ambient Noise")
    ax1.grid(True, which="both", linestyle=":", alpha=0.35)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), ncol=2, fontsize=5.8, columnspacing=0.8, handlelength=1.8, frameon=True, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel (c): Bubble-Sweepdown Two-Way Attenuation vs. Layer Thickness
    # ------------------------------------------------------------------
    ax2 = axes[2]
    layer_m = np.linspace(0.0, 0.6, 200)
    void_cases = [
        (1e-6, 38_000.0, r"$\beta_v = 10^{-6}$ (38 kHz)", "#009E73", ":"),
        (1e-5, 38_000.0, r"$\beta_v = 10^{-5}$ (38 kHz)", "#0072B2", "--"),
        (3e-5, 38_000.0, r"$\beta_v = 3\times 10^{-5}$ (38 kHz)", "#E69F00", "-."),
        (1e-4, 12_000.0, r"$\beta_v = 10^{-4}$ (12 kHz)", "#CC79A7", "-"),
        (1e-4, 38_000.0, r"$\beta_v = 10^{-4}$ (38 kHz)", "#D55E00", "-"),
    ]

    att_summary: dict[str, float] = {}
    for bv, f_hz, lbl, col, ls in void_cases:
        att_2way = bubble_two_way_attenuation_db(layer_m, freq_hz=f_hz, void_fraction=bv, depth_m=5.0)
        ax2.plot(layer_m, att_2way, label=lbl, color=col, linestyle=ls, linewidth=1.9)
        att_summary[f"bv_{bv:.0e}_{int(f_hz // 1000)}kHz_0.2m"] = float(
            bubble_two_way_attenuation_db(0.2, freq_hz=f_hz, void_fraction=bv, depth_m=5.0)
        )

    ax2.axhspan(20.0, 45.0, color="#D55E00", alpha=0.09)
    ax2.axhline(20.0, color="#992200", linestyle="--", linewidth=0.9, alpha=0.75)
    ax2.text(
        0.585,
        21.2,
        "Severe dropout (>20 dB two-way)",
        ha="right",
        fontsize=7.2,
        color="#8B1E00",
    )

    ax2.set_xlim(0.0, 0.6)
    ax2.set_ylim(0.0, 45.0)
    ax2.set_xlabel("Swept-Down Bubble Layer Thickness (m)")
    ax2.set_ylabel("Two-Way Bubble Attenuation (dB)")
    ax2.set_title("(c) Bubble-Sweepdown Attenuation (z = 5 m)")
    ax2.grid(True, linestyle=":", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.93)

    fig.suptitle(
        "Sonar Platform Acoustic Budgets: Window Transmission, Self-Noise Floor, and Bubble Sweepdown",
        fontsize=11.0,
        fontweight="bold",
        y=0.97,
    )

    fig.savefig(out_file, dpi=250)
    plt.close(fig)

    return {
        "out_path": str(out_file),
        "grp_half_wave_khz": f_grp_hw,
        "steel_half_wave_khz": f_steel_hw,
        "attenuation_0.2m_db": att_summary,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_file = repo_root / "figures" / "fig16_acoustic_window_and_self_noise.png"
    summary = generate_figure(out_file)
    print(f"Generated {summary['out_path']}")
    print(f"  GRP half-wave:   {summary['grp_half_wave_khz']:.1f} kHz")
    print(f"  Steel half-wave: {summary['steel_half_wave_khz']:.1f} kHz")
    for k, v in summary["attenuation_0.2m_db"].items():
        print(f"  Two-way bubble attenuation {k}: {v:.2f} dB")


if __name__ == "__main__":
    main()
