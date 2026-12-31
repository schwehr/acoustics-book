#!/usr/bin/env python3
"""Chapter 8 computational demonstrations: Simrad EK60/EK80 broadband scattering and 4-beam Janus ADCP geometry.

Generates a publication-quality multi-panel figure in ``figures/``:
``fig08_ek60_sphere_and_adcp_janus.png``:
  (a) Broadband target-strength spectra TS(f) across 18--333 kHz comparing:
      - Exact Faran (1951) elastic-sphere scattering for a standard 38.1 mm tungsten-carbide
        (6% cobalt binder, WC-Co) calibration sphere (Foote 1990; Demer et al. 2015),
      - A gas-filled swimbladder pelagic fish (20 cm body length, Kirchhoff + resonance model),
      - Fluid-like Antarctic krill (Euphausia superba, 38 mm, orientation-averaged DWBA bent
        fluid cylinder model; Stanton & Chu 2000),
      with the six canonical EK60/EK80 discrete survey frequencies (18, 38, 70, 120, 200,
      333 kHz) highlighted to illustrate multifrequency dB-differencing (Delta MVBS).
  (b) Four-beam Janus ADCP 2D cross-section showing tilted opposing main lobes (+/- theta_b),
      vertical sidelobe seafloor arrival at equal slant range R = H, clean profiling window
      z <= H cos(theta_b), and near-boundary sidelobe-contaminated zone H(1 - cos theta_b).
  (c) Janus ADCP beam-angle trade-off across 15--35 deg comparing horizontal/error velocity
      noise amplification sigma_u/sigma_b = sigma_e/sigma_b = 1/(sqrt(2) sin theta_b) and
      vertical factor sigma_w/sigma_b = 1/(2 cos theta_b) against sidelobe blanking fraction
      100(1 - cos theta_b)%.

Uses only Python stdlib + numpy + scipy + matplotlib (fully offline).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon, Rectangle
import numpy as np
from scipy.special import j1, spherical_jn, spherical_yn


def _maybe_scalar(val: np.ndarray, inputs: tuple) -> float | np.ndarray:
    """Return a Python float if all inputs were scalars, else a NumPy array."""
    if all(np.isscalar(x) for x in inputs):
        return float(np.asarray(val).item())
    return np.asarray(val, dtype=float)


def ek60_sv_db(
    p_r_dbw: float | np.ndarray,
    range_m: float | np.ndarray,
    alpha_db_per_m: float | np.ndarray,
    p_tx_w: float,
    gain_db: float,
    freq_hz: float,
    sound_speed_ms: float,
    pulse_duration_s: float,
    psi_db: float,
    sa_corr_db: float = 0.0,
) -> float | np.ndarray:
    """Compute calibrated volume backscattering strength S_v (dB re 1 m^-1) via the Simrad EK60 equation.

    Implements the standard Simrad EK60 / MacLennan et al. (2002) / Demer et al. (2015) equation:

        S_v = P_r + 20 log10(R) + 2 alpha R
              - 10 log10( (p_tx * G_0^2 * lambda^2 * c * tau * psi) / (32 pi^2) )
              - 2 s_{a,corr}

    where G_0 = 10^(gain_db / 10), lambda = c / f, and psi = 10^(psi_db / 10) in sr.

    Parameters
    ----------
    p_r_dbw : float or ndarray
        Received electrical power at transducer terminals (dB re 1 W).
    range_m : float or ndarray
        Slant range R from transducer face (m); must be > 0.
    alpha_db_per_m : float or ndarray
        Seawater acoustic absorption coefficient alpha (dB m^-1).
    p_tx_w : float
        Transmitted electrical power p_tr (W); must be > 0.
    gain_db : float
        Calibrated on-axis transducer gain G (dB, such that G_0 = 10^(G/10)).
    freq_hz : float
        Acoustic carrier frequency f (Hz); must be > 0.
    sound_speed_ms : float
        Local seawater sound speed c (m s^-1); must be > 0.
    pulse_duration_s : float
        Nominal transmit pulse duration tau (s); must be > 0.
    psi_db : float
        Equivalent two-way beam angle 10 log10(psi) (dB re 1 sr).
    sa_corr_db : float, optional
        Simrad pulse-length integration correction s_{a,corr} (dB), defined by
        2 s_{a,corr} = 10 log10(tau_eff / tau). Default is 0.0 dB.

    Returns
    -------
    float or ndarray
        Volume backscattering strength S_v in dB re 1 m^-1.
    """
    r_arr = np.asarray(range_m, dtype=float)
    if np.any(r_arr <= 0):
        raise ValueError("range_m must be strictly positive")
    if p_tx_w <= 0 or freq_hz <= 0 or sound_speed_ms <= 0 or pulse_duration_s <= 0:
        raise ValueError("p_tx_w, freq_hz, sound_speed_ms, and pulse_duration_s must be positive")

    wavelength = sound_speed_ms / freq_hz
    g0_linear = 10.0 ** (gain_db / 10.0)
    psi_sr = 10.0 ** (psi_db / 10.0)

    const_linear = (
        p_tx_w
        * (g0_linear**2)
        * (wavelength**2)
        * sound_speed_ms
        * pulse_duration_s
        * psi_sr
        / (32.0 * np.pi**2)
    )
    sv = (
        np.asarray(p_r_dbw, dtype=float)
        + 20.0 * np.log10(r_arr)
        + 2.0 * np.asarray(alpha_db_per_m, dtype=float) * r_arr
        - 10.0 * np.log10(const_linear)
        - 2.0 * sa_corr_db
    )
    return _maybe_scalar(sv, (p_r_dbw, range_m, alpha_db_per_m))


def ek60_beam_comp_db(
    along_deg: float | np.ndarray,
    athwart_deg: float | np.ndarray,
    bw_along_deg: float = 7.0,
    bw_athwart_deg: float = 7.0,
) -> float | np.ndarray:
    """Compute Simrad split-beam two-way off-axis beam compensation 2B(theta) in dB.

    Uses the standard Simrad polynomial approximation (Demer et al. 2015, ICES CRR 326):
        2B = 6.0206 * (x^2 + y^2 - 0.18 * x^2 * y^2)
    where x = 2 * theta_along / bw_along and y = 2 * theta_athwart / bw_athwart.
    At the one-way -3 dB half-beamwidth (x = 1, y = 0), 2B = 6.0206 dB.
    """
    x = 2.0 * np.asarray(along_deg, dtype=float) / bw_along_deg
    y = 2.0 * np.asarray(athwart_deg, dtype=float) / bw_athwart_deg
    comp = 6.0206 * (x**2 + y**2 - 0.18 * (x**2) * (y**2))
    return _maybe_scalar(comp, (along_deg, athwart_deg))


def nasc_from_sa(s_a: float | np.ndarray) -> float | np.ndarray:
    """Convert area backscattering coefficient s_a (dimensionless, m^2 m^-2) to NASC s_A (m^2 nmi^-2).

    Implements MacLennan, Fernandes, & Dalen (2002):
        s_A = 4 * pi * (1852)^2 * s_a
    """
    nasc = 4.0 * np.pi * (1852.0**2) * np.asarray(s_a, dtype=float)
    return _maybe_scalar(nasc, (s_a,))


def wc_sphere_ts_model_demo(
    f_khz: float | np.ndarray,
    diameter_mm: float = 38.1,
    c_water: float = 1490.0,
    rho_water: float = 1026.8,
    c_long: float = 6853.0,
    c_shear: float = 4171.0,
    rho_sphere: float = 14900.0,
    n_max: int | None = None,
) -> float | np.ndarray:
    """Compute exact Faran (1951) elastic-sphere backscattering target strength TS(f) in dB re 1 m^2.

    Solves the exact spherical elastodynamic boundary-value problem (continuity of radial
    displacement and normal stress, zero tangential stress at r = a) for a solid elastic
    sphere immersed in an inviscid fluid. Default material properties correspond to the
    standard 38.1 mm tungsten-carbide with 6% cobalt binder (WC-Co) calibration sphere
    (Foote 1990; Demer et al. 2015), reproducing TS(38 kHz) = -42.4 dB and
    TS(120 kHz) = -39.5 dB at c = 1490 m s^-1.

    Parameters
    ----------
    f_khz : float or ndarray
        Acoustic frequency in kHz (must be > 0).
    diameter_mm : float
        Sphere diameter in mm (default 38.1 mm).
    c_water, rho_water : float
        Seawater sound speed (m s^-1) and density (kg m^-3).
    c_long, c_shear, rho_sphere : float
        Sphere longitudinal wave speed (m s^-1), shear wave speed (m s^-1), and density (kg m^-3).
    n_max : int or None
        Maximum partial-wave order. If None, chosen automatically as int(ceil(max(ka) + 15)).

    Returns
    -------
    float or ndarray
        Target strength TS(f) = 10 log10(|f_bs|^2) in dB re 1 m^2.
    """
    f_arr = np.atleast_1d(np.asarray(f_khz, dtype=float))
    if np.any(f_arr <= 0):
        raise ValueError("f_khz must be strictly positive")

    a = 0.5 * diameter_mm * 1e-3
    omega = 2.0 * np.pi * f_arr * 1e3
    x = omega * a / c_water   # ka in seawater
    x1 = omega * a / c_long   # k_L a in solid
    x2 = omega * a / c_shear  # k_S a in solid

    if n_max is None:
        n_max = int(np.ceil(np.max(x) + 15))

    f_inf = np.zeros_like(x, dtype=complex)
    rho_ratio = rho_water / rho_sphere

    for n in range(n_max + 1):
        jn_x = spherical_jn(n, x)
        djn_x = spherical_jn(n, x, derivative=True)
        yn_x = spherical_yn(n, x)
        dyn_x = spherical_yn(n, x, derivative=True)

        jn_x1 = spherical_jn(n, x1)
        a1 = x1 * spherical_jn(n, x1, derivative=True)
        jn_x2 = spherical_jn(n, x2)
        a2 = x2 * spherical_jn(n, x2, derivative=True)
        nn1 = n * (n + 1)

        # Exact elastodynamic boundary conditions at r = a:
        # sigma_rtheta = 0 gives B_n / A_n; n = 0 is purely compressional (no shear mode).
        if n == 0:
            num = a1
            den = (-0.5 * x2**2) * jn_x1 - 2.0 * a1
        else:
            b_over_a = -(a1 - jn_x1) / ((nn1 - 1.0 - 0.5 * x2**2) * jn_x2 - a2)
            num = a1 + nn1 * jn_x2 * b_over_a
            den = (nn1 - 0.5 * x2**2) * jn_x1 - 2.0 * a1 + nn1 * (a2 - jn_x2) * b_over_a

        phi_n = 0.5 * rho_ratio * (x2**2) * (num / den)
        tan_eta = (phi_n * jn_x + x * djn_x) / (phi_n * yn_x + x * dyn_x)
        s_n = tan_eta / (1.0 - 1j * tan_eta)
        f_inf += ((-1.0) ** n) * (2 * n + 1) * s_n

    f_bs_mag = (a / x) * np.abs(f_inf)
    ts_db = 20.0 * np.log10(np.maximum(f_bs_mag, 1e-12))
    return _maybe_scalar(ts_db, (f_khz,))


def fish_swimbladder_ts_model(
    f_khz: float | np.ndarray,
    fish_length_cm: float = 20.0,
    depth_m: float = 50.0,
    c_water: float = 1490.0,
) -> float | np.ndarray:
    """Estimate dorsal-aspect broadband TS(f) (dB re 1 m^2) for a swimbladder-bearing pelagic fish.

    Combines a damped gas-bladder monopole resonance at low frequency with a high-frequency
    Kirchhoff-ray geometric plateau (calibrated to Foote's gadoid baseline TS_38 = 20 log10(L_cm) - 67.5)
    and mild dorsal-tilt directivity roll-off across 18--333 kHz (Foote 1980; Clay & Horne 1994).
    """
    f_arr = np.atleast_1d(np.asarray(f_khz, dtype=float))
    a_sb = 0.045 * (fish_length_cm * 1e-2)
    p_amb = 101325.0 + 1026.8 * 9.81 * depth_m
    gamma_air = 1.4
    rho_water = 1026.8
    f_res_khz = (1.0 / (2.0 * np.pi * a_sb)) * np.sqrt(3.0 * gamma_air * p_amb / rho_water) * 1e-3
    damping_q = 4.0

    k = 2.0 * np.pi * f_arr * 1e3 / c_water
    ka = k * a_sb

    f_ratio = f_arr / f_res_khz
    sigma_res = (a_sb**2) / ((1.0 - (1.0 / f_ratio) ** 2) ** 2 + (1.0 / damping_q) ** 2)

    sigma_38_baseline = 10.0 ** ((20.0 * np.log10(fish_length_cm) - 67.5) / 10.0)
    tilt_rolloff = 1.0 / (1.0 + 0.018 * (f_arr / 38.0) ** 1.15)
    fresnel_mod = 1.0 + 0.10 * np.cos(2.0 * ka - 0.6) * np.exp(-0.08 * ka)
    sigma_geo = sigma_38_baseline * (tilt_rolloff / (1.0 / (1.0 + 0.018))) * fresnel_mod

    w_geo = (ka**4) / (1.0 + ka**4)
    sigma_bs = (1.0 - w_geo) * sigma_res + w_geo * sigma_geo
    ts_db = 10.0 * np.log10(np.maximum(sigma_bs, 1e-12))
    return _maybe_scalar(ts_db, (f_khz,))


def krill_dwba_ts_model(
    f_khz: float | np.ndarray,
    length_mm: float = 38.0,
    radius_mm: float = 2.6,
    g_density_ratio: float = 1.0357,
    h_speed_ratio: float = 1.0279,
    c_water: float = 1490.0,
    tilt_mean_deg: float = 11.0,
    tilt_std_deg: float = 15.0,
) -> float | np.ndarray:
    """Compute orientation-averaged DWBA TS(f) (dB re 1 m^2) for a fluid-like Antarctic krill.

    Implements the Distorted-Wave Born Approximation (DWBA) for a uniformly bent tapered
    fluid cylinder (Stanton, Chu, & Wiebe 1998; Stanton & Chu 2000) averaged over a Gaussian
    orientation distribution. Captures the steep Rayleigh f^4 rise across 18--120 kHz and
    geometric transition above 120 kHz responsible for positive Delta MVBS_(120-38).
    """
    f_arr = np.atleast_1d(np.asarray(f_khz, dtype=float))
    length_m = length_mm * 1e-3
    a_m = radius_mm * 1e-3

    gamma_kappa = (1.0 - g_density_ratio * (h_speed_ratio**2)) / (g_density_ratio * (h_speed_ratio**2))
    gamma_rho = (g_density_ratio - 1.0) / g_density_ratio
    contrast = gamma_kappa - gamma_rho

    n_seg = 64
    u_norm = np.linspace(-1.0, 1.0, n_seg)
    s_pos = 0.5 * length_m * u_norm
    ds = s_pos[1] - s_pos[0]
    a_seg = a_m * np.sqrt(np.maximum(1.0 - 0.85 * u_norm**2, 0.05))
    bend_z = (length_m**2 / (8.0 * 3.0 * length_m)) * (1.0 - u_norm**2)

    thetas_deg = np.linspace(tilt_mean_deg - 3.0 * tilt_std_deg, tilt_mean_deg + 3.0 * tilt_std_deg, 45)
    weights = np.exp(-0.5 * ((thetas_deg - tilt_mean_deg) / tilt_std_deg) ** 2)
    weights /= np.sum(weights)
    thetas_rad = np.deg2rad(thetas_deg)

    k1 = 2.0 * np.pi * f_arr * 1e3 / (c_water * h_speed_ratio)

    sigma_avg = np.zeros_like(f_arr, dtype=float)
    for theta, w in zip(thetas_rad, weights):
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        phase = 2.0 * k1[:, None] * (s_pos[None, :] * sin_t + bend_z[None, :] * cos_t)
        arg = 2.0 * k1[:, None] * a_seg[None, :] * np.maximum(np.abs(cos_t), 1e-4)
        j1_over_arg = np.where(arg < 1e-5, 0.5, j1(arg) / arg)
        integrand = (a_seg[None, :] ** 2) * (2.0 * j1_over_arg) * np.exp(1j * phase)
        f_bs = 0.25 * (k1**2) * contrast * np.sum(integrand, axis=1) * ds
        sigma_avg += w * (np.abs(f_bs) ** 2)

    ts_db = 10.0 * np.log10(np.maximum(sigma_avg, 1e-14))
    return _maybe_scalar(ts_db, (f_khz,))


def adcp_janus_matrix(beam_angle_deg: float = 20.0) -> np.ndarray:
    """Return the 4x4 Janus beam-to-instrument coordinate transform matrix T(theta_b).

    Maps beam radial velocities [b1, b2, b3, b4] (positive along beam away from transducer
    for opposing pairs 1/2 along +x/-x and 3/4 along +y/-y, all inclined at angle theta_b
    from the vertical axis) to [u, v, w, e], where e is the RDI-scaled error velocity whose
    homogeneous-flow standard deviation matches horizontal velocity noise sigma_u = sigma_v.
    """
    if not (0.0 < beam_angle_deg < 90.0):
        raise ValueError("beam_angle_deg must lie strictly between 0 and 90 degrees")
    th = np.deg2rad(beam_angle_deg)
    a = 1.0 / (2.0 * np.sin(th))
    b = 1.0 / (4.0 * np.cos(th))
    d = 1.0 / (2.0 * np.sqrt(2.0) * np.sin(th))
    return np.array(
        [
            [a, -a, 0.0, 0.0],
            [0.0, 0.0, a, -a],
            [b, b, b, b],
            [d, d, -d, -d],
        ],
        dtype=float,
    )


def adcp_janus_transform(
    v_beams: np.ndarray | list[float],
    beam_angle_deg: float = 20.0,
) -> np.ndarray:
    """Transform 4-beam Janus radial velocities [b1, b2, b3, b4] into instrument [u, v, w, e].

    Parameters
    ----------
    v_beams : array-like of shape (4,) or (4, N)
        Along-beam radial velocities (m s^-1).
    beam_angle_deg : float
        Janus beam inclination angle theta_b from vertical (deg; typically 20 or 30).

    Returns
    -------
    ndarray
        Instrument-frame velocities [u, v, w, e] in m s^-1 with same shape as v_beams.
    """
    arr = np.asarray(v_beams, dtype=float)
    if arr.shape[0] != 4:
        raise ValueError("v_beams must have length 4 along axis 0")
    t_mat = adcp_janus_matrix(beam_angle_deg)
    return t_mat @ arr


def adcp_sidelobe_blank_depth(
    depth_m: float | np.ndarray,
    beam_angle_deg: float = 20.0,
) -> float | np.ndarray:
    """Compute near-boundary sidelobe contamination thickness Delta z_SL = H * (1 - cos theta_b) (m).

    Parameters
    ----------
    depth_m : float or ndarray
        Distance H from transducer head to boundary (seafloor or sea surface) in m.
    beam_angle_deg : float
        Janus beam inclination angle theta_b from vertical in degrees.

    Returns
    -------
    float or ndarray
        Thickness of the sidelobe-contaminated near-boundary zone (m).
    """
    if not (0.0 < beam_angle_deg < 90.0):
        raise ValueError("beam_angle_deg must lie strictly between 0 and 90 degrees")
    d_arr = np.asarray(depth_m, dtype=float)
    if np.any(d_arr < 0):
        raise ValueError("depth_m must be non-negative")
    dz = d_arr * (1.0 - np.cos(np.deg2rad(beam_angle_deg)))
    return _maybe_scalar(dz, (depth_m,))


def generate_figure(out_path: str | Path) -> Path:
    """Generate the Chapter 8 figure (EK60/EK80 broadband TS + 4-beam Janus ADCP) at 240 dpi."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 9.3,
            "axes.titlesize": 10.3,
            "axes.labelsize": 9.2,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
        }
    )

    fig = plt.figure(figsize=(13.6, 6.4), dpi=240)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.12, 1.0],
        height_ratios=[0.95, 1.15],
        left=0.065,
        right=0.935,
        bottom=0.095,
        top=0.92,
        wspace=0.26,
        hspace=0.38,
    )
    ax1 = fig.add_subplot(gs[:, 0])
    ax_geo = fig.add_subplot(gs[0, 1])
    ax_tr = fig.add_subplot(gs[1, 1])

    # -------------------------------------------------------------------------
    # Panel (a): Broadband TS(f) across 18--333 kHz
    # -------------------------------------------------------------------------
    f_khz = np.geomspace(15.0, 360.0, 1200)
    ts_wc = wc_sphere_ts_model_demo(f_khz, diameter_mm=38.1)
    ts_fish = fish_swimbladder_ts_model(f_khz, fish_length_cm=20.0, depth_m=50.0)
    ts_krill = krill_dwba_ts_model(f_khz, length_mm=38.0, radius_mm=2.6)

    ek_freqs = np.array([18.0, 38.0, 70.0, 120.0, 200.0, 333.0])
    for fk in ek_freqs:
        ax1.axvline(fk, color="#cccccc", linestyle="--", linewidth=0.8, zorder=1)

    ax1.plot(
        f_khz,
        ts_wc,
        color="#1f77b4",
        linewidth=1.45,
        label="38.1 mm WC-Co sphere (exact Faran elastic)",
        zorder=3,
    )
    ax1.plot(
        f_khz,
        ts_fish,
        color="#d62728",
        linewidth=2.1,
        label="20 cm swimbladder fish (Kirchhoff + tilt)",
        zorder=4,
    )
    ax1.plot(
        f_khz,
        ts_krill,
        color="#2ca02c",
        linewidth=2.1,
        label="38 mm Antarctic krill (DWBA bent fluid cyl.)",
        zorder=4,
    )

    ts_fish_ek = fish_swimbladder_ts_model(ek_freqs, fish_length_cm=20.0, depth_m=50.0)
    ts_krill_ek = krill_dwba_ts_model(ek_freqs, length_mm=38.0, radius_mm=2.6)
    ax1.scatter(ek_freqs, ts_fish_ek, color="#d62728", s=28, zorder=5, edgecolors="white", linewidths=0.5)
    ax1.scatter(ek_freqs, ts_krill_ek, color="#2ca02c", s=28, zorder=5, edgecolors="white", linewidths=0.5)

    # Annotate Delta TS(120 - 38 kHz) for krill
    ts_k38 = float(krill_dwba_ts_model(38.0, length_mm=38.0, radius_mm=2.6))
    ts_k120 = float(krill_dwba_ts_model(120.0, length_mm=38.0, radius_mm=2.6))
    delta_k = ts_k120 - ts_k38
    ax1.annotate(
        "",
        xy=(120.0, ts_k120),
        xytext=(38.0, ts_k38),
        arrowprops=dict(arrowstyle="<->", color="#1b6e1b", lw=1.35, connectionstyle="arc3,rad=-0.18"),
        zorder=6,
    )
    ax1.text(
        70.0,
        0.5 * (ts_k38 + ts_k120) - 7.0,
        f"Krill Rayleigh rise\n$\\Delta TS_{{120-38}} = {delta_k:+.1f}$ dB",
        color="#1b6e1b",
        fontsize=8.3,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.28", fc="#f3fbf3", ec="#2ca02c", alpha=0.94),
    )

    # Locate exact deep WC-Co first shear-mode elastic resonance null in [80, 110] kHz
    mask_null = (f_khz >= 80.0) & (f_khz <= 110.0)
    idx_null = np.where(mask_null)[0][int(np.argmin(ts_wc[mask_null]))]
    f_null = float(f_khz[idx_null])
    ts_null = float(ts_wc[idx_null])
    ax1.annotate(
        f"WC-Co elastic null\n({f_null:.0f} kHz: avoid for cal.)",
        xy=(f_null, ts_null),
        xytext=(42.0, -57.5),
        fontsize=8.0,
        color="#1f4e78",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.24", fc="#f4f8fc", ec="#1f77b4", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.1, connectionstyle="arc3,rad=0.14"),
    )

    ax1.set_xscale("log")
    ax1.set_xlim(15.0, 360.0)
    ax1.set_ylim(-100.0, -29.0)
    ax1.set_xticks(ek_freqs)
    ax1.set_xticklabels([f"{int(f)}" for f in ek_freqs])
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xlabel("Acoustic frequency $f$ (kHz) — canonical EK60/EK80 channels")
    ax1.set_ylabel("Target strength $TS(f)$ (dB re 1 $\\mathrm{m^2}$)")
    ax1.set_title("(a) EK60/EK80 Broadband $TS(f)$ & Multifrequency Discrimination", pad=9, fontweight="bold")
    ax1.grid(True, which="major", axis="y", linestyle=":", alpha=0.55)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94)

    # -------------------------------------------------------------------------
    # Panel (b): 4-Beam Janus ADCP Geometry & Sidelobe Blanking Diagram
    # -------------------------------------------------------------------------
    ax_geo.set_xlim(-1.45, 1.45)
    ax_geo.set_ylim(-1.16, 0.16)
    ax_geo.set_xticks([])
    ax_geo.set_yticks([])
    ax_geo.set_facecolor("#eef6fc")

    th_vis = np.deg2rad(30.0)  # 30 deg illustrated for crisp visual clarity
    z_clean = -np.cos(th_vis)  # -0.866

    # Blanking distance near transducer head
    ax_geo.add_patch(Rectangle((-1.45, -0.09), 2.90, 0.09, fc="#e2e2e2", ec="none", alpha=0.7, zorder=1))
    ax_geo.text(-1.38, -0.045, "Blanking zone", ha="left", va="center", fontsize=7.5, color="#444444")

    # Sidelobe contaminated band above seafloor
    ax_geo.add_patch(
        Rectangle((-1.45, -1.0), 2.90, 1.0 - np.cos(th_vis), fc="#fdd9b5", ec="none", alpha=0.88, zorder=1)
    )
    ax_geo.axhline(z_clean, color="#d95f02", linestyle="-.", linewidth=1.0, zorder=3)
    # Seafloor
    ax_geo.add_patch(Rectangle((-1.45, -1.16), 2.90, 0.16, fc="#c7b093", ec="none", zorder=2))
    ax_geo.axhline(-1.0, color="#5a3e28", linewidth=2.0, zorder=4)

    # Draw opposing tilted beams 1 (+x) and 2 (-x) with range bins
    for sign, b_lbl in [(-1.0, "Beam 2 ($-x$)"), (1.0, "Beam 1 ($+x$)")]:
        x_end = sign * np.sin(th_vis)
        y_end = -np.cos(th_vis)
        dx = 0.075
        poly = Polygon(
            [(0.0, 0.0), (x_end - dx, y_end), (x_end + dx, y_end)],
            closed=True,
            fc="#3182bd",
            ec="#1f4e78",
            alpha=0.32,
            lw=0.9,
            zorder=3,
        )
        ax_geo.add_patch(poly)
        ax_geo.plot([0.0, x_end], [0.0, y_end], color="#1f4e78", lw=1.2, zorder=4)
        # Draw range-bin ticks along the beam
        for frac in np.linspace(0.22, 0.95, 5):
            bx = frac * x_end
            by = frac * y_end
            nx = -sign * np.cos(th_vis) * 0.045
            ny = -np.sin(th_vis) * 0.045
            ax_geo.plot([bx - nx, bx + nx], [by - ny, by + ny], color="#1f4e78", lw=0.8, alpha=0.85, zorder=4)
        ax_geo.text(
            sign * 0.68,
            -0.46,
            b_lbl,
            ha=("left" if sign > 0 else "right"),
            va="center",
            fontsize=8.0,
            color="#1f4e78",
            fontweight="bold",
        )

    # Arc of equal slant range R = H (where vertical sidelobe hits seafloor simultaneously!)
    phi_arc = np.linspace(-np.pi / 2 - th_vis - 0.14, -np.pi / 2 + th_vis + 0.14, 100)
    ax_geo.plot(np.cos(phi_arc), np.sin(phi_arc), color="#d95f02", linestyle="--", lw=1.3, zorder=5)
    # Vertical sidelobe path
    ax_geo.annotate(
        "",
        xy=(0.0, -1.0),
        xytext=(0.0, -0.02),
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.35, ls=":"),
        zorder=5,
    )
    ax_geo.text(
        0.0,
        -0.63,
        "Vertical sidelobe\n(range $R = H$)",
        ha="center",
        va="center",
        fontsize=7.3,
        color="#b34700",
        bbox=dict(boxstyle="round,pad=0.16", fc="#eef6fc", ec="none", alpha=0.88),
        zorder=6,
    )
    ax_geo.text(0.06, -0.34, "$\\theta_b$", ha="left", va="center", fontsize=8.4, color="#1f4e78", fontweight="bold")

    # ADCP transducer head
    ax_geo.scatter([0.0], [0.0], color="#111111", s=38, zorder=6)
    ax_geo.text(0.0, 0.055, "ADCP Head (4 Janus beams $\\pm x, \\pm y$)", ha="center", va="bottom", fontsize=8.1, fontweight="bold")

    # Labels for clean zone, sidelobe zone, and seafloor
    ax_geo.text(-1.38, -0.82, "Clean profiling\n($z \\leq H\\cos\\theta_b$)", ha="left", va="bottom", fontsize=7.4, color="#1f4e78")
    ax_geo.text(
        1.38,
        -0.933,
        "Sidelobe zone $\\Delta z_{\\mathrm{SL}} = H(1-\\cos\\theta_b)$",
        ha="right",
        va="center",
        fontsize=7.6,
        color="#8c2d04",
        fontweight="bold",
    )
    ax_geo.text(-1.38, -1.08, "Seafloor ($z = H$)", ha="left", va="center", fontsize=7.7, color="#3b2615", fontweight="bold")
    ax_geo.text(
        1.38,
        -1.08,
        "Equal-range arc $R = H$",
        ha="right",
        va="center",
        fontsize=7.4,
        color="#7a2f00",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.72),
    )
    ax_geo.set_title("(b) 4-Beam Janus ADCP Geometry & Sidelobe Blanking", pad=7, fontweight="bold")

    # -------------------------------------------------------------------------
    # Panel (c): Beam-Angle Noise vs. Sidelobe Trade-Off (15--35 deg)
    # -------------------------------------------------------------------------
    theta_deg = np.linspace(15.0, 35.0, 200)
    theta_rad = np.deg2rad(theta_deg)
    amp_horiz = 1.0 / (np.sqrt(2.0) * np.sin(theta_rad))
    amp_vert = 1.0 / (2.0 * np.cos(theta_rad))
    sl_pct = 100.0 * (1.0 - np.cos(theta_rad))

    color_u = "#1f77b4"
    color_w = "#6b4c9a"
    color_sl = "#d95f02"

    l1 = ax_tr.plot(
        theta_deg,
        amp_horiz,
        color=color_u,
        linewidth=2.2,
        label="Horiz. / error noise $\\sigma_u/\\sigma_b = \\sigma_e/\\sigma_b = (\\sqrt{2}\\sin\\theta_b)^{-1}$",
    )
    l2 = ax_tr.plot(
        theta_deg,
        amp_vert,
        color=color_w,
        linewidth=1.8,
        linestyle="--",
        label="Vertical noise $\\sigma_w/\\sigma_b = (2\\cos\\theta_b)^{-1}$",
    )
    ax_tr.set_xlim(15.0, 35.0)
    ax_tr.set_ylim(0.0, 3.15)
    ax_tr.set_xlabel("Janus beam inclination angle $\\theta_b$ (deg from vertical)")
    ax_tr.set_ylabel("Noise amplification ($\\sigma / \\sigma_b$)", color=color_u)
    ax_tr.tick_params(axis="y", labelcolor=color_u)
    ax_tr.grid(True, linestyle=":", alpha=0.55)

    ax_tr_r = ax_tr.twinx()
    l3 = ax_tr_r.plot(
        theta_deg,
        sl_pct,
        color=color_sl,
        linewidth=2.2,
        label="Sidelobe blanking $100(1 - \\cos\\theta_b)$ (% of $H$)",
    )
    ax_tr_r.set_ylim(0.0, 22.0)
    ax_tr_r.set_ylabel("Sidelobe blanking (% of $H$)", color=color_sl)
    ax_tr_r.tick_params(axis="y", labelcolor=color_sl)

    # Highlight standard 20 deg and 30 deg with non-overlapping callouts
    for ang, name, tx, ty, ha in [
        (20.0, "20° (Workhorse)", 15.6, 1.52, "left"),
        (30.0, "30° (Ocean Surv.)", 28.8, 0.90, "right"),
    ]:
        ax_tr.axvline(ang, color="#777777", linestyle=":", linewidth=1.0)
        val_u = 1.0 / (np.sqrt(2.0) * np.sin(np.deg2rad(ang)))
        val_sl = 100.0 * (1.0 - np.cos(np.deg2rad(ang)))
        ax_tr.scatter([ang], [val_u], color=color_u, s=34, zorder=6)
        ax_tr_r.scatter([ang], [val_sl], color=color_sl, s=34, zorder=6)
        ax_tr.annotate(
            f"{name}\n$u,e$: {val_u:.2f}$\\times$ | SL: {val_sl:.1f}%",
            xy=(ang, val_u),
            xytext=(tx, ty),
            fontsize=7.6,
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#999999", alpha=0.94),
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
        )

    lines = l1 + l2 + l3
    labels = [ln.get_label() for ln in lines]
    ax_tr.legend(lines, labels, loc="upper right", frameon=True, framealpha=0.93, fontsize=7.2)
    ax_tr.set_title("(c) Velocity Noise Amplification vs. Sidelobe Trade-Off", pad=7, fontweight="bold")

    fig.savefig(out_file, dpi=240)
    plt.close(fig)
    return out_file


if __name__ == "__main__":
    out = generate_figure(Path(__file__).resolve().parents[1] / "figures" / "fig08_ek60_sphere_and_adcp_janus.png")
    print(f"Saved {out}")
    for fk in [18.0, 38.0, 70.0, 120.0, 200.0, 333.0]:
        print(
            f"f={fk:5.1f} kHz | WC-Co 38.1mm TS={wc_sphere_ts_model_demo(fk):+6.2f} dB | "
            f"Fish TS={fish_swimbladder_ts_model(fk):+6.2f} dB | "
            f"Krill TS={krill_dwba_ts_model(fk):+6.2f} dB"
        )
    sv_ex = ek60_sv_db(
        p_r_dbw=-75.0,
        range_m=100.0,
        alpha_db_per_m=0.0098,
        p_tx_w=2000.0,
        gain_db=26.5,
        freq_hz=38_000.0,
        sound_speed_ms=1490.0,
        pulse_duration_s=1.024e-3,
        psi_db=-20.6,
        sa_corr_db=-0.6,
    )
    print(f"Worked EK60 S_v example (38 kHz, R=100 m): {sv_ex:.2f} dB re 1 m^-1")
    print(f"NASC for s_a=1e-4: {nasc_from_sa(1e-4):.2f} m^2 nmi^-2")
    t20 = adcp_janus_matrix(20.0)
    u_in = np.array([0.8, -0.3, 0.05, 0.0])
    beams = np.linalg.solve(t20, u_in)
    u_rec = adcp_janus_transform(beams, 20.0)
    print(f"ADCP Janus round-trip error: {np.max(np.abs(u_rec - u_in)):.2e}")
    print(f"Sidelobe blanking at H=100 m: 20 deg -> {adcp_sidelobe_blank_depth(100.0, 20.0):.2f} m, 30 deg -> {adcp_sidelobe_blank_depth(100.0, 30.0):.2f} m")
