#!/usr/bin/env python3
"""Chapter 11 computational demonstrations: Multichannel Seismic (MCS) physics & processing.

Implements core marine multichannel seismic modeling and signal-processing primitives:
  - Rayleigh-Willis airgun bubble oscillation period (ideal and empirical marine airgun),
  - Sea-surface source/receiver ghost transfer functions and dual-sensor deghosting gain,
  - Common Midpoint (CMP) nominal fold calculation,
  - Root-Mean-Square (RMS) velocity forward mapping and Dix (1955) interval-velocity inversion,
  - Synthetic multi-layer CMP gather with water-bottom multiple and band-limited noise,
  - Neidell & Taner (1971) semblance velocity spectrum computation,
  - Normal Moveout (NMO) correction with quantitative stretch mute and stacking SNR gain,
  - Shuey (1985) three-term linearized Amplitude Variation with Offset (AVO) reflectivity,
  - 2-D zero-offset point-diffractor synthesis and post-stack Kirchhoff time migration.

Generates one publication-quality four-panel figure in ``figures/``:
``fig11_mcs_cmp_nmo_stack.png`` (240 dpi).

Uses only Python stdlib + numpy + scipy + matplotlib (fully offline).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

RHO_WATER_DEFAULT = 1025.0  # Seawater density (kg/m^3)
G_GRAV_DEFAULT = 9.80665  # Standard gravitational acceleration (m/s^2)
P_ATM_DEFAULT = 101325.0  # Standard atmospheric pressure (Pa)
C_WATER_DEFAULT = 1500.0  # Nominal seawater sound speed (m/s)
PSI_TO_PA = 6894.757293168  # Exact conversion from psi to Pa
CUIN_TO_M3 = 1.6387064e-5  # Exact conversion from cubic inches to m^3

# Dimensionless Rayleigh-Willis prefactors: T_b = C_rw * sqrt(rho) * P_a^(-5/6) * (p0 * V)^(1/3)
# Ideal vacuum-cavity collapse with E = p0*V: 1.8294 * (3 / (4*pi))^(1/3) = 1.1349
C_RW_IDEAL = 1.82936 * (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0)
# Empirical marine airgun calibration (matches f_b = 506 * (1 + d/10)^(5/6) / (P_psi * V_in3)^(1/3))
C_RW_AIRGUN = 1.8915


def _maybe_scalar(val: np.ndarray, inputs: tuple[Any, ...]) -> float | np.ndarray:
    """Return a Python float if all inputs were scalars, else a float ndarray."""
    if all(np.isscalar(x) for x in inputs):
        return float(np.asarray(val).item())
    return np.asarray(val, dtype=float)


def rayleigh_willis_period(
    pressure_pa: float | np.ndarray,
    volume_m3: float | np.ndarray,
    depth_m: float | np.ndarray,
    *,
    rho: float = RHO_WATER_DEFAULT,
    g: float = G_GRAV_DEFAULT,
    p_atm: float = P_ATM_DEFAULT,
    c_rw: float = C_RW_AIRGUN,
) -> float | np.ndarray:
    """Compute airgun bubble oscillation period T_b (s) via the Rayleigh-Willis relation.

    Formula:
        T_b = c_rw * sqrt(rho) * P_a^(-5/6) * (p_0 * V)^(1/3)
    where P_a = p_atm + rho * g * depth_m is ambient hydrostatic pressure (Pa).

    Parameters
    ----------
    pressure_pa : float or ndarray
        Airgun chamber firing pressure p_0 in Pa (e.g., 2000 psi = 13.79 MPa).
    volume_m3 : float or ndarray
        Airgun chamber volume V in m^3.
    depth_m : float or ndarray
        Gun tow depth d_s below the sea surface in m (must be >= 0).
    rho : float, optional
        Seawater density in kg/m^3 (default 1025.0).
    g : float, optional
        Gravitational acceleration in m/s^2 (default 9.80665).
    p_atm : float, optional
        Surface atmospheric pressure in Pa (default 101325.0).
    c_rw : float, optional
        Dimensionless Rayleigh-Willis prefactor (default C_RW_AIRGUN = 1.8915 for
        conventional marine airguns; use C_RW_IDEAL = 1.1349 for ideal E = p_0 * V).

    Returns
    -------
    float or ndarray
        Fundamental bubble oscillation period T_b in seconds.
    """
    p0 = np.asarray(pressure_pa, dtype=float)
    vol = np.asarray(volume_m3, dtype=float)
    d = np.asarray(depth_m, dtype=float)
    if np.any(p0 <= 0.0) or np.any(vol <= 0.0):
        raise ValueError("Firing pressure and chamber volume must be strictly positive.")
    if np.any(d < 0.0):
        raise ValueError("Gun depth must be non-negative.")
    if rho <= 0.0 or c_rw <= 0.0:
        raise ValueError("Density rho and prefactor c_rw must be strictly positive.")

    p_amb = p_atm + rho * g * d
    t_b = c_rw * np.sqrt(rho) * (p_amb ** (-5.0 / 6.0)) * ((p0 * vol) ** (1.0 / 3.0))
    return _maybe_scalar(t_b, (pressure_pa, volume_m3, depth_m))


def ghost_notch_frequencies(
    depth_m: float,
    *,
    c_water: float = C_WATER_DEFAULT,
    theta_deg: float = 0.0,
    n_modes: int = 4,
) -> np.ndarray:
    """Return sea-surface ghost notch frequencies f_n = n * c / (2 * d * cos(theta)) in Hz."""
    if depth_m <= 0.0 or c_water <= 0.0:
        raise ValueError("Depth and sound speed must be strictly positive.")
    cos_th = float(np.cos(np.deg2rad(theta_deg)))
    if cos_th <= 0.0:
        raise ValueError("Emergence angle theta_deg must be strictly less than 90 deg.")
    modes = np.arange(1, n_modes + 1, dtype=float)
    return modes * c_water / (2.0 * depth_m * cos_th)


def ghost_amplitude_response(
    freq_hz: float | np.ndarray,
    depth_m: float,
    *,
    c_water: float = C_WATER_DEFAULT,
    theta_deg: float = 0.0,
    r_surf: float = -1.0,
) -> float | np.ndarray:
    """Compute pressure-sensor sea-surface ghost amplitude spectrum |1 + r_surf * exp(-i*w*tau)|.

    For an ideal free surface (r_surf = -1) at vertical incidence (theta = 0):
        |G(f)| = 2 * |sin(2 * pi * f * depth_m / c_water)|.
    """
    if depth_m <= 0.0 or c_water <= 0.0:
        raise ValueError("Depth and sound speed must be strictly positive.")
    f = np.asarray(freq_hz, dtype=float)
    cos_th = float(np.cos(np.deg2rad(theta_deg)))
    tau = 2.0 * depth_m * cos_th / c_water
    g_complex = 1.0 + r_surf * np.exp(-1j * 2.0 * np.pi * f * tau)
    return _maybe_scalar(np.abs(g_complex), (freq_hz,))


def cmp_fold(n_channels: int, dx_rec_m: float, dx_shot_m: float) -> float:
    """Compute nominal 2-D Common Midpoint (CMP) fold: Fold = N_ch * dx_rec / (2 * dx_shot)."""
    if n_channels <= 0 or dx_rec_m <= 0.0 or dx_shot_m <= 0.0:
        raise ValueError("Channel count, receiver spacing, and shot spacing must be positive.")
    return float(n_channels) * float(dx_rec_m) / (2.0 * float(dx_shot_m))


def rms_velocity_from_intervals(
    v_int: np.ndarray,
    dt_twt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cumulative two-way zero-offset times t0_k and RMS velocities v_rms_k.

    Parameters
    ----------
    v_int : ndarray
        Layer interval velocities (m/s), shape (K,).
    dt_twt : ndarray
        Layer two-way vertical travel times (s), shape (K,).

    Returns
    -------
    t0 : ndarray
        Cumulative two-way zero-offset travel times to base of each layer (s).
    v_rms : ndarray
        RMS velocity down to the base of each layer (m/s).
    """
    v_arr = np.asarray(v_int, dtype=float)
    dt_arr = np.asarray(dt_twt, dtype=float)
    if v_arr.shape != dt_arr.shape or v_arr.ndim != 1 or len(v_arr) == 0:
        raise ValueError("v_int and dt_twt must be non-empty 1-D arrays of identical shape.")
    if np.any(v_arr <= 0.0) or np.any(dt_arr <= 0.0):
        raise ValueError("Interval velocities and layer travel times must be strictly positive.")

    t0 = np.cumsum(dt_arr)
    v_rms = np.sqrt(np.cumsum((v_arr**2) * dt_arr) / t0)
    return t0, v_rms


def dix_interval_velocity(
    t0_top: float,
    v_rms_top: float,
    t0_bot: float,
    v_rms_bot: float,
) -> float:
    """Invert interval velocity between two reflectors using the Dix (1955) equation.

    Formula:
        v_int = sqrt((v_rms_bot^2 * t0_bot - v_rms_top^2 * t0_top) / (t0_bot - t0_top))
    """
    if t0_bot <= t0_top or t0_top < 0.0:
        raise ValueError("Require 0 <= t0_top < t0_bot.")
    if v_rms_top <= 0.0 or v_rms_bot <= 0.0:
        raise ValueError("RMS velocities must be strictly positive.")
    num = (v_rms_bot**2) * t0_bot - (v_rms_top**2) * t0_top
    if num <= 0.0:
        raise ValueError("Non-physical Dix numerator <= 0 (RMS velocity drops too steeply).")
    return float(np.sqrt(num / (t0_bot - t0_top)))


def ricker_wavelet(t_s: np.ndarray, f_peak_hz: float) -> np.ndarray:
    """Zero-phase Ricker (Mexican-hat) seismic wavelet with peak frequency f_peak_hz."""
    if f_peak_hz <= 0.0:
        raise ValueError("Ricker peak frequency must be strictly positive.")
    u = np.pi * f_peak_hz * np.asarray(t_s, dtype=float)
    return (1.0 - 2.0 * u**2) * np.exp(-(u**2))


def shuey_avo_reflectivity(
    theta_deg: float | np.ndarray,
    vp1: float,
    vs1: float,
    rho1: float,
    vp2: float,
    vs2: float,
    rho2: float,
) -> dict[str, Any]:
    """Compute Shuey (1985) three-term linearized P-wave reflectivity R_PP(theta).

    Formula:
        R_PP(theta) = A + B * sin^2(theta) + C * (tan^2(theta) - sin^2(theta))
    where:
        A = 0.5 * (dVp/Vp + dRho/Rho)   [intercept, normal-incidence reflectivity]
        B = 0.5 * dVp/Vp - 2 * (Vs/Vp)^2 * (dRho/Rho + 2 * dVs/Vs)   [AVO gradient]
        C = 0.5 * dVp/Vp   [curvature / far-offset term]
    """
    th = np.deg2rad(np.asarray(theta_deg, dtype=float))
    vp = 0.5 * (vp1 + vp2)
    vs = 0.5 * (vs1 + vs2)
    rho = 0.5 * (rho1 + rho2)
    dvp = vp2 - vp1
    dvs = vs2 - vs1
    drho = rho2 - rho1

    a_int = 0.5 * (dvp / vp + drho / rho)
    b_grad = 0.5 * (dvp / vp) - 2.0 * ((vs / vp) ** 2) * (drho / rho + 2.0 * dvs / vs)
    c_curv = 0.5 * (dvp / vp)
    sin2 = np.sin(th) ** 2
    tan2 = np.tan(th) ** 2
    r_2term = a_int + b_grad * sin2
    r_3term = r_2term + c_curv * (tan2 - sin2)
    return {
        "intercept_A": float(a_int),
        "gradient_B": float(b_grad),
        "curvature_C": float(c_curv),
        "r_pp_2term": _maybe_scalar(r_2term, (theta_deg,)),
        "r_pp_3term": _maybe_scalar(r_3term, (theta_deg,)),
    }


def synthesize_cmp_gather(
    *,
    offsets_m: np.ndarray | None = None,
    dt_s: float = 0.002,
    t_max_s: float = 2.4,
    f_peak_hz: float = 28.0,
    noise_std: float = 0.11,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a synthetic 48-fold marine CMP gather with 3 primaries + water-bottom multiple.

    Geological model:
      Layer 1 (Water column):     z = 600 m, v_int = 1500 m/s, dt = 0.800 s, R = +0.30
      Layer 2 (Marine mudstone): dz = 550 m, v_int = 2100 m/s, dt = 0.524 s, R = +0.26
      Layer 3 (Sandstone/crust): dz = 750 m, v_int = 3200 m/s, dt = 0.469 s, R = +0.32
      Plus first-order sea-surface water-bottom multiple at t0 = 1.600 s, v_rms = 1500 m/s,
      R_mult = -0.22 (inverted polarity from sea-surface reflection).
    """
    if offsets_m is None:
        offsets_m = np.linspace(100.0, 2450.0, 48)
    offsets = np.asarray(offsets_m, dtype=float)
    t_s = np.arange(0.0, t_max_s + 0.5 * dt_s, dt_s)

    dz_m = np.array([600.0, 550.0, 750.0])
    v_int = np.array([1500.0, 2100.0, 3200.0])
    dt_twt = 2.0 * dz_m / v_int
    t0_prim, v_rms_prim = rms_velocity_from_intervals(v_int, dt_twt)
    amps_prim = np.array([0.30, 0.26, 0.32])

    # First-order water-bottom multiple (t0 = 2 * t0_1, v = v_water, negative polarity)
    t0_mult = 2.0 * t0_prim[0]
    v_mult = v_int[0]
    amp_mult = -0.22

    clean = np.zeros((len(t_s), len(offsets)), dtype=float)
    for k in range(len(t0_prim)):
        t_hyp = np.sqrt(t0_prim[k] ** 2 + (offsets / v_rms_prim[k]) ** 2)
        for j, t_arr in enumerate(t_hyp):
            clean[:, j] += amps_prim[k] * ricker_wavelet(t_s - t_arr, f_peak_hz)

    t_hyp_m = np.sqrt(t0_mult**2 + (offsets / v_mult) ** 2)
    for j, t_arr in enumerate(t_hyp_m):
        clean[:, j] += amp_mult * ricker_wavelet(t_s - t_arr, f_peak_hz)

    # Zero-offset noiseless primary reflectivity trace for comparison
    true_zero_offset = np.zeros_like(t_s)
    for k in range(len(t0_prim)):
        true_zero_offset += amps_prim[k] * ricker_wavelet(t_s - t0_prim[k], f_peak_hz)

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_std, size=clean.shape)
    noisy = clean + noise

    return {
        "t_s": t_s,
        "dt_s": dt_s,
        "offsets_m": offsets,
        "dz_m": dz_m,
        "v_int_true": v_int,
        "t0_prim": t0_prim,
        "v_rms_true": v_rms_prim,
        "amps_prim": amps_prim,
        "t0_mult": float(t0_mult),
        "v_mult": float(v_mult),
        "clean_gather": clean,
        "noise_gather": noise,
        "noisy_gather": noisy,
        "true_zero_offset": true_zero_offset,
    }


def compute_semblance(
    gather: np.ndarray,
    t_s: np.ndarray,
    offsets_m: np.ndarray,
    v_scan: np.ndarray,
    *,
    half_win_samples: int = 8,
) -> np.ndarray:
    """Compute Neidell & Taner (1971) multichannel semblance spectrum S(t_0, v).

    Formula:
        S(t_0, v) = [ sum_{tau in W} (sum_{j=1}^M u_j(t(tau, x_j, v)))^2 ]
                    / [ M * sum_{tau in W} sum_{j=1}^M u_j(t(tau, x_j, v))^2 ]
    Bounded strictly in [0, 1].
    """
    n_t, n_x = gather.shape
    dt = float(t_s[1] - t_s[0])
    t0_max = float(t_s[-1])
    semb = np.zeros((n_t, len(v_scan)), dtype=float)
    win = np.ones(2 * half_win_samples + 1, dtype=float)

    t0_col = t_s[:, None]
    x_row = offsets_m[None, :]
    x_idx = np.arange(n_x)[None, :]

    for iv, vel in enumerate(v_scan):
        t_nmo = np.sqrt(t0_col**2 + (x_row / vel) ** 2)
        f_idx = t_nmo / dt
        valid = (t_nmo <= t0_max) & (f_idx < n_t - 1)
        idx0 = np.clip(np.floor(f_idx).astype(int), 0, n_t - 2)
        frac = np.clip(f_idx - idx0, 0.0, 1.0)
        vals = (1.0 - frac) * gather[idx0, x_idx] + frac * gather[idx0 + 1, x_idx]
        vals = np.where(valid, vals, 0.0)

        m_eff = np.maximum(np.sum(valid, axis=1), 1)
        num_inst = np.sum(vals, axis=1) ** 2
        den_inst = m_eff * np.sum(vals**2, axis=1)

        num_sm = np.convolve(num_inst, win, mode="same")
        den_sm = np.convolve(den_inst, win, mode="same")
        semb[:, iv] = np.where(den_sm > 1e-12, num_sm / den_sm, 0.0)

    return np.clip(semb, 0.0, 1.0)


def apply_nmo_with_mute(
    gather: np.ndarray,
    t_s: np.ndarray,
    offsets_m: np.ndarray,
    t0_knots: np.ndarray,
    v_rms_knots: np.ndarray,
    *,
    max_stretch: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Normal Moveout (NMO) correction and fractional stretch mute.

    Fractional NMO stretch is defined as:
        stretch(t_0, x) = (t(x) - t_0) / t_0 = sqrt(1 + (x / (v_rms * t_0))^2) - 1
    Samples exceeding ``max_stretch`` are muted to zero to prevent far-offset low-frequency
    wavelet distortion.

    Returns
    -------
    nmo_gather : ndarray
        NMO-corrected and stretch-muted gather, shape (n_t, n_x).
    live_mask : ndarray of bool
        True where sample is in-bounds and passes the stretch mute.
    """
    n_t, n_x = gather.shape
    dt = float(t_s[1] - t_s[0])
    v_t0 = np.interp(t_s, t0_knots, v_rms_knots)

    t0_col = t_s[:, None]
    v_col = v_t0[:, None]
    x_row = offsets_m[None, :]
    x_idx = np.arange(n_x)[None, :]

    t_nmo = np.sqrt(t0_col**2 + (x_row / v_col) ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        stretch = np.where(t0_col > 1e-6, (t_nmo - t0_col) / t0_col, np.inf)

    f_idx = t_nmo / dt
    live_mask = (f_idx < n_t - 1) & (stretch <= max_stretch)
    idx0 = np.clip(np.floor(f_idx).astype(int), 0, n_t - 2)
    frac = np.clip(f_idx - idx0, 0.0, 1.0)
    interp_vals = (1.0 - frac) * gather[idx0, x_idx] + frac * gather[idx0 + 1, x_idx]
    nmo_gather = np.where(live_mask, interp_vals, 0.0)
    return nmo_gather, live_mask


def stack_cmp_gather(nmo_gather: np.ndarray, live_mask: np.ndarray) -> np.ndarray:
    """Fold-normalized horizontal stack across live traces in an NMO-corrected CMP gather."""
    fold_t = np.sum(live_mask, axis=1)
    summed = np.sum(nmo_gather, axis=1)
    return np.where(fold_t > 0, summed / np.maximum(fold_t, 1), 0.0)


def synthesize_diffractor_section(
    *,
    x_m: np.ndarray | None = None,
    t_s: np.ndarray | None = None,
    v_mig: float = 2000.0,
    x_diff: float = 0.0,
    t0_diff: float = 0.80,
    t0_flat: float = 1.25,
    f_peak_hz: float = 28.0,
) -> np.ndarray:
    """Synthesize a 2-D zero-offset seismic section with a point diffractor and flat horizon.

    Zero-offset diffraction travel time:
        t(x) = sqrt(t_0^2 + 4 * (x - x_diff)^2 / v_mig^2)
    with geometrical amplitude decay proportional to t_0 / t(x).
    """
    if x_m is None:
        x_m = np.linspace(-1000.0, 1000.0, 101)
    if t_s is None:
        t_s = np.arange(0.0, 1.602, 0.004)
    sec = np.zeros((len(t_s), len(x_m)), dtype=float)
    t_hyp = np.sqrt(t0_diff**2 + 4.0 * ((x_m - x_diff) ** 2) / (v_mig**2))
    for j, t_arr in enumerate(t_hyp):
        obliquity = t0_diff / t_arr
        sec[:, j] += obliquity * ricker_wavelet(t_s - t_arr, f_peak_hz)
        sec[:, j] += 0.65 * ricker_wavelet(t_s - t0_flat, f_peak_hz)
    return sec


def kirchhoff_poststack_migration(
    section: np.ndarray,
    x_m: np.ndarray,
    t_s: np.ndarray,
    v_mig: float,
    *,
    aperture_m: float = 900.0,
) -> np.ndarray:
    """Perform 2-D constant-velocity post-stack Kirchhoff diffraction-summation migration.

    Applies a half-derivative phase filter (45-deg phase shift * sqrt(omega) for 2-D
    Kirchhoff amplitude fidelity) followed by obliquity-weighted summation along
    zero-offset diffraction hyperbolas:
        t(x) = sqrt(t_0^2 + 4 * (x - x_0)^2 / v_mig^2).
    """
    n_t, n_x = section.shape
    dt = float(t_s[1] - t_s[0])

    # 2-D Kirchhoff causal rho-filter: sqrt(-i * omega) restores zero-phase Ricker at focus
    freqs = np.fft.rfftfreq(n_t, d=dt)
    omega = 2.0 * np.pi * freqs
    rho_filt = np.sqrt(omega) * np.exp(-1j * np.pi / 4.0)
    rho_filt /= max(float(np.max(np.abs(rho_filt))), 1e-12)
    filtered = np.fft.irfft(np.fft.rfft(section, axis=0) * rho_filt[:, None], n=n_t, axis=0)

    migrated = np.zeros_like(section)
    t0_col = t_s[:, None]
    for ix in range(n_x):
        dx = x_m - x_m[ix]
        ap_idx = np.where(np.abs(dx) <= aperture_m)[0]
        dx_ap = dx[ap_idx][None, :]
        t_hyp = np.sqrt(t0_col**2 + 4.0 * (dx_ap**2) / (v_mig**2))
        f_idx = t_hyp / dt
        valid = (f_idx < n_t - 1) & (t_hyp > 1e-6)
        idx0 = np.clip(np.floor(f_idx).astype(int), 0, n_t - 2)
        frac = np.clip(f_idx - idx0, 0.0, 1.0)

        col_idx = ap_idx[None, :]
        vals = (1.0 - frac) * filtered[idx0, col_idx] + frac * filtered[idx0 + 1, col_idx]
        obliquity = np.where(valid, t0_col / np.maximum(t_hyp, 1e-6), 0.0)
        # Smooth cosine taper near aperture edge to suppress truncation smiles
        edge_taper = np.cos(0.5 * np.pi * np.abs(dx[ap_idx]) / max(aperture_m, 1.0)) ** 0.5
        migrated[:, ix] = np.sum(vals * obliquity * edge_taper[None, :], axis=1) / max(
            len(ap_idx), 1
        )

    peak = float(np.max(np.abs(migrated)))
    if peak > 0.0:
        migrated /= peak
    return migrated


def run_diagnostics() -> dict[str, Any]:
    """Compute all Chapter 11 physics metrics and verify key invariants."""
    # 1. Rayleigh-Willis bubble periods for a 4-gun tuned string at 2000 psi, 6 m depth
    p_fire = 2000.0 * PSI_TO_PA
    vols_cuin = np.array([40.0, 100.0, 250.0, 500.0])
    tb_ms = 1e3 * rayleigh_willis_period(p_fire, vols_cuin * CUIN_TO_M3, 6.0)

    # 2. Ghost notches
    notches_src = ghost_notch_frequencies(6.0, c_water=1500.0)
    notches_rec = ghost_notch_frequencies(7.5, c_water=1500.0)

    # 3. CMP fold example (Langseth-class 468-ch, 12.5 m group, 50 m shot -> 58.5; 25 m -> 117)
    fold_25 = cmp_fold(468, 12.5, 25.0)

    # 4. Synthetic CMP gather, semblance, Dix inversion, NMO + stack SNR gain
    syn = synthesize_cmp_gather()
    v_scan = np.linspace(1300.0, 3000.0, 171)
    semb = compute_semblance(syn["noisy_gather"], syn["t_s"], syn["offsets_m"], v_scan)

    # Automatic semblance peak picks within +-60 ms of true reflector times (v >= 1450)
    picked_v_rms = []
    for k, t0_k in enumerate(syn["t0_prim"]):
        t_mask = np.abs(syn["t_s"] - t0_k) <= 0.04
        v_min = 1400.0 if k == 0 else 1600.0
        v_mask = v_scan >= v_min
        sub = semb[np.ix_(t_mask, v_mask)]
        _, iv_local = np.unravel_index(int(np.argmax(sub)), sub.shape)
        picked_v_rms.append(float(v_scan[v_mask][iv_local]))
    picked_v_rms_arr = np.array(picked_v_rms)

    # Dix interval velocity recovery
    v_int_dix = [picked_v_rms_arr[0]]
    for k in range(1, len(picked_v_rms_arr)):
        v_int_dix.append(
            dix_interval_velocity(
                float(syn["t0_prim"][k - 1]),
                float(picked_v_rms_arr[k - 1]),
                float(syn["t0_prim"][k]),
                float(picked_v_rms_arr[k]),
            )
        )
    v_int_dix_arr = np.array(v_int_dix)

    # NMO + stretch mute + stack on noisy gather and on pure noise to measure exact SNR gain
    nmo_sig, mask = apply_nmo_with_mute(
        syn["noisy_gather"], syn["t_s"], syn["offsets_m"], syn["t0_prim"], picked_v_rms_arr
    )
    nmo_noise, _ = apply_nmo_with_mute(
        syn["noise_gather"], syn["t_s"], syn["offsets_m"], syn["t0_prim"], picked_v_rms_arr
    )
    stack_sig = stack_cmp_gather(nmo_sig, mask)
    stack_noise = stack_cmp_gather(nmo_noise, mask)

    # Evaluate SNR gain on deep reflector #3 (t0 = 1.792 s, full 48-fold unmuted!)
    t_win = np.abs(syn["t_s"] - syn["t0_prim"][2]) <= 0.04
    fold_r3 = int(np.median(np.sum(mask[t_win, :], axis=1)))
    noise_win = (syn["t_s"] >= 2.0) & (syn["t_s"] <= 2.35)
    rms_noise_single = float(np.std(syn["noise_gather"][noise_win, :]))
    rms_noise_stack = float(np.std(stack_noise[noise_win]))
    snr_gain_ratio = rms_noise_single / max(rms_noise_stack, 1e-12)
    snr_gain_db = 20.0 * np.log10(snr_gain_ratio)

    # 5. Post-stack Kirchhoff migration collapse
    x_mig = np.linspace(-1000.0, 1000.0, 101)
    t_mig = np.arange(0.0, 1.602, 0.004)
    sec_unmig = synthesize_diffractor_section(x_m=x_mig, t_s=t_mig, v_mig=2000.0)
    sec_mig = kirchhoff_poststack_migration(sec_unmig, x_mig, t_mig, v_mig=2000.0)

    # Energy concentration around diffractor apex (|x| <= 60 m, |t - 0.80| <= 0.05 s)
    t_band = np.abs(t_mig - 0.80) <= 0.05
    x_apex = np.abs(x_mig) <= 60.0
    e_unmig_frac = float(
        np.sum(sec_unmig[np.ix_(t_band, x_apex)] ** 2)
        / np.sum(sec_unmig[t_band, :] ** 2)
    )
    e_mig_frac = float(
        np.sum(sec_mig[np.ix_(t_band, x_apex)] ** 2)
        / np.sum(sec_mig[t_band, :] ** 2)
    )

    return {
        "tb_ms": tb_ms,
        "vols_cuin": vols_cuin,
        "notches_src_hz": notches_src,
        "notches_rec_hz": notches_rec,
        "fold_25": fold_25,
        "syn": syn,
        "v_scan": v_scan,
        "semblance": semb,
        "picked_v_rms": picked_v_rms_arr,
        "v_int_dix": v_int_dix_arr,
        "nmo_sig": nmo_sig,
        "live_mask": mask,
        "stack_sig": stack_sig,
        "fold_r3": fold_r3,
        "snr_gain_ratio": snr_gain_ratio,
        "snr_gain_db": snr_gain_db,
        "x_mig": x_mig,
        "t_mig": t_mig,
        "sec_unmig": sec_unmig,
        "sec_mig": sec_mig,
        "e_unmig_frac": e_unmig_frac,
        "e_mig_frac": e_mig_frac,
    }


def generate_figure(out_path: Path | str) -> dict[str, Any]:
    """Generate the 4-panel Chapter 11 MCS physics and processing figure at 240 dpi."""
    diag = run_diagnostics()
    syn = diag["syn"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
        }
    )

    fig = plt.figure(figsize=(14.4, 10.6), dpi=240, facecolor="white")
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.31)

    # ------------------------------------------------------------------
    # Panel (a): Source + Receiver Ghost Spectrum & Broadband Deghosting
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(outer[0, 0])
    freqs = np.linspace(1.0, 220.0, 1200)
    g_src = ghost_amplitude_response(freqs, depth_m=6.0) / 2.0
    g_rec_conv = ghost_amplitude_response(freqs, depth_m=7.5) / 2.0
    g_conv_total = np.maximum(g_src * g_rec_conv, 1e-4)
    # Dual-sensor broadband streamer eliminates receiver ghost (only source ghost remains)
    g_dual_total = np.maximum(g_src, 1e-4)

    db_conv = 20.0 * np.log10(g_conv_total)
    db_dual = 20.0 * np.log10(g_dual_total)

    ax_a.plot(
        freqs,
        db_conv,
        color="#c0392b",
        lw=1.7,
        label=r"Conventional ($d_s=6\,\mathrm{m},\;d_r=7.5\,\mathrm{m}$)",
    )
    ax_a.plot(
        freqs,
        db_dual,
        color="#1f618d",
        lw=2.0,
        label=r"Dual-sensor deghosted ($d_s=6\,\mathrm{m}$, rx ghost removed)",
    )
    ax_a.fill_between(
        freqs,
        db_conv,
        db_dual,
        where=(freqs <= 25.0),
        color="#2e86c1",
        alpha=0.18,
        label="Low-freq broadband boost (<25 Hz)",
    )
    ax_a.axvline(100.0, color="#c0392b", ls=":", lw=1.1, alpha=0.85)
    ax_a.axvline(125.0, color="#1f618d", ls="--", lw=1.1, alpha=0.85)
    ax_a.text(
        96.0,
        -24.5,
        "Rx notch\n100 Hz",
        color="#c0392b",
        fontsize=7.8,
        ha="right",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
    )
    ax_a.text(
        129.0,
        -24.5,
        "Src notch\n125 Hz",
        color="#1f618d",
        fontsize=7.8,
        ha="left",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
    )
    ax_a.set_xlim(0.0, 220.0)
    ax_a.set_ylim(-39.0, 4.0)
    ax_a.set_xlabel("Frequency (Hz)")
    ax_a.set_ylabel("Normalized Ghost Response (dB)")
    ax_a.set_title("(a) Sea-Surface Ghost Notches & Dual-Sensor Deghosting")
    ax_a.grid(True, ls="--", alpha=0.3)
    ax_a.legend(loc="upper right", framealpha=0.92)

    # Compact Rayleigh-Willis tuning inset box
    rw_txt = (
        "Tuned Airgun String (2000 psi, 6 m):\n"
        + "  ".join(
            f"{int(v)} in$^3$: {tb:.0f} ms"
            for v, tb in zip(diag["vols_cuin"], diag["tb_ms"])
        )
    )
    ax_a.text(
        0.025,
        0.05,
        rw_txt,
        transform=ax_a.transAxes,
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f8f9f9", "ec": "#7f8c8d", "alpha": 0.94},
    )

    # ------------------------------------------------------------------
    # Panel (b): Synthetic 48-Fold Noisy CMP Gather + NMO Hyperbolas
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[0, 1])
    t_s = syn["t_s"]
    offsets_km = syn["offsets_m"] / 1000.0
    vmax = float(np.percentile(np.abs(syn["noisy_gather"]), 98.5))
    im_b = ax_b.imshow(
        syn["noisy_gather"],
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        extent=[offsets_km[0], offsets_km[-1], t_s[-1], t_s[0]],
    )
    for k, (t0_k, vr_k) in enumerate(zip(syn["t0_prim"], syn["v_rms_true"])):
        t_curve = np.sqrt(t0_k**2 + (syn["offsets_m"] / vr_k) ** 2)
        ax_b.plot(
            offsets_km,
            t_curve,
            ls="--",
            lw=1.35,
            color="#111111",
            label="Primary hyperbolas" if k == 0 else None,
        )
        ax_b.text(
            offsets_km[1],
            t0_k - 0.045,
            f"R{k + 1} ({vr_k:.0f} m/s)",
            fontsize=7.8,
            fontweight="bold",
            color="#111111",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.78},
        )
    t_mcurve = np.sqrt(syn["t0_mult"] ** 2 + (syn["offsets_m"] / syn["v_mult"]) ** 2)
    ax_b.plot(
        offsets_km,
        t_mcurve,
        ls="-.",
        lw=1.5,
        color="#d35400",
        label="Water-bottom multiple (1500 m/s)",
    )
    ax_b.set_ylim(2.35, 0.45)
    ax_b.set_xlabel("Source-Receiver Offset (km)")
    ax_b.set_ylabel("Two-Way Travel Time (s)")
    ax_b.set_title("(b) Synthetic 48-Fold CMP Gather (Primaries, Multiple & Noise)")
    ax_b.legend(loc="lower left", framealpha=0.92)
    cbar_b = fig.colorbar(im_b, ax=ax_b, pad=0.02, fraction=0.046)
    cbar_b.set_label("Amplitude (norm.)", fontsize=8.2)

    # ------------------------------------------------------------------
    # Panel (c): Semblance Velocity Spectrum & Dix Inversion
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(outer[1, 0])
    v_scan = diag["v_scan"]
    im_c = ax_c.imshow(
        diag["semblance"],
        aspect="auto",
        cmap="turbo",
        vmin=0.0,
        vmax=max(float(np.max(diag["semblance"])), 0.5),
        extent=[v_scan[0], v_scan[-1], t_s[-1], t_s[0]],
    )
    ax_c.plot(
        syn["v_rms_true"],
        syn["t0_prim"],
        "wo-",
        lw=1.6,
        ms=7.5,
        mec="black",
        mew=1.2,
        label=r"True $v_{\mathrm{RMS}}(t_0)$ trend",
    )
    ax_c.plot(
        diag["picked_v_rms"],
        syn["t0_prim"],
        "k+",
        ms=8.5,
        mew=1.6,
        label="Semblance picks",
    )
    ax_c.scatter(
        [syn["v_mult"]],
        [syn["t0_mult"]],
        s=70,
        facecolors="none",
        edgecolors="#f1c40f",
        linewidths=2.0,
        label="Water-bottom multiple",
    )
    ax_c.annotate(
        "Multiple\n(1500 m/s)",
        xy=(syn["v_mult"], syn["t0_mult"]),
        xytext=(1680.0, 1.56),
        color="white",
        fontsize=7.8,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#f1c40f", "lw": 1.3},
    )
    dix_lines = ["Dix Inversion (True vs. Est.):"]
    for k, (vt, ve) in enumerate(zip(syn["v_int_true"], diag["v_int_dix"])):
        dix_lines.append(f"  L{k + 1}: {vt:.0f} vs. {ve:.0f} m/s")
    dix_lines.append(
        f"Stack SNR Gain (Fold {diag['fold_r3']}): "
        f"{diag['snr_gain_ratio']:.2f}x (+{diag['snr_gain_db']:.1f} dB)"
    )
    ax_c.text(
        0.47,
        0.05,
        "\n".join(dix_lines),
        transform=ax_c.transAxes,
        fontsize=7.4,
        color="#111111",
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#34495e", "alpha": 0.92},
    )
    ax_c.set_ylim(2.35, 0.45)
    ax_c.set_xlim(1300.0, 2900.0)
    ax_c.set_xlabel(r"Trial Stacking Velocity $v_{\mathrm{RMS}}$ (m/s)")
    ax_c.set_ylabel(r"Zero-Offset Time $t_0$ (s)")
    ax_c.set_title("(c) Semblance Velocity Analysis & Dix Interval Inversion")
    ax_c.legend(loc="upper right", framealpha=0.90)
    cbar_c = fig.colorbar(im_c, ax=ax_c, pad=0.02, fraction=0.046)
    cbar_c.set_label("Semblance S", fontsize=8.2)

    # ------------------------------------------------------------------
    # Panel (d): Unmigrated Diffraction vs. Post-Stack Kirchhoff Migration
    # ------------------------------------------------------------------
    inner_d = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1, 1], wspace=0.14
    )
    ax_d1 = fig.add_subplot(inner_d[0, 0])
    ax_d2 = fig.add_subplot(inner_d[0, 1], sharey=ax_d1)

    x_mig_km = diag["x_mig"] / 1000.0
    t_mig = diag["t_mig"]
    ext_d = [x_mig_km[0], x_mig_km[-1], t_mig[-1], t_mig[0]]

    im_d1 = ax_d1.imshow(
        diag["sec_unmig"],
        aspect="auto",
        cmap="seismic",
        vmin=-0.85,
        vmax=0.85,
        extent=ext_d,
    )
    ax_d1.set_ylim(1.50, 0.45)
    ax_d1.set_xticks([-0.8, 0.0, 0.8])
    ax_d1.set_xlabel("Distance x (km)")
    ax_d1.set_ylabel("Two-Way Time (s)")
    ax_d1.set_title("(d1) Unmigrated Zero-Offset", fontsize=9.8, fontweight="bold")
    ax_d1.text(
        0.04,
        0.06,
        f"Apex energy:\n{100.0 * diag['e_unmig_frac']:.1f}%",
        transform=ax_d1.transAxes,
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#555", "alpha": 0.9},
    )

    ax_d2.imshow(
        diag["sec_mig"],
        aspect="auto",
        cmap="seismic",
        vmin=-0.85,
        vmax=0.85,
        extent=ext_d,
    )
    ax_d2.scatter(
        [0.0],
        [0.80],
        s=60,
        facecolors="none",
        edgecolors="#111111",
        linewidths=1.4,
        zorder=5,
    )
    ax_d2.annotate(
        "Collapsed point\n(0 km, 0.80 s)",
        xy=(0.04, 0.80),
        xytext=(0.14, 0.63),
        fontsize=7.5,
        fontweight="bold",
        color="#111111",
        arrowprops={"arrowstyle": "->", "color": "#111111", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#555", "alpha": 0.88},
    )
    ax_d2.set_ylim(1.50, 0.45)
    ax_d2.set_xticks([-0.8, 0.0, 0.8])
    ax_d2.set_xlabel("Distance x (km)")
    plt.setp(ax_d2.get_yticklabels(), visible=False)
    ax_d2.set_title("(d2) Kirchhoff Migrated", fontsize=9.8, fontweight="bold")
    ax_d2.text(
        0.04,
        0.06,
        f"Apex energy:\n{100.0 * diag['e_mig_frac']:.1f}%",
        transform=ax_d2.transAxes,
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#555", "alpha": 0.9},
    )
    cbar_d = fig.colorbar(im_d1, ax=[ax_d1, ax_d2], pad=0.02, fraction=0.036)
    cbar_d.set_label("Amplitude (norm.)", fontsize=8.2)

    fig.suptitle(
        "Multichannel Marine Seismic (MCS) Physics: Ghosting, CMP Semblance, Dix Inversion & Kirchhoff Migration",
        fontsize=12.0,
        fontweight="bold",
        y=0.955,
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return diag


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out_png = root / "figures" / "fig11_mcs_cmp_nmo_stack.png"
    diag = generate_figure(out_png)
    syn = diag["syn"]

    print(f"Saved figure: {out_png} ({out_png.stat().st_size} bytes)")
    print("Rayleigh-Willis bubble periods (2000 psi, 6 m depth):")
    for v, tb in zip(diag["vols_cuin"], diag["tb_ms"]):
        print(f"  V = {v:5.0f} in^3 -> T_b = {tb:6.2f} ms (f_b = {1000.0 / tb:5.2f} Hz)")
    print(f"Source ghost notches (6.0 m):   {np.round(diag['notches_src_hz'], 1)} Hz")
    print(f"Receiver ghost notches (7.5 m): {np.round(diag['notches_rec_hz'], 1)} Hz")
    print(f"Langseth-class fold (468 ch, 12.5 m rec, 25 m shot): {diag['fold_25']:.1f}")
    print("True t0 (s):         ", np.round(syn["t0_prim"], 4))
    print("True v_RMS (m/s):    ", np.round(syn["v_rms_true"], 1))
    print("Picked v_RMS (m/s):  ", np.round(diag["picked_v_rms"], 1))
    print("True v_int (m/s):    ", np.round(syn["v_int_true"], 1))
    print("Dix v_int (m/s):     ", np.round(diag["v_int_dix"], 1))
    print(
        f"Stack SNR gain (R3 fold={diag['fold_r3']}, sqrt(N)={np.sqrt(diag['fold_r3']):.2f}): "
        f"{diag['snr_gain_ratio']:.2f}x (+{diag['snr_gain_db']:.2f} dB)"
    )
    print(
        f"Kirchhoff diffraction collapse (apex energy fraction): "
        f"{100.0 * diag['e_unmig_frac']:.1f}% -> {100.0 * diag['e_mig_frac']:.1f}%"
    )
    # Shuey AVO Class III gas-sand check (shale over gas sand)
    avo = shuey_avo_reflectivity(
        np.array([0.0, 15.0, 30.0]),
        vp1=2600.0,
        vs1=1150.0,
        rho1=2300.0,
        vp2=2150.0,
        vs2=1300.0,
        rho2=2050.0,
    )
    print(
        f"Shuey Class III gas sand: A = {avo['intercept_A']:.4f}, "
        f"B = {avo['gradient_B']:.4f}, R_PP(0,15,30 deg) = {np.round(avo['r_pp_3term'], 4)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
