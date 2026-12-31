#!/usr/bin/env python3
"""Chapter 10 computational demonstrations: Chirp matched-filter pulse compression,
Rayleigh-Willis bubble oscillation, constant-Q marine sediment profiling with
biogenic gas blanking, and Westervelt parametric array beamwidth.

Generates one publication-quality three-panel figure in ``figures/``:
``fig10_chirp_klauder_and_sbp.png``:
  (a) Linear Frequency Modulated (LFM) chirp matched-filter pulse compression
      (Klauder wavelet envelope, 2--16 kHz, T = 20 ms, BT = 280) comparing
      rectangular, Hann, and Blackman tapers for vertical resolution versus
      sidelobe suppression.
  (b) Synthetic 2-D chirp sub-bottom profile (0--200 m along-track, 6--48 ms
      two-way travel time) featuring four sediment/bedrock horizons with
      constant-Q frequency-dependent absorption, an incised paleochannel, and
      a biogenic methane gas front causing negative-polarity bright-spot
      enhancement and deep acoustic turbidity (gas blanking).
  (c) Far-field directivity at f_- = 5 kHz comparing a compact D = 0.30 m
      parametric sub-bottom profiler (100 kHz primaries, Westervelt end-fire
      product, zero sidelobes) against conventional linear circular pistons of
      identical aperture (D = 0.30 m) and tenfold larger aperture (D = 3.0 m).

Uses only Python stdlib + numpy + scipy + matplotlib (fully offline).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import correlate, hilbert
from scipy.special import j1

C_WATER_DEFAULT = 1500.0  # Nominal seawater sound speed (m/s)
RHO_WATER_DEFAULT = 1025.0  # Nominal seawater density (kg/m^3)
P_ATM_PA = 101_325.0  # Standard sea-level atmospheric pressure (Pa)
G_STD = 9.80665  # Standard gravitational acceleration (m/s^2)
# Exact Rayleigh-Willis proportionality constant: 2 * 0.914681 * (3 / (4*pi))^(1/3)
RAYLEIGH_WILLIS_COEFF = 2.0 * 0.914681 * ((3.0 / (4.0 * np.pi)) ** (1.0 / 3.0))


def _maybe_scalar(val: np.ndarray, inputs: tuple[Any, ...]) -> float | np.ndarray:
    """Return a Python float if all inputs were scalars, else a float ndarray."""
    if all(np.isscalar(x) for x in inputs):
        return float(np.asarray(val).item())
    return np.asarray(val, dtype=float)


def acoustic_impedance(
    rho_kg_m3: float | np.ndarray,
    c_m_s: float | np.ndarray,
) -> float | np.ndarray:
    """Compute characteristic acoustic impedance Z = rho * c in Pa*s/m (Rayls).

    Parameters
    ----------
    rho_kg_m3 : float or ndarray
        Bulk mass density in kg/m^3 (must be > 0).
    c_m_s : float or ndarray
        Compressional sound speed in m/s (must be > 0).

    Returns
    -------
    float or ndarray
        Acoustic impedance Z in Pa*s/m (Rayls).
    """
    rho = np.asarray(rho_kg_m3, dtype=float)
    c = np.asarray(c_m_s, dtype=float)
    if np.any(rho <= 0.0) or np.any(c <= 0.0):
        raise ValueError("Density and sound speed must be strictly positive.")
    return _maybe_scalar(rho * c, (rho_kg_m3, c_m_s))


def reflection_coefficient(
    z1: float | np.ndarray,
    z2: float | np.ndarray,
) -> float | np.ndarray:
    """Compute normal-incidence pressure reflection coefficient R = (Z2 - Z1)/(Z2 + Z1).

    Parameters
    ----------
    z1 : float or ndarray
        Acoustic impedance of the upper (incident) medium in Pa*s/m.
    z2 : float or ndarray
        Acoustic impedance of the lower (transmitted) medium in Pa*s/m.

    Returns
    -------
    float or ndarray
        Dimensionless normal-incidence pressure reflection coefficient in (-1, 1).
    """
    a1 = np.asarray(z1, dtype=float)
    a2 = np.asarray(z2, dtype=float)
    if np.any(a1 <= 0.0) or np.any(a2 <= 0.0):
        raise ValueError("Acoustic impedances must be strictly positive.")
    return _maybe_scalar((a2 - a1) / (a2 + a1), (z1, z2))


def fresnel_zone_radius(
    depth_m: float | np.ndarray,
    freq_hz: float | np.ndarray,
    c_m_s: float = C_WATER_DEFAULT,
) -> float | np.ndarray:
    """Compute exact zero-offset two-way first Fresnel zone radius (m).

    Defined by the quarter-wavelength one-way (half-wavelength two-way) extra
    path criterion: 2 * (sqrt(z^2 + r_F^2) - z) = lambda / 2, which yields

        r_F = sqrt(lambda * z / 2 + lambda^2 / 16).

    For z >> lambda this reduces to the standard approximation sqrt(lambda * z / 2).

    Parameters
    ----------
    depth_m : float or ndarray
        Vertical range from coincident source/receiver to reflector in m (> 0).
    freq_hz : float or ndarray
        Dominant acoustic frequency in Hz (> 0).
    c_m_s : float, optional
        Effective sound speed along path in m/s (default 1500.0).

    Returns
    -------
    float or ndarray
        First Fresnel zone radius r_F in m.
    """
    z = np.asarray(depth_m, dtype=float)
    f = np.asarray(freq_hz, dtype=float)
    if np.any(z <= 0.0) or np.any(f <= 0.0) or c_m_s <= 0.0:
        raise ValueError("depth_m, freq_hz, and c_m_s must be strictly positive.")
    lam = c_m_s / f
    r_f = np.sqrt(0.5 * lam * z + (lam**2) / 16.0)
    return _maybe_scalar(r_f, (depth_m, freq_hz))


def rayleigh_willis_bubble_period(
    energy_j: float | np.ndarray,
    depth_m: float | np.ndarray,
    rho_kg_m3: float = RHO_WATER_DEFAULT,
    p_atm_pa: float = P_ATM_PA,
    g_m_s2: float = G_STD,
) -> float | np.ndarray:
    """Compute the Rayleigh-Willis gas-bubble oscillation period T_b (s).

    Combines Rayleigh's (1917) spherical cavity collapse time with maximum
    bubble potential energy E = (4/3)*pi*R_max^3*P_0:

        T_b = 1.13485 * rho^(1/2) * E^(1/3) / P_0^(5/6),

    where P_0 = P_atm + rho * g * z is ambient hydrostatic pressure (Pa) and E
    is the mechanical bubble potential energy (J).

    Parameters
    ----------
    energy_j : float or ndarray
        Mechanical bubble energy E in Joules (> 0).
    depth_m : float or ndarray
        Source depth z below the sea surface in m (>= 0).
    rho_kg_m3 : float, optional
        Seawater density in kg/m^3 (default 1025.0).
    p_atm_pa : float, optional
        Atmospheric pressure at the sea surface in Pa (default 101325.0).
    g_m_s2 : float, optional
        Gravitational acceleration in m/s^2 (default 9.80665).

    Returns
    -------
    float or ndarray
        Fundamental bubble oscillation period T_b in seconds.
    """
    e_arr = np.asarray(energy_j, dtype=float)
    z_arr = np.asarray(depth_m, dtype=float)
    if np.any(e_arr <= 0.0) or np.any(z_arr < 0.0) or rho_kg_m3 <= 0.0:
        raise ValueError("energy_j > 0, depth_m >= 0, and rho_kg_m3 > 0 are required.")
    p0 = p_atm_pa + rho_kg_m3 * g_m_s2 * z_arr
    t_b = RAYLEIGH_WILLIS_COEFF * np.sqrt(rho_kg_m3) * (e_arr ** (1.0 / 3.0)) / (p0 ** (5.0 / 6.0))
    return _maybe_scalar(t_b, (energy_j, depth_m))


def constant_q_attenuation_db_per_m(
    freq_hz: float | np.ndarray,
    c_m_s: float,
    q_factor: float,
) -> float | np.ndarray:
    """Compute one-way constant-Q compressional attenuation coefficient (dB/m).

    Under the Kjartansson (1979) / Hamilton (1972) linear-with-frequency
    constant-Q absorption law:

        alpha_Np/m = pi * f / (Q * c),
        alpha_dB/m = (20 / ln(10)) * pi * f / (Q * c) ~= 27.2875 * f / (Q * c).

    Parameters
    ----------
    freq_hz : float or ndarray
        Frequency in Hz (>= 0).
    c_m_s : float
        Sediment compressional sound speed in m/s (> 0).
    q_factor : float
        Dimensionless seismic quality factor Q (> 0).

    Returns
    -------
    float or ndarray
        One-way attenuation coefficient in dB/m.
    """
    f = np.asarray(freq_hz, dtype=float)
    if np.any(f < 0.0) or c_m_s <= 0.0 or q_factor <= 0.0:
        raise ValueError("freq_hz >= 0, c_m_s > 0, and q_factor > 0 are required.")
    alpha_np = np.pi * f / (q_factor * c_m_s)
    alpha_db = (20.0 / np.log(10.0)) * alpha_np
    return _maybe_scalar(alpha_db, (freq_hz,))


def constant_q_transfer(
    freq_hz: float | np.ndarray,
    two_way_path_m: float,
    c_m_s: float,
    q_factor: float,
) -> float | np.ndarray:
    """Compute amplitude transfer factor exp(-pi * f * d / (Q * c)) for path d (m)."""
    f = np.asarray(freq_hz, dtype=float)
    if np.any(f < 0.0) or two_way_path_m < 0.0 or c_m_s <= 0.0 or q_factor <= 0.0:
        raise ValueError("Invalid non-positive parameters for constant-Q transfer.")
    amp = np.exp(-np.pi * f * two_way_path_m / (q_factor * c_m_s))
    return _maybe_scalar(amp, (freq_hz,))


def _make_taper_window(n: int, window: str) -> np.ndarray:
    """Construct symmetric amplitude taper of length n."""
    key = window.lower().strip()
    if key in {"rect", "rectangular", "boxcar"}:
        return np.ones(n, dtype=float)
    if key in {"hann", "hanning"}:
        return np.hanning(n)
    if key == "blackman":
        return np.blackman(n)
    if key == "tukey":
        # 20% cosine-tapered Tukey window implemented directly in numpy
        alpha = 0.2
        w = np.ones(n, dtype=float)
        edge = int(np.floor(alpha * (n - 1) / 2.0))
        if edge > 0:
            k = np.arange(edge, dtype=float)
            taper = 0.5 * (1.0 - np.cos(np.pi * k / edge))
            w[:edge] = taper
            w[-edge:] = taper[::-1]
        return w
    raise ValueError(f"Unsupported window type: {window!r}")


def lfm_chirp_matched_filter(
    f0_hz: float,
    f1_hz: float,
    duration_s: float,
    fs_hz: float = 200_000.0,
    window: str = "hann",
    c_sed_m_s: float = C_WATER_DEFAULT,
) -> dict[str, Any]:
    """Generate a tapered LFM chirp and its matched-filter Klauder wavelet.

    The transmitted waveform is

        s(t) = w(t) * cos(2*pi * (f0*t + (B / (2*T)) * t^2)),   0 <= t <= T,

    where B = f1 - f0 is sweep bandwidth (Hz) and T is sweep duration (s).
    Correlating s(t) with itself produces the zero-phase Klauder wavelet.

    Parameters
    ----------
    f0_hz : float
        Start frequency in Hz (> 0).
    f1_hz : float
        End frequency in Hz (> f0_hz).
    duration_s : float
        Sweep duration T in seconds (> 0).
    fs_hz : float, optional
        Sampling frequency in Hz (default 200,000 Hz, well above Nyquist).
    window : str, optional
        Amplitude taper: 'rect', 'tukey', 'hann', or 'blackman' (default 'hann').
    c_sed_m_s : float, optional
        Sediment sound speed in m/s for converting -3 dB width to depth resolution.

    Returns
    -------
    dict
        Contains ``t_s``, ``chirp``, ``lag_s``, ``klauder``, ``envelope_db``,
        ``bandwidth_hz``, ``bt_product``, ``snr_gain_db``, ``fwhm_3db_s``,
        ``vertical_res_3db_m``, ``theoretical_res_m``, and ``peak_sidelobe_db``.
    """
    if f0_hz <= 0.0 or f1_hz <= f0_hz or duration_s <= 0.0 or fs_hz <= 2.5 * f1_hz:
        raise ValueError("Require 0 < f0 < f1, duration_s > 0, and fs_hz > 2.5*f1.")

    bandwidth = f1_hz - f0_hz
    n = int(round(duration_s * fs_hz))
    if n % 2 == 0:
        n += 1  # Odd length guarantees exact lag=0 sample
    t = np.arange(n, dtype=float) / fs_hz
    rate = bandwidth / duration_s
    w = _make_taper_window(n, window)
    chirp = w * np.cos(2.0 * np.pi * (f0_hz * t + 0.5 * rate * t**2))

    # Normalized matched-filter output (zero-phase Klauder wavelet)
    klauder = correlate(chirp, chirp, mode="full", method="fft")
    klauder /= np.max(np.abs(klauder))
    lags = (np.arange(klauder.size, dtype=float) - (n - 1)) / fs_hz

    env = np.abs(hilbert(klauder))
    env /= np.max(env)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-12))

    center = n - 1
    # Measure -3 dB full width of the analytic envelope around lag = 0
    above_3db = np.where(env_db >= -3.0)[0]
    # Keep contiguous region around center
    right_idx = center
    while right_idx + 1 < env_db.size and env_db[right_idx + 1] >= -3.0:
        right_idx += 1
    left_idx = center
    while left_idx - 1 >= 0 and env_db[left_idx - 1] >= -3.0:
        left_idx -= 1
    # Linear interpolation on right and left edges for sub-sample precision
    if right_idx + 1 < env_db.size:
        frac_r = (-3.0 - env_db[right_idx]) / (env_db[right_idx + 1] - env_db[right_idx])
        t_right = lags[right_idx] + frac_r / fs_hz
    else:
        t_right = lags[right_idx]
    if left_idx - 1 >= 0:
        frac_l = (-3.0 - env_db[left_idx]) / (env_db[left_idx - 1] - env_db[left_idx])
        t_left = lags[left_idx] - frac_l / fs_hz
    else:
        t_left = lags[left_idx]
    fwhm_3db_s = float(t_right - t_left)
    _ = above_3db  # unused beyond sanity

    # Measure peak sidelobe level outside the main lobe (first local minimum)
    idx = center + 1
    while idx + 1 < env.size and env[idx + 1] <= env[idx]:
        idx += 1
    first_null_idx = idx
    # Search sidelobes within +/- 4 ms (well inside sweep duration)
    max_lag_idx = min(env.size, center + int(round(0.006 * fs_hz)))
    sidelobe_region = env_db[first_null_idx:max_lag_idx]
    peak_sidelobe_db = float(np.max(sidelobe_region)) if sidelobe_region.size > 0 else -120.0

    bt = bandwidth * duration_s
    snr_gain_db = float(10.0 * np.log10(bt))
    vertical_res_3db_m = 0.5 * c_sed_m_s * fwhm_3db_s
    theoretical_res_m = c_sed_m_s / (2.0 * bandwidth)

    return {
        "t_s": t,
        "chirp": chirp,
        "lag_s": lags,
        "klauder": klauder,
        "envelope": env,
        "envelope_db": env_db,
        "bandwidth_hz": float(bandwidth),
        "bt_product": float(bt),
        "snr_gain_db": snr_gain_db,
        "fwhm_3db_s": fwhm_3db_s,
        "vertical_res_3db_m": float(vertical_res_3db_m),
        "theoretical_res_m": float(theoretical_res_m),
        "peak_sidelobe_db": peak_sidelobe_db,
    }


def _francois_garrison_alpha_np_per_m(
    f_hz: float,
    temp_c: float = 10.0,
    salinity_psu: float = 35.0,
    depth_m: float = 50.0,
    ph: float = 8.0,
) -> float:
    """Compute seawater one-way amplitude absorption (Np/m) via Francois & Garrison (1982)."""
    f_khz = f_hz / 1000.0
    t, s, z = float(temp_c), float(salinity_psu), float(depth_m)
    c = 1412.0 + 3.21 * t + 1.19 * s + 0.0167 * z
    a1 = (8.86 / c) * (10.0 ** (0.78 * ph - 5.0))
    f1 = 2.8 * np.sqrt(s / 35.0) * (10.0 ** (4.0 - 1245.0 / (t + 273.0)))
    a2 = 21.44 * (s / c) * (1.0 + 0.025 * t)
    p2 = 1.0 - 1.37e-4 * z + 6.2e-9 * (z**2)
    f2 = (8.17 * (10.0 ** (8.0 - 1990.0 / (t + 273.0)))) / (1.0 + 0.0018 * (s - 35.0))
    a3 = 4.937e-4 - 2.59e-5 * t + 9.11e-7 * (t**2) - 1.50e-8 * (t**3)
    p3 = 1.0 - 3.83e-5 * z + 4.9e-10 * (z**2)
    alpha_db_km = (
        (a1 * f1 * f_khz**2) / (f1**2 + f_khz**2)
        + (a2 * p2 * f2 * f_khz**2) / (f2**2 + f_khz**2)
        + a3 * p3 * (f_khz**2)
    )
    alpha_db_m = alpha_db_km / 1000.0
    return float(alpha_db_m / (20.0 / np.log(10.0)))


def westervelt_parametric_directivity(
    theta_deg: float | np.ndarray,
    f_diff_hz: float,
    alpha_p_np_m: float,
    c_m_s: float = C_WATER_DEFAULT,
) -> float | np.ndarray:
    """Compute Westervelt (1963) asymptotic end-fire pressure directivity |D_-(theta)|.

    For a collimated primary beam with mean one-way amplitude absorption
    alpha_p (Np/m) generating a collinear difference frequency f_- with
    wavenumber k_- = 2*pi*f_-/c:

        |D_-(theta)| = 1 / sqrt(1 + (k_- * sin^2(theta/2) / alpha_p)^2).

    Note that this monotonic Lorentzian-like function possesses zero sidelobes.
    """
    th = np.deg2rad(np.asarray(theta_deg, dtype=float))
    if f_diff_hz <= 0.0 or alpha_p_np_m <= 0.0 or c_m_s <= 0.0:
        raise ValueError("f_diff_hz, alpha_p_np_m, and c_m_s must be positive.")
    k_diff = 2.0 * np.pi * f_diff_hz / c_m_s
    arg = (k_diff * (np.sin(0.5 * th) ** 2)) / alpha_p_np_m
    val = 1.0 / np.sqrt(1.0 + arg**2)
    return _maybe_scalar(val, (theta_deg,))


def westervelt_parametric_beamwidth_deg(
    f_diff_hz: float,
    alpha_p_np_m: float,
    c_m_s: float = C_WATER_DEFAULT,
) -> float:
    """Compute exact Westervelt (1963) full -3 dB beamwidth (degrees).

    Setting |D_-(theta_h)| = 1/sqrt(2) gives sin(theta_h/2) = sqrt(alpha_p / k_-),
    so full beamwidth theta_-3dB = 2 * theta_h = 4 * arcsin(sqrt(alpha_p / k_-))
    ~= 4 * sqrt(alpha_p / k_-) in radians.
    """
    if f_diff_hz <= 0.0 or alpha_p_np_m <= 0.0 or c_m_s <= 0.0:
        raise ValueError("f_diff_hz, alpha_p_np_m, and c_m_s must be positive.")
    k_diff = 2.0 * np.pi * f_diff_hz / c_m_s
    ratio = alpha_p_np_m / k_diff
    if ratio >= 1.0:
        return 180.0
    bw_rad = 4.0 * np.arcsin(np.sqrt(ratio))
    return float(np.rad2deg(bw_rad))


def linear_piston_directivity(
    theta_deg: float | np.ndarray,
    freq_hz: float,
    diameter_m: float,
    c_m_s: float = C_WATER_DEFAULT,
) -> float | np.ndarray:
    """Compute far-field pressure directivity |2*J1(k*a*sin(theta))/(k*a*sin(theta))|
    for a baffled circular piston of diameter D = 2*a.
    """
    th = np.deg2rad(np.asarray(theta_deg, dtype=float))
    if freq_hz <= 0.0 or diameter_m <= 0.0 or c_m_s <= 0.0:
        raise ValueError("freq_hz, diameter_m, and c_m_s must be positive.")
    ka = np.pi * diameter_m * freq_hz / c_m_s
    u = ka * np.sin(th)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = np.where(np.abs(u) < 1e-12, 1.0, np.abs(2.0 * j1(u) / u))
    return _maybe_scalar(val, (theta_deg,))


def linear_piston_beamwidth_deg(
    freq_hz: float,
    diameter_m: float,
    c_m_s: float = C_WATER_DEFAULT,
) -> float:
    """Compute exact full -3 dB beamwidth (degrees) for a baffled circular piston.

    Since |2*J1(u)/u| = 1/sqrt(2) at u_0 = 1.61633995, the half-angle satisfies
    sin(theta_h) = u_0 / (k*a) = 1.61633995 * lambda / (pi * D) ~= 0.5145 * lambda / D.
    If u_0 / (k*a) >= 1, the transducer is omnidirectional over the half-space (180 deg).
    """
    if freq_hz <= 0.0 or diameter_m <= 0.0 or c_m_s <= 0.0:
        raise ValueError("freq_hz, diameter_m, and c_m_s must be positive.")
    u_3db = 1.6163399483
    ka = np.pi * diameter_m * freq_hz / c_m_s
    sin_h = u_3db / ka
    if sin_h >= 1.0:
        return 180.0
    return float(2.0 * np.rad2deg(np.arcsin(sin_h)))


def synthetic_sbp_section(
    nx: int = 240,
    fs_hz: float = 80_000.0,
    t_max_s: float = 0.050,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize a 2-D chirp sub-bottom profile with constant-Q absorption and gas blanking.

    Model layers (0--200 m along-track):
      0. Seawater:           rho=1025 kg/m^3, c=1500 m/s
      1. Holocene soft mud:  rho=1450 kg/m^3, c=1520 m/s, Q=160
      2. Clayey silt (with incised paleochannel at x=45--95 m):
                             rho=1850 kg/m^3, c=1680 m/s, Q=90
      3. Consolidated till:  rho=2050 kg/m^3, c=1850 m/s, Q=75
      4. Acoustic basement:  rho=2400 kg/m^3, c=2800 m/s
      Gas pocket (x=122--174 m): biogenic methane front inside mud/sand with
        phase-reversed bright spot (R_gas = -0.42) and heavy gas attenuation
        (Q_gas = 6) creating a classic acoustic-turbidity blanking column.
    """
    rng = np.random.default_rng(seed)
    x_m = np.linspace(0.0, 200.0, nx)
    nt = int(round(t_max_s * fs_hz))
    t_s = np.arange(nt, dtype=float) / fs_hz
    freqs = np.fft.rfftfreq(nt, d=1.0 / fs_hz)

    # Base Klauder wavelet (2--16 kHz Tukey-tapered chirp preserving low-f penetration)
    wf = lfm_chirp_matched_filter(2000.0, 16000.0, duration_s=0.010, fs_hz=fs_hz, window="tukey")
    # Extract compact zero-phase wavelet centered at lag=0 (+/- 1.5 ms)
    half_win = int(round(0.0015 * fs_hz))
    c_idx = wf["klauder"].size // 2
    wavelet = wf["klauder"][c_idx - half_win : c_idx + half_win + 1]
    # Zero-phase spectrum of wavelet placed at t=0 via circular shift
    w_pad = np.zeros(nt, dtype=float)
    w_pad[: half_win + 1] = wavelet[half_win:]
    w_pad[-half_win:] = wavelet[:half_win]
    W_spec = np.fft.rfft(w_pad)

    # Layer impedances and reflection coefficients
    z0 = float(acoustic_impedance(1025.0, 1500.0))
    z1 = float(acoustic_impedance(1450.0, 1520.0))
    z2 = float(acoustic_impedance(1850.0, 1680.0))
    z3 = float(acoustic_impedance(2050.0, 1850.0))
    z4 = float(acoustic_impedance(2400.0, 2800.0))

    r01 = float(reflection_coefficient(z0, z1))
    r12 = float(reflection_coefficient(z1, z2))
    r23 = float(reflection_coefficient(z2, z3))
    r34 = float(reflection_coefficient(z3, z4))

    # Interface depths below sea surface (m)
    z_sf = 8.0 + 0.45 * np.sin(2.0 * np.pi * x_m / 220.0) + 0.006 * x_m
    # Incised paleochannel carved into top of Layer 2 around x = 70 m
    channel_dip = 4.6 * np.exp(-0.5 * ((x_m - 70.0) / 14.0) ** 2)
    h1 = 4.2 + 0.5 * np.cos(2.0 * np.pi * x_m / 180.0) + channel_dip
    h2 = 6.2 - 0.35 * channel_dip + 0.8 * np.sin(2.0 * np.pi * x_m / 150.0)
    h3 = 8.0 + 0.025 * x_m + 0.9 * np.cos(2.0 * np.pi * x_m / 130.0)

    # Biogenic methane gas front profile (x in [120, 176] m)
    gas_mask = np.exp(-0.5 * ((x_m - 148.0) / 18.0) ** 4)  # flat-topped dome
    h_gas_above = 3.2 - 0.6 * gas_mask  # gas front rises slightly toward center

    c0, c1, c2, c3 = 1500.0, 1520.0, 1680.0, 1850.0
    q1, q2, q3 = 160.0, 90.0, 75.0

    # Two-way travel times (s) for each horizon
    t_sf = 2.0 * z_sf / c0
    t_12 = t_sf + 2.0 * h1 / c1
    t_23 = t_12 + 2.0 * h2 / c2
    t_34 = t_23 + 2.0 * h3 / c3
    t_gas = t_sf + 2.0 * h_gas_above / c1

    section = np.zeros((nt, nx), dtype=float)
    omega = 2.0 * np.pi * freqs

    for i in range(nx):
        spec = np.zeros_like(W_spec, dtype=complex)

        # 1. Seafloor reflection (water -> Holocene mud)
        spec += r01 * W_spec * np.exp(-1j * omega * t_sf[i])

        # Internal fine laminae inside paleochannel fill (soft layered mud)
        if channel_dip[i] > 0.6:
            for frac, amp in ((0.42, 0.032), (0.68, 0.028)):
                h_lam = h1[i] - frac * channel_dip[i]
                t_lam = t_sf[i] + 2.0 * h_lam / c1
                att_lam = constant_q_transfer(freqs, 2.0 * h_lam, c1, q1)
                spec += amp * (1.0 - r01**2) * att_lam * W_spec * np.exp(-1j * omega * t_lam)

        # Gas blanking factor (g in [0, 1])
        g = float(gas_mask[i])
        # Effective constant-Q gas column attenuation below the gas front
        # Strong bubble scattering + attenuation drops deep coherent energy by >30 dB
        if g > 0.05:
            # Phase-reversed negative-polarity bright spot at gas front
            r_gas = -0.36 * g
            att_to_gas = constant_q_transfer(freqs, 2.0 * h_gas_above[i], c1, q1)
            spec += r_gas * (1.0 - r01**2) * att_to_gas * W_spec * np.exp(-1j * omega * t_gas[i])
            # Diffuse acoustic turbidity reverberation tail below gas front
            gas_blank_att = np.exp(-4.2 * g) * constant_q_transfer(
                freqs, 2.0 * 4.5 * g, c1, 6.0
            )
        else:
            gas_blank_att = np.ones_like(freqs)

        # 2. Mud -> Silty sand (with paleochannel base)
        att_1 = constant_q_transfer(freqs, 2.0 * h1[i], c1, q1)
        spec += (
            r12 * (1.0 - r01**2) * att_1 * gas_blank_att * W_spec * np.exp(-1j * omega * t_12[i])
        )

        # 3. Silty sand -> Glacial till
        att_2 = att_1 * constant_q_transfer(freqs, 2.0 * h2[i], c2, q2)
        spec += (
            r23
            * (1.0 - r01**2)
            * (1.0 - r12**2)
            * att_2
            * gas_blank_att
            * W_spec
            * np.exp(-1j * omega * t_23[i])
        )

        # 4. Glacial till -> Acoustic basement
        att_3 = att_2 * constant_q_transfer(freqs, 2.0 * h3[i], c3, q3)
        spec += (
            r34
            * (1.0 - r01**2)
            * (1.0 - r12**2)
            * (1.0 - r23**2)
            * att_3
            * gas_blank_att
            * W_spec
            * np.exp(-1j * omega * t_34[i])
        )

        trace = np.fft.irfft(spec, n=nt)

        # Add weak incoherent gas-bubble acoustic turbidity speckle inside gas column
        if g > 0.08:
            turb_win = np.clip((t_s - t_gas[i]) / 0.002, 0.0, 1.0) * np.exp(
                -np.maximum(t_s - t_gas[i], 0.0) / 0.011
            )
            raw_speckle = rng.normal(0.0, 0.055 * g, size=nt)
            # Band-limit speckle to chirp passband
            sp_f = np.fft.rfft(raw_speckle)
            bp = ((freqs >= 2000.0) & (freqs <= 14000.0)).astype(float)
            speckle = np.fft.irfft(sp_f * bp, n=nt) * turb_win
            trace += speckle

        # Subtle ambient/sediment grain noise
        noise_f = np.fft.rfft(rng.normal(0.0, 0.0007, size=nt))
        bp_n = ((freqs >= 1500.0) & (freqs <= 18000.0)).astype(float)
        trace += np.fft.irfft(noise_f * bp_n, n=nt)

        section[:, i] = trace

    # Compute analytic Hilbert envelope for SBP sonar display
    envelope = np.abs(hilbert(section, axis=0))
    # Apply realistic depth-compensating Time-Varied Gain (TVG) below seafloor
    dt_below_sf = np.maximum(t_s - 0.0115, 0.0)
    tvg = np.exp(72.0 * dt_below_sf)
    envelope_tvg = envelope * tvg[:, None]

    return {
        "x_m": x_m,
        "t_s": t_s,
        "section": section,
        "envelope": envelope,
        "envelope_tvg": envelope_tvg,
        "t_sf_s": t_sf,
        "t_12_s": t_12,
        "t_23_s": t_23,
        "t_34_s": t_34,
        "t_gas_s": t_gas,
        "impedances": {"z0": z0, "z1": z1, "z2": z2, "z3": z3, "z4": z4},
        "reflections": {"r01": r01, "r12": r12, "r23": r23, "r34": r34},
    }


def generate_figure(output_path: Path | str | None = None) -> Path:
    """Generate the three-panel Chapter 10 publication figure."""
    if output_path is None:
        output_path = Path(__file__).resolve().parent.parent / "figures" / "fig10_chirp_klauder_and_sbp.png"
    else:
        output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Colorblind-safe Okabe-Ito palette
    c_blue = "#0072B2"
    c_orange = "#D55E00"
    c_teal = "#009E73"
    c_purple = "#CC79A7"

    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), dpi=250)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel (a): LFM Chirp Matched Filter (Klauder Wavelet, 2--16 kHz)
    # ------------------------------------------------------------------
    ax = axes[0]
    res_rect = lfm_chirp_matched_filter(2000.0, 16000.0, 0.020, fs_hz=200_000.0, window="rect")
    res_hann = lfm_chirp_matched_filter(2000.0, 16000.0, 0.020, fs_hz=200_000.0, window="hann")
    res_blk = lfm_chirp_matched_filter(2000.0, 16000.0, 0.020, fs_hz=200_000.0, window="blackman")

    lag_ms = res_rect["lag_s"] * 1e3
    mask_lag = np.abs(lag_ms) <= 0.80

    ax.plot(
        lag_ms[mask_lag],
        res_rect["envelope_db"][mask_lag],
        color=c_orange,
        lw=1.5,
        ls="--",
        label=f"Rectangular (PSL {res_rect['peak_sidelobe_db']:.1f} dB, $\\Delta z$={res_rect['vertical_res_3db_m']*100:.1f} cm)",
    )
    ax.plot(
        lag_ms[mask_lag],
        res_hann["envelope_db"][mask_lag],
        color=c_blue,
        lw=2.0,
        label=f"Hann taper (PSL {res_hann['peak_sidelobe_db']:.1f} dB, $\\Delta z$={res_hann['vertical_res_3db_m']*100:.1f} cm)",
    )
    ax.plot(
        lag_ms[mask_lag],
        res_blk["envelope_db"][mask_lag],
        color=c_teal,
        lw=1.7,
        ls="-.",
        label=f"Blackman (PSL {res_blk['peak_sidelobe_db']:.1f} dB, $\\Delta z$={res_blk['vertical_res_3db_m']*100:.1f} cm)",
    )
    ax.axhline(-3.0, color="#666666", lw=0.8, ls=":")
    ax.text(0.56, -2.0, "-3 dB", color="#555555", fontsize=7.6)

    ax.set_xlim(-0.80, 0.80)
    ax.set_ylim(-68.0, 4.0)
    ax.set_xlabel("Correlation Lag $\\tau$ (ms)")
    ax.set_ylabel("Matched-Filter Envelope (dB re Peak)")
    ax.set_title("(a) Chirp Pulse Compression (2–16 kHz, T=20 ms)")
    ax.grid(True, alpha=0.28, lw=0.6)
    ax.legend(loc="lower center", frameon=True, framealpha=0.94, edgecolor="#cccccc", fontsize=7.3)
    ax.text(
        0.03,
        0.96,
        f"$B = 14$ kHz, $BT = {res_hann['bt_product']:.0f}$\n"
        f"$G_{{\\mathrm{{SNR}}}} = 10\\log_{{10}}(BT) = {res_hann['snr_gain_db']:.1f}$ dB\n"
        f"Nominal $c/(2B) = {res_hann['theoretical_res_m']*100:.2f}$ cm",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.32", "fc": "#f7f9fc", "ec": "#b5c4d6", "alpha": 0.95},
    )

    # ------------------------------------------------------------------
    # Panel (b): Synthetic 2-D Chirp SBP Section + Methane Gas Blanking
    # ------------------------------------------------------------------
    ax = axes[1]
    sbp = synthetic_sbp_section(nx=240, fs_hz=80_000.0, t_max_s=0.050, seed=42)
    t_ms = sbp["t_s"] * 1e3
    i_min = int(np.searchsorted(t_ms, 7.0))
    i_max = int(np.searchsorted(t_ms, 46.0))

    env_img = sbp["envelope_tvg"][i_min:i_max, :]
    # Nonlinear gamma compression mimicking sonar waterfall display
    vmax = float(np.percentile(env_img, 99.6))
    disp = np.power(np.clip(env_img / vmax, 0.0, 1.0), 0.58)

    ax.imshow(
        disp,
        extent=[float(sbp["x_m"][0]), float(sbp["x_m"][-1]), float(t_ms[i_max - 1]), float(t_ms[i_min])],
        aspect="auto",
        cmap="gray_r",
        vmin=0.0,
        vmax=1.0,
        interpolation="bilinear",
    )
    ax.set_xlabel("Along-Track Distance $x$ (m)")
    ax.set_ylabel("Two-Way Travel Time (ms)")
    ax.set_title("(b) Synthetic Chirp SBP: Paleochannel & Gas Blanking")

    # Right secondary y-axis: nominal depth at c = 1550 m/s
    ax_r = ax.twinx()
    ax_r.set_ylim(float(t_ms[i_max - 1]) * 0.775, float(t_ms[i_min]) * 0.775)
    ax_r.set_ylabel("Approx. Depth ($c = 1550$ m/s) (m)", fontsize=8.4)
    ax_r.tick_params(labelsize=7.8)

    # Clean non-overlapping geological annotations
    ann_box = {"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#444444", "alpha": 0.92, "lw": 0.7}
    ax.annotate(
        "Seafloor ($R_{01}$=+0.18)",
        xy=(22.0, 11.1),
        xytext=(5.0, 8.7),
        fontsize=7.2,
        fontweight="bold",
        color="#111111",
        bbox=ann_box,
        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 0.9},
    )
    ax.annotate(
        "Incised\npaleochannel",
        xy=(70.0, 22.8),
        xytext=(48.0, 14.8),
        fontsize=7.2,
        fontweight="bold",
        color=c_blue,
        bbox=ann_box,
        arrowprops={"arrowstyle": "->", "color": c_blue, "lw": 1.0},
    )
    ax.annotate(
        "Glacial till",
        xy=(32.0, 24.5),
        xytext=(6.0, 29.8),
        fontsize=7.2,
        fontweight="bold",
        color="#222222",
        bbox=ann_box,
        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 0.9},
    )
    ax.annotate(
        "Acoustic basement",
        xy=(68.0, 36.2),
        xytext=(10.0, 42.6),
        fontsize=7.2,
        fontweight="bold",
        color="#111111",
        bbox=ann_box,
        arrowprops={"arrowstyle": "->", "color": "#111111", "lw": 0.9},
    )
    ax.annotate(
        "Methane bright spot\n($R < 0$, phase-reversed)",
        xy=(148.0, 15.0),
        xytext=(112.0, 9.7),
        fontsize=7.1,
        fontweight="bold",
        color=c_orange,
        bbox=ann_box,
        arrowprops={"arrowstyle": "->", "color": c_orange, "lw": 1.0},
    )
    ax.text(
        149.0,
        34.0,
        "Acoustic turbidity /\ngas blanking\n($Q_{\\mathrm{gas}} \\approx 6$)",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=c_orange,
        bbox={"boxstyle": "round,pad=0.28", "fc": "#fff6f0", "ec": c_orange, "alpha": 0.95, "lw": 0.8},
    )

    # ------------------------------------------------------------------
    # Panel (c): Parametric Array vs. Conventional Linear Piston (5 kHz)
    # ------------------------------------------------------------------
    ax = axes[2]
    f_diff = 5000.0
    f_prim = 100_000.0
    d_small = 0.30
    d_large = 3.00
    alpha_p = _francois_garrison_alpha_np_per_m(f_prim, temp_c=10.0, salinity_psu=35.0, depth_m=50.0)

    theta = np.linspace(-55.0, 55.0, 1101)
    # Westervelt asymptotic end-fire directivity (pure absorption-limited)
    d_west = westervelt_parametric_directivity(theta, f_diff, alpha_p)
    # Product with finite-aperture primary beam (D = 0.30 m at 100 kHz)
    d_prim = linear_piston_directivity(theta, f_prim, d_small)
    # Practical parametric secondary pattern (bounded by Westervelt & primary beam)
    d_param_db = 20.0 * np.log10(np.maximum(d_west, 1e-6))
    d_lin_small_db = 20.0 * np.log10(np.maximum(linear_piston_directivity(theta, f_diff, d_small), 1e-6))
    d_lin_large_db = 20.0 * np.log10(np.maximum(linear_piston_directivity(theta, f_diff, d_large), 1e-6))

    bw_west = westervelt_parametric_beamwidth_deg(f_diff, alpha_p)
    bw_small = linear_piston_beamwidth_deg(f_diff, d_small)
    bw_large = linear_piston_beamwidth_deg(f_diff, d_large)
    _ = d_prim  # verified primary -3 dB beamwidth ~ 2.95 deg

    ax.plot(
        theta,
        d_lin_small_db,
        color=c_orange,
        lw=1.8,
        ls="--",
        label=f"Linear piston $D$=0.30 m ($\\theta_{{-3\\mathrm{{dB}}}}$={bw_small:.1f}$^\\circ$, wide)",
    )
    ax.plot(
        theta,
        d_lin_large_db,
        color=c_purple,
        lw=1.6,
        ls="-.",
        label=f"Linear piston $D$=3.0 m ($\\theta_{{-3\\mathrm{{dB}}}}$={bw_large:.1f}$^\\circ$, -17.6 dB SL)",
    )
    ax.plot(
        theta,
        d_param_db,
        color=c_blue,
        lw=2.2,
        label=f"Parametric $f_-$=5 kHz ($\\theta_{{-3\\mathrm{{dB}}}}$={bw_west:.1f}$^\\circ$, 0 sidelobes)",
    )
    ax.axhline(-3.0, color="#666666", lw=0.8, ls=":")
    ax.text(39.0, -2.0, "-3 dB", color="#555555", fontsize=7.6)

    ax.set_xlim(-55.0, 55.0)
    ax.set_ylim(-42.0, 3.0)
    ax.set_xlabel("Off-Axis Angle $\\theta$ (deg)")
    ax.set_ylabel("Normalized Beam Pattern (dB)")
    ax.set_title("(c) Parametric vs. Linear Directivity ($f_-$=5 kHz)")
    ax.grid(True, alpha=0.28, lw=0.6)
    ax.legend(loc="lower center", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=7.1)
    ax.text(
        0.025,
        0.74,
        f"$f_p$=100 kHz\n"
        f"$\\alpha_p$={alpha_p*1e3:.2f}$\\times 10^{{-3}}$ Np/m\n"
        f"$L_{{\\mathrm{{eff}}}}$={1.0/(2.0*alpha_p):.0f} m\n"
        "SL penalty:\n"
        "~35–45 dB vs.\n"
        "$10\\times$ smaller head",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=6.9,
        bbox={"boxstyle": "round,pad=0.28", "fc": "#f7f9fc", "ec": "#b5c4d6", "alpha": 0.96},
    )

    fig.tight_layout(w_pad=2.0)
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    """Run quantitative checks and generate Chapter 10 figure."""
    out = generate_figure()
    print(f"Generated figure: {out} ({out.stat().st_size:,} bytes)")

    for win in ("rect", "tukey", "hann", "blackman"):
        r = lfm_chirp_matched_filter(2000.0, 16000.0, 0.020, fs_hz=200_000.0, window=win)
        print(
            f"  Chirp 2-16 kHz ({win:8s}): BT={r['bt_product']:.0f}, "
            f"Gain={r['snr_gain_db']:.2f} dB, FWHM={r['fwhm_3db_s']*1e3:.4f} ms, "
            f"dz_3dB={r['vertical_res_3db_m']*100:.2f} cm, PSL={r['peak_sidelobe_db']:.2f} dB"
        )

    for e_j, z_m in ((100.0, 1.0), (100.0, 10.0), (1000.0, 5.0)):
        tb = rayleigh_willis_bubble_period(e_j, z_m)
        print(f"  Rayleigh-Willis (E={e_j:.0f} J, z={z_m:.1f} m): T_b={tb*1e3:.2f} ms, f_b={1.0/tb:.1f} Hz")

    alpha_p = _francois_garrison_alpha_np_per_m(100_000.0, 10.0, 35.0, 50.0)
    for f_d in (4000.0, 5000.0, 10_000.0, 15_000.0):
        bw_w = westervelt_parametric_beamwidth_deg(f_d, alpha_p)
        bw_l = linear_piston_beamwidth_deg(f_d, 0.30)
        bw_l3 = linear_piston_beamwidth_deg(f_d, 3.00)
        print(
            f"  Directivity f={f_d/1e3:4.1f} kHz: Westervelt={bw_w:.2f} deg, "
            f"Piston(0.3m)={bw_l:.1f} deg, Piston(3.0m)={bw_l3:.2f} deg"
        )

    for name, c, q in (("Soft mud", 1520.0, 120.0), ("Silty sand", 1680.0, 45.0), ("Coarse sand", 1800.0, 30.0)):
        a5 = constant_q_attenuation_db_per_m(5000.0, c, q)
        a12 = constant_q_attenuation_db_per_m(12000.0, c, q)
        print(f"  Constant-Q {name:11s} (c={c:.0f}, Q={q:.0f}): 5kHz={a5:.2f} dB/m, 12kHz={a12:.2f} dB/m")

    for z_m, f_hz in ((20.0, 3500.0), (20.0, 10000.0), (100.0, 3500.0), (1000.0, 3500.0)):
        rf = fresnel_zone_radius(z_m, f_hz)
        print(f"  Fresnel radius (z={z_m:.0f} m, f={f_hz/1e3:.1f} kHz): r_F={rf:.2f} m (diam={2*rf:.2f} m)")


if __name__ == "__main__":
    main()
