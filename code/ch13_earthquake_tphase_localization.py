#!/usr/bin/env python3
"""Chapter 13 computational demonstrations: Submarine earthquakes, T-phases, and localization.

Generates one publication-quality three-panel figure in ``figures/``:
``fig13_tphase_triad_and_localization.png``:
  (a) Acoustic T-phase versus solid-Earth P-wave, S-wave, and oceanic Rayleigh-wave
      travel-time race from 0 to 3000 km, highlighting the 2000 km benchmark where P
      arrives in ~4.2 min while the SOFAR-ducted T-phase arrives ~18.5 min later with
      minimal cylindrical spreading loss.
  (b) Synthetic CTBTO IMS 3-hydrophone triangular triad (2.0 km equilateral aperture)
      slowness-domain frequency-wavenumber (f-k) beamforming power map and cross-correlation
      TDOA back-azimuth/apparent-velocity solution for an incoming 235 deg T-phase wavepacket.
  (c) Submarine earthquake epicenter localization via Geiger's damped weighted least-squares
      inversion comparing a one-sided coastal land-only network (azimuthal gap > 250 deg)
      against an integrated Land + Ocean-Bottom Seismometer (OBS) network (gap < 95 deg),
      illustrating dramatic 95% confidence error-ellipse shrinkage and Monte Carlo convergence.

Uses only Python stdlib + numpy + scipy + matplotlib (fully offline).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from scipy.signal import butter, filtfilt

# Canonical physical constants / default velocities
C_SOFAR_DEFAULT_KMS = 1.48  # Nominal mid-latitude SOFAR channel axis speed (km/s)
VP_CRUST_DEFAULT_KMS = 6.50  # Mean oceanic crust / upper-lithosphere P-wave speed (km/s)
VS_CRUST_DEFAULT_KMS = 3.75  # Mean shear-wave speed (Vp/Vs ~ 1.733) (km/s)
CHI2_2DOF_95 = 5.991464547107979  # 95% quantile of chi-square distribution with 2 DOF


def _maybe_scalar(val: np.ndarray, inputs: tuple[Any, ...]) -> float | np.ndarray:
    """Return a Python float if all inputs were scalars, else a float ndarray."""
    if all(np.isscalar(x) for x in inputs):
        return float(np.asarray(val).item())
    return np.asarray(val, dtype=float)


def critical_grazing_angle_deg(
    c_water_kms: float = 1.50,
    v_crust_kms: float = 6.00,
) -> float:
    """Compute the minimum acoustic grazing angle (deg) from Snell's law on a flat seafloor.

    For a crustal wave with horizontal phase speed >= v_crust_kms refracting into water of
    sound speed c_water_kms across a horizontal seabed, Snell's law requires:

        cos(theta_graz) = c_water / v_crust

    Because v_crust >> c_water, flat-seafloor refracted rays enter the water column at steep
    grazing angles (~75 deg for basalt) far exceeding the ~12 deg SOFAR trapping aperture.
    """
    if c_water_kms <= 0.0 or v_crust_kms <= c_water_kms:
        raise ValueError("Require 0 < c_water_kms < v_crust_kms.")
    return float(np.degrees(np.arccos(c_water_kms / v_crust_kms)))


def travel_time_race(
    range_km: float | np.ndarray,
    *,
    c_sofar_kms: float = C_SOFAR_DEFAULT_KMS,
    t_conv_s: float = 12.0,
) -> dict[str, float | np.ndarray]:
    """Compute travel times (s) for regional/teleseismic P, S, Rayleigh, and SOFAR T-phases.

    Uses a simplified oceanic-lithosphere piecewise refracted model:
      - P wave: crustal Pg (6.5 km/s) transitioning continuously to upper-mantle Pn
        (8.05 km/s) with a realistic mantle-turning quadratic speed-up at regional/teleseismic
        distances up to 3000 km (matching IASP91/ak135 within ~2-3%).
      - S wave: crustal Sg (3.75 km/s) transitioning to mantle Sn (4.55 km/s) with mantle
        turning curvature.
      - Oceanic Rayleigh wave: fundamental-mode group speed ~3.85 km/s.
      - Hydroacoustic T-phase: seismic-to-acoustic conversion delay t_conv_s plus
        SOFAR channel propagation at c_sofar_kms (~1.48 km/s).
    """
    r = np.asarray(range_km, dtype=float)
    if np.any(r < 0.0):
        raise ValueError("range_km must be non-negative.")

    # Direct crustal vs. upper-mantle refracted P (Moho head wave + upper-mantle gradient)
    t_pg = r / 6.50
    t_pn = 6.2 + r / 8.05 - 2.6e-6 * (r**2)
    t_p = np.minimum(t_pg, np.maximum(t_pn, 0.0))

    # Direct crustal vs. upper-mantle refracted S
    t_sg = r / 3.75
    t_sn = 11.0 + r / 4.55 - 4.0e-6 * (r**2)
    t_s = np.minimum(t_sg, np.maximum(t_sn, 0.0))

    # Fundamental-mode oceanic Rayleigh surface wave
    t_rayleigh = r / 3.85

    # SOFAR-guided hydroacoustic T-phase
    t_tphase = np.where(r > 0.0, t_conv_s + r / c_sofar_kms, 0.0)

    return {
        "t_p_s": _maybe_scalar(t_p, (range_km,)),
        "t_s_s": _maybe_scalar(t_s, (range_km,)),
        "t_rayleigh_s": _maybe_scalar(t_rayleigh, (range_km,)),
        "t_tphase_s": _maybe_scalar(t_tphase, (range_km,)),
    }


def make_equilateral_triad_km(aperture_km: float = 2.0) -> np.ndarray:
    """Create a 3-hydrophone equilateral triangle triad centered at the origin (E, N in km).

    Matches the nominal ~2 km inter-sensor spacing of CTBTO IMS hydrophone triads
    (e.g., HA01, HA08, HA10, HA11).
    """
    if aperture_km <= 0.0:
        raise ValueError("aperture_km must be strictly positive.")
    radius = aperture_km / np.sqrt(3.0)
    angles_deg = np.array([90.0, 210.0, 330.0])  # N, SW, SE vertices
    angles_rad = np.radians(angles_deg)
    # East = cos(math_angle), North = sin(math_angle)
    east = radius * np.cos(angles_rad)
    north = radius * np.sin(angles_rad)
    return np.column_stack([east, north])


def back_azimuth_to_slowness(baz_deg: float, c_app_kms: float) -> np.ndarray:
    """Convert arrival back-azimuth (deg clockwise from North) and apparent speed to slowness.

    Back-azimuth theta_baz points FROM the receiver triad TOWARD the source. Therefore the
    wavefront propagates in direction (theta_baz + 180 deg), giving East-North slowness vector:

        s = [s_E, s_N] = -(1 / c_app) * [sin(theta_baz), cos(theta_baz)]

    Under this convention, a plane wave passing origin at t = 0 arrives at sensor r_i at
    t_i = r_i . s, so TDOA delta_t_ij = t_j - t_i = (r_j - r_i) . s.
    """
    if c_app_kms <= 0.0:
        raise ValueError("c_app_kms must be strictly positive.")
    rad = np.radians(baz_deg)
    return np.array([-np.sin(rad), -np.cos(rad)], dtype=float) / float(c_app_kms)


def _fractional_delay_fft(sig: np.ndarray, delay_s: float, fs_hz: float) -> np.ndarray:
    """Shift a real signal by an arbitrary continuous delay_s using FFT phase ramp."""
    n = len(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)
    spec = np.fft.rfft(sig)
    phase = np.exp(-2j * np.pi * freqs * delay_s)
    return np.fft.irfft(spec * phase, n=n)


def simulate_triad_tphase(
    triad_xy_km: np.ndarray,
    true_baz_deg: float = 235.0,
    c_app_kms: float = C_SOFAR_DEFAULT_KMS,
    *,
    fs_hz: float = 250.0,
    duration_s: float = 20.0,
    snr_db: float = 16.0,
    seed: int = 13,
) -> dict[str, Any]:
    """Synthesize realistic 3-channel emergent T-phase recordings on a hydrophone triad.

    Generates a band-limited (4-30 Hz) spindle-shaped T-phase envelope delayed across the
    three sensors by exact plane-wave travel times t_i = r_i . s, plus uncorrelated colored
    ambient ocean noise.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * fs_hz))
    t = np.arange(n_samples, dtype=float) / fs_hz

    # Emergent spindle-shaped T-phase envelope peaking near t = 10 s
    t_peak = 0.5 * duration_s
    env = np.exp(-0.5 * ((t - t_peak) / 2.2) ** 2) * (1.0 / (1.0 + np.exp(-(t - (t_peak - 3.0)) / 0.6)))
    raw_carrier = rng.standard_normal(n_samples)
    b, a = butter(4, [4.0 / (0.5 * fs_hz), 30.0 / (0.5 * fs_hz)], btype="band")
    base_sig = filtfilt(b, a, raw_carrier) * env
    base_sig /= np.max(np.abs(base_sig)) + 1e-12

    s_true = back_azimuth_to_slowness(true_baz_deg, c_app_kms)
    delays_s = triad_xy_km @ s_true

    sig_power = float(np.mean(base_sig**2))
    noise_std = np.sqrt(sig_power / (10.0 ** (snr_db / 10.0)))

    waveforms = np.zeros((len(triad_xy_km), n_samples), dtype=float)
    for i, d_s in enumerate(delays_s):
        shifted = _fractional_delay_fft(base_sig, float(d_s), fs_hz)
        noise = filtfilt(b, a, rng.standard_normal(n_samples))
        noise *= noise_std / (np.std(noise) + 1e-12)
        waveforms[i] = shifted + noise

    return {
        "t_s": t,
        "waveforms": waveforms,
        "true_slowness_skm": s_true,
        "true_delays_s": delays_s,
        "true_baz_deg": float(true_baz_deg % 360.0),
        "true_c_app_kms": float(c_app_kms),
        "fs_hz": float(fs_hz),
    }


def _parabolic_xcorr_lag(sig_i: np.ndarray, sig_j: np.ndarray, fs_hz: float, max_lag_s: float) -> float:
    """Estimate sub-sample time lag delta_t_ij = t_j - t_i maximizing cross-correlation."""
    n = len(sig_i)
    nfft = 1 << int(np.ceil(np.log2(2 * n - 1)))
    xi = np.fft.rfft(sig_i - np.mean(sig_i), n=nfft)
    xj = np.fft.rfft(sig_j - np.mean(sig_j), n=nfft)
    # Peak of irfft(xj * conj(xi)) occurs at lag = t_j - t_i
    cc = np.fft.irfft(xj * np.conj(xi), n=nfft)
    max_samples = min(int(np.ceil(max_lag_s * fs_hz)), n - 1)
    pos_lags = np.arange(0, max_samples + 1)
    neg_lags = np.arange(-max_samples, 0)
    lags = np.concatenate([neg_lags, pos_lags])
    cc_win = np.concatenate([cc[nfft - max_samples : nfft], cc[0 : max_samples + 1]])

    idx = int(np.argmax(cc_win))
    frac = 0.0
    if 0 < idx < len(cc_win) - 1:
        y0, y1, y2 = cc_win[idx - 1], cc_win[idx], cc_win[idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            frac = 0.5 * (y0 - y2) / denom
            frac = float(np.clip(frac, -0.5, 0.5))
    return float((lags[idx] + frac) / fs_hz)


def triad_xcorr_tdoa_solve(
    waveforms: np.ndarray,
    triad_xy_km: np.ndarray,
    fs_hz: float,
    *,
    c_min_kms: float = 1.0,
) -> dict[str, Any]:
    """Solve 3-hydrophone triad back-azimuth and apparent velocity via cross-correlation TDOAs.

    Solves the overdetermined pairwise system D @ s = dt (3 pairs, 2 slowness unknowns) by
    ordinary least squares and reports the triangle closure residual:
        closure_s = dt_01 + dt_12 - dt_02.
    """
    n_sta = triad_xy_km.shape[0]
    if n_sta < 3:
        raise ValueError("Triad requires at least 3 hydrophones.")

    pairs = [(i, j) for i in range(n_sta) for j in range(i + 1, n_sta)]
    d_mat = np.zeros((len(pairs), 2), dtype=float)
    dt_obs = np.zeros(len(pairs), dtype=float)

    for k, (i, j) in enumerate(pairs):
        baseline = triad_xy_km[j] - triad_xy_km[i]
        d_mat[k] = baseline
        max_lag = float(np.linalg.norm(baseline)) / c_min_kms + 0.1
        dt_obs[k] = _parabolic_xcorr_lag(waveforms[i], waveforms[j], fs_hz, max_lag)

    s_hat, *_ = np.linalg.lstsq(d_mat, dt_obs, rcond=None)
    s_mag = float(np.linalg.norm(s_hat))
    c_app_hat = 1.0 / s_mag if s_mag > 1e-12 else float("inf")
    baz_hat_deg = float(np.degrees(np.arctan2(-s_hat[0], -s_hat[1])) % 360.0)

    closure_s = float(dt_obs[0] + dt_obs[2] - dt_obs[1]) if n_sta == 3 else float("nan")
    rms_residual_s = float(np.sqrt(np.mean((d_mat @ s_hat - dt_obs) ** 2)))

    return {
        "slowness_skm": s_hat,
        "c_app_kms": c_app_hat,
        "baz_deg": baz_hat_deg,
        "pairs": pairs,
        "tdoa_s": dt_obs,
        "closure_residual_s": closure_s,
        "rms_residual_s": rms_residual_s,
    }


def triad_fk_power_map(
    waveforms: np.ndarray,
    triad_xy_km: np.ndarray,
    fs_hz: float,
    *,
    f_band_hz: tuple[float, float] = (4.0, 20.0),
    s_max_skm: float = 1.05,
    grid_n: int = 121,
) -> dict[str, np.ndarray]:
    """Compute broadband frequency-wavenumber (f-k) delay-and-sum beamformer power in slowness space."""
    n_sta, n_samp = waveforms.shape
    freqs = np.fft.rfftfreq(n_samp, d=1.0 / fs_hz)
    mask = (freqs >= f_band_hz[0]) & (freqs <= f_band_hz[1])
    f_sel = freqs[mask]
    # Subsample frequency bins lightly for fast vectorized evaluation
    step = max(1, len(f_sel) // 90)
    f_sel = f_sel[::step]
    spec = np.fft.rfft(waveforms, axis=1)[:, mask][:, ::step]  # (n_sta, n_f)

    # Cross-spectral density matrix per frequency: R(f) = X(f) X(f)^H
    s_axis = np.linspace(-s_max_skm, s_max_skm, grid_n)
    se_grid, sn_grid = np.meshgrid(s_axis, s_axis)
    s_flat = np.column_stack([se_grid.ravel(), sn_grid.ravel()])  # (n_grid, 2)

    # Delays tau_ik = r_i . s_k  -> shape (n_grid, n_sta)
    tau = s_flat @ triad_xy_km.T
    power = np.zeros(len(s_flat), dtype=float)

    for fi, f_hz in enumerate(f_sel):
        x_f = spec[:, fi]  # (n_sta,)
        # Steering vector a_i = exp(-j 2 pi f tau_i); beamformer output = |a^H x|^2 / N^2
        steer_conj = np.exp(2j * np.pi * f_hz * tau)
        beam = steer_conj @ x_f
        power += np.abs(beam) ** 2

    power /= float(n_sta**2 * max(len(f_sel), 1))
    power_grid = power.reshape((grid_n, grid_n))
    power_norm = power_grid / (np.max(power_grid) + 1e-18)
    return {
        "s_east_skm": se_grid,
        "s_north_skm": sn_grid,
        "power_norm": power_norm,
    }


def compute_azimuthal_gap_deg(
    stations_xy_km: np.ndarray,
    epicenter_xy_km: np.ndarray,
) -> float:
    """Compute the largest station azimuthal gap (deg) around an earthquake epicenter."""
    dx = stations_xy_km[:, 0] - float(epicenter_xy_km[0])
    dy = stations_xy_km[:, 1] - float(epicenter_xy_km[1])
    az = np.sort(np.degrees(np.arctan2(dx, dy)) % 360.0)
    if len(az) < 2:
        return 360.0
    diffs = np.diff(np.append(az, az[0] + 360.0))
    return float(np.max(diffs))


def geiger_locate_2d(
    stations_xy_km: np.ndarray,
    t_p_obs_s: np.ndarray,
    t_s_obs_s: np.ndarray | None = None,
    *,
    vp_kms: float = VP_CRUST_DEFAULT_KMS,
    vs_kms: float = VS_CRUST_DEFAULT_KMS,
    sigma_p_s: float = 0.15,
    sigma_s_s: float = 0.25,
    focal_depth_km: float = 15.0,
    init_model: np.ndarray | None = None,
    damping: float = 1e-4,
    max_iter: int = 30,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """Locate a submarine earthquake (x_e, y_e, t_0) via Geiger's damped weighted least squares.

    Minimizes weighted arrival-time residuals for P (and optional S) picks at fixed focal
    depth z_0, iterating:

        (G^T W G + lambda I) delta_m = G^T W delta_t

    Returns estimated model [x_e, y_e, t_0], 3x3 posterior covariance C_m = (G^T W G)^-1,
    95% horizontal confidence ellipse parameters (semi-major a95, semi-minor b95, angle_deg),
    azimuthal gap, and RMS travel-time residual.
    """
    sta = np.asarray(stations_xy_km, dtype=float)
    tp = np.asarray(t_p_obs_s, dtype=float)
    n_sta = sta.shape[0]
    if n_sta < 3:
        raise ValueError("Need at least 3 stations for 2-D epicenter + origin time inversion.")

    if init_model is None:
        # Start near earliest-arriving station
        i0 = int(np.argmin(tp))
        m = np.array([sta[i0, 0] - 20.0, sta[i0, 1], float(tp[i0]) - 5.0], dtype=float)
    else:
        m = np.array(init_model, dtype=float).copy()

    use_s = t_s_obs_s is not None
    ts = np.asarray(t_s_obs_s, dtype=float) if use_s else None

    weights = np.full(n_sta, 1.0 / (sigma_p_s**2), dtype=float)
    if use_s:
        weights = np.concatenate([weights, np.full(n_sta, 1.0 / (sigma_s_s**2), dtype=float)])
    w_mat = np.diag(weights)

    n_iter = 0
    g_mat = np.zeros((len(weights), 3), dtype=float)
    res = np.zeros(len(weights), dtype=float)

    for k in range(1, max_iter + 1):
        n_iter = k
        dx = m[0] - sta[:, 0]
        dy = m[1] - sta[:, 1]
        dist = np.sqrt(dx**2 + dy**2 + focal_depth_km**2)

        t_p_pred = m[2] + dist / vp_kms
        res_p = tp - t_p_pred
        g_p = np.column_stack([dx / (vp_kms * dist), dy / (vp_kms * dist), np.ones(n_sta)])

        if use_s and ts is not None:
            t_s_pred = m[2] + dist / vs_kms
            res_s = ts - t_s_pred
            g_s = np.column_stack([dx / (vs_kms * dist), dy / (vs_kms * dist), np.ones(n_sta)])
            g_mat = np.vstack([g_p, g_s])
            res = np.concatenate([res_p, res_s])
        else:
            g_mat = g_p
            res = res_p

        gtwg = g_mat.T @ w_mat @ g_mat
        rhs = g_mat.T @ (weights * res)
        dm = np.linalg.solve(gtwg + damping * np.eye(3), rhs)
        m = m + dm
        if float(np.linalg.norm(dm)) < tol:
            break

    # Final exact Jacobian and posterior covariance at convergence
    dx = m[0] - sta[:, 0]
    dy = m[1] - sta[:, 1]
    dist = np.sqrt(dx**2 + dy**2 + focal_depth_km**2)
    g_p = np.column_stack([dx / (vp_kms * dist), dy / (vp_kms * dist), np.ones(n_sta)])
    res_p = tp - (m[2] + dist / vp_kms)
    if use_s and ts is not None:
        g_s = np.column_stack([dx / (vs_kms * dist), dy / (vs_kms * dist), np.ones(n_sta)])
        g_mat = np.vstack([g_p, g_s])
        res = np.concatenate([res_p, ts - (m[2] + dist / vs_kms)])
    else:
        g_mat = g_p
        res = res_p

    cov_3d = np.linalg.inv(g_mat.T @ w_mat @ g_mat)
    cov_xy = cov_3d[:2, :2]
    eigvals, eigvecs = np.linalg.eigh(cov_xy)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    semi_major_95_km = float(np.sqrt(CHI2_2DOF_95 * eigvals[0]))
    semi_minor_95_km = float(np.sqrt(CHI2_2DOF_95 * eigvals[1]))
    ellipse_angle_deg = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
    ellipse_area_95_km2 = float(np.pi * semi_major_95_km * semi_minor_95_km)
    az_gap_deg = compute_azimuthal_gap_deg(sta, m[:2])

    return {
        "epicenter_xy_km": m[:2].copy(),
        "t0_s": float(m[2]),
        "cov_3d": cov_3d,
        "cov_xy": cov_xy,
        "semi_major_95_km": semi_major_95_km,
        "semi_minor_95_km": semi_minor_95_km,
        "ellipse_angle_deg": ellipse_angle_deg,
        "ellipse_area_95_km2": ellipse_area_95_km2,
        "azimuthal_gap_deg": az_gap_deg,
        "rms_residual_s": float(np.sqrt(np.mean(res**2))),
        "iterations": n_iter,
    }


def build_subduction_benchmark() -> dict[str, Any]:
    """Construct canonical offshore subduction-zone benchmark comparing Land-only vs Land+OBS.

    Uses P-wave first arrivals with realistic regional pick + unmodeled oceanic-crust
    travel-time uncertainty (sigma_P = 0.50 s), capturing the severe offshore-normal
    trade-off between epicenter and origin time when azimuthal gap exceeds 180 deg.
    Also evaluates the Land-only P+S solution (sigma_S = 0.85 s) to quantify how S-P
    differential times partially mitigate one-sided geometry.
    """
    true_epi = np.array([-80.0, 0.0], dtype=float)
    true_t0 = 10.0
    focal_depth = 15.0
    vp = VP_CRUST_DEFAULT_KMS
    vs = VS_CRUST_DEFAULT_KMS
    sigma_p = 0.50
    sigma_s = 0.85

    # Six coastal/inland stations on the right (x >= 6 km)
    land_sta = np.array(
        [
            [10.0, -95.0],
            [16.0, -52.0],
            [8.0, -12.0],
            [12.0, 26.0],
            [24.0, 68.0],
            [38.0, 102.0],
        ],
        dtype=float,
    )
    # Three seafloor OBS stations seaward of the trench/epicenter (x < -125 km)
    obs_sta = np.array(
        [
            [-140.0, -58.0],
            [-162.0, 6.0],
            [-138.0, 68.0],
        ],
        dtype=float,
    )
    combined_sta = np.vstack([land_sta, obs_sta])

    def _exact_times(sta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dist = np.sqrt((sta[:, 0] - true_epi[0]) ** 2 + (sta[:, 1] - true_epi[1]) ** 2 + focal_depth**2)
        return true_t0 + dist / vp, true_t0 + dist / vs

    tp_land, ts_land = _exact_times(land_sta)
    tp_comb, ts_comb = _exact_times(combined_sta)

    sol_land = geiger_locate_2d(
        land_sta, tp_land, None, vp_kms=vp, vs_kms=vs, sigma_p_s=sigma_p,
        focal_depth_km=focal_depth, init_model=np.array([-55.0, 15.0, 8.0]),
    )
    sol_land_ps = geiger_locate_2d(
        land_sta, tp_land, ts_land, vp_kms=vp, vs_kms=vs, sigma_p_s=sigma_p, sigma_s_s=sigma_s,
        focal_depth_km=focal_depth, init_model=np.array([-55.0, 15.0, 8.0]),
    )
    sol_comb = geiger_locate_2d(
        combined_sta, tp_comb, None, vp_kms=vp, vs_kms=vs, sigma_p_s=sigma_p,
        focal_depth_km=focal_depth, init_model=np.array([-55.0, 15.0, 8.0]),
    )

    # Monte Carlo realization cloud (140 noisy pick realizations)
    rng = np.random.default_rng(2026)
    n_mc = 140
    mc_land = np.zeros((n_mc, 2), dtype=float)
    mc_comb = np.zeros((n_mc, 2), dtype=float)
    for k in range(n_mc):
        np_err = rng.normal(0.0, sigma_p, size=len(combined_sta))
        r_l = geiger_locate_2d(
            land_sta, tp_land + np_err[: len(land_sta)], None,
            vp_kms=vp, vs_kms=vs, sigma_p_s=sigma_p,
            focal_depth_km=focal_depth, init_model=np.array([-70.0, 5.0, 9.0]),
        )
        r_c = geiger_locate_2d(
            combined_sta, tp_comb + np_err, None,
            vp_kms=vp, vs_kms=vs, sigma_p_s=sigma_p,
            focal_depth_km=focal_depth, init_model=np.array([-70.0, 5.0, 9.0]),
        )
        mc_land[k] = r_l["epicenter_xy_km"]
        mc_comb[k] = r_c["epicenter_xy_km"]

    return {
        "true_epicenter_xy_km": true_epi,
        "true_t0_s": true_t0,
        "focal_depth_km": focal_depth,
        "sigma_p_s": sigma_p,
        "sigma_s_s": sigma_s,
        "land_stations_xy_km": land_sta,
        "obs_stations_xy_km": obs_sta,
        "combined_stations_xy_km": combined_sta,
        "sol_land": sol_land,
        "sol_land_ps": sol_land_ps,
        "sol_combined": sol_comb,
        "mc_land": mc_land,
        "mc_combined": mc_comb,
    }


def generate_figure(output_path: Path) -> dict[str, Any]:
    """Generate the three-panel Chapter 13 figure and return diagnostic metrics."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Panel (a) data: travel-time race
    r_km = np.linspace(0.0, 3000.0, 601)
    tt = travel_time_race(r_km)
    tt_2000 = travel_time_race(2000.0)
    theta_crit = critical_grazing_angle_deg(1.50, 6.00)

    # Panel (b) data: 2.0 km CTBTO IMS hydrophone triad
    triad_xy = make_equilateral_triad_km(2.0)
    sim = simulate_triad_tphase(triad_xy, true_baz_deg=235.0, c_app_kms=1.48, snr_db=16.0, seed=13)
    sol_triad = triad_xcorr_tdoa_solve(sim["waveforms"], triad_xy, sim["fs_hz"])
    fk = triad_fk_power_map(sim["waveforms"], triad_xy, sim["fs_hz"], f_band_hz=(4.0, 18.0), grid_n=121)

    # Panel (c) data: Geiger's method azimuthal gap comparison
    bench = build_subduction_benchmark()

    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "legend.fontsize": 7.6,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.6), dpi=250)
    fig.subplots_adjust(left=0.050, right=0.985, top=0.88, bottom=0.125, wspace=0.28)

    # ------------------------------------------------------------------
    # Panel (a): Travel-Time Race (Solid-Earth P/S/Rayleigh vs. SOFAR T)
    # ------------------------------------------------------------------
    ax = axes[0]
    ax.plot(r_km, tt["t_p_s"] / 60.0, color="#1f77b4", lw=2.2, label="P wave (6.5–8.1 km/s)")
    ax.plot(r_km, tt["t_s_s"] / 60.0, color="#ff7f0e", lw=2.2, label="S wave (3.8–4.6 km/s)")
    ax.plot(r_km, tt["t_rayleigh_s"] / 60.0, color="#2ca02c", lw=1.8, ls="--", label="Rayleigh (3.85 km/s)")
    ax.plot(r_km, tt["t_tphase_s"] / 60.0, color="#d62728", lw=2.5, label="SOFAR T-phase (1.48 km/s)")

    # Highlight 2000 km race benchmark
    ax.axvline(2000.0, color="#555555", ls=":", lw=1.1)
    tp_2k_m = float(tt_2000["t_p_s"]) / 60.0
    ts_2k_m = float(tt_2000["t_s_s"]) / 60.0
    tt_2k_m = float(tt_2000["t_tphase_s"]) / 60.0
    ax.scatter([2000.0, 2000.0, 2000.0], [tp_2k_m, ts_2k_m, tt_2k_m], color=["#1f77b4", "#ff7f0e", "#d62728"], s=38, zorder=5)

    ax.annotate(
        f"2,000 km: P = {tp_2k_m:.1f} min",
        xy=(2000.0, tp_2k_m),
        xytext=(1060.0, 1.3),
        fontsize=8.0,
        color="#1f77b4",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#1f77b4", "lw": 1.1},
    )
    ax.annotate(
        f"T-phase = {tt_2k_m:.1f} min\n(+{tt_2k_m - tp_2k_m:.1f} min lag;\n1/r SOFAR duct)",
        xy=(2000.0, tt_2k_m),
        xytext=(1560.0, 14.3),
        fontsize=7.9,
        color="#b2182b",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.32", "fc": "#fff5f5", "ec": "#d62728", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.2},
    )
    ax.text(
        0.035,
        0.50,
        f"Flat seabed Snell limit:\n$\\theta_{{\\mathrm{{graz}}}} \\geq {theta_crit:.1f}^\\circ$ ($v_p=6\\,\\mathrm{{km/s}}$)\nvs. SOFAR trap $\\lesssim 12^\\circ$\n$\\Rightarrow$ Slope or scattering req.",
        transform=ax.transAxes,
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.32", "fc": "#f8f9fa", "ec": "#888888", "alpha": 0.94},
    )

    ax.set_xlim(0, 3000)
    ax.set_ylim(0, 36.5)
    ax.set_xlabel("Epicentral Distance (km)")
    ax.set_ylabel("Arrival Time Since Origin (min)")
    ax.set_title("(a) Solid-Earth vs. SOFAR T-Phase Race")
    ax.grid(True, ls=":", alpha=0.55)
    ax.legend(loc="upper left", framealpha=0.94)

    # ------------------------------------------------------------------
    # Panel (b): 3-Hydrophone Triad f-k Beamformer & TDOA Solution
    # ------------------------------------------------------------------
    ax = axes[1]
    cf = ax.contourf(
        fk["s_east_skm"],
        fk["s_north_skm"],
        fk["power_norm"],
        levels=np.linspace(0.0, 1.0, 21),
        cmap="viridis",
    )
    cbar = fig.colorbar(cf, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label("Normalized f-k Power", fontsize=8.3)

    # SOFAR reference slowness circle |s| = 1 / 1.48 s/km
    phi = np.linspace(0.0, 2.0 * np.pi, 240)
    s_sofar = 1.0 / C_SOFAR_DEFAULT_KMS
    ax.plot(
        s_sofar * np.cos(phi),
        s_sofar * np.sin(phi),
        color="#00e5ff",
        ls="--",
        lw=1.5,
        label=r"$c_{\mathrm{SOFAR}} = 1.48\;\mathrm{km\,s^{-1}}$",
    )

    s_true = sim["true_slowness_skm"]
    s_hat = sol_triad["slowness_skm"]
    ax.scatter([s_true[0]], [s_true[1]], s=100, facecolors="none", edgecolors="#ffeb3b", lw=2.0, zorder=6, label="True slowness")
    ax.scatter([s_hat[0]], [s_hat[1]], s=54, marker="x", color="#ff3d00", lw=2.1, zorder=7, label="Xcorr TDOA fix")

    # Draw arrival back-azimuth arrow pointing from origin toward source direction
    baz_rad = np.radians(sol_triad["baz_deg"])
    ax.annotate(
        "",
        xy=(0.82 * np.sin(baz_rad), 0.82 * np.cos(baz_rad)),
        xytext=(0.0, 0.0),
        arrowprops={"arrowstyle": "->", "color": "#ffeb3b", "lw": 1.8},
    )
    ax.text(
        -0.17,
        -0.44,
        f"BAZ = {sol_triad['baz_deg']:.1f}$^\\circ$",
        color="#ffeb3b",
        fontsize=8.1,
        fontweight="bold",
        ha="left",
        bbox={"boxstyle": "round,pad=0.18", "fc": "#1a2332", "ec": "#ffeb3b", "alpha": 0.78},
    )

    ax.axhline(0.0, color="#ffffff", lw=0.6, alpha=0.45)
    ax.axvline(0.0, color="#ffffff", lw=0.6, alpha=0.45)
    ax.text(
        0.03,
        0.03,
        (
            f"2.0 km Equilateral Triad (SNR 16 dB)\n"
            f"True BAZ: {sim['true_baz_deg']:.1f}$^\\circ$, Est: {sol_triad['baz_deg']:.2f}$^\\circ$\n"
            f"Est $c_{{\\mathrm{{app}}}}$: {sol_triad['c_app_kms']:.3f} km/s\n"
            f"Closure $|\\epsilon|$: {abs(sol_triad['closure_residual_s'])*1e3:.2f} ms"
        ),
        transform=ax.transAxes,
        fontsize=7.3,
        color="#111111",
        bbox={"boxstyle": "round,pad=0.30", "fc": "#ffffff", "ec": "#333333", "alpha": 0.92},
    )

    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"East Slowness $s_E$ ($\mathrm{s\,km^{-1}}$)")
    ax.set_ylabel(r"North Slowness $s_N$ ($\mathrm{s\,km^{-1}}$)")
    ax.set_title("(b) CTBTO Triad f-k Power & TDOA Fix")
    ax.legend(loc="upper left", framealpha=0.92, facecolor="#1f2937", labelcolor="white", edgecolor="#9ca3af")

    # ------------------------------------------------------------------
    # Panel (c): Geiger's Method Azimuthal Gap Collapse (Land vs Land+OBS)
    # ------------------------------------------------------------------
    ax = axes[2]
    # Shade ocean (x < 0) and continental land (x >= 0)
    ax.axvspan(-190, 0, color="#e8f3fb", alpha=0.78, zorder=0)
    ax.axvspan(0, 65, color="#f2eadc", alpha=0.88, zorder=0)
    ax.axvline(0.0, color="#6d4c41", lw=1.4, ls="-", zorder=1)
    ax.text(-183, 114, "Offshore / Trench", fontsize=7.9, color="#1b4f72", fontweight="bold")
    ax.text(5, 114, "Coast / Land", fontsize=7.9, color="#5d4037", fontweight="bold")

    land_sta = bench["land_stations_xy_km"]
    obs_sta = bench["obs_stations_xy_km"]
    true_epi = bench["true_epicenter_xy_km"]
    sol_l = bench["sol_land"]
    sol_l_ps = bench["sol_land_ps"]
    sol_c = bench["sol_combined"]

    # Monte Carlo clouds
    ax.scatter(
        bench["mc_land"][:, 0], bench["mc_land"][:, 1],
        s=13, color="#d95f02", alpha=0.38, label="Land-only MC (P)", zorder=2,
    )
    ax.scatter(
        bench["mc_combined"][:, 0], bench["mc_combined"][:, 1],
        s=13, color="#1b9e77", alpha=0.50, label="Land+OBS MC (P)", zorder=3,
    )

    # 95% confidence ellipses
    ell_land = Ellipse(
        xy=true_epi,
        width=2.0 * sol_l["semi_major_95_km"],
        height=2.0 * sol_l["semi_minor_95_km"],
        angle=sol_l["ellipse_angle_deg"],
        facecolor="#d95f02",
        alpha=0.18,
        edgecolor="#b34700",
        lw=2.2,
        ls="-",
        label=f"Land 95% (gap {sol_l['azimuthal_gap_deg']:.0f}$^\\circ$)",
        zorder=4,
    )
    ell_comb = Ellipse(
        xy=true_epi,
        width=2.0 * sol_c["semi_major_95_km"],
        height=2.0 * sol_c["semi_minor_95_km"],
        angle=sol_c["ellipse_angle_deg"],
        facecolor="#1b9e77",
        alpha=0.30,
        edgecolor="#0b5345",
        lw=2.2,
        ls="-",
        label=f"Land+OBS 95% (gap {sol_c['azimuthal_gap_deg']:.0f}$^\\circ$)",
        zorder=5,
    )
    ax.add_patch(ell_land)
    ax.add_patch(ell_comb)

    # Stations and true epicenter
    ax.scatter(land_sta[:, 0], land_sta[:, 1], marker="^", s=64, color="#4e342e", edgecolor="white", lw=0.6, zorder=6, label="Land stations (6)")
    ax.scatter(obs_sta[:, 0], obs_sta[:, 1], marker="s", s=58, color="#00695c", edgecolor="white", lw=0.6, zorder=6, label="Seafloor OBS (3)")
    ax.scatter([true_epi[0]], [true_epi[1]], marker="*", s=155, color="#c62828", edgecolor="white", lw=0.7, zorder=7, label="True epicenter")

    area_ratio = sol_l["ellipse_area_95_km2"] / sol_c["ellipse_area_95_km2"]
    ax.text(
        0.025,
        0.025,
        (
            f"P-arrival $\\sigma_P = {bench['sigma_p_s']:.2f}$ s (1-D + pick):\n"
            f"Land-only: $a_{{95}}={sol_l['semi_major_95_km']:.1f}$ km, $b_{{95}}={sol_l['semi_minor_95_km']:.1f}$ km\n"
            f"Land+OBS:  $a_{{95}}={sol_c['semi_major_95_km']:.1f}$ km, $b_{{95}}={sol_c['semi_minor_95_km']:.1f}$ km\n"
            f"95% ellipse area shrinkage: {area_ratio:.1f}x"
        ),
        transform=ax.transAxes,
        fontsize=7.1,
        bbox={"boxstyle": "round,pad=0.28", "fc": "#ffffff", "ec": "#444444", "alpha": 0.93},
    )

    ax.set_xlim(-190, 65)
    ax.set_ylim(-130, 128)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("East Distance from Coast (km)")
    ax.set_ylabel("North Distance Along Strike (km)")
    ax.set_title("(c) Geiger Inversion & Azimuthal Gap Collapse")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 0.92), fontsize=6.7, framealpha=0.94, ncol=1)

    fig.suptitle(
        "Submarine Earthquakes, Hydroacoustic T-Phase Triads, and Offshore Epicenter Localization",
        fontsize=12.0,
        fontweight="bold",
        y=0.965,
    )
    fig.savefig(output_path, dpi=250)
    plt.close(fig)

    return {
        "theta_crit_deg": theta_crit,
        "tt_2000": tt_2000,
        "triad_solution": sol_triad,
        "land_solution": sol_l,
        "land_ps_solution": sol_l_ps,
        "combined_solution": sol_c,
        "area_shrinkage_ratio": area_ratio,
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    fig_path = repo_root / "figures" / "fig13_tphase_triad_and_localization.png"
    res = generate_figure(fig_path)

    t2k = res["tt_2000"]
    tri = res["triad_solution"]
    sl = res["land_solution"]
    slps = res["land_ps_solution"]
    sc = res["combined_solution"]

    print(f"Generated {fig_path}")
    print(f"  Flat-seafloor critical grazing angle (c_w=1.5, v_p=6.0 km/s): {res['theta_crit_deg']:.2f} deg")
    print(
        f"  2000 km race: P={t2k['t_p_s']:.1f} s ({t2k['t_p_s']/60:.2f} min), "
        f"S={t2k['t_s_s']:.1f} s ({t2k['t_s_s']/60:.2f} min), "
        f"T={t2k['t_tphase_s']:.1f} s ({t2k['t_tphase_s']/60:.2f} min)"
    )
    print(
        f"  Triad TDOA fix (true BAZ=235.0 deg, c=1.480 km/s): "
        f"BAZ={tri['baz_deg']:.3f} deg, c_app={tri['c_app_kms']:.4f} km/s, "
        f"closure={tri['closure_residual_s']*1e3:.3f} ms"
    )
    print(
        f"  Land-only (P) Geiger:   gap={sl['azimuthal_gap_deg']:.1f} deg, "
        f"a95={sl['semi_major_95_km']:.2f} km, b95={sl['semi_minor_95_km']:.2f} km, "
        f"area={sl['ellipse_area_95_km2']:.1f} km^2"
    )
    print(
        f"  Land-only (P+S) Geiger: gap={slps['azimuthal_gap_deg']:.1f} deg, "
        f"a95={slps['semi_major_95_km']:.2f} km, b95={slps['semi_minor_95_km']:.2f} km, "
        f"area={slps['ellipse_area_95_km2']:.1f} km^2"
    )
    print(
        f"  Land+OBS (P) Geiger:    gap={sc['azimuthal_gap_deg']:.1f} deg, "
        f"a95={sc['semi_major_95_km']:.2f} km, b95={sc['semi_minor_95_km']:.2f} km, "
        f"area={sc['ellipse_area_95_km2']:.1f} km^2, shrinkage={res['area_shrinkage_ratio']:.2f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
