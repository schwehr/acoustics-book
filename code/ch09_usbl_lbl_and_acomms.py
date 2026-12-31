#!/usr/bin/env python3
"""Chapter 9 computational demonstrations: LBL/USBL positioning and underwater acoustic communications.

Generates one publication-quality three-panel figure in ``figures/``:
``fig09_lbl_usbl_gdop_and_janus.png``:
  (a) 4-beacon Long Baseline (LBL) seafloor network (1 km x 1 km square at 1000 m depth,
      vehicle operating at 800 m depth / 200 m altitude) Horizontal Dilution of Precision (HDOP)
      contour map showing the low-HDOP sweet spot inside the array versus rapid geometric
      degradation outside, overlaid with an example nonlinear least-squares (NLLS) fix.
  (b) Ultra-Short Baseline (USBL) position error versus slant range (50 m to 5 km) comparing
      three attitude-sensor grades (0.01 deg fiber-optic INS, 0.10 deg survey MRU, and 0.50 deg
      low-cost MEMS AHRS) against a depth-independent LBL range-only error floor.
  (c) Underwater Acoustic Communications (ACOMMS) data-rate versus range trade space (0.1 to
      100 km) contrasting NATO ANEP-87 JANUS (80 bps), FH-FSK/DSSS, Sweep-Spread Carrier (S2C),
      coherent PSK + adaptive DFE, and multicarrier OFDM against the canonical 40 km*kbps
      range-rate frontier and an Acoustic-vs-RF Doppler-spread comparison callout.

Uses only Python stdlib + numpy + scipy + matplotlib (fully offline).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.optimize import least_squares

C_SOUND_DEFAULT = 1500.0  # Nominal seawater sound speed (m/s)
C_LIGHT_VACUUM = 299_792_458.0  # Speed of light in vacuum (m/s)


def _maybe_scalar(val: np.ndarray, inputs: tuple[Any, ...]) -> float | np.ndarray:
    """Return a Python float if all inputs were scalars, else a float ndarray."""
    if all(np.isscalar(x) for x in inputs):
        return float(np.asarray(val).item())
    return np.asarray(val, dtype=float)


def _francois_garrison_alpha_db_per_km(
    f_hz: float | np.ndarray,
    temp_c: float = 10.0,
    salinity_psu: float = 35.0,
    depth_m: float = 100.0,
    ph: float = 8.0,
) -> float | np.ndarray:
    """Compute seawater acoustic absorption (dB/km) via Francois & Garrison (1982).

    Parameters
    ----------
    f_hz : float or ndarray
        Acoustic frequency in Hz (must be > 0).
    temp_c : float, optional
        Water temperature in deg C (default 10.0).
    salinity_psu : float, optional
        Practical salinity in PSU (default 35.0).
    depth_m : float, optional
        Water depth in m (default 100.0).
    ph : float, optional
        Seawater pH (default 8.0).

    Returns
    -------
    float or ndarray
        Acoustic attenuation coefficient alpha in dB/km.
    """
    f_arr = np.asarray(f_hz, dtype=float)
    if np.any(f_arr <= 0.0):
        raise ValueError("Frequency f_hz must be strictly positive.")
    f_khz = f_arr / 1000.0
    t = float(temp_c)
    s = float(salinity_psu)
    z = float(depth_m)

    # Approximate sound speed for boric-acid term (Francois & Garrison 1982)
    c = 1412.0 + 3.21 * t + 1.19 * s + 0.0167 * z

    # Boric acid relaxation
    a1 = (8.86 / c) * (10.0 ** (0.78 * ph - 5.0))
    p1 = 1.0
    f1 = 2.8 * np.sqrt(s / 35.0) * (10.0 ** (4.0 - 1245.0 / (t + 273.0)))

    # Magnesium sulfate relaxation
    a2 = 21.44 * (s / c) * (1.0 + 0.025 * t)
    p2 = 1.0 - 1.37e-4 * z + 6.2e-9 * (z**2)
    f2 = (8.17 * (10.0 ** (8.0 - 1990.0 / (t + 273.0)))) / (1.0 + 0.0018 * (s - 35.0))

    # Pure water viscosity
    if t <= 20.0:
        a3 = 4.937e-4 - 2.59e-5 * t + 9.11e-7 * (t**2) - 1.50e-8 * (t**3)
    else:
        a3 = 3.964e-4 - 1.146e-5 * t + 1.45e-7 * (t**2) - 6.5e-10 * (t**3)
    p3 = 1.0 - 3.83e-5 * z + 4.9e-10 * (z**2)

    alpha = (
        (a1 * p1 * f1 * f_khz**2) / (f1**2 + f_khz**2)
        + (a2 * p2 * f2 * f_khz**2) / (f2**2 + f_khz**2)
        + a3 * p3 * (f_khz**2)
    )
    return _maybe_scalar(alpha, (f_hz,))


def lbl_gdop(
    beacons_xyz: np.ndarray,
    target_xyz: np.ndarray,
    *,
    include_clock_bias: bool = False,
) -> dict[str, float]:
    """Compute Dilution of Precision (GDOP, HDOP, VDOP) for an LBL beacon network.

    For standard two-way travel time (TWTT) LBL positioning, clock bias cancels at the
    interrogator and the state vector is 3-D position (x, y, z). The linearized design
    matrix H has rows equal to unit line-of-sight vectors from each beacon to the target:

        H_i = (p - b_i) / ||p - b_i||

    and the cofactor matrix is Q = (H^T H)^{-1}. Setting ``include_clock_bias=True``
    appends a column of ones to H to model one-way travel time (OWTT) pseudorange
    localization (requiring >= 4 beacons).

    Parameters
    ----------
    beacons_xyz : array_like, shape (N, 3)
        Seafloor transponder coordinates [x, y, z] in meters.
    target_xyz : array_like, shape (3,)
        Target (vehicle) coordinates [x, y, z] in meters.
    include_clock_bias : bool, optional
        If True, compute 4-state OWTT geometry including range-equivalent clock bias
        (default False for TWTT LBL).

    Returns
    -------
    dict of str to float
        Dictionary containing ``gdop``, ``pdop``, ``hdop``, ``vdop``, ``edop``,
        ``ndop``, ``tdop``, and ``cond`` (condition number of H).
    """
    beacons = np.asarray(beacons_xyz, dtype=float)
    target = np.asarray(target_xyz, dtype=float).reshape(3)
    if beacons.ndim != 2 or beacons.shape[1] != 3:
        raise ValueError("beacons_xyz must have shape (N, 3).")
    min_beacons = 4 if include_clock_bias else 3
    if beacons.shape[0] < min_beacons:
        raise ValueError(f"At least {min_beacons} beacons are required.")

    diffs = target[None, :] - beacons
    dists = np.linalg.norm(diffs, axis=1)
    if np.any(dists < 1e-9):
        raise ValueError("target_xyz coincides with a beacon position.")

    h_mat = diffs / dists[:, None]
    if include_clock_bias:
        h_mat = np.hstack([h_mat, np.ones((beacons.shape[0], 1), dtype=float)])

    hth = h_mat.T @ h_mat
    cond = float(np.linalg.cond(h_mat))
    if np.linalg.matrix_rank(hth) < hth.shape[0] or cond > 1e12:
        return {
            "gdop": float("inf"),
            "pdop": float("inf"),
            "hdop": float("inf"),
            "vdop": float("inf"),
            "edop": float("inf"),
            "ndop": float("inf"),
            "tdop": float("inf") if include_clock_bias else 0.0,
            "cond": cond,
        }

    q_mat = np.linalg.inv(hth)
    q_diag = np.maximum(np.diag(q_mat), 0.0)
    edop = float(np.sqrt(q_diag[0]))
    ndop = float(np.sqrt(q_diag[1]))
    vdop = float(np.sqrt(q_diag[2]))
    hdop = float(np.sqrt(q_diag[0] + q_diag[1]))
    pdop = float(np.sqrt(q_diag[0] + q_diag[1] + q_diag[2]))
    tdop = float(np.sqrt(q_diag[3])) if include_clock_bias else 0.0
    gdop = float(np.sqrt(pdop**2 + tdop**2))
    return {
        "gdop": gdop,
        "pdop": pdop,
        "hdop": hdop,
        "vdop": vdop,
        "edop": edop,
        "ndop": ndop,
        "tdop": tdop,
        "cond": cond,
    }


def lbl_trilaterate_nlls(
    beacons_xyz: np.ndarray,
    ranges: np.ndarray,
    initial_xyz: np.ndarray,
    *,
    sigma_r: float | np.ndarray = 1.0,
    max_nfev: int = 200,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Solve 3-D Long Baseline (LBL) range trilateration via nonlinear least squares.

    Minimizes the weighted sum of squared slant-range residuals:

        J(p) = sum_i ((||p - b_i|| - r_i) / sigma_{r,i})^2

    using MINPACK Levenberg-Marquardt nonlinear least-squares optimization with exact analytic
    Jacobian.

    Parameters
    ----------
    beacons_xyz : array_like, shape (N, 3)
        Known beacon coordinates [x, y, z] in meters (N >= 3).
    ranges : array_like, shape (N,)
        Measured slant ranges r_i in meters (strictly positive).
    initial_xyz : array_like, shape (3,)
        Initial position estimate [x0, y0, z0] in meters. For coplanar seafloor
        beacons, ``initial_xyz[2]`` selects which side (above vs. below seabed) of the
        mirror ambiguity the solver converges to.
    sigma_r : float or array_like, optional
        Range measurement 1-sigma uncertainty in meters (default 1.0).
    max_nfev : int, optional
        Maximum function evaluations (default 200).
    tol : float, optional
        Convergence tolerance for ftol, xtol, and gtol (default 1e-12).

    Returns
    -------
    dict of str to Any
        Dictionary with keys ``position_xyz`` (ndarray shape (3,)), ``residuals_m``
        (ndarray shape (N,)), ``rms_residual_m`` (float), ``covariance`` (ndarray
        shape (3, 3)), ``gdop``, ``hdop``, ``vdop``, ``nfev`` (int), and
        ``converged`` (bool).
    """
    beacons = np.asarray(beacons_xyz, dtype=float)
    r_meas = np.asarray(ranges, dtype=float).reshape(-1)
    p0 = np.asarray(initial_xyz, dtype=float).reshape(3)

    if beacons.ndim != 2 or beacons.shape[1] != 3:
        raise ValueError("beacons_xyz must have shape (N, 3).")
    if beacons.shape[0] < 3:
        raise ValueError("At least 3 beacons are required for 3-D trilateration.")
    if r_meas.shape[0] != beacons.shape[0]:
        raise ValueError("ranges must have the same length as beacons_xyz.")
    if np.any(r_meas <= 0.0):
        raise ValueError("All measured ranges must be strictly positive.")

    sig = np.broadcast_to(np.asarray(sigma_r, dtype=float), r_meas.shape)
    if np.any(sig <= 0.0):
        raise ValueError("sigma_r must be strictly positive.")

    def _residual(p: np.ndarray) -> np.ndarray:
        dists = np.linalg.norm(p[None, :] - beacons, axis=1)
        return (dists - r_meas) / sig

    def _jacobian(p: np.ndarray) -> np.ndarray:
        diffs = p[None, :] - beacons
        dists = np.maximum(np.linalg.norm(diffs, axis=1), 1e-12)
        return (diffs / dists[:, None]) / sig[:, None]

    res = least_squares(
        _residual,
        p0,
        jac=_jacobian,
        method="lm",
        ftol=tol,
        xtol=tol,
        gtol=tol,
        max_nfev=max_nfev,
    )

    p_est = np.asarray(res.x, dtype=float)
    raw_res = np.linalg.norm(p_est[None, :] - beacons, axis=1) - r_meas
    rms_res = float(np.sqrt(np.mean(raw_res**2)))

    j_weighted = _jacobian(p_est)
    jtj = j_weighted.T @ j_weighted
    cov = np.linalg.inv(jtj) if np.linalg.matrix_rank(jtj) == 3 else np.full((3, 3), np.nan)
    dops = lbl_gdop(beacons, p_est, include_clock_bias=False)

    return {
        "position_xyz": p_est,
        "residuals_m": raw_res,
        "rms_residual_m": rms_res,
        "covariance": cov,
        "gdop": dops["gdop"],
        "hdop": dops["hdop"],
        "vdop": dops["vdop"],
        "nfev": int(res.nfev),
        "converged": bool(res.success),
    }


def usbl_position_error_m(
    slant_range_m: float | np.ndarray,
    attitude_err_deg: float | np.ndarray,
    range_err_m: float | np.ndarray,
    *,
    bearing_err_deg: float | np.ndarray = 0.0,
) -> float | np.ndarray:
    """Compute 1-sigma USBL position error (m) from slant range, attitude, and range errors.

    Combines cross-range angular error (driven by Motion Reference Unit [MRU] or INS
    attitude/heading error and acoustic phase-bearing uncertainty) in root-sum-square
    with radial slant-range error:

        sigma_pos = sqrt((R * sigma_theta)^2 + sigma_R^2)

    where sigma_theta = sqrt(attitude_err_rad^2 + bearing_err_rad^2).

    Parameters
    ----------
    slant_range_m : float or ndarray
        Slant range R between USBL transceiver and subsea transponder in meters (>= 0).
    attitude_err_deg : float or ndarray
        1-sigma combined attitude/alignment error (MRU roll/pitch/heading or
        transceiver boresight misalignment) in degrees (>= 0).
    range_err_m : float or ndarray
        1-sigma slant-range measurement error in meters (>= 0).
    bearing_err_deg : float or ndarray, optional
        1-sigma acoustic phase-differencing bearing error in degrees (>= 0, default 0.0).

    Returns
    -------
    float or ndarray
        1-sigma RSS position error in meters.
    """
    r_arr = np.asarray(slant_range_m, dtype=float)
    att_arr = np.asarray(attitude_err_deg, dtype=float)
    dr_arr = np.asarray(range_err_m, dtype=float)
    brg_arr = np.asarray(bearing_err_deg, dtype=float)

    if np.any(r_arr < 0.0) or np.any(att_arr < 0.0) or np.any(dr_arr < 0.0) or np.any(brg_arr < 0.0):
        raise ValueError("Slant range, attitude error, bearing error, and range error must be non-negative.")

    theta_rad = np.deg2rad(np.hypot(att_arr, brg_arr))
    pos_err = np.hypot(r_arr * theta_rad, dr_arr)
    return _maybe_scalar(pos_err, (slant_range_m, attitude_err_deg, range_err_m, bearing_err_deg))


def acomms_channel_metrics(
    range_km: float,
    delay_spread_ms: float,
    rel_speed_ms: float,
    f_center_hz: float,
    *,
    c_ms: float = C_SOUND_DEFAULT,
) -> dict[str, float]:
    """Compute fundamental underwater acoustic communications (ACOMMS) channel metrics.

    Evaluates one-way propagation delay, multipath coherence bandwidth, acoustic versus
    radio-frequency (RF) Doppler scale factor, Doppler frequency shift, coherence time,
    Bello channel spread factor, and Francois-Garrison seawater absorption loss.

    Parameters
    ----------
    range_km : float
        Horizontal link distance in kilometers (> 0).
    delay_spread_ms : float
        Multipath delay spread tau_d in milliseconds (> 0).
    rel_speed_ms : float
        Relative radial speed v between transmitter and receiver in m/s (>= 0).
    f_center_hz : float
        Carrier center frequency f_c in Hz (> 0).
    c_ms : float, optional
        Seawater sound speed c in m/s (default 1500.0).

    Returns
    -------
    dict of str to float
        Dictionary of channel physics metrics.
    """
    if range_km <= 0.0 or delay_spread_ms <= 0.0 or f_center_hz <= 0.0 or c_ms <= 0.0:
        raise ValueError("range_km, delay_spread_ms, f_center_hz, and c_ms must be strictly positive.")
    if rel_speed_ms < 0.0:
        raise ValueError("rel_speed_ms must be non-negative.")

    range_m = 1000.0 * float(range_km)
    tau_d_s = 1e-3 * float(delay_spread_ms)
    v = float(rel_speed_ms)
    fc = float(f_center_hz)
    c = float(c_ms)

    prop_delay_s = range_m / c
    rf_prop_delay_s = range_m / C_LIGHT_VACUUM
    coherence_bw_hz = 1.0 / (2.0 * np.pi * tau_d_s)
    doppler_scale = v / c
    rf_doppler_scale = v / C_LIGHT_VACUUM
    doppler_shift_hz = doppler_scale * fc
    coherence_time_s = 0.423 / doppler_shift_hz if doppler_shift_hz > 0.0 else float("inf")
    spread_factor = tau_d_s * doppler_shift_hz

    alpha_db_km = float(_francois_garrison_alpha_db_per_km(fc))
    absorption_loss_db = alpha_db_km * float(range_km)

    return {
        "propagation_delay_s": prop_delay_s,
        "rf_propagation_delay_s": rf_prop_delay_s,
        "delay_spread_s": tau_d_s,
        "coherence_bandwidth_hz": coherence_bw_hz,
        "doppler_scale_factor": doppler_scale,
        "rf_doppler_scale_factor": rf_doppler_scale,
        "doppler_ratio_acoustic_to_rf": C_LIGHT_VACUUM / c,
        "doppler_shift_hz": doppler_shift_hz,
        "coherence_time_s": coherence_time_s,
        "spread_factor": spread_factor,
        "absorption_db_per_km": alpha_db_km,
        "absorption_loss_db": absorption_loss_db,
    }


def janus_packet_duration_s(
    n_chips: int = 176,
    chip_dur_s: float = 0.00625,
    *,
    include_wakeup: bool = False,
    wakeup_gap_s: float = 0.4,
) -> float:
    """Compute NATO ANEP-87 JANUS packet acoustic transmission duration (seconds).

    In the JANUS baseline band (9.44--13.60 kHz, center frequency 11.52 kHz, 26 tones
    spaced by 160 Hz), the chip duration is C_d = 1 / 160 = 0.00625 s (6.25 ms). A
    baseline packet contains a 32-chip fixed acquisition sequence followed by 144 coded
    chips (64 baseline payload bits + 8 convolutional flush bits at code rate 1/2),
    totaling 176 chips (1.100 s). Optional wake-up tones add 3 chips plus a 0.400 s
    silence guard interval.

    Parameters
    ----------
    n_chips : int, optional
        Total number of FH-BFSK chips in the packet (default 176 for baseline packet).
    chip_dur_s : float, optional
        Duration of a single chip in seconds (default 0.00625 s).
    include_wakeup : bool, optional
        If True, add 3 wake-up chips plus ``wakeup_gap_s`` silence (default False).
    wakeup_gap_s : float, optional
        Guard silence between wake-up tones and preamble in seconds (default 0.4 s).

    Returns
    -------
    float
        Total packet acoustic transmission duration in seconds.
    """
    if n_chips <= 0:
        raise ValueError("n_chips must be a positive integer.")
    if chip_dur_s <= 0.0:
        raise ValueError("chip_dur_s must be strictly positive.")
    if wakeup_gap_s < 0.0:
        raise ValueError("wakeup_gap_s must be non-negative.")

    base_dur = float(n_chips) * float(chip_dur_s)
    if include_wakeup:
        return base_dur + 3.0 * float(chip_dur_s) + float(wakeup_gap_s)
    return base_dur


def _compute_dop_grids(
    beacons_xyz: np.ndarray,
    x_vec: np.ndarray,
    y_vec: np.ndarray,
    z_plane: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate TWTT LBL GDOP and HDOP over an (x, y) grid at constant depth z_plane."""
    gdop_grid = np.empty((len(y_vec), len(x_vec)), dtype=float)
    hdop_grid = np.empty((len(y_vec), len(x_vec)), dtype=float)
    for j, y_val in enumerate(y_vec):
        for i, x_val in enumerate(x_vec):
            dops = lbl_gdop(beacons_xyz, np.array([x_val, y_val, z_plane]))
            gdop_grid[j, i] = dops["gdop"]
            hdop_grid[j, i] = dops["hdop"]
    return gdop_grid, hdop_grid


def generate_figure(
    out_path: str | Path = Path(__file__).resolve().parent.parent
    / "figures"
    / "fig09_lbl_usbl_gdop_and_janus.png",
) -> Path:
    """Generate the three-panel Chapter 9 figure and save to ``out_path``."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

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
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.5), dpi=250)
    fig.subplots_adjust(left=0.048, right=0.985, top=0.87, bottom=0.13, wspace=0.27)

    # -------------------------------------------------------------------------
    # Panel (a): 4-beacon LBL GDOP (filled) & HDOP (white contours), 1 km baseline
    # -------------------------------------------------------------------------
    ax_a = axes[0]
    beacons = np.array(
        [
            [-500.0, -500.0, 1000.0],
            [500.0, -500.0, 1000.0],
            [500.0, 500.0, 1000.0],
            [-500.0, 500.0, 1000.0],
        ]
    )
    z_veh = 800.0
    x_m = np.linspace(-1500.0, 1500.0, 121)
    y_m = np.linspace(-1500.0, 1500.0, 121)
    gdop_grid, hdop_grid = _compute_dop_grids(beacons, x_m, y_m, z_veh)

    xx_km, yy_km = np.meshgrid(x_m / 1000.0, y_m / 1000.0)
    gdop_clipped = np.clip(gdop_grid, 2.0, 14.0)
    levels_fill = np.linspace(2.0, 14.0, 25)
    cf = ax_a.contourf(xx_km, yy_km, gdop_clipped, levels=levels_fill, cmap="viridis_r", extend="max")
    cbar = fig.colorbar(cf, ax=ax_a, pad=0.02, fraction=0.046)
    cbar.set_label("TWTT 3-D GDOP (dimensionless)", fontsize=8.5)

    cs_g = ax_a.contour(
        xx_km,
        yy_km,
        gdop_grid,
        levels=[2.5, 4.0, 7.0, 11.0],
        colors="white",
        linewidths=0.95,
        alpha=0.92,
    )
    ax_a.clabel(
        cs_g,
        fmt="GDOP %.1f",
        fontsize=8.0,
        inline=True,
        inline_spacing=3,
        manual=[(-0.68, 0.35), (0.0, 0.92), (0.0, 1.24), (1.02, 0.65)],
    )

    cs_h = ax_a.contour(
        xx_km,
        yy_km,
        hdop_grid,
        levels=[1.5, 2.0],
        colors="#b5651d",
        linestyles=":",
        linewidths=1.35,
        alpha=0.95,
    )
    ax_a.clabel(
        cs_h,
        fmt="HDOP %.1f",
        fontsize=8.0,
        inline=True,
        inline_spacing=3,
        manual=[(0.62, -0.78), (0.15, -1.32)],
    )

    # Array perimeter & beacons
    sq_x = np.array([-0.5, 0.5, 0.5, -0.5, -0.5])
    sq_y = np.array([-0.5, -0.5, 0.5, 0.5, -0.5])
    ax_a.plot(sq_x, sq_y, linestyle="--", color="#ffd166", linewidth=1.6, label="1 km baseline")
    ax_a.scatter(
        beacons[:, 0] / 1000.0,
        beacons[:, 1] / 1000.0,
        marker="^",
        s=85,
        color="#ff595e",
        edgecolor="black",
        linewidth=0.9,
        zorder=6,
        label="LBL transponders (4)",
    )

    # Worked NLLS fix marker inside array
    p_true = np.array([150.0, -100.0, z_veh])
    rng = np.random.default_rng(42)
    r_noisy = np.linalg.norm(p_true[None, :] - beacons, axis=1) + rng.normal(0.0, 0.10, size=4)
    sol = lbl_trilaterate_nlls(beacons, r_noisy, np.array([0.0, 0.0, 750.0]), sigma_r=0.10)
    ax_a.scatter(
        [sol["position_xyz"][0] / 1000.0],
        [sol["position_xyz"][1] / 1000.0],
        marker="o",
        s=55,
        color="white",
        edgecolor="black",
        linewidth=1.1,
        zorder=7,
        label=f"NLLS fix (GDOP={sol['gdop']:.2f})",
    )

    ax_a.annotate(
        "Sweet spot\nGDOP 2.1–2.5\nHDOP 1.0–1.2",
        xy=(0.0, 0.22),
        xytext=(0.0, 0.22),
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#0b2545", edgecolor="none", alpha=0.78),
    )
    ax_a.set_xlim(-1.5, 1.5)
    ax_a.set_ylim(-1.5, 1.5)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_xlabel("East coordinate, $x$ (km)")
    ax_a.set_ylabel("North coordinate, $y$ (km)")
    ax_a.set_title("(a) 4-Beacon LBL GDOP & HDOP (1 km Baseline)")
    ax_a.legend(loc="lower left", framealpha=0.9, fontsize=7.4)

    # -------------------------------------------------------------------------
    # Panel (b): USBL position error vs slant range for 3 attitude grades vs LBL floor
    # -------------------------------------------------------------------------
    ax_b = axes[1]
    r_grid = np.logspace(np.log10(50.0), np.log10(5000.0), 300)
    sigma_r_usbl = 0.05  # 5 cm slant-range precision (wideband USBL)

    err_ins = usbl_position_error_m(r_grid, attitude_err_deg=0.01, range_err_m=sigma_r_usbl)
    err_mru = usbl_position_error_m(r_grid, attitude_err_deg=0.10, range_err_m=sigma_r_usbl)
    err_ahrs = usbl_position_error_m(r_grid, attitude_err_deg=0.50, range_err_m=sigma_r_usbl)

    lbl_hdop_center = lbl_gdop(beacons, np.array([0.0, 0.0, z_veh]))["hdop"]
    lbl_floor = lbl_hdop_center * 0.10  # 10 cm range noise * center HDOP (1.04 -> 0.104 m)

    ax_b.loglog(r_grid, err_ahrs, color="#d62828", linewidth=2.2, label="USBL + MEMS AHRS ($0.50^\\circ$)")
    ax_b.loglog(r_grid, err_mru, color="#f77f00", linewidth=2.2, label="USBL + Survey MRU ($0.10^\\circ$)")
    ax_b.loglog(r_grid, err_ins, color="#1d3557", linewidth=2.2, label="USBL + FOG INS ($0.01^\\circ$)")

    ax_b.axhspan(0.05, 0.30, color="#2a9d8f", alpha=0.16, label="Typical LBL operational band (5–30 cm)")
    ax_b.axhline(
        lbl_floor,
        color="#2a9d8f",
        linestyle="--",
        linewidth=1.8,
        label=f"LBL center floor ({lbl_floor:.2f} m, $\\sigma_r=0.10$ m)",
    )

    # Mark 3000 m reference comparison
    r_ref = 3000.0
    e_ins_3k = float(usbl_position_error_m(r_ref, 0.01, sigma_r_usbl))
    e_mru_3k = float(usbl_position_error_m(r_ref, 0.10, sigma_r_usbl))
    e_ahrs_3k = float(usbl_position_error_m(r_ref, 0.50, sigma_r_usbl))
    ax_b.scatter(
        [r_ref, r_ref, r_ref],
        [e_ins_3k, e_mru_3k, e_ahrs_3k],
        color=["#1d3557", "#f77f00", "#d62828"],
        s=34,
        zorder=6,
    )

    ax_b.annotate(
        f"3 km: {e_ahrs_3k:.1f} m",
        xy=(r_ref, e_ahrs_3k),
        xytext=(920, 34.0),
        fontsize=7.8,
        color="#a4161a",
        arrowprops=dict(arrowstyle="->", color="#d62828", lw=0.9),
    )
    ax_b.annotate(
        f"3 km: {e_mru_3k:.1f} m",
        xy=(r_ref, e_mru_3k),
        xytext=(920, 6.2),
        fontsize=7.8,
        color="#b85d00",
        arrowprops=dict(arrowstyle="->", color="#f77f00", lw=0.9),
    )
    ax_b.annotate(
        f"3 km: {e_ins_3k:.2f} m",
        xy=(r_ref, e_ins_3k),
        xytext=(720, 0.85),
        fontsize=7.8,
        color="#1d3557",
        arrowprops=dict(arrowstyle="->", color="#1d3557", lw=0.9),
    )

    ax_b.set_xlim(50.0, 5000.0)
    ax_b.set_ylim(0.03, 70.0)
    ax_b.set_xlabel("Slant range, $R$ (m)")
    ax_b.set_ylabel("1-sigma position error (m)")
    ax_b.set_title("(b) USBL Attitude Sensitivity vs. LBL Error Floor")
    ax_b.legend(loc="upper left", framealpha=0.9, fontsize=7.4)

    # -------------------------------------------------------------------------
    # Panel (c): ACOMMS data-rate vs range trade space + Doppler inset
    # -------------------------------------------------------------------------
    ax_c = axes[2]
    r_km_line = np.logspace(-1, 2, 200)
    rate_40_frontier_bps = 40_000.0 / r_km_line  # Canonical 40 km * kbps frontier

    ax_c.loglog(
        r_km_line,
        rate_40_frontier_bps,
        color="#264653",
        linestyle="--",
        linewidth=1.8,
        label="Empirical frontier ($R \\cdot C \\approx 40\\,\\mathrm{km\\cdot kbps}$)",
    )
    ax_c.fill_between(
        r_km_line,
        rate_40_frontier_bps,
        1e5,
        color="#e9ecef",
        alpha=0.55,
    )
    ax_c.text(18.0, 2.2e4, "Absorption &\nmultipath limited", fontsize=7.8, color="#495057", ha="center")

    # Modulation regime boxes (strictly within the physical range-rate frontier)
    regimes = [
        # (r_min, r_max, bps_min, bps_max, facecolor, edgecolor, label, text_pos)
        (0.12, 1.5, 6000.0, 55000.0, "#457b9d", "#1d3557", "OFDM\n(6–55 kbps)", (0.42, 20000.0)),
        (0.25, 5.5, 1400.0, 14000.0, "#2a9d8f", "#1b6b61", "PSK + DFE\n(1.4–14 kbps)", (1.45, 5000.0)),
        (0.35, 6.5, 500.0, 6000.0, "#8ab17d", "#3a6b35", "S2C\n(0.5–6 kbps)", (2.2, 1450.0)),
        (1.2, 45.0, 40.0, 420.0, "#f4a261", "#b55d1c", "FH-FSK / DSSS\n(40–420 bps)", (16.5, 185.0)),
    ]
    for r0, r1, b0, b1, fc, ec, lbl, (tx, ty) in regimes:
        patch = FancyBboxPatch(
            (r0, b0),
            r1 - r0,
            b1 - b0,
            boxstyle="round,pad=0.0",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.2,
            alpha=0.28,
            zorder=3,
        )
        ax_c.add_patch(patch)
        ax_c.text(tx, ty, lbl, fontsize=7.7, fontweight="bold", color=ec, ha="center", va="center", zorder=5)

    # NATO ANEP-87 JANUS operating band (80 bps nominal, 1-10 km typical)
    ax_c.plot(
        [1.0, 10.0],
        [80.0, 80.0],
        color="#d62828",
        linewidth=3.2,
        solid_capstyle="round",
        zorder=6,
        label="NATO ANEP-87 JANUS (80 bps, 9.4–13.6 kHz)",
    )
    ax_c.scatter([3.0], [80.0], color="#d62828", edgecolor="black", s=55, zorder=7)
    ax_c.annotate(
        "JANUS baseline\n80 bps (1.10 s / 64 b)",
        xy=(3.0, 80.0),
        xytext=(0.13, 16.0),
        fontsize=7.6,
        fontweight="bold",
        color="#a4161a",
        arrowprops=dict(arrowstyle="->", color="#d62828", lw=1.0),
    )

    # Acoustic vs RF Doppler spread callout box
    ch = acomms_channel_metrics(range_km=3.0, delay_spread_ms=20.0, rel_speed_ms=2.0, f_center_hz=11520.0)
    callout_txt = (
        "Channel @ 3 km, 11.52 kHz, $v=2\\,\\mathrm{m\\,s^{-1}}$:\n"
        f"• Prop. delay: {ch['propagation_delay_s']:.2f} s (vs. {ch['rf_propagation_delay_s']*1e6:.0f} $\\mu$s RF)\n"
        f"• Doppler $v/c$: {ch['doppler_scale_factor']:.2e} ($2.0\\times 10^5\\times$ RF)\n"
        f"• Shift $f_d$: {ch['doppler_shift_hz']:.1f} Hz | $T_c$: {ch['coherence_time_s']*1e3:.0f} ms\n"
        f"• $B_c$ ($\\tau_d=20$ ms): {ch['coherence_bandwidth_hz']:.1f} Hz"
    )
    ax_c.text(
        0.97,
        0.03,
        callout_txt,
        transform=ax_c.transAxes,
        fontsize=8.4,
        va="bottom",
        ha="right",
        family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffdf5", edgecolor="#adb5bd", linewidth=0.9),
        zorder=8,
    )

    ax_c.set_xlim(0.1, 100.0)
    ax_c.set_ylim(10.0, 1e5)
    ax_c.set_xlabel("Horizontal link range, $R$ (km)")
    ax_c.set_ylabel("Effective data rate (bps)")
    ax_c.set_title("(c) ACOMMS Trade Space, JANUS & Channel Metrics")
    ax_c.legend(loc="lower left", bbox_to_anchor=(0.01, 0.25), framealpha=0.92, fontsize=7.1)

    fig.suptitle(
        "Subsea Acoustic Positioning Geometry, USBL Attitude Sensitivity, and Underwater Acoustic Communications",
        fontsize=12.0,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(out_file, dpi=250)
    plt.close(fig)
    return out_file


if __name__ == "__main__":
    saved = generate_figure()
    print(f"Saved {saved}")
    m = acomms_channel_metrics(3.0, 20.0, 2.0, 11520.0)
    print(
        f"JANUS baseline duration={janus_packet_duration_s():.3f} s | "
        f"3 km prop delay={m['propagation_delay_s']:.2f} s | "
        f"f_d={m['doppler_shift_hz']:.2f} Hz | T_c={m['coherence_time_s']*1e3:.1f} ms"
    )
