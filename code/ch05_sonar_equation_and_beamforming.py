#!/usr/bin/env python3
"""Chapter 5 computational demonstrations: sonar equations, ROC detection theory, and array beamforming.

Generates two publication-quality figures in ``figures/``:
1. ``fig05_beamforming_cbf_vs_mvdr.png``:
   (a) 16-element uniform linear array (ULA) spatial response comparing Conventional Delay-and-Sum
       Beamforming (CBF with uniform and Hann shading), Minimum Variance Distortionless Response
       (MVDR / Capon with diagonal loading), and MUSIC resolving two closely spaced sources
       (-2.5 deg and +2.5 deg, narrower than the 6.3 deg Rayleigh beamwidth) in the presence of a
       strong +20 dB interferer at +35 deg (with MVDR steered null overlay).
   (b) Spatial aliasing and grating lobe formation comparing half-wavelength spacing (d = 0.5 lambda)
       against undersampled spacing (d = 1.0 lambda and d = 0.75 lambda) steered to +25 deg.
2. ``fig05_sonar_equation_range_roc.png``:
   (a) Active (noise-limited vs. combined reverberation + noise) and passive sonar signal excess
       versus range, illustrating spreading + absorption decay, the reverberation-to-noise
       transition, and maximum detection ranges at SE = 0 dB.
   (b) Gaussian Receiver Operating Characteristic (ROC) curves (P_d vs. P_fa) for sonar detection
       indices d' = 2, 5, 10, and 20 (3.0 to 13.0 dB), with Albersheim benchmark comparison.

Uses only Python stdlib + numpy + scipy + matplotlib (fully offline).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc, erfcinv


def _maybe_scalar(val: np.ndarray, inputs: tuple) -> float | np.ndarray:
    """Return a Python float if all inputs were scalars, else a NumPy array."""
    if all(np.isscalar(x) for x in inputs):
        return float(np.asarray(val).item())
    return np.asarray(val, dtype=float)


def passive_sonar_excess(
    sl: float | np.ndarray,
    tl: float | np.ndarray,
    nl: float | np.ndarray,
    ag: float | np.ndarray,
    dt: float | np.ndarray,
) -> float | np.ndarray:
    """Compute passive sonar signal excess SE (dB).

    SE = SL - TL - (NL - AG) - DT

    Parameters
    ----------
    sl : float or ndarray
        Target radiated source level in the receiver processing band (dB re 1 uPa m).
    tl : float or ndarray
        One-way transmission (propagation) loss (dB re 1 m).
    nl : float or ndarray
        Isotropic ambient noise level in the receiver processing band (dB re 1 uPa).
    ag : float or ndarray
        Receiving array gain (dB).
    dt : float or ndarray
        Detection threshold for the chosen (P_d, P_fa) operating point (dB).

    Returns
    -------
    float or ndarray
        Signal excess SE in dB (detection occurs when SE >= 0).
    """
    se = (
        np.asarray(sl, dtype=float)
        - np.asarray(tl, dtype=float)
        - (np.asarray(nl, dtype=float) - np.asarray(ag, dtype=float))
        - np.asarray(dt, dtype=float)
    )
    return _maybe_scalar(se, (sl, tl, nl, ag, dt))


def active_sonar_excess(
    sl: float | np.ndarray,
    tl: float | np.ndarray,
    ts: float | np.ndarray,
    nl: float | np.ndarray,
    ag: float | np.ndarray,
    dt: float | np.ndarray,
) -> float | np.ndarray:
    """Compute monostatic noise-limited active sonar signal excess SE (dB).

    SE = SL - 2*TL + TS - (NL - AG) - DT

    Parameters
    ----------
    sl : float or ndarray
        Projector source level (dB re 1 uPa m).
    tl : float or ndarray
        One-way transmission loss (dB re 1 m).
    ts : float or ndarray
        Target strength (dB re 1 m^2).
    nl : float or ndarray
        Noise level in the receiver band (dB re 1 uPa).
    ag : float or ndarray
        Receiving array gain (dB).
    dt : float or ndarray
        Detection threshold (dB).

    Returns
    -------
    float or ndarray
        Signal excess SE in dB (detection occurs when SE >= 0).
    """
    se = (
        np.asarray(sl, dtype=float)
        - 2.0 * np.asarray(tl, dtype=float)
        + np.asarray(ts, dtype=float)
        - (np.asarray(nl, dtype=float) - np.asarray(ag, dtype=float))
        - np.asarray(dt, dtype=float)
    )
    return _maybe_scalar(se, (sl, tl, ts, nl, ag, dt))


def roc_gaussian_shift(
    d_prime: float | np.ndarray,
    pfa: float | np.ndarray,
) -> float | np.ndarray:
    """Compute probability of detection P_d for the Gaussian shift-in-mean ROC model.

    Follows Urick (1983) and Waite (2002), where the sonar detection index
    ``d_prime`` represents the signal-to-noise power separation
    ``d = (mu_1 - mu_0)^2 / sigma^2`` (so the amplitude separation is ``sqrt(d)``):

        P_d = Q(Q^{-1}(P_fa) - sqrt(d))

    where ``Q(z) = 0.5 * erfc(z / sqrt(2))`` is the standard normal tail probability.

    Parameters
    ----------
    d_prime : float or ndarray
        Non-negative sonar detection index (linear power ratio; e.g., 2, 5, 10, 20).
    pfa : float or ndarray
        Probability of false alarm in (0, 1).

    Returns
    -------
    float or ndarray
        Probability of detection P_d in (0, 1).
    """
    d_arr = np.asarray(d_prime, dtype=float)
    pfa_arr = np.asarray(pfa, dtype=float)
    if np.any(d_arr < 0.0):
        raise ValueError("d_prime must be non-negative.")
    if np.any((pfa_arr <= 0.0) | (pfa_arr >= 1.0)):
        raise ValueError("pfa must lie strictly inside (0, 1).")

    # Q^{-1}(pfa) = sqrt(2) * erfcinv(2 * pfa)
    z_thresh = np.sqrt(2.0) * erfcinv(2.0 * pfa_arr)
    pd = 0.5 * erfc((z_thresh - np.sqrt(d_arr)) / np.sqrt(2.0))
    return _maybe_scalar(pd, (d_prime, pfa))


def albersheim_snr_db(
    pd: float | np.ndarray,
    pfa: float | np.ndarray,
    n_pulses: int | np.ndarray = 1,
) -> float | np.ndarray:
    """Compute required per-pulse SNR (dB) via Albersheim's (1981) closed-form equation.

    Valid within ~0.2 dB of Robertson's exact noncoherent integration curves for
    non-fluctuating (Swerling 0) targets over 1e-7 <= P_fa <= 1e-3,
    0.1 <= P_d <= 0.9, and 1 <= N <= 8096.

    Parameters
    ----------
    pd : float or ndarray
        Desired probability of detection in (0, 1).
    pfa : float or ndarray
        Desired probability of false alarm in (0, 0.62).
    n_pulses : int or ndarray, optional
        Number of noncoherently integrated pulses/samples N >= 1 (default 1).

    Returns
    -------
    float or ndarray
        Required single-pulse input SNR in dB.
    """
    pd_arr = np.asarray(pd, dtype=float)
    pfa_arr = np.asarray(pfa, dtype=float)
    n_arr = np.asarray(n_pulses, dtype=float)
    if np.any((pd_arr <= 0.0) | (pd_arr >= 1.0)):
        raise ValueError("pd must lie strictly inside (0, 1).")
    if np.any((pfa_arr <= 0.0) | (pfa_arr >= 0.62)):
        raise ValueError("pfa must lie strictly inside (0, 0.62).")
    if np.any(n_arr < 1.0):
        raise ValueError("n_pulses must be >= 1.")

    A = np.log(0.62 / pfa_arr)
    B = np.log(pd_arr / (1.0 - pd_arr))
    arg = A + 0.12 * A * B + 1.7 * B
    snr_db = -5.0 * np.log10(n_arr) + (6.2 + 4.54 / np.sqrt(n_arr + 0.44)) * np.log10(arg)
    return _maybe_scalar(snr_db, (pd, pfa, n_pulses))


def ula_steering_vector(
    n_elem: int,
    d_over_lambda: float,
    theta_rad: float | np.ndarray,
) -> np.ndarray:
    """Compute narrowband plane-wave steering vector(s) for a Uniform Linear Array (ULA).

    Angle ``theta_rad`` is measured from broadside (0 rad = broadside perpendicular to
    the array axis, +/- pi/2 rad = endfire).

        a_m(theta) = exp(j * 2 * pi * m * (d / lambda) * sin(theta)),  m = 0..M-1

    Parameters
    ----------
    n_elem : int
        Number of omnidirectional hydrophone elements M >= 1.
    d_over_lambda : float
        Inter-element spacing divided by acoustic wavelength (d / lambda > 0).
    theta_rad : float or ndarray
        Arrival / steering angle(s) from broadside in radians.

    Returns
    -------
    ndarray
        Complex steering vector of shape ``(n_elem,)`` for scalar ``theta_rad``
        or steering matrix of shape ``(n_elem, len(theta_rad))`` for 1-D array input.
    """
    if n_elem < 1:
        raise ValueError("n_elem must be >= 1.")
    if d_over_lambda <= 0.0:
        raise ValueError("d_over_lambda must be positive.")

    m = np.arange(n_elem, dtype=float)
    if np.isscalar(theta_rad):
        phase = 2.0 * np.pi * d_over_lambda * np.sin(float(theta_rad)) * m
        return np.exp(1j * phase)

    theta_arr = np.asarray(theta_rad, dtype=float)
    phase = 2.0 * np.pi * d_over_lambda * np.outer(m, np.sin(theta_arr))
    return np.exp(1j * phase)


def ula_beampattern_db(
    n_elem: int,
    d_over_lambda: float,
    steer_deg: float,
    angles_deg: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute normalized ULA power beampattern (dB) steered to ``steer_deg``."""
    theta_rad = np.deg2rad(angles_deg)
    steer_rad = np.deg2rad(steer_deg)
    a_scan = ula_steering_vector(n_elem, d_over_lambda, theta_rad)
    a_steer = ula_steering_vector(n_elem, d_over_lambda, steer_rad)

    if weights is None:
        taper = np.ones(n_elem, dtype=float) / n_elem
    else:
        taper = np.asarray(weights, dtype=float)
        taper = taper / np.sum(taper)

    w = taper * a_steer
    resp = np.abs(w.conj() @ a_scan) ** 2
    resp_norm = resp / max(float(np.max(resp)), 1e-30)
    return 10.0 * np.log10(np.maximum(resp_norm, 1e-12))


def beamform_cbf_mvdr_music(
    cov: np.ndarray,
    n_elem: int,
    d_over_lambda: float,
    angles_deg: np.ndarray,
    n_sources: int = 2,
    diag_load: float = 1e-3,
) -> dict[str, np.ndarray]:
    """Compute ULA spatial spectra for CBF (uniform & Hann), MVDR (Capon), and MUSIC.

    Parameters
    ----------
    cov : ndarray
        Hermitian spatial covariance matrix R of shape ``(n_elem, n_elem)``.
    n_elem : int
        Number of array elements M.
    d_over_lambda : float
        Element spacing in wavelengths (d / lambda).
    angles_deg : ndarray
        Scan angles from broadside in degrees.
    n_sources : int, optional
        Dimension of signal subspace K for MUSIC (must satisfy 1 <= K < n_elem).
    diag_load : float, optional
        Relative diagonal loading factor added to R for MVDR robustness
        (delta * trace(R) / M * I).

    Returns
    -------
    dict[str, ndarray]
        Dictionary with keys ``"angles_deg"``, ``"cbf_uniform"``, ``"cbf_hann"``,
        ``"mvdr"``, ``"music"`` (linear power/pseudospectrum) and ``*_db``
        normalized to 0 dB peak.
    """
    R = np.asarray(cov, dtype=np.complex128)
    if R.shape != (n_elem, n_elem):
        raise ValueError(f"cov shape {R.shape} does not match n_elem={n_elem}.")
    if not (1 <= n_sources < n_elem):
        raise ValueError("n_sources must satisfy 1 <= n_sources < n_elem.")

    # Symmetrize Hermitian covariance against floating-point asymmetry
    R = 0.5 * (R + R.conj().T)
    angles_arr = np.asarray(angles_deg, dtype=float)
    A = ula_steering_vector(n_elem, d_over_lambda, np.deg2rad(angles_arr))  # (M, K_ang)

    # 1. Conventional Delay-and-Sum Beamforming (Uniform taper)
    W_unif = A / float(n_elem)
    p_cbf_unif = np.real(np.sum(W_unif.conj() * (R @ W_unif), axis=0))

    # 2. Conventional Beamforming with raised-cosine Hann taper (non-zero endpoints)
    m = np.arange(n_elem, dtype=float)
    hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * (m + 0.5) / float(n_elem)))
    hann = hann / np.sum(hann)
    W_hann = hann[:, None] * A
    p_cbf_hann = np.real(np.sum(W_hann.conj() * (R @ W_hann), axis=0))

    # 3. MVDR / Capon adaptive beamformer with scale-invariant diagonal loading
    avg_power = float(np.real(np.trace(R))) / float(n_elem)
    R_dl = R + (diag_load * avg_power) * np.eye(n_elem, dtype=np.complex128)
    R_inv_A = np.linalg.solve(R_dl, A)
    denom_mvdr = np.real(np.sum(A.conj() * R_inv_A, axis=0))
    p_mvdr = 1.0 / np.maximum(denom_mvdr, 1e-30)

    # 4. MUSIC subspace pseudospectrum (eigh returns ascending eigenvalues)
    _, eigvecs = np.linalg.eigh(R)
    En = eigvecs[:, : n_elem - n_sources]  # Noise subspace (M, M - K)
    proj = En.conj().T @ A
    denom_music = np.real(np.sum(np.abs(proj) ** 2, axis=0))
    p_music = 1.0 / np.maximum(denom_music, 1e-30)

    def _to_norm_db(p: np.ndarray) -> np.ndarray:
        p_pos = np.maximum(p, 1e-30)
        return 10.0 * np.log10(p_pos / float(np.max(p_pos)))

    return {
        "angles_deg": angles_arr,
        "cbf_uniform": p_cbf_unif,
        "cbf_hann": p_cbf_hann,
        "mvdr": p_mvdr,
        "music": p_music,
        "cbf_uniform_db": _to_norm_db(p_cbf_unif),
        "cbf_hann_db": _to_norm_db(p_cbf_hann),
        "mvdr_db": _to_norm_db(p_mvdr),
        "music_db": _to_norm_db(p_music),
    }


def _transmission_loss_db(
    range_m: np.ndarray,
    alpha_db_per_km: float,
    r_transition_m: float | None = None,
    n_spread: float = 20.0,
) -> np.ndarray:
    """Simple geometric spreading + absorption transmission loss model (dB re 1 m)."""
    r = np.maximum(np.asarray(range_m, dtype=float), 1.0)
    if r_transition_m is None:
        geom = n_spread * np.log10(r)
    else:
        r0 = float(r_transition_m)
        geom = np.where(
            r <= r0,
            20.0 * np.log10(r),
            20.0 * np.log10(r0) + 10.0 * np.log10(r / r0),
        )
    return geom + alpha_db_per_km * (r / 1000.0)


def generate_figures(out_dir: str | Path = "figures") -> list[Path]:
    """Generate both Chapter 5 figures and return their saved paths."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.3,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # =========================================================================
    # FIGURE 1: Beamforming (CBF vs MVDR vs MUSIC) & Spatial Aliasing / Grating Lobes
    # =========================================================================
    n_elem = 16
    d_half = 0.5
    angles = np.linspace(-75.0, 75.0, 1501)

    # Exact population covariance for two closely spaced targets (-2.5, +2.5 deg;
    # separation 5.0 deg < 6.3 deg Rayleigh beamwidth) + strong interferer (+35 deg)
    target_angles = [-2.5, 2.5]
    interf_angle = 35.0
    snr_targets_db = [6.0, 6.0]      # per-element SNR (dB)
    snr_interf_db = 20.0             # strong interferer (+14 dB above targets)
    sigma2 = 1.0

    R = sigma2 * np.eye(n_elem, dtype=np.complex128)
    for ang, snr_db in zip(target_angles, snr_targets_db):
        a = ula_steering_vector(n_elem, d_half, np.deg2rad(ang))
        R += (10.0 ** (snr_db / 10.0)) * np.outer(a, a.conj())
    a_int = ula_steering_vector(n_elem, d_half, np.deg2rad(interf_angle))
    R += (10.0 ** (snr_interf_db / 10.0)) * np.outer(a_int, a_int.conj())

    spec = beamform_cbf_mvdr_music(
        R, n_elem=n_elem, d_over_lambda=d_half, angles_deg=angles, n_sources=3, diag_load=1e-3
    )

    # Also compute the MVDR adaptive beampattern when steered to target #1 (-2.5 deg)
    # to visualize the deep null placed directly on the +35 deg interferer
    avg_pwr = float(np.real(np.trace(R))) / n_elem
    R_dl = R + (1e-3 * avg_pwr) * np.eye(n_elem, dtype=np.complex128)
    a_t1 = ula_steering_vector(n_elem, d_half, np.deg2rad(-2.5))
    R_inv_a1 = np.linalg.solve(R_dl, a_t1)
    w_mvdr_t1 = R_inv_a1 / (a_t1.conj() @ R_inv_a1)
    A_scan = ula_steering_vector(n_elem, d_half, np.deg2rad(angles))
    mvdr_bp_t1_db = 20.0 * np.log10(np.maximum(np.abs(w_mvdr_t1.conj() @ A_scan), 1e-6))

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=250)

    # --- Panel (a): Spatial spectra ---
    ax1.plot(
        angles, spec["cbf_uniform_db"], color="#7f8c8d", lw=1.4, ls="--",
        label="CBF (Uniform, -13.2 dB sidelobes)",
    )
    ax1.plot(
        angles, spec["cbf_hann_db"], color="#e67e22", lw=1.6, ls="-.",
        label="CBF (Hann taper, -31.5 dB sidelobes)",
    )
    ax1.plot(
        angles, spec["mvdr_db"], color="#1f77b4", lw=2.0,
        label="MVDR / Capon (adaptive, diag. loaded)",
    )
    # Do not clip MUSIC to the axis floor so no horizontal red bar sits along the spine
    ax1.plot(
        angles, spec["music_db"], color="#c0392b", lw=1.4, alpha=0.92,
        label="MUSIC pseudospectrum (subspace, K = 3)",
    )

    for t_ang in target_angles:
        ax1.axvline(t_ang, color="#2c3e50", lw=0.8, ls=":", alpha=0.7)
    ax1.axvline(interf_angle, color="#8e44ad", lw=0.9, ls=":", alpha=0.8)

    ax1.annotate(
        "Targets at -2.5° & +2.5°\n(5.0° sep. < 6.3° Rayleigh BW;\nCBF merges, MVDR/MUSIC resolve)",
        xy=(0.0, -14.0), xytext=(-70.0, -5.0),
        fontsize=7.9, color="#1a252f",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#bdc3c7", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=0.9),
    )
    ax1.annotate(
        "Interferer\n(+35°, +20 dB)",
        xy=(35.0, -1.5), xytext=(44.0, -12.0),
        fontsize=7.9, color="#6c3483",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f5eef8", ec="#a569bd", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#6c3483", lw=0.9),
    )

    # Clean inset in bottom-left showing MVDR beampattern steered to -2.5 deg nulling +35 deg
    ax_in = ax1.inset_axes([0.07, 0.09, 0.41, 0.30])
    ax_in.plot(angles, mvdr_bp_t1_db, color="#1f77b4", lw=1.2)
    ax_in.axvline(interf_angle, color="#8e44ad", lw=0.9, ls=":")
    null_depth = float(mvdr_bp_t1_db[np.argmin(np.abs(angles - interf_angle))])
    ax_in.plot(interf_angle, max(null_depth, -68.0), "o", color="#8e44ad", ms=4.5, zorder=5)
    ax_in.set_xlim(-60, 65)
    ax_in.set_ylim(-70, 14)
    ax_in.text(
        0.5, 0.96,
        f"MVDR pattern (-2.5°): {null_depth:.0f} dB null at +35°",
        transform=ax_in.transAxes, ha="center", va="top",
        fontsize=6.9, fontweight="bold", color="#1a252f",
        bbox=dict(boxstyle="round,pad=0.18", fc="#ffffff", ec="#d5dbdb", alpha=0.92),
    )
    ax_in.tick_params(labelsize=6.8)
    ax_in.grid(True, alpha=0.25, lw=0.5)
    ax_in.set_facecolor("#ffffff")

    ax1.set_xlim(-75, 75)
    ax1.set_ylim(-48, 3)
    ax1.set_xlabel("Bearing from Broadside, $\\theta$ (deg)")
    ax1.set_ylabel("Normalized Spatial Response (dB)")
    ax1.set_title("(a) 16-Element ULA ($d = 0.5\\lambda$): CBF vs. MVDR vs. MUSIC")
    ax1.grid(True, alpha=0.3, lw=0.6)
    ax1.legend(loc="lower right", framealpha=0.94, fontsize=7.8)

    # --- Panel (b): Spatial Aliasing & Grating Lobes ---
    angles_full = np.linspace(-90.0, 90.0, 1801)
    steer_deg = 25.0
    bp_half = ula_beampattern_db(n_elem, 0.5, steer_deg, angles_full)
    bp_075 = ula_beampattern_db(n_elem, 0.75, steer_deg, angles_full)
    bp_one = ula_beampattern_db(n_elem, 1.0, steer_deg, angles_full)

    ax2.plot(
        angles_full, bp_half, color="#1f77b4", lw=2.0,
        label="$d = 0.5\\lambda$ (Nyquist: no grating lobes)",
    )
    ax2.plot(
        angles_full, bp_075, color="#2ca02c", lw=1.4, ls="-.", alpha=0.9,
        label="$d = 0.75\\lambda$ (grating lobe at $-65.6^{\\circ}$)",
    )
    ax2.plot(
        angles_full, bp_one, color="#d62728", lw=1.6, ls="--",
        label="$d = 1.0\\lambda$ (grating lobe at $-35.3^{\\circ}$)",
    )

    gl_one = float(np.rad2deg(np.arcsin(np.sin(np.deg2rad(steer_deg)) - 1.0)))
    gl_075 = float(np.rad2deg(np.arcsin(np.sin(np.deg2rad(steer_deg)) - 1.0 / 0.75)))

    ax2.plot(steer_deg, 0.0, "v", color="#1f77b4", ms=6, zorder=5)
    ax2.plot(gl_one, 0.0, "o", color="#d62728", ms=6, zorder=5)
    ax2.plot(gl_075, 0.0, "s", color="#2ca02c", ms=5, zorder=5)

    ax2.annotate(
        "True Steered\nMain Lobe (+25°)",
        xy=(steer_deg, -0.5), xytext=(38.0, -7.5),
        fontsize=8.0, color="#154360",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ebf5fb", ec="#5dade2", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.9),
    )
    ax2.annotate(
        f"0 dB Grating Lobe\n({gl_one:.1f}°, $d = 1.0\\lambda$)\n$\\sin\\theta_g = \\sin\\theta_0 - \\lambda/d$",
        xy=(gl_one, -0.5), xytext=(-29.0, -11.5),
        fontsize=7.9, color="#78281f",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fdedec", ec="#ec7063", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9),
    )
    ax2.annotate(
        f"Grating Lobe\n({gl_075:.1f}°, $d = 0.75\\lambda$)",
        xy=(gl_075, -0.5), xytext=(-87.0, -12.5),
        fontsize=7.8, color="#145a32",
        bbox=dict(boxstyle="round,pad=0.25", fc="#eafaf1", ec="#58d68d", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=0.9),
    )

    ax2.set_xlim(-90, 90)
    ax2.set_ylim(-42, 3)
    ax2.set_xlabel("Bearing from Broadside, $\\theta$ (deg)")
    ax2.set_ylabel("Normalized Beampattern (dB)")
    ax2.set_title("(b) Spatial Aliasing & Grating Lobes ($M = 16$, Steered to $+25^{\\circ}$)")
    ax2.grid(True, alpha=0.3, lw=0.6)
    ax2.legend(loc="lower right", framealpha=0.94, fontsize=8.0)

    fig1.tight_layout(pad=1.6)
    fig1_path = out_path / "fig05_beamforming_cbf_vs_mvdr.png"
    fig1.savefig(fig1_path, dpi=250)
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: Active & Passive Sonar Excess vs. Range + ROC Curves
    # =========================================================================
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=250)

    # --- Panel (a): Sonar Signal Excess vs. Range ---
    r_km = np.linspace(1.0, 30.0, 800)
    r_m = r_km * 1000.0

    # Active mid-frequency sonar (5 kHz): SL = 220 dB re 1 uPa m, TS = +15 dB (beam-aspect hull),
    # effective 1-Hz matched-filter noise spectral level NL = 68 dB, AG = 18 dB, DT = 10 dB.
    # Spherical spreading + Francois-Garrison absorption alpha(5 kHz) ~ 0.35 dB/km.
    sl_act = 220.0
    ts_act = 15.0
    nl_act = 68.0
    ag_act = 18.0
    dt_act = 10.0
    tl_act = _transmission_loss_db(r_m, alpha_db_per_km=0.35, r_transition_m=None, n_spread=20.0)
    se_act_noise = active_sonar_excess(sl_act, tl_act, ts_act, nl_act, ag_act, dt_act)

    # Shallow-water low-grazing seafloor reverberation (Lambert S_b = -46 dB, beamwidth Phi = 5 deg,
    # range resolution dr = 30 m): RL(R) = SL - 2*TL(R) + S_b + 10*log10(R * Phi * dr).
    phi_rad = np.deg2rad(5.0)
    dr_m = 30.0
    s_b = -46.0
    rl_act = sl_act - 2.0 * tl_act + s_b + 10.0 * np.log10(r_m * phi_rad * dr_m)
    nl_minus_ag = nl_act - ag_act
    bl_total = 10.0 * np.log10(10.0 ** (nl_minus_ag / 10.0) + 10.0 ** (rl_act / 10.0))
    se_act_comb = sl_act - 2.0 * tl_act + ts_act - bl_total - dt_act

    # Passive narrowband towed array at 250 Hz (1 Hz bin, quiet source SL = 132 dB re 1 uPa m,
    # Wenz NL = 72 dB, towed-array AG = 18 dB, integration DT = 3 dB, cylindrical duct beyond 1.5 km).
    sl_pass = 132.0
    nl_pass = 72.0
    ag_pass = 18.0
    dt_pass = 3.0
    tl_pass = _transmission_loss_db(r_m, alpha_db_per_km=0.008, r_transition_m=1500.0)
    se_pass = passive_sonar_excess(sl_pass, tl_pass, nl_pass, ag_pass, dt_pass)

    ax3.axhspan(0.0, 48.0, color="#eafaf1", alpha=0.55, zorder=0)
    ax3.axhline(0.0, color="#2c3e50", lw=1.2, ls="--", zorder=2)

    ax3.plot(
        r_km, se_act_noise, color="#1f77b4", lw=2.0,
        label="Active 5 kHz (noise-limited)",
    )
    ax3.plot(
        r_km, se_act_comb, color="#d62728", lw=2.0, ls="-.",
        label="Active 5 kHz (reverb. + noise)",
    )
    ax3.plot(
        r_km, se_pass, color="#2ca02c", lw=2.0,
        label="Passive 250 Hz (towed array)",
    )

    idx_act = int(np.argmin(np.abs(se_act_comb)))
    r_det_act = float(r_km[idx_act])
    idx_pass = int(np.argmin(np.abs(se_pass)))
    r_det_pass = float(r_km[idx_pass])
    idx_trans = int(np.argmin(np.abs(rl_act - nl_minus_ag)))
    r_trans = float(r_km[idx_trans])
    se_trans = float(se_act_comb[idx_trans])

    ax3.plot(r_det_act, 0.0, "o", color="#d62728", ms=6, zorder=5)
    ax3.plot(r_det_pass, 0.0, "s", color="#2ca02c", ms=6, zorder=5)
    ax3.axvline(r_trans, color="#8e44ad", lw=0.9, ls=":", alpha=0.85)

    ax3.annotate(
        f"Reverb. → Noise\ntransition ({r_trans:.1f} km)",
        xy=(r_trans, se_trans), xytext=(r_trans + 3.2, se_trans + 14.5),
        fontsize=7.9, color="#6c3483",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f5eef8", ec="#a569bd", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#6c3483", lw=0.9),
    )
    ax3.annotate(
        f"Active $R_{{\\max}} \\approx {r_det_act:.1f}$ km",
        xy=(r_det_act, 0.0), xytext=(r_det_act - 8.2, -11.5),
        fontsize=8.0, color="#922b21",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fdedec", ec="#ec7063", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9),
    )
    ax3.annotate(
        f"Passive $R_{{\\max}} \\approx {r_det_pass:.1f}$ km",
        xy=(r_det_pass, 0.0), xytext=(r_det_pass + 0.5, -13.5),
        fontsize=8.0, color="#145a32",
        bbox=dict(boxstyle="round,pad=0.22", fc="#eafaf1", ec="#58d68d", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=0.9),
    )
    ax3.text(29.3, 1.8, "Detection Region ($SE > 0$)", ha="right", va="bottom", fontsize=8.0, color="#1e8449", style="italic")

    ax3.set_xlim(1.0, 30.0)
    ax3.set_ylim(-24, 48)
    ax3.set_xlabel("Range, $R$ (km)")
    ax3.set_ylabel("Signal Excess, $SE$ (dB)")
    ax3.set_title("(a) Active & Passive Sonar Signal Excess vs. Range")
    ax3.grid(True, alpha=0.3, lw=0.6)
    ax3.legend(loc="upper right", framealpha=0.94, fontsize=8.0)

    # --- Panel (b): Gaussian ROC Curves (d' = 2, 5, 10, 20) ---
    pfa_grid = np.logspace(-6, -0.005, 600)
    d_values = [2.0, 5.0, 10.0, 20.0]
    colors = ["#e67e22", "#2ca02c", "#1f77b4", "#8e44ad"]

    for d_val, col in zip(d_values, colors):
        pd_curve = roc_gaussian_shift(d_val, pfa_grid)
        d_db = 10.0 * np.log10(d_val)
        ax4.semilogx(
            pfa_grid, pd_curve, color=col, lw=2.0,
            label=f"$d = {d_val:.0f}$ ({d_db:.1f} dB; $\\sqrt{{d}} = {np.sqrt(d_val):.2f}$)",
        )

    ax4.semilogx(pfa_grid, pfa_grid, color="#7f8c8d", lw=1.2, ls=":", label="Chance ($d = 0$, $P_d = P_{fa}$)")

    # Highlight classic sonar operating column P_fa = 1e-4
    pfa_op = 1e-4
    ax4.axvline(pfa_op, color="#34495e", lw=1.0, ls="--", alpha=0.75)
    pd_20 = float(roc_gaussian_shift(20.0, pfa_op))
    pd_10 = float(roc_gaussian_shift(10.0, pfa_op))
    ax4.plot([pfa_op, pfa_op], [pd_10, pd_20], "o", color="#2c3e50", ms=5, zorder=5)
    ax4.annotate(
        f"At $P_{{fa}} = 10^{{-4}}$:\n$d=20 \\Rightarrow P_d = {pd_20:.2f}$\n$d=10 \\Rightarrow P_d = {pd_10:.2f}$",
        xy=(pfa_op, pd_20), xytext=(2.2e-6, 0.72),
        fontsize=8.0, color="#1a252f",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#bdc3c7", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=0.9),
    )

    ax4.set_xlim(1e-6, 1.0)
    ax4.set_ylim(0.0, 1.03)
    ax4.set_xlabel("Probability of False Alarm, $P_{fa}$ (log scale)")
    ax4.set_ylabel("Probability of Detection, $P_d$")
    ax4.set_title("(b) Receiver Operating Characteristic (ROC) Curves")
    ax4.grid(True, which="both", alpha=0.28, lw=0.6)
    ax4.legend(loc="lower right", framealpha=0.94, fontsize=8.0)

    fig2.tight_layout(pad=1.6)
    fig2_path = out_path / "fig05_sonar_equation_range_roc.png"
    fig2.savefig(fig2_path, dpi=250)
    plt.close(fig2)

    return [fig1_path, fig2_path]


if __name__ == "__main__":
    saved = generate_figures()
    for p in saved:
        print(f"Saved: {p}")
