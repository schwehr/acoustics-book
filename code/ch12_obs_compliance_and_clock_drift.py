#!/usr/bin/env python3
"""Chapter 12: Ocean-Bottom Seismometer (OBS) compliance, tilt cleaning, and clock drift.

Computes exact linear surface-gravity-wave seafloor pressure attenuation and
compliance cutoff frequencies, demonstrates sequential frequency-domain tilt and
compliance noise removal (Crawford & Webb 2000; Bell et al. 2015) on a synthetic
4-channel broadband OBS record, and illustrates nonlinear OBS clock-drift
diagnostics via ambient-noise cross-correlation asymmetry (Stehly et al. 2007;
Sens-Schönfelder 2008; Hannemann et al. 2014).

Generates:
    figures/fig12_obs_tilt_compliance_cleaning.png
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy import signal
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

G_STD: float = 9.80665  # Standard gravitational acceleration (m/s^2)


def solve_gravity_wave_wavenumber(
    freq_hz: np.ndarray | float,
    depth_m: float,
    g: float = G_STD,
    tol: float = 1e-13,
    max_iter: int = 50,
) -> np.ndarray:
    """Solve exact linear surface-gravity-wave dispersion omega^2 = g k tanh(k H).

    Parameters
    ----------
    freq_hz : array_like or float
        Surface wave frequency in Hz (strictly positive).
    depth_m : float
        Water column depth H in meters (strictly positive).
    g : float
        Gravitational acceleration in m/s^2.
    tol : float
        Relative convergence tolerance on k.
    max_iter : int
        Maximum Newton-Raphson iterations.

    Returns
    -------
    np.ndarray
        Wavenumber k in rad/m with same shape as freq_hz.
    """
    f = np.asarray(freq_hz, dtype=float)
    if np.any(f <= 0.0):
        raise ValueError("freq_hz must be strictly positive.")
    if depth_m <= 0.0:
        raise ValueError("depth_m must be strictly positive.")

    omega = 2.0 * np.pi * f
    omega2 = omega**2
    # Deep-water wavenumber k0 = omega^2 / g
    k0 = omega2 / g
    # Fenton-McKee initial guess (accurate to ~1.5% across all regimes)
    kh_init = k0 * depth_m / np.power(
        np.tanh(np.power(k0 * depth_m, 0.75)), 2.0 / 3.0
    )
    k = kh_init / depth_m

    for _ in range(max_iter):
        kh = np.clip(k * depth_m, 1e-12, 300.0)
        th = np.tanh(kh)
        sech2 = 1.0 - th**2
        func = g * k * th - omega2
        dfunc = g * (th + kh * sech2)
        step = func / dfunc
        k_next = k - step
        if np.max(np.abs(step) / np.maximum(k_next, 1e-30)) < tol:
            k = k_next
            break
        k = k_next
    return k


def seafloor_pressure_attenuation(
    freq_hz: np.ndarray | float,
    depth_m: float,
    g: float = G_STD,
) -> np.ndarray:
    """Compute seafloor-to-surface wave pressure attenuation 1 / cosh(k H)."""
    k = solve_gravity_wave_wavenumber(freq_hz, depth_m, g=g)
    kh = np.clip(k * depth_m, 0.0, 350.0)
    return 1.0 / np.cosh(kh)


def compliance_cutoff_frequency(depth_m: float, g: float = G_STD) -> float:
    """Return infragravity compliance cutoff frequency f_c = sqrt(g / (2*pi*H)) in Hz.

    At f_c (where wavelength lambda ~= H and k*H = 2*pi in the deep-water limit),
    seafloor hydrodynamic pressure attenuation 1 / cosh(k*H) falls to ~0.0037 (-48.6 dB).
    """
    if depth_m <= 0.0:
        raise ValueError("depth_m must be strictly positive.")
    return float(np.sqrt(g / (2.0 * np.pi * depth_m)))


def generate_band_colored_noise(
    rng: np.random.Generator,
    n_samples: int,
    fs: float,
    psd_func,
) -> np.ndarray:
    """Synthesize a real zero-mean time series with target one-sided PSD (units^2/Hz)."""
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    white = rng.standard_normal(n_samples)
    spec = np.fft.rfft(white)
    target_psd = np.zeros_like(freqs)
    pos = freqs > 0.0
    target_psd[pos] = np.maximum(psd_func(freqs[pos]), 0.0)
    # Scaling so one-sided PSD matches target_psd: E[|X(f)|^2] = (N * fs / 2) * PSD(f)
    amp = np.sqrt(target_psd * fs / 2.0)
    amp[0] = 0.0
    if n_samples % 2 == 0:
        amp[-1] = np.sqrt(target_psd[-1] * fs)
    return np.fft.irfft(spec * amp, n=n_samples)


def crawford_webb_transfer_clean(
    z_train: np.ndarray,
    h1_train: np.ndarray,
    h2_train: np.ndarray,
    p_train: np.ndarray,
    z_eval: np.ndarray,
    h1_eval: np.ndarray,
    h2_eval: np.ndarray,
    p_eval: np.ndarray,
    fs: float,
    nperseg: int = 1024,
    coh_threshold: float = 0.06,
) -> dict[str, np.ndarray]:
    """Sequential frequency-domain tilt and compliance removal (Crawford & Webb 2000).

    Estimates unbiased spectral transfer functions strictly on a quiet noise window
    (*_train), then applies them sequentially to an event window (*_eval):
      1. Remove H1 tilt leakage from Z, H2, and P.
      2. Remove residual H2 tilt leakage (orthogonalized to H1) from Z and P.
      3. Remove residual P compliance (orthogonalized to H1 and H2) from Z.
    """
    n_eval = len(z_eval)
    f_eval = np.fft.rfftfreq(n_eval, d=1.0 / fs)

    def _estimate_tf(y_tr: np.ndarray, x_tr: np.ndarray) -> np.ndarray:
        f_w, s_xx = signal.welch(x_tr, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
        _, s_yy = signal.welch(y_tr, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
        _, s_yx = signal.csd(
            y_tr, x_tr, fs=fs, nperseg=nperseg, noverlap=nperseg // 2
        )
        # scipy.signal.csd(y, x) computes E[Y* X]; Y = H X => H = S_xy / S_xx = conj(S_yx)/S_xx
        tf_w = np.conj(s_yx) / np.maximum(s_xx, 1e-30)
        coh_w = (np.abs(s_yx) ** 2) / np.maximum(s_xx * s_yy, 1e-30)
        # Unbiased transfer function wherever coherence exceeds statistical threshold
        tf_w = np.where(coh_w >= coh_threshold, tf_w, 0.0 + 0.0j)
        tf_re = np.interp(f_eval, f_w, np.real(tf_w))
        tf_im = np.interp(f_eval, f_w, np.imag(tf_w))
        tf_interp = tf_re + 1j * tf_im
        tf_interp[0] = 0.0
        return tf_interp

    def _apply_step(
        y_tr: np.ndarray,
        x_tr: np.ndarray,
        y_ev: np.ndarray,
        x_ev: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tf_ev = _estimate_tf(y_tr, x_tr)
        # Also apply on training array to form orthogonalized residuals
        f_tr = np.fft.rfftfreq(len(y_tr), d=1.0 / fs)
        tf_tr = np.interp(f_tr, f_eval, np.real(tf_ev)) + 1j * np.interp(
            f_tr, f_eval, np.imag(tf_ev)
        )
        y_tr_out = np.fft.irfft(
            np.fft.rfft(y_tr) - tf_tr * np.fft.rfft(x_tr), n=len(y_tr)
        )
        y_ev_out = np.fft.irfft(
            np.fft.rfft(y_ev) - tf_ev * np.fft.rfft(x_ev), n=len(y_ev)
        )
        return y_tr_out, y_ev_out, tf_ev

    # Step 1: Orthogonalize Z, H2, and P against H1
    z_tr_1, z_ev_1, tf_zh1 = _apply_step(z_train, h1_train, z_eval, h1_eval)
    h2_tr_1, h2_ev_1, _ = _apply_step(h2_train, h1_train, h2_eval, h1_eval)
    p_tr_1, p_ev_1, _ = _apply_step(p_train, h1_train, p_eval, h1_eval)

    # Step 2: Orthogonalize Z^{(1)} and P^{(1)} against H2^{(1)}
    z_tr_2, z_ev_2, tf_zh2 = _apply_step(z_tr_1, h2_tr_1, z_ev_1, h2_ev_1)
    p_tr_2, p_ev_2, _ = _apply_step(p_tr_1, h2_tr_1, p_ev_1, h2_ev_1)

    # Step 3: Remove residual pressure-coupled compliance P^{(2)} from Z^{(2)}
    z_tr_clean, z_ev_clean, tf_zp = _apply_step(z_tr_2, p_tr_2, z_ev_2, p_ev_2)

    return {
        "z_tilt_removed": z_ev_2,
        "z_clean": z_ev_clean,
        "z_train_clean": z_tr_clean,
        "tf_zh1": tf_zh1,
        "tf_zh2": tf_zh2,
        "tf_zp": tf_zp,
    }


def simulate_obs_tilt_compliance_experiment(
    depth_m: float = 4000.0,
    fs: float = 1.0,
    seed: int = 202604,
) -> dict[str, np.ndarray | float]:
    """Simulate 4-channel abyssal OBS with tilt + compliance noise and buried Rayleigh wave."""
    rng = np.random.default_rng(seed)
    n_train = 32768  # ~9.1 h quiet noise window for sharp spectral transfer estimates
    n_eval = 2048    # 2048 s event window containing a buried teleseismic arrival
    n_total = n_train + n_eval

    # 1. Seafloor infragravity + microseism pressure P(t) [Pa]
    # Moderate open-ocean infragravity swell (~55 Pa RMS below cutoff f_c)
    def pressure_psd(f: np.ndarray) -> np.ndarray:
        atten = seafloor_pressure_attenuation(f, depth_m)
        rho_g = 1025.0 * G_STD
        ig_psd = (rho_g**2) * (1.2e-3 * (f / 0.01) ** (-1.5)) * (atten**2)
        micro_psd = 18.0 * np.exp(-0.5 * ((f - 0.16) / 0.03) ** 2)
        return ig_psd + micro_psd + 1e-2

    p_true = generate_band_colored_noise(rng, n_total, fs, pressure_psd)

    # 2. Bottom-current-induced horizontal tilt acceleration H1(t), H2(t) [m/s^2]
    # Strong abyssal benthic current (~ -90 dB re (m/s^2)^2/Hz at 0.01 Hz) along az=32 deg
    def tilt_psd(f: np.ndarray) -> np.ndarray:
        return 1.2e-9 * (f / 0.01) ** (-2.0) / (1.0 + (f / 0.045) ** 4) + 1e-16

    t_axis = generate_band_colored_noise(rng, n_total, fs, tilt_psd)
    t_perp = generate_band_colored_noise(rng, n_total, fs, lambda f: 0.25 * tilt_psd(f))
    az = np.deg2rad(32.0)
    h1_true = t_axis * np.cos(az) - t_perp * np.sin(az)
    h2_true = t_axis * np.sin(az) + t_perp * np.cos(az)

    # 3. Physical coupling into vertical acceleration Z [m/s^2]
    # (a) Instrument tilt misalignment: psi_1 = 2.8 deg, psi_2 = -1.9 deg
    psi1 = np.deg2rad(2.8)
    psi2 = np.deg2rad(-1.9)
    z_tilt = np.tan(psi1) * h1_true + np.tan(psi2) * h2_true

    # (b) Elastic seafloor compliance: a_z(f) = -omega^2 * eta(f) * P(f)
    # Soft marine sediment overlying oceanic crust (effective mu_eff = 2.0 GPa, nu = 0.28)
    freqs_tot = np.fft.rfftfreq(n_total, d=1.0 / fs)
    p_spec = np.fft.rfft(p_true)
    z_comp_spec = np.zeros_like(p_spec)
    pos = freqs_tot > 0.0
    k_pos = solve_gravity_wave_wavenumber(freqs_tot[pos], depth_m)
    omega_pos = 2.0 * np.pi * freqs_tot[pos]
    eta_pos = (1.0 - 0.28) / (2.0e9 * k_pos)
    z_comp_spec[pos] = -(omega_pos**2) * eta_pos * p_spec[pos]
    z_comp = np.fft.irfft(z_comp_spec, n=n_total)

    # (c) Uncorrelated seismic background + sensor self-noise (near Peterson NLNM)
    z_bg = generate_band_colored_noise(rng, n_total, fs, lambda f: 1.5e-16 * np.ones_like(f))
    h1_self = generate_band_colored_noise(rng, n_total, fs, lambda f: 1.5e-16 * np.ones_like(f))
    h2_self = generate_band_colored_noise(rng, n_total, fs, lambda f: 1.5e-16 * np.ones_like(f))
    p_self = generate_band_colored_noise(rng, n_total, fs, lambda f: 1.0e-2 * np.ones_like(f))

    # 4. Synthetic faint teleseismic Rayleigh-wave packet (distant M_w ~ 5.2 event)
    t_eval = np.arange(n_eval) / fs
    t0 = 1020.0
    tau = t_eval - t0
    env = np.exp(-0.5 * (tau / 115.0) ** 2)
    phase = 2.0 * np.pi * (0.020 * tau + 0.5 * (4.0e-5) * tau**2)
    eq_sig = 4.2e-8 * env * np.cos(phase)
    sos_bp = signal.butter(4, [0.008, 0.040], btype="bandpass", fs=fs, output="sos")
    eq_sig = signal.sosfiltfilt(sos_bp, eq_sig)

    z_all = z_tilt + z_comp + z_bg
    h1_all = h1_true + h1_self
    h2_all = h2_true + h2_self
    p_all = p_true + p_self

    z_train, h1_train, h2_train, p_train = (
        z_all[:n_train],
        h1_all[:n_train],
        h2_all[:n_train],
        p_all[:n_train],
    )
    z_eval = z_all[n_train:] + eq_sig
    h1_eval = h1_all[n_train:]
    h2_eval = h2_all[n_train:]
    p_eval = p_all[n_train:]

    res = crawford_webb_transfer_clean(
        z_train, h1_train, h2_train, p_train,
        z_eval, h1_eval, h2_eval, p_eval,
        fs=fs, nperseg=1024, coh_threshold=0.06,
    )

    # Bandpass waveforms in the compliance/teleseismic band (0.008 - 0.040 Hz) for visual & SNR check
    sos_view = signal.butter(4, [0.008, 0.040], btype="bandpass", fs=fs, output="sos")
    z_raw_bp = signal.sosfiltfilt(sos_view, z_eval)
    z_tilt_bp = signal.sosfiltfilt(sos_view, res["z_tilt_removed"])
    z_clean_bp = signal.sosfiltfilt(sos_view, res["z_clean"])
    eq_bp = signal.sosfiltfilt(sos_view, eq_sig)

    # Compute SNR (signal window [750, 1300] s vs pre-event noise [150, 650] s)
    sig_mask = (t_eval >= 750.0) & (t_eval <= 1300.0)
    noi_mask = (t_eval >= 150.0) & (t_eval <= 650.0)

    def _snr_db(trace: np.ndarray) -> float:
        rms_sig = np.sqrt(np.mean(eq_bp[sig_mask] ** 2))
        rms_err = np.sqrt(np.mean((trace[sig_mask] - eq_bp[sig_mask]) ** 2))
        return float(20.0 * np.log10(rms_sig / max(rms_err, 1e-30)))

    snr_raw_db = _snr_db(z_raw_bp)
    snr_tilt_db = _snr_db(z_tilt_bp)
    snr_clean_db = _snr_db(z_clean_bp)
    corr_raw = float(np.corrcoef(z_raw_bp[sig_mask], eq_bp[sig_mask])[0, 1])
    corr_clean = float(np.corrcoef(z_clean_bp[sig_mask], eq_bp[sig_mask])[0, 1])
    noi_reduction_db = float(
        20.0
        * np.log10(
            np.sqrt(np.mean(z_raw_bp[noi_mask] ** 2))
            / np.sqrt(np.mean(z_clean_bp[noi_mask] ** 2))
        )
    )

    return {
        "t_eval": t_eval,
        "eq_bp": eq_bp,
        "z_raw_bp": z_raw_bp,
        "z_tilt_bp": z_tilt_bp,
        "z_clean_bp": z_clean_bp,
        "snr_raw_db": snr_raw_db,
        "snr_tilt_db": snr_tilt_db,
        "snr_clean_db": snr_clean_db,
        "snr_gain_db": snr_clean_db - snr_raw_db,
        "noi_reduction_db": noi_reduction_db,
        "corr_raw": corr_raw,
        "corr_clean": corr_clean,
    }


def ambient_noise_clock_offset(tau_causal_s: float, tau_acausal_s: float) -> tuple[float, float]:
    """Recover instrumental clock offset and true travel time from cross-correlation peaks.

    If station B's clock reads t_B = t_true + delta_t_B relative to GPS-locked station A:
      tau_causal  = +tau_AB + delta_t_B
      tau_acausal = -tau_AB + delta_t_B
    Hence:
      delta_t_B = 0.5 * (tau_causal + tau_acausal)
      tau_AB    = 0.5 * (tau_causal - tau_acausal)
    """
    clock_offset_s = 0.5 * (tau_causal_s + tau_acausal_s)
    true_traveltime_s = 0.5 * (tau_causal_s - tau_acausal_s)
    return clock_offset_s, true_traveltime_s


def simulate_clock_drift_diagnostics(
    duration_days: float = 365.0,
    seed: int = 202612,
) -> dict[str, np.ndarray | float]:
    """Simulate 1-year OCXO nonlinear aging vs. CSAC drift and monthly noise CCF recovery."""
    rng = np.random.default_rng(seed)
    days = np.linspace(0.0, duration_days, 366)
    # OCXO nonlinear drift: 1.85 ms/day linear + quadratic crystal aging + thermal transient
    ocxo_ms = (
        1.85 * days
        + 0.0018 * (days**2)
        - 32.0 * (1.0 - np.exp(-days / 45.0))
    )
    # Naive linear GPS skew interpolation between Day 0 and Day 365 shipboard syncs
    linear_gps_ms = ocxo_ms[0] + (ocxo_ms[-1] - ocxo_ms[0]) * (days / duration_days)
    # Chip-Scale Atomic Clock (CSAC) typical ~0.03 ms/day drift
    csac_ms = 0.03 * days + 0.00001 * (days**2)

    # Monthly ambient-noise cross-correlation (CCF) diagnostics against GPS-locked reference
    obs_days = np.linspace(15.0, 350.0, 12)
    true_at_obs_ms = np.interp(obs_days, days, ocxo_ms)
    tau_ab_s = 28.5  # True inter-station Rayleigh-wave travel time (~85 km at 3.0 km/s)
    ccf_sigma_ms = 5.5
    est_ms = np.zeros_like(obs_days)
    for idx, dt_true_ms in enumerate(true_at_obs_ms):
        dt_true_s = dt_true_ms * 1e-3
        # Symmetric seasonal velocity perturbation (+-0.08% = +-23 ms) cancels out in clock estimate
        vel_shift_s = 0.023 * np.sin(2.0 * np.pi * obs_days[idx] / 365.0)
        tau_plus = (tau_ab_s + vel_shift_s) + dt_true_s + rng.normal(0.0, ccf_sigma_ms * 1e-3)
        tau_minus = -(tau_ab_s + vel_shift_s) + dt_true_s + rng.normal(0.0, ccf_sigma_ms * 1e-3)
        dt_hat_s, _ = ambient_noise_clock_offset(tau_plus, tau_minus)
        est_ms[idx] = dt_hat_s * 1e3

    max_linear_err_ms = float(np.max(np.abs(ocxo_ms - linear_gps_ms)))
    rms_ccf_err_ms = float(np.sqrt(np.mean((est_ms - true_at_obs_ms) ** 2)))
    final_ocxo_ms = float(ocxo_ms[-1])
    final_csac_ms = float(csac_ms[-1])

    return {
        "days": days,
        "ocxo_ms": ocxo_ms,
        "linear_gps_ms": linear_gps_ms,
        "csac_ms": csac_ms,
        "obs_days": obs_days,
        "est_ms": est_ms,
        "ccf_sigma_ms": ccf_sigma_ms,
        "max_linear_err_ms": max_linear_err_ms,
        "rms_ccf_err_ms": rms_ccf_err_ms,
        "final_ocxo_ms": final_ocxo_ms,
        "final_csac_ms": final_csac_ms,
    }


def make_figure(out_path: Path) -> dict[str, float]:
    """Generate 3-panel Chapter 12 figure and return summary metrics."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    obs = simulate_obs_tilt_compliance_experiment(depth_m=4000.0, fs=1.0)
    clk = simulate_clock_drift_diagnostics(duration_days=365.0)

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

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.6), dpi=245)

    # --- Panel (a): Gravity-wave seafloor pressure attenuation & compliance cutoff ---
    ax0 = axes[0]
    freqs = np.logspace(np.log10(0.002), np.log10(0.35), 400)
    depths = [
        (100.0, "#d95f02", "100 m (shelf)"),
        (500.0, "#7570b3", "500 m (slope)"),
        (2000.0, "#1b9e77", "2,000 m (flank)"),
        (4500.0, "#1f78b4", "4,500 m (abyssal)"),
    ]
    ax0.axvspan(0.05, 0.08, color="#fee8c8", alpha=0.75, label="Primary microseism")
    ax0.axvspan(0.10, 0.30, color="#fdbb84", alpha=0.45, label="Secondary microseism")
    for h_m, col, lbl in depths:
        att_db = 20.0 * np.log10(np.maximum(seafloor_pressure_attenuation(freqs, h_m), 1e-6))
        fc = compliance_cutoff_frequency(h_m)
        ax0.semilogx(freqs, att_db, color=col, lw=2.0, label=f"{lbl} ($f_c$={fc:.3f} Hz)")
        ax0.axvline(fc, color=col, ls=":", lw=1.1, alpha=0.85)

    ax0.axhline(-48.6, color="0.45", ls="--", lw=0.9)
    ax0.text(0.0023, -45.5, r"Cutoff $kH = 2\pi$ ($-48.6\,$dB)", fontsize=7.8, color="0.3")
    ax0.set_xlim(0.002, 0.35)
    ax0.set_ylim(-80, 4)
    ax0.set_xlabel("Frequency (Hz)")
    ax0.set_ylabel("Seafloor Pressure Factor $20\\log_{10}[\\mathrm{sech}(kH)]$ (dB)")
    ax0.set_title("(a) Infragravity Compliance Cutoff vs. Depth")
    ax0.grid(True, which="both", ls=":", alpha=0.45)
    ax0.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.3)

    # --- Panel (b): Crawford-Webb tilt & compliance cleaning recovering buried arrival ---
    ax1 = axes[1]
    t_eval = obs["t_eval"]
    win = (t_eval >= 550.0) & (t_eval <= 1500.0)
    t_w = t_eval[win]
    scale = 1e9  # Convert m/s^2 -> nm/s^2
    # Offset traces vertically for crystal-clear visual comparison
    offset_step = 430.0
    ax1.plot(
        t_w, obs["z_raw_bp"][win] * scale + 2 * offset_step,
        color="#c0392b", lw=1.0, alpha=0.88,
        label=f"Raw Z (SNR {obs['snr_raw_db']:+.1f} dB)",
    )
    ax1.plot(
        t_w, obs["z_tilt_bp"][win] * scale + 1 * offset_step,
        color="#e67e22", lw=1.1, alpha=0.92,
        label=f"Tilt-only removed ({obs['snr_tilt_db']:+.1f} dB)",
    )
    ax1.plot(
        t_w, obs["z_clean_bp"][win] * scale,
        color="#1f78b4", lw=1.5,
        label=f"Tilt + compliance ({obs['snr_clean_db']:+.1f} dB)",
    )
    ax1.plot(
        t_w, obs["eq_bp"][win] * scale,
        color="black", lw=1.0, ls="--", alpha=0.9,
        label=f"True $M_w$ arrival ($r$={obs['corr_clean']:.2f})",
    )
    ax1.axvspan(750, 1300, color="#d9edf7", alpha=0.35, zorder=0)
    ax1.set_xlim(550, 1500)
    ax1.set_ylim(-140.0, 1560.0)
    ax1.set_yticks([0.0, offset_step, 2 * offset_step])
    ax1.set_yticklabels(["Cleaned\n(T+C)", "Tilt\nOnly", "Raw Z"])
    ax1.set_xlabel("Time in Event Window (s)")
    ax1.set_ylabel("Vertical Accel. (offset, $430\\,\\mathrm{nm\\,s^{-2}}$/step)")
    ax1.set_title(
        f"(b) 4-Ch OBS Cleaning (+{obs['snr_gain_db']:.1f} dB SNR Gain)"
    )
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.4)

    # --- Panel (c): Nonlinear OCXO vs. CSAC clock drift & ambient-noise CCF recovery ---
    ax2 = axes[2]
    ax2.plot(
        clk["days"], clk["ocxo_ms"], color="#1f78b4", lw=2.2,
        label=f"True OCXO drift ({clk['final_ocxo_ms']:.0f} ms/yr)",
    )
    ax2.plot(
        clk["days"], clk["linear_gps_ms"], color="#d95f02", lw=1.5, ls="--",
        label=f"Linear GPS skew (max err {clk['max_linear_err_ms']:.0f} ms)",
    )
    ax2.errorbar(
        clk["obs_days"], clk["est_ms"], yerr=clk["ccf_sigma_ms"],
        fmt="o", color="#1b9e77", ms=4.5, capsize=2.5, lw=1.1,
        label=f"Noise CCF $(\\tau_++\\tau_-)/2$ (RMS {clk['rms_ccf_err_ms']:.1f} ms)",
    )
    ax2.plot(
        clk["days"], clk["csac_ms"], color="#6a3d9a", lw=1.8, ls="-.",
        label=f"CSAC atomic clock ({clk['final_csac_ms']:.1f} ms/yr)",
    )
    # Annotate mid-deployment linear interpolation residual
    idx_max = int(np.argmax(np.abs(clk["ocxo_ms"] - clk["linear_gps_ms"])))
    d_max = clk["days"][idx_max]
    ax2.annotate(
        "",
        xy=(d_max, clk["ocxo_ms"][idx_max]),
        xytext=(d_max, clk["linear_gps_ms"][idx_max]),
        arrowprops=dict(arrowstyle="<->", color="#c0392b", lw=1.3),
    )
    ax2.text(
        d_max - 10,
        0.5 * (clk["ocxo_ms"][idx_max] + clk["linear_gps_ms"][idx_max]) + 55,
        f"{clk['max_linear_err_ms']:.0f} ms bias",
        color="#c0392b",
        fontsize=7.8,
        fontweight="bold",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
    )
    ax2.set_xlim(0, 365)
    ax2.set_ylim(-40, 960)
    ax2.set_xlabel("Deployment Elapsed Time (days)")
    ax2.set_ylabel("Cumulative Clock Offset (ms)")
    ax2.set_title("(c) OBS Clock Drift & Ambient-Noise Diagnostics")
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    fig.tight_layout(pad=1.3)
    fig.savefig(out_path, dpi=245, bbox_inches="tight")
    plt.close(fig)

    return {
        "fc_100m": compliance_cutoff_frequency(100.0),
        "fc_500m": compliance_cutoff_frequency(500.0),
        "fc_2000m": compliance_cutoff_frequency(2000.0),
        "fc_4000m": compliance_cutoff_frequency(4000.0),
        "fc_4500m": compliance_cutoff_frequency(4500.0),
        "snr_raw_db": float(obs["snr_raw_db"]),
        "snr_tilt_db": float(obs["snr_tilt_db"]),
        "snr_clean_db": float(obs["snr_clean_db"]),
        "snr_gain_db": float(obs["snr_gain_db"]),
        "noi_reduction_db": float(obs["noi_reduction_db"]),
        "corr_raw": float(obs["corr_raw"]),
        "corr_clean": float(obs["corr_clean"]),
        "final_ocxo_ms": float(clk["final_ocxo_ms"]),
        "final_csac_ms": float(clk["final_csac_ms"]),
        "max_linear_err_ms": float(clk["max_linear_err_ms"]),
        "rms_ccf_err_ms": float(clk["rms_ccf_err_ms"]),
    }


def generate_figure(out_path: str | Path) -> dict[str, float]:
    """Alias matching repository-wide ``generate_figure`` script API."""
    return make_figure(Path(out_path))


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_path = repo_root / "figures" / "fig12_obs_tilt_compliance_cleaning.png"
    metrics = make_figure(out_path)
    print(f"Saved figure: {out_path}")
    for key, val in metrics.items():
        print(f"  {key:20s} = {val:.4f}")


if __name__ == "__main__":
    main()
