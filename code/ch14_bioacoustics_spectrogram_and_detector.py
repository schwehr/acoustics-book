#!/usr/bin/env python3
"""Chapter 14 computational demonstrations: Marine bioacoustics, detectors, and biosonar.

Generates one publication-quality three-panel figure in ``figures/``:
``fig14_whale_upcall_and_echolocation.png``:
  (a) Synthetic 2 kHz underwater passive acoustic recording containing three North Atlantic
      right whale (Eubalaena glacialis) contact upcalls (75--195 Hz upswept FM contours)
      buried in colored Wenz shipping noise and impulsive snapping-shrimp cavitation bursts,
      displayed as a background-normalized Short-Time Fourier Transform (STFT) spectrogram
      overlaid with Mellinger & Clark (2000) spectrogram-correlation kernel detection trace.
  (b) Receiver Operating Characteristic (ROC) curve and Area Under the Curve (AUC)
      benchmark across 200 synthetic 2-second acoustic clips (100 right whale upcalls +
      100 noise/snapping-shrimp negatives), demonstrating how a zero-mean 2-D spectrogram-
      correlation matched filter dramatically outperforms a naive in-band energy detector
      under non-Gaussian impulsive snapping-shrimp interference.
  (c) Odontocete biosonar click comparison: normalized power spectral density (PSD) of a
      broadband delphinid click (center ~70 kHz, Q ~ 1.6) versus a Narrowband High-Frequency
      (NBHF) harbor porpoise click (center ~130 kHz, Q ~ 9), paired with an inset showing
      a sperm whale (Physeter macrocephalus) bent-horn multipulse waveform (p0, p1, p2, p3)
      and its Teager--Kaiser Energy Operator (TKEO) envelope recovering the inter-pulse
      interval (IPI = 5.4 ms -> ~12.7 m body length via Gordon 1991).

Uses only Python stdlib + numpy + scipy + matplotlib (fully offline).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt, sosfilt, spectrogram

# Canonical acoustic constants
FS_WHALE_HZ = 2000.0        # Standard 2 kHz Kaggle/Cornell right whale sampling rate
FS_CLICK_HZ = 500_000.0     # 500 kHz high-frequency sampling rate for odontocete clicks
C_SPERMACETI_MS = 1430.0    # Nominal sound speed in sperm whale spermaceti oil (m/s)


def _maybe_scalar(val: np.ndarray, inputs: tuple[Any, ...]) -> float | np.ndarray:
    """Return a Python float if all inputs were scalars, else a float ndarray."""
    if all(np.isscalar(x) for x in inputs):
        return float(np.asarray(val).item())
    return np.asarray(val, dtype=float)


def upcall_contour_hz(
    t_rel_s: np.ndarray,
    f_start_hz: float = 75.0,
    f_end_hz: float = 195.0,
    duration_s: float = 1.10,
    exponent: float = 1.35,
) -> np.ndarray:
    """Return the concave-up instantaneous frequency contour f(t) of a right whale upcall."""
    u = np.clip(t_rel_s / duration_s, 0.0, 1.0)
    return f_start_hz + (f_end_hz - f_start_hz) * (u**exponent)


def synthesize_right_whale_upcall(
    fs_hz: float = FS_WHALE_HZ,
    duration_s: float = 1.10,
    f_start_hz: float = 75.0,
    f_end_hz: float = 195.0,
    exponent: float = 1.35,
    harmonic_ratio: float = 0.16,
) -> np.ndarray:
    """Synthesize a single unit-RMS North Atlantic right whale FM contact upcall.

    Parameters
    ----------
    fs_hz : float
        Sampling frequency in Hz (default 2000 Hz, matching Marinexplore/ICML benchmarks).
    duration_s : float
        Call duration in seconds (typical 0.8--1.4 s).
    f_start_hz, f_end_hz : float
        Initial and terminal fundamental frequencies in Hz (typical 50--250 Hz band).
    exponent : float
        Curvature exponent (>1 yields the characteristic concave-up frequency sweep).
    harmonic_ratio : float
        Relative amplitude of the weak second harmonic.
    """
    n_samples = int(round(duration_s * fs_hz))
    t = np.arange(n_samples, dtype=float) / fs_hz
    f_inst = upcall_contour_hz(t, f_start_hz, f_end_hz, duration_s, exponent)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / fs_hz

    # Smooth tapered amplitude envelope (raised cosine onset/offset)
    env = np.sin(np.pi * t / duration_s) ** 0.75
    sig = env * (np.sin(phase) + harmonic_ratio * np.sin(2.0 * phase))
    rms = float(np.sqrt(np.mean(sig**2)))
    return sig / max(rms, 1e-12)


def synthesize_wenz_and_shrimp_noise(
    duration_s: float,
    fs_hz: float = FS_WHALE_HZ,
    *,
    shrimp_rate_hz: float = 1.2,
    shrimp_amp: float = 3.2,
    seed: int = 1401,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate colored Wenz-like shipping noise plus impulsive snapping-shrimp transients.

    Returns ``(noise_total, shrimp_times_s)`` where ``noise_total`` has approximately unit
    background RMS (excluding the heavy-tailed impulsive shrimp snaps).
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * fs_hz))

    # Colored low-frequency Wenz shipping noise: ~f^(-1.5) roll-off above 35 Hz
    white = rng.standard_normal(n_samples)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs_hz)
    spec = np.fft.rfft(white)
    shaping = 1.0 / ((1.0 + (freqs / 45.0) ** 2) ** 0.75)
    shaping[0] = 0.0
    # Slight roll-off below 15 Hz to represent hydrophone high-pass filtering
    shaping *= (freqs**2) / (freqs**2 + 15.0**2)
    wenz = np.fft.irfft(spec * shaping, n=n_samples)
    wenz = wenz / max(float(np.std(wenz)), 1e-12)

    # Add non-Gaussian broadband snapping-shrimp cavitation snaps (short ~4 ms bursts)
    n_snaps = int(round(shrimp_rate_hz * duration_s))
    snap_indices = np.sort(
        rng.integers(int(0.3 * fs_hz), max(int(0.3 * fs_hz) + 1, n_samples - int(0.3 * fs_hz)), size=n_snaps)
    )
    shrimp = np.zeros(n_samples, dtype=float)
    snap_len = int(round(0.008 * fs_hz))
    t_snap = np.arange(snap_len, dtype=float) / fs_hz
    # Band-limited cavitation shock impulse (broadband within 2 kHz Nyquist window)
    sos_hp = butter(3, 120.0 / (0.5 * fs_hz), btype="highpass", output="sos")
    for idx in snap_indices:
        amp = shrimp_amp * (0.6 + 0.8 * rng.random())
        burst = rng.standard_normal(snap_len) * np.exp(-t_snap / 0.0014)
        burst[0] += 2.0  # Sharp cavitation collapse peak
        burst = sosfilt(sos_hp, burst)
        burst /= max(float(np.max(np.abs(burst))), 1e-12)
        end = min(idx + snap_len, n_samples)
        shrimp[idx:end] += amp * burst[: end - idx]

    return wenz + shrimp, snap_indices / fs_hz


def synthesize_upcall_recording(
    duration_s: float = 18.0,
    fs_hz: float = FS_WHALE_HZ,
    call_starts_s: tuple[float, ...] = (2.8, 8.9, 14.2),
    call_snrs_linear: tuple[float, ...] = (0.85, 0.72, 0.95),
    seed: int = 1401,
) -> dict[str, Any]:
    """Build a synthetic 18 s PAM recording with three right whale upcalls in Wenz + shrimp noise."""
    noise, shrimp_times = synthesize_wenz_and_shrimp_noise(
        duration_s, fs_hz=fs_hz, shrimp_rate_hz=1.3, shrimp_amp=3.4, seed=seed
    )
    x = noise.copy()
    n_samples = len(x)

    call_specs = [
        (74.0, 192.0, 1.12),
        (82.0, 204.0, 1.04),
        (70.0, 186.0, 1.16),
    ]
    call_centers_s: list[float] = []
    for k, (t0, amp) in enumerate(zip(call_starts_s, call_snrs_linear)):
        f0, f1, dur = call_specs[k % len(call_specs)]
        call = synthesize_right_whale_upcall(
            fs_hz=fs_hz, duration_s=dur, f_start_hz=f0, f_end_hz=f1
        )
        i0 = int(round(t0 * fs_hz))
        i1 = min(i0 + len(call), n_samples)
        x[i0:i1] += amp * call[: i1 - i0]
        call_centers_s.append(t0 + 0.5 * dur)

    return {
        "fs_hz": fs_hz,
        "t_s": np.arange(n_samples, dtype=float) / fs_hz,
        "signal": x,
        "call_starts_s": np.asarray(call_starts_s, dtype=float),
        "call_centers_s": np.asarray(call_centers_s, dtype=float),
        "shrimp_times_s": shrimp_times,
    }


def compute_normalized_spectrogram_db(
    x: np.ndarray,
    fs_hz: float = FS_WHALE_HZ,
    nperseg: int = 256,
    noverlap: int = 224,
    fmax_hz: float = 450.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute STFT spectrogram in dB with per-frequency median background subtraction.

    Subtracting the temporal median power in each frequency bin acts as a simple
    stationarity-preserving equalizer analogous to Per-Channel Energy Normalization (PCEN),
    whitening colored Wenz shipping noise before matched-filter correlation.
    """
    f, t, sxx = spectrogram(
        x,
        fs=fs_hz,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        mode="psd",
    )
    mask = f <= fmax_hz
    f = f[mask]
    s_db = 10.0 * np.log10(np.maximum(sxx[mask, :], 1e-18))
    # Median background removal per frequency bin (robust to transient calls & shrimp snaps)
    bg_db = np.median(s_db, axis=1, keepdims=True)
    s_norm_db = s_db - bg_db
    return f, t, s_norm_db


def build_upcall_kernel(
    freqs_hz: np.ndarray,
    dt_s: float,
    *,
    f_start_hz: float = 75.0,
    f_end_hz: float = 195.0,
    duration_s: float = 1.10,
    sigma_f_hz: float = 18.0,
) -> np.ndarray:
    """Construct a zero-mean 2-D Mellinger & Clark (2000) spectrogram-correlation kernel.

    At every time slice along the upsweep contour f_0(t), the frequency cross-section is a
    Ricker ("Mexican-hat") second-derivative Gaussian wavelet: positive along the tonal
    ridge and negative in flanking frequency guard bands. Because each time slice sums to
    zero across frequency, broadband impulsive snapping-shrimp clicks cancel out while
    swept narrowband whale upcalls integrate coherently.
    """
    n_t = max(3, int(round(duration_s / dt_s)))
    t_k = np.linspace(0.0, duration_s, n_t)
    f0 = upcall_contour_hz(t_k, f_start_hz, f_end_hz, duration_s, exponent=1.35)

    kernel = np.zeros((len(freqs_hz), n_t), dtype=float)
    for j in range(n_t):
        df = freqs_hz - f0[j]
        u2 = (df / sigma_f_hz) ** 2
        # Ricker profile: +1 at ridge center, negative sidebands around +/- sqrt(3)*sigma_f
        col = (1.0 - u2) * np.exp(-0.5 * u2)
        # Restrict support to [35, 300] Hz so DC/high bins stay strictly zero
        col[(freqs_hz < 35.0) | (freqs_hz > 300.0)] = 0.0
        # Enforce exact zero-mean per time column to reject broadband impulses
        nz = (freqs_hz >= 35.0) & (freqs_hz <= 300.0)
        if np.any(nz):
            col[nz] -= np.mean(col[nz])
        kernel[:, j] = col

    norm = float(np.linalg.norm(kernel))
    return kernel / max(norm, 1e-12)


def spectrogram_correlation_score(
    s_norm_db: np.ndarray,
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    kernel: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Slide the 2-D Mellinger--Clark kernel across a normalized spectrogram.

    Returns ``(score_times_s, score_z)`` where ``score_z`` is standardized by robust
    median / MAD statistics into an approximate detection Z-score.
    """
    dt_s = float(times_s[1] - times_s[0])
    if kernel is None:
        kernel = build_upcall_kernel(freqs_hz, dt_s)
    n_f, n_k = kernel.shape
    n_t = s_norm_db.shape[1]
    if n_t < n_k:
        raise ValueError("Spectrogram shorter than correlation kernel.")

    # Clip extreme negative dips so impulsive dropouts do not bias correlation
    s_clip = np.clip(s_norm_db, -6.0, 22.0)
    n_out = n_t - n_k + 1
    raw = np.empty(n_out, dtype=float)
    for i in range(n_out):
        patch = s_clip[:, i : i + n_k]
        raw[i] = float(np.sum(patch * kernel))

    half_k = n_k // 2
    t_out = times_s[half_k : half_k + n_out]
    med = float(np.median(raw))
    mad = float(np.median(np.abs(raw - med))) * 1.4826
    z_score = (raw - med) / max(mad, 1e-6)
    return t_out, z_score


def compute_roc_curve(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact empirical ROC (FPR, TPR) and trapezoidal AUC without scikit-learn."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Need both positive and negative examples for ROC.")

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate(([0.0], tps / n_pos))
    fpr = np.concatenate(([0.0], fps / n_neg))
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, auc


def run_detector_roc_benchmark(
    n_pos: int = 100,
    n_neg: int = 100,
    seed: int = 2013,
) -> dict[str, Any]:
    """Benchmark spectrogram correlation vs. naive band-energy detection on 2 s clips.

    Mirrors the 2 kHz, 2-second clip geometry of the Marinexplore/Cornell and ICML 2013
    Kaggle North Atlantic right whale upcall challenges, with heavy-tailed snapping-shrimp
    impulses and low-frequency shipping noise variability.
    """
    rng = np.random.default_rng(seed)
    fs_hz = FS_WHALE_HZ
    clip_s = 2.0
    n_samples = int(round(clip_s * fs_hz))

    # Precompute kernel once on canonical STFT frequency/time grid
    f_ref, t_ref, _ = compute_normalized_spectrogram_db(np.zeros(n_samples), fs_hz=fs_hz)
    dt_s = float(t_ref[1] - t_ref[0])
    kernel = build_upcall_kernel(f_ref, dt_s)
    band_mask = (f_ref >= 65.0) & (f_ref <= 225.0)

    y_true = np.concatenate((np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)))
    scores_mf = np.empty(n_pos + n_neg, dtype=float)
    scores_energy = np.empty(n_pos + n_neg, dtype=float)

    for idx in range(n_pos + n_neg):
        # Randomize ambient shipping noise scale and shrimp snap rate per clip
        ship_gain = rng.uniform(0.75, 1.55)
        shrimp_rate = rng.uniform(0.5, 2.5)
        shrimp_amp = rng.uniform(2.5, 5.5)
        noise, _ = synthesize_wenz_and_shrimp_noise(
            clip_s,
            fs_hz=fs_hz,
            shrimp_rate_hz=shrimp_rate,
            shrimp_amp=shrimp_amp,
            seed=int(rng.integers(1, 10_000_000)),
        )
        clip = ship_gain * noise

        if y_true[idx] == 1:
            f0 = rng.uniform(65.0, 92.0)
            f1 = rng.uniform(175.0, 220.0)
            dur = rng.uniform(0.88, 1.22)
            call = synthesize_right_whale_upcall(
                fs_hz=fs_hz, duration_s=dur, f_start_hz=f0, f_end_hz=f1
            )
            t0 = rng.uniform(0.15, max(0.16, clip_s - dur - 0.15))
            i0 = int(round(t0 * fs_hz))
            snr_amp = rng.uniform(0.20, 0.56) * ship_gain
            i1 = min(i0 + len(call), n_samples)
            clip[i0:i1] += snr_amp * call[: i1 - i0]

        f_c, t_c, s_norm = compute_normalized_spectrogram_db(clip, fs_hz=fs_hz)
        # Raw peak matched-filter correlation (unstandardized across 2 s clip so amplitude matters)
        s_clip = np.clip(s_norm, -6.0, 22.0)
        n_k = kernel.shape[1]
        corr_vals = [
            float(np.sum(s_clip[:, j : j + n_k] * kernel))
            for j in range(s_clip.shape[1] - n_k + 1)
        ]
        scores_mf[idx] = max(corr_vals)

        # Naive in-band RMS energy detector (65--225 Hz)
        _, _, sxx_raw = spectrogram(
            clip, fs=fs_hz, window="hann", nperseg=256, noverlap=224, mode="psd"
        )
        f_full = np.fft.rfftfreq(256, d=1.0 / fs_hz)
        bmask = (f_full >= 65.0) & (f_full <= 225.0)
        scores_energy[idx] = float(10.0 * np.log10(np.mean(sxx_raw[bmask, :]) + 1e-18))

    fpr_mf, tpr_mf, auc_mf = compute_roc_curve(y_true, scores_mf)
    fpr_en, tpr_en, auc_en = compute_roc_curve(y_true, scores_energy)

    return {
        "fpr_mf": fpr_mf,
        "tpr_mf": tpr_mf,
        "auc_mf": auc_mf,
        "fpr_energy": fpr_en,
        "tpr_energy": tpr_en,
        "auc_energy": auc_en,
        "n_clips": n_pos + n_neg,
    }


def synthesize_delphinid_click(
    fs_hz: float = FS_CLICK_HZ,
    f_center_hz: float = 70_000.0,
    sigma_t_us: float = 6.5,
    window_us: float = 400.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a broadband delphinid (e.g., Tursiops truncatus) echolocation click."""
    n = int(round(window_us * 1e-6 * fs_hz))
    t = (np.arange(n, dtype=float) - n // 2) / fs_hz
    sigma_t = sigma_t_us * 1e-6
    p = np.exp(-0.5 * (t / sigma_t) ** 2) * np.cos(2.0 * np.pi * f_center_hz * t)
    p /= max(float(np.max(np.abs(p))), 1e-12)
    return t, p


def synthesize_nbhf_porpoise_click(
    fs_hz: float = FS_CLICK_HZ,
    f_center_hz: float = 130_000.0,
    sigma_t_us: float = 19.0,
    window_us: float = 400.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a Narrowband High-Frequency (NBHF) harbor porpoise click (~130 kHz)."""
    n = int(round(window_us * 1e-6 * fs_hz))
    t = (np.arange(n, dtype=float) - n // 2) / fs_hz
    sigma_t = sigma_t_us * 1e-6
    p = np.exp(-0.5 * (t / sigma_t) ** 2) * np.cos(2.0 * np.pi * f_center_hz * t)
    p /= max(float(np.max(np.abs(p))), 1e-12)
    return t, p


def click_spectral_metrics(
    t_s: np.ndarray,
    p: np.ndarray,
) -> dict[str, Any]:
    """Compute normalized click PSD (dB), peak frequency, -3 dB bandwidth, and Q factor."""
    dt = float(t_s[1] - t_s[0])
    n_fft = max(4096, 1 << (len(p) - 1).bit_length())
    spec = np.abs(np.fft.rfft(p, n=n_fft)) ** 2
    freqs_hz = np.fft.rfftfreq(n_fft, d=dt)
    psd_db = 10.0 * np.log10(np.maximum(spec, 1e-30) / max(float(np.max(spec)), 1e-30))

    i_pk = int(np.argmax(psd_db))
    f_peak_hz = float(freqs_hz[i_pk])
    above = freqs_hz[psd_db >= -3.0]
    bw_3db_hz = float(above[-1] - above[0]) if len(above) >= 2 else 0.0
    q_3db = f_peak_hz / max(bw_3db_hz, 1e-9)
    return {
        "freqs_khz": freqs_hz / 1000.0,
        "psd_db": psd_db,
        "f_peak_khz": f_peak_hz / 1000.0,
        "bw_3db_khz": bw_3db_hz / 1000.0,
        "q_3db": q_3db,
    }


def teager_kaiser_energy(x: np.ndarray) -> np.ndarray:
    """Compute discrete Teager--Kaiser Energy Operator Psi[x(n)] = x(n)^2 - x(n-1)x(n+1)."""
    x = np.asarray(x, dtype=float)
    psi = np.zeros_like(x)
    if len(x) >= 3:
        psi[1:-1] = x[1:-1] ** 2 - x[:-2] * x[2:]
    return psi


def estimate_sperm_whale_length_gordon(ipi_ms: float | np.ndarray) -> float | np.ndarray:
    """Estimate sperm whale total body length (m) from IPI (ms) via Gordon (1991).

    Gordon (1991), J. Zool. 224(2):301--314:
        L_m = 4.833 + 1.453 * IPI_ms - 0.001 * (IPI_ms)^2
    """
    ipi = np.asarray(ipi_ms, dtype=float)
    if np.any(ipi <= 0.0):
        raise ValueError("IPI must be strictly positive (ms).")
    length_m = 4.833 + 1.453 * ipi - 0.001 * (ipi**2)
    return _maybe_scalar(length_m, (ipi_ms,))


def synthesize_sperm_whale_multipulse(
    ipi_ms: float = 5.4,
    fs_hz: float = 96_000.0,
    duration_ms: float = 24.0,
    f_center_hz: float = 12_000.0,
    seed: int = 1409,
) -> dict[str, Any]:
    """Synthesize an off-axis sperm whale bent-horn multipulse click (p0, p1, p2, p3).

    Follows Norris & Harvey (1972) and Mohl et al. (2003): the initial p0 pulse exits
    directly from the monkey lips, followed by the intense forward-focused p1 pulse after
    one round-trip through the spermaceti organ (delay = IPI), and decaying internal
    reflections p2, p3 separated by successive integer multiples of IPI.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_ms * 1e-3 * fs_hz))
    t_ms = np.arange(n, dtype=float) / fs_hz * 1000.0

    # Pulse arrival times (ms) and relative amplitudes (off-axis aspect shows clear p0..p3)
    t_p0 = 2.6
    pulse_times_ms = [t_p0 + k * ipi_ms for k in range(4)]
    pulse_amps = [0.34, 1.00, 0.44, 0.19]
    pulse_widths_ms = [0.22, 0.18, 0.24, 0.28]

    sig = np.zeros(n, dtype=float)
    for tp, amp, w in zip(pulse_times_ms, pulse_amps, pulse_widths_ms):
        dt = t_ms - tp
        sig += amp * np.exp(-0.5 * (dt / w) ** 2) * np.cos(2.0 * np.pi * (f_center_hz * 1e-3) * dt)

    # Add modest ambient background noise
    b, a = butter(3, [2000.0 / (0.5 * fs_hz), 30000.0 / (0.5 * fs_hz)], btype="bandpass")
    noise = filtfilt(b, a, rng.standard_normal(n))
    noise = 0.025 * noise / max(float(np.std(noise)), 1e-12)
    sig_noisy = sig + noise

    # Teager--Kaiser Energy Operator + smoothed envelope for IPI extraction
    tkeo = np.maximum(teager_kaiser_energy(sig_noisy), 0.0)
    win = max(5, int(round(0.35e-3 * fs_hz)))
    env = np.convolve(tkeo, np.hanning(win) / np.sum(np.hanning(win)), mode="same")
    env /= max(float(np.max(env)), 1e-12)

    # Autocorrelation of TKEO envelope over [1.5, 9.0] ms recovers exact IPI
    env_z = env - np.mean(env)
    ac = np.correlate(env_z, env_z, mode="full")[n - 1 :]
    lags_ms = np.arange(len(ac), dtype=float) / fs_hz * 1000.0
    valid = (lags_ms >= 2.0) & (lags_ms <= 9.0)
    ipi_est_ms = float(lags_ms[valid][int(np.argmax(ac[valid]))])

    return {
        "t_ms": t_ms,
        "waveform": sig_noisy,
        "tkeo_env": env,
        "pulse_times_ms": np.asarray(pulse_times_ms, dtype=float),
        "true_ipi_ms": ipi_ms,
        "est_ipi_ms": ipi_est_ms,
        "est_length_m": float(estimate_sperm_whale_length_gordon(ipi_est_ms)),
    }


def biosonar_echo_level_db(
    range_m: float | np.ndarray,
    *,
    sl_db: float = 222.0,
    ts_db: float = -35.0,
    alpha_db_per_km: float = 22.0,
) -> float | np.ndarray:
    """Compute Au (1993) active biosonar received echo level EL = SL - 2*TL + TS (dB re 1 uPa).

    Spherical spreading plus two-way high-frequency seawater absorption:
        TL(r) = 20 * log10(r) + (alpha_db_per_km / 1000) * r
    """
    r = np.asarray(range_m, dtype=float)
    if np.any(r <= 0.0):
        raise ValueError("range_m must be strictly positive.")
    tl = 20.0 * np.log10(r) + (alpha_db_per_km / 1000.0) * r
    el = sl_db - 2.0 * tl + ts_db
    return _maybe_scalar(el, (range_m,))


def generate_figure(out_path: str | Path) -> Path:
    """Generate the three-panel Chapter 14 bioacoustics figure at 250 dpi."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # 1. Panel (a) data: Right whale upcalls + Wenz + shrimp spectrogram + matched filter
    rec = synthesize_upcall_recording()
    f_spec, t_spec, s_norm = compute_normalized_spectrogram_db(
        rec["signal"], fs_hz=rec["fs_hz"], fmax_hz=400.0
    )
    dt_spec = float(t_spec[1] - t_spec[0])
    kernel = build_upcall_kernel(f_spec, dt_spec)
    t_det, z_det = spectrogram_correlation_score(s_norm, f_spec, t_spec, kernel=kernel)

    # 2. Panel (b) data: ROC curve benchmark (200 clips)
    roc = run_detector_roc_benchmark(n_pos=100, n_neg=100, seed=2013)

    # 3. Panel (c) data: Broadband dolphin vs. NBHF porpoise spectra + sperm whale IPI inset
    t_d, p_d = synthesize_delphinid_click()
    t_p, p_p = synthesize_nbhf_porpoise_click()
    m_d = click_spectral_metrics(t_d, p_d)
    m_p = click_spectral_metrics(t_p, p_p)
    sperm = synthesize_sperm_whale_multipulse(ipi_ms=5.4)

    # Colorblind-safe Okabe--Ito palette
    c_blue = "#0072B2"
    c_vermilion = "#D55E00"
    c_teal = "#009E73"
    c_purple = "#CC79A7"
    c_amber = "#E69F00"
    c_gray = "#555555"

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )

    fig = plt.figure(figsize=(12.8, 8.6), dpi=250)
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.08, 1.15], width_ratios=[1.0, 1.18], hspace=0.36, wspace=0.26
    )

    # --- Panel (a): Top full-width spectrogram + matched-filter trace + dedicated colorbar ---
    gs_top = gs[0, :].subgridspec(
        2, 2, height_ratios=[2.3, 1.0], width_ratios=[55, 1.2], hspace=0.09, wspace=0.018
    )
    ax_spec = fig.add_subplot(gs_top[0, 0])
    ax_det = fig.add_subplot(gs_top[1, 0], sharex=ax_spec)
    ax_cbar = fig.add_subplot(gs_top[:, 1])

    im = ax_spec.pcolormesh(
        t_spec,
        f_spec,
        s_norm,
        shading="auto",
        cmap="cividis",
        vmin=-3.0,
        vmax=16.0,
    )
    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label("Relative PSD (dB re median)")

    # Mark true upcall contours and sample snapping-shrimp impulsive bursts
    for k, t0 in enumerate(rec["call_starts_s"]):
        ax_spec.axvspan(t0, t0 + 1.12, color="none", ec="#FFFFFF", lw=1.1, ls="--", alpha=0.85)
        ax_spec.text(
            t0 + 0.56,
            255.0,
            f"Upcall {k + 1}",
            color="white",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.18", "fc": "#111111", "ec": "none", "alpha": 0.72},
        )
    # Annotate representative broadband vertical shrimp impulse streaks
    shrimp_label_t = float(rec["shrimp_times_s"][min(6, len(rec["shrimp_times_s"]) - 1)])
    ax_spec.annotate(
        "Snapping-shrimp\nimpulses (vertical)",
        xy=(shrimp_label_t, 330.0),
        xytext=(min(shrimp_label_t + 1.6, 11.2), 336.0),
        color="white",
        fontsize=8.0,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.2", "fc": "#111111", "ec": "none", "alpha": 0.72},
    )
    ax_spec.set_ylim(20.0, 395.0)
    ax_spec.set_ylabel("Frequency (Hz)")
    ax_spec.set_title(
        "(a) North Atlantic Right Whale Upcalls in Wenz Shipping + Snapping-Shrimp Noise & Spectrogram-Correlation Detector",
        fontweight="bold",
        pad=6,
    )
    plt.setp(ax_spec.get_xticklabels(), visible=False)

    ax_det.plot(t_det, z_det, color=c_blue, lw=1.6, label="Matched-filter Z-score")
    ax_det.axhline(4.5, color=c_vermilion, ls="--", lw=1.1, label="Threshold (Z = 4.5)")
    ax_det.fill_between(t_det, 4.5, z_det, where=(z_det >= 4.5), color=c_vermilion, alpha=0.28)
    ax_det.set_xlim(0.0, 18.0)
    ax_det.set_ylim(-2.8, max(18.0, float(np.max(z_det)) * 1.28))
    ax_det.set_xlabel("Time (s)")
    ax_det.set_ylabel("Score (Z)")
    ax_det.grid(True, ls=":", alpha=0.45)
    ax_det.legend(
        loc="upper center",
        bbox_to_anchor=(0.355, 0.99),
        ncol=2,
        frameon=True,
        framealpha=0.94,
        fontsize=8.0,
    )

    # --- Panel (b): Bottom-left ROC curve comparison ---
    ax_roc = fig.add_subplot(gs[1, 0])
    ax_roc.plot(
        roc["fpr_mf"],
        roc["tpr_mf"],
        color=c_blue,
        lw=2.2,
        label=f"Spectrogram correlation (AUC = {roc['auc_mf']:.3f})",
    )
    ax_roc.plot(
        roc["fpr_energy"],
        roc["tpr_energy"],
        color=c_vermilion,
        lw=1.8,
        ls="-.",
        label=f"In-band RMS energy (AUC = {roc['auc_energy']:.3f})",
    )
    ax_roc.plot([0.0, 1.0], [0.0, 1.0], color=c_gray, lw=1.0, ls=":", label="Random chance (AUC = 0.500)")
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.03)
    ax_roc.set_xlabel("False Positive Rate (FPR)")
    ax_roc.set_ylabel("True Positive Rate (TPR)")
    ax_roc.set_title("(b) Upcall Detector ROC Benchmark (200 Clips, 2 kHz)", fontweight="bold", pad=6)
    ax_roc.grid(True, ls=":", alpha=0.45)
    ax_roc.legend(loc="lower right", frameon=True, framealpha=0.94)
    ax_roc.text(
        0.47,
        0.34,
        "Zero-mean Ricker kernel\ncancels broadband\nsnapping-shrimp bursts",
        fontsize=8.0,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F7F9FC", "ec": c_blue, "lw": 0.9},
    )

    # --- Panel (c): Bottom-right stacked biosonar spectra (top) + sperm whale IPI (bottom) ---
    gs_bio = gs[1, 1].subgridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.46)
    ax_bio = fig.add_subplot(gs_bio[0, 0])
    ax_sp = fig.add_subplot(gs_bio[1, 0])

    ax_bio.plot(
        m_d["freqs_khz"],
        m_d["psd_db"],
        color=c_blue,
        lw=2.0,
        label=f"Delphinid click (peak {m_d['f_peak_khz']:.0f} kHz, Q = {m_d['q_3db']:.1f})",
    )
    ax_bio.plot(
        m_p["freqs_khz"],
        m_p["psd_db"],
        color=c_teal,
        lw=2.0,
        ls="--",
        label=f"NBHF porpoise click (peak {m_p['f_peak_khz']:.0f} kHz, Q = {m_p['q_3db']:.1f})",
    )
    ax_bio.axvspan(1.0, 100.0, color=c_amber, alpha=0.09)
    ax_bio.text(44.0, -34.5, "Killer whale hearing\nband (<100 kHz)", fontsize=7.6, color="#7A5200", ha="center")
    ax_bio.set_xlim(0.0, 185.0)
    ax_bio.set_ylim(-38.0, 14.5)
    ax_bio.set_xlabel("Frequency (kHz)")
    ax_bio.set_ylabel("Norm. PSD (dB)")
    ax_bio.set_title("(c) Odontocete Biosonar Spectra & Sperm Whale Multipulse IPI", fontweight="bold", pad=6)
    ax_bio.grid(True, ls=":", alpha=0.45)
    ax_bio.legend(loc="upper left", ncol=1, frameon=True, framealpha=0.94, fontsize=7.6)

    ax_sp.plot(sperm["t_ms"], sperm["waveform"], color="#777777", lw=0.85, alpha=0.8, label="Pressure waveform")
    ax_sp.plot(sperm["t_ms"], sperm["tkeo_env"], color=c_purple, lw=1.6, label="TKEO envelope")
    for k, tp in enumerate(sperm["pulse_times_ms"]):
        y_lbl = 1.07 if k == 1 else (0.56 if k == 2 else (0.44 if k == 0 else 0.28))
        ax_sp.text(tp, y_lbl, f"$p_{k}$", ha="center", fontsize=8.0, fontweight="bold")
    ax_sp.annotate(
        "",
        xy=(sperm["pulse_times_ms"][1], -0.82),
        xytext=(sperm["pulse_times_ms"][2], -0.82),
        arrowprops={"arrowstyle": "<->", "color": c_vermilion, "lw": 1.25},
    )
    ax_sp.text(
        0.5 * (sperm["pulse_times_ms"][1] + sperm["pulse_times_ms"][2]),
        -0.93,
        f"IPI = {sperm['est_ipi_ms']:.1f} ms  (Gordon 1991: L = {sperm['est_length_m']:.1f} m)",
        ha="center",
        va="top",
        fontsize=7.8,
        color=c_vermilion,
        fontweight="bold",
    )
    ax_sp.set_xlim(1.0, 21.5)
    ax_sp.set_ylim(-1.32, 1.52)
    ax_sp.set_xlabel("Sperm whale click time (ms)")
    ax_sp.set_ylabel("Norm. amp.")
    ax_sp.grid(True, ls=":", alpha=0.4)
    ax_sp.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.5)

    fig.subplots_adjust(left=0.065, right=0.94, top=0.94, bottom=0.075)
    fig.savefig(out, dpi=250)
    plt.close(fig)
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    fig_path = generate_figure(root / "figures" / "fig14_whale_upcall_and_echolocation.png")
    rec = synthesize_upcall_recording()
    f_s, t_s, s_n = compute_normalized_spectrogram_db(rec["signal"], fs_hz=rec["fs_hz"])
    t_d, z_d = spectrogram_correlation_score(s_n, f_s, t_s)
    roc = run_detector_roc_benchmark()
    sperm = synthesize_sperm_whale_multipulse(5.4)
    print(f"Saved: {fig_path}")
    print(f"Max Z-score: {np.max(z_d):.2f}")
    print(f"ROC AUC matched-filter={roc['auc_mf']:.3f}, band-energy={roc['auc_energy']:.3f}")
    print(f"Sperm whale est IPI={sperm['est_ipi_ms']:.2f} ms -> L={sperm['est_length_m']:.2f} m")
