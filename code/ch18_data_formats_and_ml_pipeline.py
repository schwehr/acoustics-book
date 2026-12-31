#!/usr/bin/env python3
"""Chapter 18 computational demonstration: Underwater acoustic features & honest ML evaluation.

Generates one publication-quality three-panel figure in ``figures/``:
``fig18_spectrogram_cnn_baseline_roc.png``:
  (a) Macro-averaged Receiver Operating Characteristic (ROC) curves for a pure-NumPy
      L2-regularized multinomial logistic (softmax) classifier across three underwater
      acoustic classes (whale FM upcall, continuous ship tonal/broadband noise, and
      impulsive click/snapping-shrimp burst) spanning 12 simulated hydrophone deployments:
      contrasting a leaky random split (clips from the same deployments shared between
      train and test), an honest deployment-grouped split using unnormalized features,
      and an honest deployment-grouped split using physics-normalized features.
  (b) Precision--Recall (PR) curves for the whale FM upcall class under a realistic
      5% rare-event operational prevalence regime, demonstrating why PR-AUC exposes
      deployment-shift false-alarm inflation far more sharply than ROC-AUC alone.
  (c) Row-normalized confusion matrix (percentages and clip counts) on the six unseen
      test deployments for the physics-normalized deployment-grouped classifier, annotated
      with Expected Calibration Error (ECE) and macro F1 score.

Uses only Python stdlib + numpy + scipy + matplotlib (fully offline).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.signal import butter, filtfilt, spectrogram

# Canonical acoustic & dataset parameters (matching 2 kHz right whale benchmark)
FS_HZ = 2000.0
CLIP_DURATION_S = 2.0
N_SAMPLES = int(FS_HZ * CLIP_DURATION_S)
CLASS_NAMES = ("Whale Upcall", "Ship Noise", "Impulsive Burst")
N_CLASSES = 3

PHYSICS_FEATURE_NAMES = (
    "Spectral Centroid",
    "Spectral Bandwidth",
    "Spectral Flatness",
    "Waveform Kurtosis",
    "Crest Factor (dB)",
    "Upcall Matched Filter",
    "Tonal Harmonicity",
    "Temporal Mod. CV",
)

RAW_BAND_FEATURE_NAMES = (
    "Raw Band 15-60 Hz",
    "Raw Band 60-220 Hz",
    "Raw Band 220-550 Hz",
    "Raw Band 550-950 Hz",
)

ALL_FEATURE_NAMES = PHYSICS_FEATURE_NAMES + RAW_BAND_FEATURE_NAMES

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_ORANGE = "#E69F00"
C_GRAY = "#555555"


@dataclass
class SoftmaxModel:
    """L2-regularized multinomial logistic regression classifier."""

    weights: np.ndarray        # shape (n_features, n_classes)
    bias: np.ndarray           # shape (n_classes,)
    mean: np.ndarray           # shape (n_features,)
    std: np.ndarray            # shape (n_features,)
    l2_reg: float

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities of shape (n_samples, n_classes)."""
        Xs = (np.asarray(X, dtype=float) - self.mean) / self.std
        logits = Xs @ self.weights + self.bias
        return softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict integer class indices of shape (n_samples,)."""
        return np.argmax(self.predict_proba(X), axis=1)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    z = np.asarray(logits, dtype=float)
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def _deployment_noise(
    rng: np.random.Generator,
    n_samples: int,
    fs_hz: float,
    *,
    spectral_slope: float,
    base_gain: float,
    strum_freq_hz: float,
    strum_amp: float,
    hi_shelf_gain: float,
) -> np.ndarray:
    """Synthesize deployment-specific colored ocean ambient noise + mooring strum."""
    white = rng.standard_normal(n_samples)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs_hz)
    spec = np.fft.rfft(white)

    # Colored ambient floor with site-specific spectral tilt and high-frequency shelf
    shape = (1.0 / np.maximum(freqs / 40.0, 0.35) ** spectral_slope)
    shape *= 1.0 + hi_shelf_gain * (freqs / (0.5 * fs_hz)) ** 1.5
    shape[0] = 0.0
    shape[freqs < 12.0] *= (freqs[freqs < 12.0] / 12.0) ** 2
    colored = np.fft.irfft(spec * shape, n=n_samples)
    colored /= max(float(np.std(colored)), 1e-12)

    # Site-specific mooring/electronic narrowband interference
    t = np.arange(n_samples, dtype=float) / fs_hz
    phase = rng.uniform(0.0, 2.0 * np.pi)
    strum = strum_amp * np.sin(2.0 * np.pi * strum_freq_hz * t + phase)
    return base_gain * (colored + strum)


def synthesize_whale_upcall_clip(
    rng: np.random.Generator,
    noise: np.ndarray,
    fs_hz: float = FS_HZ,
    snr_db: float | None = None,
) -> np.ndarray:
    """Synthesize a 2 s clip with a concave-up mysticete FM upcall in ambient noise."""
    n = len(noise)
    t_full = np.arange(n, dtype=float) / fs_hz
    dur = float(rng.uniform(0.80, 1.25))
    t0 = float(rng.uniform(0.15, max(0.20, (n / fs_hz) - dur - 0.15)))
    f0 = float(rng.uniform(62.0, 96.0))
    f1 = float(rng.uniform(175.0, 240.0))
    exp_curv = float(rng.uniform(1.15, 1.55))

    mask = (t_full >= t0) & (t_full <= t0 + dur)
    u = np.clip((t_full[mask] - t0) / dur, 0.0, 1.0)
    f_inst = f0 + (f1 - f0) * (u**exp_curv)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / fs_hz
    env = np.sin(np.pi * u) ** 0.8
    call = np.zeros(n, dtype=float)
    call[mask] = env * (np.sin(phase) + 0.18 * np.sin(2.0 * phase))
    call_rms = float(np.sqrt(np.mean(call[mask] ** 2)))
    if call_rms > 0.0:
        call /= call_rms

    noise_rms = float(np.sqrt(np.mean(noise**2)))
    # Broadband SNR in 0-1000 Hz band (-21 to -10 dB => realistic low-SNR PAM upcalls)
    target_snr_db = float(rng.uniform(-21.0, -10.0)) if snr_db is None else float(snr_db)
    sig_amp = noise_rms * (10.0 ** (target_snr_db / 20.0))
    # Realistic distant vessel hum or occasional stray snap confounder
    conf = np.zeros(n, dtype=float)
    if rng.random() < 0.45:
        f_dist = float(rng.uniform(32.0, 110.0))
        conf += 0.28 * noise_rms * np.sin(2.0 * np.pi * f_dist * t_full + rng.uniform(0, 2 * np.pi))
    if rng.random() < 0.35:
        idx = int(rng.integers(int(0.1 * fs_hz), n - int(0.1 * fs_hz)))
        wl = int(0.02 * fs_hz)
        tl = np.arange(wl, dtype=float) / fs_hz
        conf[idx : idx + wl] += 1.35 * noise_rms * np.exp(-tl / 0.004) * np.sin(2 * np.pi * 450 * tl)
    return noise + sig_amp * call + conf


def synthesize_ship_noise_clip(
    rng: np.random.Generator,
    noise: np.ndarray,
    fs_hz: float = FS_HZ,
    snr_db: float | None = None,
) -> np.ndarray:
    """Synthesize a 2 s clip of continuous vessel blade-rate tonals + cavitation noise."""
    n = len(noise)
    t = np.arange(n, dtype=float) / fs_hz

    # Blade-rate harmonic comb + auxiliary machinery tonal (with slight RPM sweep)
    f_br = float(rng.uniform(22.0, 48.0))
    rpm_sweep = float(rng.uniform(-0.08, 0.14))
    tonal = np.zeros(n, dtype=float)
    for h in range(1, 5):
        amp_h = 1.0 / (h**0.65)
        f_inst = h * f_br * (1.0 + rpm_sweep * (t / max(t[-1], 1e-6)))
        phase = 2.0 * np.pi * np.cumsum(f_inst) / fs_hz + rng.uniform(0.0, 2.0 * np.pi)
        tonal += amp_h * np.sin(phase)
    f_mach = float(rng.uniform(95.0, 240.0))
    tonal += 0.50 * np.sin(2.0 * np.pi * f_mach * t + rng.uniform(0.0, 2.0 * np.pi))

    # Sustained broadband propeller cavitation continuum (band-shaped 50-550 Hz)
    raw_cav = rng.standard_normal(n)
    b, a = butter(3, [50.0 / (0.5 * fs_hz), 550.0 / (0.5 * fs_hz)], btype="band")
    cav = filtfilt(b, a, raw_cav)
    cav /= max(float(np.std(cav)), 1e-12)
    tonal /= max(float(np.std(tonal)), 1e-12)

    ship = 0.58 * tonal + 0.81 * cav
    ship /= max(float(np.std(ship)), 1e-12)

    noise_rms = float(np.sqrt(np.mean(noise**2)))
    target_snr_db = float(rng.uniform(-12.5, -3.5)) if snr_db is None else float(snr_db)
    sig_amp = noise_rms * (10.0 ** (target_snr_db / 20.0))
    # Occasional weak stray click or biological/machinery upsweep confounder
    conf = np.zeros(n, dtype=float)
    if rng.random() < 0.35:
        idx = int(rng.integers(int(0.1 * fs_hz), n - int(0.1 * fs_hz)))
        wl = int(0.02 * fs_hz)
        tl = np.arange(wl, dtype=float) / fs_hz
        conf[idx : idx + wl] += 1.25 * noise_rms * np.exp(-tl / 0.004) * np.sin(2 * np.pi * 520 * tl)
    return noise + sig_amp * ship + conf


def synthesize_impulsive_burst_clip(
    rng: np.random.Generator,
    noise: np.ndarray,
    fs_hz: float = FS_HZ,
    snr_db: float | None = None,
) -> np.ndarray:
    """Synthesize a 2 s clip with impulsive snapping-shrimp / click transient bursts."""
    n = len(noise)
    burst = np.zeros(n, dtype=float)
    n_events = int(rng.integers(2, 7))
    event_centers = rng.integers(int(0.08 * fs_hz), n - int(0.08 * fs_hz), size=n_events)

    for idx in event_centers:
        win_len = int(0.032 * fs_hz)  # 32 ms transient window
        t_local = np.arange(win_len, dtype=float) / fs_hz
        tau = float(rng.uniform(0.0025, 0.0075))
        f_ring = float(rng.uniform(220.0, 780.0))
        pulse = (
            np.exp(-t_local / tau)
            * (np.sin(2.0 * np.pi * f_ring * t_local) + 0.50 * rng.standard_normal(win_len))
        )
        pulse *= float(rng.uniform(0.55, 1.35))
        end = min(n, idx + win_len)
        burst[idx:end] += pulse[: end - idx]

    burst_rms = float(np.sqrt(np.mean(burst**2)))
    if burst_rms > 0.0:
        burst /= burst_rms

    noise_rms = float(np.sqrt(np.mean(noise**2)))
    target_snr_db = float(rng.uniform(-12.5, -3.5)) if snr_db is None else float(snr_db)
    sig_amp = noise_rms * (10.0 ** (target_snr_db / 20.0))
    return noise + sig_amp * burst


def _build_upcall_kernel(freqs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Build a zero-mean 2-D spectrogram matched-filter kernel for a 75-205 Hz FM upcall."""
    f_mask = (freqs >= 45.0) & (freqs <= 280.0)
    f_sub = freqs[f_mask]
    dt = float(times[1] - times[0]) if len(times) > 1 else 0.032
    n_kt = max(6, int(round(1.0 / dt)))
    t_rel = np.linspace(0.0, 1.0, n_kt)
    f_track = 75.0 + 130.0 * (t_rel**1.35)

    F, _ = np.meshgrid(f_sub, t_rel, indexing="ij")
    F_tr = f_track[None, :]
    sigma_f = 18.0
    # Mexican-hat profile along frequency axis for zero-mean broadband-impulse rejection
    d = (F - F_tr) / sigma_f
    kernel = (1.0 - d**2) * np.exp(-0.5 * d**2)
    kernel -= np.mean(kernel)
    norm = float(np.linalg.norm(kernel))
    return kernel / max(norm, 1e-12)


def extract_acoustic_features(clip: np.ndarray, fs_hz: float = FS_HZ) -> np.ndarray:
    """Extract 8 physics-normalized features + 4 raw absolute sub-band levels (12 total).

    Physics-normalized features (indices 0..7) are scale- and background-invariant:
      0: spectral_centroid_hz (normalized to Nyquist)
      1: spectral_bandwidth_hz (normalized to Nyquist)
      2: spectral_flatness (Wiener entropy, 0..1)
      3: waveform_kurtosis (excess kurtosis, log1p-compressed for stability)
      4: crest_factor_db (peak-to-RMS in dB)
      5: upcall_matched_filter_score (2-D zero-mean spectrogram correlation peak)
      6: tonal_harmonicity (max-to-median PSD ratio in 25-300 Hz, dB)
      7: temporal_modulation_cv (short-time frame RMS coefficient of variation)

    Raw absolute sub-band levels (indices 8..11) capture unnormalized dB band power
    (which carries deployment-specific ambient-noise and gain shortcuts if unnormalized).
    """
    x = np.asarray(clip, dtype=float)
    x_zero = x - float(np.mean(x))
    rms = max(float(np.sqrt(np.mean(x_zero**2))), 1e-12)
    x_unit = x_zero / rms

    # STFT spectrogram on unit-RMS waveform for physics-invariant features
    freqs, times, Sxx = spectrogram(
        x_unit,
        fs=fs_hz,
        window="hann",
        nperseg=256,
        noverlap=192,
        mode="psd",
    )
    psd_mean = np.mean(Sxx, axis=1) + 1e-15
    valid = (freqs >= 20.0) & (freqs <= 950.0)
    f_v = freqs[valid]
    p_v = psd_mean[valid]
    p_sum = float(np.sum(p_v))

    # 1 & 2. Spectral centroid & bandwidth (normalized to Nyquist)
    nyq = 0.5 * fs_hz
    centroid = float(np.sum(f_v * p_v) / p_sum)
    bandwidth = float(np.sqrt(np.sum(((f_v - centroid) ** 2) * p_v) / p_sum))

    # 3. Spectral flatness (geometric mean / arithmetic mean)
    flatness = float(np.exp(np.mean(np.log(p_v))) / np.mean(p_v))

    # 4. Excess kurtosis on 20-950 Hz band (log-compressed)
    m4 = float(np.mean(x_unit**4))
    excess_kurt = max(m4 - 3.0, -2.0)
    kurt_feat = float(np.sign(excess_kurt) * np.log1p(abs(excess_kurt)))

    # 5. Crest factor (dB)
    peak = float(np.max(np.abs(x_unit)))
    crest_db = float(20.0 * np.log10(max(peak, 1e-12)))

    # 6. 2-D zero-mean spectrogram matched-filter correlation score (background-normalized dB)
    S_db = 10.0 * np.log10(Sxx + 1e-15)
    S_norm = S_db - np.median(S_db, axis=1, keepdims=True)
    f_mask = (freqs >= 45.0) & (freqs <= 280.0)
    S_sub = S_norm[f_mask, :]
    kernel = _build_upcall_kernel(freqs, times)
    kf, kt = kernel.shape
    max_corr = -1e9
    if S_sub.shape[1] >= kt and S_sub.shape[0] == kf:
        for start_t in range(S_sub.shape[1] - kt + 1):
            patch = S_sub[:, start_t : start_t + kt]
            p_std = float(np.std(patch))
            if p_std > 1e-9:
                c_val = float(np.sum((patch - np.mean(patch)) * kernel) / (p_std * np.sqrt(patch.size)))
                if c_val > max_corr:
                    max_corr = c_val
    if max_corr < -1e8:
        max_corr = 0.0

    # 7. Tonal harmonicity: peak-to-median PSD ratio in 25-300 Hz (dB)
    low_mask = (freqs >= 25.0) & (freqs <= 300.0)
    p_low = psd_mean[low_mask]
    tonal_db = float(10.0 * np.log10(np.max(p_low) / max(float(np.median(p_low)), 1e-15)))

    # 8. Temporal modulation CV across short frames (100 ms)
    frame_len = int(0.10 * fs_hz)
    n_frames = len(x_unit) // frame_len
    frames = x_unit[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    mod_cv = float(np.std(frame_rms) / max(float(np.mean(frame_rms)), 1e-12))

    # 9..12. Raw unnormalized absolute sub-band levels (dB, carrying site gain/noise shortcuts)
    _, _, Sxx_raw = spectrogram(
        x_zero,
        fs=fs_hz,
        window="hann",
        nperseg=256,
        noverlap=192,
        mode="psd",
    )
    psd_raw = np.mean(Sxx_raw, axis=1) + 1e-15
    bands = ((15.0, 60.0), (60.0, 220.0), (220.0, 550.0), (550.0, 950.0))
    raw_band_db = []
    for f_lo, f_hi in bands:
        bm = (freqs >= f_lo) & (freqs < f_hi)
        raw_band_db.append(float(10.0 * np.log10(np.mean(psd_raw[bm]))))

    return np.array(
        [
            centroid / nyq,
            bandwidth / nyq,
            flatness,
            kurt_feat,
            crest_db,
            max_corr,
            tonal_db,
            mod_cv,
            *raw_band_db,
        ],
        dtype=float,
    )


def generate_deployment_dataset(
    n_deployments: int = 12,
    clips_per_deployment: int = 60,
    seed: int = 18042,
) -> dict[str, Any]:
    """Generate a multi-deployment 3-class underwater acoustic feature dataset.

    Each deployment has distinct acoustic site properties (hydrophone gain, ambient
    spectral tilt, mooring strum frequency, and site-specific class prevalence),
    faithfully reproducing the real-world source of deployment leakage in PAM benchmarks.
    """
    rng = np.random.default_rng(seed)

    # Site-specific class prevalence archetypes (whale-rich shelf, shipping lane, noisy reef)
    # Train deployments (0..7) and test deployments (8..11) have different site-to-class couplings!
    # In train deployments, gain/tilt correlates strongly with dominant local class;
    # in unseen test deployments, the environmental correlation shifts (domain shift!).
    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    dep_list: list[int] = []

    for dep in range(n_deployments):
        archetype = dep % 3
        is_test_dep = dep >= 6

        if archetype == 0:
            probs = np.array([0.66, 0.17, 0.17])
            if not is_test_dep:
                base_gain = float(rng.uniform(0.35, 0.50))
                slope = float(rng.uniform(1.30, 1.50))
                hi_shelf = float(rng.uniform(0.05, 0.15))
            else:
                # Domain shift on unseen test mooring (different hydrophone gain & noise floor)
                base_gain = float(rng.uniform(1.90, 2.50))
                slope = float(rng.uniform(0.85, 1.05))
                hi_shelf = float(rng.uniform(0.70, 1.05))
        elif archetype == 1:
            probs = np.array([0.17, 0.66, 0.17])
            if not is_test_dep:
                base_gain = float(rng.uniform(1.85, 2.40))
                slope = float(rng.uniform(1.50, 1.75))
                hi_shelf = float(rng.uniform(0.15, 0.30))
            else:
                base_gain = float(rng.uniform(0.35, 0.55))
                slope = float(rng.uniform(0.90, 1.10))
                hi_shelf = float(rng.uniform(0.75, 1.10))
        else:
            probs = np.array([0.17, 0.17, 0.66])
            if not is_test_dep:
                base_gain = float(rng.uniform(0.90, 1.15))
                slope = float(rng.uniform(0.75, 0.95))
                hi_shelf = float(rng.uniform(0.90, 1.25))
            else:
                base_gain = float(rng.uniform(0.40, 0.60))
                slope = float(rng.uniform(1.35, 1.55))
                hi_shelf = float(rng.uniform(0.10, 0.25))

        strum_freq = float(rng.uniform(14.0, 21.0) + 1.5 * dep)
        strum_amp = float(rng.uniform(0.08, 0.20))

        labels = rng.choice(N_CLASSES, size=clips_per_deployment, p=probs)
        for cls in labels:
            noise = _deployment_noise(
                rng,
                N_SAMPLES,
                FS_HZ,
                spectral_slope=slope,
                base_gain=base_gain,
                strum_freq_hz=strum_freq,
                strum_amp=strum_amp,
                hi_shelf_gain=hi_shelf,
            )
            if cls == 0:
                clip = synthesize_whale_upcall_clip(rng, noise, FS_HZ)
            elif cls == 1:
                clip = synthesize_ship_noise_clip(rng, noise, FS_HZ)
            else:
                clip = synthesize_impulsive_burst_clip(rng, noise, FS_HZ)
            X_list.append(extract_acoustic_features(clip, FS_HZ))
            y_list.append(int(cls))
            dep_list.append(dep)

    return {
        "X_all": np.vstack(X_list),
        "X_physics": np.vstack(X_list)[:, : len(PHYSICS_FEATURE_NAMES)],
        "y": np.asarray(y_list, dtype=int),
        "deployments": np.asarray(dep_list, dtype=int),
    }


def fit_softmax_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    l2_reg: float = 0.05,
    n_classes: int = N_CLASSES,
) -> SoftmaxModel:
    """Fit an L2-regularized multinomial logistic classifier using L-BFGS-B.

    Standardization statistics (mean, std) are fit strictly on ``X_train`` to
    prevent train/test preprocessing leakage.
    """
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train, dtype=int)
    n_samples, n_features = X.shape

    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    Xs = (X - mean) / std

    Y_onehot = np.zeros((n_samples, n_classes), dtype=float)
    Y_onehot[np.arange(n_samples), y] = 1.0

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        W = params[: n_features * n_classes].reshape(n_features, n_classes)
        b = params[n_features * n_classes :]
        probs = softmax(Xs @ W + b)
        eps = 1e-15
        nll = -float(np.mean(np.sum(Y_onehot * np.log(np.clip(probs, eps, 1.0)), axis=1)))
        loss = nll + 0.5 * l2_reg * float(np.sum(W * W))

        diff = (probs - Y_onehot) / n_samples
        grad_W = Xs.T @ diff + l2_reg * W
        grad_b = np.sum(diff, axis=0)
        return loss, np.concatenate([grad_W.ravel(), grad_b])

    init_params = np.zeros(n_features * n_classes + n_classes, dtype=float)
    res = minimize(loss_and_grad, init_params, method="L-BFGS-B", jac=True)
    W_opt = res.x[: n_features * n_classes].reshape(n_features, n_classes)
    b_opt = res.x[n_features * n_classes :]
    return SoftmaxModel(weights=W_opt, bias=b_opt, mean=mean, std=std, l2_reg=l2_reg)


def stratified_random_split(
    y: np.ndarray,
    test_fraction: float = 1.0 / 3.0,
    seed: int = 18099,
) -> tuple[np.ndarray, np.ndarray]:
    """Leaky random stratified split ignoring deployment boundaries."""
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_fraction))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    return np.asarray(sorted(train_idx), dtype=int), np.asarray(sorted(test_idx), dtype=int)


def group_deployment_split(
    deployments: np.ndarray,
    test_deployments: tuple[int, ...] = (6, 7, 8, 9, 10, 11),
) -> tuple[np.ndarray, np.ndarray]:
    """Honest group-by-deployment split holding out entire unseen deployments."""
    test_mask = np.isin(deployments, test_deployments)
    train_idx = np.where(~test_mask)[0]
    test_idx = np.where(test_mask)[0]
    return train_idx, test_idx


def compute_roc_curve(y_true_bin: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact binary ROC curve (FPR, TPR) and trapezoidal AUC."""
    y_b = np.asarray(y_true_bin, dtype=int)
    s = np.asarray(y_score, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y_b[order]

    n_pos = int(np.sum(y_sorted == 1))
    n_neg = int(np.sum(y_sorted == 0))
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / n_pos, [1.0]])
    fpr = np.concatenate([[0.0], fps / n_neg, [1.0]])
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, auc


def compute_macro_roc(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_grid: int = 300,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute macro-averaged one-vs-rest ROC curve on a uniform FPR grid."""
    fpr_grid = np.linspace(0.0, 1.0, n_grid)
    tpr_sum = np.zeros_like(fpr_grid)
    aucs: list[float] = []
    for c in range(probs.shape[1]):
        fpr_c, tpr_c, auc_c = compute_roc_curve((y_true == c).astype(int), probs[:, c])
        tpr_sum += np.interp(fpr_grid, fpr_c, tpr_c)
        aucs.append(auc_c)
    tpr_macro = tpr_sum / probs.shape[1]
    tpr_macro[0] = 0.0
    tpr_macro[-1] = 1.0
    return fpr_grid, tpr_macro, float(np.mean(aucs))


def compute_pr_curve(
    y_true_bin: np.ndarray,
    y_score: np.ndarray,
    *,
    target_prevalence: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute binary Precision--Recall curve and Average Precision (AP).

    If ``target_prevalence`` is provided (e.g. 0.05 for rare-event passive acoustic
    monitoring), Bayes-reweights precision at every operating threshold while preserving
    exact TPR and FPR:
        Precision(pi) = (pi * TPR) / (pi * TPR + (1 - pi) * FPR).
    """
    y_b = np.asarray(y_true_bin, dtype=int)
    s = np.asarray(y_score, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y_b[order]

    n_pos = int(np.sum(y_sorted == 1))
    n_neg = int(np.sum(y_sorted == 0))
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([1.0, 0.0]), 0.0

    tps = np.cumsum(y_sorted == 1).astype(float)
    fps = np.cumsum(y_sorted == 0).astype(float)
    recall = tps / n_pos
    fpr = fps / n_neg

    if target_prevalence is None:
        precision = tps / np.maximum(tps + fps, 1e-12)
    else:
        pi = float(target_prevalence)
        precision = (pi * recall) / np.maximum(pi * recall + (1.0 - pi) * fpr, 1e-12)

    recall_full = np.concatenate([[0.0], recall])
    precision_full = np.concatenate([[precision[0]], precision])
    ap = float(np.sum(np.diff(recall_full) * precision_full[1:]))
    return recall_full, precision_full, ap


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int = N_CLASSES,
) -> np.ndarray:
    """Compute integer confusion matrix C[true, pred]."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1
    return cm


def compute_macro_f1(cm: np.ndarray) -> float:
    """Compute macro-averaged F1 score from a confusion matrix."""
    f1s: list[float] = []
    for c in range(cm.shape[0]):
        tp = float(cm[c, c])
        fp = float(np.sum(cm[:, c]) - tp)
        fn = float(np.sum(cm[c, :]) - tp)
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute top-label Expected Calibration Error (ECE) over uniform confidence bins."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(mask):
            acc_b = float(np.mean(correct[mask]))
            conf_b = float(np.mean(conf[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc_b - conf_b)
    return float(ece)


def compute_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute multiclass Brier score (mean squared probability error)."""
    Y_oh = np.zeros_like(probs)
    Y_oh[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - Y_oh) ** 2, axis=1)))


def run_benchmark(seed: int = 18042) -> dict[str, Any]:
    """Run full three-regime underwater acoustic ML benchmark and return all metrics."""
    ds = generate_deployment_dataset(n_deployments=12, clips_per_deployment=80, seed=seed)
    X_all = ds["X_all"]
    X_phys = ds["X_physics"]
    y = ds["y"]
    deps = ds["deployments"]

    # Regime 1: Leaky random split on deployments 0..5 (same deployments in train & test)
    seen_mask = deps < 6
    tr_rand_rel, te_rand_rel = stratified_random_split(y[seen_mask], test_fraction=1.0 / 3.0, seed=seed + 7)
    X_seen_all = X_all[seen_mask]
    y_seen = y[seen_mask]
    model_leaky = fit_softmax_classifier(X_seen_all[tr_rand_rel], y_seen[tr_rand_rel], l2_reg=0.02)
    probs_leaky = model_leaky.predict_proba(X_seen_all[te_rand_rel])
    y_test_leaky = y_seen[te_rand_rel]

    # Regime 2: Honest deployment-grouped split (train deps 0..5, unseen test deps 6..11) — raw+physics
    tr_grp, te_grp = group_deployment_split(deps, test_deployments=(6, 7, 8, 9, 10, 11))
    model_grp_raw = fit_softmax_classifier(X_all[tr_grp], y[tr_grp], l2_reg=0.02)
    probs_grp_raw = model_grp_raw.predict_proba(X_all[te_grp])
    y_test_grp = y[te_grp]

    # Regime 3: Honest deployment-grouped split — physics-normalized invariant features ONLY
    model_grp_phys = fit_softmax_classifier(X_phys[tr_grp], y[tr_grp], l2_reg=0.02)
    probs_grp_phys = model_grp_phys.predict_proba(X_phys[te_grp])

    # ROC curves (macro-averaged)
    fpr_l, tpr_l, auc_l = compute_macro_roc(y_test_leaky, probs_leaky)
    fpr_gr, tpr_gr, auc_gr = compute_macro_roc(y_test_grp, probs_grp_raw)
    fpr_gp, tpr_gp, auc_gp = compute_macro_roc(y_test_grp, probs_grp_phys)

    # Rare-event (5% prevalence) Precision--Recall curves for Whale Upcall (class 0)
    pi_rare = 0.05
    rec_l, prec_l, ap_l = compute_pr_curve((y_test_leaky == 0).astype(int), probs_leaky[:, 0], target_prevalence=pi_rare)
    rec_gr, prec_gr, ap_gr = compute_pr_curve((y_test_grp == 0).astype(int), probs_grp_raw[:, 0], target_prevalence=pi_rare)
    rec_gp, prec_gp, ap_gp = compute_pr_curve((y_test_grp == 0).astype(int), probs_grp_phys[:, 0], target_prevalence=pi_rare)

    # Confusion matrices, F1, ECE, Brier
    cm_leaky = compute_confusion_matrix(y_test_leaky, np.argmax(probs_leaky, axis=1))
    cm_grp_raw = compute_confusion_matrix(y_test_grp, np.argmax(probs_grp_raw, axis=1))
    cm_grp_phys = compute_confusion_matrix(y_test_grp, np.argmax(probs_grp_phys, axis=1))

    return {
        "n_total": len(y),
        "n_train_grp": len(tr_grp),
        "n_test_grp": len(te_grp),
        "n_test_leaky": len(te_rand_rel),
        "pi_rare": pi_rare,
        "roc_leaky": (fpr_l, tpr_l, auc_l),
        "roc_grp_raw": (fpr_gr, tpr_gr, auc_gr),
        "roc_grp_phys": (fpr_gp, tpr_gp, auc_gp),
        "pr_leaky": (rec_l, prec_l, ap_l),
        "pr_grp_raw": (rec_gr, prec_gr, ap_gr),
        "pr_grp_phys": (rec_gp, prec_gp, ap_gp),
        "cm_leaky": cm_leaky,
        "cm_grp_raw": cm_grp_raw,
        "cm_grp_phys": cm_grp_phys,
        "acc_leaky": float(np.mean(np.argmax(probs_leaky, axis=1) == y_test_leaky)),
        "acc_grp_raw": float(np.mean(np.argmax(probs_grp_raw, axis=1) == y_test_grp)),
        "acc_grp_phys": float(np.mean(np.argmax(probs_grp_phys, axis=1) == y_test_grp)),
        "f1_leaky": compute_macro_f1(cm_leaky),
        "f1_grp_raw": compute_macro_f1(cm_grp_raw),
        "f1_grp_phys": compute_macro_f1(cm_grp_phys),
        "ece_leaky": compute_ece(y_test_leaky, probs_leaky),
        "ece_grp_raw": compute_ece(y_test_grp, probs_grp_raw),
        "ece_grp_phys": compute_ece(y_test_grp, probs_grp_phys),
        "brier_leaky": compute_brier_score(y_test_leaky, probs_leaky),
        "brier_grp_raw": compute_brier_score(y_test_grp, probs_grp_raw),
        "brier_grp_phys": compute_brier_score(y_test_grp, probs_grp_phys),
        "model_grp_phys": model_grp_phys,
        "model_grp_raw": model_grp_raw,
    }


def generate_figure(out_path: str | Path) -> Path:
    """Generate the Chapter 18 three-panel ML evaluation figure at 245 dpi."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = run_benchmark(seed=18042)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), dpi=245)
    fig.subplots_adjust(left=0.055, right=0.935, bottom=0.145, top=0.825, wspace=0.31)

    # --- Panel (a): Macro ROC Curves ---
    ax = axes[0]
    fpr_l, tpr_l, auc_l = res["roc_leaky"]
    fpr_gr, tpr_gr, auc_gr = res["roc_grp_raw"]
    fpr_gp, tpr_gp, auc_gp = res["roc_grp_phys"]

    ax.plot(fpr_l, tpr_l, color=C_VERMILION, lw=2.1, ls="--",
            label=f"Leaky random split (AUC = {auc_l:.3f})")
    ax.plot(fpr_gp, tpr_gp, color=C_BLUE, lw=2.3,
            label=f"Grouped + physics norm. (AUC = {auc_gp:.3f})")
    ax.plot(fpr_gr, tpr_gr, color=C_ORANGE, lw=2.0, ls="-.",
            label=f"Grouped + raw unnorm. (AUC = {auc_gr:.3f})")
    ax.plot([0, 1], [0, 1], color=C_GRAY, lw=1.0, ls=":", label="Random chance (AUC = 0.500)")

    # Highlight the leakage illusion gap in clean open space above chance diagonal
    gap = auc_l - auc_gr
    ax.annotate(
        f"Leakage gap\n$\\Delta$AUC = {gap:+.3f}",
        xy=(0.24, float(np.interp(0.24, fpr_gr, tpr_gr))),
        xytext=(0.38, 0.58),
        fontsize=8.3,
        fontweight="bold",
        color="#8B2500",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#FFF4EE", "ec": C_VERMILION, "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": C_VERMILION, "lw": 1.1},
    )

    ax.set_title("(a) Macro ROC: Deployment Leakage vs. Grouped CV", fontweight="bold", pad=8)
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.03)
    ax.grid(True, alpha=0.28, ls="-")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)

    # --- Panel (b): Rare-Event Precision--Recall Curves (Whale Upcall, 5% prevalence) ---
    ax = axes[1]
    rec_l, prec_l, ap_l = res["pr_leaky"]
    rec_gr, prec_gr, ap_gr = res["pr_grp_raw"]
    rec_gp, prec_gp, ap_gp = res["pr_grp_phys"]
    pi_rare = res["pi_rare"]

    ax.plot(rec_l, prec_l, color=C_VERMILION, lw=2.1, ls="--",
            label=f"Leaky random split (AP = {ap_l:.3f})")
    ax.plot(rec_gp, prec_gp, color=C_BLUE, lw=2.3,
            label=f"Grouped + physics norm. (AP = {ap_gp:.3f})")
    ax.plot(rec_gr, prec_gr, color=C_ORANGE, lw=2.0, ls="-.",
            label=f"Grouped + raw unnorm. (AP = {ap_gr:.3f})")
    ax.axhline(pi_rare, color=C_GRAY, lw=1.1, ls=":",
               label=f"No-skill baseline ($\\pi$ = {pi_rare:.2f})")

    ax.set_title("(b) Whale Upcall PR Curve (5% Rare-Event Prevalence)", fontweight="bold", pad=8)
    ax.set_xlabel("Recall (True Positive Rate)")
    ax.set_ylabel("Precision (Positive Predictive Value)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.28, ls="-")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95)

    # --- Panel (c): Row-Normalized Confusion Matrix (Honest Grouped Physics Classifier) ---
    ax = axes[2]
    cm = res["cm_grp_phys"]
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_pct = 100.0 * cm / row_sums

    im = ax.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=100.0, aspect="equal")
    short_labels = ("Whale\nUpcall", "Ship\nNoise", "Impulsive\nBurst")
    ax.set_xticks(np.arange(N_CLASSES))
    ax.set_yticks(np.arange(N_CLASSES))
    ax.set_xticklabels(short_labels)
    ax.set_yticklabels(short_labels)
    ax.set_xlabel("Predicted Class (Unseen Test Deployments)")
    ax.set_ylabel("True Class")
    ax.set_title(
        f"(c) Grouped Physics Confusion Matrix\n"
        f"(Macro F1 = {res['f1_grp_phys']:.3f}, ECE = {res['ece_grp_phys']:.3f})",
        fontweight="bold",
        pad=8,
    )

    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            val = cm_pct[i, j]
            cnt = cm[i, j]
            txt_color = "white" if val > 55.0 else "#111111"
            ax.text(
                j,
                i,
                f"{val:.1f}%\n(n={cnt})",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=8.8,
                fontweight="bold" if i == j else "normal",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row Recall (%)", fontsize=8.5)

    fig.suptitle(
        "Pure-NumPy Underwater Acoustic Softmax Baseline: Deployment Leakage, Imbalance & Calibration",
        fontsize=11.8,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(out, dpi=245)
    plt.close(fig)
    return out


def main() -> None:
    out_path = Path("figures/fig18_spectrogram_cnn_baseline_roc.png")
    res = run_benchmark(seed=18042)
    generate_figure(out_path)

    print(f"Saved figure: {out_path}")
    print(
        f"Dataset: {res['n_total']} clips (12 deployments x 80); "
        f"Grouped train={res['n_train_grp']}, unseen test={res['n_test_grp']}"
    )
    print(
        f"Leaky Random Split (raw+phys):       Macro ROC-AUC={res['roc_leaky'][2]:.4f}, "
        f"Rare-5% PR-AP={res['pr_leaky'][2]:.4f}, Acc={res['acc_leaky']:.4f}, "
        f"F1={res['f1_leaky']:.4f}, ECE={res['ece_leaky']:.4f}, Brier={res['brier_leaky']:.4f}"
    )
    print(
        f"Honest Grouped (raw+phys unnorm.):   Macro ROC-AUC={res['roc_grp_raw'][2]:.4f}, "
        f"Rare-5% PR-AP={res['pr_grp_raw'][2]:.4f}, Acc={res['acc_grp_raw']:.4f}, "
        f"F1={res['f1_grp_raw']:.4f}, ECE={res['ece_grp_raw']:.4f}, Brier={res['brier_grp_raw']:.4f}"
    )
    print(
        f"Honest Grouped (physics norm. only): Macro ROC-AUC={res['roc_grp_phys'][2]:.4f}, "
        f"Rare-5% PR-AP={res['pr_grp_phys'][2]:.4f}, Acc={res['acc_grp_phys']:.4f}, "
        f"F1={res['f1_grp_phys']:.4f}, ECE={res['ece_grp_phys']:.4f}, Brier={res['brier_grp_phys']:.4f}"
    )
    print("\nHonest Grouped Physics Confusion Matrix (rows=true, cols=pred):")
    print(res["cm_grp_phys"])
    print("\nPhysics Classifier Feature Weights (rows=features, cols=[Whale, Ship, Burst]):")
    W = res["model_grp_phys"].weights
    for name, row in zip(PHYSICS_FEATURE_NAMES, W):
        print(f"  {name:24s}: [{row[0]:+6.2f}, {row[1]:+6.2f}, {row[2]:+6.2f}]")


if __name__ == "__main__":
    main()
