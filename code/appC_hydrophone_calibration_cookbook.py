#!/usr/bin/env python3
"""Appendix C: DIY hydrophone preamp loading, 3-transducer reciprocity, self-noise, and tank gating.

Generates figures/figC_diy_hydrophone_response.png using only Python stdlib,
NumPy, SciPy, and Matplotlib (runs completely offline).

Conventions:
- Acoustic reference pressure p_ref = 1e-6 Pa (ISO 18405:2017).
- Hydrophone free-field voltage sensitivity (FFVS) is expressed in linear V Pa^-1
  and decibels re 1 V uPa^-1:
      M_dB = 20 * log10(M_v_per_pa * 1e-6) = 20 * log10(M_v_per_pa) - 120.
- Circuit transfer functions use the e^{+j omega t} phasor convention.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

ArrayLike = Union[float, np.ndarray]

# Physical constants
K_BOLTZMANN = 1.380649e-23  # J K^-1 (exact SI 2019)
P_REF_PA = 1.0e-6  # 1 microPascal (ISO 18405:2017)
RHO_SEAWATER = 1025.0  # kg m^-3
RHO_FRESHWATER = 998.2  # kg m^-3 at 20 C
C_SEAWATER = 1500.0  # m s^-1
C_FRESHWATER = 1482.3  # m s^-1 at 20 C (Del Grosso & Mader 1972)
G_ACCEL = 9.80665  # m s^-2
P_ATM_PA = 101325.0  # Pa (1 std atm)
T_KELVIN_DEFAULT = 293.15  # 20 C

# Representative DIY PZT-5A hydrophone + JFET voltage preamp defaults
DEFAULT_C_H_F = 3.3e-9  # 3.3 nF piezo element capacitance
DEFAULT_C_CABLE_F = 2.0e-10  # 200 pF (~2 m RG-174/RG-58 coaxial cable)
DEFAULT_C_AMP_F = 1.0e-11  # 10 pF JFET/op-amp input capacitance
DEFAULT_R_IN_OHM = 1.0e7  # 10 MOhm input bias resistor
DEFAULT_TAN_DELTA = 0.020  # PZT-5A dielectric loss tangent
DEFAULT_M_OC_DB = -195.0  # dB re 1 V uPa^-1
DEFAULT_M_OC_V_PER_PA = 10.0 ** ((DEFAULT_M_OC_DB + 120.0) / 20.0)
DEFAULT_E_N_V_RT_HZ = 5.1e-9  # 5.1 nV/rtHz (e.g., OPA1641 JFET op-amp)
DEFAULT_I_N_A_RT_HZ = 0.8e-15  # 0.8 fA/rtHz (JFET input stage)


def sensitivity_db_to_v_per_pa(m_db: ArrayLike) -> np.ndarray | float:
    """Convert FFVS from dB re 1 V uPa^-1 to linear V Pa^-1."""
    val = 10.0 ** ((np.asarray(m_db, dtype=float) + 120.0) / 20.0)
    return float(val) if np.ndim(m_db) == 0 else val


def sensitivity_v_per_pa_to_db(m_v_per_pa: ArrayLike) -> np.ndarray | float:
    """Convert linear FFVS (V Pa^-1) to dB re 1 V uPa^-1."""
    m = np.asarray(m_v_per_pa, dtype=float)
    if np.any(m <= 0.0):
        raise ValueError("Linear sensitivity m_v_per_pa must be strictly positive.")
    val = 20.0 * np.log10(m * P_REF_PA)
    return float(val) if np.ndim(m_v_per_pa) == 0 else val


def piezo_voltage_preamp_transfer(
    freq_hz: ArrayLike,
    c_h_f: float = DEFAULT_C_H_F,
    c_cable_f: float = DEFAULT_C_CABLE_F,
    c_amp_f: float = DEFAULT_C_AMP_F,
    r_in_ohm: float = DEFAULT_R_IN_OHM,
    m_oc_v_per_pa: float = DEFAULT_M_OC_V_PER_PA,
) -> dict[str, np.ndarray | float]:
    """Compute voltage-preamp RC high-pass transfer function and capacitive cable loading.

    Models a piezoelectric hydrophone well below mechanical resonance (capacitance c_h_f)
    driving a parallel cable capacitance c_cable_f, amplifier input capacitance c_amp_f,
    and input bias resistance r_in_ohm:
        C_tot = C_h + C_c + C_a
        K_cap = C_h / C_tot
        f_c   = 1 / (2 * pi * R_in * C_tot)
        H(f)  = K_cap * (j * f / f_c) / (1 + j * f / f_c)

    Returns
    -------
    dict
        Keys: freq_hz, H_complex, magnitude, gain_db, phase_deg, c_total_f,
        k_cap, k_cap_db, f_corner_hz, m_loaded_v_per_pa, m_loaded_db.
    """
    if c_h_f <= 0.0 or r_in_ohm <= 0.0 or m_oc_v_per_pa <= 0.0:
        raise ValueError("c_h_f, r_in_ohm, and m_oc_v_per_pa must be strictly positive.")
    if c_cable_f < 0.0 or c_amp_f < 0.0:
        raise ValueError("c_cable_f and c_amp_f must be non-negative.")

    f = np.asarray(freq_hz, dtype=float)
    if np.any(f <= 0.0):
        raise ValueError("freq_hz must be strictly positive.")

    c_total = c_h_f + c_cable_f + c_amp_f
    k_cap = c_h_f / c_total
    f_corner = 1.0 / (2.0 * np.pi * r_in_ohm * c_total)

    ratio = f / f_corner
    h_complex = k_cap * (1j * ratio) / (1.0 + 1j * ratio)
    mag = np.abs(h_complex)
    gain_db = 20.0 * np.log10(mag)
    phase_deg = np.rad2deg(np.angle(h_complex))
    m_loaded = m_oc_v_per_pa * mag
    m_loaded_db = 20.0 * np.log10(m_loaded * P_REF_PA)

    if np.ndim(freq_hz) == 0:
        return {
            "freq_hz": float(f),
            "H_complex": complex(h_complex),
            "magnitude": float(mag),
            "gain_db": float(gain_db),
            "phase_deg": float(phase_deg),
            "c_total_f": float(c_total),
            "k_cap": float(k_cap),
            "k_cap_db": float(20.0 * np.log10(k_cap)),
            "f_corner_hz": float(f_corner),
            "m_loaded_v_per_pa": float(m_loaded),
            "m_loaded_db": float(m_loaded_db),
        }
    return {
        "freq_hz": f,
        "H_complex": h_complex,
        "magnitude": mag,
        "gain_db": gain_db,
        "phase_deg": phase_deg,
        "c_total_f": float(c_total),
        "k_cap": float(k_cap),
        "k_cap_db": float(20.0 * np.log10(k_cap)),
        "f_corner_hz": float(f_corner),
        "m_loaded_v_per_pa": m_loaded,
        "m_loaded_db": m_loaded_db,
    }


def spherical_reciprocity_parameter(
    freq_hz: ArrayLike,
    d_m: float,
    rho: float = RHO_SEAWATER,
) -> np.ndarray | float:
    """Compute spherical-wave reciprocity parameter J_s = 2 * d / (rho * f) [m^4 s kg^-1]."""
    if d_m <= 0.0 or rho <= 0.0:
        raise ValueError("d_m and rho must be strictly positive.")
    f = np.asarray(freq_hz, dtype=float)
    if np.any(f <= 0.0):
        raise ValueError("freq_hz must be strictly positive.")
    j_s = (2.0 * d_m) / (rho * f)
    return float(j_s) if np.ndim(freq_hz) == 0 else j_s


def simulate_reciprocity_transfer_impedances(
    m1_v_per_pa: ArrayLike,
    m2_v_per_pa: ArrayLike,
    m3_v_per_pa: ArrayLike,
    freq_hz: ArrayLike,
    d_m: float,
    rho: float = RHO_SEAWATER,
) -> dict[str, np.ndarray | float]:
    """Forward spherical-wave reciprocity model producing electrical transfer impedances Z_12, Z_13, Z_23 [Ohm].

    For three reciprocal transducers at pairwise acoustic separation d_m:
        Z_ij = |V_ij| / |I_i| = (M_i * M_j) / J_s,   with J_s = 2 * d / (rho * f).
    """
    m1 = np.asarray(m1_v_per_pa, dtype=float)
    m2 = np.asarray(m2_v_per_pa, dtype=float)
    m3 = np.asarray(m3_v_per_pa, dtype=float)
    if np.any(m1 <= 0.0) or np.any(m2 <= 0.0) or np.any(m3 <= 0.0):
        raise ValueError("Sensitivities m1, m2, m3 must be strictly positive.")
    j_s = spherical_reciprocity_parameter(freq_hz, d_m, rho=rho)
    z_12 = (m1 * m2) / j_s
    z_13 = (m1 * m3) / j_s
    z_23 = (m2 * m3) / j_s
    is_scalar = all(np.ndim(x) == 0 for x in (m1_v_per_pa, m2_v_per_pa, m3_v_per_pa, freq_hz))
    if is_scalar:
        return {"Z_12_ohm": float(z_12), "Z_13_ohm": float(z_13), "Z_23_ohm": float(z_23), "J_s": float(j_s)}
    return {"Z_12_ohm": z_12, "Z_13_ohm": z_13, "Z_23_ohm": z_23, "J_s": j_s}


def three_transducer_reciprocity_solve(
    z_12_ohm: ArrayLike,
    z_13_ohm: ArrayLike,
    z_23_ohm: ArrayLike,
    freq_hz: ArrayLike,
    d_m: float,
    rho: float = RHO_SEAWATER,
) -> dict[str, np.ndarray | float]:
    """Solve three-transducer spherical-wave reciprocity for M_1, M_2, and M_3 (IEC 60565-1 / ANSI S1.20).

    Given measured pairwise electrical transfer impedances Z_12 = |V_12|/|I_1|,
    Z_13 = |V_13|/|I_1|, and Z_23 = |V_23|/|I_2| at separation d_m:
        M_1 = sqrt(J_s * Z_12 * Z_13 / Z_23)
        M_2 = sqrt(J_s * Z_12 * Z_23 / Z_13)
        M_3 = sqrt(J_s * Z_13 * Z_23 / Z_12)

    Note: M_2 and M_3 require only transducer 2 to be reciprocal; recovering M_1
    additionally requires transducer 1 to be reciprocal.

    Returns
    -------
    dict
        Keys: M_1_v_per_pa, M_2_v_per_pa, M_3_v_per_pa,
        M_1_db, M_2_db, M_3_db (dB re 1 V uPa^-1), and J_s.
    """
    z12 = np.abs(np.asarray(z_12_ohm))
    z13 = np.abs(np.asarray(z_13_ohm))
    z23 = np.abs(np.asarray(z_23_ohm))
    if np.any(z12 <= 0.0) or np.any(z13 <= 0.0) or np.any(z23 <= 0.0):
        raise ValueError("Transfer impedances z_12_ohm, z_13_ohm, z_23_ohm must be strictly positive.")

    j_s = spherical_reciprocity_parameter(freq_hz, d_m, rho=rho)
    m1 = np.sqrt(j_s * z12 * z13 / z23)
    m2 = np.sqrt(j_s * z12 * z23 / z13)
    m3 = np.sqrt(j_s * z13 * z23 / z12)

    m1_db = 20.0 * np.log10(m1 * P_REF_PA)
    m2_db = 20.0 * np.log10(m2 * P_REF_PA)
    m3_db = 20.0 * np.log10(m3 * P_REF_PA)

    is_scalar = all(np.ndim(x) == 0 for x in (z_12_ohm, z_13_ohm, z_23_ohm, freq_hz))
    if is_scalar:
        return {
            "M_1_v_per_pa": float(m1),
            "M_2_v_per_pa": float(m2),
            "M_3_v_per_pa": float(m3),
            "M_1_db": float(m1_db),
            "M_2_db": float(m2_db),
            "M_3_db": float(m3_db),
            "J_s": float(j_s),
        }
    return {
        "M_1_v_per_pa": m1,
        "M_2_v_per_pa": m2,
        "M_3_v_per_pa": m3,
        "M_1_db": m1_db,
        "M_2_db": m2_db,
        "M_3_db": m3_db,
        "J_s": j_s,
    }


def hydrophone_self_noise_psd(
    freq_hz: ArrayLike,
    c_h_f: float = DEFAULT_C_H_F,
    tan_delta: float = DEFAULT_TAN_DELTA,
    r_in_ohm: float = DEFAULT_R_IN_OHM,
    e_n_v_rt_hz: float = DEFAULT_E_N_V_RT_HZ,
    i_n_a_rt_hz: float = DEFAULT_I_N_A_RT_HZ,
    m_oc_v_per_pa: float = DEFAULT_M_OC_V_PER_PA,
    c_cable_f: float = DEFAULT_C_CABLE_F,
    c_amp_f: float = DEFAULT_C_AMP_F,
    f_corner_1f_hz: float = 10.0,
    temp_k: float = T_KELVIN_DEFAULT,
) -> dict[str, np.ndarray | float]:
    """Compute equivalent input-referred acoustic self-noise PSD (dB re 1 uPa^2 Hz^-1).

    Sums four uncorrelated noise sources referred back to free-field acoustic pressure
    (Gabrielson 1995; Levinzon 2004; Horowitz & Hill 2015):
      1. Piezo dielectric loss thermal noise: G_d = omega * C_h * tan(delta)
      2. Input bias resistor Johnson-Nyquist noise: G_in = 1 / R_in
      3. Preamplifier input current noise: i_n
      4. Preamplifier input voltage noise with 1/f flicker corner: e_n * sqrt(1 + f_1f / f)

    Returns
    -------
    dict
        All *_db entries are in dB re 1 uPa^2 Hz^-1:
        total_db, dielectric_db, resistor_db, current_db, voltage_db,
        total_pa2_per_hz, voltage_node_v_rt_hz.
    """
    if c_h_f <= 0.0 or r_in_ohm <= 0.0 or m_oc_v_per_pa <= 0.0 or temp_k <= 0.0:
        raise ValueError("c_h_f, r_in_ohm, m_oc_v_per_pa, and temp_k must be strictly positive.")
    if tan_delta < 0.0 or e_n_v_rt_hz < 0.0 or i_n_a_rt_hz < 0.0 or f_corner_1f_hz < 0.0:
        raise ValueError("tan_delta, e_n_v_rt_hz, i_n_a_rt_hz, and f_corner_1f_hz must be non-negative.")
    if c_cable_f < 0.0 or c_amp_f < 0.0:
        raise ValueError("c_cable_f and c_amp_f must be non-negative.")

    f = np.asarray(freq_hz, dtype=float)
    if np.any(f <= 0.0):
        raise ValueError("freq_hz must be strictly positive.")

    omega = 2.0 * np.pi * f
    c_tot = c_h_f + c_cable_f + c_amp_f
    g_in = 1.0 / r_in_ohm
    g_d = omega * c_h_f * tan_delta

    # Total parallel admittance squared at preamp input node
    y_node_sq = (g_in + g_d) ** 2 + (omega * c_tot) ** 2
    # Lossy transfer magnitude squared from V_oc to preamp input node
    h_lossy_sq = (omega * c_h_f) ** 2 / y_node_sq
    m_loaded_sq = (m_oc_v_per_pa**2) * h_lossy_sq

    # Noise voltage PSDs [V^2 Hz^-1] at preamp input node
    four_kt = 4.0 * K_BOLTZMANN * temp_k
    sv_diel = (four_kt * g_d) / y_node_sq
    sv_res = (four_kt * g_in) / y_node_sq
    sv_in = (i_n_a_rt_hz**2) / y_node_sq
    sv_en = (e_n_v_rt_hz**2) * (1.0 + f_corner_1f_hz / f)
    sv_tot = sv_diel + sv_res + sv_in + sv_en

    # Input-referred acoustic pressure noise PSDs [Pa^2 Hz^-1]
    sp_diel = sv_diel / m_loaded_sq
    sp_res = sv_res / m_loaded_sq
    sp_in = sv_in / m_loaded_sq
    sp_en = sv_en / m_loaded_sq
    sp_tot = sv_tot / m_loaded_sq

    ref_sq = P_REF_PA**2
    floor_pa2 = 1e-40

    def _to_db(sp: np.ndarray) -> np.ndarray:
        return 10.0 * np.log10(np.maximum(sp, floor_pa2) / ref_sq)

    out = {
        "total_db": _to_db(sp_tot),
        "dielectric_db": _to_db(sp_diel),
        "resistor_db": _to_db(sp_res),
        "current_db": _to_db(sp_in),
        "voltage_db": _to_db(sp_en),
        "total_pa2_per_hz": sp_tot,
        "voltage_node_v_rt_hz": np.sqrt(sv_tot),
    }
    if np.ndim(freq_hz) == 0:
        return {k: float(v) for k, v in out.items()}
    return out


def wenz_sea_state_psd_db(
    freq_hz: ArrayLike,
    sea_state: int = 0,
    shipping_level: float = 0.0,
) -> np.ndarray | float:
    """Compute Wenz (1962) composite ocean ambient noise PSD (dB re 1 uPa^2 Hz^-1) for sea states 0-6.

    Matches the four-source empirical parameterization in Chapter 3 (turbulence,
    distant shipping, wind/waves, and Mellen thermal noise) mapped via standard
    Beaufort/Wenz 10-m wind speeds.
    """
    ss_wind_ms = {
        0: 0.5,  # Glassy calm (< 1 kn)
        1: 2.3,  # Ripples (~4.5 kn)
        2: 4.4,  # Smooth wavelets (~8.5 kn)
        3: 6.9,  # Gentle breeze (~13.5 kn)
        4: 9.5,  # Moderate breeze (~18.5 kn)
        5: 12.1,  # Fresh breeze (~23.5 kn)
        6: 14.9,  # Strong breeze (~29 kn)
    }
    if sea_state not in ss_wind_ms:
        raise ValueError(f"sea_state must be an integer in {sorted(ss_wind_ms)}, got {sea_state!r}.")
    f_khz = np.asarray(freq_hz, dtype=float) / 1000.0
    if np.any(f_khz <= 0.0):
        raise ValueError("freq_hz must be strictly positive.")

    w = ss_wind_ms[sea_state]
    s = float(np.clip(shipping_level, 0.0, 1.0))

    nl_turb = 17.0 - 30.0 * np.log10(f_khz)
    nl_ship = 40.0 + 20.0 * (s - 0.5) + 26.0 * np.log10(f_khz) - 60.0 * np.log10(f_khz + 0.03)
    nl_wind = 50.0 + 7.5 * np.sqrt(w) + 20.0 * np.log10(f_khz) - 40.0 * np.log10(f_khz + 0.4)
    nl_thermal = -15.0 + 20.0 * np.log10(f_khz)

    p_tot = (
        10.0 ** (nl_turb / 10.0)
        + 10.0 ** (nl_ship / 10.0)
        + 10.0 ** (nl_wind / 10.0)
        + 10.0 ** (nl_thermal / 10.0)
    )
    nl_tot = 10.0 * np.log10(p_tot)
    return float(nl_tot) if np.ndim(freq_hz) == 0 else nl_tot


def wav_samples_to_calibrated_pressure(
    samples_norm: ArrayLike,
    v_fs_peak_v: float,
    gain_db: float,
    m_h_db_re_1v_per_upa: float,
) -> dict[str, np.ndarray | float]:
    """Convert normalized WAV samples in [-1, 1] to calibrated pressure [Pa] and broadband SPL [dB re 1 uPa].

    End-to-end gain chain:
        v_adc[n] = x[n] * V_FS_peak
        v_h[n]   = v_adc[n] * 10^(-G_dB / 20)
        M_h      = 10^((M_h_dB + 120) / 20)   [V Pa^-1]
        p[n]     = v_h[n] / M_h               [Pa]
        SPL      = 20 log10(p_rms / 1e-6 Pa)  [dB re 1 uPa]
    """
    if v_fs_peak_v <= 0.0:
        raise ValueError("v_fs_peak_v must be strictly positive.")
    x = np.asarray(samples_norm, dtype=float)
    if x.size == 0:
        raise ValueError("samples_norm must be non-empty.")

    m_h_v_per_pa = float(sensitivity_db_to_v_per_pa(m_h_db_re_1v_per_upa))
    linear_gain = 10.0 ** (gain_db / 20.0)
    scale_pa_per_fs = v_fs_peak_v / (linear_gain * m_h_v_per_pa)
    p_pa = x * scale_pa_per_fs
    p_rms_pa = float(np.sqrt(np.mean(p_pa**2)))
    spl_db = float(20.0 * np.log10(p_rms_pa / P_REF_PA)) if p_rms_pa > 0.0 else float("-inf")
    return {
        "pressure_pa": p_pa,
        "scale_pa_per_fs": float(scale_pa_per_fs),
        "p_rms_pa": p_rms_pa,
        "spl_db_re_1upa": spl_db,
    }


def tank_reflection_gate_window(
    d_direct_m: float,
    d_wall_m: float,
    c_water: float = C_FRESHWATER,
    min_cycles: float = 5.0,
) -> dict[str, float]:
    """Compute echo-free gating duration for a finite laboratory calibration tank.

    Assumes projector and hydrophone are separated by d_direct_m and lie at distance
    d_wall_m from the nearest planar boundary (water surface, tank floor, or side wall),
    so the shortest first-order image reflection path has length:
        d_refl = sqrt(d_direct^2 + (2 * d_wall)^2)
    and the strict normal-incidence upper bound is t_bound = 2 * d_wall / c_water.

    Returns
    -------
    dict
        Keys: t_direct_s, t_refl_s, t_gate_max_s, t_normal_bound_s, f_min_hz.
    """
    if d_direct_m <= 0.0 or d_wall_m <= 0.0 or c_water <= 0.0 or min_cycles <= 0.0:
        raise ValueError("d_direct_m, d_wall_m, c_water, and min_cycles must be strictly positive.")
    t_direct = d_direct_m / c_water
    d_refl = float(np.hypot(d_direct_m, 2.0 * d_wall_m))
    t_refl = d_refl / c_water
    t_gate_max = t_refl - t_direct
    t_normal_bound = (2.0 * d_wall_m) / c_water
    f_min_hz = min_cycles / t_gate_max
    return {
        "t_direct_s": float(t_direct),
        "t_refl_s": float(t_refl),
        "t_gate_max_s": float(t_gate_max),
        "t_normal_bound_s": float(t_normal_bound),
        "f_min_hz": float(f_min_hz),
    }


def minnaert_bubble_frequency(
    radius_m: ArrayLike,
    depth_m: float = 0.10,
    gamma: float = 1.4,
    rho: float = RHO_FRESHWATER,
    p_atm_pa: float = P_ATM_PA,
) -> np.ndarray | float:
    """Compute Minnaert (1933) monopole resonance frequency f_M [Hz] of a free gas bubble.

        f_M = (1 / (2 * pi * R_0)) * sqrt(3 * gamma * P_0 / rho)
        P_0 = P_atm + rho * g * depth_m
    """
    r = np.asarray(radius_m, dtype=float)
    if np.any(r <= 0.0):
        raise ValueError("Bubble radius_m must be strictly positive.")
    if depth_m < 0.0 or gamma <= 0.0 or rho <= 0.0 or p_atm_pa <= 0.0:
        raise ValueError("depth_m >= 0 and gamma, rho, p_atm_pa > 0 required.")
    p0 = p_atm_pa + rho * G_ACCEL * depth_m
    f_m = (1.0 / (2.0 * np.pi * r)) * np.sqrt((3.0 * gamma * p0) / rho)
    return float(f_m) if np.ndim(radius_m) == 0 else f_m


def tdoa_bearing_deg(
    delta_t_s: ArrayLike,
    baseline_m: float,
    c_water: float = C_FRESHWATER,
) -> np.ndarray | float:
    """Convert two-hydrophone Time Difference of Arrival (TDOA) to bearing from broadside [deg].

        sin(theta) = c_water * delta_t / baseline_m,   theta in [-90, +90] deg.
    """
    if baseline_m <= 0.0 or c_water <= 0.0:
        raise ValueError("baseline_m and c_water must be strictly positive.")
    dt = np.asarray(delta_t_s, dtype=float)
    sin_theta = (c_water * dt) / baseline_m
    if np.any(np.abs(sin_theta) > 1.0 + 1e-12):
        raise ValueError("|c_water * delta_t / baseline_m| exceeds 1.0 (acausal TDOA).")
    theta_deg = np.rad2deg(np.arcsin(np.clip(sin_theta, -1.0, 1.0)))
    return float(theta_deg) if np.ndim(delta_t_s) == 0 else theta_deg


def generate_figure(out_path: str | Path) -> Path:
    """Generate 4-panel publication figure figures/figC_diy_hydrophone_response.png (240 dpi)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.linewidth": 0.9,
            "grid.linewidth": 0.5,
        }
    )

    fig = plt.figure(figsize=(13.6, 9.6), dpi=240)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.33, wspace=0.25)

    # ------------------------------------------------------------------
    # Panel (a): Voltage Preamp High-Pass RC & Cable Capacitance Loading
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    freqs_a = np.logspace(-1, 5, 800)  # 0.1 Hz to 100 kHz

    configs_a = [
        (1.0e8, 2.0e-10, r"$R_{\mathrm{in}}=100\,\mathrm{M}\Omega,\ C_c=0.2\,\mathrm{nF}$", "#1b9e77", "-", 2.0),
        (1.0e7, 2.0e-10, r"$R_{\mathrm{in}}=10\,\mathrm{M}\Omega,\ C_c=0.2\,\mathrm{nF}$ (2 m)", "#0072b2", "-", 2.0),
        (1.0e6, 2.0e-10, r"$R_{\mathrm{in}}=1\,\mathrm{M}\Omega,\ C_c=0.2\,\mathrm{nF}$", "#e69f00", "-", 1.9),
        (1.0e4, 2.0e-10, r"$R_{\mathrm{in}}=10\,\mathrm{k}\Omega$ (mic input)", "#cc3311", ":", 1.8),
        (1.0e7, 3.3e-9, r"$R_{\mathrm{in}}=10\,\mathrm{M}\Omega,\ C_c=3.3\,\mathrm{nF}$ (33 m)", "#7570b3", "--", 1.8),
        (1.0e7, 1.0e-8, r"$R_{\mathrm{in}}=10\,\mathrm{M}\Omega,\ C_c=10\,\mathrm{nF}$ (100 m)", "#d95f02", "-.", 1.8),
    ]
    for r_in, c_c, label, color, ls, lw in configs_a:
        res = piezo_voltage_preamp_transfer(freqs_a, DEFAULT_C_H_F, c_c, DEFAULT_C_AMP_F, r_in)
        ax_a.semilogx(freqs_a, res["gain_db"], color=color, ls=ls, lw=lw, label=label)

    ax_a.axhline(-3.01, color="#555555", ls=":", lw=0.9, alpha=0.8)
    ax_a.text(1.4e4, -2.3, r"$-3\,\mathrm{dB}$", fontsize=8.0, color="#444444")
    ax_a.annotate(
        r"$-6.0\,\mathrm{dB}$ cable loss" + "\n" + r"($C_c = C_h = 3.3\,\mathrm{nF}$)",
        xy=(4.0e3, -6.04),
        xytext=(35.0, -21.5),
        fontsize=8.0,
        color="#4b4588",
        arrowprops={"arrowstyle": "->", "color": "#7570b3", "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#7570b3", "alpha": 0.94},
    )
    ax_a.set_xlim(0.1, 1.0e5)
    ax_a.set_ylim(-42.0, 2.5)
    ax_a.set_xlabel("Frequency (Hz)")
    ax_a.set_ylabel(r"Loaded Voltage Transfer $20\log_{10}|H(f)|$ (dB)")
    ax_a.set_title(r"(a) Piezo Preamp High-Pass Roll-Off & Cable Loading ($C_h=3.3\,\mathrm{nF}$)")
    ax_a.grid(True, which="both", alpha=0.35)
    ax_a.legend(loc="lower right", frameon=True, framealpha=0.93, ncol=1)

    # ------------------------------------------------------------------
    # Panel (b): Three-Transducer Spherical-Wave Reciprocity Solver
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    freqs_b = np.logspace(np.log10(1.0e3), np.log10(5.0e4), 220)  # 1 kHz to 50 kHz
    # Synthetic ground-truth FFVS profiles (in dB re 1 V uPa^-1)
    # T1: Aux spherical PZT projector/receiver (~-198 dB, broad peak near 38 kHz)
    m1_true_db = -198.0 + 5.5 / (1.0 + ((freqs_b - 38.0e3) / 7.5e3) ** 2)
    # T2: Reference broadband cylindrical transducer (~-192 dB, gentle +1.5 dB shelf)
    m2_true_db = -192.0 + 1.5 * (freqs_b / 50.0e3) ** 1.3
    # T3: DIY PZT-5A potted disc (~-195 dB flat below 12 kHz, radial resonance near 26 kHz)
    m3_true_db = -195.0 + 8.5 / (1.0 + ((freqs_b - 26.0e3) / 3.8e3) ** 2) - 1.2 * np.exp(-freqs_b / 1.5e3)

    m1_true = sensitivity_db_to_v_per_pa(m1_true_db)
    m2_true = sensitivity_db_to_v_per_pa(m2_true_db)
    m3_true = sensitivity_db_to_v_per_pa(m3_true_db)

    sim_exact = simulate_reciprocity_transfer_impedances(m1_true, m2_true, m3_true, freqs_b, d_m=1.0, rho=RHO_FRESHWATER)
    rec_exact = three_transducer_reciprocity_solve(
        sim_exact["Z_12_ohm"], sim_exact["Z_13_ohm"], sim_exact["Z_23_ohm"], freqs_b, d_m=1.0, rho=RHO_FRESHWATER
    )
    max_rt_err_db = max(
        float(np.max(np.abs(rec_exact["M_1_db"] - m1_true_db))),
        float(np.max(np.abs(rec_exact["M_2_db"] - m2_true_db))),
        float(np.max(np.abs(rec_exact["M_3_db"] - m3_true_db))),
    )

    # Synthetic noisy bench measurements (28 discrete tones, 1.5% impedance uncertainty)
    rng = np.random.default_rng(42)
    idx_meas = np.linspace(0, len(freqs_b) - 1, 26, dtype=int)
    f_meas = freqs_b[idx_meas]
    z12_n = sim_exact["Z_12_ohm"][idx_meas] * (1.0 + rng.normal(0.0, 0.015, size=len(idx_meas)))
    z13_n = sim_exact["Z_13_ohm"][idx_meas] * (1.0 + rng.normal(0.0, 0.015, size=len(idx_meas)))
    z23_n = sim_exact["Z_23_ohm"][idx_meas] * (1.0 + rng.normal(0.0, 0.015, size=len(idx_meas)))
    rec_noisy = three_transducer_reciprocity_solve(z12_n, z13_n, z23_n, f_meas, d_m=1.0, rho=RHO_FRESHWATER)

    ax_b.semilogx(freqs_b / 1e3, m3_true_db, color="#0072b2", lw=2.0, label=r"$M_3$ DIY PZT-5A (true / exact)")
    ax_b.scatter(f_meas / 1e3, rec_noisy["M_3_db"], color="#0072b2", s=22, zorder=4, alpha=0.85, label=r"$M_3$ recovered (1.5% noise)")
    ax_b.semilogx(freqs_b / 1e3, m2_true_db, color="#1b9e77", lw=1.9, ls="--", label=r"$M_2$ Auxiliary reciprocal")
    ax_b.scatter(f_meas / 1e3, rec_noisy["M_2_db"], color="#1b9e77", marker="s", s=18, zorder=4, alpha=0.8)
    ax_b.semilogx(freqs_b / 1e3, m1_true_db, color="#d95f02", lw=1.9, ls="-.", label=r"$M_1$ Projector/reciprocal")
    ax_b.scatter(f_meas / 1e3, rec_noisy["M_1_db"], color="#d95f02", marker="^", s=20, zorder=4, alpha=0.8)

    ax_b.text(
        0.03,
        0.05,
        f"Exact round-trip max |err| = {max_rt_err_db:.1e} dB\n(d = 1.0 m, freshwater, IEC 60565-1)",
        transform=ax_b.transAxes,
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#f8f9fa", "ec": "#888888", "alpha": 0.94},
    )
    ax_b.set_xlim(1.0, 50.0)
    ax_b.set_ylim(-201.5, -184.0)
    ax_b.set_xlabel("Frequency (kHz)")
    ax_b.set_ylabel(r"FFVS $M$ (dB re $1\,\mathrm{V}\,\mu\mathrm{Pa}^{-1}$)")
    ax_b.set_title("(b) Three-Transducer Spherical-Wave Reciprocity Calibration")
    ax_b.grid(True, which="both", alpha=0.35)
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.93)

    # ------------------------------------------------------------------
    # Panel (c): Input-Referred Self-Noise Floor vs. Wenz Ambient Noise
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    freqs_c = np.logspace(1, 5, 700)  # 10 Hz to 100 kHz

    noise_jfet = hydrophone_self_noise_psd(
        freqs_c,
        c_h_f=DEFAULT_C_H_F,
        tan_delta=DEFAULT_TAN_DELTA,
        r_in_ohm=1.0e7,
        e_n_v_rt_hz=5.1e-9,
        i_n_a_rt_hz=0.8e-15,
        m_oc_v_per_pa=DEFAULT_M_OC_V_PER_PA,
        c_cable_f=2.0e-10,
        c_amp_f=1.0e-11,
        f_corner_1f_hz=10.0,
    )
    noise_poor = hydrophone_self_noise_psd(
        freqs_c,
        c_h_f=DEFAULT_C_H_F,
        tan_delta=DEFAULT_TAN_DELTA,
        r_in_ohm=1.0e6,
        e_n_v_rt_hz=20.0e-9,
        i_n_a_rt_hz=1.0e-12,
        m_oc_v_per_pa=DEFAULT_M_OC_V_PER_PA,
        c_cable_f=2.0e-9,
        c_amp_f=1.0e-11,
        f_corner_1f_hz=50.0,
    )

    wenz_ss0 = wenz_sea_state_psd_db(freqs_c, sea_state=0, shipping_level=0.0)
    wenz_ss2 = wenz_sea_state_psd_db(freqs_c, sea_state=2, shipping_level=0.2)
    wenz_ss4 = wenz_sea_state_psd_db(freqs_c, sea_state=4, shipping_level=0.5)

    ax_c.semilogx(freqs_c, wenz_ss4, color="#666666", ls="-", lw=1.3, alpha=0.8, label="Wenz Sea State 4 (mod. ship)")
    ax_c.semilogx(freqs_c, wenz_ss2, color="#888888", ls="--", lw=1.3, alpha=0.85, label="Wenz Sea State 2 (light ship)")
    ax_c.semilogx(freqs_c, wenz_ss0, color="#222222", ls="-.", lw=1.5, label="Wenz Sea State 0 (calm, quiet)")

    ax_c.semilogx(freqs_c, noise_poor["total_db"], color="#cc3311", ls=":", lw=2.0, label=r"Poor BJT ($1\,\mathrm{M}\Omega$, $1\,\mathrm{pA/\sqrt{Hz}}$)")
    ax_c.semilogx(freqs_c, noise_jfet["total_db"], color="#0072b2", ls="-", lw=2.3, label=r"DIY JFET total ($10\,\mathrm{M}\Omega$)")
    ax_c.semilogx(freqs_c, noise_jfet["dielectric_db"], color="#1b9e77", ls="--", lw=1.4, label=r"Piezo dielectric ($\tan\delta=0.02$)")
    ax_c.semilogx(freqs_c, noise_jfet["resistor_db"], color="#e69f00", ls=":", lw=1.4, label=r"Bias resistor ($10\,\mathrm{M}\Omega$)")
    ax_c.semilogx(freqs_c, noise_jfet["voltage_db"], color="#7570b3", ls="-.", lw=1.4, label=r"Preamp $e_n$ ($5.1\,\mathrm{nV/\sqrt{Hz}}$)")

    ax_c.fill_between(
        freqs_c,
        noise_jfet["total_db"],
        wenz_ss0,
        where=(noise_jfet["total_db"] < wenz_ss0),
        color="#0072b2",
        alpha=0.10,
    )
    ax_c.text(
        1.1e3,
        36.0,
        "Below SS0",
        fontsize=8.0,
        color="#004d7a",
        fontweight="bold",
    )
    ax_c.set_xlim(10.0, 1.0e5)
    ax_c.set_ylim(10.0, 108.0)
    ax_c.set_xlabel("Frequency (Hz)")
    ax_c.set_ylabel(r"Noise PSD (dB re $1\,\mu\mathrm{Pa}^2\,\mathrm{Hz}^{-1}$)")
    ax_c.set_title("(c) Input-Referred Self-Noise Budget vs. Wenz Ambient Noise")
    ax_c.grid(True, which="both", alpha=0.35)
    ax_c.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=1, fontsize=7.3)

    # ------------------------------------------------------------------
    # Panel (d): Tank Reflection-Free Gating Window (15 kHz Tone Burst)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    d_direct = 0.50  # m
    d_wall = 0.60  # m to nearest boundary (surface/wall)
    gate = tank_reflection_gate_window(d_direct, d_wall, c_water=C_FRESHWATER, min_cycles=5.0)

    t_ms = np.linspace(0.0, 1.6, 4000)
    t_s = t_ms * 1e-3
    f_burst = 15.0e3  # 15 kHz tone burst
    n_cyc = 5
    dur_s = n_cyc / f_burst  # 0.333 ms

    def _tone_burst(t_arr: np.ndarray, t0: float, amp: float, polarity: float = 1.0) -> np.ndarray:
        local = t_arr - t0
        mask = (local >= 0.0) & (local <= dur_s)
        win = np.zeros_like(t_arr)
        win[mask] = 0.5 * (1.0 - np.cos(2.0 * np.pi * local[mask] / dur_s))
        return polarity * amp * win * np.sin(2.0 * np.pi * f_burst * np.maximum(local, 0.0))

    sig_direct = _tone_burst(t_s, gate["t_direct_s"], amp=1.0, polarity=1.0)
    sig_surf = _tone_burst(t_s, gate["t_refl_s"], amp=0.58, polarity=-1.0)  # pressure-release phase flip
    t_wall2 = float(np.hypot(d_direct, 2.0 * 0.85)) / C_FRESHWATER
    sig_wall = _tone_burst(t_s, t_wall2, amp=0.35, polarity=1.0)
    sig_total = sig_direct + sig_surf + sig_wall

    t_dir_ms = gate["t_direct_s"] * 1e3
    t_ref_ms = gate["t_refl_s"] * 1e3
    t_gate_ms = gate["t_gate_max_s"] * 1e3

    ax_d.axvspan(t_dir_ms, t_ref_ms, color="#1b9e77", alpha=0.14, label=f"Echo-free gate ({t_gate_ms:.2f} ms)")
    ax_d.plot(t_ms, sig_total, color="#0072b2", lw=1.2, label="Measured hydrophone waveform")
    ax_d.axvline(t_dir_ms, color="#1b9e77", ls="--", lw=1.2)
    ax_d.axvline(t_ref_ms, color="#cc3311", ls="--", lw=1.2)

    ax_d.annotate(
        "Direct arrival\n" + f"({t_dir_ms:.2f} ms)",
        xy=(t_dir_ms + 0.05, 0.92),
        xytext=(0.04, 0.88),
        fontsize=8.0,
        color="#0f6b50",
        arrowprops={"arrowstyle": "->", "color": "#1b9e77", "lw": 1.0},
    )
    ax_d.annotate(
        "Surface echo\n" + f"(phase-inverted, {t_ref_ms:.2f} ms)",
        xy=(t_ref_ms + 0.08, -0.56),
        xytext=(0.94, -1.08),
        fontsize=8.0,
        color="#a3220a",
        arrowprops={"arrowstyle": "->", "color": "#cc3311", "lw": 1.0},
    )
    ax_d.annotate(
        "Side-wall echo",
        xy=(t_wall2 * 1e3 + 0.14, 0.34),
        xytext=(1.18, 0.72),
        fontsize=8.0,
        color="#555555",
        arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 1.0},
    )
    ax_d.set_xlim(0.0, 1.6)
    ax_d.set_ylim(-1.25, 1.25)
    ax_d.set_xlabel("Time after Transmit Trigger (ms)")
    ax_d.set_ylabel("Normalized Hydrophone Voltage")
    ax_d.set_title(r"(d) Tank Reflection Gating ($d=0.5\,\mathrm{m},\ d_{\mathrm{wall}}=0.6\,\mathrm{m},\ 15\,\mathrm{kHz}$)")
    ax_d.grid(True, alpha=0.35)
    ax_d.legend(loc="lower left", frameon=True, framealpha=0.93)

    fig.suptitle(
        "DIY Hydrophone Front-End Loading, Reciprocity Calibration, Self-Noise Floor, and Tank Gating",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    fig_path = generate_figure(root / "figures" / "figC_diy_hydrophone_response.png")

    # Summary numerical verification printout
    t10m = piezo_voltage_preamp_transfer(1000.0, DEFAULT_C_H_F, DEFAULT_C_CABLE_F, DEFAULT_C_AMP_F, 1.0e7)
    t_cable = piezo_voltage_preamp_transfer(1000.0, DEFAULT_C_H_F, DEFAULT_C_H_F, DEFAULT_C_AMP_F, 1.0e7)
    sn_1k = hydrophone_self_noise_psd(1000.0)
    ss0_1k = wenz_sea_state_psd_db(1000.0, sea_state=0, shipping_level=0.0)
    gate = tank_reflection_gate_window(0.50, 0.60)
    f_minn_1mm = minnaert_bubble_frequency(1.0e-3, depth_m=0.10)

    print(f"Generated figure: {fig_path}")
    print(f"10 MOhm corner freq (C_c=0.2 nF): {t10m['f_corner_hz']:.2f} Hz, K_cap={t10m['k_cap_db']:.2f} dB")
    print(f"Equal cable capacitance (C_c=C_h): K_cap={t_cable['k_cap_db']:.2f} dB")
    print(f"Self-noise @ 1 kHz: {sn_1k['total_db']:.2f} dB vs Wenz SS0 {ss0_1k:.2f} dB re 1 uPa^2/Hz")
    print(f"Tank gate (d=0.5 m, d_wall=0.6 m): dt_gate={gate['t_gate_max_s']*1e3:.3f} ms, f_min(5 cyc)={gate['f_min_hz']/1e3:.2f} kHz")
    print(f"Minnaert resonance (R0=1.0 mm, z=0.1 m): {f_minn_1mm:.1f} Hz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
