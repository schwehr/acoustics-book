#!/usr/bin/env python3
"""Chapter 7 computational demonstrations: sidescan geometry, resolution, and SAS scaling.

Generates a publication-quality 3-panel figure in ``figures/``:
``fig07_sidescan_slant_shadow_and_sas.png``:
  (a) Sidescan sonar cross-sectional geometry showing towfish altitude, nadir blanking gap,
      slant-range vs. ground-range projection, target layover (top returning before base),
      and exact acoustic shadow height triangulation (H_t = L_s * h / R_s,end).
  (b) Along-track (azimuthal) resolution versus slant range comparing real-aperture sidescan
      sonars (diverging linearly as Delta_y = R_s * theta_h) against range-independent
      Synthetic Aperture Sonar (Delta_y_SAS = d / 2).
  (c) SAS maximum unambiguous tow speed v_max = L_r * c / (4 * R_max) and dual-sided Area
      Coverage Rate (ACR) versus maximum slant range for single-element vs. multi-element
      receiver arrays, with Displaced Phase Center Antenna (DPCA) overlap derating and typical
      AUV cruise-speed envelope.

Uses only Python stdlib + numpy + scipy + matplotlib (fully offline).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def _maybe_scalar(val: np.ndarray, inputs: tuple) -> float | np.ndarray:
    """Return a Python float if all inputs were scalars, else a float ndarray."""
    if all(np.isscalar(x) for x in inputs):
        return float(np.asarray(val).item())
    return np.asarray(val, dtype=float)


def slant_to_ground_range(
    r_slant: float | np.ndarray,
    alt_m: float | np.ndarray,
) -> float | np.ndarray:
    """Convert sidescan slant range to flat-bottom horizontal ground range.

    .. math::
        R_g = \\sqrt{R_s^2 - h^2}, \\qquad R_s \\ge h

    Returns ``np.nan`` inside the water-column nadir gap (``r_slant < alt_m``).

    Parameters
    ----------
    r_slant : float or ndarray
        Slant range from towfish to seafloor return (m).
    alt_m : float or ndarray
        Towfish altitude above a locally flat seafloor (m), must be >= 0.

    Returns
    -------
    float or ndarray
        Horizontal ground range R_g (m), or ``np.nan`` where ``r_slant < alt_m``.
    """
    rs = np.asarray(r_slant, dtype=float)
    h = np.asarray(alt_m, dtype=float)
    if np.any(h < 0.0):
        raise ValueError("Towfish altitude alt_m must be non-negative.")
    if np.any(rs < 0.0):
        raise ValueError("Slant range r_slant must be non-negative.")

    diff = rs * rs - h * h
    with np.errstate(invalid="ignore"):
        rg = np.where(diff >= 0.0, np.sqrt(np.maximum(diff, 0.0)), np.nan)
    return _maybe_scalar(rg, (r_slant, alt_m))


def shadow_target_height(
    alt_m: float | np.ndarray,
    r_slant_shadow_end: float | np.ndarray,
    shadow_len_slant: float | np.ndarray,
) -> float | np.ndarray:
    """Estimate proud seafloor target height from its sidescan acoustic shadow.

    For a flat seafloor and straight-ray propagation, the towfish, target top,
    and shadow termination are collinear along the grazing ray. By similar right
    triangles:

    .. math::
        H_t = \\frac{L_s \\, h}{R_{s,\\mathrm{end}}}

    where ``L_s = R_{s,end} - R_{s,top}`` is the slant-range shadow length.

    Parameters
    ----------
    alt_m : float or ndarray
        Towfish altitude above the seabed h (m), must be > 0.
    r_slant_shadow_end : float or ndarray
        Slant range to the far end of the acoustic shadow R_{s,end} (m), must be >= alt_m.
    shadow_len_slant : float or ndarray
        Measured slant-range length of the shadow L_s (m), with 0 <= L_s <= R_{s,end}.

    Returns
    -------
    float or ndarray
        Estimated target height H_t above the seafloor (m).
    """
    h = np.asarray(alt_m, dtype=float)
    rs_end = np.asarray(r_slant_shadow_end, dtype=float)
    ls = np.asarray(shadow_len_slant, dtype=float)
    if np.any(h <= 0.0):
        raise ValueError("Towfish altitude alt_m must be strictly positive.")
    if np.any(rs_end < h):
        raise ValueError("r_slant_shadow_end must be >= alt_m.")
    if np.any(ls < 0.0) or np.any(ls > rs_end):
        raise ValueError("shadow_len_slant must satisfy 0 <= L_s <= r_slant_shadow_end.")

    ht = (ls * h) / rs_end
    return _maybe_scalar(ht, (alt_m, r_slant_shadow_end, shadow_len_slant))


def sidescan_resolution(
    r_slant: float | np.ndarray,
    alt_m: float,
    beamwidth_deg: float,
    bandwidth_hz: float,
    c: float = 1500.0,
) -> dict[str, float | np.ndarray]:
    """Compute real-aperture sidescan along-track and across-track resolution.

    - Slant-range resolution: ``Delta_r_s = c / (2 * B)``
    - Along-track (azimuth) resolution: ``Delta_y = R_s * theta_h``
    - Across-track ground-range resolution:
      ``Delta_x = (c / (2 * B)) / sin(theta_i) = (c / (2 * B)) / sqrt(1 - (h / R_s)^2)``

    Parameters
    ----------
    r_slant : float or ndarray
        Slant range R_s (m).
    alt_m : float
        Towfish altitude h (m), >= 0.
    beamwidth_deg : float
        Horizontal -3 dB beamwidth theta_h (degrees), > 0.
    bandwidth_hz : float
        Effective signal bandwidth B (Hz) (equals 1/tau for a CW pulse of length tau), > 0.
    c : float, optional
        Seawater sound speed (m/s), default 1500.0.

    Returns
    -------
    dict[str, float or ndarray]
        Dictionary with keys ``along_track_m``, ``across_track_m``, ``slant_range_m``,
        and ``ground_range_m``.
    """
    if alt_m < 0.0:
        raise ValueError("alt_m must be non-negative.")
    if beamwidth_deg <= 0.0:
        raise ValueError("beamwidth_deg must be strictly positive.")
    if bandwidth_hz <= 0.0:
        raise ValueError("bandwidth_hz must be strictly positive.")
    if c <= 0.0:
        raise ValueError("Sound speed c must be strictly positive.")

    rs = np.asarray(r_slant, dtype=float)
    if np.any(rs < 0.0):
        raise ValueError("r_slant must be non-negative.")

    theta_rad = np.deg2rad(beamwidth_deg)
    dr_s = c / (2.0 * bandwidth_hz)
    rg = np.asarray(slant_to_ground_range(rs, alt_m), dtype=float)

    valid = rs >= alt_m
    dy = np.where(valid, rs * theta_rad, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        sin_theta_i = np.where(valid, rg / rs, np.nan)
        dx = np.where(valid, np.where(sin_theta_i > 0.0, dr_s / sin_theta_i, np.inf), np.nan)

    is_scalar = np.isscalar(r_slant)
    return {
        "along_track_m": float(dy.item()) if is_scalar else dy,
        "across_track_m": float(dx.item()) if is_scalar else dx,
        "slant_range_m": float(dr_s),
        "ground_range_m": float(rg.item()) if is_scalar else rg,
    }


def sas_max_speed(
    rx_len_m: float | np.ndarray,
    r_max_m: float | np.ndarray,
    c: float = 1500.0,
    dpca_overlap_frac: float = 0.0,
) -> float | np.ndarray:
    """Compute maximum unambiguous tow speed for a multi-element stripmap SAS.

    To satisfy Nyquist along-track spatial sampling without grating lobes while
    avoiding range ambiguity (ping interval ``T_p >= 2 * R_max / c``):

    .. math::
        v_{\\max} = (1 - \\gamma) \\frac{L_r \\, c}{4 \\, R_{\\max}}

    where ``L_r`` is physical along-track receiver array length (m) and
    ``gamma = dpca_overlap_frac`` is the fraction of the receiver array reserved
    for ping-to-ping Displaced Phase Center Antenna (DPCA) overlap.

    Parameters
    ----------
    rx_len_m : float or ndarray
        Physical along-track length of the receiver array L_r (m), > 0.
    r_max_m : float or ndarray
        Maximum slant range R_max (m), > 0.
    c : float, optional
        Seawater sound speed (m/s), default 1500.0.
    dpca_overlap_frac : float, optional
        Fraction of receiver array overlapped for DPCA micronavigation in [0, 1),
        default 0.0 (theoretical Nyquist limit).

    Returns
    -------
    float or ndarray
        Maximum allowable platform speed v_max (m/s).
    """
    lr = np.asarray(rx_len_m, dtype=float)
    rmax = np.asarray(r_max_m, dtype=float)
    if np.any(lr <= 0.0):
        raise ValueError("Receiver array length rx_len_m must be strictly positive.")
    if np.any(rmax <= 0.0):
        raise ValueError("Maximum range r_max_m must be strictly positive.")
    if c <= 0.0:
        raise ValueError("Sound speed c must be strictly positive.")
    if not (0.0 <= dpca_overlap_frac < 1.0):
        raise ValueError("dpca_overlap_frac must lie in [0, 1).")

    vmax = (1.0 - dpca_overlap_frac) * lr * c / (4.0 * rmax)
    return _maybe_scalar(vmax, (rx_len_m, r_max_m))


def sas_along_track_res(tx_elem_len_m: float | np.ndarray) -> float | np.ndarray:
    """Compute theoretical range-independent along-track resolution of stripmap SAS.

    .. math::
        \\Delta y_{\\mathrm{SAS}} = \\frac{d}{2}

    Parameters
    ----------
    tx_elem_len_m : float or ndarray
        Physical along-track length d of the transmitting element (m), > 0.

    Returns
    -------
    float or ndarray
        Range-independent along-track resolution Delta_y_SAS (m).
    """
    d = np.asarray(tx_elem_len_m, dtype=float)
    if np.any(d <= 0.0):
        raise ValueError("Transmitter element length tx_elem_len_m must be strictly positive.")
    return _maybe_scalar(0.5 * d, (tx_elem_len_m,))


def sas_area_coverage_rate(
    rx_len_m: float | np.ndarray,
    c: float = 1500.0,
    two_sided: bool = True,
    dpca_overlap_frac: float = 0.0,
) -> float | np.ndarray:
    """Compute theoretical maximum SAS Area Coverage Rate (m^2/s).

    For a dual-sided SAS operating at ``v_max = (1 - gamma) * L_r * c / (4 * R_max)``,
    the maximum range cancels identically:

    .. math::
        \\mathrm{ACR}_{2\\text{-side}} = 2 R_{\\max} v_{\\max} = (1 - \\gamma) \\frac{L_r \\, c}{2}
    """
    lr = np.asarray(rx_len_m, dtype=float)
    if np.any(lr <= 0.0):
        raise ValueError("rx_len_m must be strictly positive.")
    if c <= 0.0:
        raise ValueError("Sound speed c must be strictly positive.")
    if not (0.0 <= dpca_overlap_frac < 1.0):
        raise ValueError("dpca_overlap_frac must lie in [0, 1).")
    factor = 0.5 if two_sided else 0.25
    acr = (1.0 - dpca_overlap_frac) * factor * lr * c
    return _maybe_scalar(acr, (rx_len_m,))


def generate_figure(
    out_path: str | Path = Path("figures/fig07_sidescan_slant_shadow_and_sas.png"),
) -> Path:
    """Generate the 3-panel Chapter 7 sidescan geometry and SAS performance figure."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )

    # Colorblind-safe Okabe-Ito palette
    c_blue = "#0072B2"
    c_orange = "#D55E00"
    c_green = "#009E73"
    c_purple = "#CC79A7"
    c_sky = "#56B4E9"
    c_dark = "#1F2937"
    c_sand = "#E6C79C"

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.5), dpi=250)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel (a): Sidescan Geometry — Slant Range, Nadir, Layover, Shadow
    # ------------------------------------------------------------------
    ax = axes[0]
    h = 15.0  # towfish altitude (m)
    rg_tgt = 55.0  # ground range to proud target front face (m)
    ht = 3.5  # target height (m)
    w_tgt = 3.5  # target width (m)

    # Collinear grazing ray from (0, h) through target top (rg_tgt, ht) to seabed z=0
    rg_shadow_end = rg_tgt * h / (h - ht)  # 55 * 15 / 11.5 = 71.739 m
    rs_top = np.hypot(rg_tgt, h - ht)
    rs_base = np.hypot(rg_tgt, h)
    rs_shadow_end = np.hypot(rg_shadow_end, h)
    ls_slant = rs_shadow_end - rs_top
    ht_check = shadow_target_height(h, rs_shadow_end, ls_slant)

    # Water column & seafloor fill
    ax.axhspan(0, 22, color="#EFF7FC", zorder=0)
    ax.axhspan(-4.5, 0, color=c_sand, alpha=0.55, zorder=1)
    ax.axhline(0, color="#7A5C38", lw=1.6, zorder=2)

    # Vertical fan beam shading (from nadir edge to far range)
    beam_poly = patches.Polygon(
        [(0, h), (10.0, 0), (96.0, 0), (96.0, 2.5)],
        closed=True,
        facecolor=c_sky,
        alpha=0.14,
        edgecolor="none",
        zorder=1,
    )
    ax.add_patch(beam_poly)

    # Nadir gap shading (directly under towfish, before first seafloor echo / steep blind zone)
    nadir_poly = patches.Polygon(
        [(0, h), (0, 0), (10.0, 0)],
        closed=True,
        facecolor="#CBD5E1",
        alpha=0.45,
        edgecolor="#64748B",
        linestyle=":",
        lw=0.9,
        zorder=2,
    )
    ax.add_patch(nadir_poly)
    ax.annotate(
        "Nadir gap\n($R_s < h$, steep\nblind zone)",
        xy=(4.5, 5.2),
        xytext=(18.5, 18.0),
        fontsize=7.7,
        color="#334155",
        ha="left",
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.9},
        zorder=6,
    )

    # Proud target block
    tgt_rect = patches.Rectangle(
        (rg_tgt, 0.0),
        w_tgt,
        ht,
        facecolor=c_orange,
        edgecolor=c_dark,
        lw=1.2,
        zorder=5,
    )
    ax.add_patch(tgt_rect)

    # Acoustic shadow zone behind target
    shadow_poly = patches.Polygon(
        [(rg_tgt + w_tgt, 0.0), (rg_tgt, ht), (rg_shadow_end, 0.0)],
        closed=True,
        facecolor="#1E293B",
        alpha=0.25,
        edgecolor="none",
        zorder=3,
    )
    ax.add_patch(shadow_poly)
    ax.plot(
        [rg_tgt + w_tgt, rg_shadow_end],
        [0.0, 0.0],
        color=c_dark,
        lw=4.2,
        solid_capstyle="butt",
        zorder=6,
        label="Acoustic shadow on seabed",
    )

    # Grazing ray from towfish through target top to shadow end
    ax.plot([0, rg_tgt], [h, ht], color=c_blue, lw=1.6, zorder=4)
    ax.plot([rg_tgt, rg_shadow_end], [ht, 0], color=c_blue, lw=1.6, ls="--", zorder=4)
    # Ray to target base
    ax.plot([0, rg_tgt], [h, 0], color=c_green, lw=1.2, ls="-.", zorder=4)

    # Constant-slant-range arc through target top (illustrating layover!)
    ang = np.linspace(-np.pi / 2.2, -0.05, 120)
    arc_x = rs_top * np.cos(ang)
    arc_z = h + rs_top * np.sin(ang)
    mask_arc = (arc_z >= -0.4) & (arc_x >= rg_tgt - 8.0) & (arc_x <= rg_tgt + 5.0)
    ax.plot(arc_x[mask_arc], arc_z[mask_arc], color=c_orange, lw=1.2, ls=":", zorder=5)

    # Towfish icon
    towfish = patches.FancyBboxPatch(
        (-2.2, h - 0.65),
        4.4,
        1.3,
        boxstyle="round,pad=0.15",
        facecolor=c_dark,
        edgecolor="white",
        lw=0.8,
        zorder=7,
    )
    ax.add_patch(towfish)
    ax.text(-2.0, h + 2.2, "Towfish\n($h = 15$ m)", fontsize=8.0, fontweight="bold", color=c_dark, ha="left")

    # Altitude dimension line
    ax.annotate(
        "",
        xy=(-3.8, 0),
        xytext=(-3.8, h),
        arrowprops={"arrowstyle": "<->", "color": c_dark, "lw": 1.1},
    )
    ax.text(-5.2, h / 2.0, "$h$", fontsize=9.5, ha="right", va="center", fontweight="bold")

    # Ground-range & shadow-length brackets below seabed
    ax.annotate(
        "",
        xy=(0, -1.6),
        xytext=(rg_tgt, -1.6),
        arrowprops={"arrowstyle": "<->", "color": c_green, "lw": 1.1},
    )
    ax.text(rg_tgt / 2.0, -2.9, r"$R_g = \sqrt{R_s^2 - h^2} = 55.0\,$m", fontsize=7.8, ha="center", color=c_green, fontweight="bold")

    ax.annotate(
        "",
        xy=(rg_tgt, -1.6),
        xytext=(rg_shadow_end, -1.6),
        arrowprops={"arrowstyle": "<->", "color": c_dark, "lw": 1.1},
    )
    ax.text(
        0.5 * (rg_tgt + rg_shadow_end) + 2.0,
        -2.9,
        f"$L_g$ = {rg_shadow_end - rg_tgt:.1f} m",
        fontsize=7.8,
        ha="center",
        color=c_dark,
        fontweight="bold",
    )

    # Annotations for Layover, R_s,top, L_s, and Shadow height
    ax.annotate(
        f"Layover: top ($R_{{s,\\mathrm{{top}}}}$={rs_top:.1f} m)\nreturns before base ({rs_base:.1f} m)",
        xy=(rg_tgt, ht),
        xytext=(34.5, 11.4),
        fontsize=7.6,
        color=c_orange,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": c_orange, "lw": 1.0},
        zorder=7,
    )
    ax.annotate(
        f"Shadow end\n$R_{{s,\\mathrm{{end}}}}$={rs_shadow_end:.1f} m\n($L_s$={ls_slant:.1f} m)",
        xy=(rg_shadow_end, 0.2),
        xytext=(72.0, 7.6),
        fontsize=7.6,
        color=c_blue,
        arrowprops={"arrowstyle": "->", "color": c_blue, "lw": 1.0},
        zorder=7,
    )
    ax.text(
        68.0,
        20.2,
        f"Exact shadow height:\n$H_t = L_s\\,h / R_{{s,\\mathrm{{end}}}} = {ht_check:.1f}$ m",
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": c_blue, "alpha": 0.95},
        ha="center",
        va="top",
        zorder=8,
    )

    ax.set_xlim(-7.5, 96.0)
    ax.set_ylim(-4.5, 22.0)
    ax.set_xlabel("Horizontal Ground Range $R_g$ (m)")
    ax.set_ylabel("Height Above Seafloor $z$ (m)")
    ax.set_title("(a) Sidescan Geometry: Slant Range, Layover & Shadow")
    ax.grid(True, linestyle=":", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel (b): Along-Track Resolution vs. Slant Range (SSS vs. SAS)
    # ------------------------------------------------------------------
    ax = axes[1]
    rs_grid = np.linspace(15.0, 300.0, 400)

    res_100k = sidescan_resolution(rs_grid, alt_m=10.0, beamwidth_deg=1.0, bandwidth_hz=20e3)["along_track_m"]
    res_400k = sidescan_resolution(rs_grid, alt_m=10.0, beamwidth_deg=0.4, bandwidth_hz=40e3)["along_track_m"]
    res_df = sidescan_resolution(rs_grid, alt_m=10.0, beamwidth_deg=0.2, bandwidth_hz=60e3)["along_track_m"]
    sas_3cm = np.full_like(rs_grid, sas_along_track_res(0.06))
    sas_2cm = np.full_like(rs_grid, sas_along_track_res(0.04))

    ax.semilogy(rs_grid, res_100k, color=c_orange, lw=2.0, label=r"Real-aperture SSS ($\theta_h = 1.0^\circ$, ~100 kHz)")
    ax.semilogy(rs_grid, res_400k, color=c_purple, lw=2.0, ls="--", label=r"Real-aperture SSS ($\theta_h = 0.4^\circ$, ~400 kHz)")
    ax.semilogy(rs_grid, res_df, color=c_sky, lw=1.8, ls="-.", label=r"Multi-beam focused SSS ($\theta_h = 0.2^\circ$)")
    ax.semilogy(rs_grid, sas_3cm, color=c_blue, lw=2.4, label=r"SAS ($d = 6$ cm $\Rightarrow \Delta y_{\mathrm{SAS}} = 3$ cm)")
    ax.semilogy(rs_grid, sas_2cm, color=c_green, lw=2.0, ls=":", label=r"Ultra-HD SAS ($d = 4$ cm $\Rightarrow \Delta y_{\mathrm{SAS}} = 2$ cm)")

    # Highlight 200 m comparison
    r_ref = 200.0
    dy_400_ref = float(sidescan_resolution(r_ref, 10.0, 0.4, 40e3)["along_track_m"])
    dy_sas_ref = float(sas_along_track_res(0.06))
    ax.scatter([r_ref, r_ref], [dy_400_ref, dy_sas_ref], color=[c_purple, c_blue], s=36, zorder=6)
    ax.annotate(
        "",
        xy=(r_ref, dy_sas_ref * 1.12),
        xytext=(r_ref, dy_400_ref * 0.88),
        arrowprops={"arrowstyle": "<->", "color": c_dark, "lw": 1.3},
    )
    ax.text(
        r_ref + 6.0,
        np.sqrt(dy_400_ref * dy_sas_ref),
        f"{dy_400_ref / dy_sas_ref:.0f}x sharper\nat 200 m\n(1.40 m vs. 3 cm)",
        fontsize=8.0,
        color=c_dark,
        va="center",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FFFBEB", "edgecolor": "#D97706", "alpha": 0.92},
    )

    ax.set_xlim(15, 300)
    ax.set_ylim(0.012, 32.0)
    ax.set_xlabel("Slant Range $R_s$ (m)")
    ax.set_ylabel(r"Along-Track Resolution $\Delta y$ (m, log scale)")
    ax.set_title(r"(b) Along-Track Resolution: Real Aperture vs. SAS")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (c): SAS Max Tow Speed & ACR vs. Max Slant Range
    # ------------------------------------------------------------------
    ax = axes[2]
    rmax_grid = np.linspace(50.0, 350.0, 350)
    c_sw = 1500.0

    configs = [
        (0.05, "Single element ($L_r=0.05$ m)", c_orange, ":", 0.0),
        (0.60, "Compact 16-el array ($L_r=0.60$ m)", c_purple, "-.", 0.0),
        (1.20, "HISAS-class 32-el ($L_r=1.20$ m)", c_blue, "-", 0.0),
        (1.20, "HISAS-class w/ 15% DPCA overlap", c_blue, "--", 0.15),
        (2.00, "Long array ($L_r=2.00$ m)", c_green, "-", 0.0),
    ]

    for lr, label, col, ls, ov in configs:
        vmax = sas_max_speed(lr, rmax_grid, c=c_sw, dpca_overlap_frac=ov)
        acr_km2_h = float(sas_area_coverage_rate(lr, c=c_sw, two_sided=True, dpca_overlap_frac=ov)) * 3600.0 / 1e6
        lw = 2.3 if (lr == 1.20 and ov == 0.0) else 1.8
        ax.plot(rmax_grid, vmax, color=col, ls=ls, lw=lw, label=f"{label} [{acr_km2_h:.2f} km$^2$/h]")

    # Typical AUV cruise band (1.5 - 2.5 m/s ~ 3 - 5 kt)
    ax.axhspan(1.5, 2.5, color="#FEF3C7", alpha=0.55, zorder=0)
    ax.text(345.0, 2.0, "Typical AUV\ncruise (3–5 kt)", fontsize=7.8, color="#92400E", ha="right", va="center", fontweight="bold")

    # Mark 200 m HISAS-class operating point
    v_200 = float(sas_max_speed(1.20, 200.0, c=c_sw, dpca_overlap_frac=0.15))
    ax.scatter([200.0], [v_200], color=c_blue, s=40, zorder=6)
    ax.annotate(
        f"200 m @ {v_200:.2f} m/s\n({v_200 * 1.94384:.1f} kt)",
        xy=(200.0, v_200),
        xytext=(248.0, 3.85),
        fontsize=7.8,
        color=c_blue,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": c_blue, "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": c_blue, "lw": 1.1},
    )

    ax.set_xlim(50, 350)
    ax.set_ylim(0.0, 6.2)
    ax.set_xlabel(r"Maximum Slant Range $R_{\max}$ (m)")
    ax.set_ylabel(r"Max Unambiguous Tow Speed $v_{\max}$ (m s$^{-1}$)")
    ax.set_title(r"(c) SAS Speed Limit & Area Coverage Rate")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=7.4)

    # Secondary y-axis in knots
    ax_kt = ax.twinx()
    ax_kt.set_ylim(0.0, 6.2 * 1.943844)
    ax_kt.set_ylabel("Max Tow Speed (knots)", fontsize=9.0, color="#475569")
    ax_kt.tick_params(axis="y", labelcolor="#475569", labelsize=8.5)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    generated = generate_figure()
    print(f"Generated figure: {generated}")
    # Print worked-example verification numbers
    rg = slant_to_ground_range(76.485293, 15.0)
    ht = shadow_target_height(15.0, 76.485293, 15.297059)
    res_200 = sidescan_resolution(200.0, 15.0, 0.4, 40e3)
    v_hisas = sas_max_speed(1.20, 200.0, dpca_overlap_frac=0.15)
    acr_hisas = sas_area_coverage_rate(1.20, two_sided=True, dpca_overlap_frac=0.15) * 3600.0 / 1e6
    print(f"Check R_g(76.49, 15) = {rg:.2f} m, H_t = {ht:.3f} m")
    print(
        f"Check 400 kHz SSS @ 200 m: dy={res_200['along_track_m']:.3f} m, "
        f"dx={res_200['across_track_m']:.4f} m, dr_s={res_200['slant_range_m']:.4f} m"
    )
    print(f"Check HISAS-class (L_r=1.20 m, 15% DPCA) @ 200 m: v_max={v_hisas:.3f} m/s ({v_hisas*1.94384:.2f} kt), ACR={acr_hisas:.2f} km^2/h")
