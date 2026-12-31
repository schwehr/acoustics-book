#!/usr/bin/env python3
"""Chapter 6 computational demonstrations: multibeam ray tracing, refraction artifacts,
IHO S-44 (6th Ed.) Total Vertical Uncertainty bounds, and patch-test roll calibration.

Generates a publication-quality 2-panel figure in ``figures/``:
``fig06_mbes_refraction_smile_frown.png``:
  (a) True flat seafloor (50 m depth) versus reconstructed cross-track bathymetry under
      surface sound-speed biases (-6, -3, +3, +6 m/s) in a realistic summer-thermocline
      sound-speed profile, demonstrating upward-curving outer-beam "smiles" (low assumed
      surface sound speed) and downward-curving "frowns" (high assumed surface sound speed),
      with an embedded sound-speed profile inset.
  (b) Reconstructed vertical depth error versus nominal swath angle (-65 deg to +65 deg)
      compared directly against IHO S-44 (6th Edition) Exclusive Order, Special Order,
      and Order 1a/1b maximum allowable Total Vertical Uncertainty (TVU, 95% confidence).

Uses only Python stdlib + numpy + scipy + matplotlib (fully offline).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# IHO S-44 6th Edition (Ed. 6.0.0 2020 / Ed. 6.1.0 2022 / Ed. 6.2.0 2024) Table 1
# TVU_max(d) = sqrt(a^2 + (b * d)^2) at 95% confidence level.
IHO_S44_TVU_PARAMS: dict[str, tuple[float, float]] = {
    "exclusive": (0.15, 0.0075),
    "special": (0.25, 0.0075),
    "1a": (0.50, 0.013),
    "1b": (0.50, 0.013),
    "2": (1.00, 0.023),
}


def _maybe_scalar(val: np.ndarray, was_scalar: bool) -> float | np.ndarray:
    """Return Python float if input was scalar, else float64 NumPy array."""
    if was_scalar:
        return float(np.asarray(val).item())
    return np.asarray(val, dtype=float)


def _normalize_iho_order(order: str) -> str:
    """Normalize IHO S-44 survey order strings (e.g. 'Order 1a' -> '1a')."""
    key = order.strip().lower()
    for prefix in ("order ", "order_", "order-"):
        if key.startswith(prefix):
            key = key[len(prefix) :]
    if key.endswith(" order"):
        key = key[: -len(" order")].strip()
    if key not in IHO_S44_TVU_PARAMS:
        valid = ", ".join(sorted(IHO_S44_TVU_PARAMS))
        raise ValueError(f"Unknown IHO S-44 order {order!r}; expected one of: {valid}")
    return key


def iho_s44_tvu_max(depth_m: float | np.ndarray, order: str = "Special") -> float | np.ndarray:
    """Compute IHO S-44 (6th Ed.) maximum allowable Total Vertical Uncertainty (95% CI).

    Parameters
    ----------
    depth_m : float or ndarray
        Water depth in meters (must be >= 0).
    order : str, optional
        IHO S-44 6th Edition survey order: ``"Exclusive"``, ``"Special"`` (default),
        ``"Order 1a"`` / ``"1a"``, ``"Order 1b"`` / ``"1b"``, or ``"Order 2"`` / ``"2"``.

    Returns
    -------
    float or ndarray
        Maximum allowable TVU in meters at the 95% confidence level:
        ``sqrt(a**2 + (b * depth_m)**2)``.
    """
    was_scalar = bool(np.isscalar(depth_m))
    d = np.asarray(depth_m, dtype=float)
    if np.any(d < 0.0):
        raise ValueError("depth_m must be non-negative")
    a, b = IHO_S44_TVU_PARAMS[_normalize_iho_order(order)]
    tvu = np.sqrt(a**2 + (b * d) ** 2)
    return _maybe_scalar(tvu, was_scalar)


def _prepare_ssp(ssp_z: np.ndarray, ssp_c: np.ndarray, z_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Validate and extend a piecewise-linear sound-speed profile to cover [0, z_max]."""
    z = np.asarray(ssp_z, dtype=float)
    c = np.asarray(ssp_c, dtype=float)
    if z.ndim != 1 or c.ndim != 1 or z.size != c.size or z.size < 2:
        raise ValueError("ssp_z and ssp_c must be 1-D arrays of equal length >= 2")
    if np.any(np.diff(z) <= 0.0):
        raise ValueError("ssp_z must be strictly increasing")
    if np.any(c <= 0.0):
        raise ValueError("ssp_c must be strictly positive")
    if z[0] > 0.0:
        z = np.concatenate(([0.0], z))
        c = np.concatenate(([c[0]], c))
    if z[-1] < z_max:
        z = np.concatenate((z, [z_max]))
        c = np.concatenate((c, [c[-1]]))
    return z, c


def _trace_to_depth(
    ray_param_p: float,
    z_target: float,
    z_nodes: np.ndarray,
    c_nodes: np.ndarray,
) -> tuple[float, float]:
    """Exact piecewise constant-gradient Snell ray trace from z=0 down to z=z_target.

    Parameters
    ----------
    ray_param_p : float
        Signed Snell ray parameter ``p = sin(theta) / c`` in s/m.
    z_target : float
        Target seafloor depth in meters (> 0).
    z_nodes, c_nodes : ndarray
        Piecewise-linear sound-speed profile nodes (z in m, c in m/s).

    Returns
    -------
    tuple[float, float]
        ``(y_m, t_one_way_s)`` across-track horizontal range and one-way travel time.
    """
    sign_p = 1.0 if ray_param_p >= 0.0 else -1.0
    p_abs = abs(ray_param_p)
    y_total = 0.0
    t_total = 0.0

    for i in range(len(z_nodes) - 1):
        z0 = z_nodes[i]
        z1 = z_nodes[i + 1]
        if z0 >= z_target:
            break
        c0 = c_nodes[i]
        c1_full = c_nodes[i + 1]
        g = (c1_full - c0) / (z1 - z0)
        z_end = min(z1, z_target)
        dz = z_end - z0
        c1 = c0 + g * dz

        s0 = p_abs * c0
        s1 = p_abs * c1
        if s0 >= 1.0 or s1 >= 1.0:
            raise ValueError(
                f"Ray turned before reaching target depth z={z_target:.2f} m "
                f"(|p|*c reached {max(s0, s1):.4f} >= 1)."
            )

        cos0 = float(np.sqrt(max(0.0, 1.0 - s0 * s0)))
        cos1 = float(np.sqrt(max(0.0, 1.0 - s1 * s1)))

        if abs(g) < 1e-10:
            if p_abs == 0.0:
                dy = 0.0
            else:
                dy = dz * (s0 / cos0)
            dt = dz / (c0 * cos0)
        else:
            if p_abs == 0.0:
                dy = 0.0
                dt = float(np.log(c1 / c0) / g)
            else:
                dy = (cos0 - cos1) / (p_abs * g)
                dt = float(np.log((c1 / c0) * ((1.0 + cos0) / (1.0 + cos1))) / g)

        y_total += sign_p * dy
        t_total += dt

    return y_total, t_total


def _trace_for_time(
    ray_param_p: float,
    t_one_way: float,
    z_nodes: np.ndarray,
    c_nodes: np.ndarray,
) -> tuple[float, float]:
    """Exact piecewise constant-gradient Snell ray trace from z=0 for a fixed one-way time.

    Parameters
    ----------
    ray_param_p : float
        Signed Snell ray parameter ``p = sin(theta) / c`` in s/m.
    t_one_way : float
        One-way acoustic travel time in seconds (>= 0).
    z_nodes, c_nodes : ndarray
        Piecewise-linear sound-speed profile nodes (z in m, c in m/s).

    Returns
    -------
    tuple[float, float]
        Reconstructed ``(y_m, z_m)`` coordinates in meters.
    """
    sign_p = 1.0 if ray_param_p >= 0.0 else -1.0
    p_abs = abs(ray_param_p)
    y_total = 0.0
    z_curr = 0.0
    t_rem = float(t_one_way)

    # Extend bottom half-space with constant sound speed if needed
    z_ext = np.concatenate((z_nodes, [z_nodes[-1] + 20000.0]))
    c_ext = np.concatenate((c_nodes, [c_nodes[-1]]))

    for i in range(len(z_ext) - 1):
        if t_rem <= 0.0:
            break
        z0 = z_ext[i]
        z1 = z_ext[i + 1]
        c0 = c_ext[i]
        c1 = c_ext[i + 1]
        g = (c1 - c0) / (z1 - z0)

        s0 = p_abs * c0
        if s0 >= 1.0:
            # Already horizontal / turned; march horizontally at c0
            y_total += sign_p * c0 * t_rem
            t_rem = 0.0
            break
        cos0 = float(np.sqrt(max(0.0, 1.0 - s0 * s0)))

        # Check whether the ray turns inside this layer (only possible when g > 0 and p_abs*c1 >= 1)
        s1 = p_abs * c1
        if s1 >= 1.0 and g > 1e-10 and p_abs > 0.0:
            # Time to reach turning point where sin(theta) = 1 (tan(theta/2) = 1)
            tan_half_0 = s0 / (1.0 + cos0)
            dt_turn = float(np.log(1.0 / tan_half_0) / g)
            if t_rem <= dt_turn:
                u = tan_half_0 * float(np.exp(g * t_rem))
                s_end = (2.0 * u) / (1.0 + u * u)
                cos_end = (1.0 - u * u) / (1.0 + u * u)
                c_end = s_end / p_abs
                z_curr = z0 + (c_end - c0) / g
                y_total += sign_p * (cos0 - cos_end) / (p_abs * g)
                t_rem = 0.0
                break
            # Ray reaches turning point and refracts back upward inside same gradient
            u = tan_half_0 * float(np.exp(g * t_rem))
            s_end = (2.0 * u) / (1.0 + u * u)
            cos_end = (1.0 - u * u) / (1.0 + u * u)
            c_end = s_end / p_abs
            z_curr = max(0.0, z0 + (c_end - c0) / g)
            y_total += sign_p * (cos0 - cos_end) / (p_abs * g)
            t_rem = 0.0
            break

        cos1 = float(np.sqrt(max(0.0, 1.0 - s1 * s1)))

        if abs(g) < 1e-10:
            dz_layer = z1 - z0
            dt_layer = dz_layer / (c0 * cos0)
            if t_rem <= dt_layer:
                z_curr = z0 + c0 * cos0 * t_rem
                y_total += sign_p * c0 * s0 * t_rem
                t_rem = 0.0
                break
            z_curr = z1
            y_total += sign_p * (dz_layer * (s0 / cos0) if p_abs > 0.0 else 0.0)
            t_rem -= dt_layer
        else:
            if p_abs == 0.0:
                dt_layer = float(np.log(c1 / c0) / g)
                if t_rem <= dt_layer:
                    c_end = c0 * float(np.exp(g * t_rem))
                    z_curr = z0 + (c_end - c0) / g
                    t_rem = 0.0
                    break
                z_curr = z1
                t_rem -= dt_layer
            else:
                tan_half_0 = s0 / (1.0 + cos0)
                dt_layer = float(np.log((c1 / c0) * ((1.0 + cos0) / (1.0 + cos1))) / g)
                if t_rem <= dt_layer:
                    u = tan_half_0 * float(np.exp(g * t_rem))
                    s_end = (2.0 * u) / (1.0 + u * u)
                    cos_end = (1.0 - u * u) / (1.0 + u * u)
                    c_end = s_end / p_abs
                    z_curr = z0 + (c_end - c0) / g
                    y_total += sign_p * (cos0 - cos_end) / (p_abs * g)
                    t_rem = 0.0
                    break
                z_curr = z1
                y_total += sign_p * (cos0 - cos1) / (p_abs * g)
                t_rem -= dt_layer

    return y_total, z_curr


def trace_mbes_swath(
    angles_deg: np.ndarray | list[float],
    z_true_m: float,
    ssp_z: np.ndarray | list[float],
    ssp_c: np.ndarray | list[float],
    c_surface_bias: float = 0.0,
) -> dict[str, np.ndarray]:
    """Simulate a multibeam swath over a flat seafloor with optional surface sound-speed bias.

    The forward step traces each beam exactly through the true piecewise-linear sound-speed
    profile ``(ssp_z, ssp_c)`` down to the flat horizontal seafloor ``z_true_m`` to obtain the
    physical two-way travel time ``twtt_s`` and true seafloor intercept ``y_true_m``.

    The reconstruction step models a biased surface sound-speed sensor reading
    ``c_surf_used = c_true(0) + c_surface_bias`` entering the processor's Snell ray parameter
    ``p_used = sin(theta) / c_surf_used`` while ray-tracing through the water-column profile
    for the measured one-way travel time ``twtt_s / 2``:
      - ``c_surface_bias < 0`` (low assumed surface sound speed): ``|p_used| > |p_true|``,
        bending reconstructed outer beams overly horizontally so they plot **too shallow**
        (upward-curving **"smile"** artifact, ``depth_error_m < 0``).
      - ``c_surface_bias > 0`` (high assumed surface sound speed): ``|p_used| < |p_true|``,
        bending reconstructed outer beams overly steeply so they plot **too deep**
        (downward-curving **"frown"** artifact, ``depth_error_m > 0``).
      - ``c_surface_bias == 0``: exact inversion (``depth_error_m == 0``).

    Parameters
    ----------
    angles_deg : array-like
        Signed nominal swath beam angles from nadir in degrees (negative = port,
        positive = starboard).
    z_true_m : float
        True flat seafloor depth in meters (> 0).
    ssp_z : array-like
        Depth nodes of the true sound-speed profile in meters (strictly increasing).
    ssp_c : array-like
        Sound speed at ``ssp_z`` in m/s.
    c_surface_bias : float, optional
        Additive bias applied to the surface sound speed in m/s
        (``c_surf_used - c_surf_true``). Default is ``0.0``.

    Returns
    -------
    dict[str, ndarray]
        Dictionary containing:
        - ``angles_deg``: beam angles from nadir (deg)
        - ``y_true_m``: true across-track coordinates (m)
        - ``z_true_m``: true seafloor depths (m)
        - ``twtt_s``: exact two-way travel times (s)
        - ``y_est_m``: reconstructed across-track coordinates (m)
        - ``z_est_m``: reconstructed depths (m)
        - ``depth_error_m``: ``z_est_m - z_true_m`` (m; < 0 = smile/shallow, > 0 = frown/deep)
        - ``across_error_m``: ``y_est_m - y_true_m`` (m)
    """
    if z_true_m <= 0.0:
        raise ValueError("z_true_m must be strictly positive")

    angles = np.asarray(angles_deg, dtype=float)
    z_nodes, c_nodes = _prepare_ssp(np.asarray(ssp_z, dtype=float), np.asarray(ssp_c, dtype=float), z_true_m)

    c0_true = float(c_nodes[0])
    c0_used = c0_true + float(c_surface_bias)
    if c0_used <= 0.0:
        raise ValueError("Biased surface sound speed must remain strictly positive")

    y_true = np.empty_like(angles, dtype=float)
    t1_true = np.empty_like(angles, dtype=float)
    y_est = np.empty_like(angles, dtype=float)
    z_est = np.empty_like(angles, dtype=float)

    for idx, theta_deg in enumerate(angles):
        sin_th = float(np.sin(np.deg2rad(theta_deg)))
        p_true = sin_th / c0_true
        yt, t1 = _trace_to_depth(p_true, z_true_m, z_nodes, c_nodes)
        y_true[idx] = yt
        t1_true[idx] = t1

        p_used = sin_th / c0_used
        ye, ze = _trace_for_time(p_used, t1, z_nodes, c_nodes)
        y_est[idx] = ye
        z_est[idx] = ze

    z_true_arr = np.full_like(angles, float(z_true_m), dtype=float)
    return {
        "angles_deg": angles,
        "y_true_m": y_true,
        "z_true_m": z_true_arr,
        "twtt_s": 2.0 * t1_true,
        "y_est_m": y_est,
        "z_est_m": z_est,
        "depth_error_m": z_est - z_true_arr,
        "across_error_m": y_est - y_true,
    }


def patch_test_roll_bias(
    z_port: float | np.ndarray,
    z_stbd: float | np.ndarray,
    y_across: float | np.ndarray,
) -> float:
    """Estimate multibeam roll mounting bias from reciprocal patch-test lines.

    On two opposite-heading passes over the same across-track seafloor corridor at
    horizontal offset ``y_across`` from nadir, a starboard-down roll mounting error
    ``delta_phi`` produces opposite apparent depth shifts:
        ``z_stbd(y) = z_true(y) + y * tan(delta_phi)``
        ``z_port(y) = z_true(y) - y * tan(delta_phi)``
    so ``z_stbd - z_port = 2 * y * tan(delta_phi)``. Least-squares regression through
    the origin recovers ``delta_phi`` while canceling true seafloor depth and slope.

    Parameters
    ----------
    z_port : float or ndarray
        Measured depths (m, positive downward) when the seafloor points lie on the
        port side of the vessel (reciprocal pass).
    z_stbd : float or ndarray
        Measured depths (m, positive downward) at the same seafloor locations when
        they lie on the starboard side of the vessel (initial pass).
    y_across : float or ndarray
        Across-track horizontal offsets ``y`` (m) corresponding to each paired sounding
        (non-zero sum of squares required).

    Returns
    -------
    float
        Estimated roll mounting misalignment ``delta_phi`` in degrees (positive =
        sonar frame rolled starboard-down relative to the Motion Reference Unit).
    """
    zp = np.asarray(z_port, dtype=float)
    zs = np.asarray(z_stbd, dtype=float)
    y = np.asarray(y_across, dtype=float)
    if not (zp.shape == zs.shape == y.shape):
        raise ValueError("z_port, z_stbd, and y_across must have identical shapes")
    denom = float(2.0 * np.sum(y * y))
    if denom <= 0.0:
        raise ValueError("y_across must contain at least one non-zero across-track offset")
    tan_phi = float(np.sum(y * (zs - zp))) / denom
    return float(np.rad2deg(np.arctan(tan_phi)))


def default_continental_shelf_ssp() -> tuple[np.ndarray, np.ndarray]:
    """Return a realistic summer continental-shelf sound-speed profile (0–60 m)."""
    ssp_z = np.array([0.0, 10.0, 15.0, 22.0, 30.0, 45.0, 60.0], dtype=float)
    ssp_c = np.array([1522.0, 1521.8, 1515.0, 1501.0, 1492.5, 1489.0, 1488.2], dtype=float)
    return ssp_z, ssp_c


def generate_figure(out_path: str | Path) -> Path:
    """Generate the 2-panel MBES refraction smile/frown and IHO S-44 TVU figure."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    z_true = 50.0
    ssp_z, ssp_c = default_continental_shelf_ssp()
    angles = np.linspace(-65.0, 65.0, 261)

    biases = [
        (-6.0, r"$\Delta c_{\mathrm{surf}} = -6\,\mathrm{m\,s^{-1}}$ (strong smile)", "#0072B2", "-"),
        (-3.0, r"$\Delta c_{\mathrm{surf}} = -3\,\mathrm{m\,s^{-1}}$ (moderate smile)", "#56B4E9", "--"),
        (0.0, r"$\Delta c_{\mathrm{surf}} = 0\,\mathrm{m\,s^{-1}}$ (true flat seafloor)", "#111111", ":"),
        (+3.0, r"$\Delta c_{\mathrm{surf}} = +3\,\mathrm{m\,s^{-1}}$ (moderate frown)", "#E69F00", "--"),
        (+6.0, r"$\Delta c_{\mathrm{surf}} = +6\,\mathrm{m\,s^{-1}}$ (strong frown)", "#D55E00", "-"),
    ]

    results = {b: trace_mbes_swath(angles, z_true, ssp_z, ssp_c, c_surface_bias=b) for b, _, _, _ in biases}

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.6,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=250)

    # --- Panel (a): Cross-track bathymetry showing smile vs frown (inverted depth axis) ---
    for bias, label, color, ls in biases:
        res = results[bias]
        lw = 2.1 if abs(bias) == 6.0 else (1.7 if abs(bias) == 3.0 else 1.8)
        ax1.plot(res["y_est_m"], res["z_est_m"], color=color, linestyle=ls, linewidth=lw, label=label)

    ax1.invert_yaxis()
    ax1.set_xlim(-115.0, 115.0)
    ax1.set_ylim(51.48, 48.32)
    ax1.axvline(0.0, color="#888888", linestyle=":", linewidth=0.9, alpha=0.8)
    ax1.set_xlabel(r"Across-Track Distance $y$ ($\mathrm{m}$; Port $< 0 <$ Starboard)")
    ax1.set_ylabel(r"Reconstructed Depth $z$ ($\mathrm{m}$, positive downward)")
    ax1.set_title("(a) Flat-Seafloor Swath: Surface Sound-Speed \"Smile\" vs. \"Frown\"", fontweight="bold", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.45)

    # Crisp non-overlapping callouts landing directly on the +/-6 m/s curves
    idx_smile = -18  # ~60.5 deg on starboard side
    ax1.annotate(
        '"Smile" (low $c_{\\mathrm{surf}}$)\nOuter beams too shallow',
        xy=(float(results[-6.0]["y_est_m"][idx_smile]), float(results[-6.0]["z_est_m"][idx_smile])),
        xytext=(24.0, 48.94),
        fontsize=8.6,
        fontweight="bold",
        color="#005587",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 1.3},
    )
    ax1.annotate(
        '"Frown" (high $c_{\\mathrm{surf}}$)\nOuter beams too deep',
        xy=(float(results[+6.0]["y_est_m"][idx_smile]), float(results[+6.0]["z_est_m"][idx_smile])),
        xytext=(38.0, 51.18),
        fontsize=8.6,
        fontweight="bold",
        color="#A63F00",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 1.3},
    )

    # Embedded SVP inset placed in the completely unobstructed lower-center whitespace
    inset = ax1.inset_axes([0.30, 0.10, 0.22, 0.28])
    inset.plot(ssp_c, ssp_z, color="#009E73", linewidth=1.8)
    inset.axhline(z_true, color="#333333", linestyle="--", linewidth=0.9)
    inset.invert_yaxis()
    inset.set_xlim(1484.0, 1527.0)
    inset.set_ylim(58.0, 0.0)
    inset.set_title("True SVP", fontsize=8.0, fontweight="bold", pad=2)
    inset.set_xlabel(r"$c$ ($\mathrm{m\,s^{-1}}$)", fontsize=7.4, labelpad=1)
    inset.set_ylabel(r"$z$ ($\mathrm{m}$)", fontsize=7.4, labelpad=1)
    inset.tick_params(labelsize=7.0)
    inset.grid(True, linestyle=":", alpha=0.45)
    inset.set_facecolor("#FAFAFA")

    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.8)

    # --- Panel (b): Vertical depth error vs swath angle against IHO S-44 6th Ed. TVU ---
    tvu_excl = float(iho_s44_tvu_max(z_true, "Exclusive"))
    tvu_spec = float(iho_s44_tvu_max(z_true, "Special"))
    tvu_1a = float(iho_s44_tvu_max(z_true, "1a"))

    ax2.axhspan(-tvu_1a, +tvu_1a, color="#E8F4EA", alpha=0.75, zorder=0, label=f"IHO S-44 Order 1a/1b ($\\pm {tvu_1a:.2f}\\,\\mathrm{{m}}$)")
    ax2.axhspan(-tvu_spec, +tvu_spec, color="#CBE8D0", alpha=0.80, zorder=1, label=f"IHO S-44 Special Order ($\\pm {tvu_spec:.2f}\\,\\mathrm{{m}}$)")
    ax2.axhline(+tvu_1a, color="#2E7D32", linestyle="-.", linewidth=1.1, zorder=2)
    ax2.axhline(-tvu_1a, color="#2E7D32", linestyle="-.", linewidth=1.1, zorder=2)
    ax2.axhline(+tvu_spec, color="#1B5E20", linestyle="--", linewidth=1.1, zorder=2)
    ax2.axhline(-tvu_spec, color="#1B5E20", linestyle="--", linewidth=1.1, zorder=2)
    ax2.axhline(+tvu_excl, color="#004D40", linestyle=":", linewidth=1.0, zorder=2, label=f"IHO S-44 Exclusive ($\\pm {tvu_excl:.2f}\\,\\mathrm{{m}}$)")
    ax2.axhline(-tvu_excl, color="#004D40", linestyle=":", linewidth=1.0, zorder=2)
    ax2.axhline(0.0, color="#111111", linestyle=":", linewidth=1.0, zorder=2)

    for bias, _, color, ls in biases:
        if bias == 0.0:
            continue
        res = results[bias]
        lw = 2.1 if abs(bias) == 6.0 else 1.7
        short_lbl = rf"$\Delta c_{{\mathrm{{surf}}}} = {bias:+.0f}\,\mathrm{{m\,s^{{-1}}}}$"
        ax2.plot(angles, res["depth_error_m"], color=color, linestyle=ls, linewidth=lw, zorder=4, label=short_lbl)

    ax2.set_xlim(-66.0, 66.0)
    ax2.set_ylim(-1.05, 1.38)
    ax2.set_xticks([-60, -45, -30, -15, 0, 15, 30, 45, 60])
    ax2.set_xlabel(r"Nominal Swath Angle from Nadir $\theta$ ($^{\circ}$)")
    ax2.set_ylabel(r"Vertical Depth Error $\Delta z = z_{\mathrm{est}} - z_{\mathrm{true}}$ ($\mathrm{m}$)")
    ax2.set_title(r"(b) Depth Error vs. IHO S-44 (6th Ed.) TVU Bounds ($z = 50\,\mathrm{m}$)", fontweight="bold", pad=10)
    ax2.grid(True, linestyle=":", alpha=0.45, zorder=1)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.9)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_file, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return out_file


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    fig_path = generate_figure(repo_root / "figures" / "fig06_mbes_refraction_smile_frown.png")
    print(f"Wrote figure: {fig_path}")

    # Quantitative verification summary
    ssp_z, ssp_c = default_continental_shelf_ssp()
    z_true = 50.0
    angles = np.linspace(-65.0, 65.0, 131)
    for b in (-6.0, -3.0, 0.0, +3.0, +6.0):
        res = trace_mbes_swath(angles, z_true, ssp_z, ssp_c, c_surface_bias=b)
        print(
            f"c_surface_bias={b:+4.1f} m/s | nadir err={res['depth_error_m'][65]:+.5f} m | "
            f"65 deg err={res['depth_error_m'][-1]:+.4f} m | y_est(65)={res['y_est_m'][-1]:.2f} m"
        )
    for order in ("Exclusive", "Special", "Order 1a", "Order 1b", "Order 2"):
        print(f"IHO S-44 {order:9s} TVU_max(50 m) = {iho_s44_tvu_max(50.0, order):.4f} m")

    # Patch test roll bias round-trip verification
    y_test = np.linspace(5.0, 80.0, 30)
    phi_true_deg = 0.42
    z_seabed = 50.0 + 0.03 * y_test  # gently sloping seafloor
    z_stbd = z_seabed + y_test * np.tan(np.deg2rad(phi_true_deg))
    z_port = z_seabed - y_test * np.tan(np.deg2rad(phi_true_deg))
    phi_est = patch_test_roll_bias(z_port, z_stbd, y_test)
    print(f"Patch test roll recovery: true={phi_true_deg:.4f} deg, est={phi_est:.4f} deg")
