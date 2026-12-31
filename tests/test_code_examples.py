"""Offline verification suite for Underwater Acoustics tooling, data, and code examples."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from append_ledger import load_ledger  # noqa: E402
from fetch_gcmd_kms import parse_kms_csv  # noqa: E402
from merge_bib import parse_bib_entries  # noqa: E402
from validate_book import check_latex_glyph_safety  # noqa: E402


def test_ledger_valid_jsonl() -> None:
    entries = load_ledger(ROOT / "LEDGER.md")
    assert len(entries) >= 4
    assert entries[0]["type"] == "user_prompt"
    assert [e["seq"] for e in entries] == list(range(1, len(entries) + 1))


def test_gcmd_index_snapshot_present() -> None:
    index_path = ROOT / "data" / "gcmd" / "index.json"
    assert index_path.exists(), "Run scripts/fetch_gcmd_kms.py to build data/gcmd/index.json"
    data = json.loads(index_path.read_text(encoding="utf-8"))
    schemes = data["schemes"]
    assert "sciencekeywords" in schemes
    assert "instruments" in schemes
    assert "platforms" in schemes
    assert sum(len(v) for v in schemes.values()) > 10000
    assert data["viewer_base"] == "https://gkv-keyword.earthdatacloud.nasa.gov/scheme"


def test_fetch_gcmd_kms_csv_parser() -> None:
    sample_csv = (
        '"Keyword Version: 25.5","Revision: 2026-12-22T14:40:38.794Z"\n'
        "Category,Topic,UUID\n"
        "EARTH SCIENCE,OCEANS,0517ae1f-7617-4f3b-80cb-649178032825\n"
    )
    meta, fieldnames, rows = parse_kms_csv(sample_csv)
    assert meta["Keyword Version"] == "25.5"
    assert fieldnames == ["Category", "Topic", "UUID"]
    assert len(rows) == 1
    assert rows[0]["UUID"] == "0517ae1f-7617-4f3b-80cb-649178032825"
    assert rows[0]["Topic"] == "OCEANS"


def test_merge_bib_parser() -> None:
    sample = (
        "% Comment line\n"
        "@book{urick1983,\n"
        "  author = {Urick, Robert J.},\n"
        "  title = {Principles of Underwater Sound},\n"
        "  year = {1983}\n"
        "}\n"
    )
    entries = parse_bib_entries(sample, Path("sample.bib"))
    assert len(entries) == 1
    assert entries[0][0] == "urick1983"


def test_latex_glyph_safety_lint() -> None:
    bad_mu = check_latex_glyph_safety(Path("x.qmd"), r"Pressure is $1\,\mathrm{\mu Pa}$.")
    assert len(bad_mu) == 1
    bad_unicode = check_latex_glyph_safety(Path("x.qmd"), "Sound speed uses ρ and c.")
    assert len(bad_unicode) == 1
    good = check_latex_glyph_safety(
        Path("x.qmd"),
        "Pressure is $1\\,\\mu\\mathrm{Pa}$ and density is $\\rho$.\n```\nρ = 1025 # ok in code\n```\n",
    )
    assert good == []


def test_ch01_wave_and_boundaries(tmp_path: Path) -> None:
    import numpy as np
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import ch01_wave_and_boundaries as ch01  # noqa: E402

    assert ch01.acoustic_impedance(1025.0, 1500.0) == pytest.approx(1537500.0)
    with pytest.raises(ValueError):
        ch01.acoustic_impedance(-1.0, 1500.0)

    assert ch01.pressure_to_spl_db(1.0) == pytest.approx(120.0)
    assert ch01.pressure_to_spl_db(1e-6) == pytest.approx(0.0)

    offsets = ch01.air_water_spl_offset()
    assert offsets["pressure_ref_db"] == pytest.approx(26.0206, abs=1e-3)
    assert offsets["impedance_db"] == pytest.approx(35.6874, abs=1e-3)
    assert offsets["equal_intensity_total_db"] == pytest.approx(61.7080, abs=1e-3)

    # Normal incidence water-air pressure-release surface
    r_surf = ch01.rayleigh_reflection_coeff(0.0, 1025.0, 1500.0, 1.21, 343.0)
    assert np.real(r_surf) == pytest.approx(-1.0, abs=1e-3)

    # Fast sand bottom total internal reflection beyond critical angle
    tc = ch01.critical_angle_rad(1500.0, 1750.0)
    thetas = np.linspace(tc + 0.01, np.pi / 2 - 0.01, 20)
    r_sand = ch01.rayleigh_reflection_coeff(thetas, 1025.0, 1500.0, 1950.0, 1750.0)
    assert np.allclose(np.abs(r_sand), 1.0, atol=1e-12)
    assert np.all(np.angle(r_sand) <= 0.0)

    # Slow silty clay intromission angle
    tint = ch01.intromission_angle_rad(1025.0, 1500.0, 1380.0, 1455.0)
    r_int = ch01.rayleigh_reflection_coeff(tint, 1025.0, 1500.0, 1380.0, 1455.0)
    assert abs(r_int) < 1e-12

    # Spherical wave impedance asymptotics
    z_far = ch01.spherical_wave_impedance(1025.0, 1500.0, 1000.0, 100.0)
    assert np.real(z_far) == pytest.approx(1025.0 * 1500.0, rel=1e-3)
    z_near = ch01.spherical_wave_impedance(1025.0, 1500.0, 100.0, 0.2)
    assert np.imag(z_near) < 0.0

    # Westervelt shock distance scaling
    p0 = np.sqrt(2.0) * 1e-6 * 10.0 ** (230.0 / 20.0)
    xs1 = ch01.westervelt_shock_distance(100e3, p0)
    xs2 = ch01.westervelt_shock_distance(200e3, p0)
    assert xs2 == pytest.approx(0.5 * xs1, rel=1e-9)
    assert xs1 == pytest.approx(3.42, abs=0.1)

    out_png = tmp_path / "fig01.png"
    ch01.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 20000


def test_ch02_sound_speed_equations(tmp_path: Path) -> None:
    import numpy as np
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import ch02_sound_speed_equations as ch02  # noqa: E402

    # Published UNESCO (1983) / Chen & Millero (1977) IPTS-68 check value
    assert ch02.c_chen_millero(40.0, 40.0, 1000.0) == pytest.approx(1731.995, abs=1e-3)
    # Published Mackenzie (1981) check value
    assert ch02.c_mackenzie(25.0, 35.0, 1000.0) == pytest.approx(1550.744, abs=1e-3)

    # Surface consistency across all 5 empirical equations
    for val in (
        ch02.c_delgrosso(0.0, 35.0, 0.0),
        ch02.c_chen_millero(0.0, 35.0, 0.0),
        ch02.c_mackenzie(0.0, 35.0, 0.0),
        ch02.c_leroy2008(0.0, 35.0, 0.0, 45.0),
        ch02.c_medwin(0.0, 35.0, 0.0),
    ):
        assert abs(val - 1449.1) < 0.25

    # Deep-ocean UNESCO vs Del Grosso positive bias (Dushaw et al. 1993)
    p_dbar = ch02.depth_to_pressure_dbar(4000.0, 45.0)
    c_cm = ch02.c_chen_millero(1.5, 34.7, p_dbar / 10.0)
    c_dg = ch02.c_delgrosso(1.5, 34.7, p_dbar / 10.0 * 1.0197162)
    c_lr = ch02.c_leroy2008(1.5, 34.7, 4000.0, 45.0)
    assert 0.5 < (c_cm - c_dg) < 0.8
    assert abs(c_lr - c_dg) < 0.2

    # Monotonicity in T, S, depth
    assert np.all(np.diff(ch02.c_mackenzie(np.linspace(0, 30, 10), 35.0, 0.0)) > 0)
    assert np.all(np.diff(ch02.c_mackenzie(10.0, np.linspace(25, 40, 10), 0.0)) > 0)
    assert np.all(np.diff(ch02.c_mackenzie(4.0, 35.0, np.linspace(0, 5000, 10))) > 0)

    # Munk canonical minimum at z_a = 1300 m
    z_grid = np.linspace(0.0, 5000.0, 5001)
    c_munk = ch02.munk_profile(z_grid, z_a=1300.0, c_a=1500.0)
    assert z_grid[int(np.argmin(c_munk))] == pytest.approx(1300.0)
    assert float(np.min(c_munk)) == pytest.approx(1500.0)

    # Wood's equation bubbly fluid drop
    assert ch02.wood_bubbly_sound_speed(0.0, c_w=1500.0) == pytest.approx(1500.0)
    assert 900.0 < ch02.wood_bubbly_sound_speed(1e-4) < 960.0
    assert ch02.wood_bubbly_sound_speed(1e-2) < 150.0
    with pytest.raises(ValueError):
        ch02.wood_bubbly_sound_speed(-1e-4)

    out_png = tmp_path / "fig02.png"
    ch02.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 20000


def test_ch03_propagation_absorption_wenz() -> None:
    import numpy as np
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import ch03_propagation_absorption_wenz as ch03  # noqa: E402

    freqs = np.array([0.05, 0.1, 1.0, 10.0, 100.0, 500.0])
    a_fg = ch03.alpha_francois_garrison(freqs, T=10.0, S=35.0, D_km=0.0, pH=8.1)
    a_am = ch03.alpha_ainslie_mccolm(freqs, T=10.0, S=35.0, D_km=0.0, pH=8.1)
    assert np.all(a_fg > 0.0)
    assert np.all(np.diff(a_fg) > 0.0)
    mask = (freqs >= 0.1) & (freqs <= 100.0)
    assert np.all(np.abs(a_am[mask] - a_fg[mask]) / a_fg[mask] < 0.12)

    # Acidification effect: delta pH = -0.3 suppresses 0.1-1 kHz, leaves 100 kHz nearly unchanged
    a_acid = ch03.alpha_francois_garrison(np.array([0.5, 100.0]), T=10.0, S=35.0, D_km=0.0, pH=7.8)
    a_base = ch03.alpha_francois_garrison(np.array([0.5, 100.0]), T=10.0, S=35.0, D_km=0.0, pH=8.1)
    frac_drop_low = 1.0 - a_acid[0] / a_base[0]
    assert 0.30 < frac_drop_low < 0.45
    assert abs(a_acid[1] - a_base[1]) / a_base[1] < 0.005

    # Pressure reduces MgSO4 absorption at 10 kHz
    assert ch03.alpha_francois_garrison(10.0, T=10.0, S=35.0, D_km=4.0, pH=8.1) < ch03.alpha_francois_garrison(10.0, T=10.0, S=35.0, D_km=0.0, pH=8.1)

    # Wenz ambient noise invariants
    assert ch03.wenz_ambient_noise_db(50.0, wind_ms=5.0, shipping_level=1.0) - ch03.wenz_ambient_noise_db(50.0, wind_ms=5.0, shipping_level=0.0) > 15.0
    assert ch03.wenz_ambient_noise_db(3000.0, wind_ms=18.0, shipping_level=0.2) > ch03.wenz_ambient_noise_db(3000.0, wind_ms=1.0, shipping_level=0.2)
    assert abs(ch03.wenz_ambient_noise_db(100000.0, wind_ms=0.0, shipping_level=0.0) - 25.0) < 2.0
    with pytest.raises(ValueError):
        ch03.wenz_ambient_noise_db(-10.0)

    # SOFAR RK4 ray tracing invariants
    rays = ch03.trace_sofar_rays([0.0, -13.5, 13.5, -14.6, 14.6, 16.0], z_src=1300.0, max_range_km=150.0)
    by_ang = {r["angle_deg"]: r for r in rays}
    assert np.max(np.abs(np.asarray(by_ang[0.0]["z_m"]) - 1300.0)) < 1e-6
    assert by_ang[0.0]["path_class"] == "RR"
    assert by_ang[13.5]["path_class"] == "RR"
    assert by_ang[-13.5]["path_class"] == "RR"
    assert by_ang[14.6]["path_class"] == "RSR"
    assert by_ang[16.0]["path_class"] == "SRBR"
    assert all(r["snell_max_err"] < 5e-4 for r in rays)

    # Figures already generated by script exist and are non-empty
    assert (ROOT / "figures" / "fig03_absorption_and_wenz_curves.png").stat().st_size > 50000
    assert (ROOT / "figures" / "fig03_sofar_ray_tracing.png").stat().st_size > 50000


def test_ch04_transducer_bvd_and_reciprocity(tmp_path: Path) -> None:
    import numpy as np
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import ch04_transducer_bvd_and_reciprocity as ch04  # noqa: E402

    C0, Rm, Lm, Cm = 8e-9, 210.0, 0.010051704726422398, 2.8e-9
    res = ch04.bvd_resonance_frequencies(C0, Lm, Cm)
    assert res["f_s_hz"] == pytest.approx(30000.0, rel=1e-4)
    assert res["f_p_hz"] == pytest.approx(res["f_s_hz"] * np.sqrt(1.0 + Cm / C0), rel=1e-6)
    assert res["k_eff"] ** 2 == pytest.approx(Cm / (C0 + Cm), rel=1e-6)

    freqs = np.array([25000.0, res["f_s_hz"], 32000.0, res["f_p_hz"], 40000.0])
    Y, Z = ch04.bvd_admittance_impedance(freqs, C0, Rm, Lm, Cm)
    assert np.allclose(Y * Z, 1.0 + 0.0j, atol=1e-12)
    assert np.real(Y[1]) == pytest.approx(1.0 / Rm, rel=1e-6)
    assert np.imag(Y[1]) == pytest.approx(2.0 * np.pi * res["f_s_hz"] * C0, rel=1e-6)
    assert np.angle(Z[2]) > 0.0  # inductive band between fs and fp

    # Spherical reciprocity parameter & exact 3-transducer recovery
    j1 = ch04.reciprocity_parameter_spherical(10000.0, 1.0, 1025.0)
    assert j1 == pytest.approx(2.0 * 1.0 / (1025.0 * 10000.0), rel=1e-12)
    m_c_true = 1e-4
    m_b_true = 5e-5
    s_ia_true = 0.05
    s_ib_true = m_b_true / j1
    i_a, i_b = 1.2, 0.8
    out = ch04.three_transducer_ffvs(
        v_ab=s_ia_true * i_a * m_b_true,
        v_ac=s_ia_true * i_a * m_c_true,
        v_bc=s_ib_true * i_b * m_c_true,
        i_a=i_a,
        i_b=i_b,
        freq_hz=10000.0,
        d_m=1.0,
        rho=1025.0,
    )
    assert out["M_c_v_per_pa"] == pytest.approx(m_c_true, rel=1e-9)
    assert out["M_c_db_re_1v_per_upa"] == pytest.approx(-200.0, abs=1e-6)

    # Cavitation threshold invariants
    i_surf_cw = ch04.cavitation_threshold_intensity(0.0, 0.01, pulse_ms=1e6)
    assert 0.30 < i_surf_cw < 0.38
    assert ch04.cavitation_threshold_intensity(50.0, 20.0) > ch04.cavitation_threshold_intensity(0.0, 20.0)
    assert ch04.cavitation_threshold_intensity(0.0, 100.0) > ch04.cavitation_threshold_intensity(0.0, 10.0)
    assert ch04.cavitation_threshold_intensity(0.0, 30.0, pulse_ms=0.5) > ch04.cavitation_threshold_intensity(0.0, 30.0, pulse_ms=10.0)
    with pytest.raises(ValueError):
        ch04.cavitation_threshold_intensity(-5.0, 20.0)

    out_png = tmp_path / "fig04.png"
    ch04.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 20000


def test_ch05_sonar_equation_and_beamforming(tmp_path: Path) -> None:
    import numpy as np
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import ch05_sonar_equation_and_beamforming as ch05  # noqa: E402

    assert ch05.passive_sonar_excess(140.0, 75.0, 70.0, 18.0, 5.0) == pytest.approx(8.0)
    assert ch05.active_sonar_excess(225.0, 80.0, 10.0, 60.0, 20.0, 10.0) == pytest.approx(25.0)

    pfa = 1e-4
    assert ch05.roc_gaussian_shift(0.0, pfa) == pytest.approx(pfa, rel=1e-6)
    pds = [ch05.roc_gaussian_shift(d, pfa) for d in (2.0, 5.0, 10.0, 20.0)]
    assert pds[0] < pds[1] < pds[2] < pds[3]
    assert pds[3] == pytest.approx(0.7743, abs=1e-3)

    assert ch05.albersheim_snr_db(0.5, 1e-4, 1) == pytest.approx(9.40, abs=0.05)
    assert ch05.albersheim_snr_db(0.9, 1e-6, 1) == pytest.approx(13.12, abs=0.1)
    assert ch05.albersheim_snr_db(0.9, 1e-6, 10) < ch05.albersheim_snr_db(0.9, 1e-6, 1) - 7.0

    sv = ch05.ula_steering_vector(16, 0.5, 0.0)
    assert np.allclose(sv, np.ones(16))
    assert np.vdot(sv, sv).real == pytest.approx(16.0)

    # MVDR resolves closely spaced sources (-2.5 and +2.5 deg) while suppressing +35 deg interferer
    a1 = ch05.ula_steering_vector(16, 0.5, np.deg2rad(-2.5))
    a2 = ch05.ula_steering_vector(16, 0.5, np.deg2rad(2.5))
    ai = ch05.ula_steering_vector(16, 0.5, np.deg2rad(35.0))
    R = 10.0 ** 0.6 * (np.outer(a1, a1.conj()) + np.outer(a2, a2.conj())) + 100.0 * np.outer(ai, ai.conj()) + np.eye(16)
    angles = np.linspace(-60.0, 60.0, 1201)
    bf = ch05.beamform_cbf_mvdr_music(R, 16, 0.5, angles, n_sources=3)
    i_m = int(np.argmin(np.abs(angles + 2.5)))
    i_0 = int(np.argmin(np.abs(angles - 0.0)))
    i_p = int(np.argmin(np.abs(angles - 2.5)))
    assert bf["mvdr_db"][i_m] > bf["mvdr_db"][i_0] + 2.0
    assert bf["mvdr_db"][i_p] > bf["mvdr_db"][i_0] + 2.0

    # Grating lobe at d=1.0 lambda, absent at d=0.5 lambda
    bp_half = ch05.ula_beampattern_db(16, 0.5, 25.0, angles)
    bp_full = ch05.ula_beampattern_db(16, 1.0, 25.0, angles)
    i_gl = int(np.argmin(np.abs(angles - np.rad2deg(np.arcsin(np.sin(np.deg2rad(25.0)) - 1.0)))))
    assert bp_full[i_gl] > -0.2
    assert np.max(bp_half[angles < -10.0]) < -12.0

    paths = ch05.generate_figures(tmp_path)
    assert len(paths) == 2 and all(p.exists() and p.stat().st_size > 20000 for p in paths)


def test_ch06_mbes_raytracing_and_patchtest(tmp_path: Path) -> None:
    import numpy as np
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import ch06_mbes_raytracing_and_patchtest as ch06  # noqa: E402

    ssp_z, ssp_c = ch06.default_continental_shelf_ssp()
    angles = np.array([-65.0, -45.0, 0.0, 45.0, 65.0])

    r0 = ch06.trace_mbes_swath(angles, 50.0, ssp_z, ssp_c, c_surface_bias=0.0)
    assert np.all(np.abs(r0["depth_error_m"]) < 1e-8)
    assert np.all(np.abs(r0["across_error_m"]) < 1e-8)

    r_smile = ch06.trace_mbes_swath(angles, 50.0, ssp_z, ssp_c, c_surface_bias=-5.0)
    r_frown = ch06.trace_mbes_swath(angles, 50.0, ssp_z, ssp_c, c_surface_bias=+5.0)
    assert abs(r_smile["depth_error_m"][2]) < 1e-8
    assert r_smile["depth_error_m"][0] < -0.2 and r_smile["depth_error_m"][4] < -0.2
    assert r_frown["depth_error_m"][0] > +0.2 and r_frown["depth_error_m"][4] > +0.2
    assert r_smile["depth_error_m"][0] == pytest.approx(r_smile["depth_error_m"][4], rel=1e-9)

    assert ch06.iho_s44_tvu_max(50.0, "Exclusive") == pytest.approx(0.4039, abs=1e-3)
    assert ch06.iho_s44_tvu_max(50.0, "Special") == pytest.approx(0.4507, abs=1e-3)
    assert ch06.iho_s44_tvu_max(50.0, "1a") == pytest.approx(0.8201, abs=1e-3)
    assert ch06.iho_s44_tvu_max(50.0, "2") == pytest.approx(1.5240, abs=1e-3)
    with pytest.raises(ValueError):
        ch06.iho_s44_tvu_max(50.0, "UnknownOrder")

    y = np.linspace(-80.0, 80.0, 41)
    z_true = 40.0 + 0.05 * y
    phi_deg = 1.25
    bias = ch06.patch_test_roll_bias(
        z_true - y * np.tan(np.deg2rad(phi_deg)),
        z_true + y * np.tan(np.deg2rad(phi_deg)),
        y,
    )
    assert bias == pytest.approx(phi_deg, abs=1e-7)

    out_png = tmp_path / "fig06.png"
    ch06.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 20000


def test_ch07_sidescan_and_sas_geometry(tmp_path: Path) -> None:
    import numpy as np
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import ch07_sidescan_and_sas_geometry as ch07  # noqa: E402

    assert np.isnan(ch07.slant_to_ground_range(10.0, 15.0))
    assert ch07.slant_to_ground_range(15.0, 15.0) == pytest.approx(0.0)
    assert ch07.slant_to_ground_range(25.0, 15.0) == pytest.approx(20.0)
    with pytest.raises(ValueError):
        ch07.slant_to_ground_range(20.0, -1.0)

    h, rg, ht = 15.0, 55.0, 3.5
    rg_end = rg * h / (h - ht)
    rs_top = np.hypot(rg, h - ht)
    rs_end = np.hypot(rg_end, h)
    assert ch07.shadow_target_height(h, rs_end, rs_end - rs_top) == pytest.approx(ht, rel=1e-12)

    r1 = ch07.sidescan_resolution(100.0, 15.0, 0.4, 40e3, c=1500.0)
    r2 = ch07.sidescan_resolution(200.0, 15.0, 0.4, 40e3, c=1500.0)
    assert r2["along_track_m"] == pytest.approx(2.0 * r1["along_track_m"], rel=1e-12)
    assert r2["across_track_m"] < r1["across_track_m"]
    assert np.isinf(ch07.sidescan_resolution(15.0, 15.0, 0.4, 40e3)["across_track_m"])

    assert ch07.sas_along_track_res(0.06) == pytest.approx(0.03)
    assert ch07.sas_max_speed(1.20, 200.0, c=1500.0) == pytest.approx(2.25)
    assert ch07.sas_max_speed(1.20, 200.0, c=1500.0, dpca_overlap_frac=0.15) == pytest.approx(1.9125)
    for rmax in (100.0, 200.0, 350.0):
        assert 2.0 * rmax * ch07.sas_max_speed(1.20, rmax) == pytest.approx(
            ch07.sas_area_coverage_rate(1.20, two_sided=True), rel=1e-12
        )

    out_png = tmp_path / "fig07.png"
    ch07.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 20000


def test_ch08_ek60_sv_and_adcp_janus(tmp_path: Path) -> None:
    import numpy as np
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import ch08_ek60_sv_and_adcp_janus as ch08  # noqa: E402

    sv1 = ch08.ek60_sv_db(-75.0, 100.0, 0.0098, 2000.0, 26.5, 38000.0, 1490.0, 1.024e-3, -20.6, -0.6)
    assert sv1 == pytest.approx(-45.96, abs=0.05)
    sv_2r = ch08.ek60_sv_db(-75.0, 200.0, 0.0, 2000.0, 26.5, 38000.0, 1490.0, 1.024e-3, -20.6, -0.6)
    sv_1r = ch08.ek60_sv_db(-75.0, 100.0, 0.0, 2000.0, 26.5, 38000.0, 1490.0, 1.024e-3, -20.6, -0.6)
    assert (sv_2r - sv_1r) == pytest.approx(20.0 * np.log10(2.0), abs=1e-6)

    assert ch08.ek60_beam_comp_db(0.0, 0.0) == pytest.approx(0.0)
    assert ch08.ek60_beam_comp_db(3.5, 0.0, 7.0, 7.0) == pytest.approx(6.0206, abs=1e-3)
    assert ch08.nasc_from_sa(1.0) == pytest.approx(4.0 * np.pi * (1852.0 ** 2), rel=1e-9)

    # Exact Faran (1951) WC-Co 38.1 mm calibration sphere
    assert ch08.wc_sphere_ts_model_demo(38.0) == pytest.approx(-42.39, abs=0.15)
    assert ch08.wc_sphere_ts_model_demo(120.0) == pytest.approx(-39.48, abs=0.15)

    # DWBA krill vs swimbladder fish multifrequency differencing
    assert (ch08.krill_dwba_ts_model(120.0) - ch08.krill_dwba_ts_model(38.0)) > 8.0
    assert abs(ch08.fish_swimbladder_ts_model(120.0) - ch08.fish_swimbladder_ts_model(38.0)) < 1.5

    # ADCP 4-beam Janus transform exact inverse & variance propagation
    for ang in (20.0, 25.0, 30.0):
        T = ch08.adcp_janus_matrix(ang)
        assert np.allclose(T @ np.linalg.inv(T), np.eye(4), atol=1e-13)
        th = np.deg2rad(ang)
        var_diag = np.diag(T @ T.T)
        assert var_diag[0] == pytest.approx(1.0 / (2.0 * np.sin(th) ** 2), rel=1e-9)
        assert var_diag[2] == pytest.approx(1.0 / (4.0 * np.cos(th) ** 2), rel=1e-9)
    uvwe = ch08.adcp_janus_transform([0.2, -0.2, 0.0, 0.0], 20.0)
    assert uvwe[3] == pytest.approx(0.0, abs=1e-12)

    assert ch08.adcp_sidelobe_blank_depth(100.0, 20.0) == pytest.approx(6.0307, abs=1e-3)
    assert ch08.adcp_sidelobe_blank_depth(100.0, 30.0) == pytest.approx(13.3975, abs=1e-3)

    out_png = tmp_path / "fig08.png"
    ch08.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 20000


def test_ch09_usbl_lbl_and_acomms(tmp_path: Path) -> None:
    import numpy as np
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import ch09_usbl_lbl_and_acomms as ch09  # noqa: E402

    beacons = np.array([[-500, -500, 1000], [500, -500, 1000], [500, 500, 1000], [-500, 500, 1000]], dtype=float)
    p_true = np.array([150.0, -100.0, 800.0])
    ranges = np.linalg.norm(p_true - beacons, axis=1)
    sol = ch09.lbl_trilaterate_nlls(beacons, ranges, np.array([0.0, 0.0, 700.0]))
    assert sol["converged"] and np.linalg.norm(sol["position_xyz"] - p_true) < 1e-9

    d_in = ch09.lbl_gdop(beacons, np.array([0.0, 0.0, 800.0]))
    d_out = ch09.lbl_gdop(beacons, np.array([1200.0, 0.0, 800.0]))
    assert d_in["hdop"] == pytest.approx(1.0392, abs=1e-3)
    assert d_out["gdop"] > 3.0 * d_in["gdop"]
    d_owtt = ch09.lbl_gdop(beacons, np.array([0.0, 0.0, 800.0]), include_clock_bias=True)
    assert d_owtt["gdop"] > d_in["gdop"] and d_owtt["tdop"] > 0.0

    assert ch09.usbl_position_error_m(0.0, 0.5, 0.05) == pytest.approx(0.05)
    assert ch09.usbl_position_error_m(3000.0, 0.10, 0.05) == pytest.approx(5.236, abs=1e-2)
    assert ch09.usbl_position_error_m(3000.0, 0.50, 0.05) > 4.5 * ch09.usbl_position_error_m(3000.0, 0.10, 0.05)

    m = ch09.acomms_channel_metrics(3.0, 20.0, 2.0, 11520.0)
    assert m["propagation_delay_s"] == pytest.approx(2.0)
    assert m["doppler_shift_hz"] == pytest.approx(15.36, rel=1e-6)
    assert m["doppler_ratio_acoustic_to_rf"] == pytest.approx(199861.6, rel=1e-4)
    assert m["coherence_bandwidth_hz"] == pytest.approx(1.0 / (2.0 * np.pi * 0.02), rel=1e-6)
    assert 0.025 < m["coherence_time_s"] < 0.030

    assert ch09.janus_packet_duration_s(176, 0.00625) == pytest.approx(1.100)
    assert ch09.janus_packet_duration_s(176, 0.00625, include_wakeup=True) == pytest.approx(1.51875)

    out_png = tmp_path / "fig09.png"
    ch09.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 20000


def test_ch10_chirp_matched_filter_and_parametric(tmp_path: Path) -> None:
    import numpy as np
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import ch10_chirp_matched_filter_and_parametric as ch10  # noqa: E402

    z_w = ch10.acoustic_impedance(1025.0, 1500.0)
    z_m = ch10.acoustic_impedance(1450.0, 1520.0)
    r01 = ch10.reflection_coefficient(z_w, z_m)
    assert r01 == pytest.approx((z_m - z_w) / (z_m + z_w), rel=1e-12)
    assert ch10.reflection_coefficient(z_m, z_w) == pytest.approx(-r01, rel=1e-12)
    assert ch10.fresnel_zone_radius(100.0, 3500.0) == pytest.approx(4.630, abs=1e-2)

    r_rect = ch10.lfm_chirp_matched_filter(2000.0, 16000.0, 0.020, fs_hz=200_000.0, window="rect")
    r_hann = ch10.lfm_chirp_matched_filter(2000.0, 16000.0, 0.020, fs_hz=200_000.0, window="hann")
    r_blk = ch10.lfm_chirp_matched_filter(2000.0, 16000.0, 0.020, fs_hz=200_000.0, window="blackman")
    assert r_hann["bt_product"] == pytest.approx(280.0)
    assert r_hann["snr_gain_db"] == pytest.approx(10.0 * np.log10(280.0), rel=1e-9)
    assert -14.0 < r_rect["peak_sidelobe_db"] < -12.5
    assert r_hann["peak_sidelobe_db"] < -40.0
    assert r_blk["peak_sidelobe_db"] < r_hann["peak_sidelobe_db"]
    assert r_rect["vertical_res_3db_m"] < r_hann["vertical_res_3db_m"] < r_blk["vertical_res_3db_m"]

    tb_1m = ch10.rayleigh_willis_bubble_period(100.0, 1.0)
    tb_10m = ch10.rayleigh_willis_bubble_period(100.0, 10.0)
    assert tb_1m == pytest.approx(0.01050, abs=1e-4)
    assert tb_10m < tb_1m and tb_10m == pytest.approx(0.00640, abs=1e-4)

    alpha_p = ch10._francois_garrison_alpha_np_per_m(100_000.0, 10.0, 35.0, 50.0)
    bw_param = ch10.westervelt_parametric_beamwidth_deg(5000.0, alpha_p)
    assert bw_param == pytest.approx(3.11, abs=0.1)
    assert ch10.linear_piston_beamwidth_deg(5000.0, 0.30) > 15.0 * bw_param
    assert ch10.linear_piston_beamwidth_deg(5000.0, 3.00) > bw_param
    d_w = ch10.westervelt_parametric_directivity(np.linspace(0.0, 60.0, 61), 5000.0, alpha_p)
    assert np.all(np.diff(d_w) <= 0.0)

    out_png = tmp_path / "fig10.png"
    ch10.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 20000


def test_ch11_mcs_nmo_stack_migration(tmp_path: Path) -> None:
    import numpy as np
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import ch11_mcs_nmo_stack_migration as ch11  # noqa: E402

    p_fire = 2000.0 * ch11.PSI_TO_PA
    v250 = 250.0 * ch11.CUIN_TO_M3
    tb_250 = ch11.rayleigh_willis_period(p_fire, v250, 6.0)
    assert tb_250 == pytest.approx(0.1061, abs=0.001)
    assert ch11.rayleigh_willis_period(p_fire, 8.0 * v250, 6.0) == pytest.approx(2.0 * tb_250, rel=1e-9)
    assert ch11.rayleigh_willis_period(p_fire, v250, 15.0) < tb_250

    assert ch11.ghost_notch_frequencies(6.0, c_water=1500.0)[0] == pytest.approx(125.0)
    assert ch11.ghost_amplitude_response(125.0, 6.0, c_water=1500.0) == pytest.approx(0.0, abs=1e-12)
    assert ch11.cmp_fold(468, 12.5, 25.0) == pytest.approx(117.0)
    v_int = np.array([1500.0, 2100.0, 3200.0])
    dt_twt = np.array([0.80, 0.5238, 0.4688])
    t0, v_rms = ch11.rms_velocity_from_intervals(v_int, dt_twt)
    for k in range(1, len(v_int)):
        assert ch11.dix_interval_velocity(t0[k - 1], v_rms[k - 1], t0[k], v_rms[k]) == pytest.approx(
            v_int[k], rel=1e-9
        )

    diag = ch11.run_diagnostics()
    assert np.allclose(diag["v_int_dix"], diag["syn"]["v_int_true"], rtol=0.01)
    assert diag["snr_gain_ratio"] > 0.85 * np.sqrt(diag["fold_r3"])
    assert diag["e_mig_frac"] > 0.90 and diag["e_unmig_frac"] < 0.35

    avo = ch11.shuey_avo_reflectivity(
        np.array([0.0, 30.0]), vp1=2600.0, vs1=1150.0, rho1=2300.0, vp2=2150.0, vs2=1300.0, rho2=2050.0
    )
    assert avo["intercept_A"] < 0.0 and avo["gradient_B"] < 0.0
    assert abs(avo["r_pp_3term"][1]) > abs(avo["r_pp_3term"][0])

    out_png = tmp_path / "fig11.png"
    ch11.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 50000


def test_ch12_obs_compliance_and_clock_drift(tmp_path: Path) -> None:
    import math
    import numpy as np

    sys.path.insert(0, str(ROOT / "code"))
    import ch12_obs_compliance_and_clock_drift as ch12  # noqa: E402

    freqs = np.array([0.005, 0.01, 0.02, 0.05, 0.15])
    depth_m = 4000.0
    k = ch12.solve_gravity_wave_wavenumber(freqs, depth_m)
    omega = 2.0 * np.pi * freqs
    rel_err = np.max(np.abs(ch12.G_STD * k * np.tanh(k * depth_m) - omega**2) / omega**2)
    assert rel_err < 1e-12
    fc_4000 = ch12.compliance_cutoff_frequency(depth_m)
    assert abs(fc_4000 - math.sqrt(ch12.G_STD / (2.0 * math.pi * depth_m))) < 1e-12
    assert ch12.compliance_cutoff_frequency(100.0) > fc_4000
    att_fc = float(ch12.seafloor_pressure_attenuation(fc_4000, depth_m))
    assert abs(att_fc - 1.0 / math.cosh(2.0 * math.pi)) < 1e-4

    obs = ch12.simulate_obs_tilt_compliance_experiment(depth_m=4000.0, fs=1.0)
    assert obs["snr_raw_db"] < -10.0
    assert obs["snr_tilt_db"] > obs["snr_raw_db"] + 8.0
    assert obs["snr_clean_db"] > obs["snr_tilt_db"] + 10.0
    assert obs["snr_gain_db"] > 20.0
    assert obs["corr_clean"] > 0.92

    dt_hat, tau_hat = ch12.ambient_noise_clock_offset(28.5 + 0.42, -28.5 + 0.42)
    assert abs(dt_hat - 0.42) < 1e-12 and abs(tau_hat - 28.5) < 1e-12
    clk = ch12.simulate_clock_drift_diagnostics(duration_days=365.0)
    assert clk["final_csac_ms"] < 0.05 * clk["final_ocxo_ms"]
    assert clk["rms_ccf_err_ms"] < 10.0 < clk["max_linear_err_ms"]

    out_png = tmp_path / "fig12.png"
    ch12.make_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 20000


def test_ch13_earthquake_tphase_localization(tmp_path: Path) -> None:
    import numpy as np

    sys.path.insert(0, str(ROOT / "code"))
    import ch13_earthquake_tphase_localization as ch13  # noqa: E402

    theta_crit = ch13.critical_grazing_angle_deg(1.50, 6.00)
    assert abs(theta_crit - 75.5225) < 0.01
    race = ch13.travel_time_race(2000.0)
    assert 200.0 < race["t_p_s"] < race["t_s_s"] < race["t_rayleigh_s"] < race["t_tphase_s"]
    assert abs(race["t_tphase_s"] - (12.0 + 2000.0 / 1.48)) < 1e-9

    triad = ch13.make_equilateral_triad_km(2.0)
    sim = ch13.simulate_triad_tphase(triad, true_baz_deg=235.0, c_app_kms=1.48, snr_db=16.0, seed=13)
    sol = ch13.triad_xcorr_tdoa_solve(sim["waveforms"], triad, sim["fs_hz"])
    baz_err = abs((sol["baz_deg"] - 235.0 + 180.0) % 360.0 - 180.0)
    assert baz_err < 0.25
    assert abs(sol["c_app_kms"] - 1.48) < 0.01
    assert abs(sol["closure_residual_s"]) < 5e-3

    bench = ch13.build_subduction_benchmark()
    sl = bench["sol_land"]
    sc = bench["sol_combined"]
    assert np.linalg.norm(sl["epicenter_xy_km"] - bench["true_epicenter_xy_km"]) < 1e-5
    assert np.linalg.norm(sc["epicenter_xy_km"] - bench["true_epicenter_xy_km"]) < 1e-5
    assert sl["azimuthal_gap_deg"] > 240.0 and sc["azimuthal_gap_deg"] < 110.0
    assert sl["ellipse_area_95_km2"] / sc["ellipse_area_95_km2"] > 8.0

    out_png = tmp_path / "fig13.png"
    ch13.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 20000


def test_ch14_bioacoustics_spectrogram_and_detector(tmp_path: Path) -> None:
    import numpy as np

    sys.path.insert(0, str(ROOT / "code"))
    import ch14_bioacoustics_spectrogram_and_detector as ch14  # noqa: E402

    rec = ch14.synthesize_upcall_recording()
    f_s, t_s, s_n = ch14.compute_normalized_spectrogram_db(rec["signal"], fs_hz=rec["fs_hz"])
    kernel = ch14.build_upcall_kernel(f_s, float(t_s[1] - t_s[0]))
    assert abs(float(np.sum(kernel))) < 1e-10
    assert abs(float(np.linalg.norm(kernel)) - 1.0) < 1e-10

    t_det, z_det = ch14.spectrogram_correlation_score(s_n, f_s, t_s, kernel=kernel)
    for tc in rec["call_centers_s"]:
        near = np.abs(t_det - tc) <= 0.45
        assert float(np.max(z_det[near])) > 6.0

    roc = ch14.run_detector_roc_benchmark(n_pos=60, n_neg=60, seed=2013)
    assert roc["auc_mf"] > 0.94
    assert roc["auc_mf"] - roc["auc_energy"] > 0.20

    t_d, p_d = ch14.synthesize_delphinid_click()
    t_p, p_p = ch14.synthesize_nbhf_porpoise_click()
    m_d = ch14.click_spectral_metrics(t_d, p_d)
    m_p = ch14.click_spectral_metrics(t_p, p_p)
    assert 60.0 < m_d["f_peak_khz"] < 80.0 and m_d["q_3db"] < 3.0
    assert 122.0 < m_p["f_peak_khz"] < 138.0 and m_p["q_3db"] > 7.0

    sperm = ch14.synthesize_sperm_whale_multipulse(ipi_ms=5.4)
    assert abs(sperm["est_ipi_ms"] - 5.4) < 0.15
    assert 12.2 < sperm["est_length_m"] < 13.2

    el_50 = ch14.biosonar_echo_level_db(50.0, sl_db=222.0, ts_db=-35.0, alpha_db_per_km=22.0)
    el_200 = ch14.biosonar_echo_level_db(200.0, sl_db=222.0, ts_db=-35.0, alpha_db_per_km=22.0)
    assert abs(el_50 - 116.84) < 0.05
    assert abs(el_200 - 86.16) < 0.05

    out_png = tmp_path / "fig14.png"
    ch14.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 20000


def test_ch15_auditory_weighting_and_sel(tmp_path: Path) -> None:
    import numpy as np
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import ch15_auditory_weighting_and_sel as ch15  # noqa: E402

    for std, tbl in [
        ("southall2019", ch15.SOUTHALL_2019_PARAMS),
        ("noaa2024", ch15.NOAA_2024_PARAMS),
    ]:
        for grp, p in tbl.items():
            f_max, c_exact = ch15.exact_weighting_peak(
                p["a"], p["b"], p["f1_khz"], p["f2_khz"]
            )
            assert ch15.auditory_weighting_db(f_max, grp, standard=std) == pytest.approx(
                0.0, abs=0.01
            )
            assert p["C_db"] == pytest.approx(c_exact, abs=0.01)
            assert ch15.auditory_weighting_db(1e-3, grp, standard=std) < -20.0
            assert ch15.auditory_weighting_db(500.0, grp, standard=std) < -10.0

    assert ch15.auditory_weighting_db(3.0, "PW", "noaa2024") == pytest.approx(
        ch15.auditory_weighting_db(3.0, "PCW", "noaa2024")
    )
    assert ch15.auditory_weighting_db(3.0, "OW", "noaa2024") == pytest.approx(
        ch15.auditory_weighting_db(3.0, "OCW", "noaa2024")
    )
    hf_shift = ch15.auditory_weighting_db(3.0, "HF", "noaa2024") - ch15.auditory_weighting_db(
        3.0, "HF", "southall2019"
    )
    assert hf_shift == pytest.approx(12.9, abs=0.2)

    with pytest.raises(ValueError):
        ch15.auditory_weighting_db(0.0, "LF", "noaa2024")

    assert ch15.cumulative_sel_db(166.0, 200) - ch15.cumulative_sel_db(
        166.0, 100
    ) == pytest.approx(10.0 * np.log10(2.0), abs=1e-9)
    n_unmit = ch15.strikes_to_threshold(166.0, 183.0, attenuation_db=0.0)
    n_dbbc = ch15.strikes_to_threshold(166.0, 183.0, attenuation_db=15.0)
    assert n_dbbc / n_unmit == pytest.approx(10.0**1.5, rel=1e-9)

    t = np.linspace(0.0, 10.0, 50000, endpoint=False)
    assert ch15.signal_kurtosis(np.sin(2.0 * np.pi * 10.0 * t)) == pytest.approx(1.5, abs=1e-3)
    rng = np.random.default_rng(42)
    assert ch15.signal_kurtosis(rng.normal(0.0, 1.0, 200000)) == pytest.approx(3.0, abs=0.05)
    imp = rng.normal(0.0, 0.01, 50000)
    imp[1000:1010] = 5.0
    assert ch15.signal_kurtosis(imp) > 100.0

    assert ch15.listening_space_reduction_pct(0.0, 15.0, 2) == pytest.approx(0.0)
    assert ch15.listening_space_reduction_pct(10.0 * np.log10(2.0), 20.0, 2) == pytest.approx(
        50.0, abs=1e-6
    )
    assert (
        ch15.listening_space_reduction_pct(6.0, 10.0, 2)
        > ch15.listening_space_reduction_pct(6.0, 15.0, 2)
        > ch15.listening_space_reduction_pct(6.0, 20.0, 2)
    )

    freqs = np.linspace(10.0, 10000.0, 2000)
    esd = np.exp(-(((freqs - 250.0) / 100.0) ** 2)) * 1e14
    u_sel, w_sel = ch15.weighted_broadband_sel_db(freqs, esd, "VHF", "noaa2024")
    assert w_sel < u_sel - 40.0

    out_png = tmp_path / "fig15.png"
    ch15.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 20000


def test_ch16_platform_self_noise_and_window(tmp_path: Path) -> None:
    import numpy as np
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import ch16_platform_self_noise_and_window as ch16  # noqa: E402

    # Half-wavelength exact transparency & impedance-match invariance
    for name, mat in ch16.WINDOW_MATERIALS.items():
        f_hw = ch16.half_wave_frequency_hz(mat["thickness_m"], mat["c_p"])
        tl_hw = ch16.acoustic_window_transmission_loss_db(
            f_hw, mat["thickness_m"], mat["rho"], mat["c_p"]
        )
        assert float(np.asarray(tl_hw).item()) == pytest.approx(0.0, abs=1e-9), name

    tl_match = ch16.acoustic_window_transmission_loss_db(
        np.array([1e3, 12e3, 100e3]), 0.01, ch16.RHO_WATER, ch16.C_WATER
    )
    assert np.allclose(tl_match, 0.0, atol=1e-12)
    tl1 = ch16.acoustic_window_transmission_loss_db(12e3, 0.004, 4430.0, 6100.0, two_way=False)
    tl2 = ch16.acoustic_window_transmission_loss_db(12e3, 0.004, 4430.0, 6100.0, two_way=True)
    assert tl2 == pytest.approx(2.0 * tl1, rel=1e-12)

    # Platform self-noise physical ordering at 1 kHz
    f1k = np.array([1000.0])
    s_c12 = float(ch16.platform_self_noise_psd_db(f1k, speed_kt=12.0, platform_type="conventional_rv")[0])
    s_c6 = float(ch16.platform_self_noise_psd_db(f1k, speed_kt=6.0, platform_type="conventional_rv")[0])
    s_q11 = float(ch16.platform_self_noise_psd_db(f1k, speed_kt=11.0, platform_type="ices209_rv")[0])
    s_g = float(ch16.platform_self_noise_psd_db(f1k, speed_kt=0.6, platform_type="glider")[0])
    assert s_c12 > s_c6 > s_q11 > s_g

    # Bubble sweepdown attenuation monotonicity
    assert ch16.bubble_layer_attenuation_db_per_m(38e3, 0.0, 5.0) == pytest.approx(0.0)
    a1 = ch16.bubble_layer_attenuation_db_per_m(38e3, 1e-6, 5.0)
    a2 = ch16.bubble_layer_attenuation_db_per_m(38e3, 1e-5, 5.0)
    a3 = ch16.bubble_layer_attenuation_db_per_m(38e3, 1e-4, 5.0)
    assert 0.0 < a1 < a2 < a3
    assert 2.0 * 0.2 * a3 > 20.0

    out_png = tmp_path / "fig16.png"
    res = ch16.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 20000
    assert res["grp_half_wave_khz"] == pytest.approx(90.0, abs=0.5)
    assert res["steel_half_wave_khz"] == pytest.approx(295.0, abs=1.0)


def test_ch17_ship_noise_standards_and_quieting(tmp_path: Path) -> None:
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import ch17_ship_noise_standards_and_quieting as ch17  # noqa: E402

    assert ch17.ices_209_1hz(1000.0) == pytest.approx(130.02, abs=0.05)
    assert ch17.ices_209_1hz(10000.0) == pytest.approx(108.0, abs=0.05)
    assert abs(ch17.ices_209_third_octave(1000.0) - ch17.dnv_silent_limit(1000.0, "R")) < 0.1
    assert (
        ch17.dnv_silent_limit(100.0, "R")
        < ch17.dnv_silent_limit(100.0, "F_light")
        < ch17.dnv_silent_limit(100.0, "E_quiet")
        < ch17.dnv_silent_limit(100.0, "E_transit")
    )
    assert ch17.iso17208_2_correction_db(10000.0, 6.0) == pytest.approx(-3.0103, abs=0.01)
    assert ch17.iso17208_2_correction_db(10.0, 6.0) > 10.0
    d_sel = ch17.transit_sel_delta_db(11.0, 15.0, exponent=5.0)
    d_sl = ch17.ross_speed_scaling_db(11.0, 15.0, exponent=5.0)
    assert d_sel < -5.0 and d_sel > d_sl
    assert ch17.cavitation_number(141546.0, 1900.0, 1025.0, 35.38) == pytest.approx(0.218, abs=0.005)

    out_png = tmp_path / "fig17.png"
    ch17.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 50000


def test_ch18_data_formats_and_ml_pipeline(tmp_path: Path) -> None:
    import numpy as np

    sys.path.insert(0, str(ROOT / "code"))
    import ch18_data_formats_and_ml_pipeline as ch18  # noqa: E402

    res = ch18.run_benchmark(seed=18042)
    assert res["roc_leaky"][2] > res["roc_grp_raw"][2] + 0.05
    assert res["roc_grp_phys"][2] > res["roc_grp_raw"][2] + 0.04
    assert res["pr_grp_phys"][2] > res["pr_grp_raw"][2] + 0.15
    assert res["brier_grp_phys"] < res["brier_grp_raw"]
    assert 0.0 <= res["ece_grp_phys"] <= 0.15
    assert int(res["cm_grp_phys"].sum()) == res["n_test_grp"] == 480

    # Bayes prevalence scaling check
    y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    scores = np.array([0.9, 0.7, 0.8, 0.3, 0.6, 0.2, 0.1, 0.4])
    _, _, ap_high = ch18.compute_pr_curve(y_true, scores, target_prevalence=0.50)
    _, _, ap_low = ch18.compute_pr_curve(y_true, scores, target_prevalence=0.05)
    assert ap_low < ap_high

    out_png = tmp_path / "fig18.png"
    ch18.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 50000


def test_appC_hydrophone_calibration_cookbook(tmp_path: Path) -> None:
    import numpy as np
    import pytest

    sys.path.insert(0, str(ROOT / "code"))
    import appC_hydrophone_calibration_cookbook as appC  # noqa: E402

    # High-pass RC preamp & cable-loading check
    r_short = appC.piezo_voltage_preamp_transfer(np.array([1.0, 100.0, 10000.0]), c_h_f=3.3e-9, c_cable_f=2.0e-10, r_in_ohm=1.0e7)
    r_long = appC.piezo_voltage_preamp_transfer(np.array([1.0, 100.0, 10000.0]), c_h_f=3.3e-9, c_cable_f=3.3e-9, r_in_ohm=1.0e7)
    assert r_long["k_cap_db"] < r_short["k_cap_db"] - 5.0
    assert r_short["f_corner_hz"] > 0.0 and r_long["f_corner_hz"] < r_short["f_corner_hz"]

    # Three-transducer spherical-wave reciprocity round-trip (< 1e-12 dB)
    freqs = np.array([2000.0, 10000.0, 25000.0])
    m1_db, m2_db, m3_db = np.array([-198.0, -197.5, -196.0]), np.array([-192.0, -191.5, -191.0]), np.array([-195.0, -194.0, -187.0])
    m1, m2, m3 = (appC.sensitivity_db_to_v_per_pa(x) for x in (m1_db, m2_db, m3_db))
    sim = appC.simulate_reciprocity_transfer_impedances(m1, m2, m3, freqs, d_m=1.0)
    sol = appC.three_transducer_reciprocity_solve(sim["Z_12_ohm"], sim["Z_13_ohm"], sim["Z_23_ohm"], freqs, d_m=1.0)
    assert np.max(np.abs(sol["M_1_db"] - m1_db)) < 1e-12
    assert np.max(np.abs(sol["M_2_db"] - m2_db)) < 1e-12
    assert np.max(np.abs(sol["M_3_db"] - m3_db)) < 1e-12

    # Self-noise floor, WAV calibration, tank gating, Minnaert & TDOA
    sn = appC.hydrophone_self_noise_psd(np.array([100.0, 1000.0, 10000.0]))
    ss0 = appC.wenz_sea_state_psd_db(np.array([100.0, 1000.0, 10000.0]), sea_state=0)
    assert np.all(sn["total_db"] < ss0)

    sig = 0.5 * np.sin(2.0 * np.pi * 1000.0 * np.arange(4800) / 48000.0)
    wav_res = appC.wav_samples_to_calibrated_pressure(sig, v_fs_peak_v=1.0, gain_db=20.0, m_h_db_re_1v_per_upa=-195.0)
    assert wav_res["p_rms_pa"] > 0.0 and wav_res["spl_db_re_1upa"] == pytest.approx(20.0 * np.log10(wav_res["p_rms_pa"] / 1e-6), rel=1e-9)

    gate = appC.tank_reflection_gate_window(d_direct_m=0.5, d_wall_m=0.6)
    assert gate["t_gate_max_s"] > 0.0 and gate["f_min_hz"] > 0.0

    f_minn = appC.minnaert_bubble_frequency(1.0e-3, depth_m=0.10)
    assert 3000.0 < float(f_minn) < 3500.0
    assert float(appC.tdoa_bearing_deg(0.0, baseline_m=0.20)) == pytest.approx(0.0, abs=1e-9)
    assert float(appC.tdoa_bearing_deg(0.20 / 1482.3, baseline_m=0.20)) == pytest.approx(90.0, abs=1e-6)

    out_png = tmp_path / "figC.png"
    appC.generate_figure(out_png)
    assert out_png.exists() and out_png.stat().st_size > 50000
