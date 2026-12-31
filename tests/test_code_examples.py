"""Offline verification suite for Underwater Acoustics tooling, data, and code examples."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from append_ledger import load_ledger  # noqa: E402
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
