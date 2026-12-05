"""NEXT-128-HELP-GUIDES: the illustrated physics guides (headless rows G1, G2, G4, G6).

The maintainer, 2026-10-31: "For the main help of any tool page ... the idea is to illustrate the basic physics
principles ... and how what is being computed and shown is relevant to the physics. These would be the top level help
that open the question mark at the top of the page", and for the figures "Generate from xdart's code (Recommended)".
Frozen before the product change (DESIGN-HELP-GUIDES-128.md; red on d923716b).
"""
from importlib import import_module
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDES = {"peak-fit.html": ("peak-fit.model", "peak-fit.background", "peak-fit.peaks", "peak-fit.range",
                            "peak-fit.weighting"),
          "phase-analysis.html": ("phase-analysis.phases", "phase-analysis.peak-shape", "phase-analysis.background",
                                  "phase-analysis.constraints", "phase-analysis.batch"),
          # NEXT-128-HELP-FOLLOWUPS (the maintainer's "Strain guide"): the Strain window (stage 2) mounts it too
          "strain.html": ("strain.sin2psi",),
          # GI-CORRECTIONS-1222 G1 (stage 1: optics, depth, the film field and the tilted pose)
          "gi_corrections.html": ("gi_corrections.factors", "gi_corrections.optics", "gi_corrections.depth"),
          # NEXT-1212-RSM-FITTING H1/H2 (his pick "'?' option help"): the 2-D/3-D region fit windows' guide
          "region-fit.html": ("region-fit.start", "region-fit.box", "region-fit.components", "region-fit.profile",
                              "region-fit.background", "region-fit.weighting", "region-fit.batch",
                              "region-fit.results")}
# NEXT-1212-RSM-FITTING H2: Peak Fit's guide gains S/B and xi (his picks "In Peak Fit everywhere", "xi = 1/kappa")
FIGURES = {"peak-fit.html": ("measures", "williamson-hall", "anatomy", "profiles", "template", "weights",
                             "signal-background", "correlation-length"),
           "phase-analysis.html": ("pattern", "widths", "texture", "mixture"),
           "strain.html": ("sin2psi", "scatter"),
           # GI-CORRECTIONS-1222: his "detailed visual guide ... the formulae, the physics, and how they are applied"
           "gi_corrections.html": ("gi-depth", "gi-fresnel", "gi-absorption", "gi-field", "gi-film-g", "gi-footprint",
                                   "gi-pose", "gi-refraction", "gi-specular", "gi-cut", "gi-fringe"),
           "region-fit.html": ("region-profiles", "region-widths", "region-xi")}


def _figures():
    return import_module("xrd_tools.guide_figures")


# ---- G1 every tool topic names its guide, which ships as package data -----------------------------------------

def test_g1_each_tool_topic_resolves_its_packaged_guide():
    from xrd_tools.help_topics import TOPICS, get_topic, guide_path
    for name, topics in GUIDES.items():
        for identifier in topics:
            assert get_topic(identifier).guide == name, identifier
            path = guide_path(identifier)
            assert path is not None and Path(path).is_file() and Path(path).name == name, (identifier, path)
            assert Path(path).parent == ROOT / "src" / "xrd_tools" / "assets" / "help"
    assert guide_path("calibration.multi-step") is None and get_topic("calibration.multi-step").guide is None
    assert guide_path("unpublished.topic") is None
    assert {topic.guide for topic in TOPICS} - {None} == set(GUIDES)


def test_g1_the_guides_are_package_data():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    section = text.split("[tool.setuptools.package-data]", 1)[1].split("\n[", 1)[0]
    assert '"assets/help/*.html"' in section


# ---- G2 a guide is self-contained: it fetches nothing and runs no script -------------------------------------

@pytest.mark.parametrize("name", sorted(GUIDES))
def test_g2_a_guide_fetches_nothing_and_runs_no_script(name):
    text = (ROOT / "src" / "xrd_tools" / "assets" / "help" / name).read_text(encoding="utf-8")
    assert text.lstrip().lower().startswith("<!doctype html>") and "<title>" in text
    assert not re.search(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", text, re.I), name
    assert not re.search(r"""url\(\s*["']?\s*(?:https?:)?//""", text, re.I) and "@import" not in text
    assert "<script" not in text.lower() and "<link" not in text.lower()
    assert "prefers-color-scheme: dark" in text  # both themes, as the app has them


# ---- G4 the help registry stays import-light -----------------------------------------------------------------

def test_g4_guide_paths_resolve_without_numpy_or_qt():
    script = ("import sys; from xrd_tools.help_topics import guide_path; assert guide_path('peak-fit.model'); "
              "assert not any(k.split('.')[0] in {'PySide6','PyQt6','pyqtgraph','numpy','pyFAI','h5py','matplotlib',"
              "'lmfit'} for k in sys.modules)")
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


# ---- G6 every figure is xdart's own code's -------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(GUIDES))
def test_g6_every_figure_in_a_guide_is_what_the_code_draws_now(name):
    text = (ROOT / "src" / "xrd_tools" / "assets" / "help" / name).read_text(encoding="utf-8")
    found = tuple(re.findall(r"<!-- figure:([a-z0-9-]+) -->", text))
    assert found == FIGURES[name], found
    assert _figures().render_guide(text) == text, f"{name}: a figure no longer matches the code; regenerate it"


def test_g6_a_stale_figure_is_found_and_named():
    path = ROOT / "src" / "xrd_tools" / "assets" / "help" / "peak-fit.html"
    text = path.read_text(encoding="utf-8")
    start = text.index("<!-- figure:profiles -->") + len("<!-- figure:profiles -->")
    stale = text[:start] + "<svg></svg>" + text[text.index("<!-- /figure -->", start):]
    assert _figures().render_guide(stale) == text  # regenerating restores exactly the code's figure


def test_g6_the_figures_compute_with_the_fitting_owners():
    """The numbers the guide prints come from xdart's fitter and width model, not from the page."""
    figures = _figures()
    template = figures.template_fit()
    assert abs(template.amplitude - 1.6) < 0.05  # the fitter recovers the template's scale from the synthetic sample
    from xrd_tools.analysis.fitting.phase_fitting import _SCHERRER_K
    wh = figures.williamson_hall()
    assert wh.k == _SCHERRER_K and abs(wh.size_angstrom - 400.0) < 25.0 and abs(wh.strain - 0.002) < 0.0003


def test_g6_the_strain_figures_compute_with_the_strain_owner():
    """NEXT-128-HELP-FOLLOWUPS F6: the Strain guide's numbers come from xdart's strain regression, not from the page.
    Its synthetic Pt 111 sectors carry 1 GPa of equibiaxial stress with the isotropic E and nu (nu = 0.38)."""
    import numpy as np
    figures = _figures()
    fit = figures.strain_fit()
    assert abs(fit.stress - 1.0e9) < 0.03e9  # the regression recovers the stress the sectors were made with
    nu = 0.38
    assert abs(fit.psi_star_deg - np.degrees(np.arcsin(np.sqrt(2 * nu / (1 + nu))))) < 0.05  # sin2psi* = 2nu/(1+nu)
    scatter = figures.strain_scatter()
    assert scatter.reduced_chi_squared > 4 and "excess scatter" in scatter.notice


def test_g6_the_gi_figures_compute_with_the_correction_owner():
    """GI-CORRECTIONS-1222 G1: the guide's numbers come from xdart's grazing-incidence owner, not from the page."""
    import numpy as np
    from xrd_tools.corrections.grazing import penetration_depth_1e, physical_incidence
    figures = _figures()
    depth = figures.gi_depth()
    si = figures._gi_constants(*figures._GI_SI)
    assert abs(depth.critical_deg - np.degrees(np.sqrt(2.0 * si.delta))) < 1e-12
    assert abs(depth.floor_nm - penetration_depth_1e(np.radians(1e-4), si) * 1e9) < 0.01  # the evanescent floor
    text = (ROOT / "src" / "xrd_tools" / "assets" / "help" / "gi_corrections.html").read_text(encoding="utf-8")
    assert f"{np.degrees(physical_incidence(np.radians(1.0), np.radians(7.0))):.5f}" in figures.gi_pose()
    assert "0.99255" in text
    assert f"{depth.floor_nm:.2f} nm for the silicon example" in text


def _gi_guide() -> str:
    """The GI guide's text with its line wrapping collapsed, as a reader sees it."""
    return " ".join((ROOT / "src" / "xrd_tools" / "assets" / "help" / "gi_corrections.html").read_text(
        encoding="utf-8").split())


def test_g6_each_gi_formula_printed_is_the_correction_owner_s():
    """The guide's optical equations agree with their owners, including the printed linked-film field."""
    import numpy as np
    from scipy.integrate import quad
    from xrd_tools.corrections.grazing import (Footprint, film_field, film_field_factor, fresnel_transmission,
                                               passive_q, penetration_depth_1e, physical_exit_from_qoop)
    figures = _figures()
    film, substrate = figures._gi_constants(*figures._GI_HFO2), figures._gi_constants(*figures._GI_SI)
    text = _gi_guide()
    for printed in ("q(α) = √(sin²α − 2δ + 2iβ)", "T(α) = 2 sin α / (sin α + q(α))", "F = |T(αi)|²·|T(αf)|²",
                    "1/Λ = 2k0·(Im q(αi) + Im q(αf))", "A = Λ for a thick film and A = Λ(1 − e^(−t/Λ))", "G = F·A",
                    "sin αc = √(2δ)", "C = T₀₁/(1 + r₀₁r₁₂e^{2ikt})",
                    "E(z) = C[e^{ikz} + r₁₂e^{ik(2t − z)}]",
                    "G(αi, αf) = ∫ |E(z; αi)|² |E(z; αf)|² dz", "f = 1/sin αi", "asin(sin θ · cos t)",
                    "asin(q_oop/k0 − sin θ · cos t)", "1/(2k0·Im q)", "I(bin) = Σ counts / Σ (flat · G · Ω · P · N · f)"):
        assert printed in text, printed
    k0, t = film.k0_per_m, 20e-9

    def printed_field(alpha):
        q0 = np.sin(alpha)
        q1 = np.sqrt(q0**2 - 2 * film.delta + 2j * film.beta)
        q2 = np.sqrt(q0**2 - 2 * substrate.delta + 2j * substrate.beta)
        k = k0 * q1
        r01, r12 = (q0 - q1) / (q0 + q1), (q1 - q2) / (q1 + q2)
        amplitude = (2 * q0 / (q0 + q1)) / (1 + r01 * r12 * np.exp(2j * k * t))
        return lambda z: amplitude * (np.exp(1j * k * z) + r12 * np.exp(1j * k * (2 * t - z)))

    lossless = figures._gi_constants(film.delta, 0.0)
    cutoff = np.arcsin(np.sqrt(2 * lossless.delta))
    assert abs(fresnel_transmission(cutoff, lossless)) ** 2 == pytest.approx(4.0)
    for ai_deg, af_deg in ((0.12, 0.27), (0.4, 0.13), (0.5, 1.7), (0.31, 0.33)):
        ai, af = np.radians(ai_deg), np.radians(af_deg)
        q = lambda alpha: np.sqrt(np.sin(alpha) ** 2 - 2 * film.delta + 2j * film.beta)  # noqa: E731 (as printed)
        assert np.allclose(q(ai), passive_q(ai, film.delta, film.beta), rtol=1e-13)
        T = lambda alpha: 2 * np.sin(alpha) / (np.sin(alpha) + q(alpha))  # noqa: E731
        assert np.allclose(T(ai), fresnel_transmission(ai, film), rtol=1e-13)
        F = abs(T(ai)) ** 2 * abs(T(af)) ** 2
        assert np.isclose(F, film_field_factor(ai, af, film=film, fresnel=True, absorption=False), rtol=1e-12)
        lam = 1.0 / (2 * k0 * (q(ai).imag + q(af).imag))
        assert np.isclose(lam * 1e9, film_field_factor(ai, af, film=film, fresnel=False, absorption=True), rtol=1e-12)
        A = lam * (1 - np.exp(-t / lam))
        assert np.isclose(A * 1e9, film_field_factor(ai, af, film=film, thickness_m=t, fresnel=False, absorption=True),
                          rtol=1e-12)
        assert np.isclose(F * A * 1e9, film_field_factor(ai, af, film=film, thickness_m=t), rtol=1e-12)
        incoming, outgoing = printed_field(ai), printed_field(af)
        depths = np.linspace(0.0, t, 5)
        np.testing.assert_allclose(incoming(depths), film_field(depths, ai, film, t, substrate), rtol=1e-12)
        linked, _err = quad(lambda z: abs(incoming(z)) ** 2 * abs(outgoing(z)) ** 2, 0.0, t,
                            epsabs=0.0, epsrel=1e-12, limit=200)
        assert np.isclose(linked * 1e9, film_field_factor(ai, af, film=film, thickness_m=t, substrate=substrate),
                          rtol=1e-9)
        assert np.isclose(1.0 / (2 * k0 * q(ai).imag), penetration_depth_1e(ai, film), rtol=1e-13)
        assert np.isclose(1.0 / np.sin(ai), Footprint("unbounded").factor(ai), rtol=1e-15)
    k0_per_A = 2 * np.pi / (film.wavelength_m * 1e10)
    theta, tilt = np.radians(0.3), np.radians(4.0)
    q_oop = np.array([0.01, 0.02, 0.05])
    assert np.allclose(np.arcsin(q_oop / k0_per_A - np.sin(theta) * np.cos(tilt)),
                       physical_exit_from_qoop(q_oop, theta_rad=theta, tilt_rad=tilt, wavelength_m=film.wavelength_m),
                       rtol=1e-14)


def test_g6_the_gi_guide_s_numbers_are_its_figures():
    """Every number the GI guide quotes beside a figure is the one that figure's builder computes."""
    figures = _figures()
    text = _gi_guide()
    fresnel, absorption, footprint = figures.gi_fresnel(), figures.gi_absorption(), figures.gi_footprint()
    cut, fringe, refraction = figures.gi_cut(), figures.gi_fringe(), figures.gi_refraction()
    specular = figures.gi_specular()
    for quoted in (f"{fresnel.substrate_peak:.2f} for Si at {fresnel.substrate_peak_deg:.3f}°",
                   f"{fresnel.film_peak:.2f} for HfO2 at {fresnel.film_peak_deg:.3f}°",
                   f"αi = {absorption.incidence_deg:g}°", f"αf = {absorption.low_exit_deg:g}°",
                   f"effective scattering thickness is {absorption.low_exit_nm:.1f} nm",
                   f"Λ is {absorption.thick_nm:.1f} nm", f"factor {absorption.finite_nm:.1f} nm",
                   f"crossover is at {footprint.crossover_deg:.3f}°",
                   f"At αi = {footprint.low_deg:g}° the factor is {footprint.unbounded_low:.1f} unbounded",
                   f"a {footprint.beam_um:g} µm beam spans {footprint.length_mm:.1f} mm",
                   f"{footprint.top_hat_low:.1f} top-hat and {footprint.gaussian_low:.1f} Gaussian",
                   f"At {footprint.high_deg:g}° it is {footprint.unbounded_high:.1f}",
                   f"and {footprint.gaussian_high:.1f} Gaussian", f"zero-angle limit is {footprint.gaussian_limit:.1f}",
                   f"a {footprint.beam_um:g} µm beam on a {footprint.sample_mm:g} mm sample",
                   f"q_oop at αi = {refraction.incidence_deg:g}°, below HfO2's critical angle "
                   f"({refraction.film_critical_deg:.3f}°) and just above Si's ({refraction.substrate_critical_deg:.3f}°)",
                   f"−{abs(refraction.substrate_shift_at_five) * 1e4:.2f} × 10⁻⁴ for Si",
                   f"−{abs(refraction.film_shift_at_five) * 1e3:.2f} × 10⁻³ for HfO2",
                   f"αf = {refraction.film_sign_change_deg:.4f}° for HfO2 and {refraction.substrate_sign_change_deg:.5f}° "
                   "for Si",
                   f"At D = {specular.distance_mm:g} mm and αi = {specular.incidence_deg:g}° the spot sits "
                   f"{specular.height_mm:.2f} mm above the direct beam",
                   f"an incidence {specular.offset_deg:g}° off moves it {specular.shift_mm:.2f} mm, "
                   f"{specular.shift_px:.1f} pixels of 172 µm",
                   f"by −{abs(refraction.film_shift_at_one_percent):.1f} % for HfO2 and "
                   f"−{abs(refraction.substrate_shift_at_one_percent):.1f} % for Si",
                   f"Rows 0 to {cut.horizon_row - 1}", f"row {cut.beam_row} among them", f"({cut.excluded_rows} rows here)",
                   f"Row {cut.horizon_row} is the first row above the horizon", f"nearest row {cut.specular_row}",
                   f"footprint factor is {cut.footprint:.1f}", f"departs from one by up to {fringe.rough_percent:.1f}%",
                   f"{fringe.mixed_at_low:.2f} times the true film intensity at αf = {fringe.low_exit_deg:.2f}°",
                   f"extra counts equal to {fringe.mixed_share:.0%} of the mean film counts for αf ≥ 0.5°"):
        assert quoted in text, quoted
    assert cut.excluded_rows == cut.horizon_row  # rows 0 .. horizon - 1, all left out
    assert fresnel.substrate_peak < 4.0 and fresnel.film_peak < fresnel.substrate_peak  # absorption rounds the peak


@pytest.mark.parametrize(("name", "classes"), [("gi-field", {"c1", "c2", "c3"}), ("gi-fringe", {"fit", "c1"})])
def test_g6_gi_field_and_fringe_curves_fit_their_plot_axes(name, classes):
    from xml.etree import ElementTree

    svg = ElementTree.fromstring(_figures().FIGURES[name]())
    box = svg.find("./rect[@class='plotbox']")
    top, bottom = float(box.attrib["y"]), float(box.attrib["y"]) + float(box.attrib["height"])
    curves = {path.attrib["class"]: path.attrib["d"] for path in svg.findall("path")
              if path.attrib["class"] in classes}
    assert curves.keys() == classes
    for cls, path in curves.items():
        y = [float(value) for value in re.findall(r"[ML][\d.-]+ ([\d.-]+)", path)]
        assert y and top <= min(y) <= max(y) <= bottom, (name, cls)


def test_g6_the_gi_guide_s_record_table_is_the_record_schema():
    """The guide's table of recorded columns is the record's own columns and units, in order; its mode list is Int's
    grazing-incidence output modes."""
    import re
    from xrd_tools.io.gi_record import GI_RECORD_COLUMNS
    from xrd_tools.reduction.core import GI1DMode, GI2DMode
    text = _gi_guide()
    rows = re.findall(r"<tr><td><code>([a-z0-9_]+)</code></td><td>([^<]+)</td>", text)
    assert rows == [(name, unit) for name, _dtype, unit in GI_RECORD_COLUMNS]
    listed_1d = {"q_total": GI1DMode.Q_TOTAL, "q_ip": GI1DMode.Q_IP, "q_oop": GI1DMode.Q_OOP,
                 "exit angle": GI1DMode.EXIT_ANGLE, "χ_GI": GI1DMode.CHI_GI}
    listed_2d = {"q_ip–q_oop": GI2DMode.QIP_QOOP, "q–χ": GI2DMode.Q_CHI, "exit angles": GI2DMode.EXIT_ANGLES}
    assert set(listed_1d.values()) == set(GI1DMode) and set(listed_2d.values()) == set(GI2DMode)
    assert "q_total, q_ip, q_oop, exit angle and χ_GI in 1-D; q_ip–q_oop, q–χ and exit angles in 2-D" in text
    # the horizon is left out only with an optical factor (stage-2a row I4); the footprint alone touches no pixel
    assert "with Fresnel or absorption on the horizon joins the frame's mask" in text
    assert "Footprint alone uses G = 1 and adds no horizon mask" in text
    assert "Existing masks and bin windows still apply" in text
    assert "<td>geometric pixel count outside the optical exit-angle interval (0°, 90°)</td>" in text


def test_g1_the_gi_guide_and_topics_describe_current_int_scope():
    from xrd_tools.help_topics import get_topic

    text = _gi_guide()
    assert "Set them in the Grazing-incidence corrections group of Int's Advanced dialog" in text
    assert "Reintegrate replays supported constant-energy GI runs from raw data" in text
    assert "G supplies an inverse-length scale per nanometre of effective scattering thickness" in text
    assert "xdart says the tabulated values are estimates" not in text
    optics = get_topic("gi_corrections.optics").text
    depth = get_topic("gi_corrections.depth").text
    assert "Grazing-incidence corrections" in optics and "Run profile" not in optics
    assert "GI depth 1/e (nm)" in depth and "Plot Metadata draws depth against θ" in depth
    # the corrected Average (I7) and the metadata columns (I14) are shipped now
    assert "Average Scan averages corrected frames only when they share one incidence" in text
    assert "currently refuses" not in text
    assert "Plot Metadata can draw the depth against θ" in text
