"""NEXT-1212-RSM-FITTING frozen headless rows (HANDOFF.md, frozen on da0efc715 before any src edit).

F: REGION-FLOOR-LAST-AXIS-1230, the P3-4 floor in each axis's own bins whatever the seed (coordinator's reproduction,
   ~/repos/tmp/claude-coordinator-20261204/verify-rsm-floor/). P: 3-D profiles and the 2-D window's Lorentzian².
S: region S/B = fitted height / fitted background at the peak centre. X: correlation lengths in angstrom (his "xi = 1/kappa,
plus HWHM"; Gaussian and pseudo-Voigt 1/HWHM, his round-2 rule; Lorentzian squared 1/kappa).
"""
import math
import re

import numpy as np
import pytest
from scipy.integrate import quad

from xrd_tools.analysis.fitting.region import (
    PeakSeed, RegionAxis, RegionFitRefused, fit_2d_region, fit_3d_region,
)

LN2 = math.log(2.0)
K = math.sqrt(2.0) - 1.0
FW = 2.0 * math.sqrt(2.0 * LN2)


def _profile(kind, r2, eta=0.4):
    if kind == "gaussian":
        return np.exp(-0.5 * r2)
    if kind == "lorentzian2":
        return (1.0 + r2) ** -2
    return (1.0 - eta) * np.exp(-LN2 * r2) + eta * (1.0 + K * r2) ** -2


def _gaussian(axes, centre, sigmas, height=1000.0, base=5.0):
    grid = np.meshgrid(*axes, indexing="ij")
    return base + height * np.exp(-0.5 * sum(((g - c) / s) ** 2 for g, c, s in zip(grid, centre, sigmas)))


def _decision(data, axes, seeds):
    """'admit', with each named axis's central FWHM, or ('refuse', minimum scale in bins)."""
    names = tuple(RegionAxis(name, values) for name, values in axes)
    try:
        if len(names) == 2:
            outcome = fit_2d_region(data, *names, seeds=seeds, background="constant")
        else:
            outcome = fit_3d_region(data, names, seeds=seeds, background="constant")
    except RegionFitRefused as refused:
        assert refused.code == "PEAK_UNDERSAMPLED", refused
        return "refuse", float(re.search(r"scale ([0-9.eE+-]+) bins", str(refused)).group(1))
    return "admit", {axis.name: item.value for axis, item in zip(outcome.axes, outcome.components[0].central_fwhm)}


def _seeds(kind, centre, sigmas):
    if kind == "none":
        return ()
    if kind == "centre":
        return (PeakSeed("p1", tuple(centre)),)
    return (PeakSeed("p1", tuple(centre), fwhm=tuple(FW * s for s in sigmas)),)


# ---- F1-F5 the floor --------------------------------------------------------------------------------------------

def _coarse_last(ndim):
    """The last axis 10x coarser; the peak 2 (3-D: 2, 2) and 3 bins wide, each in its own axis's bins: resolved."""
    steps = (0.001,) * (ndim - 1) + (0.01,)
    axes = tuple(("xyz"[i], np.arange(-10 if ndim == 3 else -40, 11 if ndim == 3 else 41) * step)
                 for i, step in enumerate(steps))
    sigmas = tuple(2.0 * step for step in steps[:-1]) + (3.0 * steps[-1],)
    return axes, (0.0,) * ndim, sigmas


def _fine_last(ndim):
    """The last axis 10x finer; the peak 0.2 bins wide on the first axis: unresolved in its own bins."""
    steps = (0.01,) * (ndim - 1) + (0.001,)
    axes = tuple(("xyz"[i], np.arange(-10 if ndim == 3 else -40, 11 if ndim == 3 else 41) * step)
                 for i, step in enumerate(steps))
    sigmas = (0.2 * steps[0],) + tuple(3.0 * step for step in steps[1:])
    centre = (0.3 * steps[0],) + (0.0,) * (ndim - 1)
    return axes, centre, sigmas


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("seed", ["none", "centre"])
def test_f1_f3_a_resolved_peak_on_a_coarse_last_axis_is_admitted_without_a_seed_fwhm(ndim, seed):
    axes, centre, sigmas = _coarse_last(ndim)
    data = _gaussian([values for _n, values in axes], centre, sigmas)
    verdict, widths = _decision(data, axes, _seeds(seed, centre, sigmas))
    assert verdict == "admit", f"parent measured the first axes in the last axis's bins: {widths} bins"
    for (name, _values), sigma in zip(axes, sigmas):
        assert widths[name] == pytest.approx(FW * sigma, rel=1e-3)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("seed", ["none", "centre"])
def test_f2_f3_a_peak_under_a_quarter_bin_on_its_own_axis_is_refused_without_a_seed_fwhm(ndim, seed):
    axes, centre, sigmas = _fine_last(ndim)
    data = _gaussian([values for _n, values in axes], centre, sigmas)
    verdict, minimum = _decision(data, axes, _seeds(seed, centre, sigmas))
    assert verdict == "refuse", f"parent admitted a 0.2-bin peak (measured in the fine last axis's bins): {minimum}"
    assert minimum == pytest.approx(0.229, abs=0.02)  # the coordinator's measured scale, in the first axis's bins


@pytest.mark.parametrize("case", ["coarse", "fine"])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("seed", ["none", "centre", "fwhm"])
def test_f4_admission_and_the_measured_scale_do_not_depend_on_axis_order(case, ndim, seed):
    axes, centre, sigmas = (_coarse_last if case == "coarse" else _fine_last)(ndim)
    data = _gaussian([values for _n, values in axes], centre, sigmas)
    results = []
    # every axis takes the last place once (the defect followed the last axis's spacing)
    for order in (((0, 1), (1, 0)) if ndim == 2 else ((0, 1, 2), (2, 1, 0), (2, 0, 1))):
        permuted = tuple(axes[i] for i in order)
        results.append(_decision(data.transpose(order), permuted,
                                 _seeds(seed, [centre[i] for i in order], [sigmas[i] for i in order])))
    verdicts = {verdict for verdict, _value in results}
    assert len(verdicts) == 1, results
    if verdicts == {"refuse"}:
        assert np.ptp([value for _verdict, value in results]) < 1e-3 * results[0][1]
    else:
        for name in "xyz"[:ndim]:
            assert np.ptp([value[name] for _verdict, value in results]) < 1e-6 * results[0][1][name]


@pytest.mark.parametrize("ndim", [2, 3])
def test_f5_guard_a_seed_with_fwhm_keeps_its_decisions(ndim):
    axes, centre, sigmas = _coarse_last(ndim)
    assert _decision(_gaussian([v for _n, v in axes], centre, sigmas), axes, _seeds("fwhm", centre, sigmas))[0] == "admit"
    axes, centre, sigmas = _fine_last(ndim)
    assert _decision(_gaussian([v for _n, v in axes], centre, sigmas), axes, _seeds("fwhm", centre, sigmas))[0] == "refuse"


# ---- P1-P2 3-D profiles -------------------------------------------------------------------------------------------

_SIGMA3 = np.array([[0.040, 0.012, 0.000], [0.012, 0.090, 0.010], [0.000, 0.010, 0.0625]])
_CENTRE3 = np.array([0.05, -0.08, 0.03])


def _volume(kind, height=50.0, base=2.0, count=27, eta=0.4):
    axes = tuple(np.linspace(-1.0, 1.0, count) for _ in range(3))
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1) - _CENTRE3
    r2 = np.einsum("...i,ij,...j->...", grid, np.linalg.inv(_SIGMA3), grid)
    return axes, base + height * _profile(kind, r2, eta)


def _radial_integral(kind, ndim, eta=0.4):
    shell = (lambda r: 4.0 * math.pi * r * r) if ndim == 3 else (lambda r: 2.0 * math.pi * r)
    return quad(lambda r: shell(r) * float(_profile(kind, r * r, eta)), 0.0, math.inf, limit=500)[0]


@pytest.mark.parametrize("kind", ["lorentzian2", "pseudovoigt"])
def test_p1_a_3d_profile_recovers_its_peak_and_its_integral_matches_quadrature(kind):
    values, data = _volume(kind)
    axes = tuple(RegionAxis(name, axis) for name, axis in zip("hkl", values))
    outcome = fit_3d_region(data, axes, profile=kind, background="constant",
                            seeds=(PeakSeed("p1", tuple(_CENTRE3)),))
    assert outcome.profile == kind and outcome.diagnostics.success
    component = outcome.components[0]
    np.testing.assert_allclose([item.value for item in component.center], _CENTRE3, atol=1e-6)
    np.testing.assert_allclose(component.covariance, _SIGMA3, rtol=1e-5, atol=1e-9)
    assert component.height.value == pytest.approx(50.0, rel=1e-6)
    if kind == "pseudovoigt":
        assert component.fraction.value == pytest.approx(0.4, abs=1e-6)
    expected = 50.0 * math.sqrt(np.linalg.det(_SIGMA3)) * _radial_integral(kind, 3)
    assert component.integral.value == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("kind", ["gaussian", "lorentzian2", "pseudovoigt"])
def test_p2_3d_q_widths_use_each_profiles_half_height_radius(kind):
    values, data = _volume(kind)
    axes = tuple(RegionAxis(name, axis) for name, axis in zip("hkl", values))
    outcome = fit_3d_region(data, axes, profile=kind, background="constant",
                            seeds=(PeakSeed("p1", tuple(_CENTRE3)),), orthonormal=True)
    eigenvalues = np.sort(np.linalg.eigvalsh(_SIGMA3))[::-1]
    radius = {"gaussian": math.sqrt(2.0 * LN2), "lorentzian2": math.sqrt(K), "pseudovoigt": 1.0}[kind]
    widths = [item.value for item in outcome.components[0].physical.principal_fwhm]
    np.testing.assert_allclose(widths, 2.0 * radius * np.sqrt(eigenvalues), rtol=1e-5)


def test_p2_guard_a_3d_gaussian_fit_keeps_its_numbers():
    values, data = _volume("gaussian")
    axes = tuple(RegionAxis(name, axis) for name, axis in zip("hkl", values))
    outcome = fit_3d_region(data, axes, background="constant", seeds=(PeakSeed("p1", tuple(_CENTRE3)),))
    component = outcome.components[0]
    np.testing.assert_allclose(component.covariance, _SIGMA3, rtol=1e-5, atol=1e-9)
    assert component.integral.value == pytest.approx(50.0 * math.sqrt(np.linalg.det(_SIGMA3)) * (2 * math.pi) ** 1.5,
                                                     rel=1e-6)


# ---- S1 region S/B ------------------------------------------------------------------------------------------------

def _plane(kind="gaussian", background=(20.0, 3.0, -2.0), height=400.0, noise=0.5, count=41):
    x, y = np.linspace(-1.0, 1.0, count), np.linspace(-0.8, 1.2, count)
    centre, sigma = (0.12, 0.31), np.array([[0.020, 0.006], [0.006, 0.035]])
    X, Y = np.meshgrid(x, y, indexing="ij")
    delta = np.stack((X - centre[0], Y - centre[1]), axis=-1)
    r2 = np.einsum("...i,ij,...j->...", delta, np.linalg.inv(sigma), delta)
    b0, bx, by = background
    data = b0 + bx * X + by * Y + height * _profile(kind, r2)
    data = data + noise * np.random.default_rng(7).standard_normal(data.shape)
    at_centre = b0 + bx * centre[0] + by * centre[1]
    expected = height / at_centre if at_centre > 0 else None
    return (RegionAxis("h", x), RegionAxis("k", y)), data, centre, sigma, expected


def test_s1_region_sb_is_height_over_the_background_at_the_peak_centre_with_an_error():
    axes, data, centre, _sigma, expected = _plane()
    outcome = fit_2d_region(data, *axes, background="linear", seeds=(PeakSeed("p1", centre),))
    flat = outcome.flat_params()
    assert flat["p1.signal_to_background"] == pytest.approx(expected, rel=2e-3)
    component = outcome.components[0]
    assert component.signal_to_background.value == flat["p1.signal_to_background"]
    assert outcome.flat_units()["p1.signal_to_background"] == ""

    # Model Jacobian in native coordinates using the three independent shape-matrix entries.
    x, y = np.meshgrid(*(axis.values for axis in axes), indexing="ij")
    centre = np.array([estimate.value for estimate in component.center])
    height = component.height.value
    slope = np.array([estimate.value for estimate in outcome.background.slopes])
    centred = np.column_stack((x.ravel(), y.ravel())) - outcome.background.reference
    displacement = centred - (centre - outcome.background.reference)
    scaled = displacement @ np.linalg.inv(component.covariance)
    ux, uy = scaled.T
    shape = np.exp(-0.5 * np.sum(displacement * scaled, axis=1))
    peak = height * shape
    jacobian = np.column_stack((np.ones_like(peak), centred, shape, peak * ux, peak * uy,
                                peak * ux**2 / 2, peak * ux * uy, peak * uy**2 / 2))
    background = outcome.background.offset.value + slope @ (centre - outcome.background.reference)
    gradient = np.r_[-height / background**2 * np.r_[1, centre - outcome.background.reference],
                     1 / background, -height / background**2 * slope, 0, 0, 0]
    influence = np.linalg.lstsq(jacobian.T, gradient, rcond=None)[0]
    expected_err = math.sqrt(outcome.diagnostics.redchi * (influence @ influence))
    assert flat["p1.signal_to_background_err"] == pytest.approx(expected_err, rel=1e-4)


@pytest.mark.parametrize("background,offset", [("none", (0.0, 0.0, 0.0)), ("constant", (-5.0, 0.0, 0.0))])
def test_s1_region_sb_is_unavailable_without_a_positive_background(background, offset):
    axes, data, centre, _sigma, _expected = _plane(background=offset)
    outcome = fit_2d_region(data, *axes, background=background, seeds=(PeakSeed("p1", centre),))
    assert outcome.components[0].signal_to_background is None
    assert "p1.signal_to_background" not in outcome.flat_params()


# ---- X1-X3 correlation lengths ------------------------------------------------------------------------------------

_T3 = np.array([[1.1445, 0.0, 0.03], [0.0, 1.1445, 0.0], [0.0, 0.02, 0.2435]])  # native r.l.u. -> Cartesian Q (A^-1)


def _expected(kind, sigma_q, count):
    eigenvalues = np.sort(np.linalg.eigvalsh(sigma_q))[::-1][:count]
    if kind == "gaussian":
        hwhm = np.sqrt(2.0 * LN2 * eigenvalues)
        return hwhm, 1.0 / hwhm
    if kind == "lorentzian2":
        kappa = np.sqrt(eigenvalues)
        return math.sqrt(K) * kappa, 1.0 / kappa
    hwhm = np.sqrt(eigenvalues)
    return hwhm, 1.0 / hwhm


@pytest.mark.parametrize("frame", ["hkl", "q"])
@pytest.mark.parametrize("kind", ["gaussian", "lorentzian2", "pseudovoigt"])
def test_x1_3d_xi_and_q_hwhm_follow_the_profile_table(kind, frame):
    values, data = _volume(kind)
    axes = tuple(RegionAxis(name, axis) for name, axis in zip("hkl", values))
    options = {"reciprocal_transform": _T3} if frame == "hkl" else {"orthonormal": True}
    outcome = fit_3d_region(data, axes, profile=kind, background="constant",
                            seeds=(PeakSeed("p1", tuple(_CENTRE3)),), **options)
    transform = _T3 if frame == "hkl" else np.eye(3)
    hwhm, xi = _expected(kind, transform @ _SIGMA3 @ transform.T, 3)
    flat, units = outcome.flat_params(), outcome.flat_units()
    np.testing.assert_allclose([flat[f"p1.q_hwhm_{i}"] for i in (1, 2, 3)], hwhm, rtol=1e-5)
    np.testing.assert_allclose([flat[f"p1.xi_{i}"] for i in (1, 2, 3)], xi, rtol=1e-5)
    assert units["p1.xi_1"] == "A" and units["p1.q_hwhm_1"] == "A^-1"


@pytest.mark.parametrize("frame", ["hkl", "q"])
@pytest.mark.parametrize("kind", ["gaussian", "lorentzian2", "pseudovoigt"])
def test_x2_2d_xi_uses_the_planes_two_transform_columns(kind, frame):
    axes, data, centre, sigma, _expected_sb = _plane(kind, noise=0.0)
    columns = _T3[:, [0, 2]] if frame == "hkl" else np.eye(3)[:, [0, 2]]
    outcome = fit_2d_region(data, *axes, profile=kind, background="linear", seeds=(PeakSeed("p1", centre),),
                            reciprocal_transform=columns)
    hwhm, xi = _expected(kind, columns @ sigma @ columns.T, 2)
    flat = outcome.flat_params()
    np.testing.assert_allclose([flat["p1.q_hwhm_1"], flat["p1.q_hwhm_2"]], hwhm, rtol=1e-5)
    np.testing.assert_allclose([flat["p1.q_fwhm_1"], flat["p1.q_fwhm_2"]], 2 * hwhm, rtol=1e-5)
    np.testing.assert_allclose([flat["p1.xi_1"], flat["p1.xi_2"]], xi, rtol=1e-5)
    assert "p1.xi_3" not in flat and "p1.q_hwhm_3" not in flat


@pytest.mark.parametrize("ndim", [2, 3])
def test_x3_without_a_metric_there_is_no_xi_and_the_reason_is_named(ndim):
    if ndim == 3:
        values, data = _volume("gaussian")
        axes = tuple(RegionAxis(name, axis) for name, axis in zip("hkl", values))
        outcome = fit_3d_region(data, axes, background="constant", seeds=(PeakSeed("p1", tuple(_CENTRE3)),))
    else:
        axes, data, centre, _sigma, _expected_sb = _plane()
        outcome = fit_2d_region(data, *axes, background="linear", seeds=(PeakSeed("p1", centre),))
    assert outcome.physical_reason == "RECIPROCAL_TRANSFORM_REQUIRED"
    assert not any(key.startswith(("p1.xi_", "p1.q_hwhm_")) for key in outcome.flat_params())


# ---- Codex review 1 residual rows (F6, F7) --------------------------------------------------------------------------

def test_x2_a_plane_reports_two_widths_and_no_volumetric_centre_or_integral():
    """Review 1 F6: a slice's 3x2 columns are a rank-two width path; a Q centre would need the normal's contribution,
    so a plane reports widths and xi only."""
    axes, data, centre, _sigma, _sb = _plane(noise=0.0)
    outcome = fit_2d_region(data, *axes, background="linear", seeds=(PeakSeed("p1", centre),),
                            reciprocal_transform=_T3[:, [0, 2]])
    flat = outcome.flat_params()
    assert {"p1.xi_1", "p1.xi_2", "p1.q_hwhm_1", "p1.q_hwhm_2"} <= set(flat)
    assert not any(key.startswith(("p1.q_center_", "p1.q_integral", "p1.q_fwhm_3")) for key in flat)


def test_3d_analyzer_keeps_the_existing_positional_background_and_uncertainty_options():
    from xrd_tools.analysis.fitting.region_analyzers import REGION_3D_KEY, Region3DFitAnalyzer, Region3DInput
    from xrd_tools.analysis.runner import AnalysisInput

    values, data = _volume("gaussian")
    axes = tuple(RegionAxis(name, axis) for name, axis in zip("hkl", values))
    region = Region3DInput(data, axes, sigma=np.ones_like(data))
    analyzer = Region3DFitAnalyzer((PeakSeed("p1", tuple(_CENTRE3)),), "constant", True)
    outcome = analyzer.analyze(AnalysisInput("volume", np.empty(0), np.empty(0), metadata={REGION_3D_KEY: region}))
    assert outcome.ok, outcome.message
    assert outcome.result.payload.profile == "gaussian"
    assert outcome.result.payload.background.kind == "constant"
    assert outcome.result.payload.diagnostics.weighted


def test_s1_an_undefined_sb_stays_with_its_own_component():
    """Review 1 F7: under a linear background that crosses zero, the peak over a positive background has S/B and its
    error; the other has none; every other estimate keeps its error."""
    x, y = np.linspace(-1.0, 1.0, 41), np.linspace(-1.0, 1.0, 41)
    X, Y = np.meshgrid(x, y, indexing="ij")
    centres = ((-0.5, 0.0), (0.5, 0.0))
    data = 5.0 - 20.0 * X  # +15 under the first peak, -5 under the second
    for cx, cy in centres:
        data = data + 300.0 * np.exp(-0.5 * (((X - cx) / 0.1) ** 2 + ((Y - cy) / 0.12) ** 2))
    data = data + 0.2 * np.random.default_rng(11).standard_normal(data.shape)
    outcome = fit_2d_region(data, RegionAxis("h", x), RegionAxis("k", y), background="linear",
                            seeds=(PeakSeed("p1", centres[0]), PeakSeed("p2", centres[1])))
    flat = outcome.flat_params()
    assert outcome.components[1].signal_to_background is None and "p2.signal_to_background" not in flat
    assert flat["p1.signal_to_background"] == pytest.approx(300.0 / 15.0, rel=5e-3)
    assert flat["p1.signal_to_background_err"] > 0
    assert flat["p1.height_err"] > 0 and flat["p2.height_err"] > 0 and flat["bg.offset_err"] > 0


# item 9 (added after the freeze: the advisor's review found the centre-on-edge case unimplemented)
@pytest.mark.parametrize("centre, edge", [(1.25, True), (1.1, True), (0.9, False)])
def test_m2_a_centre_on_the_box_edge_is_told_apart_from_other_parameters_at_a_bound(centre, edge):
    from xrd_tools.analysis.fitting.region import CENTRE_AT_BOX_EDGE
    x, y = np.linspace(-1, 1, 41), np.linspace(-1, 1, 39)
    data = _gaussian((x, y), (centre, 0.1), (0.15, 0.2), height=400.0)
    outcome = fit_2d_region(data, RegionAxis("h", x), RegionAxis("k", y), background="constant",
                            seeds=(PeakSeed("p1", (0.97, 0.1)),))
    uncertainty = outcome.diagnostics.uncertainty
    if edge:  # the peak lies past the box: its centre rests on the h edge
        assert uncertainty.startswith(f"{CENTRE_AT_BOX_EDGE}: the centre of 'p1'"), uncertainty
        assert outcome.components[0].center[0].value == pytest.approx(1.0)
    else:  # inside, near the edge: an ordinary fit
        assert uncertainty == "available"
        assert outcome.components[0].center[0].value == pytest.approx(centre, abs=1e-3)
