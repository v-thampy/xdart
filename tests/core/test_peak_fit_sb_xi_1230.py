"""NEXT-1212-RSM-FITTING frozen rows S2, S3 and X4 (fit side), frozen on da0efc715 before any src edit.

His picks (2026-12-04): S/B "In Peak Fit everywhere (Recommended)" (fitted peak height / fitted background at that
peak's centre, every background component included); xi "xi = 1/kappa, plus HWHM (Recommended)" (a 1-D lineout:
1/HWHM in angstrom, only when the snapshot carries its metric, ``reciprocal_transform``, whose one column's norm is
the axis's inverse-angstrom scale; Int and Stitch never set it).
"""
import numpy as np
import pytest

from xrd_tools.analysis.display_fit_operations import run_displayed_peak_fit
from xrd_tools.analysis.fit_snapshot import FitAxis, FitInputKey, FitInputSnapshot
from xrd_tools.analysis.runner import DisplayedPeakFitAnalyzer
from tests.core.test_background_template_source import _peak_plan, _trace

X = np.linspace(1.0, 4.0, 601)


def _gauss(x, centre, height, sigma=0.03):
    return height * np.exp(-0.5 * ((x - centre) / sigma) ** 2)


def _snapshot(y, *, scale=None, unit="A^-1", name="q"):
    key = FitInputKey("lineout", "/data/lineout.nexus", "fp-lineout", 1)
    if scale is None:
        return FitInputSnapshot(key, (FitAxis(name, unit, X),), y)
    column = np.array([[0.6 * scale], [0.0], [0.8 * scale]])  # a column of norm ``scale``
    return FitInputSnapshot(key, (FitAxis(name, unit, X),), y, reciprocal_transform=column)


def _values(result):
    return dict(zip(result.parameter_names, result.parameter_values))


@pytest.mark.parametrize("background,curve", [
    ("constant", lambda x: 40.0 + 0.0 * x),
    ("linear", lambda x: 30.0 + 12.0 * x),
])
def test_s2_each_peak_gets_height_over_its_background_at_its_centre(background, curve):
    y = curve(X) + _gauss(X, 2.2, 500.0) + _gauss(X, 3.1, 120.0)
    # widths seeded: with a constant background the parent's start from measured widths loses the 3.1 peak (it fits
    # p1 at 2.348 with height 0; probe/s2_constant.txt), which no S/B implementation can repair
    outcome = DisplayedPeakFitAnalyzer({"model": "gaussian", "background": background, "sigma_init": 0.03}).analyze(
        _snapshot(y))
    assert outcome.ok, outcome.message
    values = _values(outcome.result)
    for index, (centre, height) in enumerate(((2.2, 500.0), (3.1, 120.0))):
        assert values[f"p{index}_sb"] == pytest.approx(height / curve(centre), rel=2e-3)
        assert outcome.params[f"sb_{index}"] == values[f"p{index}_sb"]
        stderr = dict(zip(outcome.result.parameter_names, outcome.result.parameter_stderr))[f"p{index}_sb"]
        assert stderr is None  # derived, as the table shows for a derived row without its own error
        background_at_centre = np.interp(values[f"p{index}_center"], X, outcome.result.background)
        assert values[f"p{index}_sb"] == pytest.approx(values[f"p{index}_height"] / background_at_centre, rel=1e-6)


def test_s2_a_template_background_counts_in_the_denominator():
    template = 25.0 + 10.0 * np.exp(-0.5 * ((X - 2.0) / 0.5) ** 2)
    y = 2.0 * template + _gauss(X, 2.2, 400.0)
    result = run_displayed_peak_fit(_peak_plan(_trace(X, y), model="gaussian", background="template",
                                               background_template=_trace(X, template)))
    assert result.code == "OK", result.message
    values = _values(result)
    expected = values["p0_height"] / np.interp(values["p0_center"], X, result.background)
    assert values["p0_sb"] == pytest.approx(expected, rel=1e-6)
    assert values["p0_sb"] == pytest.approx(400.0 / (2.0 * np.interp(2.2, X, template)), rel=5e-3)


def test_s2_split_pseudo_voigt_uses_peak_height_instead_of_area():
    # This peak has one height and different left and right half-widths.
    centre, height, background, fraction = 2.2, 400.0, 35.0, 0.3
    z = (X - centre) / np.where(X < centre, 0.03, 0.07)
    y = background + height * ((1 - fraction) * np.exp(-np.log(2) * z**2) + fraction / (1 + z**2))
    outcome = DisplayedPeakFitAnalyzer({"model": "split_pseudovoigt", "background": "constant"}).analyze(
        _snapshot(y))
    assert outcome.ok, outcome.message
    values = _values(outcome.result)
    assert values["p0_center"] == pytest.approx(centre)
    assert values["p0_fwhm"] == pytest.approx(0.10)
    assert values["p0_sb"] == pytest.approx(height / background)
    assert outcome.params["sb_0"] == values["p0_sb"]


@pytest.mark.parametrize("background,offset", [("none", 0.0), ("constant", -15.0)])
def test_s2_sb_is_absent_without_a_positive_background_at_the_centre(background, offset):
    y = offset + _gauss(X, 2.2, 500.0)
    outcome = DisplayedPeakFitAnalyzer({"model": "gaussian", "background": background}).analyze(_snapshot(y))
    assert outcome.ok, outcome.message
    assert "p0_sb" not in outcome.result.parameter_names and "sb_0" not in outcome.params


def test_s3_guard_every_other_row_keeps_its_name_order_and_value():
    y = 40.0 + _gauss(X, 2.2, 500.0)
    result = DisplayedPeakFitAnalyzer({"model": "gaussian", "background": "constant"}).analyze(_snapshot(y)).result
    names = [name for name in result.parameter_names if not name.endswith(("_sb", "_xi", "_hwhm_q"))]
    assert names == ["bg_c", "p0_amplitude", "p0_center", "p0_sigma", "p0_fwhm", "p0_height"]  # as on da0efc715
    values = _values(result)
    assert values["p0_center"] == pytest.approx(2.2, abs=1e-6)
    assert values["p0_height"] == pytest.approx(500.0, rel=1e-6)


@pytest.mark.parametrize("model", ["gaussian", "lorentzian", "pseudovoigt", "split_pseudovoigt"])
def test_x4_a_lineout_with_a_scale_gets_xi_as_one_over_the_hwhm_in_angstrom(model):
    scale = 0.2435  # A^-1 per r.l.u. along this axis
    y = 40.0 + _gauss(X, 2.2, 500.0, sigma=0.02)
    outcome = DisplayedPeakFitAnalyzer({"model": model, "background": "constant"}).analyze(
        _snapshot(y, scale=scale, unit="r.l.u.", name="l"))
    assert outcome.ok, outcome.message
    values = _values(outcome.result)
    hwhm_q = values["p0_fwhm"] * scale / 2.0
    assert values["p0_hwhm_q"] == pytest.approx(hwhm_q, rel=1e-9)
    assert values["p0_xi"] == pytest.approx(1.0 / hwhm_q, rel=1e-9)
    assert outcome.params["xi_0"] == values["p0_xi"]
    assert outcome.result.parameter_names.index("p0_xi") > outcome.result.parameter_names.index("p0_fwhm")


def test_x4_int_and_stitch_traces_carry_no_scale_and_show_no_xi():
    y = 40.0 + _gauss(X, 2.2, 500.0)
    outcome = DisplayedPeakFitAnalyzer({"model": "lorentzian", "background": "constant"}).analyze(_snapshot(y))
    assert not any(name.endswith(("_xi", "_hwhm_q")) for name in outcome.result.parameter_names)
    assert _snapshot(y).reciprocal_transform is None
