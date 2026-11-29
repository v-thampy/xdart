"""GI-CORRECTIONS-1222 stage 4 (C3): refraction in Int (DESIGN §3.5; rows R2, R3, R4, R6, R8).

A film of index 1 - δ + iβ maps each admitted pixel's normal component to k0 [Re q1(αi) + Re q1(αf)], with
q1(α) = sqrt(sin²α - 2δ + 2iβ) on the passive branch (the field core's q; the exact n² form differs at order δ²), the
signed in-plane component kept and |q|' and χ_GI' formed from both. k0 is the frame's mapping wavelength's. Only the
admitted side of the horizon enters a refracted output; q_ip and the measured exit angles are not refracted.

The independent oracle derives each pixel's physical exit sine from its position vector and the documented sample
normal n = (-sin θ cos t, -sin t, cos θ cos t) (beam, horizontal, vertical; after the orientation map), and the
refracted normal component with complex arithmetic.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from tests.core.test_gi_int_stack import CXRO_HFO2, CXRO_SI, SHAPE, _arrays, _fiber, _image, _plan, _reduced, _scan

THETA = 0.2
ZERO = (0.0, 0.0)


def _typed(delta, beta):
    from tests.core.test_gi_int_stack import _typed as typed
    return typed(delta, beta)


def _refraction(delta, beta, **kw):
    from xrd_tools.corrections.grazing import GICorrections
    return GICorrections(film=_typed(delta, beta), refraction=True, **kw)


def _pose(tilt_deg=0.0, orientation=1):
    return dict(incident_angle=math.radians(THETA), tilt_angle=math.radians(tilt_deg), sample_orientation=orientation)


def _stock(fi, name, pose):
    import pyFAI.units as U
    return np.asarray(fi.array_from_unit(SHAPE, "center", U.get_unit_fiber(name, **pose), scale=True))


def _private(fi, unit, pose):
    unit.incident_angle, unit.tilt_angle, unit.sample_orientation = (
        pose["incident_angle"], pose["tilt_angle"], pose["sample_orientation"])
    return np.asarray(fi.array_from_unit(SHAPE, "center", unit, scale=True))


def _exit_sine(fi, pose):
    """The physical exit sine of each pixel centre, from its position vector and the documented sample normal."""
    from xrd_tools.integrate.gid import _oriented_detector_xy
    th, t = pose["incident_angle"], pose["tilt_angle"]
    pos = fi.position_array(SHAPE, corners=False)
    x, y, z = pos[..., 2], pos[..., 1], pos[..., 0]
    xo, yo = _oriented_detector_xy(x, y, pose["sample_orientation"])
    r = np.sqrt(x * x + y * y + z * z)
    return (z * (-math.sin(th) * math.cos(t)) + xo * (-math.sin(t)) + yo * (math.cos(th) * math.cos(t))) / r


def _horizon(fi, pose):
    return _exit_sine(fi, pose) <= 0.0


# ---------------------------------------------------------------------------- R3: the kernel

def test_r3_the_kernel_is_re_q1_and_reproduces_the_design_s_shifts():
    """F: Re q1 in real arithmetic equals the complex passive root over a grid through the critical angle; δ = β = 0
    returns sin α exactly; at both angles 5° the relative q_oop shift is -6.44e-4 for Si and -1.99e-3 for HfO2 at
    10 keV (DESIGN §3.5)."""
    from xrd_tools.corrections.grazing import refracted_normal_sine
    s = np.sin(np.radians(np.linspace(1e-4, 8.0, 4001)))
    for delta, beta in (CXRO_SI, CXRO_HFO2):
        exact = np.real(np.sqrt(s * s - 2.0 * delta + 2j * beta))
        np.testing.assert_allclose(refracted_normal_sine(s, delta, beta), exact, rtol=1e-12, atol=1e-16)
    assert np.array_equal(refracted_normal_sine(s, 0.0, 0.0), s)
    five = math.sin(math.radians(5.0))
    for (delta, beta), shift in ((CXRO_SI, -6.44e-4), (CXRO_HFO2, -1.99e-3)):
        relative = 2.0 * (float(refracted_normal_sine(five, delta, beta)) - five) / (2.0 * five)
        assert relative == pytest.approx(shift, rel=5e-3)


# ---------------------------------------------------------------------------- R2: zero optics are the measured ones

@pytest.mark.parametrize("tilt, orientation", [(0.0, 1), (3.0, 1), (-2.0, 2)])
def test_r2_zero_optics_coordinates_are_the_measured_ones(tilt, orientation):
    """F: at δ = β = 0 the refracted q_oop', |q|' and χ_GI' equal the measured coordinates on the admitted half
    (atol 1e-12 in coordinate units)."""
    from xrd_tools.integrate.gid import refracted_fiber_units
    scan = _scan((THETA,))
    fi = _fiber(scan, THETA, tilt, orientation)
    pose = _pose(tilt, orientation)
    admitted = ~_horizon(fi, pose)
    units = refracted_fiber_units(*ZERO)
    for private, stock in ((units.q_oop, "qoop_A^-1"), (units.q_total, "qtot_A^-1"), (units.chi_gi, "chigi_deg")):
        np.testing.assert_allclose(_private(fi, private, pose)[admitted], _stock(fi, stock, pose)[admitted],
                                   rtol=0, atol=1e-12, err_msg=stock)


@pytest.mark.parametrize("mode_1d, mode_2d, chi_window, rtol", [
    ("q_oop", "qip_qoop", None, 0.0),
    ("q_total", "q_chi", (-65.0, 65.0), 0.0),
    ("chi_gi", "qip_qoop", None, 0.0),
    ("q_total", "q_chi", None, 1e-6),  # full χ: the fiber path, not the measured fast path's engine
])
def test_r2_zero_optics_refracted_outputs_are_the_measured_ones_on_the_admitted_half(mode_1d, mode_2d, chi_window, rtol):
    """F: refraction with δ = β = 0 reduces each refracted output exactly as the measured reduction does with the
    horizon masked (full-χ q_total within 1e-6: a different pyFAI engine), the axes equal."""
    scan = _scan((THETA,))
    fi = _fiber(scan, THETA)
    horizon = _horizon(fi, _pose())
    measured = _reduced(replace(_plan(mode_1d, mode_2d, chi_window=chi_window), mask=horizon), _scan((THETA,)))
    refracted = _reduced(_plan(mode_1d, mode_2d, chi_window=chi_window, gi_corrections=_refraction(*ZERO)), scan)
    one, two = _arrays(refracted[0]), _arrays(measured[0])
    for key in ("1d", "2d"):
        assert np.array_equal(np.isnan(one[key]), np.isnan(two[key])), key
        np.testing.assert_allclose(one[key], two[key], rtol=rtol, atol=0, equal_nan=True, err_msg=key)
    np.testing.assert_array_equal(one["1d_axis"], two["1d_axis"])
    for index in (0, 1):
        np.testing.assert_array_equal(one["2d_axes"][index], two["2d_axes"][index])


# ---------------------------------------------------------------------------- R3: an independent vector oracle

@pytest.mark.parametrize("optics", [CXRO_HFO2, CXRO_SI], ids=["HfO2", "Si"])
@pytest.mark.parametrize("tilt", [0.0, 3.0])
def test_r3_refracted_coordinates_match_a_vector_oracle(optics, tilt):
    """F: q_oop', |q|' and signed χ_GI' equal the oracle's on every admitted pixel, both signs of q_ip and the
    near-horizon rows included; the shift is checked negative only where β² < 2δ sin²α holds on both legs."""
    from xrd_tools.integrate.gid import refracted_fiber_units
    delta, beta = optics
    scan = _scan((THETA,))
    fi = _fiber(scan, THETA, tilt)
    pose = _pose(tilt)
    sf = _exit_sine(fi, pose)
    admitted = sf > 0.0
    k0 = 2.0 * math.pi / (fi.wavelength * 1e10)  # per Angstrom, from the mapping wavelength
    si = math.sin(pose["incident_angle"]) * math.cos(pose["tilt_angle"])

    def q1(s):
        return np.real(np.sqrt(np.asarray(s, dtype=complex) ** 2 - 2.0 * delta + 2j * beta))

    qip = _stock(fi, "qip_A^-1", pose)
    qoop_oracle = k0 * (q1(si) + q1(sf))
    units = refracted_fiber_units(delta, beta)
    qoop = _private(fi, units.q_oop, pose)
    qtot = _private(fi, units.q_total, pose)
    chi = _private(fi, units.chi_gi, pose)
    np.testing.assert_allclose(qoop[admitted], qoop_oracle[admitted], rtol=0, atol=1e-11)
    np.testing.assert_allclose(qtot[admitted], np.hypot(qip, qoop_oracle)[admitted], rtol=0, atol=1e-11)
    np.testing.assert_allclose(chi[admitted], np.degrees(np.arctan2(qip, qoop_oracle))[admitted], rtol=0, atol=1e-9)
    assert np.any(qip[admitted] > 0) and np.any(qip[admitted] < 0)
    near = admitted & (sf < 1e-3)
    assert np.any(near) and np.all(np.isfinite(qoop[near]))
    measured = _stock(fi, "qoop_A^-1", pose)
    both = admitted & (beta ** 2 < 2.0 * delta * sf ** 2) & (beta ** 2 < 2.0 * delta * si ** 2)
    assert np.any(both) and np.all(qoop[both] < measured[both])


# ---------------------------------------------------------------------------- R8: the optics digest and canonical labels

def test_r8_the_optics_digest_joins_each_unit_s_space_and_saved_labels_stay_canonical():
    """F: each refracted unit carries an optics digest before its units suffix, inside pyFAI's Unit.space; two optics
    at the same geometry and wavelength give distinct arrays; the reduced results keep the measured unit labels."""
    from xrd_tools.integrate.gid import refracted_fiber_units
    scan = _scan((THETA,))
    fi = _fiber(scan, THETA)
    pose = _pose()
    hfo2, si = refracted_fiber_units(*CXRO_HFO2), refracted_fiber_units(*CXRO_SI)
    for unit in (*hfo2, *si):
        assert unit.space != unit.name and unit.name.startswith(unit.space + "_")
    assert {unit.space for unit in hfo2}.isdisjoint({unit.space for unit in si})
    assert refracted_fiber_units(*CXRO_HFO2).q_oop.space == hfo2.q_oop.space  # the digest is the optics'
    assert not np.array_equal(_private(fi, hfo2.q_oop, pose), _private(fi, si.q_oop, pose))
    for mode_1d, mode_2d, window in (("q_oop", "qip_qoop", None), ("q_total", "q_chi", (-65.0, 65.0)),
                                     ("q_total", "q_chi", None), ("chi_gi", "qip_qoop", None)):
        plan = _plan(mode_1d, mode_2d, chi_window=window)
        measured = _reduced(plan, _scan((THETA,)))[0]
        refracted = _reduced(replace(plan, gi_corrections=_refraction(*CXRO_HFO2)), _scan((THETA,)))[0]
        assert refracted.result_1d.unit == measured.result_1d.unit, mode_1d
        assert refracted.result_2d.unit == measured.result_2d.unit, mode_2d
        assert refracted.result_2d.azimuthal_unit == measured.result_2d.azimuthal_unit, mode_2d


# ---------------------------------------------------------------------------- R4: counts move between bins, totals kept

def test_r4_refraction_moves_counts_between_bins_and_keeps_their_totals():
    """F: with every admitted pixel inside the ranges, the refracted and the measured (horizon-masked) maps hold the
    same total signal, normalization and count; refraction only moves pixels between bins."""
    from xrd_tools.integrate.gid import refracted_fiber_units
    scan = _scan((THETA,))
    fi = _fiber(scan, THETA)
    pose = _pose()
    horizon = _horizon(fi, pose)
    units = refracted_fiber_units(*CXRO_HFO2)
    kw = dict(method=("no", "histogram", "cython"), correctSolidAngle=True, polarization_factor=0.99, mask=horizon,
              **pose)
    image = _image(0)
    pairs = (((units.q_total, units.chi_gi), ("qtot_A^-1", "chigi_deg"), (0.0, 6.0), (-180.0, 180.0)),
             (("qip_A^-1", units.q_oop), ("qip_A^-1", "qoop_A^-1"), (-6.0, 6.0), (-1.0, 6.0)))
    for (ip_r, oop_r), (ip_m, oop_m), ip_range, oop_range in pairs:
        refracted = fi.integrate2d_fiber(image, npt_ip=60, unit_ip=ip_r, ip_range=ip_range, npt_oop=50,
                                         unit_oop=oop_r, oop_range=oop_range, **kw)
        measured = fi.integrate2d_fiber(image, npt_ip=60, unit_ip=ip_m, ip_range=ip_range, npt_oop=50,
                                        unit_oop=oop_m, oop_range=oop_range, **kw)
        # the same pixels on both sides (pyFAI counts about 1.4 % fewer pixels than it is given in any fiber map of
        # this geometry, refraction or not, horizon or not: the same pixels on both sides)
        assert int(np.sum(refracted.count)) == int(np.sum(measured.count)) > 0.95 * int(np.sum(~horizon))
        for name in ("sum_signal", "_sum_normalization"):
            np.testing.assert_allclose(np.sum(getattr(refracted, name)), np.sum(getattr(measured, name)), rtol=1e-12)
        assert not np.array_equal(refracted.count, measured.count)  # the counts did move


# ---------------------------------------------------------------------------- R6: refraction alone leaves the others

def test_r6_refraction_alone_leaves_q_ip_and_the_exit_angles_measured_and_says_why():
    """F/P: with refraction alone, the q_ip and exit-angle outputs equal the measured ones bit for bit, below the
    horizon included, and record why they are not refracted; a refracted output records its coordinates."""
    spec = _refraction(*CXRO_HFO2)
    for mode_1d, mode_2d, note_1d, note_2d in (
            ("q_ip", "exit_angles", "refraction does not change q_ip", "measured angles; refraction not applied"),
            ("exit_angle", "qip_qoop", "measured angles; refraction not applied", "refracted")):
        plan = _plan(mode_1d, mode_2d)
        measured = _reduced(plan, _scan((THETA,)))[0]
        refracted = _reduced(replace(plan, gi_corrections=spec), _scan((THETA,)))[0]
        outputs = refracted.gi_corrections["outputs"]
        assert outputs["1d"]["coordinates"] == note_1d and outputs["2d"]["coordinates"] == note_2d
        assert outputs["1d"]["refraction"] is False and outputs["1d"]["horizon_excluded"] is False
        np.testing.assert_array_equal(refracted.result_1d.intensity, measured.result_1d.intensity)
        np.testing.assert_array_equal(refracted.result_1d.radial, measured.result_1d.radial)
        if note_2d != "refracted":
            np.testing.assert_array_equal(refracted.result_2d.intensity, measured.result_2d.intensity)
        else:
            assert outputs["2d"]["refraction"] is True and outputs["2d"]["horizon_excluded"] is True


# ---------------------------------------------------------------------------- R7: uncertainty and support

@pytest.mark.parametrize("mode_1d, window", [("q_total", None), ("q_total", (-65.0, 65.0)), ("q_oop", None),
                                             ("chi_gi", None)])
@pytest.mark.parametrize("model", ["poisson", "azimuthal"])
def test_r7_the_sigma_rule_follows_refraction(mode_1d, window, model):
    """F/P: the plan's sigma predicate equals each producer's output with refraction on and off; the measured full-χ
    q_total keeps its sigma (P) and the refracted one, on the fiber path, has none (F)."""
    from xrd_tools.reduction.core import result_1d_has_sigma
    base = _plan(mode_1d, "qip_qoop", chi_window=window)
    # the production backend: pyFAI's numpy histogram ("no") cannot assess azimuthal variance on any path
    base = replace(base, gi=replace(base.gi, method="cython"),
                   integration_1d=replace(base.integration_1d, error_model=model))
    for spec in (None, _refraction(*CXRO_HFO2)):
        plan = base if spec is None else replace(base, gi_corrections=spec)
        result = _reduced(plan, _scan((THETA,)))[0].result_1d
        assert (result.sigma is not None) is result_1d_has_sigma(plan), (mode_1d, window, spec is not None)
        if mode_1d == "q_total" and window is None:
            assert (result.sigma is not None) is (spec is None)


def test_r7_a_refracted_q_total_records_support_unavailable():
    """F: with coverage recording on, a refracted q_total records support unavailable (refracted projection), while a
    corrected but unrefracted q_total keeps its measured support."""
    from xrd_tools.analysis.angular_support import AngularSupportPolicy
    from xrd_tools.core.angular_support import REASON_TEXT, SupportReason
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    from xrd_tools.reduction import run_reduction
    plan = _plan("q_total", "q_chi")
    support = {}
    for name, spec in (("refracted", _refraction(*CXRO_HFO2)),
                       ("footprint", GICorrections(footprint=Footprint("unbounded")))):
        result = run_reduction(replace(plan, gi_corrections=spec), _scan((THETA,)), execution="chunked",
                               executor=False, angular_support=AngularSupportPolicy(enabled=True))
        assert not result.failed, result.error
        support[name] = result.frames[0].angular_support_1d
    assert support["refracted"].reason is SupportReason.REFRACTED_PROJECTION and not support["refracted"].available
    assert REASON_TEXT[SupportReason.REFRACTED_PROJECTION]
    assert support["footprint"].available


# ---------------------------------------------------------------------------- R5: never twice (Strain's estimate)

def test_r5_strain_gives_no_second_refraction_to_a_refracted_map(tmp_path):
    """F: a saved GI q-χ map whose applied state says refracted reaches Strain marked so, and its refraction
    estimate is skipped with a named notice; the same map without the mark keeps the existing estimate (P)."""
    import h5py
    from tests.core.test_strain_analysis_128 import _polar_map, _receipt, _saved_polar_views
    from xrd_tools.analysis.plans import REFRACTION_ALREADY_CORRECTED, StrainPlan, run_strain
    from xrd_tools.analysis.runner import strain_input_from_view
    from xrd_tools.io.frame_view import read_frame_views
    from xrd_tools.io.gi_record import GI_APPLIED_ATTR, applied_state_text
    maps = [(0.4, _polar_map())]
    path, views, wavelength_m = _saved_polar_views(tmp_path, maps, 0.97625e-10)
    plain = strain_input_from_view(views[0], receipt=_receipt(path, views[0].label), wavelength_m=wavelength_m)
    assert plain.metadata["refracted"] is False
    spec = _refraction(*CXRO_HFO2)
    applied = {"footprint": "off", "fresnel": False, "absorption": False, "refraction": True, "horizon_excluded": True,
               "coordinates": "refracted"}
    with h5py.File(path, "r+") as handle:
        handle["entry/integrated_2d"].attrs[GI_APPLIED_ATTR] = applied_state_text(applied, spec)
    (view,) = read_frame_views(path, [views[0].label], include_thumbnail=False)
    assert view.extra["gi_coordinates_2d"] == "refracted"
    marked = strain_input_from_view(view, receipt=_receipt(path, view.label), wavelength_m=wavelength_m)
    assert marked.metadata["refracted"] is True
    with h5py.File(path, "r+") as handle:  # a malformed state still opens, and is never refracted again
        handle["entry/integrated_2d"].attrs[GI_APPLIED_ATTR] = "{not json"
    (broken,) = read_frame_views(path, [views[0].label], include_thumbnail=False)
    assert broken.extra["gi_coordinates_2d"] == "unreadable"
    assert strain_input_from_view(broken, receipt=_receipt(path, broken.label),
                                  wavelength_m=wavelength_m).metadata["refracted"] is True
    plan = StrainPlan(q_range=(3.0, 3.48), chi_range=(15.0, 85.0), chi_width=10.0, n_sectors=7, material="Si")
    for inp, expected in ((plain, False), (marked, True)):
        result = run_strain(plan, inp.metadata["result_2d"], incident_angle_deg=inp.metadata["incident_angle_deg"],
                            energy_eV=inp.metadata["energy_eV"], refracted=inp.metadata["refracted"])
        estimate = result.payload.refraction
        assert (estimate.notice == REFRACTION_ALREADY_CORRECTED) is expected
        assert (estimate.slope is None) is expected  # the unmarked map keeps its estimate
        assert result.provenance["refracted_source"] is expected


# ---------------------------------------------------------------------------- workers

@pytest.mark.parametrize("mode_1d, mode_2d", [("q_total", "q_chi"), ("q_oop", "qip_qoop")])
def test_a_refracted_theta_scan_reduces_alike_on_four_workers(mode_1d, mode_2d):
    """F: the refracted units compile and evaluate pyFAI's numexpr stock units inside worker threads; a twelve-pose
    scan on four workers gives exactly the one-worker result, frame by frame."""
    from xrd_tools.reduction import run_reduction
    angles = tuple(0.12 + 0.02 * k for k in range(12))
    plan = _plan(mode_1d, mode_2d, gi_corrections=_refraction(*CXRO_HFO2))
    results = {}
    for workers in (1, 4):
        result = run_reduction(plan, _scan(angles), executor=workers)
        assert not result.failed, result.error
        results[workers] = result.frames
    assert sorted(results[1]) == sorted(results[4]) == list(range(len(angles)))  # frames by index
    for index in results[1]:
        one, four = results[1][index], results[4][index]
        np.testing.assert_array_equal(one.result_1d.intensity, four.result_1d.intensity)
        np.testing.assert_array_equal(one.result_2d.intensity, four.result_2d.intensity)
