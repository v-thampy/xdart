"""GI-CORRECTIONS-1222 stage 2a: Int's grazing-incidence intensity stack through the real reduction.

Frozen oracle rows I1-I5, I10-I12, I15 (DESIGN.md v2.1, section 10), the intensity half (refraction rows are stage 4).
Every row drives ``run_reduction`` with real pyFAI on a Pilatus 100k geometry. The independent reference is the same
reduction with corrections off and the factors composed by hand from the stage-1 kernels: the user flat times G,
the horizon in the mask, the normalization times the footprint. Explicit ranges keep both runs on the same bins.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from xrd_tools.core.containers import PONI
from xrd_tools.integrate.calibration import poni_to_integrator
from xrd_tools.reduction import Frame, GIMode, Integration1DPlan, Integration2DPlan, ReductionPlan, Scan, run_reduction

SHAPE = (195, 487)
WAVELENGTH = 1.0e-10
ENERGY_EV = 1.239841984e-6 / WAVELENGTH
CXRO_SI = (4.88892465e-06, 7.37899413e-08)
CXRO_HFO2 = (1.51052745e-05, 1.90960441e-06)
MODES_1D = ("q_total", "q_ip", "q_oop", "exit_angle", "chi_gi")
MODES_2D = ("qip_qoop", "q_chi", "exit_angles")
RANGES_1D = {"q_total": (0.2, 3.0), "q_ip": (-3.0, 3.0), "q_oop": (0.0, 3.0), "exit_angle": (-1.0, 12.0),
             "chi_gi": (-80.0, 80.0)}


def _image(index: int) -> np.ndarray:
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    rng = np.random.default_rng(11 + index)
    return (50 + 40 * np.sin(xx / 9.0 + index) + 30 * np.cos(yy / 7.0) + rng.poisson(5, SHAPE)).astype(float)


def _scan(angles=(0.2,), images=None, metadata=None) -> Scan:
    poni = PONI(dist=0.15, poni1=0.012, poni2=0.04, wavelength=WAVELENGTH, detector="Pilatus100k")
    frames = []
    for index, angle in enumerate(angles):
        meta = {"th": angle}
        if metadata is not None:
            meta.update(metadata[index])
        image = _image(index) if images is None else images[index]
        frames.append(Frame(index, image=np.array(image, dtype=float), metadata=meta))
    return Scan("gi", frames, poni=poni, integrator=poni_to_integrator(poni))


def _typed(delta, beta):
    from xrd_tools.corrections.optics import OpticalMaterial
    return OpticalMaterial(delta=delta, beta=beta, reference_energy_eV=ENERGY_EV)


def _spec(**kw):
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    defaults = dict(film=_typed(*CXRO_HFO2), film_thickness_m=20e-9, substrate=_typed(*CXRO_SI),
                    footprint=Footprint("off"), fresnel=True, absorption=True)
    defaults.update(kw)
    return GICorrections(**defaults)


def _plan(mode_1d="q_oop", mode_2d="qip_qoop", *, tilt=0.0, orientation=1, gi_corrections=None,
          chi_window=None, **kw):
    p1 = Integration1DPlan(npt=40, unit={"q_total": "q_A^-1"}.get(mode_1d, "q_A^-1"),
                           radial_range=RANGES_1D.get(mode_1d), azimuth_range=chi_window)
    if mode_1d == "chi_gi":
        p1 = Integration1DPlan(npt=40, unit="chigi_deg", radial_range=(0.5, 3.0), azimuth_range=(-80.0, 80.0))
    p2 = Integration2DPlan(npt_rad=30, npt_azim=24, unit="qip_A^-1" if mode_2d == "qip_qoop" else "q_A^-1",
                           radial_range=(-3.0, 3.0) if mode_2d == "qip_qoop" else (0.2, 3.0),
                           azimuth_range=(0.0, 3.0) if mode_2d == "qip_qoop" else (-80.0, 80.0))
    if mode_2d == "exit_angles":
        p2 = Integration2DPlan(npt_rad=30, npt_azim=24, unit="q_A^-1", radial_range=(-10.0, 10.0),
                               azimuth_range=(-1.0, 12.0))
    plan = ReductionPlan(integration_1d=p1, integration_2d=p2,
                         gi=GIMode(incidence_motor="th", mode_1d=mode_1d, mode_2d=mode_2d, method="no",
                                   tilt_angle=tilt, sample_orientation=orientation), **kw)
    if gi_corrections is not None:
        plan = replace(plan, gi_corrections=gi_corrections)
    return plan


def _fiber(scan, theta_deg, tilt_deg=0.0, orientation=1):
    from xrd_tools.integrate.gid import _fiber_from_integrator
    return _fiber_from_integrator(scan.integrator, incident_angle=theta_deg, tilt_angle=tilt_deg,
                                  sample_orientation=orientation)


def _hand_terms(scan, theta_deg, spec, tilt_deg=0.0, orientation=1):
    """G, the horizon and f for one frame, composed from the stage-1 kernels, outside the reduction."""
    import pyFAI.units as U
    from xrd_tools.corrections.grazing import film_field_factor, physical_exit_from_qoop, physical_incidence
    from xrd_tools.corrections.optics import optical_constants
    fi = _fiber(scan, theta_deg, tilt_deg, orientation)
    theta, tilt = np.radians(theta_deg), np.radians(tilt_deg)
    unit = U.get_unit_fiber("qoop_A^-1", incident_angle=theta, tilt_angle=tilt, sample_orientation=orientation)
    fi.reset_integrator(theta, tilt, orientation)
    q_oop = np.asarray(fi.array_from_unit(SHAPE, "center", unit), dtype=float)
    exit_angle = physical_exit_from_qoop(q_oop, theta_rad=theta, tilt_rad=tilt, wavelength_m=fi.wavelength)
    horizon = exit_angle <= 0.0
    ai = physical_incidence(theta, tilt)
    g = np.ones(SHAPE)
    if spec.fresnel or spec.absorption:
        film = optical_constants(spec.film, ENERGY_EV)
        sub = None if spec.substrate is None else optical_constants(spec.substrate, ENERGY_EV)
        g[~horizon] = film_field_factor(ai, exit_angle[~horizon], film=film, thickness_m=spec.film_thickness_m,
                                        substrate=sub, fresnel=spec.fresnel, absorption=spec.absorption)
    f = 1.0
    if spec.footprint.model == "unbounded":
        f = 1.0 / np.sin(ai)
    elif spec.footprint.model == "finite":  # the closed forms, written out (DESIGN §3.4)
        import math  # noqa: PLC0415
        h, length, s = spec.footprint.beam_height_m, spec.footprint.sample_length_m, float(np.sin(ai))
        f = (min(1.0 / s, length / h) if spec.footprint.profile == "top_hat"
             else math.erf(length * s * math.sqrt(math.log(2.0)) / h) / s)
    return g, horizon, f


def _reduced(plan, scan):
    result = run_reduction(plan, scan, executor=1)
    assert not result.failed, result.error
    return result.frames


def _arrays(reduction):
    out = {"1d": np.asarray(reduction.result_1d.intensity), "2d": np.asarray(reduction.result_2d.intensity)}
    out["1d_axis"] = np.asarray(reduction.result_1d.radial)
    out["2d_axes"] = (np.asarray(reduction.result_2d.radial), np.asarray(reduction.result_2d.azimuthal))
    return out


def _assert_same(a, b, rtol):
    for key in ("1d", "2d"):
        x, y = a[key], b[key]
        assert np.array_equal(np.isnan(x), np.isnan(y)), key
        np.testing.assert_allclose(x[~np.isnan(x)], y[~np.isnan(y)], rtol=rtol, atol=0, err_msg=key)
    np.testing.assert_array_equal(a["1d_axis"], b["1d_axis"])
    np.testing.assert_array_equal(a["2d_axes"][0], b["2d_axes"][0])
    np.testing.assert_array_equal(a["2d_axes"][1], b["2d_axes"][1])


# ---------------------------------------------------------------------------- I1: off is no correction science
# The baseline-export half of I1 (P: the parent's normalized record tree equals the candidate's with corrections off)
# runs at the record level in stage 2b; here an inactive spec must be exactly no spec.

@pytest.mark.parametrize("mode_1d, mode_2d", [("q_oop", "qip_qoop"), ("q_ip", "q_chi"), ("exit_angle", "exit_angles"),
                                              ("chi_gi", "qip_qoop"), ("q_total", "q_chi")])
def test_i1_an_inactive_spec_is_exactly_no_correction(mode_1d, mode_2d):
    from xrd_tools.corrections.grazing import GICorrections
    inactive = GICorrections(film=_typed(*CXRO_HFO2), film_thickness_m=20e-9)  # optics given, every factor off
    plan = _plan(mode_1d, mode_2d, gi_corrections=inactive)
    assert plan.gi_corrections is None
    plain = _reduced(_plan(mode_1d, mode_2d), _scan((0.15, 0.22)))
    off = _reduced(plan, _scan((0.15, 0.22)))
    for index in (0, 1):
        assert off[index].gi_corrections is None
        _assert_same(_arrays(off[index]), _arrays(plain[index]), rtol=0)


# ---------------------------------------------------------------------------- I2: the footprint alone

_GI_PRODUCERS = (
    ("q_oop", "qip_qoop", None),
    ("q_ip", "q_chi", None),
    ("exit_angle", "exit_angles", None),
    ("chi_gi", "qip_qoop", None),
    ("q_total", "q_chi", None),
    ("q_total", "q_chi", (-65.0, 65.0)),
)


@pytest.mark.parametrize("mode_1d, mode_2d, chi_window", _GI_PRODUCERS)
@pytest.mark.parametrize("monitor", [False, True])
def test_i2_unbounded_footprint_scales_each_frame_by_sin_alpha_i(mode_1d, mode_2d, chi_window, monitor):
    from xrd_tools.corrections.grazing import Footprint, GICorrections, physical_incidence
    angles = (0.12, 0.2, 0.31)
    meta = [{"i0": 1000.0 + 50 * i} for i in range(3)] if monitor else None
    scan = _scan(angles, metadata=meta)
    plan_off = _plan(mode_1d, mode_2d, chi_window=chi_window)
    if monitor:
        plan_off = replace(plan_off, integration_1d=replace(plan_off.integration_1d, monitor_key="i0"),
                           integration_2d=replace(plan_off.integration_2d, monitor_key="i0"))
    spec = GICorrections(footprint=Footprint("unbounded"))
    off = _reduced(plan_off, scan)
    on = _reduced(replace(plan_off, gi_corrections=spec), _scan(angles, metadata=meta))
    for index, angle in enumerate(angles):
        expected = _arrays(off[index])
        assert np.any(np.isfinite(expected["1d"]))
        scale = np.sin(physical_incidence(np.radians(angle), 0.0))
        expected["1d"] = expected["1d"] * scale
        expected["2d"] = expected["2d"] * scale
        _assert_same(_arrays(on[index]), expected, rtol=1e-6)


# ---------------------------------------------------------------------------- I3, I5: G once, per pixel, in Σnorm

@pytest.mark.parametrize("mode_1d, mode_2d, chi_window", _GI_PRODUCERS)
@pytest.mark.parametrize("user_flat", [False, True])
def test_i3_optical_factor_composes_once_into_the_normalization(mode_1d, mode_2d, chi_window, user_flat):
    from xrd_tools.corrections.grazing import Footprint
    theta = 0.24
    spec = _spec(footprint=Footprint("unbounded"))
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    flat = (0.8 + 0.4 * np.sin(xx / 13.0) * np.cos(yy / 17.0)) if user_flat else None
    plan = _plan(mode_1d, mode_2d, flat=flat, chi_window=chi_window)
    scan = _scan((theta,))
    corrected = _reduced(replace(plan, gi_corrections=spec), scan)
    g, horizon, f = _hand_terms(scan, theta, spec)
    composed = g if flat is None else flat * g
    reference_plan = replace(plan, flat=composed, mask=horizon)
    reference_scan = _scan((theta,))
    reference_scan.frames[0].normalization_factor = f
    reference = _reduced(reference_plan, reference_scan)
    assert np.any(np.isfinite(_arrays(reference[0])["1d"]))
    # G is a float32 map (the memory budget); pyFAI works in float32, so the composed flat agrees to ~1e-7
    _assert_same(_arrays(corrected[0]), _arrays(reference[0]), rtol=1e-6)
    if flat is not None:  # the persisted user flat is the user's, unchanged
        np.testing.assert_array_equal(plan.flat, 0.8 + 0.4 * np.sin(xx / 13.0) * np.cos(yy / 17.0))


def test_i5_normalization_precedence_dark_background_and_flat_cutoff():
    from xrd_tools.corrections.grazing import Footprint
    theta = 0.24
    spec = _spec(footprint=Footprint("unbounded"))
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    flat = 0.8 + 0.4 * np.sin(xx / 13.0)
    flat[5:9, 10:20] = np.nan  # flat-cutoff pixels are NaN in an admitted flat
    dark = np.full(SHAPE, 3.0)
    p1 = Integration1DPlan(npt=40, radial_range=None, azimuth_range=(0.0, 3.0), extra={"normalization_factor": 7.0})
    plan = replace(_plan("q_oop", "qip_qoop", flat=flat, dark=dark), integration_1d=p1)
    scan = _scan((theta,), metadata=[{"i0": 900.0}])
    plan = replace(plan, integration_2d=replace(plan.integration_2d, monitor_key="i0"))
    corrected = _reduced(replace(plan, gi_corrections=spec), scan)
    g, horizon, f = _hand_terms(scan, theta, spec)
    p1_ref = replace(p1, extra={"normalization_factor": 7.0 * f})
    reference_plan = replace(plan, integration_1d=p1_ref, flat=flat * g, mask=horizon)
    reference_scan = _scan((theta,), metadata=[{"i0": 900.0 * f}])
    reference = _reduced(reference_plan, reference_scan)
    _assert_same(_arrays(corrected[0]), _arrays(reference[0]), rtol=1e-6)


# ---------------------------------------------------------------------------- I4: which pixels each factor admits

def test_i4_the_horizon_is_excluded_only_with_an_optical_factor():
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    theta = 0.24
    scan = _scan((theta,))
    _g, horizon, _f = _hand_terms(scan, theta, _spec())
    assert horizon.any() and (~horizon).any()
    noisy = _image(0)
    noisy[horizon] = 1.0e9  # anything below the horizon
    for spec, excluded in ((_spec(), True), (GICorrections(footprint=Footprint("unbounded")), False)):
        clean_run = _arrays(_reduced(_plan("q_oop", "q_chi", gi_corrections=spec), _scan((theta,)))[0])
        noisy_run = _arrays(_reduced(_plan("q_oop", "q_chi", gi_corrections=spec), _scan((theta,), images=[noisy]))[0])
        same = all(np.array_equal(clean_run[k], noisy_run[k], equal_nan=True) for k in ("1d", "2d"))
        assert same is excluded, spec


# ---------------------------------------------------------------------------- I10: refusals

def test_i10_refusals():
    from xrd_tools.corrections.grazing import LEGACY_GI_EXIT_ANGLE_CONVENTION, compose_corrected_flat
    legacy = _plan("q_oop", "qip_qoop", gi_corrections=_spec())
    legacy = replace(legacy, gi=replace(legacy.gi, gi_exit_angle_convention=LEGACY_GI_EXIT_ANGLE_CONVENTION))
    with pytest.raises(ValueError, match="exit-angle"):
        run_reduction(legacy, _scan(), executor=1)
    with pytest.raises(ValueError, match="incidence"):
        run_reduction(_plan("q_oop", "qip_qoop", gi_corrections=_spec()), _scan((0.0,)), executor=1)
    eligible = np.ones((3, 3), dtype=bool)
    with pytest.raises(ValueError, match="weight"):
        compose_corrected_flat(None, np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]), eligible)
    eligible[1, 1] = False  # an excluded pixel's weight does not matter
    composed = compose_corrected_flat(None, np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]), eligible)
    assert composed.shape == (3, 3)


@pytest.mark.parametrize("excluded_by", ["image", "threshold", "dark", "detector"])
def test_i10_faults_on_ineligible_pixels_do_not_refuse_an_optical_run(excluded_by):
    theta = 0.25
    pixel = (160, 220)
    raw = _image(0)
    flat = np.ones(SHAPE)
    flat[pixel] = 0.0
    plan = _plan("q_oop", "qip_qoop", gi_corrections=_spec(), flat=flat)
    with pytest.raises(ValueError, match="correction weight"):
        run_reduction(plan, _scan((theta,), images=[raw]), executor=1)

    if excluded_by == "image":
        raw[pixel] = np.nan
    elif excluded_by == "threshold":
        raw[pixel] = 1e6
        plan = replace(plan, threshold_max=1e5)
    elif excluded_by == "dark":
        dark = np.zeros(SHAPE)
        dark[pixel] = np.nan
        plan = replace(plan, dark=dark)
    scan = _scan((theta,), images=[raw])
    if excluded_by == "detector":
        detector_mask = np.zeros(SHAPE, dtype=bool)
        detector_mask[pixel] = True
        scan.integrator.detector.mask = detector_mask
    corrected = _arrays(_reduced(plan, scan)[0])
    reference = _arrays(_reduced(replace(plan, flat=np.ones(SHAPE)), scan)[0])
    _assert_same(corrected, reference, rtol=0.0)


def test_i3_cold_radial_gi_geometry_uses_the_shared_numexpr_lock(monkeypatch):
    from pyFAI.units import to_unit
    from xrd_tools.integrate.pyfai_numexpr import PYFAI_NUMEXPR_LOCK

    unit = to_unit("q_A^-1")
    equation = unit.equation
    entered = []

    def checked_equation(*args):
        assert PYFAI_NUMEXPR_LOCK._is_owned()
        entered.append(True)
        return equation(*args)

    monkeypatch.setattr(unit, "equation", checked_equation)
    plan = replace(_plan("q_total", gi_corrections=_spec()), integration_2d=None)
    assert _reduced(plan, _scan((0.25,)))[0].result_1d is not None
    assert entered



def test_i3_fiber_centres_match_pyfai_and_pose_free_ones_survive_a_pose_reset():
    """F (P3): the project fiber integrator's centres equal pyFAI's own (Geometry.center_array, as pinned) bit for bit
    for q, 2theta, chi at either seam and a fiber unit; a pose-only reset keeps the plain centres (equal to a fresh
    integrator's at the new pose) and recomputes the fiber ones there, so a variable-angle series does not rebuild the
    plain ones for every frame under the NumExpr lock; a wavelength change stays pyFAI's own (q rescaled)."""
    import pyFAI.units as U
    from pyFAI.integrator.fiber import FiberIntegrator
    from xrd_tools.integrate.gid import _fiber_from_integrator
    scan = _scan((0.25,))
    shape = tuple(scan.integrator.detector.shape)

    def fiber(theta, seam_at_zero=False):
        fi = _fiber_from_integrator(scan.integrator, incident_angle=theta, tilt_angle=0.0, sample_orientation=1)
        fi.reset_integrator(np.radians(theta), 0.0, 1)
        if seam_at_zero:
            fi.setChiDiscAtZero()
        return fi

    def qoop(theta):
        return U.get_unit_fiber("qoop_A^-1", incident_angle=np.radians(theta), tilt_angle=0.0, sample_orientation=1)
    for seam in (False, True):
        fi, reference = fiber(0.25, seam), fiber(0.25, seam)
        for unit in ("q_A^-1", "2th_deg", "chi_deg", qoop(0.25)):
            np.testing.assert_array_equal(fi.center_array(shape, unit),
                                          FiberIntegrator.center_array(reference, shape, unit), err_msg=str(unit))
    fi = fiber(0.25)
    plain = fi.center_array(shape, "q_A^-1", scale=False)
    before = np.array(fi.center_array(shape, qoop(0.25)))
    fi.reset_integrator(np.radians(0.3), 0.0, 1)
    assert fi._cached_array.get("q_center") is plain  # kept across the pose change
    fresh = fiber(0.3)
    np.testing.assert_array_equal(fi.center_array(shape, "q_A^-1"), FiberIntegrator.center_array(fresh, shape, "q_A^-1"))
    after = fi.center_array(shape, qoop(0.3))
    np.testing.assert_array_equal(after, FiberIntegrator.center_array(fresh, shape, qoop(0.3)))
    assert not np.array_equal(after, before)  # the fiber centre is the new pose's
    fi.wavelength = fresh.wavelength = scan.integrator.wavelength * 1.1
    np.testing.assert_allclose(fi.center_array(shape, "q_A^-1"), FiberIntegrator.center_array(fresh, shape, "q_A^-1"),
                               rtol=1e-12)



def test_i3_parallax_positions_evaluate_numexpr_under_the_shared_lock(monkeypatch):
    """F (P3 fix): with sensor parallax enabled pyFAI corrects each pixel position through its Parallax model, whose
    sensor formula is a compiled NumExpr expression (pyFAI.parallax), so a cold centre takes its positions under the
    shared lock too (without parallax they are pyFAI's compiled geometry, outside it)."""
    from xrd_tools.integrate.gid import _fiber_from_integrator
    from xrd_tools.integrate.pyfai_numexpr import PYFAI_NUMEXPR_LOCK
    scan = _scan((0.25,))
    ai = scan.integrator
    ai.enable_parallax(sensor_material="Si", sensor_thickness=0.001)
    fi = _fiber_from_integrator(ai, incident_angle=0.25, tilt_angle=0.0, sample_orientation=1)
    parallax = getattr(fi, "_parallax", None)
    assert parallax is not None
    correct, owned = parallax.correct, []

    def checked(*args, **kwargs):
        owned.append(PYFAI_NUMEXPR_LOCK._is_owned())
        return correct(*args, **kwargs)
    monkeypatch.setattr(parallax, "correct", checked)
    fi.center_array(tuple(ai.detector.shape), "q_A^-1")
    assert owned and all(owned), owned


def test_i3_refracted_units_lock_their_numexpr_and_shift_outside_it(monkeypatch):
    """F (P3 fix): a private refracted unit's cold centre evaluates each stock NumExpr formula under the shared lock
    and its refraction shift outside it (so parallel workers overlap there), with values unchanged."""
    import pyFAI.units as U
    from xrd_tools.corrections import grazing
    from xrd_tools.integrate.gid import _fiber_from_integrator, _posed, refracted_fiber_units
    from xrd_tools.integrate.pyfai_numexpr import PYFAI_NUMEXPR_LOCK
    scan = _scan((0.25,))
    shape = tuple(scan.integrator.detector.shape)
    theta = np.radians(0.25)

    def centre():
        fi = _fiber_from_integrator(scan.integrator, incident_angle=0.25, tilt_angle=0.0, sample_orientation=1)
        unit = _posed(refracted_fiber_units(*CXRO_HFO2).q_total, theta, 0.0, 1)
        return fi.center_array(shape, unit)
    expected = np.array(centre())
    stock_owned, shift_owned = [], []
    get_unit_fiber, normal_sine = U.get_unit_fiber, grazing.refracted_normal_sine

    def checked_unit(*args, **kwargs):
        unit = get_unit_fiber(*args, **kwargs)
        equation = unit.equation

        def checked(*a, **k):
            stock_owned.append(PYFAI_NUMEXPR_LOCK._is_owned())
            return equation(*a, **k)
        unit.equation = checked
        return unit

    def checked_sine(*args, **kwargs):
        shift_owned.append(PYFAI_NUMEXPR_LOCK._is_owned())
        return normal_sine(*args, **kwargs)
    monkeypatch.setattr(U, "get_unit_fiber", checked_unit)
    monkeypatch.setattr(grazing, "refracted_normal_sine", checked_sine)
    np.testing.assert_array_equal(centre(), expected)
    assert stock_owned and all(stock_owned), stock_owned
    assert shift_owned and not any(shift_owned), shift_owned


@pytest.mark.parametrize("refracted", [False, True])
def test_i3_gi_workers_hold_the_numexpr_lock_outside_center_geometry(monkeypatch, refracted):
    import inspect
    import numexpr
    from xrd_tools.integrate.pyfai_numexpr import PYFAI_NUMEXPR_LOCK

    evaluate, compile_ = numexpr.evaluate, numexpr.NumExpr
    depth = inspect.signature(evaluate).parameters["_frame_depth"].default
    calls = []

    def checked_evaluate(expression, *args, **kwargs):
        if "sum_normalization <= 0" in expression:
            calls.append(("profile", PYFAI_NUMEXPR_LOCK._is_owned()))
        if "cos(tth)" in expression:
            calls.append(("polarization", PYFAI_NUMEXPR_LOCK._is_owned()))
        kwargs["_frame_depth"] = kwargs.get("_frame_depth", depth) + 1
        return evaluate(expression, *args, **kwargs)

    def checked_compile(expression, *args, **kwargs):
        if "η" in expression or "χ" in expression:
            calls.append(("stock unit", PYFAI_NUMEXPR_LOCK._is_owned()))
        return compile_(expression, *args, **kwargs)

    monkeypatch.setattr(numexpr, "evaluate", checked_evaluate)
    monkeypatch.setattr(numexpr, "NumExpr", checked_compile)
    plan = _plan("q_total", gi_corrections=_spec(refraction=refracted), chi_window=(-80.0, 80.0))
    plan = replace(plan, integration_1d=replace(plan.integration_1d, polarization_factor=0.7),
                   integration_2d=None)
    reduced = run_reduction(plan, _scan((0.25, 0.35)), executor=2)
    assert not reduced.failed and len(reduced.frames) == 2
    assert {site for site, _ in calls} == {"profile", "polarization", "stock unit"}
    assert [site for site, locked in calls if not locked] == []


def test_i3_fiber_promotion_initializes_the_sensor_under_the_shared_lock(monkeypatch):
    from pyFAI.parallax import ThinSensor
    from xrd_tools.integrate.gid import _fiber_from_integrator
    from xrd_tools.integrate.pyfai_numexpr import PYFAI_NUMEXPR_LOCK

    ai = _scan().integrator
    ai.enable_parallax(sensor_material="Si", sensor_thickness=0.001)
    original, owned = ThinSensor.__init__, []

    def checked(sensor, *args, **kwargs):
        owned.append(PYFAI_NUMEXPR_LOCK._is_owned())
        return original(sensor, *args, **kwargs)

    monkeypatch.setattr(ThinSensor, "__init__", checked)
    fi = _fiber_from_integrator(ai, incident_angle=0.25)
    assert fi.parallax is not None
    assert owned and all(owned)


def test_i3_fiber_split_fallback_evaluates_its_corner_unit_under_the_shared_lock(monkeypatch):
    from pyFAI.units import get_unit_fiber
    from xrd_tools.integrate.gid import _fiber_from_integrator
    from xrd_tools.integrate.pyfai_numexpr import PYFAI_NUMEXPR_LOCK

    ai = _scan().integrator
    fi = _fiber_from_integrator(ai, incident_angle=0.25)
    shape = tuple(fi.detector.shape)
    unit = get_unit_fiber("qoop_A^-1", incident_angle=np.radians(0.25))
    equation, owned = unit.equation, []

    def checked(*args):
        owned.append(PYFAI_NUMEXPR_LOCK._is_owned())
        return equation(*args)

    monkeypatch.setattr(unit, "equation", checked)
    assert fi.corner_array(shape, unit, use_cython=False).shape == (*shape, 4, 2)
    assert owned and all(owned)


# ---------------------------------------------------------------------------- I11: the headless adapter

def test_i11_legacy_stack_uses_the_shared_model():
    pytest.importorskip("xrayutilities")
    from xrd_tools.corrections.grazing import GICorrectionStack, film_field_factor, physical_exit_from_qoop
    from xrd_tools.corrections.optics import optical_constants
    legacy = GICorrectionStack.from_dict({"material": "Si", "energy_eV": 10000.0})  # predefined crystal, no density
    assert legacy.footprint and legacy.fresnel and legacy.absorption and legacy.refraction
    spec = legacy.to_spec()
    assert spec.film.kind == "crystal" and spec.footprint.model == "unbounded" and spec.fresnel and spec.absorption
    angles = np.radians(np.array([0.05, 0.3, 1.0, 5.0]))
    norm = legacy.gi_normalization(incident_angle_deg=0.25, alpha_f_rad=angles)
    film = legacy.optical_constants_at(10000.0)
    expected = (film_field_factor(np.radians(0.25), angles, film=film, fresnel=True, absorption=True)
                / np.sin(np.radians(0.25)))
    np.testing.assert_allclose(norm, expected, rtol=1e-12)
    below = legacy.gi_normalization(incident_angle_deg=0.25, alpha_f_rad=np.array([-0.001, 0.0]))
    assert np.all(np.isnan(below))  # below the horizon: left out, never floored
    # high-angle shape: new over old (form A, path 1/P) is constant within 3 delta / sin^2(min angle)
    ai, af = np.radians(5.0), np.radians(np.array([5.0, 10.0, 20.0, 40.0]))
    old = 1.0 / (1.0 / np.sin(ai) + 1.0 / np.sin(af))
    new = film_field_factor(ai, af, film=film, fresnel=False, absorption=True)
    ratio = new / old
    assert np.ptp(ratio) / ratio.mean() < 3.0 * film.delta / np.sin(ai) ** 2


# ---------------------------------------------------------------------------- I12: the terms cache

def test_i12_terms_build_once_per_signature_per_worker():
    from xrd_tools.corrections import grazing
    before = grazing.GI_TERMS_BUILDS.value
    _reduced(_plan("q_oop", "qip_qoop", gi_corrections=_spec()), _scan((0.2, 0.2, 0.2, 0.2)))
    assert grazing.GI_TERMS_BUILDS.value - before == 1
    before = grazing.GI_TERMS_BUILDS.value
    _reduced(_plan("q_oop", "qip_qoop", gi_corrections=_spec()), _scan((0.2, 0.3, 0.2)))
    assert grazing.GI_TERMS_BUILDS.value - before == 3  # A -> B -> A replaces twice (LRU of one)
    before = grazing.GI_TERMS_BUILDS.value
    other = _spec(film=_typed(1.0e-5, 1.0e-6))
    _reduced(_plan("q_oop", "qip_qoop", gi_corrections=other), _scan((0.2, 0.2)))
    assert grazing.GI_TERMS_BUILDS.value - before == 1


# ---------------------------------------------------------------------------- I15: recovery of a known film signal

def test_i15_known_film_scattering_is_recovered():
    theta = 0.24
    scan = _scan((theta,))
    spec = _spec()
    g, horizon, _f = _hand_terms(scan, theta, spec)
    fi = _fiber(scan, theta)
    solid = np.asarray(fi.solidAngleArray(shape=SHAPE), dtype=float)
    measured = 1000.0 * g * solid  # a uniform film signal of 1000, weighted by the field and the solid angle
    corrected = _reduced(_plan("q_oop", "qip_qoop", gi_corrections=spec), _scan((theta,), images=[measured]))[0]
    for values in (np.asarray(corrected.result_1d.intensity), np.asarray(corrected.result_2d.intensity)):
        finite = values[np.isfinite(values)]
        assert finite.size > 0
        np.testing.assert_allclose(finite, 1000.0, rtol=1e-6)


# ---------------------------------------------------------------------------- the terms' field evaluation in blocks

def test_terms_evaluate_g_in_blocks_exactly_as_one_pass():
    """A frame larger than one evaluation block (a Pilatus 1M: four blocks) gets the same G, pixel for pixel, as one
    whole-frame evaluation; the blocks only bound the transients (5.4 GiB at once on a 3072 x 3072 frame)."""
    import pyFAI.units as U
    from xrd_tools.corrections import grazing
    from xrd_tools.corrections.grazing import film_field_factor, gi_frame_terms, physical_exit_from_qoop
    from xrd_tools.corrections.optics import optical_constants
    from xrd_tools.integrate.gid import _fiber_from_integrator
    poni = PONI(dist=0.2, poni1=0.02, poni2=0.08, wavelength=WAVELENGTH, detector="Pilatus1M")
    integrator = poni_to_integrator(poni)
    shape = tuple(integrator.detector.shape)
    assert shape[0] * shape[1] > 3 * grazing._TERMS_BLOCK_PIXELS
    spec, theta = _spec(), 0.2
    fi = _fiber_from_integrator(integrator, incident_angle=theta, tilt_angle=0.0, sample_orientation=1)
    terms = gi_frame_terms(spec, fi, theta_deg=theta, tilt_deg=0.0, sample_orientation=1, shape=shape)
    unit = U.get_unit_fiber("qoop_A^-1", incident_angle=np.radians(theta), tilt_angle=0.0, sample_orientation=1)
    fi.reset_integrator(np.radians(theta), 0.0, 1)
    q_oop = np.asarray(fi.array_from_unit(shape, "center", unit), dtype=np.float64)
    exit_angle = physical_exit_from_qoop(q_oop, theta_rad=np.radians(theta), tilt_rad=0.0, wavelength_m=WAVELENGTH)
    eligible = ~terms.horizon
    assert eligible.sum() > grazing._TERMS_BLOCK_PIXELS
    whole = np.ones(shape, dtype=np.float32)
    whole[eligible] = film_field_factor(terms.incidence_rad, exit_angle[eligible],
                                        film=optical_constants(spec.film, ENERGY_EV),
                                        thickness_m=spec.film_thickness_m,
                                        substrate=optical_constants(spec.substrate, ENERGY_EV))
    np.testing.assert_array_equal(terms.optical, whole)
