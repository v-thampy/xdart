"""GI-CORRECTIONS-1222 stage 4, R1: Stitch's production provider refracts through the shared kernel (DESIGN §3.5).

The Stitch qualification of the old ``refract_q``: R-a its k0 came from the optics energy, not the mapping wavelength;
R-b it floored the exit angle at 0.01 degrees (and folded pixels below the horizon up); R-d it used
sin(Re sqrt(a^2 - ac^2 + 2i beta)), under-correcting the shift by up to 59 % at 60 degrees; R-c Stitch bins the
detector chi, which a corrected map keeps, projected from the refracted q vector. Horizon pixels enter neither the
automatic range scout nor the accumulation. The legacy ``refract_q`` stays for Strain's estimate (R5: unchanged).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tests.core.test_stitch_gi import _ai, _ring

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")
THETA = 0.3
ENERGY = 10000.0


def _stack(refraction=True, **kw):
    from xrd_tools.corrections.grazing import GICorrectionStack
    values = dict(material="Si", energy_eV=ENERGY, footprint=False, fresnel=False, absorption=False,
                  refraction=refraction)
    values.update(kw)
    return GICorrectionStack(**values)


def _film():
    pytest.importorskip("xrayutilities")
    constants = _stack().optical_constants_at(ENERGY)
    return float(constants.delta), float(constants.beta)


def _fiber(theta=THETA, tilt=0.0, orientation=1):
    from xrd_tools.integrate.gid import _fiber_from_integrator
    return _fiber_from_integrator(_ai(), incident_angle=theta, tilt_angle=tilt, sample_orientation=orientation)


def _stock(fi, theta, tilt, orientation):
    import pyFAI.units as U
    shape = tuple(fi.detector.shape)
    pose = dict(incident_angle=math.radians(theta), tilt_angle=math.radians(tilt), sample_orientation=orientation)
    fi.reset_integrator(pose["incident_angle"], pose["tilt_angle"], orientation)
    q_oop = np.asarray(fi.array_from_unit(shape, "center", U.get_unit_fiber("qoop_A^-1", **pose), scale=True))
    q = np.asarray(fi.qArray(shape=shape), dtype=float) / 10.0
    chi = np.degrees(np.asarray(fi.chiArray(shape=shape), dtype=float))
    k0 = 2.0 * math.pi / (fi.wavelength * 1e10)
    admitted = q_oop / k0 - math.sin(pose["incident_angle"]) * math.cos(pose["tilt_angle"]) > 0.0
    return shape, pose, q_oop, q, chi, admitted


@pytest.mark.parametrize("tilt, orientation", [(0.0, 1), (3.0, 1), (-2.0, 2)])
@pytest.mark.parametrize("at_pi", [True, False])
def test_r1_zero_optics_give_pyfai_s_own_q_and_chi(tilt, orientation, at_pi):
    """F: with delta = beta = 0 the refracted |q| and detector chi are pyFAI's own values, bit for bit."""
    from xrd_tools.integrate.stitch_hist import refracted_stitch_q_chi
    fi = _fiber(THETA, tilt, orientation)
    if not at_pi:
        fi.setChiDiscAtZero()
    shape, pose, q_oop, q, chi, _admitted = _stock(fi, THETA, tilt, orientation)
    q2, chi2 = refracted_stitch_q_chi(fi, shape, q_oop, q, chi, theta_rad=pose["incident_angle"],
                                      tilt_rad=pose["tilt_angle"], sample_orientation=orientation, delta=0.0, beta=0.0)
    assert np.array_equal(q2, q) and np.array_equal(chi2, chi)


@pytest.mark.parametrize("tilt, orientation", [(0.0, 1), (3.0, 1), (-2.0, 2)])
def test_r1_the_moved_vector_carries_int_s_refracted_normal_component_and_its_q_ip(tilt, orientation):
    """F: the refracted q vector's normal component is Int's q_oop' and its in-plane magnitude the measured one, so
    Stitch's |q| changes exactly as Int's |q|' does; k0 is the mapping wavelength's (1.0 A here) though the optics are
    taken at 10 keV (R-a). (Each keeps its own base: pyFAI's qArray, which Stitch bins, sits up to 1.4e-7 per A from
    its fiber q_total in float32 steps.)"""
    from xrd_tools.integrate.gid import _posed, refracted_fiber_units
    from xrd_tools.integrate.stitch_hist import refracted_stitch_q_chi
    delta, beta = _film()
    fi = _fiber(THETA, tilt, orientation)
    assert abs(fi.wavelength - 1.239841984e-6 / ENERGY) > 1e-12  # the mismatch R-a is about
    shape, pose, q_oop, q, chi, admitted = _stock(fi, THETA, tilt, orientation)
    q2, _chi2 = refracted_stitch_q_chi(fi, shape, q_oop, q, chi, theta_rad=pose["incident_angle"],
                                       tilt_rad=pose["tilt_angle"], sample_orientation=orientation,
                                       delta=delta, beta=beta)
    import pyFAI.units as U
    unit = _posed(refracted_fiber_units(delta, beta).q_total, pose["incident_angle"], pose["tilt_angle"], orientation)
    int_q = np.asarray(fi.array_from_unit(shape, "center", unit, scale=True))
    int_base = np.asarray(fi.array_from_unit(shape, "center", U.get_unit_fiber("qtot_A^-1", **pose), scale=True))
    np.testing.assert_allclose((q2 - q)[admitted], (int_q - int_base)[admitted], rtol=0, atol=1e-12)
    assert np.any(np.abs(q2[admitted] - q[admitted]) > 1e-4)  # it moved


def test_r1_the_exact_form_against_the_prior_approximation():
    """F: the old form sin(Re sqrt(a^2 - ac^2 + 2i beta)) under-corrects the shift: at 60 degrees for Si at 10 keV it
    gives about 41 % of the exact shift (an absolute 3.3e-6 in sine units), DESIGN's qualification of R-d."""
    from xrd_tools.corrections.grazing import refracted_angle, refracted_normal_sine
    delta, beta = _film()
    alpha = math.radians(60.0)
    exact = float(refracted_normal_sine(math.sin(alpha), delta, beta)) - math.sin(alpha)
    prior = math.sin(float(refracted_angle(alpha, math.sqrt(2.0 * delta), beta))) - math.sin(alpha)
    assert prior / exact == pytest.approx(0.41, abs=0.02)
    assert abs(prior - exact) == pytest.approx(3.3e-6, rel=0.1)


def test_r1_horizon_pixels_enter_neither_the_scout_nor_the_accumulation():
    """F: under refraction (and under an optical factor) the provider gives each pixel at or below the horizon no q,
    chi or weight, so the automatic range is the admitted pixels' and the accumulation holds only them; the old
    provider kept every pixel's q (folded up) in the scout."""
    from xrd_tools.integrate.stitch_hist import pyfai_gi_q_frames, stitch_q_grid
    _film()
    for stack in (_stack(), _stack(refraction=False, fresnel=True, absorption=True)):
        frame = next(pyfai_gi_q_frames([_ring(0)], [_ai()], gi=stack, incident_angles_deg=[THETA]))
        q, chi, _signal, weight = (np.asarray(value, dtype=float) for value in frame)
        fi = _fiber(THETA)
        *_rest, admitted = _stock(fi, THETA, 0.0, 1)
        assert np.all(np.isnan(q[~admitted])) and np.all(np.isnan(chi[~admitted]))
        assert np.all(~np.isfinite(weight[~admitted]))
        assert np.all(np.isfinite(q[admitted]))
        result = stitch_q_grid([frame], mode="1d", npt=200)
        width = result.radial[1] - result.radial[0]
        assert result.radial[0] - width / 2 == pytest.approx(float(np.min(q[admitted])), abs=1e-12)
        assert result.radial[-1] + width / 2 == pytest.approx(float(np.max(q[admitted])), abs=1e-12)


def test_r1_a_tilted_two_d_map_bins_the_refracted_detector_chi():
    """F: at a 3 degree tilt the 2-D Stitch map is binned on the refracted (|q|, detector chi) of the admitted pixels:
    its chi axis spans exactly their refracted chi, which differs from the measured chi."""
    from xrd_tools.integrate.stitch_hist import pyfai_gi_q_frames, stitch_q_grid
    _film()
    frame = next(pyfai_gi_q_frames([_ring(0)], [_ai()], gi=_stack(), incident_angles_deg=[THETA], tilt_deg=3.0))
    q, chi, _signal, _weight = (np.asarray(value, dtype=float) for value in frame)
    fi = _fiber(THETA, 3.0)
    *_rest, measured_chi, admitted = _stock(fi, THETA, 3.0, 1)
    assert np.any(np.abs(chi[admitted] - measured_chi[admitted]) > 1e-3)
    result = stitch_q_grid([frame], mode="2d", npt=60, npt_azim=40)
    width = result.azimuthal[1] - result.azimuthal[0]
    assert result.azimuthal[0] - width / 2 == pytest.approx(float(np.min(chi[admitted])), abs=1e-9)
    assert result.azimuthal[-1] + width / 2 == pytest.approx(float(np.max(chi[admitted])), abs=1e-9)
    assert np.any(np.isfinite(result.intensity))


@pytest.mark.parametrize("at_pi", [True, False])
def test_r1_a_pixel_crossing_the_detector_chi_seam_stays_in_the_full_map(at_pi):
    from xrd_tools.integrate.stitch_hist import pyfai_gi_q_frames, stitch_q_grid
    _film()
    ai = _ai()
    ai.dist = 0.5
    # A ray just above the detector's x-axis, with positive physical exit at the chosen tilt.
    ai.poni1 = ai.detector.pixel1 / 2 - 1e-5
    ai.poni2 = ai.detector.pixel2 / 2 + (0.06 if at_pi else -0.06)
    if not at_pi:
        ai.setChiDiscAtZero()
    tilt = 3.0 if at_pi else -3.0
    shape = tuple(ai.detector.shape)
    mask = np.ones(shape, dtype=bool)
    mask[0, 0] = False
    image = np.full(shape, 123.0)
    measured = np.degrees(ai.chiArray(shape)[0, 0])
    assert (179.0 < measured < 180.0) if at_pi else (0.0 < measured < 1.0)
    frame = next(pyfai_gi_q_frames([image], [ai], gi=_stack(), incident_angles_deg=[THETA],
                                  tilt_deg=tilt, mask=mask))
    low, high = (-180.0, 180.0) if at_pi else (0.0, 360.0)
    q, chi, _, _ = frame
    assert (-180.0 < chi[0, 0] < -175.0) if at_pi else (355.0 < chi[0, 0] < 360.0)
    result = stitch_q_grid([frame], mode="2d", npt=2, npt_azim=36, radial_range=(0, 2),
                           azimuth_range=(low, high))
    assert 0 < q[0, 0] < 2
    np.testing.assert_array_equal(result.intensity[np.isfinite(result.intensity)], [123.0])


def test_r1_a_refracting_stitch_records_its_convention():
    """F: a Stitch plan with refraction names how it placed refracted pixels; one without does not."""
    from xrd_tools.analysis.plans import StitchPlan
    from xrd_tools.corrections.grazing import GISettings
    from xrd_tools.integrate.stitch_hist import STITCH_REFRACTION_CONVENTION
    for refraction in (True, False):
        plan = StitchPlan(gi=GISettings(corrections=_stack(refraction=refraction), incident_angle_deg=THETA))
        prov = plan.provenance()
        assert (prov.get("gi_refraction_convention") == STITCH_REFRACTION_CONVENTION) is refraction


def test_r5_strain_s_legacy_estimate_is_unchanged():
    """P (R5): Strain's reduced-map estimate keeps the legacy refract_q; its numbers for the S9 fixture equal those
    pinned before Stitch's change (`evidence/stage4/pins_before_4c.txt`)."""
    pytest.importorskip("xrayutilities")
    from tests.core.test_strain_analysis_128 import _line
    from xrd_tools.analysis.strain import StrainPoint, refraction_estimate, strain_regression
    points = [StrainPoint(p, _line(p, slope=0.043), 3e-4) for p in np.arange(15.0, 85.0, 5.0)]
    fit = strain_regression(points)
    pinned = {0.4: -0.01237080779770886, 2.0: -0.001710747675176524}
    for angle, slope in pinned.items():
        estimate = refraction_estimate(points, fit, incident_angle_deg=angle, energy_eV=12700.0, material="Pt")
        assert estimate.slope == pytest.approx(slope, rel=1e-12, abs=0), angle


def _wrap(angle_deg):
    return (np.asarray(angle_deg, dtype=np.float64) + 180.0) % 360.0 - 180.0


@pytest.mark.parametrize("tilt, orientation", [(3.0, 1), (-2.0, 2), (5.0, 6)])
def test_r1_the_refracted_chi_is_the_moved_vector_s_azimuth_for_a_real_film(tilt, orientation):
    """F (before milestone A): for Si at 10 keV the refracted detector chi is the azimuth of the moved q vector in
    pyFAI's own chi convention (established on the measured vector), so the turn has the right sense, not merely a
    size; the moved vector is built here from the documented sample normal and the shared kernel."""
    from xrd_tools.corrections.grazing import refracted_normal_sine
    from xrd_tools.integrate.stitch_hist import refracted_stitch_q_chi
    delta, beta = _film()
    fi = _fiber(THETA, tilt, orientation)
    shape, pose, q_oop, q, chi, admitted = _stock(fi, THETA, tilt, orientation)
    pos = fi.position_array(shape, corners=False)
    x, y, z = (np.asarray(pos[..., i], dtype=np.float64) for i in (2, 1, 0))
    # pyFAI's chi is atan2(y, x) to its float32 precision (2e-4 degrees here); a mirrored sense would differ by degrees
    assert np.max(np.abs(_wrap(np.degrees(np.arctan2(y, x)) - chi))) < 1e-3
    _q2, chi2 = refracted_stitch_q_chi(fi, shape, q_oop, q, chi, theta_rad=pose["incident_angle"],
                                       tilt_rad=pose["tilt_angle"], sample_orientation=orientation,
                                       delta=delta, beta=beta)
    k0 = 2.0 * math.pi / (fi.wavelength * 1e10)
    r = np.sqrt(x * x + y * y + z * z)
    th, t = pose["incident_angle"], pose["tilt_angle"]
    si = math.sin(th) * math.cos(t)
    sf = q_oop / k0 - si
    shift = np.zeros(shape)
    shift[admitted] = k0 * ((float(refracted_normal_sine(si, delta, beta)) - si)
                            + (refracted_normal_sine(sf[admitted], delta, beta) - sf[admitted]))
    from tests.core.test_gi_specular import _UNORIENT  # the documented normal's detector components
    n_x, n_y = _UNORIENT[orientation](-math.sin(t), math.cos(th) * math.cos(t))
    expected = np.degrees(np.arctan2(k0 * y / r + shift * n_y, k0 * x / r + shift * n_x))
    turn = np.abs(_wrap(chi2 - chi))[admitted]
    error = np.abs(_wrap(chi2 - expected))[admitted]
    print(f"tilt {tilt} orientation {orientation}: turn max {turn.max():.3e} deg, error max {error.max():.3e} deg")
    assert error.max() < 1e-3 and turn.max() > 10 * 1e-3, (error.max(), turn.max())  # a reversed turn: 2x off
