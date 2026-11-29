"""GI-CORRECTIONS-1222 stage 5 (C1a): the specular incidence check, advisory (DESIGN §3.6; rows S1, S2).

A measured specular spot's direction k_s gives the reflection plane's normal along k_s - k_in, hence the implied
physical incidence asin(-k_in . n_s), half the spot's scattering angle. The check predicts the reflected ray from the
recorded pose, searches a window around its projection, vetoes an invalid, masked or saturated core, needs
peak/median >= 10 on a positive background median, and records the implied incidence and the signed offset (implied
minus recorded physical incidence), or a named reason.

The oracle places a Gaussian spot (in angle) at the ray a sample at the TRUE incidence reflects, computed here from the
documented sample normal, independently of the check's own prediction.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

_UNORIENT = {1: lambda a, b: (a, b), 2: lambda a, b: (-a, b), 3: lambda a, b: (-a, -b), 4: lambda a, b: (a, -b),
             5: lambda a, b: (-b, -a), 6: lambda a, b: (b, -a), 7: lambda a, b: (b, a), 8: lambda a, b: (-b, a)}


def _integrator(*, poni1=0.004, poni2=0.04, dist=0.5):
    from pyFAI.detectors import detector_factory
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    return AzimuthalIntegrator(dist=dist, poni1=poni1, poni2=poni2, detector=detector_factory("Pilatus100k"),
                               wavelength=1.0e-10)


def _fiber(ai, theta, tilt, orientation):
    from xrd_tools.integrate.gid import _fiber_from_integrator
    return _fiber_from_integrator(ai, incident_angle=theta, tilt_angle=tilt, sample_orientation=orientation)


def _reflected(theta_deg, tilt_deg, orientation):
    """The ray a sample at pitch theta and tilt t reflects, in pyFAI's detector frame (x, y, z = beam)."""
    th, t = math.radians(theta_deg), math.radians(tilt_deg)
    n_x, n_y = _UNORIENT[orientation](-math.sin(t), math.cos(th) * math.cos(t))
    n = np.array([n_x, n_y, -math.sin(th) * math.cos(t)])
    k_in = np.array([0.0, 0.0, 1.0])
    return k_in - 2.0 * float(k_in @ n) * n


def _spot_image(ai, direction, *, sigma_px=1.6, height=5000.0, background=20.0, seed=3):
    shape = tuple(ai.detector.shape)
    pos = ai.position_array(shape, corners=False)
    k = np.stack([pos[..., 2], pos[..., 1], pos[..., 0]], axis=-1)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    angle = np.arccos(np.clip(k @ direction, -1.0, 1.0))
    pixel_angle = 172e-6 / ai.dist
    rng = np.random.default_rng(seed)
    image = background + height * np.exp(-0.5 * (angle / (sigma_px * pixel_angle)) ** 2)
    return rng.poisson(image).astype(np.float64)


def _check(ai, image, theta, tilt, orientation, **kw):
    from xrd_tools.corrections.specular import specular_check
    return specular_check(image, _fiber(ai, theta, tilt, orientation), theta_deg=theta, tilt_deg=tilt,
                          sample_orientation=orientation, **kw)


def _physical(theta_deg, tilt_deg):
    return math.degrees(math.asin(math.sin(math.radians(theta_deg)) * math.cos(math.radians(tilt_deg))))


def _pitch_for(incidence_deg, tilt_deg):
    """The pitch giving a physical incidence at a tilt: asin(sin ai / cos t)."""
    return math.degrees(math.asin(math.sin(math.radians(incidence_deg)) / math.cos(math.radians(tilt_deg))))


@pytest.mark.parametrize("tilt, orientation", [(0.0, 1), (7.0, 1), (7.0, 2)])
@pytest.mark.parametrize("offset", [0.0, 0.05, -0.05])
def test_s1_matching_and_offset_spots_give_the_signed_offset(tilt, orientation, offset):
    """F: a spot reflected at the recorded incidence reports |offset| <= 0.002 degrees; one reflected at an incidence
    offset by +-0.05 degrees reports that offset within 0.002 (implied minus recorded physical incidence), at tilts 0
    and 7 degrees and a mirrored sample orientation."""
    ai = _integrator()
    theta = 1.2
    recorded = _physical(theta, tilt)
    true_pitch = _pitch_for(recorded + offset, tilt)
    image = _spot_image(ai, _reflected(true_pitch, tilt, orientation))
    result = _check(ai, image, theta, tilt, orientation)
    assert result.reason == "found", result
    assert result.offset_deg == pytest.approx(offset, abs=0.002)
    assert result.implied_incidence_deg == pytest.approx(recorded + offset, abs=0.002)


def test_s1_the_direct_beam_need_not_be_on_the_detector():
    """F: the beam centre outside the active detector (its calibrated geometry trusted), the specular spot on it."""
    ai = _integrator(poni1=-0.004, poni2=0.04)  # the direct beam 4 mm below the first row
    theta = 1.0
    shape = tuple(ai.detector.shape)
    assert not (0.0 <= ai.poni1 <= shape[0] * 172e-6)
    image = _spot_image(ai, _reflected(theta, 0.0, 1))
    result = _check(ai, image, theta, 0.0, 1)
    assert result.reason == "found" and abs(result.offset_deg) <= 0.002


def test_s2_an_invalid_core_is_vetoed_though_its_shoulder_would_pass():
    """F: a NaN at the spot's peak, its bright shoulder still above the threshold: vetoed (invalid core); a masked core
    and a natively saturated core likewise, each named."""
    ai = _integrator()
    theta = 1.2
    clean = _spot_image(ai, _reflected(theta, 0.0, 1))
    found = _check(ai, clean, theta, 0.0, 1)
    row, col = (int(round(value)) for value in found.pixel)
    broken = clean.copy()
    broken[row, col] = np.nan
    assert _check(ai, broken, theta, 0.0, 1).reason == "invalid_core"
    mask = np.zeros(clean.shape, dtype=bool)
    mask[row, col] = True
    assert _check(ai, clean, theta, 0.0, 1, geometric_mask=mask).reason == "masked_core"
    assert _check(ai, clean, theta, 0.0, 1, saturated_mask=mask).reason == "saturated_core"


def test_s2_named_not_found_reasons_and_no_false_positive():
    """F: a predicted projection off the detector, a window with no valid sample, a zero background median and a flat
    background each give a named reason, never a spot."""
    ai = _integrator()
    flat = np.random.default_rng(5).poisson(20.0, tuple(ai.detector.shape)).astype(np.float64)
    assert _check(ai, flat, 1.2, 0.0, 1).reason == "below_threshold"  # no false positive on a flat background
    assert _check(ai, flat, 6.0, 0.0, 1).reason == "off_detector"     # the reflected ray misses the detector
    everything = np.ones(flat.shape, dtype=bool)
    assert _check(ai, flat, 1.2, 0.0, 1, geometric_mask=everything).reason == "empty_window"
    zeros = np.zeros(flat.shape)
    zeros[0, 0] = 1.0
    assert _check(ai, zeros, 1.2, 0.0, 1).reason == "zero_background"
    for reason in ("off_detector", "empty_window", "zero_background", "below_threshold"):
        result = _check(ai, flat if reason != "zero_background" else zeros, 6.0 if reason == "off_detector" else 1.2,
                        0.0, 1, geometric_mask=everything if reason == "empty_window" else None)
        assert result.implied_incidence_deg is None and result.offset_deg is None, reason


# ---------------------------------------------------------------------------- S3, S4 through the reduction and record

def _stack_scan(angles, spot=True):
    """The stack tests' Pilatus 100k scan, each frame with a specular spot at its recorded incidence (or none)."""
    from tests.core.test_gi_int_stack import _image, _scan
    base = _scan(angles)
    if not spot:
        return base
    from xrd_tools.integrate.gid import _fiber_from_integrator
    from xrd_tools.reduction import Frame, Scan
    frames = []
    for index, angle in enumerate(angles):
        fi = _fiber_from_integrator(base.integrator, incident_angle=angle, tilt_angle=0.0, sample_orientation=1)
        spot_image = _spot_image(fi, _reflected(angle, 0.0, 1), sigma_px=2.0, height=4000.0, background=0.0,
                                 seed=index)
        frames.append(Frame(index, image=_image(index) + spot_image, metadata={"th": angle}))
    return Scan("gi", frames, poni=base.poni, integrator=base.integrator)


def test_s3_the_check_changes_no_reduction_array_and_adds_only_its_record():
    """F/P: the specular check off or on gives bit-equal 1-D and 2-D arrays and axes and the same assigned angle (P:
    the reduction is the parent's); on, each frame's facts gain the check's result (found, its offset small), off they
    have none (F)."""
    from dataclasses import replace
    from tests.core.test_gi_int_stack import _arrays, _plan, _reduced
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    angles = (0.2, 0.3)
    off = GICorrections(footprint=Footprint("unbounded"))
    reduced = {}
    for name, spec in (("off", off), ("on", replace(off, specular_check=True))):
        reduced[name] = _reduced(_plan("q_oop", "qip_qoop", gi_corrections=spec), _stack_scan(angles))
    for index in range(len(angles)):
        a, b = _arrays(reduced["off"][index]), _arrays(reduced["on"][index])
        for key in ("1d", "2d", "1d_axis"):
            np.testing.assert_array_equal(a[key], b[key])
        assert reduced["off"][index].gi_corrections["theta_deg"] == reduced["on"][index].gi_corrections["theta_deg"]
        assert "specular" not in reduced["off"][index].gi_corrections
        result = reduced["on"][index].gi_corrections["specular"]
        assert result["reason"] == "found" and abs(result["offset_deg"]) < 0.01, result


def test_s4_the_record_holds_each_frame_s_check():
    """F: a corrected result's record holds each frame's implied incidence, offset and reason code (found); a Run
    with the check off records -1 and NaN."""
    from tests.core.test_gi_record import _write
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    from xrd_tools.corrections.specular import SPECULAR_REASONS
    from xrd_tools.io.gi_record import read_gi_record
    import h5py
    from tests.core.test_gi_int_stack import _plan
    for check, expected in ((True, SPECULAR_REASONS.index("found")), (False, -1)):
        path = __import__("pathlib").Path(__import__("tempfile").mkdtemp()) / f"specular-{check}.nexus"
        spec = GICorrections(footprint=Footprint("unbounded"), specular_check=check)
        assert not _write(path, _plan("q_oop", "qip_qoop", gi_corrections=spec), _stack_scan((0.2, 0.3))).failed
        with h5py.File(path, "r") as handle:
            record = read_gi_record(handle["entry"])
        for label in record.labels:
            row = record.row(label)
            assert row["specular_reason"] == expected
            assert (row["specular_offset"] == row["specular_offset"]) is check  # NaN unless found
