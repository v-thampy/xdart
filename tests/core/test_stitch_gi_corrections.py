"""GI-CORRECTIONS-1222 stage 6 (milestone B; DESIGN v2.2 section 10, rows T1-T5): Int's GI corrections in Stitch.

T1's headless carrier: a GI Stitch's value (``StitchGI``) carries Int's ``GICorrections`` as effective science through
its identity, its record and both replays (the contributor decoder and the notebook operation replay); an uncorrected
GI Stitch keeps the identity, record and replay payload it had (P).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from xrd_tools.analysis.stitch_operation import StitchOperationRefused  # noqa: E402
from xrd_tools.analysis.stitch_values import StitchToolPreflightRefused  # noqa: E402

#: GI-CORRECTIONS-1222 event 4, B1 (maintainer, 2026-12-01: "Hold Stitch refraction (Recommended)"). These rows pin
#: Stitch refraction's science, held in 1.2.23 until per-output bounds give the measured q_ip cut its own coordinates.
#: They are strict: once the hold lifts they pass, and the strict XPASS fails until the marker goes.
_REFRACTION_HELD = pytest.mark.xfail(
    strict=True,
    raises=pytest.RaisesExc(
        (StitchToolPreflightRefused, StitchOperationRefused),
        check=lambda error: error.code == "STITCH_GI_REFRACTION_HELD",
    ),
    reason="Stitch refraction is held (GI-CORRECTIONS-1222 event 4, B1)",
)

CXRO_SI = (4.88892465e-06, 7.37899413e-08)
CXRO_HFO2 = (1.51052745e-05, 1.90960441e-06)


def _spec(**changes):
    from dataclasses import replace

    from xrd_tools.corrections.grazing import Footprint, GICorrections
    from xrd_tools.corrections.optics import OpticalMaterial
    spec = GICorrections(
        film=OpticalMaterial(delta=CXRO_HFO2[0], beta=CXRO_HFO2[1], reference_energy_eV=12400.0),
        film_thickness_m=20e-9,
        substrate=OpticalMaterial(delta=CXRO_SI[0], beta=CXRO_SI[1], reference_energy_eV=12400.0),
        footprint=Footprint("unbounded"), fresnel=True, absorption=True)
    return replace(spec, **changes) if changes else spec


def _acquisition_spec():
    """The HfO2-on-Si spec typed at the acquisition energy: each frame binds it at its own (17000.4 eV here)."""
    from dataclasses import replace

    from xrd_tools.corrections.optics import OpticalMaterial
    spec = _spec()
    return replace(spec, film=OpticalMaterial(delta=CXRO_HFO2[0], beta=CXRO_HFO2[1], energy_policy="acquisition"),
                   substrate=OpticalMaterial(delta=CXRO_SI[0], beta=CXRO_SI[1], energy_policy="acquisition"))


def _gi(**changes):
    from xrd_tools.integrate.stitch_gi import StitchGI
    return StitchGI(cuts=("q_ip", "q_oop"), incidence_motor="eta", sample_orientation=2, **changes)


def test_t1_an_uncorrected_gi_stitch_keeps_its_identity_record_and_replay_payload():
    """P: without corrections the GI value's identity, record and notebook payload are the ones a GI Stitch had."""
    from xrd_tools.notebooks.operation_replay import _decode, _encode
    gi = _gi()
    assert getattr(gi, "corrections", None) is None
    assert gi.identity() == ("stitch-gi-v3", ("q_ip", "q_oop"), "eta", None, None, 0.0, 2,
                             (("mu", None), ("phi", None)), None, None)
    record = gi.to_provenance()
    assert "corrections" not in record and "corrections_digest" not in record
    payload = _encode(gi, Path("/project"))
    assert "corrections" not in payload["fields"]
    assert _decode(payload, Path("/project"), Path("/output")) == gi


def test_t1_the_corrections_join_the_identity_and_the_record_and_round_trip():
    """F: a corrected GI value's identity carries the spec's digest, its record the spec and digest, and the record
    decodes to the same value; a record whose spec does not match its digest refuses."""
    from xrd_tools.integrate.stitch_gi import StitchGI
    spec = _spec()
    gi = _gi(corrections=spec)
    assert gi.identity()[-1] == ("gi-corrections-v1", spec.digest())
    assert gi.identity() != _gi().identity()
    record = gi.to_provenance()
    assert record["corrections"] == spec.to_dict() and record["corrections_digest"] == spec.digest()
    assert StitchGI.from_provenance(record) == gi
    assert StitchGI.from_provenance(_gi().to_provenance()) == _gi()
    tampered = dict(record, corrections_digest="0" * 64)
    with pytest.raises(ValueError, match="digest"):
        StitchGI.from_provenance(tampered)


def test_t1_an_inactive_spec_is_no_correction_and_the_specular_check_is_int_s():
    """F: an inactive spec is held as no correction (the uncorrected identity); Int's specular check refuses."""
    from xrd_tools.corrections.grazing import GICorrections
    assert _gi(corrections=GICorrections()).corrections is None
    assert _gi(corrections=GICorrections()).identity() == _gi().identity()
    with pytest.raises(ValueError, match="specular"):
        _gi(corrections=_spec(specular_check=True))
    with pytest.raises(TypeError, match="GICorrections"):
        _gi(corrections=_spec().to_dict())
    # refraction is a GI value's option; where it is not yet applied (XU, a Stitch 2D, an I(q) chi window) the plan and
    # the producer refuse it by name (T3's scope rows)
    assert _gi(corrections=_spec(refraction=True)).corrections.refraction


def test_t1_the_notebook_replay_round_trips_a_corrected_gi_stitch():
    """F: the notebook operation replay encodes the spec with its own schema and decodes the same corrected value."""
    from xrd_tools.notebooks.operation_replay import _decode, _encode
    gi = _gi(corrections=_spec())
    payload = _encode(gi, Path("/project"))
    assert payload["fields"]["corrections"] == {"$gi_corrections": _spec().to_dict()}
    assert _decode(payload, Path("/project"), Path("/output")) == gi


# ---- T2a, T2b (native): the physical pose from the Stitch's own circles, and f.G once per frame ----------------------

def _rotation(axis, degrees):
    """A right-handed rotation about lab axis 0, 1 or 2 (the test's own, independent of the product's)."""
    import numpy as np
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m = np.eye(3)
    m[i, i] = m[j, j] = c
    m[i, j], m[j, i] = -s, s
    return m


def _circle_normal(mu, eta, chi, phi):
    """psic's sample normal from its circles in the SURFACE lab frame (x up, y along the beam, z horizontal):
    mu about x+, eta about z-, chi about y+, phi about z- (outermost first), acting on the sample's +z."""
    import numpy as np
    pose = _rotation(0, mu) @ _rotation(2, -eta) @ _rotation(1, chi) @ _rotation(2, -phi)
    return pose @ np.array((0.0, 0.0, 1.0))


def _arm_series(deltas, nus):
    import numpy as np
    from tests.core.test_stacked_arm_extension import _calibration
    from xrd_tools.core.geometry import Diffractometer
    from xrd_tools.core.geometry.stacked_arm import StackedDetectorArm
    from xrd_tools.integrate.multi import create_multigeometry_integrator_series_from_geometry
    arm = StackedDetectorArm(nu_motor="nu", del_motor="del", nu_offset=.01, del_offset=-.02)
    diff = Diffractometer.from_pyfai_goniometer(arm.to_pyfai_goniometer(_calibration()),
                                                source_motors={"del_angle": "del", "nu_angle": "nu"})
    return create_multigeometry_integrator_series_from_geometry(
        diff, {"del": np.asarray(deltas, dtype=float), "nu": np.asarray(nus, dtype=float)})


def _independent_terms(spec, integrator, normal, shape):
    """The oracle's horizon, G and f at the producer's own pixel rays (pyFAI's positions: z beam, y rows, x columns;
    psic: x up along the rows, y the beam, z against the columns) and the circles' normal, by the physical dot-product
    definitions, with Int's field kernel and footprint at those angles."""
    import numpy as np
    from xrd_tools.corrections.grazing import film_field_factor
    from xrd_tools.corrections.optics import optical_constants
    positions = np.asarray(integrator.position_array(shape, corners=False), dtype=np.float64)
    rays = np.stack((positions[..., 1], positions[..., 0], -positions[..., 2]), axis=-1)
    k_out = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    incidence = float(np.arcsin(-normal[1]))  # -k_in.n with k_in = (0, 1, 0)
    exit_angle = np.arcsin(np.clip(k_out @ normal, -1.0, 1.0))
    horizon = (exit_angle <= 0.0) | (exit_angle >= np.pi / 2)
    energy = 1.239841984e-6 / integrator.wavelength
    spec = spec.bound(energy) if spec.needs_reference_energy else spec
    film, substrate = optical_constants(spec.film, energy), optical_constants(spec.substrate, energy)
    optical = np.ones(shape, dtype=np.float32)  # Int's terms hold G in float32
    optical[~horizon] = film_field_factor(incidence, exit_angle[~horizon], film=film,
                                          thickness_m=spec.film_thickness_m, substrate=substrate,
                                          fresnel=spec.fresnel, absorption=spec.absorption)
    return horizon, optical, spec.footprint.factor(incidence), rays, incidence


@pytest.mark.parametrize("parallax", [False, True], ids=["no-parallax", "parallax"])
def test_t2a_the_native_physical_pose_comes_from_the_circles_and_the_producer_s_rays(parallax):
    """F (T2a): at a tilted pose (chi 90.6 degrees, orientation 2) and two incidences, a corrected native frame's
    horizon, G and f equal the oracle's from an independently built circle normal and the producer's own pixel rays,
    rtol 1e-12 for nonzero G and f; the oracle's ray frame is first checked against pyFAI's fiber q_oop at the
    pyFAI angles of that normal (the theta and tilt parameters the frame records, not the physical incidence)."""
    import numpy as np
    import pyFAI.units as U
    from xrd_tools.integrate import pyfai_numexpr
    from xrd_tools.integrate.gid import _fiber_from_integrator
    from xrd_tools.integrate.multi import _corrected_frame
    from xrd_tools.integrate.stitch_gi import StitchGI
    gi = StitchGI(cuts=("q_oop",), incidence_motor="eta", tilt_motor="chi", sample_orientation=2,
                  corrections=_acquisition_spec())
    integrators = list(_arm_series((1.0, 1.5), (0.5, 1.0)))
    for integrator, eta in zip(integrators, (0.3, 0.5)):
        if parallax:
            integrator.enable_parallax(True, sensor_material="Si", sensor_thickness=320e-6)
        shape = tuple(integrator.detector.shape)
        metadata = {"eta": eta, "chi": 90.6}
        normal = _circle_normal(0.0, eta, 90.6, 0.0)
        np.testing.assert_allclose(gi.normal(metadata), normal, rtol=0, atol=1e-15)
        theta, tilt = gi.pyfai_angles(gi.normal(metadata))
        assert abs(abs(tilt) - 0.6) < 0.01  # a tilted pose: pyFAI's tilt parameter
        horizon, optical, footprint, rays, incidence = _independent_terms(gi.corrections, integrator, normal, shape)
        assert 0 < np.count_nonzero(horizon) < horizon.size  # the frame straddles the sample horizon
        # the oracle's ray frame against pyFAI's own fiber route: q_oop = k0 (k_out - k_in).n
        fiber = _fiber_from_integrator(integrator, incident_angle=theta, tilt_angle=tilt, sample_orientation=2)
        q_oop = np.asarray(fiber.array_from_unit(shape, "center", U.get_unit_fiber(
            "qoop_A^-1", incident_angle=np.radians(theta), tilt_angle=np.radians(tilt), sample_orientation=2),
            scale=True))
        k0 = 2 * np.pi / (integrator.wavelength * 1e10)
        k_out = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
        np.testing.assert_allclose(k0 * (k_out @ normal + np.sin(incidence)), q_oop, rtol=0, atol=1e-8)
        flat, monitor, mask, terms = _corrected_frame(
            gi.corrections, integrator, shape, (theta, tilt), gi.normal(metadata), None, flat=None, monitor=2.0,
            mask=None, lock=pyfai_numexpr.PYFAI_NUMEXPR_LOCK)
        assert terms.theta_deg == theta and terms.tilt_deg == tilt
        assert terms.incidence_rad == pytest.approx(incidence, rel=1e-12, abs=0)
        np.testing.assert_array_equal(terms.horizon, horizon)
        np.testing.assert_allclose(terms.optical[~horizon], optical[~horizon], rtol=1e-12, atol=0)
        assert terms.footprint_factor == pytest.approx(footprint, rel=1e-12, abs=0) and footprint > 1
        assert monitor == pytest.approx(2.0 * footprint, rel=1e-15, abs=0)
        np.testing.assert_allclose(flat[~mask], terms.optical[~mask], rtol=0, atol=0)  # G alone, no user flat
        assert np.all(mask[horizon])  # the horizon left out of every pass


def _stitch_two_frames(spec, *, normalization, frames=((1.0, 0.5, 0.3), (1.6, 0.9, 0.5)), flat=None, cuts=("q_oop",)):
    """A two-frame native GI Stitch 1D (del, nu, eta per frame) with corrections ``spec`` (None: none), through the
    streaming entry the Stitch operation runs, and the frames' integrators."""
    import numpy as np
    from xrd_tools.integrate.multi import stitch_1d_streaming
    from xrd_tools.integrate.stitch_gi import StitchGI
    series = _arm_series([f[0] for f in frames], [f[1] for f in frames])
    gi = StitchGI(cuts=cuts, incidence_motor="eta", tilt_motor="chi", sample_orientation=2, corrections=spec,
                  oop_range=(0.0, 4.0), ip_range=(-6.0, 6.0))
    normals = [gi.normal({"eta": f[2], "chi": 90.6}) for f in frames]
    angles = [gi.pyfai_angles(normal) for normal in normals]
    rng = np.random.default_rng(17)
    shape = tuple(next(iter(series)).detector.shape)
    images = [rng.uniform(20.0, 80.0, shape) for _ in frames]
    out = stitch_1d_streaming(images, len(frames), series.__iter__, npt=48, radial_range=(0.2, 3.0),
                              correct_solid_angle=True, polarization_factor=0.99, normalization=normalization,
                              flat=flat, gi=gi, gi_angles=angles, gi_normals=normals, method="full")
    return out, images, list(series), gi, angles, normals


def _merged_sums(spec, normalization, frames=((1.0, 0.5, 0.3), (1.6, 0.9, 0.5))):
    """The producer's raw merged pyFAI result for ``_stitch_two_frames``' Stitch (the same frames and images)."""
    import numpy as np
    from xrd_tools.integrate.multi import _streaming_multigeometry
    from xrd_tools.integrate.stitch_gi import StitchGI
    series = _arm_series([f[0] for f in frames], [f[1] for f in frames])
    gi = StitchGI(cuts=("q_oop",), incidence_motor="eta", tilt_motor="chi", sample_orientation=2, corrections=spec,
                  oop_range=(0.0, 4.0), ip_range=(-6.0, 6.0))
    normals = [gi.normal({"eta": f[2], "chi": 90.6}) for f in frames]
    rng = np.random.default_rng(17)
    shape = tuple(next(iter(series)).detector.shape)
    images = [rng.uniform(20.0, 80.0, shape) for _ in frames]
    return _streaming_multigeometry(
        images, len(frames), series.__iter__, mode="1d", npt_rad=48, npt_azim=1, unit="q_A^-1", method="full",
        radial_range=(0.2, 3.0), azimuth_range=None, mask=None, normalization=normalization,
        correct_solid_angle=True, error_model=None, polarization_factor=0.99, gi=gi,
        gi_angles=[gi.pyfai_angles(normal) for normal in normals], gi_normals=normals)


def test_t2b_native_f_and_g_enter_each_frame_once_numerator_denominator_and_ratio():
    """F (T2b, native MultiGeometry and its fiber cut): two frames sharing bins, unequal monitors (1.0, 2.5) and
    footprints (incidence about 0.3 and 0.5 degrees), a nonconstant G and pixels below each frame's horizon: the
    merged numerator, denominator and their ratio equal, bin for bin, the sums of per-frame pyFAI passes given flat G,
    the monitor times f and the horizon left out (the cut likewise with its fiber pass)."""
    import numpy as np
    from pyFAI.multi_geometry import MultiGeometry
    from xrd_tools.integrate.detector_mask import mask_with_detector
    from xrd_tools.integrate.multi import _gi_frame_sums, gi_cut_result
    spec = _acquisition_spec()
    monitors = (1.0, 2.5)
    (result, diagnostics, cuts), images, integrators, gi, angles, normals = _stitch_two_frames(
        spec, normalization=list(monitors))
    signal = normalization = 0.0
    cut_parts = []
    factors = []
    for image, integrator, monitor, angle, normal in zip(images, integrators, monitors, angles, normals):
        shape = image.shape
        horizon, optical, footprint, _rays, _incidence = _independent_terms(spec, integrator, normal, shape)
        assert np.ptp(optical[~horizon]) > 0 and np.any(horizon)
        factors.append(footprint)
        mask = np.asarray(mask_with_detector(integrator, horizon), dtype=bool)
        part = MultiGeometry([integrator], unit="q_A^-1", radial_range=(0.2, 3.0), azimuth_range=None,
                             threadpoolsize=0).integrate1d(
            [image], 48, correctSolidAngle=True, polarization_factor=0.99, normalization_factor=[monitor * footprint],
            lst_mask=[mask], lst_flat=[optical], method="full")
        signal = signal + np.asarray(part.sum_signal)
        normalization = normalization + np.asarray(part.sum_normalization)
        cut_parts.append(_gi_frame_sums(integrator, image, angle, gi, {"q_ip": gi.ip_range, "q_oop": gi.oop_range},
                                        48, mask=mask, correct_solid_angle=True, polarization_factor=0.99,
                                        dark=None, flat=optical, monitor=monitor * footprint)[0])
        integrator.reset(collect_garbage=False)
    assert factors[0] != pytest.approx(factors[1], rel=1e-3)  # unequal footprints
    occupied = normalization > 0
    # the producer's raw merged sums (its pyFAI result, the one stitch_1d_streaming publishes from), then the ratio
    raw, _gi_totals, _profile = _merged_sums(spec, list(monitors))
    np.testing.assert_allclose(np.asarray(raw.sum_signal), signal, rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.asarray(raw.sum_normalization), normalization, rtol=1e-12, atol=0)
    np.testing.assert_allclose(diagnostics.normalization, normalization, rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.asarray(result.intensity)[occupied], signal[occupied] / normalization[occupied],
                               rtol=1e-6, atol=0)  # the published intensity is pyFAI's float32
    totals = [sum(part[i] for part in cut_parts) for i in range(3)] + [cut_parts[0][3]]
    expected, expected_diagnostics = gi_cut_result(totals, "qoop_A^-1")
    (cut, cut_diagnostics), = cuts
    np.testing.assert_allclose(cut_diagnostics.normalization, expected_diagnostics.normalization, rtol=1e-12, atol=0)
    np.testing.assert_allclose(cut.intensity, expected.intensity, rtol=1e-12, atol=0, equal_nan=True)


def test_t2b_native_footprint_only_keeps_the_mask_and_corrections_off_keep_the_bytes():
    """F (footprint only) and P (off): a footprint-only spec divides each frame by its own f without masking a pixel
    (the uncorrected run with each monitor times f, bit for bit); an inactive spec is the uncorrected run's bytes."""
    import numpy as np
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    plain, *_ = _stitch_two_frames(None, normalization=[1.0, 2.5])
    off, *_ = _stitch_two_frames(GICorrections(), normalization=[1.0, 2.5])
    for mine, theirs in zip((off[0].intensity, off[1].normalization, off[1].coverage),
                            (plain[0].intensity, plain[1].normalization, plain[1].coverage)):
        np.testing.assert_array_equal(mine, theirs)
    footprint = GICorrections(footprint=Footprint("unbounded"))
    (result, diagnostics, _), _images, _integrators, gi, _angles, normals = _stitch_two_frames(
        footprint, normalization=[1.0, 2.5])
    f = [footprint.footprint.factor(float(np.arcsin(-normal[1]))) for normal in normals]
    scaled, *_ = _stitch_two_frames(None, normalization=[1.0 * f[0], 2.5 * f[1]])
    np.testing.assert_array_equal(diagnostics.coverage, scaled[1].coverage)  # the same pixels
    np.testing.assert_allclose(result.intensity, scaled[0].intensity, rtol=1e-12, atol=0, equal_nan=True)


def test_t2b_native_a_newly_invalid_weight_on_an_eligible_pixel_refuses(monkeypatch):
    """F (T2b): a G that is not finite on a pixel still eligible refuses the Stitch before it merges anything."""
    import numpy as np
    from xrd_tools.corrections import grazing
    original = grazing.film_field_factor

    def poisoned(*args, **kwargs):
        values = np.array(original(*args, **kwargs), dtype=np.float64)
        values.flat[0] = np.nan
        return values
    monkeypatch.setattr(grazing, "film_field_factor", poisoned)
    with pytest.raises(ValueError, match="nonpositive or not finite"):
        _stitch_two_frames(_acquisition_spec(), normalization=[1.0, 2.5])


def test_t2b_native_corrected_frame_workers_merge_the_same_bytes_as_one():
    """F (T2b): with corrections, frames integrated on two worker threads (each building its own terms) merge, bit for
    bit, the sums one worker merges (the frame workers' contract, ``_streaming_multigeometry``)."""
    import numpy as np
    from xrd_tools.integrate import multi
    spec = _acquisition_spec()
    frames = ((1.0, 0.5, 0.3), (1.6, 0.9, 0.5), (2.2, 1.3, 0.4))
    one = _merged_sums(spec, [1.0, 2.5, 1.7], frames=frames)
    original = multi._streaming_multigeometry

    def two_workers(*args, **kwargs):
        return original(*args, **{**kwargs, "workers": 2})
    try:
        multi._streaming_multigeometry = two_workers
        two = _merged_sums(spec, [1.0, 2.5, 1.7], frames=frames)
    finally:
        multi._streaming_multigeometry = original
    for name in ("sum_signal", "sum_normalization", "count"):
        np.testing.assert_array_equal(getattr(two[0], name), getattr(one[0], name))
    for mine, theirs in zip(two[1][0][:3], one[1][0][:3]):
        np.testing.assert_array_equal(mine, theirs)


# ---- T2a, T2b (the headless legacy histogram adapter and XU) --------------------------------------------------------

def test_t2b_the_headless_histogram_applies_int_s_terms_at_the_pose_projection_never_gi_normalization(monkeypatch):
    """F (T2a, T2b; the supported headless legacy Stitch adapter): each frame's weight is the base weight times Int's
    f.G of the stack's shared spec at the frame's pose (physical incidence asin(sin theta cos t), tilt 0.6 degrees),
    the optics at the stack's own energy; the horizon is left out; the monitor stays on the signal; and the legacy
    ``gi_normalization`` is never applied as well."""
    import numpy as np
    from tests.core.test_stitch_gi import _ai, _ring
    from xrd_tools.corrections.grazing import GICorrectionStack, gi_frame_terms
    from xrd_tools.integrate.stitch_hist import _as_fiber, pyfai_gi_q_frames
    stack = GICorrectionStack(material="Si", energy_eV=12398.4, footprint=True, fresnel=True, absorption=True)

    def refused(*args, **kwargs):
        raise AssertionError("gi_normalization applied")
    monkeypatch.setattr(GICorrectionStack, "gi_normalization", refused)
    integrators, images = [_ai(rot2=0.010), _ai(rot2=0.012)], [_ring(1), _ring(2)]
    frames = list(pyfai_gi_q_frames(images, integrators, gi=stack, incident_angles_deg=[0.3, 0.5],
                                    sample_orientation=1, tilt_deg=0.6, normalization=[1.0, 2.5]))
    spec = stack.to_spec()
    for (q, chi, signal, weight), ai, image, theta, monitor in zip(frames, integrators, images, (0.3, 0.5),
                                                                   (1.0, 2.5)):
        np.testing.assert_array_equal(signal, np.asarray(image, dtype=float) / monitor)
        terms = gi_frame_terms(spec, _as_fiber(ai), theta_deg=theta, tilt_deg=0.6, sample_orientation=1,
                               shape=image.shape, energy_eV=12398.4)
        assert terms.incidence_rad == pytest.approx(
            np.arcsin(np.sin(np.radians(theta)) * np.cos(np.radians(0.6))), rel=1e-14, abs=0)
        assert 0 < np.count_nonzero(terms.horizon) < terms.horizon.size
        expected = terms.footprint_factor * np.asarray(terms.optical, dtype=np.float64)
        expected[terms.horizon] = np.nan
        np.testing.assert_allclose(weight, expected, rtol=1e-12, atol=0, equal_nan=True)
        assert np.array_equal(np.isnan(q), terms.horizon)


def _xu_two_frames(tmp_path, transferred, spec, captured, radial_range=(0.1, 3.0), preview=None, **extra):
    """A two-frame XU GI Stitch 1D (unequal monitors, incidences and a tilted chi), each frame's histogram arrays and
    its lease's lab q captured; ``extra`` passes on (a Stitch 2D's ``map_grid``, I(q)'s ``azimuth_range_1d``)."""
    import numpy as np
    from tests.core.test_xu_extended_arm import SHAPE, _receipt
    from xrd_tools.integrate import xu_stitch
    from xrd_tools.integrate.stitch_gi import StitchGI
    # low detector angles (beyond the export's validated poses, admitted explicitly) straddle the sample horizon
    poses = {1: (1.0, 2.0, 0.3, 1.0), 2: (1.5, 2.5, 0.5, 2.5)}

    class Source:
        frame_indices = (1, 2)

        def metadata_for(self, label):
            delta, nu, eta, monitor = poses[label]
            return {"del": delta, "nu": nu, "eta": eta, "chi": 90.6, "mon": monitor}

        def load_frame(self, label):
            return np.random.default_rng(label).uniform(20.0, 80.0, SHAPE).astype(np.float32)
    histograms, magnitude = xu_stitch._xu_frame_histograms, xu_stitch.XuPowderQFrameLease.q_magnitude

    def histogram(arrays, owned, **kwargs):
        captured.setdefault("arrays", []).append({name: None if arrays[name] is None else np.array(arrays[name])
                                                  for name in ("image", "q", "valid", "weights", "chi")})
        return histograms(arrays, owned, **kwargs)

    def lab_q(self):
        captured.setdefault("q", []).append(tuple(np.array(value) for value in self._values))
        return magnitude(self)
    xu_stitch._xu_frame_histograms, xu_stitch.XuPowderQFrameLease.q_magnitude = histogram, lab_q
    try:
        gi = StitchGI(("q_oop",), incidence_motor="eta", tilt_motor="chi", corrections=spec, oop_range=(0.0, 1.5),
                      ip_range=(-4.0, 4.0))
        return xu_stitch.run_xu_hist_stitch_1d(_receipt(tmp_path, transferred[0]), Source(), frame_indices=(1, 2),
                                               npt=48, radial_range=radial_range, monitor_key="mon", gi=gi,
                                               max_frame_bytes=8 * 1024 * 1024, allow_extrapolation=True,
                                               preview=preview, **extra), poses
    finally:
        xu_stitch._xu_frame_histograms, xu_stitch.XuPowderQFrameLease.q_magnitude = histograms, magnitude


def test_t2a_t2b_xu_multiplies_its_weight_by_f_g_from_its_own_lab_rays(tmp_path):
    """F (T2a, T2b; XU): each frame keeps its signal (the monitor divisor stays there) and its q, leaves the horizon out
    of its valid pixels and multiplies its producer weight by f.G, equal at rtol 1e-12 to the oracle's from the
    lease's own lab rays (elastic k_in + q/k0) and an independently built circle normal; the merged weight is the sum
    of those weights over each bin."""
    import numpy as np
    from tests.core.test_stacked_arm_extension import ANGLES
    from tests.core.test_xu_extended_arm import _record
    from xrd_tools.corrections.grazing import film_field_factor
    from xrd_tools.corrections.optics import optical_constants
    from xrd_tools.integrate.xu_transfer import transfer_arm_to_xu as transfer
    transferred = transfer(_record(), validation_angles=ANGLES)
    plain_captured, corrected_captured = {}, {}
    plain, _ = _xu_two_frames(tmp_path / "plain", transferred, None, plain_captured)
    spec = _acquisition_spec()
    corrected, poses = _xu_two_frames(tmp_path / "corrected", transferred, spec, corrected_captured)
    acquisition_energy = float(transferred[0]["acquisition"]["energy_eV"])
    bound = spec.bound(acquisition_energy)
    film = optical_constants(bound.film, acquisition_energy)
    substrate = optical_constants(bound.substrate, acquisition_energy)
    wavelength_A = None
    expected_weight_sum = np.zeros(48)
    edges = np.linspace(0.1, 3.0, 49)
    for frame, (before, after, q) in enumerate(zip(plain_captured["arrays"], corrected_captured["arrays"],
                                                   corrected_captured["q"])):
        _delta, _nu, eta, _monitor = poses[frame + 1]
        np.testing.assert_array_equal(after["image"], before["image"])
        np.testing.assert_array_equal(after["q"], before["q"])
        normal = _circle_normal(0.0, eta, 90.6, 0.0)
        magnitude = np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2)
        if wavelength_A is None:  # the lease's elastic q at the XU mapping wavelength: |k_in + q/k0| = 1
            ok = np.isfinite(magnitude) & (magnitude > 0)
            k0 = float(np.median((magnitude[ok] ** 2) / (-2.0 * q[1][ok])))
            wavelength_A = 2 * np.pi / k0
        rays = np.stack((q[0] / k0, 1.0 + q[1] / k0, q[2] / k0), axis=-1)
        k_out = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
        incidence = float(np.arcsin(-normal[1]))
        exit_angle = np.arcsin(np.clip(k_out @ normal, -1.0, 1.0))
        horizon = (exit_angle <= 0.0) | (exit_angle >= np.pi / 2)
        assert 0 < np.count_nonzero(horizon & before["valid"]) < np.count_nonzero(before["valid"])
        np.testing.assert_array_equal(after["valid"], before["valid"] & ~horizon)
        optical = np.ones(horizon.shape, dtype=np.float32)
        optical[~horizon] = film_field_factor(incidence, exit_angle[~horizon], film=film,
                                              thickness_m=bound.film_thickness_m, substrate=substrate,
                                              fresnel=bound.fresnel, absorption=bound.absorption)
        factor = bound.footprint.factor(incidence) * optical.astype(np.float64)
        keep = after["valid"]
        np.testing.assert_allclose(after["weights"][keep], before["weights"][keep] * factor[keep], rtol=1e-12, atol=0)
        expected_weight_sum += np.histogram(after["q"][keep], edges, weights=after["weights"][keep])[0]
    np.testing.assert_allclose(corrected.diagnostics.normalization, expected_weight_sum, rtol=1e-12, atol=0)


# ---- 6b closure (the advisor's checks): the 2-D passes, a user flat, and run_stitch's own wiring ----------------------

def _per_frame_oracle(spec, frames, *, flat=None, npt_rad=40, npt_azim=24, npt_1d=48):
    """The per-frame pyFAI passes a corrected 2-D native Stitch makes, given the oracle's flat (user flat x G), monitor
    x f and mask (the horizon, the detector's and the dead flat pixels): the q-chi map's, the profile's and the GI
    map's summed denominators, and the producer's own raw sums for the same frames."""
    import numpy as np
    from pyFAI.multi_geometry import MultiGeometry
    from xrd_tools.corrections.frame_preparation import correction_image
    from xrd_tools.integrate.detector_mask import mask_with_detector
    from xrd_tools.integrate.multi import _gi_frame_sums, _streaming_multigeometry
    from xrd_tools.integrate.stitch_gi import StitchGI
    series = _arm_series([f[0] for f in frames], [f[1] for f in frames])
    gi = StitchGI(cuts=("q_ip", "q_oop"), incidence_motor="eta", tilt_motor="chi", sample_orientation=2,
                  corrections=spec, oop_range=(0.0, 4.0), ip_range=(-6.0, 6.0))
    normals = [gi.normal({"eta": f[2], "chi": 90.6}) for f in frames]
    angles = [gi.pyfai_angles(normal) for normal in normals]
    monitors = [1.0 + 1.5 * i for i in range(len(frames))]
    rng = np.random.default_rng(23)
    shape = tuple(next(iter(series)).detector.shape)
    images = [rng.uniform(20.0, 80.0, shape) for _ in frames]
    common = dict(unit="q_A^-1", method="full", radial_range=(0.2, 3.0), azimuth_range=(-60.0, 60.0),
                  correct_solid_angle=True, polarization_factor=0.99)
    raw = _streaming_multigeometry(images, len(frames), series.__iter__, mode="2d", npt_rad=npt_rad,
                                   npt_azim=npt_azim, mask=None, normalization=monitors, error_model=None,
                                   flat=flat, gi=gi, gi_angles=angles, gi_normals=normals, profile_npt=npt_1d,
                                   gi_map_npt=(npt_rad, npt_azim), profile_radial_range=(0.2, 3.0),
                                   profile_azimuth_range=(-60.0, 60.0), **common)
    user, dead = correction_image(flat, "flat", min_fraction=0.1) if flat is not None else (None, None)
    totals = {"map": 0.0, "profile": 0.0, "gi_map": 0.0}
    for image, integrator, monitor, angle, normal in zip(images, list(series), monitors, angles, normals):
        horizon, optical, footprint, _rays, _incidence = _independent_terms(spec, integrator, normal, shape)
        excluded = horizon if dead is None else horizon | dead
        mask = np.asarray(mask_with_detector(integrator, excluded), dtype=bool)
        weight = optical if user is None else (np.asarray(user, dtype=np.float64) * optical)
        options = dict(correctSolidAngle=True, polarization_factor=0.99, normalization_factor=[monitor * footprint],
                       lst_mask=[mask], lst_flat=[weight], method="full")
        geometry = MultiGeometry([integrator], unit="q_A^-1", radial_range=(0.2, 3.0), azimuth_range=(-60.0, 60.0),
                                 threadpoolsize=0)
        totals["map"] = totals["map"] + np.asarray(geometry.integrate2d([image], npt_rad, npt_azim,
                                                                        **options).sum_normalization)
        totals["profile"] = totals["profile"] + np.asarray(geometry.integrate1d([image], npt_1d,
                                                                                **options).sum_normalization)
        totals["gi_map"] = totals["gi_map"] + _gi_frame_sums(
            integrator, image, angle, gi, {"q_ip": gi.ip_range, "q_oop": gi.oop_range}, npt_1d, mask=mask,
            correct_solid_angle=True, polarization_factor=0.99, dark=None, flat=weight, monitor=monitor * footprint,
            map_npt=(npt_rad, npt_azim))[-1][1]
        integrator.reset(collect_garbage=False)
    return raw, totals


@pytest.mark.parametrize("user_flat", [False, True], ids=["G-alone", "user-flat-with-a-dead-pixel"])
def test_t2b_native_2d_map_profile_and_gi_map_each_take_f_g_once(user_flat):
    """F (T2b, the 2-D passes): a corrected native Stitch 2D's q-chi map, the I(q) profile beside it and its
    q_ip-q_oop map each sum the denominators of per-frame pyFAI passes given flat G (the user flat times G, its dead
    pixel left out), the monitor times f and the horizon left out, at rtol 1e-12."""
    import numpy as np
    frames = ((1.0, 0.5, 0.3), (1.6, 0.9, 0.5))
    flat = None
    if user_flat:
        shape = tuple(next(iter(_arm_series((1.0,), (0.5,)))).detector.shape)
        flat = np.random.default_rng(5).uniform(0.9, 1.1, shape).astype(np.float32)
        flat[100, 700] = 0.0  # a dead flat pixel: excluded, never a refused weight
    (result, gi_totals, profile), totals = _per_frame_oracle(_acquisition_spec(), frames, flat=flat)
    np.testing.assert_allclose(np.asarray(result.sum_normalization), totals["map"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.asarray(profile.sum_normalization), totals["profile"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(gi_totals[-1][1], totals["gi_map"], rtol=1e-12, atol=0)


def test_t2b_run_stitch_applies_the_corrections_through_its_own_circle_poses():
    """F (T2b at the owning entry point): ``run_stitch`` on a corrected native GI plan reads each frame's circles,
    and its I(q) equals the streaming producer's given those frames' own normals and pyFAI angles; the uncorrected
    plan's I(q) differs."""
    import numpy as np
    from tests.core.test_stacked_arm_extension import _calibration
    from xrd_tools.analysis.plans import StitchPlan, run_stitch
    from xrd_tools.core.geometry import Diffractometer
    from xrd_tools.core.geometry.stacked_arm import StackedDetectorArm
    from xrd_tools.core.scan import ScanFrame
    from xrd_tools.integrate.multi import stitch_1d_streaming
    from xrd_tools.integrate.stitch_gi import StitchGI
    from xrd_tools.sources import MemoryFrameSource
    poses = ((1.0, 0.5, 0.3), (1.6, 0.9, 0.5))
    arm = StackedDetectorArm(nu_motor="nu", del_motor="del", nu_offset=.01, del_offset=-.02)
    diff = Diffractometer.from_pyfai_goniometer(arm.to_pyfai_goniometer(_calibration()),
                                                source_motors={"del_angle": "del", "nu_angle": "nu"})
    shape = tuple(next(iter(_arm_series((1.0,), (0.5,)))).detector.shape)
    images = [np.random.default_rng(31 + i).uniform(20.0, 80.0, shape) for i in range(len(poses))]

    def plan(spec):
        gi = StitchGI(cuts=("q_oop",), incidence_motor="eta", tilt_motor="chi", sample_orientation=2,
                      corrections=spec, oop_range=(0.0, 4.0), ip_range=(-6.0, 6.0))
        source = MemoryFrameSource([ScanFrame(i, image=images[i], metadata={"del": d, "nu": n, "eta": e, "chi": 90.6})
                                    for i, (d, n, e) in enumerate(poses)], name="gi-stitch")
        return gi, run_stitch(StitchPlan(diffractometer=diff, streaming_multigeometry=True, stitch_gi=gi, mode="1d",
                                         npt_1d=48, radial_range=(0.2, 3.0), method="full", max_eager_bytes=None),
                              source)
    gi, corrected = plan(_acquisition_spec())
    _gi_plain, plain = plan(None)
    normals = [gi.normal({"eta": e, "chi": 90.6}) for _d, _n, e in poses]
    direct, _diagnostics, _cuts = stitch_1d_streaming(
        images, len(poses), _arm_series([p[0] for p in poses], [p[1] for p in poses]).__iter__, npt=48,
        radial_range=(0.2, 3.0), correct_solid_angle=True, gi=gi, gi_angles=[gi.pyfai_angles(n) for n in normals],
        gi_normals=normals, method="full")
    mine = np.asarray(corrected.payload.intensity if hasattr(corrected, "payload") else corrected.result.intensity)
    np.testing.assert_allclose(mine, np.asarray(direct.intensity), rtol=1e-12, atol=0, equal_nan=True)
    theirs = np.asarray(plain.payload.intensity if hasattr(plain, "payload") else plain.result.intensity)
    assert not np.allclose(mine, theirs, equal_nan=True)


# ---- T1 (the record): an operation's published record carries the spec, each output's applied state and its holds ---

@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_t1_a_corrected_gi_stitch_records_its_spec_applied_state_and_holds_and_the_record_decodes(tmp_path, backend):
    """F (T1's record): a corrected GI Stitch operation's published record holds the spec and its digest, each
    output's applied state (Int's: footprint, Fresnel and absorption applied, refraction disabled, the horizon left
    out, measured coordinates) with the producer that binned it, and (native, 1-D over every chi) no GI hold; its GI value
    decodes to the plan's; reopened, the intensities differ from the uncorrected record's on the same axes. An
    uncorrected GI record keeps its holds and has no spec or applied state (P)."""
    import json
    from dataclasses import replace

    import h5py
    import numpy as np
    from tests.xdart.tools.test_stitch_native_gi import _SAMPLE, _gi_form
    from xrd_tools.analysis.module_transaction import ModuleDisposition
    from xrd_tools.analysis.stitch_operation import run_stitch_operation
    from xrd_tools.analysis.stitch_values import prepare_stitch_tool
    from xrd_tools.integrate.stitch_gi import StitchGI
    from xrd_tools.io.frame_view import read_frame_view
    import re
    spec = _acquisition_spec()
    # the fixtures' detectors lie on opposite sides of their beams (each backend's own calibration): the native
    # one below, so its sample is mounted surface down (chi -90, eta -0.3, pyFAI's orientation 3), a reflection
    # geometry with admitted pixels, as the XU one is with the header's chi 90 and eta 0.3
    native = backend == "multigeometry"
    gi = StitchGI(("q_ip",), incidence_motor="eta", tilt_motor="chi", sample_motors=_SAMPLE,
                  sample_orientation=3 if native else 2, corrections=spec)

    def run(value, name):
        (tmp_path / name).mkdir()
        form = _gi_form(tmp_path / name, backend, value)
        if native:
            header = Path(form.spec_path).read_text()
            Path(form.spec_path).write_text(re.sub(r"^(#P0 .*) 0\.3 0 90 -1\.7$", r"\1 -0.3 0 -90 -1.7", header,
                                                   flags=re.M))
        request = prepare_stitch_tool(form).request
        from xrd_tools.analysis.angular_support import AngularSupportPolicy  # "Record angular coverage" on
        result = run_stitch_operation(request, angular_support=AngularSupportPolicy(enabled=True))
        assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
        run_support.insert(0, result.angular_support)
        target = request.module.output.target
        with h5py.File(target, "r") as handle:
            return request, target, json.loads(handle["entry/stitch/provenance_json"][()])
    run_support = []
    request, target, recorded = run(gi, "corrected")
    _plain_request, plain_target, plain_recorded = run(replace(gi, corrections=None), "plain")
    record = recorded["plan"]["gi"]
    assert record["corrections"] == spec.to_dict() and record["corrections_digest"] == spec.digest()
    expected = {"q_total": "multigeometry" if native else "xu_histogram", "q_ip": "fiber" if native else "xu_histogram"}
    assert {name: value["producer"] for name, value in record["applied"].items()} == expected
    for value in record["applied"].values():
        state = value["state"]
        assert (state["footprint"], state["fresnel"], state["absorption"], state["refraction"], state["horizon"],
                state["coordinates"], state["spec_digest"]) == ("applied", "applied", "applied", "disabled", "applied",
                                                                "measured", spec.digest())
    # each Auto range spans the admitted pixels (T5): the form leaves I(q)'s range and the cut's bins Auto
    assert {name: value["state"]["range_origin"] for name, value in record["applied"].items()} == {
        "q_total": {"radial_range": "admitted_support"}, "q_ip": {"radial_range": "admitted_support"}}
    if native:  # refraction is held only where a Stitch does not yet apply it (2-D, a chi window)
        assert recorded["holds"] == ["2d-orientation-parity"]
        assert plain_recorded["holds"] == ["2d-orientation-parity", "gi-corrections"]
    assert not {"applied", "corrections", "corrections_digest"} & set(plain_recorded["plan"]["gi"])
    assert StitchGI.from_provenance(record) == request.plan.gi
    # T4's reopen: the saved angular support is the run's own (computed on the admitted geometry), read as saved
    from xrd_tools.io.stitch_record import read_stitch_record
    reopened = read_stitch_record(target).angular_support
    assert reopened is not None and reopened.reason is None and reopened.origin.value == "saved"
    ran = run_support[-1]  # the corrected run's profile (each run inserts at the front)
    assert ran is not None and ran.reason is None
    np.testing.assert_array_equal(np.asarray(reopened.supported_deg, dtype=float),  # the record's float32 cast
                                  np.asarray(ran.supported_deg, dtype=np.float32).astype(float))
    mine, theirs = (read_frame_view(path, 1, mode_1d="q_total") for path in (target, plain_target))
    np.testing.assert_array_equal(mine.axis_1d.values, theirs.axis_1d.values)
    assert not np.allclose(mine.intensity_1d, theirs.intensity_1d, equal_nan=True)


# ---- T5 (native): the corrected Auto bounds span the admitted pixels at every frame ----------------------------------

_T5_FRAMES = ((1.0, 0.5, 0.3), (2.6, 1.6, 0.4), (1.4, 0.8, 0.5))  # (del, nu, eta): the middle frame reaches furthest


def _admitted_centres(spec, frames, unit):
    """The oracle's admitted pixel-centre values of ``unit`` over every frame (the horizon from the circles' normal
    and the producer's rays, the detector's mask), and the same over every pixel."""
    import numpy as np
    from pyFAI import units
    admitted, every = [], []
    for integrator, (_d, _n, eta) in zip(_arm_series([f[0] for f in frames], [f[1] for f in frames]), frames):
        shape = tuple(integrator.detector.shape)
        horizon, _optical, _f, _rays, _ai = _independent_terms(spec, integrator, _circle_normal(0.0, eta, 90.6, 0.0),
                                                               shape)
        integrator.setChiDiscAtPi()
        values = np.asarray(integrator.array_from_unit(unit=units.to_unit(unit)), dtype=float)
        detector = integrator.detector.mask
        keep = ~horizon & (True if detector is None else ~np.asarray(detector, dtype=bool))
        admitted.append(values[keep])
        every.append(values.ravel())
        integrator.reset(collect_garbage=False)
    return np.concatenate(admitted), np.concatenate(every)


def test_t5_native_corrected_auto_bounds_span_the_admitted_pixels_of_every_frame():
    """F (T5, native ``_resolve_streaming_ranges``): a corrected Stitch's Auto I(q) range is the extent of the admitted
    pixel centres over all three frames (the middle frame's reach included; the horizon's pixels, which reach further,
    left out), where the uncorrected range keeps MultiGeometry's every-pixel guess (P); its Auto q_oop cut bins (pyFAI's
    no-split fiber histogram, ``_gi_bins``) span the admitted q_oop inside the authored q_ip window and count every
    pixel a generous range counts."""
    import numpy as np
    from xrd_tools.integrate.multi import _resolve_streaming_ranges, _streaming_multigeometry
    from xrd_tools.integrate.stitch_gi import StitchGI
    spec = _acquisition_spec()
    admitted, every = _admitted_centres(spec, _T5_FRAMES, "q_A^-1")
    series = _arm_series([f[0] for f in _T5_FRAMES], [f[1] for f in _T5_FRAMES])
    plain = _resolve_streaming_ranges(series.__iter__, 3, unit="q_A^-1", radial_range=None, azimuth_range=(-60, 60))
    assert plain[0] == (float(every.min()), float(every.max()))  # the uncorrected guess: every pixel (P)
    assert (float(admitted.min()), float(admitted.max())) != plain[0]  # the horizon's pixels reach beyond
    rng = np.random.default_rng(3)
    shape = tuple(next(iter(series)).detector.shape)
    images = [rng.uniform(20.0, 80.0, shape) for _ in _T5_FRAMES]

    def run(oop_range):
        gi = StitchGI(cuts=("q_oop",), incidence_motor="eta", tilt_motor="chi", sample_orientation=2,
                      corrections=spec, ip_range=(-1.5, 1.5), oop_range=oop_range)
        normals = [gi.normal({"eta": f[2], "chi": 90.6}) for f in _T5_FRAMES]
        return _streaming_multigeometry(
            images, 3, series.__iter__, mode="1d", npt_rad=48, npt_azim=1, unit="q_A^-1", method="full",
            radial_range=None, azimuth_range=None, mask=None, normalization=None, correct_solid_angle=True,
            error_model=None, polarization_factor=None, gi=gi, gi_angles=[gi.pyfai_angles(n) for n in normals],
            gi_normals=normals)
    auto, (cut,), _profile = run(None)
    radial = np.asarray(auto.radial, dtype=float)  # the producer's own Auto grid: its bin centres' outer edges
    step = (radial[-1] - radial[0]) / (len(radial) - 1)
    np.testing.assert_allclose((radial[0] - step / 2, radial[-1] + step / 2), (admitted.min(), admitted.max()),
                               rtol=1e-6, atol=0)
    bounds = _resolve_streaming_ranges(series.__iter__, 3, unit="q_A^-1", radial_range=None, azimuth_range=(-60, 60),
                                       excluded=lambda index, integrator: _excluded(spec, integrator, index))
    assert bounds[0] == (float(admitted.min()), float(admitted.max()))
    generous, (wide,), _ = run((-1.0, 10.0))
    assert float(np.sum(cut[2])) == float(np.sum(wide[2])) > 0  # every admitted pixel in the window, counted
    assert cut[3][0] >= wide[3][0] and cut[3][-1] <= wide[3][-1]


def _excluded(spec, integrator, index):
    import numpy as np
    shape = tuple(integrator.detector.shape)
    horizon, *_ = _independent_terms(spec, integrator, _circle_normal(0.0, _T5_FRAMES[index][2], 90.6, 0.0), shape)
    detector = integrator.detector.mask
    return horizon | (np.zeros(shape, bool) if detector is None else np.asarray(detector, dtype=bool))


def test_t5_native_stop_between_scouted_frames_and_a_named_refusal_when_nothing_is_admitted():
    """F (T5 with choice 8's ruling): the corrected scout asks Stop before each frame (a Stop during the first ends it
    before the second), and a corrected Stitch whose frames admit no pixel refuses by name."""
    import numpy as np
    from xrd_tools.integrate.multi import _resolve_streaming_ranges
    spec = _acquisition_spec()
    series = _arm_series([f[0] for f in _T5_FRAMES], [f[1] for f in _T5_FRAMES])
    calls = []

    class Stopped(RuntimeError):
        pass

    def check():
        calls.append(1)
        if len(calls) > 1:
            raise Stopped
    with pytest.raises(Stopped):
        _resolve_streaming_ranges(series.__iter__, 3, unit="q_A^-1", radial_range=None, azimuth_range=(-60, 60),
                                  excluded=lambda index, integrator: _excluded(spec, integrator, index),
                                  check_cancelled=check)
    assert len(calls) == 2  # the first frame scouted, the second never started
    with pytest.raises(ValueError, match="no pixel of the corrected Stitch is admitted"):
        _resolve_streaming_ranges(series.__iter__, 3, unit="q_A^-1", radial_range=None, azimuth_range=(-60, 60),
                                  excluded=lambda index, integrator: np.ones(integrator.detector.shape, dtype=bool))


def test_t5_xu_corrected_auto_bounds_span_the_admitted_pixels_of_every_frame(tmp_path):
    """F (T5, XU's radial scout): a corrected XU Stitch's Auto I(q) range is the extent of |q| over each frame's
    admitted pixels (its valid pixels above the horizon from the lease's own rays and an independent circle normal),
    where the uncorrected one spans every valid pixel (P)."""
    import numpy as np
    from tests.core.test_stacked_arm_extension import ANGLES
    from tests.core.test_xu_extended_arm import _record
    from xrd_tools.integrate.xu_transfer import transfer_arm_to_xu as transfer
    transferred = transfer(_record(), validation_angles=ANGLES)
    plain_captured, corrected_captured = {}, {}
    plain, _ = _xu_two_frames(tmp_path / "plain", transferred, None, plain_captured, radial_range=None)
    corrected, poses = _xu_two_frames(tmp_path / "corrected", transferred, _acquisition_spec(), corrected_captured,
                                      radial_range=None)
    admitted, every = [], []
    for frame, before in enumerate(plain_captured["arrays"]):
        q = corrected_captured["q"][-2 + frame]  # the frames' own leases (the scouts' come first)
        magnitude = np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2)
        ok = np.isfinite(magnitude) & (magnitude > 0)
        k0 = float(np.median((magnitude[ok] ** 2) / (-2.0 * q[1][ok])))
        rays = np.stack((q[0] / k0, 1.0 + q[1] / k0, q[2] / k0), axis=-1)
        normal = _circle_normal(0.0, poses[frame + 1][2], 90.6, 0.0)
        exit_angle = np.arcsin(np.clip((rays / np.linalg.norm(rays, axis=-1, keepdims=True)) @ normal, -1, 1))
        keep = before["valid"] & (exit_angle > 0) & (exit_angle < np.pi / 2)
        admitted.append(before["q"][keep])
        every.append(before["q"][before["valid"]])

    def edges(result):
        radial = np.asarray(result.payload.radial, dtype=float)
        step = (radial[-1] - radial[0]) / (len(radial) - 1)
        return radial[0] - step / 2, radial[-1] + step / 2
    admitted, every = np.concatenate(admitted), np.concatenate(every)
    np.testing.assert_allclose(edges(corrected), (admitted.min(), admitted.max()), rtol=1e-9, atol=0)
    np.testing.assert_allclose(edges(plain), (every.min(), every.max()), rtol=1e-9, atol=0)
    assert edges(plain)[0] < edges(corrected)[0] or edges(plain)[1] > edges(corrected)[1]


@pytest.mark.parametrize("authored", ["chi", "radial"])
def test_t5_xu_refracted_auto_axes_follow_the_authored_orthogonal_window(tmp_path, authored):
    import numpy as np

    from tests.core.test_stacked_arm_extension import ANGLES
    from tests.core.test_xu_extended_arm import _record
    from xrd_tools.integrate.xu_transfer import transfer_arm_to_xu as transfer

    transferred = transfer(_record(), validation_angles=ANGLES)
    spec = _refraction_spec()
    captured = {}
    _xu_two_frames(tmp_path / "reference", transferred, spec, captured, azimuth_range_1d=(-180.0, 180.0))
    q, chi = (np.concatenate([frame[key][frame["valid"]] for frame in captured["arrays"]])
              for key in ("q", "chi"))

    def extent(values):
        return float(values.min()), float(values.max())

    def edges(centres):
        step = (centres[-1] - centres[0]) / (len(centres) - 1)
        return centres[0] - step / 2, centres[-1] + step / 2

    if authored == "chi":
        profile_window = tuple(float(v) for v in np.quantile(chi, [0.05, 0.25]))
        map_window = tuple(float(v) for v in np.quantile(chi, [0.75, 0.95]))
        profile_q = extent(q[(chi >= profile_window[0]) & (chi <= profile_window[1])])
        map_q = extent(q[(chi >= map_window[0]) & (chi <= map_window[1])])
        assert profile_q != map_q and profile_q != extent(q) and map_q != extent(q)
        options = dict(radial_range=None, azimuth_range_1d=profile_window, map_grid=(24, 16, map_window))
        result, _ = _xu_two_frames(tmp_path / "separate-chi", transferred, spec, {}, **options)
        np.testing.assert_allclose(edges(result.payload.radial), profile_q, atol=1e-12)
        np.testing.assert_allclose(edges(result.map[0].radial), map_q, atol=1e-12)

        baseline = {}
        plain, _ = _xu_two_frames(tmp_path / "plain", transferred, None, baseline, **options)
        plain_q = extent(np.concatenate([frame["q"].ravel() for frame in baseline["arrays"]]))
        np.testing.assert_allclose(edges(plain.payload.radial), plain_q, atol=1e-12)
        np.testing.assert_allclose(edges(plain.map[0].radial), plain_q, atol=1e-12)
    else:
        radial_window = tuple(float(v) for v in np.quantile(q, [0.35, 0.65]))
        map_chi = extent(chi[(q >= radial_window[0]) & (q <= radial_window[1])])
        assert map_chi != extent(chi)
        result, _ = _xu_two_frames(tmp_path / "radial-window", transferred, spec, {}, radial_range=None,
                                   map_grid=(24, 16, None), map_unit="q_A^-1", map_radial_range=radial_window)
        np.testing.assert_allclose(edges(result.map[0].azimuthal), map_chi, atol=1e-12)
        np.testing.assert_allclose(edges(result.map[0].radial), radial_window, atol=1e-12)
        np.testing.assert_allclose(edges(result.payload.radial), extent(q), atol=1e-12)


def test_t1_native_optics_take_the_frozen_acquisition_energy_not_the_projection_wavelength(monkeypatch):
    """F (T1's optics energy): a native operation's frozen acquisition energy reaches the corrected producer as its
    optics energy (``StitchPlan.optics_energy_eV``, from ``metadata_energy_eV``), so typed optics bind there and not
    at the projection wavelength's energy (which a fitted offset moves); without one, each frame's wavelength's."""
    from xrd_tools.corrections import grazing
    seen = []
    original = grazing.gi_frame_terms_from_rays

    def spy(*args, **kwargs):
        seen.append(kwargs["energy_eV"])
        return original(*args, **kwargs)
    monkeypatch.setattr(grazing, "gi_frame_terms_from_rays", spy)
    _merged_sums(_acquisition_spec(), [1.0, 2.5])
    wavelength_energy = 1.239841984e-6 / next(iter(_arm_series((1.0,), (0.5,)))).wavelength
    assert seen and all(value == pytest.approx(wavelength_energy, rel=1e-12) for value in seen)
    seen.clear()
    from xrd_tools.integrate.multi import _streaming_multigeometry
    from xrd_tools.integrate.stitch_gi import StitchGI
    import numpy as np
    frames = ((1.0, 0.5, 0.3),)
    series = _arm_series([f[0] for f in frames], [f[1] for f in frames])
    gi = StitchGI(cuts=("q_oop",), incidence_motor="eta", tilt_motor="chi", sample_orientation=2,
                  corrections=_acquisition_spec(), oop_range=(0.0, 4.0), ip_range=(-6.0, 6.0))
    normals = [gi.normal({"eta": 0.3, "chi": 90.6})]
    image = np.random.default_rng(1).uniform(20, 80, tuple(next(iter(series)).detector.shape))
    _streaming_multigeometry([image], 1, series.__iter__, mode="1d", npt_rad=24, npt_azim=1, unit="q_A^-1",
                             method="full", radial_range=(0.2, 3.0), azimuth_range=None, mask=None, normalization=None,
                             correct_solid_angle=True, error_model=None, polarization_factor=None, gi=gi,
                             gi_angles=[gi.pyfai_angles(normals[0])], gi_normals=normals, optics_energy_eV=16990.0)
    assert seen == [16990.0]


def test_t5_run_stitch_stops_between_scouted_frames_with_two_frame_workers():
    """F (T5 with choice 8's ruling, at the owning entry point): a Stop raised while ``run_stitch`` scouts a corrected
    native Stitch's Auto range on two frame workers ends it with ``StitchCancelled`` before every frame is scouted."""
    import threading

    import numpy as np
    from tests.core.test_stacked_arm_extension import _calibration
    from xrd_tools.analysis.plans import StitchCancelled, StitchPlan, run_stitch
    from xrd_tools.core.geometry import Diffractometer
    from xrd_tools.core.geometry.stacked_arm import StackedDetectorArm
    from xrd_tools.core.scan import ScanFrame
    from xrd_tools.integrate import multi
    from xrd_tools.integrate.stitch_gi import StitchGI
    from xrd_tools.sources import MemoryFrameSource
    arm = StackedDetectorArm(nu_motor="nu", del_motor="del", nu_offset=.01, del_offset=-.02)
    diff = Diffractometer.from_pyfai_goniometer(arm.to_pyfai_goniometer(_calibration()),
                                                source_motors={"del_angle": "del", "nu_angle": "nu"})
    shape = tuple(next(iter(_arm_series((1.0,), (0.5,)))).detector.shape)
    poses = ((1.0, 0.5, 0.3), (1.6, 0.9, 0.5), (2.2, 1.3, 0.4), (2.8, 1.7, 0.35))
    source = MemoryFrameSource([ScanFrame(i, image=np.random.default_rng(i).uniform(20, 80, shape),
                                          metadata={"del": d, "nu": n, "eta": e, "chi": 90.6})
                                for i, (d, n, e) in enumerate(poses)], name="gi-stitch")
    gi = StitchGI(cuts=("q_oop",), incidence_motor="eta", tilt_motor="chi", sample_orientation=2,
                  corrections=_acquisition_spec(), oop_range=(0.0, 4.0), ip_range=(-6.0, 6.0))
    token, scouted = threading.Event(), []
    original = multi._scout_extents

    def stopping(*args, **kwargs):
        scouted.append(1)
        token.set()  # Stop pressed while the first frame is scouted
        return original(*args, **kwargs)
    multi._scout_extents = stopping
    try:
        with pytest.raises(StitchCancelled):
            run_stitch(StitchPlan(diffractometer=diff, streaming_multigeometry=True, stitch_gi=gi, mode="1d",
                                  npt_1d=48, radial_range=None, method="full", max_eager_bytes=None),
                       source, cancel_token=token, workers=2)
    finally:
        multi._scout_extents = original
    assert 1 <= len(scouted) < len(poses)


# ---- T3 (native 1-D): the refracted I(q) by fiber passes on |q|', the cuts on q_oop' ---------------------------------

def _refraction_spec():
    from dataclasses import replace
    return replace(_acquisition_spec(), refraction=True)


def _oracle_refracted(spec, integrator, eta):
    """The shared mapping at independently matched rays: q = k0 (k_out - k_in) from the producer's own rays (psic
    frame) and the circles' normal; q_oop' = q_oop + k0 [Re q1(ai) - sin ai + Re q1(af) - sin af] (the shared kernel);
    |q|' from the unchanged in-plane part. Per pixel above the horizon, in 1/A."""
    import numpy as np
    from xrd_tools.corrections.grazing import refracted_normal_sine
    from xrd_tools.corrections.optics import optical_constants
    shape = tuple(integrator.detector.shape)
    normal = _circle_normal(0.0, eta, 90.6, 0.0)
    positions = np.asarray(integrator.position_array(shape, corners=False), dtype=np.float64)
    rays = np.stack((positions[..., 1], positions[..., 0], -positions[..., 2]), axis=-1)
    k_out = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    k0 = 2 * np.pi / (integrator.wavelength * 1e10)
    q = k0 * (k_out - np.array((0.0, 1.0, 0.0)))
    q_oop = q @ normal
    q_ip2 = np.einsum("...i,...i->...", q, q) - q_oop ** 2
    si, sf = -normal[1], k_out @ normal
    energy = 1.239841984e-6 / integrator.wavelength
    film = optical_constants(spec.bound(energy).film, energy)
    up = sf > 0
    shift = np.zeros(shape)
    shift[up] = (refracted_normal_sine(sf[up], film.delta, film.beta) - sf[up]
                 + refracted_normal_sine(si, film.delta, film.beta) - si)
    q_oop_r = q_oop + k0 * shift
    return up, q_oop_r, np.sqrt(np.clip(q_ip2, 0, None) + q_oop_r ** 2), (float(film.delta), float(film.beta))


def test_t3_native_refracted_coordinates_are_the_shared_mapping_at_matched_rays_and_zero_optics_are_bit_exact():
    """F (T3): at a tilted pose the native refracted q_oop' and |q|' (Int's private units at the frame's pose) equal the
    shared mapping at independently matched rays (1e-9 relative above the horizon); with zero optics the refracted
    fiber profile is, bit for bit, the same fiber producer on its stock units over the same grid and mask."""
    import numpy as np
    from xrd_tools.integrate.gid import _effective_gi_params, _fiber_from_integrator
    from xrd_tools.integrate.multi import _FiberProfile, _posed_refracted, _refracted_profile
    from xrd_tools.integrate.stitch_gi import StitchGI
    spec = _refraction_spec()
    gi = StitchGI(cuts=("q_oop",), incidence_motor="eta", tilt_motor="chi", sample_orientation=2, corrections=spec)
    integrator = next(iter(_arm_series((1.0,), (0.5,))))
    shape = tuple(integrator.detector.shape)
    up, q_oop_r, q_r, refraction = _oracle_refracted(spec, integrator, 0.3)
    theta, tilt = gi.pyfai_angles(gi.normal({"eta": 0.3, "chi": 90.6}))
    fiber = _fiber_from_integrator(integrator, incident_angle=theta, tilt_angle=tilt, sample_orientation=2)
    angle, tilt_rad, orientation = _effective_gi_params(fiber, None, None, None)
    units = _posed_refracted(refraction, angle, tilt_rad, orientation)
    fiber.reset_integrator(**units.q_total.get_config_shared())
    mine_oop = np.asarray(fiber.array_from_unit(shape, "center", units.q_oop, scale=True), dtype=float)
    mine_q = np.asarray(fiber.array_from_unit(shape, "center", units.q_total, scale=True), dtype=float)
    np.testing.assert_allclose(mine_oop[up], q_oop_r[up], rtol=1e-9, atol=0)
    np.testing.assert_allclose(mine_q[up], q_r[up], rtol=1e-9, atol=0)
    image = np.random.default_rng(7).uniform(20, 80, shape)
    mask = np.zeros(shape, bool)
    common = dict(mask=mask, correct_solid_angle=True, polarization_factor=0.99, dark=None, flat=None, monitor=1.0,
                  unit="q_A^-1")
    zero = _refracted_profile(integrator, image, (theta, tilt), gi, (0.0, 0.0), 40, (0.2, 3.0), **common)
    from pyFAI.units import get_unit_fiber
    fiber = _fiber_from_integrator(integrator, incident_angle=theta, tilt_angle=tilt, sample_orientation=2)
    angle, tilt_rad, orientation = _effective_gi_params(fiber, None, None, None)
    stock = {name: get_unit_fiber(name, incident_angle=angle, tilt_angle=tilt_rad, sample_orientation=orientation)
             for name in ("qtot_A^-1", "chigi_deg")}
    fiber.reset_integrator(**stock["qtot_A^-1"].get_config_shared())
    stock_q = fiber.array_from_unit(shape, "center", stock["qtot_A^-1"], scale=True)
    plain_mask = mask | (stock_q < 0.2) | (stock_q > 3.0)
    plain = fiber.integrate2d_fiber(
        image, npt_ip=40, unit_ip=stock["qtot_A^-1"], ip_range=(0.2, 3.0), npt_oop=1, unit_oop=stock["chigi_deg"],
        oop_range=(-180.0, 180.0), correctSolidAngle=True, mask=plain_mask, polarization_factor=0.99,
        method=("no", "histogram", "cython"), normalization_factor=1.0, incident_angle=angle, tilt_angle=tilt_rad,
        sample_orientation=orientation)
    scale = fiber.pixel1 * fiber.pixel2 / fiber.dist ** 2
    assert type(zero) is _FiberProfile
    np.testing.assert_array_equal(zero.sum_signal, np.asarray(plain.sum_signal, dtype=float).sum(axis=-2))
    np.testing.assert_array_equal(zero.sum_normalization,
                                  np.asarray(plain._sum_normalization, dtype=float).sum(axis=-2) * scale)
    np.testing.assert_array_equal(zero.count, np.asarray(plain.count, dtype=float).sum(axis=-2))


def test_t3_native_refracted_stitch_merges_fiber_sums_without_sigma_and_refuses_measured_support():
    """F (T3, T4): a refracted native Stitch 1D merges each frame's fiber sums on |q|' (its I(q) the sum of the
    per-frame refracted profiles given the frame's corrected inputs), has no uncertainty with Poisson requested, its
    Auto range spans the admitted |q|' of every frame, and its angular support is refused as refracted_projection
    (measured support never stands in)."""
    import numpy as np
    from xrd_tools.analysis.angular_support import StitchSupportAccumulator
    from xrd_tools.integrate import pyfai_numexpr
    from xrd_tools.integrate.multi import _corrected_frame, _refracted_profile, _streaming_multigeometry
    from xrd_tools.integrate.stitch_gi import StitchGI
    spec = _refraction_spec()
    frames = _T5_FRAMES
    series = _arm_series([f[0] for f in frames], [f[1] for f in frames])
    gi = StitchGI(cuts=("q_oop",), incidence_motor="eta", tilt_motor="chi", sample_orientation=2, corrections=spec,
                  oop_range=(0.0, 4.0), ip_range=(-6.0, 6.0))
    normals = [gi.normal({"eta": f[2], "chi": 90.6}) for f in frames]
    angles = [gi.pyfai_angles(n) for n in normals]
    shape = tuple(next(iter(series)).detector.shape)
    images = [np.random.default_rng(40 + i).uniform(20, 80, shape) for i in range(len(frames))]
    support = StitchSupportAccumulator()
    result, gi_totals, _profile = _streaming_multigeometry(
        images, len(frames), series.__iter__, mode="1d", npt_rad=48, npt_azim=1, unit="q_A^-1", method="full",
        radial_range=None, azimuth_range=None, mask=None, normalization=None, correct_solid_angle=True,
        error_model="poisson", polarization_factor=0.99, gi=gi, gi_angles=angles, gi_normals=normals, support=support)
    assert result.sigma is None
    admitted = []
    for integrator, (_d, _n, eta) in zip(_arm_series([f[0] for f in frames], [f[1] for f in frames]), frames):
        up, _q_oop_r, q_r, _refraction = _oracle_refracted(spec, integrator, eta)
        horizon, *_ = _independent_terms(spec, integrator, _circle_normal(0.0, eta, 90.6, 0.0), shape)
        detector = integrator.detector.mask
        keep = ~horizon & up & (True if detector is None else ~np.asarray(detector, dtype=bool))
        admitted.append(q_r[keep])
    admitted = np.concatenate(admitted)
    radial = np.asarray(result.radial, dtype=float)
    step = (radial[-1] - radial[0]) / (len(radial) - 1)
    np.testing.assert_allclose((radial[0] - step / 2, radial[-1] + step / 2), (admitted.min(), admitted.max()),
                               rtol=1e-6, atol=0)
    # the merged sums on an explicit grid (the Auto one's exact edges are the producer's own): the per-frame profiles'
    explicit, _cuts, _ = _streaming_multigeometry(
        images, len(frames), series.__iter__, mode="1d", npt_rad=48, npt_azim=1, unit="q_A^-1", method="full",
        radial_range=(0.3, 2.9), azimuth_range=None, mask=None, normalization=None, correct_solid_angle=True,
        error_model=None, polarization_factor=0.99, gi=gi, gi_angles=angles, gi_normals=normals)
    signal = normalization = 0.0
    for image, integrator, angle, normal in zip(images, list(series), angles, normals):
        flat, monitor, mask, terms = _corrected_frame(spec, integrator, shape, angle, normal, None, flat=None,
                                                      monitor=1.0, mask=None, lock=pyfai_numexpr.PYFAI_NUMEXPR_LOCK)
        part = _refracted_profile(integrator, image, angle, gi, (float(terms.film.delta), float(terms.film.beta)), 48,
                                  (0.3, 2.9), mask=mask, correct_solid_angle=True, polarization_factor=0.99,
                                  dark=None, flat=flat, monitor=monitor, unit="q_A^-1")
        signal, normalization = signal + part.sum_signal, normalization + part.sum_normalization
    np.testing.assert_allclose(explicit.sum_signal, signal, rtol=1e-12, atol=0)
    np.testing.assert_allclose(explicit.sum_normalization, normalization, rtol=1e-12, atol=0)
    profile = support.profile(radial=result.radial, unit="q_A^-1")
    assert profile.reason is not None and profile.reason.value == "refracted_projection"


def test_t3_refraction_reaches_a_native_stitch_2d_and_a_chi_window():
    """F (T3's scope): a native refracting Stitch 2D and a refracting I(q) chi window run (the refracted detector
    chi), by fiber passes."""
    import numpy as np
    from xrd_tools.integrate.multi import _FiberMap, _FiberProfile, _streaming_multigeometry
    from xrd_tools.integrate.stitch_gi import StitchGI
    gi = StitchGI(cuts=("q_oop",), incidence_motor="eta", tilt_motor="chi", sample_orientation=2,
                  corrections=_refraction_spec(), oop_range=(0.0, 4.0), ip_range=(-6.0, 6.0))
    series = _arm_series((1.0,), (0.5,))
    image = np.random.default_rng(3).uniform(20, 80, tuple(next(iter(series)).detector.shape))
    normal = gi.normal({"eta": 0.3, "chi": 90.6})
    common = dict(npt_azim=24, unit="q_A^-1", method="full", radial_range=(0.2, 3.0), mask=None, normalization=None,
                  correct_solid_angle=True, error_model=None, polarization_factor=None, gi=gi,
                  gi_angles=[gi.pyfai_angles(normal)], gi_normals=[normal])
    windowed, _cuts, _ = _streaming_multigeometry([image], 1, series.__iter__, mode="1d", npt_rad=24,
                                                  azimuth_range=(-30.0, 30.0), **common)
    mapped, _cuts, profile = _streaming_multigeometry([image], 1, series.__iter__, mode="2d", npt_rad=24,
                                                      azimuth_range=None, profile_npt=24, gi_map_npt=(24, 24),
                                                      **common)
    assert type(windowed) is _FiberProfile and type(mapped) is _FiberMap and type(profile) is _FiberProfile


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
@_REFRACTION_HELD
def test_t3_a_refracted_gi_stitch_records_its_refracted_outputs_or_refuses_before_any_read(tmp_path, backend):
    """F (T3's record): a refracted GI Stitch 1D publishes I(q) and its q_oop cut on refracted coordinates (producer
    fiber natively, XU's histogram on its moved q; no uncertainty; support refracted_projection) and its q_ip cut
    unchanged by refraction (with optics, its horizon left out as every optical output's); a native one holds no GI
    correction."""
    import json
    import re

    import h5py
    from tests.xdart.tools.test_stitch_native_gi import _SAMPLE, _gi_form
    from xrd_tools.analysis.module_transaction import ModuleDisposition
    from xrd_tools.analysis.stitch_operation import run_stitch_operation
    from xrd_tools.analysis.stitch_values import prepare_stitch_tool
    from xrd_tools.integrate.stitch_gi import StitchGI
    native = backend == "multigeometry"
    gi = StitchGI(("q_ip", "q_oop"), incidence_motor="eta", tilt_motor="chi", sample_motors=_SAMPLE,
                  sample_orientation=3 if native else 2, corrections=_refraction_spec())
    form = _gi_form(tmp_path, backend, gi)
    if native:  # the native fixture's detector lies below its surface: the sample surface down
        header = Path(form.spec_path).read_text()
        Path(form.spec_path).write_text(re.sub(r"^(#P0 .*) 0\.3 0 90 -1\.7$", r"\1 -0.3 0 -90 -1.7", header,
                                               flags=re.M))
    request = prepare_stitch_tool(form).request
    from xrd_tools.analysis.angular_support import AngularSupportPolicy  # "Record angular coverage" on
    result = run_stitch_operation(request, angular_support=AngularSupportPolicy(enabled=True))
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    with h5py.File(request.module.output.target, "r") as handle:
        recorded = json.loads(handle["entry/stitch/provenance_json"][()])
    applied = recorded["plan"]["gi"]["applied"]
    assert applied["q_total"]["producer"] == ("fiber" if native else "xu_histogram")
    assert applied["q_total"]["sigma"] == "unavailable"
    assert applied["q_total"]["support"] == "refracted_projection"
    for name in ("q_total", "q_oop"):
        assert (applied[name]["state"]["refraction"], applied[name]["state"]["coordinates"]) == ("applied", "refracted")
    assert (applied["q_ip"]["state"]["refraction"], applied["q_ip"]["state"]["coordinates"]) == (
        "inapplicable", "refraction does not change q_ip")
    assert applied["q_ip"]["state"]["horizon"] == "applied"  # an optical spec: every output leaves the horizon out
    from xrd_tools.io.stitch_record import read_stitch_record  # T4's reopen: refused support stays refused
    reopened = read_stitch_record(request.module.output.target).angular_support
    assert reopened is not None and reopened.reason is not None and reopened.reason.value == "refracted_projection"
    if native:
        assert recorded["holds"] == ["2d-orientation-parity"]
    assert result.payload is not None


# ---- T4: a corrected measured output's support is its admitted geometry -------------------------------------------

def test_t4_native_corrected_support_poses_take_the_operation_mask_with_each_frame_s_horizon(monkeypatch):
    """F (T4, native): a corrected native Stitch's angular-support poses take the operation's mask with each frame's
    horizon (the producer's admitted geometry, here the oracle's), its support stays available; an uncorrected one's
    take the operation's mask alone (P)."""
    import numpy as np
    from xrd_tools.analysis.angular_support import StitchSupportAccumulator
    from xrd_tools.integrate.multi import _streaming_multigeometry
    from xrd_tools.integrate.stitch_gi import StitchGI
    frames = _T5_FRAMES
    series = _arm_series([f[0] for f in frames], [f[1] for f in frames])
    shape = tuple(next(iter(series)).detector.shape)
    images = [np.random.default_rng(60 + i).uniform(20, 80, shape) for i in range(len(frames))]
    operation_mask = np.zeros(shape, dtype=bool)
    operation_mask[:, :40] = True
    seen = []
    pose = StitchSupportAccumulator.pose

    def recorded(self, integrator, mask, **kwargs):
        seen.append(None if mask is None else np.array(mask, dtype=bool))
        return pose(self, integrator, mask, **kwargs)
    monkeypatch.setattr(StitchSupportAccumulator, "pose", recorded)

    def run(spec):
        gi = StitchGI(cuts=("q_oop",), incidence_motor="eta", tilt_motor="chi", sample_orientation=2,
                      corrections=spec, oop_range=(0.0, 4.0), ip_range=(-6.0, 6.0))
        normals = [gi.normal({"eta": f[2], "chi": 90.6}) for f in frames]
        support = StitchSupportAccumulator()
        result, _cuts, _ = _streaming_multigeometry(
            images, len(frames), series.__iter__, mode="1d", npt_rad=48, npt_azim=1, unit="q_A^-1", method="full",
            radial_range=(0.2, 3.0), azimuth_range=None, mask=operation_mask, normalization=None,
            correct_solid_angle=True, error_model=None, polarization_factor=None, gi=gi,
            gi_angles=[gi.pyfai_angles(n) for n in normals], gi_normals=normals, support=support)
        return support.profile(radial=result.radial, unit="q_A^-1")
    profile = run(_acquisition_spec())
    assert profile.reason is None  # available: measured coordinates, admitted geometry
    for mask, integrator, (_d, _n, eta) in zip(seen, list(series), frames):
        horizon, *_ = _independent_terms(_acquisition_spec(), integrator, _circle_normal(0.0, eta, 90.6, 0.0), shape)
        assert np.any(horizon & ~operation_mask)
        np.testing.assert_array_equal(mask, operation_mask | horizon)
    seen.clear()
    run(None)
    for mask in seen:
        np.testing.assert_array_equal(mask, operation_mask)


def test_t4_xu_corrected_support_poses_take_the_geometric_mask_with_each_frame_s_horizon(tmp_path, monkeypatch):
    """F (T4, XU): a corrected XU Stitch's support poses take the geometric mask with each frame's horizon from its
    lease's own rays (the oracle's from an independent normal); an uncorrected one's the geometric mask alone (P)."""
    import numpy as np
    from tests.core.test_stacked_arm_extension import ANGLES
    from tests.core.test_xu_extended_arm import _record
    from xrd_tools.analysis.angular_support import XuSupportAccumulator
    from xrd_tools.integrate import xu_stitch
    from xrd_tools.integrate.xu_transfer import transfer_arm_to_xu as transfer
    transferred = transfer(_record(), validation_angles=ANGLES)
    seen = []
    xu_pose = XuSupportAccumulator.xu_pose

    def recorded(self, geometry, acquisition, *, nu, del_, mask):
        seen.append(np.array(mask, dtype=bool))
        return xu_pose(self, geometry, acquisition, nu=nu, del_=del_, mask=mask)
    monkeypatch.setattr(XuSupportAccumulator, "xu_pose", recorded)
    run_xu = xu_stitch.run_xu_hist_stitch_1d

    def with_support(*args, **kwargs):
        return run_xu(*args, **kwargs, support=XuSupportAccumulator())
    monkeypatch.setattr(xu_stitch, "run_xu_hist_stitch_1d", with_support)
    plain_captured, captured = {}, {}
    _xu_two_frames(tmp_path / "plain", transferred, None, plain_captured)
    plain_masks, seen[:] = list(seen), []
    _corrected, poses = _xu_two_frames(tmp_path / "corrected", transferred, _acquisition_spec(), captured)
    centres = [q for q in captured["q"] if q[0].shape == plain_masks[0].shape]  # the frames' leases, not the corners
    assert len(seen) == len(plain_masks) == len(centres) == 2
    for frame, (mask, plain_mask) in enumerate(zip(seen, plain_masks)):
        q = centres[frame]
        magnitude = np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2)
        ok = np.isfinite(magnitude) & (magnitude > 0)
        k0 = float(np.median((magnitude[ok] ** 2) / (-2.0 * q[1][ok])))
        rays = np.stack((q[0] / k0, 1.0 + q[1] / k0, q[2] / k0), axis=-1)
        normal = _circle_normal(0.0, poses[frame + 1][2], 90.6, 0.0)
        exit_angle = np.arcsin(np.clip((rays / np.linalg.norm(rays, axis=-1, keepdims=True)) @ normal, -1, 1))
        horizon = (exit_angle <= 0) | (exit_angle >= np.pi / 2)
        assert np.any(horizon & ~plain_mask)
        np.testing.assert_array_equal(mask, plain_mask | horizon)


def _refracting_gi(spec, oop_range=None):
    from xrd_tools.integrate.stitch_gi import StitchGI
    return StitchGI(cuts=("q_ip", "q_oop"), incidence_motor="eta", tilt_motor="chi", sample_orientation=2,
                    corrections=spec, oop_range=oop_range, ip_range=(-6.0, 6.0))


def test_t3_the_refracted_q_oop_cut_sums_per_frame_passes_on_q_oop_prime_and_its_auto_bins_are_admitted():
    """F (T3's cuts): a refracting native Stitch's q_oop cut sums, bin for bin, the per-frame fiber passes on q_oop'
    given each frame's corrected inputs; its Auto q_oop bins span the oracle's admitted q_oop' (inside the q_ip
    window) over every frame; with zero optics the refracted cut is, bit for bit, the stock fiber cut."""
    import numpy as np
    from xrd_tools.integrate import pyfai_numexpr
    from xrd_tools.integrate.multi import _corrected_frame, _gi_frame_sums, _streaming_multigeometry
    spec = _refraction_spec()
    frames = _T5_FRAMES
    series = _arm_series([f[0] for f in frames], [f[1] for f in frames])
    shape = tuple(next(iter(series)).detector.shape)
    images = [np.random.default_rng(70 + i).uniform(20, 80, shape) for i in range(len(frames))]
    gi = _refracting_gi(spec)
    normals = [gi.normal({"eta": f[2], "chi": 90.6}) for f in frames]
    angles = [gi.pyfai_angles(n) for n in normals]
    result, (cut_ip, cut_oop), _ = _streaming_multigeometry(
        images, len(frames), series.__iter__, mode="1d", npt_rad=48, npt_azim=1, unit="q_A^-1", method="full",
        radial_range=(0.3, 2.9), azimuth_range=None, mask=None, normalization=None, correct_solid_angle=True,
        error_model=None, polarization_factor=0.99, gi=gi, gi_angles=angles, gi_normals=normals)
    admitted = []
    for integrator, (_d, _n, eta) in zip(_arm_series([f[0] for f in frames], [f[1] for f in frames]), frames):
        up, q_oop_r, _q_r, _refraction = _oracle_refracted(spec, integrator, eta)
        horizon, *_ = _independent_terms(spec, integrator, _circle_normal(0.0, eta, 90.6, 0.0), shape)
        from pyFAI.units import get_unit_fiber
        from xrd_tools.integrate.gid import _fiber_from_integrator
        theta, tilt = gi.pyfai_angles(_circle_normal(0.0, eta, 90.6, 0.0))
        fiber = _fiber_from_integrator(integrator, incident_angle=theta, tilt_angle=tilt, sample_orientation=2)
        q_ip = np.asarray(fiber.array_from_unit(shape, "center", get_unit_fiber(
            "qip_A^-1", incident_angle=np.radians(theta), tilt_angle=np.radians(tilt), sample_orientation=2),
            scale=True))
        detector = integrator.detector.mask
        keep = (~horizon & up & (q_ip >= -6.0) & (q_ip <= 6.0)
                & (True if detector is None else ~np.asarray(detector, dtype=bool)))
        admitted.append(q_oop_r[keep])
    admitted = np.concatenate(admitted)
    edges_step = (cut_oop[3][-1] - cut_oop[3][0]) / (len(cut_oop[3]) - 1)
    np.testing.assert_allclose((cut_oop[3][0] - edges_step / 2, cut_oop[3][-1] + edges_step / 2),
                               (admitted.min(), admitted.max()), rtol=1e-6, atol=1e-9)  # pyFAI's float32 axis
    # the sums on an explicit q_oop range (the Auto one's exact edges are the producer's own)
    gi = _refracting_gi(spec, oop_range=(0.05, 0.45))
    _result, (cut_ip, cut_oop), _ = _streaming_multigeometry(
        images, len(frames), series.__iter__, mode="1d", npt_rad=48, npt_azim=1, unit="q_A^-1", method="full",
        radial_range=(0.3, 2.9), azimuth_range=None, mask=None, normalization=None, correct_solid_angle=True,
        error_model=None, polarization_factor=0.99, gi=gi, gi_angles=angles, gi_normals=normals)
    bins = {"q_ip": (-6.0, 6.0), "q_oop": (0.05, 0.45)}
    totals = None
    for image, integrator, angle, normal in zip(images, list(series), angles, normals):
        flat, monitor, mask, terms = _corrected_frame(spec, integrator, shape, angle, normal, None, flat=None,
                                                      monitor=1.0, mask=None, lock=pyfai_numexpr.PYFAI_NUMEXPR_LOCK)
        parts = _gi_frame_sums(integrator, image, angle, gi, bins, 48, mask=mask, correct_solid_angle=True,
                               polarization_factor=0.99, dark=None, flat=flat, monitor=monitor,
                               refraction=(float(terms.film.delta), float(terms.film.beta)))
        totals = [list(part) for part in parts] if totals is None else [
            [a + b for a, b in zip(t[:3], p[:3])] + [t[3]] for t, p in zip(totals, parts)]
    for (signal, normalization, count, _axis), mine in zip(totals, (cut_ip, cut_oop)):
        np.testing.assert_allclose(mine[0], signal, rtol=1e-12, atol=0)
        np.testing.assert_allclose(mine[1], normalization, rtol=1e-12, atol=0)
    integrator = next(iter(_arm_series((1.0,), (0.5,))))
    zero = _gi_frame_sums(integrator, images[0], angles[0], gi, bins, 48, mask=None, correct_solid_angle=True,
                          polarization_factor=0.99, dark=None, flat=None, monitor=1.0, refraction=(0.0, 0.0))
    stock = _gi_frame_sums(integrator, images[0], angles[0], gi, bins, 48, mask=None, correct_solid_angle=True,
                           polarization_factor=0.99, dark=None, flat=None, monitor=1.0)
    for mine, theirs in zip(zero, stock):
        for a, b in zip(mine[:3], theirs[:3]):
            np.testing.assert_array_equal(a, b)


def test_t3_with_refraction_alone_the_unrefracted_q_ip_cut_keeps_its_below_horizon_pixels():
    """F (T3, Int's rule): with refraction alone (no optical factor) the refracted outputs leave the horizon out and
    the unrefracted q_ip cut keeps its below-horizon pixels; its record says so (horizon disabled for q_ip)."""
    import numpy as np
    from dataclasses import replace
    from xrd_tools.integrate.multi import _streaming_multigeometry
    from xrd_tools.integrate.stitch_gi import stitch_gi_applied
    spec = replace(_refraction_spec(), fresnel=False, absorption=False, substrate=None, film_thickness_m=None)
    frames = _T5_FRAMES[:1]
    series = _arm_series([f[0] for f in frames], [f[1] for f in frames])
    shape = tuple(next(iter(series)).detector.shape)
    images = [np.random.default_rng(80).uniform(20, 80, shape)]

    def run(value):
        gi = _refracting_gi(value, oop_range=(-1.0, 4.0))
        normals = [gi.normal({"eta": frames[0][2], "chi": 90.6})]
        return _streaming_multigeometry(
            images, 1, series.__iter__, mode="1d", npt_rad=48, npt_azim=1, unit="q_A^-1", method="full",
            radial_range=(0.3, 2.9), azimuth_range=None, mask=None, normalization=None, correct_solid_angle=True,
            error_model=None, polarization_factor=None, gi=gi, gi_angles=[gi.pyfai_angles(n) for n in normals],
            gi_normals=normals)
    from xrd_tools.integrate import multi
    passes = []
    original = multi._gi_frame_sums

    def recorded(*args, **kwargs):
        passes.append((kwargs["mask"], kwargs.get("mask_ip", multi._SAME_MASK)))
        return original(*args, **kwargs)
    multi._gi_frame_sums = recorded
    try:
        run(spec)
    finally:
        multi._gi_frame_sums = original
    (mask, mask_ip), = passes
    integrator = next(iter(_arm_series([f[0] for f in frames], [f[1] for f in frames])))
    up, *_ = _oracle_refracted(spec, integrator, frames[0][2])
    horizon = ~up
    detector = (np.zeros(shape, bool) if integrator.detector.mask is None
                else np.asarray(integrator.detector.mask, dtype=bool))
    assert np.any(horizon & ~detector) and np.all(mask[horizon])  # the refracted passes leave the horizon out
    assert mask_ip is not multi._SAME_MASK  # the q_ip cut has its own mask: no horizon (no mask here at all)
    assert mask_ip is None or not np.any(np.asarray(mask_ip, dtype=bool)[horizon & ~detector])
    state = stitch_gi_applied(_refracting_gi(spec), {"q_ip": ("fiber", ()), "q_oop": ("fiber", ())})
    assert state["q_ip"]["state"]["horizon"] == "disabled" and state["q_oop"]["state"]["horizon"] == "applied"


def test_t3_every_stitch_plan_admits_refraction():
    """F (T3's scope, complete): the operation plan admits refraction for a native Stitch 2D, an I(q) chi window and
    an xrayutilities Stitch alike."""
    from types import SimpleNamespace

    from xrd_tools.analysis.stitch_operation import _gi_field
    gi = _refracting_gi(_refraction_spec())
    native = dict(gi=gi, native_records=True, unit="q_A^-1", backend="multigeometry", mode="1d", azimuth_range_1d=None)
    for changes in ({"mode": "2d"}, {"azimuth_range_1d": (-30.0, 30.0)}, {"backend": "xu_hist"}):
        _gi_field(SimpleNamespace(**{**native, **changes}))


def test_t3_a_refracted_auto_scout_on_two_workers_equals_one_worker_s_bytes():
    """F (T3 with the NumExpr guard): the refracted Auto scout on two frame workers resolves the same bytes as one."""
    import numpy as np
    from xrd_tools.integrate import multi
    spec = _refraction_spec()
    frames = _T5_FRAMES
    gi = _refracting_gi(spec, oop_range=(0.0, 4.0))
    normals = [gi.normal({"eta": f[2], "chi": 90.6}) for f in frames]
    shape = tuple(next(iter(_arm_series((1.0,), (0.5,)))).detector.shape)
    images = [np.random.default_rng(90 + i).uniform(20, 80, shape) for i in range(len(frames))]

    def run(workers):
        series = _arm_series([f[0] for f in frames], [f[1] for f in frames])
        return multi._streaming_multigeometry(
            images, len(frames), series.__iter__, mode="1d", npt_rad=48, npt_azim=1, unit="q_A^-1", method="full",
            radial_range=None, azimuth_range=None, mask=None, normalization=None, correct_solid_angle=True,
            error_model=None, polarization_factor=0.99, gi=gi, gi_angles=[gi.pyfai_angles(n) for n in normals],
            gi_normals=normals, workers=workers)
    one, two = run(1), run(2)
    for name in ("radial", "sum_signal", "sum_normalization", "count"):
        np.testing.assert_array_equal(getattr(two[0], name), getattr(one[0], name))


@pytest.mark.parametrize("refraction", [False, True], ids=["optics", "optics-and-refraction"])
def test_t5_a_corrected_native_preview_scouts_the_admitted_footprint_and_streams_on_it(refraction):
    """F (T5 with the live preview): a corrected native Stitch through the preview's two phases, the geometry-only
    scout and the bounded stream, observes the footprint a Run would freeze (the admitted extents; refracted |q|' with
    refraction) and streams sums on those bounds equal to a Run's on the same explicit bounds."""
    import numpy as np
    from xrd_tools.integrate.multi import _streaming_multigeometry
    from xrd_tools.integrate.stitch_stream import StitchPreviewStream
    spec = _refraction_spec() if refraction else _acquisition_spec()
    frames = _T5_FRAMES
    gi = _refracting_gi(spec, oop_range=(0.0, 4.0))
    normals = [gi.normal({"eta": f[2], "chi": 90.6}) for f in frames]
    shape = tuple(next(iter(_arm_series((1.0,), (0.5,)))).detector.shape)
    images = [np.random.default_rng(100 + i).uniform(20, 80, shape) for i in range(len(frames))]

    def run(radial_range, preview=None):
        series = _arm_series([f[0] for f in frames], [f[1] for f in frames])
        return _streaming_multigeometry(
            images, len(frames), series.__iter__, mode="1d", npt_rad=48, npt_azim=1, unit="q_A^-1", method="full",
            radial_range=radial_range, azimuth_range=None, mask=None, normalization=None, correct_solid_angle=True,
            error_model=None, polarization_factor=0.99, gi=gi, gi_angles=[gi.pyfai_angles(n) for n in normals],
            gi_normals=normals, preview=preview)
    scout = StitchPreviewStream()
    assert run(None, scout) == (None, (), None)
    auto = run(None)
    radial = np.asarray(auto[0].radial, dtype=float)
    step = (radial[-1] - radial[0]) / (len(radial) - 1)
    np.testing.assert_allclose(scout.footprint["radial"], (radial[0] - step / 2, radial[-1] + step / 2),
                               rtol=1e-6, atol=0)
    assert "radial" in scout.automatic
    bounded = StitchPreviewStream(dict(scout.footprint))
    run(None, bounded)
    explicit = run(tuple(scout.footprint["radial"]))
    streamed = bounded._sums.result
    np.testing.assert_array_equal(streamed.sum_normalization, explicit[0].sum_normalization)


def test_t5_a_corrected_xu_preview_scouts_the_admitted_footprint_a_run_freezes(tmp_path):
    """F (T5 with the live preview, XU): a corrected XU Stitch's geometry-only preview scout observes the Auto I(q)
    bounds a Run freezes over the admitted pixels."""
    import numpy as np
    from tests.core.test_stacked_arm_extension import ANGLES
    from tests.core.test_xu_extended_arm import _record
    from xrd_tools.integrate.stitch_stream import StitchPreviewStream
    from xrd_tools.integrate.xu_transfer import transfer_arm_to_xu as transfer
    transferred = transfer(_record(), validation_angles=ANGLES)
    scout = StitchPreviewStream()
    assert _xu_two_frames(tmp_path / "scout", transferred, _acquisition_spec(), {}, radial_range=None,
                          preview=scout)[0] is None
    run, _ = _xu_two_frames(tmp_path / "run", transferred, _acquisition_spec(), {}, radial_range=None)
    radial = np.asarray(run.payload.radial, dtype=float)
    step = (radial[-1] - radial[0]) / (len(radial) - 1)
    np.testing.assert_allclose(scout.footprint["radial"], (radial[0] - step / 2, radial[-1] + step / 2),
                               rtol=1e-9, atol=0)


def test_t3_the_refracted_detector_chi_is_pyfai_s_chi_at_zero_optics_and_the_moved_vector_s_azimuth_for_a_film():
    """F (T3's detector-chi output): the native refracted detector chi (a private unit at the frame's pose) is pyFAI's
    own chi bit for bit with zero optics, and for a real film the detector-plane azimuth of the q vector moved along
    an independently built sample normal by the shared kernel (wrapped across the seam), 1e-9 degrees above the
    horizon, its turn of a measurable size."""
    import math

    import numpy as np
    from pyFAI.units import to_unit
    from xrd_tools.corrections.grazing import refracted_normal_sine
    from xrd_tools.integrate.gid import _effective_gi_params, _fiber_from_integrator, _posed
    from xrd_tools.integrate.stitch_gi import StitchGI
    from xrd_tools.integrate.stitch_hist import refracted_detector_chi_unit
    spec = _refraction_spec()
    gi = StitchGI(cuts=("q_oop",), incidence_motor="eta", tilt_motor="chi", sample_orientation=2, corrections=spec)
    integrator = next(iter(_arm_series((1.0,), (0.5,))))
    shape = tuple(integrator.detector.shape)
    theta, tilt = gi.pyfai_angles(gi.normal({"eta": 0.3, "chi": 90.6}))
    fiber = _fiber_from_integrator(integrator, incident_angle=theta, tilt_angle=tilt, sample_orientation=2)
    angle, tilt_rad, orientation = _effective_gi_params(fiber, None, None, None)

    def values(delta, beta):
        unit = _posed(refracted_detector_chi_unit(delta, beta), angle, tilt_rad, orientation)
        return np.asarray(fiber.array_from_unit(shape, "center", unit, scale=True), dtype=np.float64)
    stock = np.asarray(fiber.array_from_unit(shape, "center", to_unit("chi_deg"), scale=True), dtype=np.float64)
    np.testing.assert_array_equal(values(0.0, 0.0), stock)
    up, _q_oop_r, _q_r, (delta, beta) = _oracle_refracted(spec, integrator, 0.3)
    mine = values(delta, beta)
    positions = np.asarray(integrator.position_array(shape, corners=False), dtype=np.float64)
    x, y, z = positions[..., 2], positions[..., 1], positions[..., 0]
    k0 = 2 * np.pi / (integrator.wavelength * 1e10)
    r = np.sqrt(x * x + y * y + z * z)
    # the oracle's moved vector: the circles' normal mapped into pyFAI's lab frame (psic x = rows y, y = beam z,
    # z = -columns x), the shift from the shared kernel at the physical angles of its own rays
    normal = _circle_normal(0.0, 0.3, 90.6, 0.0)
    n_pyfai = np.array((-normal[2], normal[0], normal[1]))  # (x, y, z) in pyFAI's lab frame
    k_out = np.stack((x / r, y / r, z / r), axis=-1)
    si = float(-normal[1])
    sf = k_out @ n_pyfai
    shift = np.zeros(shape)
    shift[up] = k0 * ((refracted_normal_sine(si, delta, beta) - si) + (refracted_normal_sine(sf[up], delta, beta)
                                                                         - sf[up]))
    expected = np.degrees(np.arctan2(k0 * y / r + shift * n_pyfai[1], k0 * x / r + shift * n_pyfai[0]))
    wrap = (mine - expected + 180.0) % 360.0 - 180.0
    turn = (mine - stock + 180.0) % 360.0 - 180.0
    assert np.max(np.abs(wrap[up])) < 1e-9 and np.max(np.abs(turn[up])) > 1e-4
    assert np.all(mine[up] > -180.0) and np.all(mine[up] <= 180.0)
    assert math.isclose(float(si), math.sin(math.radians(theta)) * math.cos(math.radians(tilt)), rel_tol=1e-12)


def _oracle_chi_prime(spec, integrator, eta):
    """The oracle's refracted detector chi (degrees): the azimuth of the q vector moved along the circles' normal
    (mapped into pyFAI's lab frame) by the shared kernel, per pixel; with the oracle's above-horizon pixels."""
    import numpy as np
    from xrd_tools.corrections.grazing import refracted_normal_sine
    up, _q_oop_r, _q_r, (delta, beta) = _oracle_refracted(spec, integrator, eta)
    shape = tuple(integrator.detector.shape)
    positions = np.asarray(integrator.position_array(shape, corners=False), dtype=np.float64)
    x, y, z = positions[..., 2], positions[..., 1], positions[..., 0]
    r = np.sqrt(x * x + y * y + z * z)
    k0 = 2 * np.pi / (integrator.wavelength * 1e10)
    normal = _circle_normal(0.0, eta, 90.6, 0.0)
    n = np.array((-normal[2], normal[0], normal[1]))
    si, sf = float(-normal[1]), (np.stack((x, y, z), axis=-1) / r[..., None]) @ n
    shift = np.zeros(shape)
    shift[up] = k0 * ((refracted_normal_sine(si, delta, beta) - si)
                      + (refracted_normal_sine(sf[up], delta, beta) - sf[up]))
    return up, np.degrees(np.arctan2(k0 * y / r + shift * n[1], k0 * x / r + shift * n[0]))


@pytest.mark.parametrize("output", ("1d", "map", "profile"))
def test_t3_native_refracted_chi_windows_exclude_pixels_below_the_first_bin_edge(output):
    import numpy as np

    from xrd_tools.integrate.multi import _streaming_multigeometry

    spec = _refraction_spec()
    series = _arm_series((1.0,), (0.5,))
    integrator = next(iter(series))
    normal = _circle_normal(0.0, 0.3, 90.6, 0.0)
    gi = _refracting_gi(spec, oop_range=(0.0, 4.0))
    up, chi = _oracle_chi_prime(spec, integrator, 0.3)
    detector = integrator.detector.mask
    valid = up if detector is None else up & ~detector.astype(bool)
    low, high = np.quantile(chi[valid], [0.35, 0.65])
    window = (float(low), float(high))
    inside = valid & (chi >= low) & (chi <= high)
    # The no-split engine can truncate a negative fractional bin index to zero.
    assert np.any(valid & (chi < low) & (chi > low - (high - low) / 4))
    image = np.random.default_rng(163).integers(1, 100, size=chi.shape)
    companion = {} if output == "1d" else {
        "profile_npt": 16, "gi_map_npt": (16, 4), "profile_radial_range": (0.0, 10.0),
        "profile_azimuth_range": window if output == "profile" else None,
    }
    primary, _, profile = _streaming_multigeometry(
        [image], 1, series.__iter__, mode="1d" if output == "1d" else "2d", npt_rad=16, npt_azim=4,
        unit="q_A^-1", method="full", radial_range=(0.0, 10.0),
        azimuth_range=window if output != "profile" else None, mask=None, normalization=None,
        correct_solid_angle=False, error_model=None, polarization_factor=None,
        gi=gi, gi_angles=[gi.pyfai_angles(normal)], gi_normals=[normal], **companion)
    result = profile if output == "profile" else primary
    assert np.sum(result.count) == np.count_nonzero(inside)
    assert np.sum(result.sum_signal) == np.sum(image[inside])


def test_t5_native_refracted_auto_q_follows_each_product_s_chi_window():
    import numpy as np

    from xrd_tools.integrate.multi import _streaming_multigeometry

    spec = _refraction_spec()
    series = _arm_series((1.0,), (0.5,))
    integrator = next(iter(series))
    normal = _circle_normal(0.0, 0.3, 90.6, 0.0)
    gi = _refracting_gi(spec, oop_range=(0.0, 4.0))
    up, chi = _oracle_chi_prime(spec, integrator, 0.3)
    _, _, q_prime, _ = _oracle_refracted(spec, integrator, 0.3)
    detector = integrator.detector.mask
    valid = up if detector is None else up & ~detector.astype(bool)
    low, high = (float(value) for value in np.quantile(chi[valid], [0.35, 0.65]))
    windowed = q_prime[valid & (chi >= low) & (chi <= high)]
    full = q_prime[valid]
    assert windowed.min() > full.min() or windowed.max() < full.max()

    result, _, profile = _streaming_multigeometry(
        [np.ones(chi.shape)], 1, series.__iter__, mode="2d", npt_rad=16, npt_azim=4,
        unit="q_A^-1", method="full", radial_range=None, azimuth_range=(low, high), mask=None,
        normalization=None, correct_solid_angle=False, error_model=None, polarization_factor=None,
        gi=gi, gi_angles=[gi.pyfai_angles(normal)], gi_normals=[normal], profile_npt=16, gi_map_npt=(16, 4))
    for radial, admitted in ((result.radial, windowed), (profile.radial, full)):
        half_bin = (radial[-1] - radial[0]) / (2 * (radial.size - 1))
        np.testing.assert_allclose((radial[0] - half_bin, radial[-1] + half_bin),
                                   (admitted.min(), admitted.max()), rtol=1e-6)


def test_t5_native_refracted_auto_chi_follows_the_maps_q_window():
    import numpy as np

    from xrd_tools.integrate.multi import _streaming_multigeometry

    spec = _refraction_spec()
    series = _arm_series((1.0,), (0.5,))
    integrator = next(iter(series))
    normal = _circle_normal(0.0, 0.3, 90.6, 0.0)
    gi = _refracting_gi(spec, oop_range=(0.0, 4.0))
    up, chi = _oracle_chi_prime(spec, integrator, 0.3)
    _, _, q_prime, _ = _oracle_refracted(spec, integrator, 0.3)
    detector = integrator.detector.mask
    valid = up if detector is None else up & ~detector.astype(bool)
    low, high = (float(value) for value in np.quantile(q_prime[valid], [0.35, 0.65]))
    inside = valid & (q_prime >= low) & (q_prime <= high)
    windowed = chi[inside]
    assert windowed.min() > chi[valid].min() or windowed.max() < chi[valid].max()

    result, _, _ = _streaming_multigeometry(
        [np.ones(chi.shape)], 1, series.__iter__, mode="2d", npt_rad=16, npt_azim=4,
        unit="q_A^-1", method="full", radial_range=(low, high), azimuth_range=None, mask=None,
        normalization=None, correct_solid_angle=False, error_model=None, polarization_factor=None,
        gi=gi, gi_angles=[gi.pyfai_angles(normal)], gi_normals=[normal], profile_npt=16,
        profile_unit="q_A^-1", gi_map_npt=(16, 4))
    azimuth = result.azimuthal
    half_bin = (azimuth[-1] - azimuth[0]) / (2 * (azimuth.size - 1))
    np.testing.assert_allclose((azimuth[0] - half_bin, azimuth[-1] + half_bin),
                               (windowed.min(), windowed.max()), rtol=1e-6)
    assert np.sum(result.count) == np.count_nonzero(inside)


def test_t3_the_native_refracted_map_profile_and_chi_window_sum_their_fiber_passes_on_admitted_bounds():
    """F (T3, T5): a refracting native Stitch 2D's q-chi map and the I(q) beside it sum, bin for bin, the per-frame
    fiber passes on |q|' by the refracted detector chi (explicit bounds, 1e-12); with Auto bounds the map spans the
    oracle's admitted |q|' and refracted detector chi over every frame (edges, 1e-6); a refracting 1-D Stitch with an
    authored chi window sums the per-frame passes over that window of the refracted detector chi."""
    import numpy as np
    from xrd_tools.integrate import pyfai_numexpr
    from xrd_tools.integrate.multi import _corrected_frame, _refracted_map, _refracted_profile, _streaming_multigeometry
    spec = _refraction_spec()
    frames = _T5_FRAMES
    gi = _refracting_gi(spec, oop_range=(0.0, 4.0))
    normals = [gi.normal({"eta": f[2], "chi": 90.6}) for f in frames]
    angles = [gi.pyfai_angles(n) for n in normals]
    shape = tuple(next(iter(_arm_series((1.0,), (0.5,)))).detector.shape)
    images = [np.random.default_rng(110 + i).uniform(20, 80, shape) for i in range(len(frames))]

    def run(mode, **ranges):
        series = _arm_series([f[0] for f in frames], [f[1] for f in frames])
        options = dict(profile_npt=40, gi_map_npt=(32, 24)) if mode == "2d" else {}
        return _streaming_multigeometry(
            images, len(frames), series.__iter__, mode=mode, npt_rad=32, npt_azim=24, unit="q_A^-1", method="full",
            mask=None, normalization=None, correct_solid_angle=True, error_model=None, polarization_factor=0.99,
            gi=gi, gi_angles=angles, gi_normals=normals, **options, **ranges)
    explicit, _gi_totals, profile = run("2d", radial_range=(0.3, 2.9), azimuth_range=(-60.0, 60.0),
                                        profile_radial_range=(0.3, 2.9))
    windowed, _cuts, _ = run("1d", radial_range=(0.3, 2.9), azimuth_range=(-30.0, 30.0))
    sums = {"map": [0.0, 0.0], "profile": [0.0, 0.0], "window": [0.0, 0.0]}
    for image, integrator, angle, normal in zip(images, list(_arm_series([f[0] for f in frames],
                                                                          [f[1] for f in frames])), angles, normals):
        flat, monitor, mask, terms = _corrected_frame(spec, integrator, shape, angle, normal, None, flat=None,
                                                      monitor=1.0, mask=None, lock=pyfai_numexpr.PYFAI_NUMEXPR_LOCK)
        refraction = (float(terms.film.delta), float(terms.film.beta))
        passes = dict(mask=mask, correct_solid_angle=True, polarization_factor=0.99, dark=None, flat=flat,
                      monitor=monitor, unit="q_A^-1")
        parts = {"map": _refracted_map(integrator, image, angle, gi, refraction, 32, 24, (0.3, 2.9), (-60.0, 60.0),
                                       **passes),
                 "profile": _refracted_profile(integrator, image, angle, gi, refraction, 40, (0.3, 2.9), **passes),
                 "window": _refracted_profile(integrator, image, angle, gi, refraction, 32, (0.3, 2.9),
                                              chi_window=(-30.0, 30.0), **passes)}
        for name, part in parts.items():
            sums[name][0] = sums[name][0] + part.sum_signal
            sums[name][1] = sums[name][1] + part.sum_normalization
    for name, merged in (("map", explicit), ("profile", profile), ("window", windowed)):
        np.testing.assert_allclose(merged.sum_signal, sums[name][0], rtol=1e-12, atol=0)
        np.testing.assert_allclose(merged.sum_normalization, sums[name][1], rtol=1e-12, atol=0)
    auto, _gi_totals, _profile = run("2d", radial_range=None, azimuth_range=None)
    q_admitted, chi_admitted = [], []
    for integrator, (_d, _n, eta) in zip(_arm_series([f[0] for f in frames], [f[1] for f in frames]), frames):
        up, _q_oop_r, q_r, _refraction = _oracle_refracted(spec, integrator, eta)
        _up, chi_r = _oracle_chi_prime(spec, integrator, eta)
        horizon, *_ = _independent_terms(spec, integrator, _circle_normal(0.0, eta, 90.6, 0.0), shape)
        detector = integrator.detector.mask
        keep = ~horizon & up & (True if detector is None else ~np.asarray(detector, dtype=bool))
        q_admitted.append(q_r[keep])
        chi_admitted.append(chi_r[keep])
    for axis, admitted in ((np.asarray(auto.radial, dtype=float), np.concatenate(q_admitted)),
                           (np.asarray(auto.azimuthal, dtype=float), np.concatenate(chi_admitted))):
        step = (axis[-1] - axis[0]) / (len(axis) - 1)
        np.testing.assert_allclose((axis[0] - step / 2, axis[-1] + step / 2), (admitted.min(), admitted.max()),
                                   rtol=1e-6, atol=1e-9)


@_REFRACTION_HELD
def test_t3_a_refracted_native_gi_stitch_2d_records_its_refracted_map_profile_and_gi_map(tmp_path):
    """F (T3's record, 2-D): a refracting native GI Stitch 2D publishes the q-chi map (producer fiber, no uncertainty,
    support refracted_projection), the I(q) beside it and the q_ip-q_oop map on refracted coordinates; it holds no GI
    correction."""
    import json
    import re
    from dataclasses import replace

    import h5py
    from tests.xdart.tools.test_stitch_native_gi import _SAMPLE, _gi_form
    from xrd_tools.analysis.angular_support import AngularSupportPolicy
    from xrd_tools.analysis.module_transaction import ModuleDisposition
    from xrd_tools.analysis.stitch_operation import run_stitch_operation
    from xrd_tools.analysis.stitch_values import prepare_stitch_tool
    from xrd_tools.integrate.stitch_gi import StitchGI
    gi = StitchGI(("q_ip", "q_oop"), incidence_motor="eta", tilt_motor="chi", sample_motors=_SAMPLE,
                  sample_orientation=3, corrections=_refraction_spec())
    form = replace(_gi_form(tmp_path, "multigeometry", gi), mode="2d", npt_rad_2d=48, npt_azim_2d=32)
    header = Path(form.spec_path).read_text()
    Path(form.spec_path).write_text(re.sub(r"^(#P0 .*) 0\.3 0 90 -1\.7$", r"\1 -0.3 0 -90 -1.7", header, flags=re.M))
    request = prepare_stitch_tool(form).request
    result = run_stitch_operation(request, angular_support=AngularSupportPolicy(enabled=True))
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    with h5py.File(request.module.output.target, "r") as handle:
        recorded = json.loads(handle["entry/stitch/provenance_json"][()])
    applied = recorded["plan"]["gi"]["applied"]
    assert set(applied) == {"q_total", "q_ip", "q_oop", "q_chi", "qip_qoop"}
    for name in ("q_total", "q_oop", "q_chi", "qip_qoop"):
        assert (applied[name]["state"]["refraction"], applied[name]["state"]["coordinates"]) == ("applied", "refracted")
    for name in ("q_total", "q_chi"):
        assert (applied[name]["producer"], applied[name]["sigma"], applied[name]["support"]) == (
            "fiber", "unavailable", "refracted_projection")
    assert recorded["holds"] == ["2d-orientation-parity"]


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_t1_stitch_contributor_replays_the_saved_acquisition_energy(tmp_path, backend):
    import json
    import re
    from dataclasses import replace

    import h5py
    import numpy as np
    from tests.xdart.tools.test_stitch_native_gi import _SAMPLE, _gi_form
    from xrd_tools.analysis.module_transaction import ModuleDisposition
    from xrd_tools.analysis.stitch_operation import read_stitch_contributor_view, run_stitch_operation
    from xrd_tools.analysis.stitch_values import StitchFrameSelector, prepare_stitch_tool
    from xrd_tools.integrate.stitch_gi import StitchGI
    from xrd_tools.io.analysis_artifact import canonical_analysis_provenance, read_analysis_artifact

    native = backend == "multigeometry"
    energy = 13000.0 if native else 17010.0
    gi = StitchGI(("q_ip", "q_oop"), incidence_motor="eta", tilt_motor="chi", sample_motors=_SAMPLE,
                  sample_orientation=3 if native else 2, corrections=_acquisition_spec().bound(energy))
    form = replace(_gi_form(tmp_path, backend, gi), mode="2d", npt_1d=20, npt_rad_2d=24, npt_azim_2d=16,
                   frame_selector=StitchFrameSelector(0, 0))
    spec = Path(form.spec_path)
    text = spec.read_text()
    if native:
        text = text.replace("#O0 del  nu", "#O0 del  nu  energy")
        text = re.sub(r"^(#P0 \S+ \S+) 0\.3 0 90 -1\.7$", rf"\g<1> {energy} -0.3 0 -90 -1.7", text, flags=re.M)
        text = text.replace("#N 2", "#N 3").replace("#L del  nu", "#L del  nu  energy")
        text = re.sub(r"^(1[45] -10)$", rf"\g<1> {energy}", text, flags=re.M)
    else:
        text = text.replace("17000.018", str(energy))
    spec.write_text(text, encoding="utf-8", newline="\n")

    request = prepare_stitch_tool(form).request
    assert request.plan.metadata_energy_eV == energy
    result = run_stitch_operation(request)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    (row,) = result.payload.contributing_frames
    scan = row["key"].split("/")[0][5:]
    view = read_stitch_contributor_view(result.payload, 0, scan=scan)
    np.testing.assert_allclose(view.axis_1d.values, result.payload.profile.axes[0][1], rtol=1e-7)
    np.testing.assert_allclose(view.axis_2d_x.values, result.payload.axis("q"), rtol=1e-7)
    np.testing.assert_allclose(view.intensity_1d, result.payload.profile.intensity, rtol=1e-7, equal_nan=True)
    np.testing.assert_allclose(view.intensity_2d, result.payload.intensity.T, rtol=1e-7, equal_nan=True)
    assert view.extra["wavelength_m"] == pytest.approx(request.provenance["wavelength_A"] * 1e-10, rel=1e-12, abs=0)

    # A pre-hold development record can still be browsed, but its contributor
    # must not be reduced again with the held coordinates.
    provenance = json.loads(result.payload.provenance_json)
    held = replace(gi, corrections=replace(gi.corrections, refraction=True))
    provenance["plan"]["gi"] = held.to_provenance()
    target = request.module.output.target
    with h5py.File(target, "r+") as handle:
        stitch = handle["entry/stitch"]
        del stitch["provenance_json"]
        stitch.create_dataset("provenance_json", data=np.bytes_(canonical_analysis_provenance(provenance)))
    payload = read_analysis_artifact(target)
    with pytest.raises(StitchOperationRefused, match="not yet refraction") as refused:
        read_stitch_contributor_view(payload, 0, scan=scan)
    assert refused.value.code == "STITCH_GI_REFRACTION_HELD"


def test_t3_xu_moves_its_lease_s_q_by_the_shared_kernel_and_zero_optics_are_bit_exact(tmp_path):
    """F (T3, XU): a refracting XU Stitch bins each frame's q vectors moved along an independently built circle normal
    by the shared kernel (from its own lease's measured q; 1e-12 above the horizon), and a zero-optics move of a lease
    returns its measured components bit for bit."""
    import numpy as np
    from tests.core.test_stacked_arm_extension import ANGLES
    from tests.core.test_xu_extended_arm import SHAPE, _record
    from xrd_tools.corrections.grazing import refracted_normal_sine
    from xrd_tools.corrections.optics import optical_constants
    from xrd_tools.integrate.xu_stitch import XuPowderQFrameLease, _xu_refracted_lease
    from xrd_tools.integrate.xu_transfer import transfer_arm_to_xu as transfer
    transferred = transfer(_record(), validation_angles=ANGLES)
    plain_captured, refracted_captured = {}, {}
    _xu_two_frames(tmp_path / "plain", transferred, None, plain_captured)
    _refracted, poses = _xu_two_frames(tmp_path / "refracted", transferred, _refraction_spec(), refracted_captured)
    measured = [q for q in plain_captured["q"] if q[0].shape == SHAPE]
    moved = [q for q in refracted_captured["q"] if q[0].shape == SHAPE]
    assert len(measured) == len(moved) == 2
    energy = float(transferred[0]["acquisition"]["energy_eV"])
    film = optical_constants(_refraction_spec().bound(energy).film, energy)
    for frame, (q, mine) in enumerate(zip(measured, moved)):
        normal = _circle_normal(0.0, poses[frame + 1][2], 90.6, 0.0)
        magnitude = np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2)
        ok = np.isfinite(magnitude) & (magnitude > 0)
        k0 = float(np.median((magnitude[ok] ** 2) / (-2.0 * q[1][ok])))
        q_oop = q[0] * normal[0] + q[1] * normal[1] + q[2] * normal[2]
        si = float(-normal[1])
        sf = q_oop / k0 - si
        up = sf > 0
        shift = np.full(q_oop.shape, refracted_normal_sine(si, film.delta, film.beta) - si)
        shift[up] += refracted_normal_sine(sf[up], film.delta, film.beta) - sf[up]
        for axis in range(3):
            expected = q[axis] + k0 * shift * normal[axis]
            np.testing.assert_allclose(mine[axis][up], expected[up], rtol=1e-12, atol=1e-15)
        root = np.empty(SHAPE + (3,))
        for axis in range(3):
            root[..., axis] = q[axis]
        lease = XuPowderQFrameLease((root[..., 0], root[..., 1], root[..., 2]), SHAPE)
        del root  # the lease's release fence: nothing else holds its root
        zero = _xu_refracted_lease(lease, normal, (0.0, 0.0), 2 * np.pi / k0)
        for axis in range(3):
            np.testing.assert_array_equal(zero._values[axis], q[axis])
        zero.release()
        lease.release()


def test_t5_an_authored_orthogonal_window_clips_the_corrected_auto_gi_bins():
    """F (T5's window witness): with an authored q_ip window the corrected Auto q_oop bins span the admitted pixels
    inside it over every frame (pyFAI's float32 axis, 1e-6), narrower than the unwindowed corrected bins; the window
    keeps its authored bounds."""
    import numpy as np
    from pyFAI.units import get_unit_fiber
    from xrd_tools.integrate.gid import _fiber_from_integrator
    from xrd_tools.integrate.multi import _streaming_multigeometry
    from xrd_tools.integrate.stitch_gi import StitchGI
    spec = _acquisition_spec()
    frames = _T5_FRAMES
    shape = tuple(next(iter(_arm_series((1.0,), (0.5,)))).detector.shape)
    images = [np.random.default_rng(130 + i).uniform(20, 80, shape) for i in range(len(frames))]

    def run(ip_range):
        gi = StitchGI(cuts=("q_oop",), incidence_motor="eta", tilt_motor="chi", sample_orientation=2,
                      corrections=spec, ip_range=ip_range)
        normals = [gi.normal({"eta": f[2], "chi": 90.6}) for f in frames]
        series = _arm_series([f[0] for f in frames], [f[1] for f in frames])
        _result, (cut,), _ = _streaming_multigeometry(
            images, len(frames), series.__iter__, mode="1d", npt_rad=48, npt_azim=1, unit="q_A^-1", method="full",
            radial_range=(0.3, 2.9), azimuth_range=None, mask=None, normalization=None, correct_solid_angle=True,
            error_model=None, polarization_factor=None, gi=gi, gi_angles=[gi.pyfai_angles(n) for n in normals],
            gi_normals=normals)
        axis = np.asarray(cut[3], dtype=float)
        step = (axis[-1] - axis[0]) / (len(axis) - 1)
        return axis[0] - step / 2, axis[-1] + step / 2
    window = (-0.4, 0.4)
    admitted = []
    for integrator, (_d, _n, eta) in zip(_arm_series([f[0] for f in frames], [f[1] for f in frames]), frames):
        normal = _circle_normal(0.0, eta, 90.6, 0.0)
        horizon, *_ = _independent_terms(spec, integrator, normal, shape)
        theta, tilt = StitchGI(cuts=("q_oop",), incidence_motor="eta", tilt_motor="chi",
                               sample_orientation=2).pyfai_angles(normal)
        fiber = _fiber_from_integrator(integrator, incident_angle=theta, tilt_angle=tilt, sample_orientation=2)
        pose = dict(incident_angle=np.radians(theta), tilt_angle=np.radians(tilt), sample_orientation=2)
        q_ip = np.asarray(fiber.array_from_unit(shape, "center", get_unit_fiber("qip_A^-1", **pose), scale=True))
        q_oop = np.asarray(fiber.array_from_unit(shape, "center", get_unit_fiber("qoop_A^-1", **pose), scale=True))
        detector = integrator.detector.mask
        keep = (~horizon & (q_ip >= window[0]) & (q_ip <= window[1])
                & (True if detector is None else ~np.asarray(detector, dtype=bool)))
        admitted.append(q_oop[keep])
    admitted = np.concatenate(admitted)
    windowed, open_ = run(window), run(None)
    np.testing.assert_allclose(windowed, (admitted.min(), admitted.max()), rtol=1e-6, atol=1e-9)
    assert windowed[0] >= open_[0] and windowed[1] <= open_[1] and windowed != open_


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_t1_a_corrected_gi_stitch_round_trips_through_the_notebook_replay_to_a_fresh_output(tmp_path, backend):
    """F (T1's replay): a corrected (refracting) GI Stitch form captured for the notebook/marimo operation replay runs
    again to a fresh output; reopened, the replayed record's GI value has the same effective spec digest and
    per-output applied state, and its I(q) the same numbers."""
    import json
    import re

    import h5py
    import numpy as np
    from tests.xdart.tools.test_stitch_native_gi import _SAMPLE, _gi_form
    from xrd_tools.analysis.module_transaction import ModuleDisposition
    from xrd_tools.analysis.stitch_operation import run_stitch_operation
    from xrd_tools.analysis.stitch_values import prepare_stitch_tool
    from xrd_tools.integrate.stitch_gi import StitchGI
    from xrd_tools.io.frame_view import read_frame_view
    from xrd_tools.notebooks.operation_replay import capture_stitch_form, run_operation_replay
    native = backend == "multigeometry"
    gi = StitchGI(("q_ip", "q_oop"), incidence_motor="eta", tilt_motor="chi", sample_motors=_SAMPLE,
                  sample_orientation=3 if native else 2, corrections=_acquisition_spec())
    form = _gi_form(tmp_path, backend, gi)
    if native:  # the native fixture's detector lies below its surface: the sample surface down
        header = Path(form.spec_path).read_text()
        Path(form.spec_path).write_text(re.sub(r"^(#P0 .*) 0\.3 0 90 -1\.7$", r"\1 -0.3 0 -90 -1.7", header,
                                               flags=re.M))
    original = run_stitch_operation(prepare_stitch_tool(form).requests[0])
    assert original.terminal.disposition is ModuleDisposition.COMMITTED, original.terminal
    replayed, = run_operation_replay("stitch", capture_stitch_form(form), data_root=tmp_path,
                                     output_root=tmp_path / "replayed")
    assert replayed.terminal.disposition is ModuleDisposition.COMMITTED, replayed.terminal

    def reopened(result):
        target = result.request.module.output.target
        with h5py.File(target, "r") as handle:
            recorded = json.loads(handle["entry/stitch/provenance_json"][()])["plan"]["gi"]
        return target, recorded
    (first, mine), (second, theirs) = reopened(original), reopened(replayed)
    assert Path(second).is_relative_to(tmp_path / "replayed") and first != second
    assert mine["corrections_digest"] == theirs["corrections_digest"] == _acquisition_spec().digest()
    assert mine["applied"] == theirs["applied"]
    np.testing.assert_array_equal(read_frame_view(first, 1, mode_1d="q_total").intensity_1d,
                                  read_frame_view(second, 1, mode_1d="q_total").intensity_1d)


@pytest.fixture(scope="module", params=("rough", "extended"))
def _today_pair(tmp_path_factory, request):
    """A calibration pair as today's calibration window makes it (`xu_transfer.transfer_arm_to_xu` of its arm, as
    `tests/core/test_turned_detector._pair`): the rough arm (`calibration_seed.rough_arm_record`, Pilatus300k, a camera
    keeping the axes) or a refined extended arm (`tests/core/test_xu_extended_arm._record`, its validation angles);
    its pyFAI record and its captured xrayutilities receipt."""
    import json

    from xrd_tools.analysis.xu_stitch_calibration import (
        XuStitchCalibrationInput, _canonical_bytes, capture_xu_stitch_calibration,
    )
    from xrd_tools.integrate.calibration_seed import rough_arm_record
    from xrd_tools.integrate.xu_transfer import transfer_arm_to_xu
    root = tmp_path_factory.mktemp(f"today_pair_{request.param}")
    if request.param == "rough":
        record = rough_arm_record(distance_m=1.0147173, detector="Pilatus300k", beam_px=(97.0, 243.0),
                                  wavelength_m=0.953724089788569e-10, camera=None)
        angles = [(0.0, 0.0), (12.0, 0.0), (25.0, 4.0)]
    else:
        from tests.core.test_stacked_arm_extension import ANGLES
        from tests.core.test_xu_extended_arm import _record
        record, angles = _record(), ANGLES
    asset, _transfer = transfer_arm_to_xu(record, validation_angles=angles)
    (root / "cal.json").write_text(json.dumps(record), encoding="utf-8")
    (root / "cal.xu.json").write_bytes(_canonical_bytes(asset))
    return record, capture_xu_stitch_calibration(XuStitchCalibrationInput(root / "cal.xu.json"), project_root=root)


def _today_pair_frames(pair, poses):
    """Per pose: the native integrator (as the operation builds it) and the XU partner's lease values: its lab rays,
    and its GI coordinates for psic circles eta 0.3, chi 90, phi -1.7 (orientation 2)."""
    import numpy as np
    from xrd_tools.core.energy import energy_eV_to_wavelength_m
    from xrd_tools.core.geometry import Diffractometer
    from xrd_tools.core.geometry.xu_runtime import xu_runtime_session
    from xrd_tools.integrate.multi import create_multigeometry_integrators_from_geometry
    from xrd_tools.integrate.stitch_gi import StitchGI
    from xrd_tools.integrate.xu_stitch import XuPowderQProvider, resolve_xu_stitch_effective_geometry
    record, receipt = pair
    diff = Diffractometer.from_pyfai_goniometer(record, source_motors={"del_angle": "del", "nu_angle": "nu"},
                                                base=Diffractometer.psic())
    gi = StitchGI(("q_ip", "q_oop"), incidence_motor="eta", tilt_motor="chi", sample_orientation=2,
                  sample_motors=(("mu", "mu"), ("phi", "phi")))
    normal = gi.normal({"eta": 0.3, "chi": 90.0, "mu": 0.0, "phi": -1.7})
    frames = []
    with xu_runtime_session() as session:
        geometry = resolve_xu_stitch_effective_geometry(receipt, session)
        provider = XuPowderQProvider(geometry, receipt.projection.value["acquisition"])
        wavelength_A = energy_eV_to_wavelength_m(geometry.projection.energy_eV) * 1e10
        for delta, nu in poses:
            integrator, = create_multigeometry_integrators_from_geometry(
                diff, {"del": np.array([delta]), "nu": np.array([nu])})
            lease = provider.frame(nu=nu, del_=delta)
            try:
                rays = (np.array(lease.scattered_rays(wavelength_A, (0.0, 1.0, 0.0)))
                        if hasattr(lease, "scattered_rays") else None)
                q_ip, q_oop = (np.array(value) for value in lease.gi_coordinates(normal, gi.in_plane_axis(normal)))
            finally:
                lease.release()
            frames.append((integrator, rays, q_ip, q_oop))
    return gi, normal, frames


def test_t2a_native_rays_are_the_xu_partner_s_on_a_pair_made_today(_today_pair):
    """F (T2a; F-FRAME's guard): on a pair today's calibration window makes, Stitch's native rays (`multi._psic_rays`
    of the operation's integrators) are its xrayutilities partner's lab rays per pixel within 1e-5 degrees, at a
    del-only and a del-and-nu pose; a turn about the beam, which the transfer's |q| and polarization gates cannot see,
    is tens of degrees off."""
    import threading

    import numpy as np
    from xrd_tools.integrate.multi import _psic_rays
    _gi, _normal, frames = _today_pair_frames(_today_pair, ((30.0, 0.0), (12.0, 4.0)))

    def degrees_apart(a, b):
        a = a / np.linalg.norm(a, axis=-1, keepdims=True)
        b = b / np.linalg.norm(b, axis=-1, keepdims=True)
        return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))
    for integrator, rays, _q_ip, _q_oop in frames:
        native = _psic_rays(integrator, tuple(integrator.detector.shape), threading.Lock())
        assert native.shape == rays.shape
        assert float(degrees_apart(native, rays).max()) < 1e-5
        assert float(degrees_apart(native * np.array((-1.0, 1.0, -1.0)), rays).max()) > 30.0


def test_released_native_gi_coordinates_are_the_xu_partner_s_on_a_pair_made_today(_today_pair):
    """P (F-FRAME): on such a pair the native GI coordinates every native GI pass bins (pyFAI's fiber q_ip and q_oop at
    `StitchGI.pyfai_angles` and the sample orientation as given) are the xrayutilities partner's `gi_coordinates` for
    the same circles, per pixel within 1e-6 A^-1, and the detector lies above the chi-90 surface (q_oop > 0)."""
    import math

    import numpy as np
    import pyFAI.units as units
    from xrd_tools.integrate.gid import _fiber_from_integrator
    gi, normal, frames = _today_pair_frames(_today_pair, ((30.0, 0.0), (12.0, 4.0)))
    incidence, tilt = gi.pyfai_angles(normal)
    for integrator, _rays, q_ip, q_oop in frames:
        shape = tuple(integrator.detector.shape)
        fiber = _fiber_from_integrator(integrator, incident_angle=incidence, tilt_angle=tilt,
                                       sample_orientation=gi.sample_orientation)
        native = {name: np.asarray(fiber.array_from_unit(shape, "center", units.get_unit_fiber(
            name, incident_angle=math.radians(incidence), tilt_angle=math.radians(tilt),
            sample_orientation=gi.sample_orientation), scale=True), dtype=np.float64)
            for name in ("qip_A^-1", "qoop_A^-1")}
        np.testing.assert_allclose(native["qip_A^-1"], q_ip, rtol=0, atol=1e-6)
        np.testing.assert_allclose(native["qoop_A^-1"], q_oop, rtol=0, atol=1e-6)
        assert float(q_oop.min()) > 0.0


def test_t3_t5_a_refracting_xu_stitch_2d_maps_and_windows_on_the_moved_chi(tmp_path):
    """F (T3, T5; XU 2-D): a refracting XU Stitch 2D takes each pixel's chi from its moved lease, for the map and for
    I(q)'s chi window: pyFAI's chi of the shared kernel's moved q in the asset's frame (computed here from the moved q,
    1e-12), not the measured q's; the map's automatic chi range spans the moved chi of the admitted pixels of both
    frames inside its authored radial window (the geometric mask and each frame's horizon out, the horizon from the
    measured q and an independently built circle normal). I(q)'s windowed coverage counts the valid pixels whose
    moved chi lies in the window."""
    import numpy as np
    from tests.core.test_stacked_arm_extension import ANGLES
    from tests.core.test_xu_extended_arm import SHAPE, _receipt, _record
    from xrd_tools.core.geometry.xu_runtime import xu_runtime_session
    from xrd_tools.integrate.xu_stitch import resolve_xu_stitch_effective_geometry
    from xrd_tools.integrate.xu_transfer import transfer_arm_to_xu as transfer
    transferred = transfer(_record(), validation_angles=ANGLES)
    with xu_runtime_session() as session:
        geometry = resolve_xu_stitch_effective_geometry(_receipt(tmp_path / "asset", transferred[0]), session)
        camera, geometric = tuple(geometry.projection.camera), np.array(geometry.mask, dtype=bool)
    assert camera == ("x+", "z-")  # pyFAI's chi in this frame: atan2(q_x, -q_z)
    plain = {}
    _xu_two_frames(tmp_path / "plain", transferred, None, plain)
    measured = [q for q in plain["q"] if q[0].shape == SHAPE]
    chis = []
    for frame in range(2):
        q = measured[frame]
        chis.append(np.degrees(np.arctan2(q[0], -q[2])))
    window = (float(np.nanpercentile(chis[0], 35)), float(np.nanpercentile(chis[0], 65)))
    runs = {}
    for name, grid in (("map", (24, 16, None)), ("window", None)):
        captured = {}
        extra = {"map_grid": grid} if grid is not None else {"azimuth_range_1d": window}
        result, poses = _xu_two_frames(tmp_path / name, transferred, _refraction_spec(), captured, **extra)
        runs[name] = (result, captured)
    admitted_chi, windowed, measured_windowed = [], 0, 0
    _result, captured = runs["map"]
    arrays = [a for a in captured["arrays"] if a["chi"] is not None and a["chi"].shape == SHAPE]
    moved = [q for q in captured["q"] if q[0].shape == SHAPE][-2:]  # histogram leases come after the scout
    assert len(moved) == len(arrays) == 2
    radial_window = (0.1, 3.0)  # the figure's map inherits the profile's authored range
    for frame in range(2):
        q, mine = moved[frame], arrays[frame]
        expected = np.degrees(np.arctan2(q[0], -q[2]))
        finite = np.isfinite(expected)
        np.testing.assert_allclose(mine["chi"][finite], expected[finite], rtol=1e-12, atol=1e-12)
        assert float(np.nanmax(np.abs(expected - chis[frame]))) > 1e-6  # the moved chi, not the measured
        normal = _circle_normal(0.0, poses[frame + 1][2], 90.6, 0.0)
        m = measured[frame]
        magnitude = np.sqrt(m[0] ** 2 + m[1] ** 2 + m[2] ** 2)
        ok = np.isfinite(magnitude) & (magnitude > 0)
        k0 = float(np.median((magnitude[ok] ** 2) / (-2.0 * m[1][ok])))
        up = (m[0] * normal[0] + m[1] * normal[1] + m[2] * normal[2]) / k0 + normal[1] > 0
        admitted = up & ~geometric & finite
        assert 0 < int(admitted.sum()) < admitted.size  # the frame straddles its horizon
        admitted_chi.append(expected[admitted & (mine["q"] >= radial_window[0]) & (mine["q"] <= radial_window[1])])
    chi_map = np.asarray(runs["map"][0].map[0].azimuthal, dtype=float)
    step = (chi_map[-1] - chi_map[0]) / (len(chi_map) - 1)
    span = np.concatenate(admitted_chi)
    np.testing.assert_allclose((chi_map[0] - step / 2, chi_map[-1] + step / 2), (span.min(), span.max()),
                               rtol=1e-12, atol=1e-9)
    result, captured = runs["window"]
    arrays = [a for a in captured["arrays"] if a["chi"] is not None and a["chi"].shape == SHAPE]
    assert len(arrays) == 2
    edges = (0.1, 3.0)
    for frame, mine in enumerate(arrays):
        chi = mine["chi"]
        inside = mine["valid"] & np.isfinite(chi) & (mine["q"] >= edges[0]) & (mine["q"] <= edges[1])
        windowed += int(np.count_nonzero(inside & (chi >= window[0]) & (chi <= window[1])))
        measured_windowed += int(np.count_nonzero(inside & (chis[frame] >= window[0]) & (chis[frame] <= window[1])))
    assert windowed != measured_windowed  # the window cuts the moved chi differently from the measured
    assert float(np.sum(result.diagnostics.coverage)) == windowed


@pytest.mark.parametrize("mode", ("1d", "2d"))
@_REFRACTION_HELD
def test_t3_a_refracted_native_gi_stitch_with_poisson_errors_commits_without_sigma_on_its_refracted_outputs(
        tmp_path, mode):
    """F (T3 with pyFAI's error model): with Poisson errors a refracted native GI Stitch 1D or 2D commits; its
    refracted I(q) (and a Stitch 2D's q-chi map) read back without an uncertainty, as the applied state records
    (sigma unavailable), while the same Stitch with the same optics and refraction off keeps pyFAI's finite sigma
    there."""
    import json
    import re
    from dataclasses import replace

    import h5py
    import numpy as np
    from tests.xdart.tools.test_stitch_native_gi import _SAMPLE, _gi_form
    from xrd_tools.analysis.module_transaction import ModuleDisposition
    from xrd_tools.analysis.stitch_operation import run_stitch_operation
    from xrd_tools.analysis.stitch_values import prepare_stitch_tool
    from xrd_tools.integrate.stitch_gi import StitchGI
    from xrd_tools.io.frame_view import read_frame_view

    def run(root, spec):
        root.mkdir()
        gi = StitchGI(("q_ip", "q_oop"), incidence_motor="eta", tilt_motor="chi", sample_motors=_SAMPLE,
                      sample_orientation=3, corrections=spec)
        form = replace(_gi_form(root, "multigeometry", gi), error_model="poisson",
                       **({"mode": "2d", "npt_rad_2d": 48, "npt_azim_2d": 32} if mode == "2d" else {}))
        header = Path(form.spec_path).read_text()  # the native fixture's detector lies below a chi-90 surface
        Path(form.spec_path).write_text(re.sub(r"^(#P0 .*) 0\.3 0 90 -1\.7$", r"\1 -0.3 0 -90 -1.7", header,
                                               flags=re.M))
        request = prepare_stitch_tool(form).request
        result = run_stitch_operation(request)
        assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
        target = request.module.output.target
        with h5py.File(target, "r") as handle:
            applied = json.loads(handle["entry/stitch/provenance_json"][()])["plan"]["gi"]["applied"]
        return applied, read_frame_view(target, 1, mode_1d="q_total")
    refracted, view = run(tmp_path / "refracted", _refraction_spec())
    optics, plain = run(tmp_path / "optics", replace(_refraction_spec(), refraction=False))
    assert refracted["q_total"]["sigma"] == "unavailable" and "sigma" not in optics["q_total"]
    assert view.sigma_1d is None or not np.isfinite(view.sigma_1d).any()
    assert np.isfinite(view.intensity_1d).any()
    assert plain.sigma_1d is not None and np.isfinite(plain.sigma_1d).any()
    if mode == "2d":
        assert refracted["q_chi"]["sigma"] == "unavailable" and "sigma" not in optics["q_chi"]
        assert view.sigma_2d is None or not np.isfinite(view.sigma_2d).any()
        assert np.isfinite(view.intensity_2d).any()
        assert plain.sigma_2d is not None and np.isfinite(plain.sigma_2d).any()


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_t5_an_all_below_corrected_gi_stitch_with_every_range_authored_refuses_by_name(tmp_path, backend):
    """F (T5): with I(q)'s q range and chi window and both GI cut ranges authored (no Auto scout runs), a corrected
    GI Stitch whose detector lies wholly below its sample surface at every frame ends with the named reason (no pixel
    admitted: the incidence, the masks and the windows) and leaves no target, on both backends; not a storage
    failure."""
    import re
    from dataclasses import replace

    from tests.xdart.tools.test_stitch_native_gi import _SAMPLE, _gi_form
    from xrd_tools.analysis.module_transaction import ModuleDisposition
    from xrd_tools.analysis.stitch_operation import run_stitch_operation
    from xrd_tools.analysis.stitch_values import prepare_stitch_tool
    from xrd_tools.integrate.stitch_gi import StitchGI
    native = backend == "multigeometry"
    gi = StitchGI(("q_ip", "q_oop"), incidence_motor="eta", tilt_motor="chi", sample_motors=_SAMPLE,
                  sample_orientation=2 if native else 3, corrections=replace(_refraction_spec(), refraction=False),
                  ip_range=(-4.0, 4.0), oop_range=(-4.0, 4.0))
    form = replace(_gi_form(tmp_path, backend, gi), q_range=(1.0, 5.2), chi_range_1d=(-180.0, 180.0))
    if not native:  # the XU fixture's detector lies above a chi-90 surface: the surface down puts it below
        header = Path(form.spec_path).read_text()
        Path(form.spec_path).write_text(re.sub(r"^(#P0 .*) 0\.3 0 90 -1\.7$", r"\1 -0.3 0 -90 -1.7", header,
                                               flags=re.M))
    request = prepare_stitch_tool(form).request
    target = Path(request.module.output.target)
    terminal = run_stitch_operation(request).terminal
    assert terminal.disposition in (ModuleDisposition.FAILED, ModuleDisposition.REFUSED), terminal
    assert "no pixel of the corrected Stitch is admitted at any of its frames" in str(terminal.diagnostic)
    assert "the calibration's camera" in str(terminal.diagnostic)  # his "Guard corrected runs": the camera named
    assert terminal.code != "STITCH_RESULT_STORAGE_PROJECTION_INVALID"
    assert not target.exists() and not any(target.parent.iterdir())


def test_a_corrected_native_gi_stitch_refuses_a_pre_frame_calibration_pair_by_name(tmp_path):
    """F (GI-NATIVE-PRE-FRAME-CALIBRATION, his ruling "Guard corrected runs"): a corrected native GI Stitch whose
    pyFAI calibration has its xrayutilities half beside it in the frozen pre-frame frame (the canonical asset's camera
    x-, z+) refuses at preparation by name, naming the camera to calibrate with; with today's camera beside it, or no
    xrayutilities half, it prepares; an uncorrected GI Stitch beside the old half prepares (released behaviour)."""
    import hashlib
    import json
    from dataclasses import replace

    from tests.xdart.tools.test_stitch_native_gi import _SAMPLE, _gi_form
    from xrd_tools.analysis.live_preview_stitch import _StitchPreviewKernel
    from xrd_tools.analysis.stitch_values import StitchToolPreflightRefused, prepare_stitch_tool
    from xrd_tools.analysis.xu_stitch_calibration import canonical_surface_resource_bytes
    from xrd_tools.integrate.stitch_gi import StitchGI

    def form(root, corrections):
        root.mkdir()
        gi = StitchGI(("q_ip", "q_oop"), incidence_motor="eta", tilt_motor="chi", sample_motors=_SAMPLE,
                      sample_orientation=2, corrections=corrections)  # the fixture's chi-90 header (preparation only)
        return _gi_form(root, "multigeometry", gi)
    spec = replace(_refraction_spec(), refraction=False)
    old = canonical_surface_resource_bytes()
    assert json.loads(old)["xrayutilities"]["camera"] == ["x-", "z+"]
    refused = form(tmp_path / "old", spec)
    calibration = Path(refused.geometry_path)
    partner = calibration.with_suffix(".xu.json")
    partner.write_bytes(old)
    partner.with_suffix(".json.provenance.json").write_text(json.dumps({
        "pyfai_calibration": {"sha256": hashlib.sha256(calibration.read_bytes()).hexdigest()},
        "xu_calibration": {"sha256": hashlib.sha256(old).hexdigest()},
    }))
    with pytest.raises(StitchToolPreflightRefused, match="GI_CALIBRATION_PRE_FRAME") as caught:
        prepare_stitch_tool(refused)
    assert "x−, z+" in str(caught.value) and "geometry.xu.json" in str(caught.value)
    with pytest.raises(StitchOperationRefused, match="fitted before Stitch's camera frame") as caught:
        _StitchPreviewKernel(refused)
    assert caught.value.code == "GI_CALIBRATION_PRE_FRAME"
    today = form(tmp_path / "today", spec)
    Path(today.geometry_path).with_suffix(".xu.json").write_text(json.dumps({"xrayutilities": {"camera": ["x+", "z-"]}}))
    assert prepare_stitch_tool(today).request is not None
    assert prepare_stitch_tool(form(tmp_path / "alone", spec)).request is not None
    plain = form(tmp_path / "plain", None)
    Path(plain.geometry_path).with_suffix(".xu.json").write_bytes(old)
    assert prepare_stitch_tool(plain).request is not None


@pytest.mark.parametrize("orientation", (6, 7))
def test_a_corrected_gi_frame_refuses_an_incidence_that_is_a_rounding_residue_of_zero(orientation):
    """F: Stitch's Manual incidence is eta's turn, which a vertical-surface mounting's normal cannot carry: in sample
    orientations 6 and 7 the physical incidence is a rounding residue (about 3e-19 rad) where 0.145 deg was typed. A
    factor that needs a positive incidence (Fresnel with the unbounded footprint here) refuses it by name, as at zero,
    instead of dividing by a footprint factor of order 1e18."""
    import threading

    import numpy as np
    from xrd_tools.corrections.grazing import Footprint, GICorrections, gi_frame_terms_from_rays
    from xrd_tools.corrections.optics import OpticalInputError, OpticalMaterial
    from xrd_tools.integrate.stitch_gi import StitchGI
    beam = np.array((0.0, 1.0, 0.0))
    gi = StitchGI(("q_ip", "q_oop"), incident_angle_deg=0.145, tilt_angle_deg=0.0, sample_orientation=orientation)
    normal = gi.normal({})
    residue = float(np.arcsin(-beam @ normal))
    assert 0.0 < residue < 1e-15  # not zero, not an incidence
    spec = GICorrections(film=OpticalMaterial(delta=7.0e-6, beta=4.0e-7, reference_energy_eV=12400.0),
                         footprint=Footprint("unbounded"), fresnel=True)
    rays = np.zeros((2, 2, 3))
    rays[..., 1], rays[..., 2] = 1.0, 0.3
    with pytest.raises(OpticalInputError, match="must lie strictly between 0 and 90 degrees"):
        gi_frame_terms_from_rays(spec, rays, normal, beam, theta_deg=gi.pyfai_angles(normal)[0], tilt_deg=0.0,
                                 energy_eV=12400.0, shape=(2, 2), geometry_lock=threading.Lock())


def test_a_corrected_native_gi_stitch_runs_on_a_calibration_carrying_its_recorded_setup(tmp_path):
    """Stage A x GI (the merge of v1.2.22, before event 4): a pyFAI calibration carrying stage A's ``xdart_setup``
    block, as a save from the calibration window writes it, still prepares and runs a corrected native GI Stitch to
    a committed record; the block parses as an authored setup."""
    import hashlib
    import json
    import re

    from tests.xdart.tools.test_stitch_native_gi import _SAMPLE, _gi_form
    from xrd_tools.analysis.module_transaction import ModuleDisposition
    from xrd_tools.analysis.stitch_operation import run_stitch_operation
    from xrd_tools.analysis.stitch_values import prepare_stitch_tool
    from xrd_tools.analysis.xu_stitch_calibration import canonical_surface_resource_bytes
    from xrd_tools.integrate.calibration_setup import parse_authored_setup, setup_record_for_fit
    from xrd_tools.integrate.stitch_gi import StitchGI
    gi = StitchGI(("q_ip",), incidence_motor="eta", tilt_motor="chi", sample_motors=_SAMPLE, sample_orientation=3,
                  corrections=_acquisition_spec())
    form = _gi_form(tmp_path, "multigeometry", gi)
    header = Path(form.spec_path).read_text()  # surface down, a reflection geometry with admitted pixels (T1 run)
    Path(form.spec_path).write_text(re.sub(r"^(#P0 .*) 0\.3 0 90 -1\.7$", r"\1 -0.3 0 -90 -1.7", header, flags=re.M))
    calibration = Path(form.geometry_path)
    record = json.loads(calibration.read_text())
    record["xdart_setup"] = setup_record_for_fit(
        record, {"image_rotation": 0, "source_motors": {"del_angle": "del", "nu_angle": "nu"}})
    calibration.write_text(json.dumps(record), encoding="utf-8")
    assert parse_authored_setup(json.loads(calibration.read_text())) is not None
    request = prepare_stitch_tool(form).request
    result = run_stitch_operation(request)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal

    # An old companion beside a current primary cannot establish that primary's
    # camera frame when its pin identifies a different fit.
    partner = calibration.with_suffix(".xu.json")
    foreign = canonical_surface_resource_bytes()
    partner.write_bytes(foreign)
    partner.with_suffix(".json.provenance.json").write_text(json.dumps({
        "pyfai_calibration": {"sha256": "0" * 64},
        "xu_calibration": {"sha256": hashlib.sha256(foreign).hexdigest()},
    }))
    assert prepare_stitch_tool(form).request is not None


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_b1_a_stitch_holds_refraction_by_name_before_reading_any_frame(tmp_path, backend):
    """GI-CORRECTIONS-1222 event 4, B1 (maintainer, 2026-12-01: "Hold Stitch refraction (Recommended)"). A Stitch on
    either backend refuses refraction by name when it prepares (Preview), so no Run reads a frame under it. The same
    Stitch with the same optics and refraction off prepares."""
    import re
    from dataclasses import replace

    from tests.xdart.tools.test_stitch_native_gi import _SAMPLE, _gi_form
    from xrd_tools.analysis.stitch_values import prepare_stitch_tool
    from xrd_tools.integrate.stitch_gi import StitchGI

    native = backend == "multigeometry"

    def gi(spec):
        return StitchGI(("q_ip", "q_oop"), incidence_motor="eta", tilt_motor="chi", sample_motors=_SAMPLE,
                        sample_orientation=3 if native else 2, corrections=spec)

    held = _gi_form(tmp_path, backend, gi(_refraction_spec()))
    if native:  # the native fixture's detector lies below its surface: the sample surface down
        header = Path(held.spec_path).read_text()
        Path(held.spec_path).write_text(re.sub(r"^(#P0 .*) 0\.3 0 90 -1\.7$", r"\1 -0.3 0 -90 -1.7", header,
                                               flags=re.M))
    with pytest.raises(StitchToolPreflightRefused, match="STITCH_GI_REFRACTION_HELD"):
        prepare_stitch_tool(held)
    assert prepare_stitch_tool(replace(held, gi=gi(_acquisition_spec()))).requests


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_b1_provisional_live_stitch_refuses_held_refraction_at_science_admission(tmp_path, backend):
    from tests.xdart.tools.test_stitch_native_gi import _SAMPLE, _gi_form
    from xrd_tools.analysis.live_preview_stitch import _StitchPreviewKernel
    from xrd_tools.integrate.stitch_gi import StitchGI

    gi = StitchGI(("q_ip", "q_oop"), incidence_motor="eta", tilt_motor="chi", sample_motors=_SAMPLE,
                  corrections=_refraction_spec())
    with pytest.raises(StitchOperationRefused, match="not yet refraction") as refused:
        _StitchPreviewKernel(_gi_form(tmp_path, backend, gi))
    assert refused.value.code == "STITCH_GI_REFRACTION_HELD"


def test_b1_a_headless_stitch_plan_holds_refraction_too():
    """GI-CORRECTIONS-1222 event 4, B1: run_stitch (the public headless plan, examples/headless_stitch.py) holds
    refraction as preparation does, before reading a frame. The same plan with the optics alone runs."""
    import numpy as np
    from tests.core.test_stacked_arm_extension import _calibration
    from xrd_tools.analysis.plans import StitchPlan, run_stitch
    from xrd_tools.core.geometry import Diffractometer
    from xrd_tools.core.geometry.stacked_arm import StackedDetectorArm
    from xrd_tools.core.scan import ScanFrame
    from xrd_tools.integrate.stitch_gi import StitchGI
    from xrd_tools.sources import MemoryFrameSource
    arm = StackedDetectorArm(nu_motor="nu", del_motor="del", nu_offset=.01, del_offset=-.02)
    diff = Diffractometer.from_pyfai_goniometer(arm.to_pyfai_goniometer(_calibration()),
                                                source_motors={"del_angle": "del", "nu_angle": "nu"})
    shape = tuple(next(iter(_arm_series((1.0,), (0.5,)))).detector.shape)
    image = np.random.default_rng(37).uniform(20.0, 80.0, shape)

    def run(spec):
        gi = StitchGI(cuts=("q_oop",), incidence_motor="eta", tilt_motor="chi", sample_orientation=2,
                      corrections=spec, oop_range=(0.0, 4.0), ip_range=(-6.0, 6.0))
        source = MemoryFrameSource([ScanFrame(0, image=image, metadata={"del": 1.0, "nu": 0.5, "eta": 0.3,
                                                                       "chi": 90.6})], name="gi-stitch")
        return run_stitch(StitchPlan(diffractometer=diff, streaming_multigeometry=True, stitch_gi=gi, mode="1d",
                                     npt_1d=48, radial_range=(0.2, 3.0), method="full", max_eager_bytes=None), source)

    with pytest.raises(ValueError, match="not yet refraction"):
        run(_refraction_spec())
    assert run(_acquisition_spec()) is not None
