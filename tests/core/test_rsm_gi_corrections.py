"""GI-CORRECTIONS-1222 stage 7 (milestone B; DESIGN v2.2 section 10, rows M1-M4): Int's GI corrections in RSM.

M1: RSM's per-frame corrections (``RSMFrameCorrections``) carry Int's ``GICorrections`` as effective science through
the plan's identity, its provenance and the notebook replay, and lift the "gi-intensity-corrections" hold; an
uncorrected RSM keeps its identity, provenance and holds (P). M2: each frame's surface normal and pixel rays come from
RSM's own geometry in one handed lab frame (the instrument record's circles, the mapper's zero offsets, mount and ROI;
17-2's mirror applies only at the HKL transform). M3: f.G joins the gridder weight. M4: refraction stays gated.

Every row opens its owner the way the operation does. Imports are inside each row, so the file collects against the
fail-before parent ``17e12ceb``, where the F rows fail at their owning entry points.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.core.test_rsm_operation_r2_real_data import _form, rsm_r2_project  # noqa: F401 (the fixture)
from tests.core.test_rsm_calibration_geometry import v3_asset  # noqa: F401 (the fixture)

CXRO_SI = (4.88892465e-06, 7.37899413e-08)
CXRO_HFO2 = (1.51052745e-05, 1.90960441e-06)
GI_HOLDS = ("gi-q-coordinate-correction", "gi-intensity-corrections")


def _spec(**changes):
    """HfO2 on Si at its reference energy: footprint, Fresnel and absorption (no refraction)."""
    from dataclasses import replace

    from xrd_tools.corrections.grazing import Footprint, GICorrections
    from xrd_tools.corrections.optics import OpticalMaterial
    spec = GICorrections(
        film=OpticalMaterial(delta=CXRO_HFO2[0], beta=CXRO_HFO2[1], reference_energy_eV=12400.0),
        film_thickness_m=20e-9,
        substrate=OpticalMaterial(delta=CXRO_SI[0], beta=CXRO_SI[1], reference_energy_eV=12400.0),
        footprint=Footprint("unbounded"), fresnel=True, absorption=True)
    return replace(spec, **changes) if changes else spec


def _request(project, name, corrections=None, **form_changes):
    from dataclasses import replace

    from xrd_tools.analysis.rsm_values import prepare_rsm_tool_v2
    form = replace(_form(project, (43,), 40), output_path=Path(project) / f"rsm-gi-{name}.nexus", **form_changes)
    if corrections is not None:
        form = replace(form, corrections=corrections)
    return prepare_rsm_tool_v2(form).request


# ---- M1: the carrier ------------------------------------------------------------------------------------------------

@pytest.mark.slow
def test_m1_an_uncorrected_rsm_keeps_its_identity_provenance_and_holds(rsm_r2_project):
    """P: without GI corrections an RSM keeps the plan fingerprint, the frame-corrections record and both GI holds it
    had, whatever its other corrections."""
    from xrd_tools.analysis.rsm_operation import RSMFrameCorrections
    plain = _request(rsm_r2_project, "m1-plain")
    off = _request(rsm_r2_project, "m1-off", RSMFrameCorrections())
    on = _request(rsm_r2_project, "m1-on", RSMFrameCorrections(solid_angle=True, polarization_factor=0.99))
    assert plain.plan.fingerprint == off.plan.fingerprint != on.plan.fingerprint
    assert set(GI_HOLDS) <= set(plain.provenance["holds"]) and set(GI_HOLDS) <= set(on.provenance["holds"])
    record = on.provenance["plan"]["frame_corrections"]
    assert record == {"mask": None, "threshold": None, "dark": None, "flat": None, "solid_angle": True,
                      "polarization_factor": 0.99}


@pytest.mark.slow
def test_m1_the_corrections_reach_the_plan_identity_and_provenance_and_lift_the_intensity_hold(rsm_r2_project):
    """F: a corrected RSM's plan identity carries the spec's digest, its provenance the spec and digest beside its
    other corrections; the "gi-intensity-corrections" hold is lifted and "gi-q-coordinate-correction" stays (M4). An
    inactive spec is no correction: the uncorrected plan."""
    from xrd_tools.analysis.rsm_operation import RSMFrameCorrections
    from xrd_tools.corrections.grazing import GICorrections
    spec = _spec()
    plain = _request(rsm_r2_project, "m1c-plain", RSMFrameCorrections(solid_angle=True))
    corrected = _request(rsm_r2_project, "m1c-on", RSMFrameCorrections(solid_angle=True, gi_corrections=spec))
    inactive = _request(rsm_r2_project, "m1c-inactive",
                        RSMFrameCorrections(solid_angle=True, gi_corrections=GICorrections()))
    assert corrected.plan.fingerprint != plain.plan.fingerprint == inactive.plan.fingerprint
    record = corrected.provenance["plan"]["frame_corrections"]
    assert record["gi_corrections"] == spec.to_dict() and record["gi_corrections_digest"] == spec.digest()
    assert "gi_corrections" not in plain.provenance["plan"]["frame_corrections"]
    assert "gi-intensity-corrections" not in corrected.provenance["holds"]
    assert "gi-q-coordinate-correction" in corrected.provenance["holds"]
    assert corrected.plan.corrections.corrections.gi_corrections == spec.effective()


def test_m1_the_spec_is_int_s_exact_effective_value_without_a_specular_check():
    """F: RSM takes Int's exact ``GICorrections`` as effective science (an inactive spec is None); Int's specular
    check is a single frame's and refuses."""
    from xrd_tools.analysis.rsm_operation import RSMFrameCorrections
    from xrd_tools.corrections.grazing import GICorrections
    spec = _spec()
    assert RSMFrameCorrections(gi_corrections=spec).gi_corrections == spec.effective()
    assert RSMFrameCorrections(gi_corrections=GICorrections()).gi_corrections is None
    assert RSMFrameCorrections(gi_corrections=GICorrections()) == RSMFrameCorrections()
    with pytest.raises(TypeError, match="GICorrections"):
        RSMFrameCorrections(gi_corrections=spec.to_dict())
    with pytest.raises(ValueError, match="specular"):
        RSMFrameCorrections(gi_corrections=_spec(specular_check=True))


def test_m1_the_notebook_replay_round_trips_the_corrections():
    """F/P: the notebook operation replay encodes the spec and decodes the same corrections (F); corrections without
    it keep their payload (P)."""
    from xrd_tools.analysis.rsm_operation import RSMFrameCorrections
    from xrd_tools.notebooks.operation_replay import _decode, _encode
    project, output = Path("/project"), Path("/output")
    plain = RSMFrameCorrections(solid_angle=True, polarization_factor=0.99)
    payload = _encode(plain, project)
    assert "gi_corrections" not in payload["fields"]
    assert _decode(payload, project, output) == plain
    corrected = RSMFrameCorrections(solid_angle=True, polarization_factor=0.99, gi_corrections=_spec())
    assert _decode(_encode(corrected, project), project, output) == corrected


# ---- M4: refraction stays gated ---------------------------------------------------------------------------------------

@pytest.mark.slow
def test_m4_refraction_in_a_new_rsm_request_refuses_by_name_before_decode_or_target(rsm_r2_project, monkeypatch):
    """F: a new RSM request whose GI corrections include refraction refuses by name at Preview, before any source
    decode, gridder or output target (moving q needs the separate 3-D position gate)."""
    from xrd_tools.analysis import rsm_operation
    from xrd_tools.analysis.rsm_operation import RSMFrameCorrections
    from xrd_tools.analysis.rsm_values import RSMToolPreflightRefused

    def no_decode(*_args, **_kwargs):
        raise AssertionError("a refused request decoded a frame")
    monkeypatch.setattr(rsm_operation, "_load_rsm_v2_raw_chunk", no_decode)
    output = Path(rsm_r2_project) / "rsm-gi-m4.nexus"
    with pytest.raises(RSMToolPreflightRefused) as refused:
        _request(rsm_r2_project, "m4", RSMFrameCorrections(gi_corrections=_spec(refraction=True)))
    assert refused.value.code == "RSM_GI_REFRACTION_GATED"
    assert "refraction" in str(refused.value)
    assert not output.exists()


def test_m4_the_headless_refusal_and_the_held_key_stay():
    """P: the headless fixed-pose RSM path still refuses refraction by name, and RSM still declares the q-coordinate
    hold."""
    from xrd_tools.analysis.rsm_operation import _RSM_V2_HOLDS
    from xrd_tools.corrections.grazing import GICorrectionStack, GISettings
    from xrd_tools.core.geometry.pixel_q import DetectorHeader
    from xrd_tools.rsm.corrections import rsm_correction_weight
    assert "gi-q-coordinate-correction" in _RSM_V2_HOLDS
    header = DetectorHeader(cch1=4.0, cch2=6.0, pwidth1=0.172, pwidth2=0.172, distance=600.0, Nch1=9, Nch2=13)
    gi = GISettings(corrections=GICorrectionStack(refraction=True), incident_angle_deg=0.3,
                    integrator_wavelength_m=1e-10)
    with pytest.raises(NotImplementedError, match="refraction"):
        rsm_correction_weight(header, None, gi=gi, wavelength_m=1e-10)


# ---- M2: angles from RSM's own geometry --------------------------------------------------------------------------------

def _rotation(direction: str, degrees: float) -> np.ndarray:
    """The right-handed turn by ``degrees`` about a circle's direction (xrayutilities' 'x+', 'z-', ...), written here
    independently of the product's geometry."""
    axis = "xyz".index(direction[0])
    angle = np.radians(degrees if direction[1] == "+" else -degrees)
    c, s = np.cos(angle), np.sin(angle)
    i, j = ((1, 2), (2, 0), (0, 1))[axis]
    matrix = np.eye(3)
    matrix[i, i] = matrix[j, j] = c
    matrix[i, j], matrix[j, i] = -s, s
    return matrix


def _oracle_normal(sample_circles, angles, offsets) -> np.ndarray:
    """The surface normal (sample z) after the four sample circles turn (outermost mu first), each angle minus its
    zero offset: R_mu R_eta R_chi R_phi (0, 0, 1)."""
    normal = np.array((0.0, 0.0, 1.0))
    for direction, angle, offset in reversed(tuple(zip(sample_circles, angles, offsets))):
        normal = _rotation(direction, angle - offset) @ normal
    return normal


def _angles_apart(a, b):
    """The angle between directions, atan2(|a x b|, a.b): accurate near zero, where arccos of a rounded dot product
    cannot resolve less than about 1.5e-8 rad."""
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))


def _partner_mapper(root: Path, asset, *, mirror_record=False):
    """RSM's mapper for a calibration pair (a version-3 transfer: offsets, a tilted mount, a turned camera), as the
    operation lowers it, and the receipt Stitch's xrayutilities provider reads; with ``mirror_record`` 17-2's whole
    record (mu, chi and nu reversed: psic's mirror image) on row B's mirrored partner instead."""
    from xrd_tools.analysis.rsm_geometry_asset import (
        capture_rsm_calibration_geometry, lower_rsm_effective_geometry, rsm_effective_pixel_q_map,
    )
    if mirror_record:
        from tests.core.test_rsm_calibration_geometry import _mirror_partner
        locator = _mirror_partner(root, asset, ("mu", "chi", "nu"))
    else:
        from tests.core.test_rsm_calibration_geometry import _v3_partner
        locator = _v3_partner(root, asset, 1, False)[0].name
    receipt = capture_rsm_calibration_geometry(locator, project_root=root)
    effective = lower_rsm_effective_geometry(receipt)
    return rsm_effective_pixel_q_map(effective), effective, receipt


def test_m2_the_normal_is_the_instrument_record_s_circles_turning_the_surface_with_their_zero_offsets(tmp_path,
                                                                                                    v3_asset):
    """F: each frame's normal is sample z turned by the mapper's own sample circles (the instrument record's
    directions, 17-2's reversed mu and chi included), each reading minus its zero offset, in xrayutilities' lab basis;
    standard psic's equals Stitch's ``psic_normal``. Dropping the offsets moves it."""
    from dataclasses import replace

    from xrd_tools.analysis.rsm_gi import rsm_gi_normals
    from xrd_tools.integrate.stitch_gi import psic_normal
    mapper, effective, _receipt = _partner_mapper(tmp_path, v3_asset)
    poses = np.array([(0.0, 0.3, 90.0, -1.7), (-1.2, 2.4, 87.0, 3.3), (0.8, 11.0, 93.5, -40.0)])
    sample = tuple(poses[:, index] for index in range(4))
    standard = rsm_gi_normals(mapper, sample)
    for pose, normal in zip(poses, standard):
        np.testing.assert_allclose(normal, psic_normal(*pose), rtol=0, atol=1e-12)
    offsets = (0.7, -1.3, 2.1, 5.0, *mapper.angle_offsets[4:])
    seventeen = replace(mapper, diff_config=replace(mapper.diff_config, sample_circles=("x-", "z-", "y-", "z-")),
                        angle_offsets=offsets)
    turned = rsm_gi_normals(seventeen, sample)
    for pose, normal in zip(poses, turned):
        np.testing.assert_allclose(normal, _oracle_normal(("x-", "z-", "y-", "z-"), pose, offsets[:4]),
                                   rtol=0, atol=1e-12)
        assert float(np.linalg.norm(normal - _oracle_normal(("x-", "z-", "y-", "z-"), pose, (0, 0, 0, 0)))) > 1e-3
    assert effective.mirror is False


def test_m2_rsm_rays_are_stitch_s_xrayutilities_rays_on_the_same_pair(tmp_path, v3_asset):
    """F: RSM's pixel rays (each pixel's scattered direction, the circles as they turn, the mount, offsets and turned
    camera applied) are Stitch's xrayutilities lab rays on the same calibration pair within 1e-9 rad, per physical
    pixel, at a del-only and a del-and-nu pose; a one-sided mirror (z -> -z of the rays alone) is far off; sample
    zeros leave them where they are."""
    from dataclasses import replace

    from xrd_tools.analysis.rsm_gi import rsm_gi_rays
    from xrd_tools.core.geometry.diffractometer import ImageOrientation
    from xrd_tools.core.geometry.xu_runtime import xu_runtime_session
    from xrd_tools.integrate.xu_stitch import XuPowderQProvider, resolve_xu_stitch_effective_geometry
    mapper, _effective, receipt = _partner_mapper(tmp_path, v3_asset)
    acquisition = receipt.calibration.projection.value["acquisition"]
    recorded = acquisition["source_energy_eV"]
    orientation = ImageOrientation(rotation=90)
    worst = 0.0
    with xu_runtime_session() as session:
        geometry = resolve_xu_stitch_effective_geometry(receipt.calibration, session)
        stitch = XuPowderQProvider(geometry, acquisition)
        wavelength_A = acquisition["xu_mapping_wavelength_A"]  # the wavelength the lease's q was mapped at
        for delta, nu in ((30.0, 0.0), (12.0, 4.0)):
            with stitch.frame(nu=nu, del_=delta) as lease:
                reference = np.array(lease.scattered_rays(wavelength_A, (0.0, 1.0, 0.0)))
            rays = rsm_gi_rays(mapper, (np.array([nu]), np.array([delta])), recorded, runtime_session=session)[0]
            turned = np.stack([orientation.apply(rays[..., axis]) for axis in range(3)], axis=-1)
            assert turned.shape == reference.shape
            worst = max(worst, float(_angles_apart(turned, reference).max()))
            assert float(_angles_apart(turned * np.array((1.0, 1.0, -1.0)), reference).max()) > 1e-3
            # sample-circle zeros turn the sample frame, not the lab: the rays keep their directions
            zeroed = replace(mapper, angle_offsets=(0.7, -1.3, 2.1, 5.0, *mapper.angle_offsets[4:]))
            moved = rsm_gi_rays(zeroed, (np.array([nu]), np.array([delta])), recorded, runtime_session=session)[0]
            assert float(_angles_apart(moved, rays).max()) < 1e-12
    assert worst < 1e-9, worst


def test_m2_17_2_s_mirror_is_physical_in_both_operands_and_changes_a_near_horizon_pair(tmp_path, v3_asset):
    """F: on 17-2's whole record (psic's mirror image), RSM's rays are the circles' physical rays (Stitch's
    xrayutilities rays on that partner) and its normal the record's circles turning sample z; the HKL mirror enters
    neither. A near-horizon pair keeps its admission under the product's frame and changes it when only one operand
    is mirrored."""
    from xrd_tools.analysis.rsm_gi import rsm_gi_normals, rsm_gi_rays
    from xrd_tools.core.geometry.camera import DetectorCamera, stitch_orientation
    from xrd_tools.core.geometry.xu_runtime import xu_runtime_session
    from xrd_tools.corrections.grazing import exit_angles_from_rays
    from xrd_tools.integrate.xu_stitch import XuPowderQProvider, resolve_xu_stitch_effective_geometry
    mapper, effective, receipt = _partner_mapper(tmp_path, v3_asset, mirror_record=True)
    assert effective.mirror is True and mapper.mirror is True
    circles = effective.diffractometer_projection.sample_circles
    assert circles == ("x-", "z-", "y-", "z-")
    pose = (-1.2, 0.35, 88.0, 3.3)  # mu, eta, chi, phi: reversed circles away from zero, a residual phi
    normal = rsm_gi_normals(mapper, tuple(np.array([value]) for value in pose))[0]
    np.testing.assert_allclose(normal, _oracle_normal(circles, pose, mapper.angle_offsets[:4]), rtol=0, atol=1e-12)
    acquisition = receipt.calibration.projection.value["acquisition"]
    recorded = acquisition.get("source_energy_eV", acquisition["energy_eV"])
    orientation = stitch_orientation(DetectorCamera("z+", "x-"))
    delta, nu = 0.35, 1.5  # del at about eta: the horizon crosses the detector
    with xu_runtime_session() as session:
        stitch = XuPowderQProvider(resolve_xu_stitch_effective_geometry(receipt.calibration, session), acquisition)
        wavelength_A = acquisition["xu_mapping_wavelength_A"]  # the wavelength the lease's q was mapped at
        with stitch.frame(nu=nu, del_=delta) as lease:
            reference = np.array(lease.scattered_rays(wavelength_A, (0.0, 1.0, 0.0)))
        rays = rsm_gi_rays(mapper, (np.array([nu]), np.array([delta])), recorded, runtime_session=session)[0]
    turned = np.stack([orientation.apply(rays[..., axis]) for axis in range(3)], axis=-1)
    assert float(_angles_apart(turned, reference).max()) < 1e-9
    exit_angles = exit_angles_from_rays(reference, normal)
    near = np.abs(exit_angles) < np.radians(2.0)
    assert near.any() and (exit_angles[near] > 0).any() and (exit_angles[near] < 0).any(), "no near-horizon pair"
    product = exit_angles_from_rays(turned, normal) > 0
    assert np.array_equal(product, exit_angles > 0)
    one_sided = exit_angles_from_rays(turned * np.array((1.0, 1.0, -1.0)), normal) > 0
    assert not np.array_equal(one_sided[near], (exit_angles > 0)[near])


def test_m2_a_geometry_without_psic_s_surface_frame_has_no_normal_and_refuses_by_name(tmp_path, v3_asset):
    """F: GI needs psic's SURFACE frame (beam along y, the surface reference sample z), as Stitch's xrayutilities GI
    does; any other surface reference or beam names the missing normal."""
    from dataclasses import replace

    from xrd_tools.analysis.rsm_gi import rsm_gi_normals
    from xrd_tools.analysis.rsm_operation import RSMOperationRefused
    mapper, _effective, _receipt = _partner_mapper(tmp_path, v3_asset)
    sample = tuple(np.zeros(1) for _ in range(4))
    for changes in ({"hxrd_q": (1.0, 0.0, 0.0)}, {"r_i": (1.0, 0.0, 0.0)}):
        bad = replace(mapper, diff_config=replace(mapper.diff_config, **changes))
        with pytest.raises(RSMOperationRefused) as refused:
            rsm_gi_normals(bad, sample)
        assert refused.value.code == "RSM_GI_SURFACE_NORMAL_UNDEFINED"
