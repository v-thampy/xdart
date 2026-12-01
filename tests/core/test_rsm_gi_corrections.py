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


def _acquisition_spec():
    """The HfO2-on-Si spec typed at the acquisition energy: each frame binds it at its own (as stage 6's rows)."""
    from dataclasses import replace

    from xrd_tools.corrections.optics import OpticalMaterial
    return replace(_spec(), film=OpticalMaterial(delta=CXRO_HFO2[0], beta=CXRO_HFO2[1], energy_policy="acquisition"),
                   substrate=OpticalMaterial(delta=CXRO_SI[0], beta=CXRO_SI[1], energy_policy="acquisition"))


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
def test_m1_the_corrections_reach_the_plan_identity_and_provenance_and_lift_the_intensity_hold(rsm_grazing_project):
    """F: a corrected RSM's plan identity carries the spec's digest, its provenance the spec and digest beside its
    other corrections; the "gi-intensity-corrections" hold is lifted and "gi-q-coordinate-correction" stays (M4). An
    inactive spec is no correction: the uncorrected plan."""
    from xrd_tools.analysis.rsm_operation import RSMFrameCorrections
    from xrd_tools.corrections.grazing import GICorrections
    spec = _acquisition_spec()
    plain = _grazing_request(rsm_grazing_project, "m1c-plain", RSMFrameCorrections(solid_angle=True))
    corrected = _grazing_request(rsm_grazing_project, "m1c-on",
                                 RSMFrameCorrections(solid_angle=True, gi_corrections=spec))
    inactive = _grazing_request(rsm_grazing_project, "m1c-inactive",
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


@pytest.mark.slow
def test_m1_a_corrected_rsm_replays_to_a_fresh_volume_with_the_applied_state(rsm_grazing_project):
    import json

    from xrd_tools.analysis.module_transaction import ModuleDisposition
    from xrd_tools.analysis.rsm_operation import RSMFrameCorrections, run_rsm_operation_v2
    from xrd_tools.analysis.rsm_values import prepare_rsm_tool_v2
    from xrd_tools.io.analysis_artifact import read_analysis_artifact
    from xrd_tools.notebooks.operation_replay import capture_rsm_forms, run_operation_replay

    project = rsm_grazing_project
    spec = _acquisition_spec()
    form = _grazing_form(project, "replay", RSMFrameCorrections(solid_angle=True, gi_corrections=spec))
    original = run_rsm_operation_v2(prepare_rsm_tool_v2(form).request)
    assert original.terminal.disposition is ModuleDisposition.COMMITTED, original.terminal
    output_root = project / "replayed"
    configuration = json.loads(json.dumps(capture_rsm_forms((form,))))
    replayed, = run_operation_replay("rsm", configuration, data_root=project, output_root=output_root)
    assert replayed.terminal.disposition is ModuleDisposition.COMMITTED, replayed.terminal
    assert Path(replayed.request.module.output.target).is_relative_to(output_root)
    first, second = (read_analysis_artifact(run.request.module.output.target) for run in (original, replayed))
    assert first.inspection.axes == second.inspection.axes
    np.testing.assert_array_equal(first.intensity, second.intensity)
    applied = []
    for artifact in (first, second):
        record = json.loads(artifact.provenance_json)["plan"]["frame_corrections"]
        assert record["gi_corrections_digest"] == spec.digest()
        applied.append(record["gi_applied"]["volume"]["state"])
    assert applied[0] == applied[1]
    assert applied[0]["spec_digest"] == spec.digest()
    assert {key: applied[0][key] for key in ("footprint", "fresnel", "absorption", "horizon",
                                            "refraction", "coordinates")} == {
        "footprint": "applied", "fresnel": "applied", "absorption": "applied", "horizon": "applied",
        "refraction": "disabled", "coordinates": "measured"}


@pytest.mark.slow
@pytest.mark.parametrize("material_kind,reason", [("typed", "typed delta and beta"), ("formula", "formula")])
def test_m1_preview_refuses_invalid_optics_at_the_mapped_scan_energy(rsm_grazing_project, material_kind, reason):
    from xrd_tools.analysis.rsm_operation import RSMFrameCorrections
    from xrd_tools.analysis.rsm_values import RSMToolPreflightRefused
    from xrd_tools.corrections.optics import OpticalMaterial

    if material_kind == "typed":
        film = OpticalMaterial(delta=CXRO_HFO2[0], beta=CXRO_HFO2[1], reference_energy_eV=10000.0)
    else:
        film = OpticalMaterial(formula="NotAnElement", density_g_cm3=9.68)
    corrections = RSMFrameCorrections(gi_corrections=_spec(film=film, substrate=None))
    with pytest.raises(RSMToolPreflightRefused) as refused:
        _grazing_request(rsm_grazing_project, "bad-optics", corrections)
    assert refused.value.code == "RSM_GI_OPTICS_INVALID"
    assert reason in str(refused.value).lower()
    assert not (rsm_grazing_project / "rsm-gi-bad-optics.nexus").exists()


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


# ---- M3: f.G in the gridder weight ---------------------------------------------------------------------------------

def _gi_state(tmp_path, asset, spec):
    """RSM's run state for a GI-corrected plan with a solid angle and a flat (no polarization: the poses alone make
    the weights per frame), on the version-3 pair's detector; nonconstant flat and solid angle."""
    from xrd_tools.analysis.rsm_operation import RSMBoundCorrections, RSMFrameCorrections, _RSMCorrectionState
    mapper, _effective, receipt = _partner_mapper(tmp_path, asset)
    shape = (int(mapper.header.Nch1), int(mapper.header.Nch2))
    generator = np.random.default_rng(7)
    flat = 0.8 + 0.4 * generator.random(shape)
    solid = 0.9 + 0.1 * generator.random(shape)
    corrections = RSMFrameCorrections(solid_angle=True, gi_corrections=spec)
    state = _RSMCorrectionState(RSMBoundCorrections(corrections, None, None, object()), None, None, flat, solid, None)
    return mapper, receipt, state, solid, flat


#: mu, eta, chi, phi, nu, del: two distinct sample poses whose horizon crosses the detector, the first repeated
GI_POSES = ((0.0, 0.30, 90.0, -1.7, 0.6, 0.25), (0.4, 0.55, 89.0, 2.0, 0.3, 0.50), (0.0, 0.30, 90.0, -1.7, 0.6, 0.25))


def test_m3_each_frame_s_weight_is_its_weight_times_its_own_f_g_with_the_horizon_left_out(tmp_path, v3_asset):
    """F: a GI-corrected chunk's weights are one array per frame: each pixel's existing weight (solid angle x flat)
    times its frame's f.G from an independent surface normal and Stitch's xrayutilities rays at the same physical
    pixel (Int's law at matched rays, 1e-12); pixels at or below the horizon are NaN (the gridder leaves them out of
    signal and norm); a repeated pose is computed once."""
    from xrd_tools.analysis.rsm_operation import _rsm_chunk_weights
    from xrd_tools.core.geometry.diffractometer import ImageOrientation
    from xrd_tools.core.geometry.xu_runtime import xu_runtime_session
    from xrd_tools.corrections.grazing import gi_frame_terms_from_rays
    from xrd_tools.integrate.xu_stitch import XuPowderQProvider, resolve_xu_stitch_effective_geometry
    spec = _acquisition_spec()
    mapper, receipt, state, solid, flat = _gi_state(tmp_path, v3_asset, spec)
    acquisition = receipt.calibration.projection.value["acquisition"]
    recorded = acquisition["source_energy_eV"]
    calibrated = float(mapper.mapped_energy(recorded))
    orientation = ImageOrientation(rotation=90)
    angles = tuple(np.array([pose[index] for pose in GI_POSES]) for index in range(6))
    with xu_runtime_session() as session:
        weights = _rsm_chunk_weights(state, mapper, session, angles, recorded, None)
        stitch = XuPowderQProvider(resolve_xu_stitch_effective_geometry(receipt.calibration, session), acquisition)
        expected = []
        for pose in GI_POSES:
            with stitch.frame(nu=pose[4], del_=pose[5]) as lease:
                rays = np.array(lease.scattered_rays(acquisition["xu_mapping_wavelength_A"], (0.0, 1.0, 0.0)))
            normal = _oracle_normal(("x+", "z-", "y+", "z-"), pose[:4], (0.0, 0.0, 0.0, 0.0))
            terms = gi_frame_terms_from_rays(spec.bound(calibrated), rays, normal, np.array((0.0, 1.0, 0.0)),
                                             theta_deg=0.0,
                                             tilt_deg=0.0, energy_eV=calibrated, role="oracle")
            value = orientation.apply(solid * flat) * terms.footprint_factor * terms.optical
            value[terms.horizon] = np.nan
            expected.append(value)
    assert weights.shape == (3, *solid.shape) and not weights.flags.writeable
    for frame in range(3):
        np.testing.assert_allclose(orientation.apply(weights[frame]), expected[frame], rtol=1e-12, atol=0,
                                   equal_nan=True)
    assert np.isnan(weights[0]).any() and np.isfinite(weights[0]).any(), "the horizon must cross the detector"
    np.testing.assert_array_equal(weights[2], weights[0])
    assert not np.allclose(weights[1], weights[0], equal_nan=True)


def test_m3_a_shared_voxel_sums_each_frame_s_signal_over_its_divisor_and_its_weights_times_f_g(tmp_path, v3_asset):
    """F: two poses sharing one voxel, unequal divisors, nonconstant f.G and an excluded horizon pixel: the voxel's
    signal is the sum of each frame's image over its own divisor, its norm the sum of each pixel's weight times its
    frame's f.G, both over the pixels above the horizon, and the voxel is their ratio (RSM's own accumulator)."""
    from xrd_tools.analysis.rsm_operation import _rsm_chunk_weights
    from xrd_tools.core.geometry.xu_runtime import xu_runtime_session
    from xrd_tools.rsm.gridding import _feed_pair, _new_gridder, _pair_intensity
    mapper, receipt, state, solid, flat = _gi_state(tmp_path, v3_asset, _acquisition_spec())
    recorded = receipt.calibration.projection.value["acquisition"]["source_energy_eV"]
    angles = tuple(np.array([pose[index] for pose in GI_POSES[:2]]) for index in range(6))
    generator = np.random.default_rng(11)
    images = (100.0 + 50.0 * generator.random((2, *solid.shape))) / np.array((2.0, 5.0))[:, None, None]
    with xu_runtime_session() as session:
        weights = _rsm_chunk_weights(state, mapper, session, angles, recorded, None)
        qx, qy, qz = (np.asarray(value) for value in mapper.pixel_q(angles, recorded, UB=np.eye(3),
                                                                    runtime_session=session))
        bounds = tuple(value for axis in (qx, qy, qz) for value in (float(axis.min()) - 1.0, float(axis.max()) + 1.0))
        raw, norm = (_new_gridder((1, 1, 1), bounds, runtime_session=session) for _ in range(2))
        _feed_pair(raw, norm, qx, qy, qz, images, weights)
        kept = np.isfinite(weights)
        assert (~kept).any() and kept.any()
        signal, denominator = float(np.sum(images[kept])), float(np.sum(weights[kept]))
        assert float(np.asarray(raw.data).sum()) == pytest.approx(signal, rel=1e-12)
        assert float(np.asarray(norm.data).sum()) == pytest.approx(denominator, rel=1e-12)
        assert float(_pair_intensity(raw, norm).ravel()[0]) == pytest.approx(signal / denominator, rel=1e-12)
        unweighted = solid * flat
        assert denominator != pytest.approx(float(np.sum(np.broadcast_to(unweighted, weights.shape)[kept])), rel=1e-6)


def test_m3_the_gi_planes_are_charged_and_a_cap_between_one_and_two_frames_takes_one_frame_a_chunk():
    """F: the GI weights are one plane per frame (the pose changes them, polarization or not), charged through RSM's
    own chunk memory estimator; a cap above one frame's charge and below two frames' leaves one frame a chunk."""
    from xrd_tools.analysis.rsm_operation import RSMFrameCorrections, rsm_v2_auto_chunking, rsm_v2_chunk_bytes
    shape = cropped = (195, 487)
    plain = RSMFrameCorrections(solid_angle=True)
    corrected = RSMFrameCorrections(solid_angle=True, gi_corrections=_spec())
    charge = {(name, frames): rsm_v2_chunk_bytes(shape, cropped, frames, static_hot=False, corrections=value)
              for name, value in (("plain", plain), ("gi", corrected)) for frames in (1, 2)}
    plain_step, gi_step = charge["plain", 2] - charge["plain", 1], charge["gi", 2] - charge["gi", 1]
    assert gi_step >= plain_step + 8 * shape[0] * shape[1]  # one more weight plane a frame
    assert charge["gi", 1] > charge["plain", 1]  # the band's rays and terms
    frames, cap = rsm_v2_auto_chunking((4000, 4000), (4000, 4000), 8, static_hot=False, corrections=corrected)
    one = rsm_v2_chunk_bytes((4000, 4000), (4000, 4000), 1, static_hot=False, corrections=corrected)
    two = rsm_v2_chunk_bytes((4000, 4000), (4000, 4000), 2, static_hot=False, corrections=corrected)
    assert frames == 1 and one <= cap < two


def test_m3_preview_refuses_a_cap_below_the_linked_field_s_working_set(tmp_path):
    from dataclasses import replace

    from tests.core.test_rsm_operation_r2 import _form as synthetic_form, _write_member
    from xrd_tools.analysis.rsm_operation import RSMFrameCorrections
    from xrd_tools.analysis.rsm_values import RSMToolPreflightRefused, prepare_rsm_tool_v2

    # This detector has a small raw plane, but the linked HfO2/Si field needs far more than 32 MiB.
    member = _write_member(tmp_path, 1, energy_eV=12400.0)
    spec_path = Path(member.spec_path)
    spec_path.write_text(spec_path.read_text().replace("#P0 12400.0 11 20 30 40 50", "#P0 12400.0 0 90 0 0 12"))
    form = replace(synthetic_form(tmp_path, (member,)), max_chunk_bytes=32 * 1024**2,
                   corrections=RSMFrameCorrections(gi_corrections=_acquisition_spec()))
    with pytest.raises(RSMToolPreflightRefused) as refused:
        prepare_rsm_tool_v2(form)
    assert refused.value.code == "Q_MEMORY_LIMIT_EXCEEDED"
    assert "one frame needs" in str(refused.value) and "Max chunk MiB is 32" in str(refused.value)


def test_m3_changing_polarization_does_not_hold_two_weight_stacks(tmp_path, v3_asset):
    from dataclasses import replace
    import tracemalloc

    from xrd_tools.analysis.rsm_gi import rsm_gi_normals
    from xrd_tools.analysis.rsm_operation import _rsm_chunk_weights, _rsm_v2_correction_charge
    from xrd_tools.core.geometry.xu_runtime import xu_runtime_session
    from xrd_tools.corrections.frame_preparation import polarization_axes
    from xrd_tools.corrections.grazing import Footprint, GICorrections

    spec = GICorrections(footprint=Footprint("unbounded"))
    mapper, receipt, state, solid, _flat = _gi_state(tmp_path, v3_asset, spec)
    corrections = replace(state.bound.corrections, polarization_factor=0.99)
    axes = polarization_axes(mapper.diff_config.r_i, mapper.diff_config.detector_circles[0])
    state = replace(state, bound=replace(state.bound, corrections=corrections), axes=axes)
    plain = replace(state, bound=replace(state.bound, corrections=replace(corrections, gi_corrections=None)))
    energy = receipt.calibration.projection.value["acquisition"]["source_energy_eV"]
    poses = GI_POSES[:2] * 16  # distinct detector poses produce a full polarization stack
    angles = tuple(np.array([pose[index] for pose in poses]) for index in range(6))
    charge = _rsm_v2_correction_charge(corrections, False, True, solid.shape, solid.shape, len(poses))
    with xu_runtime_session() as session:
        expected = _rsm_chunk_weights(plain, mapper, session, angles, energy, None)
        tracemalloc.start()
        try:
            weights = _rsm_chunk_weights(state, mapper, session, angles, energy, None)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peak <= charge, (peak, charge)
    assert weights.shape == expected.shape == (len(poses), *solid.shape)
    assert not weights.flags.writeable
    incidences = np.arcsin(-(rsm_gi_normals(mapper, angles[:4]) @ np.asarray(mapper.diff_config.r_i)))
    factors = np.asarray([spec.footprint.factor(incidence) for incidence in incidences])
    np.testing.assert_array_equal(weights, expected * factors[:, None, None])


@pytest.mark.slow
def test_m3_a_frame_whose_incidence_the_factors_do_not_hold_refuses_at_preview(rsm_r2_project, monkeypatch):
    """F: scan 43 is a bulk alignment scan (mu -6.88, chi 200.29): its sample circles put the beam under the surface
    (physical incidence about -6.9 degrees), so a GI-corrected request refuses by name at Preview, from the frames'
    own circles, before any decode or output target (the shared law's incidence check)."""
    from xrd_tools.analysis import rsm_operation
    from xrd_tools.analysis.rsm_operation import RSMFrameCorrections
    from xrd_tools.analysis.rsm_values import RSMToolPreflightRefused

    def no_decode(*_args, **_kwargs):
        raise AssertionError("a refused request decoded a frame")
    monkeypatch.setattr(rsm_operation, "_load_rsm_v2_raw_chunk", no_decode)
    with pytest.raises(RSMToolPreflightRefused) as refused:
        _request(rsm_r2_project, "m3-incidence", RSMFrameCorrections(gi_corrections=_acquisition_spec()))
    assert refused.value.code == "RSM_GI_INCIDENCE_INVALID"
    assert "frame 1" in str(refused.value) and "-6.8" in str(refused.value)
    assert not (Path(rsm_r2_project) / "rsm-gi-m3-incidence.nexus").exists()


GRAZING_SCAN = 4343


def _grazing_project(tmp_path: Path, source: Path) -> Path:
    """A project of its own holding scan 43 copied as scan 4343, its sample level and grazing (chi 90, mu 0, phi 0;
    eta 0.34 to 0.44 degrees, scan 43's eta less 42), its frames and the rest of its pose scan 43's."""
    import shutil

    from xrd_tools.analysis.rsm_geometry_asset import install_canonical_rsm_geometry_asset
    project = tmp_path / "grazing-project"
    (project / "images").mkdir(parents=True)
    text = (source / "STO_align").read_text()
    assert f"#S {GRAZING_SCAN} " not in text
    start = text.index("#S 43 ")
    stop = text.find("\n#S ", start)
    block = text[start:stop + 1] if stop != -1 else text[start:]
    lines = []
    for line in block.splitlines(keepends=True):
        if line.startswith("#S 43 "):
            line = line.replace("#S 43 ", f"#S {GRAZING_SCAN} ", 1)
        elif line.startswith("#P0 "):  # #O0 del eta chi phi nu mu hx hy
            values = line.split()[1:]
            values[2], values[3], values[5] = "90", "0", "0"
            line = "#P0 " + " ".join(values) + "\n"
        elif line[:1].isdigit():
            first, rest = line.split(" ", 1)
            line = f"{float(first) - 42.0:.6f} {rest}"
        lines.append(line)
    (project / "STO_align").write_text(text + ("" if text.endswith("\n") else "\n") + "".join(lines))
    for path in sorted((source / "images").glob("b_thampy_STO_align_scan43_*")):
        shutil.copy2(path, project / "images" / path.name.replace("_scan43_", f"_scan{GRAZING_SCAN}_"))
    install_canonical_rsm_geometry_asset(project_root=project)
    return project


@pytest.fixture(scope="module")
def rsm_grazing_project(rsm_r2_project, tmp_path_factory):
    return _grazing_project(tmp_path_factory.mktemp("rsm-gi"), Path(rsm_r2_project))


def _grazing_form(project, name, corrections, **changes):
    from dataclasses import replace

    base = _form(project, (43,), 40)
    member = replace(base.members[0], scan=f"{GRAZING_SCAN}.1", image_stem=f"b_thampy_STO_align_scan{GRAZING_SCAN}_")
    return replace(base, members=(member,), corrections=corrections, output_path=project / f"rsm-gi-{name}.nexus",
                   **changes)


def _grazing_request(project, name, corrections, **changes):
    from xrd_tools.analysis.rsm_values import prepare_rsm_tool_v2
    return prepare_rsm_tool_v2(_grazing_form(project, name, corrections, **changes)).request


@pytest.mark.slow
def test_m1_m3_a_corrected_grazing_run_commits_with_the_gi_weights_and_records_the_spec(rsm_grazing_project,
                                                                                       monkeypatch):
    """F: a real GI-corrected RSM run on a grazing scan (scan 43's frames with a level sample at 0.34-0.44 degrees)
    takes each frame's GI weight through the gridder, commits, records the spec and digest without the intensity
    hold, and its volume differs from the uncorrected run's over the voxels both fill."""
    from xrd_tools.analysis import rsm_operation
    from xrd_tools.analysis.module_transaction import ModuleDisposition
    from xrd_tools.analysis.rsm_operation import RSMFrameCorrections, run_rsm_operation_v2
    project = rsm_grazing_project
    calls = []
    original = rsm_operation._rsm_gi_chunk_weights

    def counted(*args, **kwargs):
        calls.append(len(np.asarray(args[3][0])))
        return original(*args, **kwargs)
    monkeypatch.setattr(rsm_operation, "_rsm_gi_chunk_weights", counted)
    spec = _acquisition_spec()
    requests = {name: _grazing_request(project, f"run-{name}", corrections) for name, corrections in (
        ("plain", RSMFrameCorrections(solid_angle=True)),
        ("gi", RSMFrameCorrections(solid_angle=True, gi_corrections=spec)))}
    payloads = {}
    for name, request in requests.items():
        result = run_rsm_operation_v2(request)
        assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
        payloads[name] = result.payload
    assert sum(calls) == 61, calls  # every frame took its GI weight
    record = requests["gi"].provenance["plan"]["frame_corrections"]
    assert record["gi_corrections_digest"] == spec.effective().digest()
    assert "gi-intensity-corrections" not in requests["gi"].provenance["holds"]
    before, after = payloads["plain"].intensity, payloads["gi"].intensity
    both = np.isfinite(before) & np.isfinite(after)
    assert both.any() and not np.allclose(after[both], before[both], rtol=1e-6)
