"""RSM-FOURC-1230, headless rows frozen before the writer (HANDOFF-RSM-FOURC-1230.md).

His picks (2026-12-04): fourc is RSM's own preset (C1, C2); the Mask File is the ROI, and the crop to its unmasked
pixels and the automatic range taken from unmasked pixels only are one shared xrd_tools piece Stitch can mount later
(S1-S3, C3-C5, C7); a map made before this rule stays current on Append, judged against the old rule (C8, "Keep them;
Append skips"). Literals marked "parent" were measured on da0efc715 (probe/capture_c3c4_test.py and
probe/crop_emulation_test.py in the task folder) and pasted verbatim.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tests.core.test_rsm_calibration_geometry import ENERGY, _canonical_partner, _write_partner
from tests.core.test_rsm_operation_r2_real_data import _form, rsm_r2_project  # noqa: F401 (the fixture)
from xrd_tools.analysis import rsm_operation, rsm_values
from xrd_tools.analysis.rsm_geometry_asset import (
    RSMGeometryAssetRefused, bind_rsm_member_geometry, capture_rsm_calibration_geometry, lower_rsm_effective_geometry,
    rsm_calibration_geometry_input, rsm_effective_pixel_q_map,
)
from xrd_tools.analysis.rsm_operation import (
    RSMFrameCorrections, RSMImageConditioning, RSMOperationRefused, run_rsm_operation_v2,
)
from xrd_tools.analysis.rsm_values import (
    RSMFrameSelector, RSMScanMemberForm, RSMToolFormV2, RSMToolPreflightRefused, prepare_rsm_tool_v2,
    rsm_preflight_summary_lines,
)
from xrd_tools.io.analysis_artifact import AnalysisArtifactOverwrite
from xrd_tools.analysis.module_transaction import MetadataColumnSelector, ModuleDisposition
from xrd_tools.session.instrument import InstrumentGeometry

FOURC_ROLES = ("th", "chi", "phi", "tth")
SHAPE = (195, 487)  # scan 43's Pilatus 100K; the map reads rows 0..193 and columns 0..485, roi (0, -1, 0, -1)
RECT = (40, 150, 100, 400)
LEGACY_RULE = "exact-all-selected-pixel-q-bounds-v2"  # the parent's q_bounds_policy, verbatim
CURRENT_RULE = "exact-unmasked-pixel-q-bounds-v3"
# parent: Auto over every pixel of (0, -1, 0, -1), with or without a Mask File
WHOLE = ((0.9991454998430791, 1.0507535379970891), (0.8498770429375965, 1.0673826805071531),
         (2.8230899655686454, 3.18407314269762))
# parent: resolve_exact_rsm_q_bounds over roi RECT (the same values as the full roi's pixels inside it)
C4_RECT_BOUNDS = ((1.0113150494593932, 1.0443733145494747), (0.8950794806500023, 1.0228772188871655),
                  (2.887995733023999, 3.1094531266445284))
# parent: the RECT-masked map on the typed range C4_RECT_BOUNDS, uncropped; the parent forced to crop gives the same
C4_TYPED_RESULT = "cb3dee9b3081b2b2927472589df3b0e0089b99533149a413a855c7116b307065"
# parent: the interior-masked map (25 pixels at rows 100..104, columns 200..204), Auto
C3_RESULT = "cc759aa3906c4b23f947abacd94e4e659a5044b4bf14643fc26b553760e075b2"
C3_HOLDS = ['gi-q-coordinate-correction', 'gi-intensity-corrections',
            'incidence-angle-convention-beyond-accepted-non-gi',
            'live-partial-volume-directory-live-and-tiled-streaming',
            'volume-rendering-isosurfaces-vtk-ui-and-gpu-opencl',
            'non-psic-custom-fourc-two-circle-and-sixc-geometry-assets', 'non-identity-raw-image-orientation',
            'tiled-and-processed-xdart-scan-members', 'heterogeneous-detector-geometry-or-roi',
            'windows-smb-unc-linux-and-intel-macos-validation',
            'broad-test-battery-launcher-replacement-canonical-merge-push-tag-and-release']
# parent: the exact extent of every pixel but rows 0..19 x columns 0..39, from the full roi's q values
C7_TOPLEFT_EXTENT = ((1.0006618137043954, 1.0507535379970891), (0.8498770429375965, 1.0602127849450003),
                     (2.8230899655686454, 3.18407314269762))
# --- S: the shared piece (xrd_tools.corrections.unmasked), mountable by Stitch unchanged ---------------------------

def _box_mask(shape, rows, columns):
    mask = np.ones(shape, dtype=bool)
    mask[rows[0]:rows[1], columns[0]:columns[1]] = False
    return mask


def test_s1_the_unmasked_box_is_the_smallest_slice_box_inside_the_region_read():
    from xrd_tools.corrections.unmasked import unmasked_box  # parent: no such module
    region = (0, -1, 0, -1)  # RSM's: the last row and column are never read
    assert unmasked_box(np.zeros((6, 8), dtype=bool), region) == region  # the same spelling when nothing is cut
    assert unmasked_box(_box_mask((6, 8), (2, 5), (1, 7)), region) == (2, 5, 1, 7)
    assert unmasked_box(_box_mask((6, 8), (1, 6), (0, 8)), region) == (1, 5, 0, 7)  # clipped to the region read
    holes = np.zeros((6, 8), dtype=bool)
    holes[2:4, 3:5] = True  # interior holes leave the box whole
    assert unmasked_box(holes, region) == region
    assert unmasked_box(_box_mask((6, 8), (2, 5), (1, 7)), (0, 6, 0, 8)) == (2, 5, 1, 7)
    for mask in (np.ones((6, 8), dtype=bool), _box_mask((6, 8), (5, 6), (0, 8))):  # nothing unmasked that is read
        with pytest.raises(ValueError, match="every pixel"):
            unmasked_box(mask, region)
    for bad in (np.zeros((6, 8), dtype=np.uint8), np.zeros(8, dtype=bool)):
        with pytest.raises((TypeError, ValueError)):
            unmasked_box(bad, region)


def test_s2_the_unmasked_pixels_of_a_box():
    from xrd_tools.corrections.unmasked import unmasked_pixels  # parent: no such module
    mask = _box_mask((6, 8), (2, 5), (1, 7))
    mask[3, 4] = True
    keep = unmasked_pixels(mask, (2, 5, 1, 7))
    expected = np.ones((3, 6), dtype=bool)
    expected[1, 3] = False
    np.testing.assert_array_equal(keep, expected)
    assert keep.dtype == np.dtype(bool) and not keep.flags.writeable
    assert unmasked_pixels(_box_mask((6, 8), (2, 5), (1, 7)), (2, 5, 1, 7)) is None  # every pixel kept


def test_s3_the_extent_of_the_unmasked_pixels():
    from xrd_tools.corrections.unmasked import unmasked_extent  # parent: no such module
    values = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)  # frames x rows x columns
    keep = np.ones((3, 4), dtype=bool)
    keep[0, 0] = keep[2, 3] = False
    assert unmasked_extent(values, keep) == (1.0, 22.0)
    assert unmasked_extent(values, None) == (0.0, 23.0)
    with pytest.raises(ValueError):
        unmasked_extent(values, np.zeros((3, 4), dtype=bool))


# --- C1, C2: fourc captures, lowers and binds; everything else keeps its refusal ------------------------------

def _record(partner: Path, record: dict) -> None:
    """The instrument record Calibrate saves in the partner's provenance (as test_rsm_calibration_geometry's)."""
    sidecar = partner.with_suffix(".json.provenance.json")
    provenance = json.loads(sidecar.read_bytes()) if sidecar.is_file() else {}
    provenance["instrument_geometry"] = record
    sidecar.write_text(json.dumps(provenance), encoding="utf-8")


def _fourc_partner(root: Path, *, plane="vertical", moving=None, arm="tth", name="cal", offsets=None, **record):
    moving = moving or ("del" if plane == "vertical" else "nu")
    if offsets is None:
        offsets = (1.7, 0.0) if moving == "del" else (0.0, -0.8)
    partner = _write_partner(root, rotation=0, cch=(4.0, 6.0), name=name, offsets=offsets,
                             motors={role: arm if role == moving else None for role in ("del", "nu")})
    _record(partner, InstrumentGeometry("fourc", plane=plane, **record).to_record())
    return partner


def _capture_partner(path, *, refinement=True):
    return capture_rsm_calibration_geometry(path.name, project_root=path.parent, refinement=refinement)


def _test_angles(*values):
    return tuple(np.array([value], dtype=np.float64) for value in values)


def test_c1_a_fourc_record_with_a_single_arm_captures_lowers_and_binds(tmp_path):
    partner = _fourc_partner(tmp_path)
    receipt = capture_rsm_calibration_geometry(partner.name, project_root=tmp_path)  # parent: refuses fourc
    assert receipt.motor_aliases == tuple((role, role) for role in FOURC_ROLES)
    effective = lower_rsm_effective_geometry(receipt)
    projection = effective.diffractometer_projection
    assert effective.motor_roles == FOURC_ROLES
    assert effective.scattering_plane == "vertical"
    assert effective.angle_offsets == (0, 0, 0, 1.7)
    assert projection.sample_circles == ("z-", "y+", "z-") and projection.detector_circles == ("z-",)
    assert effective.circle_directions == "the calibration's instrument record: fourc, every circle as fourc's standard"
    psic = lower_rsm_effective_geometry(capture_rsm_calibration_geometry(
        _write_partner(tmp_path, rotation=0, cch=(4.0, 6.0), name="psic").name, project_root=tmp_path))
    assert psic.motor_roles == ("mu", "eta", "chi", "phi", "nu", "del")
    assert psic.scattering_plane is None
    assert projection.camera == psic.diffractometer_projection.camera  # the raw camera mapped as psic's
    assert projection.r_i == psic.diffractometer_projection.r_i
    assert effective.detector_header.Nch1 == psic.detector_header.Nch1
    assert effective.detector_header.Nch2 == psic.detector_header.Nch2
    assert effective.roi == psic.roi == (0, -1, 0, -1)
    assert effective.fingerprint != psic.fingerprint
    binding = bind_rsm_member_geometry(effective, member_ordinal=0, motor_selectors=tuple(
        (role, MetadataColumnSelector(role)) for role in FOURC_ROLES))
    assert tuple(role for role, _selector in binding.motor_selectors) == FOURC_ROLES
    with pytest.raises(ValueError):  # psic's six roles do not bind a fourc map
        bind_rsm_member_geometry(effective, member_ordinal=0, motor_selectors=tuple(
            (role, MetadataColumnSelector(role)) for role in ("mu", "eta", "chi", "phi", "nu", "del")))


def test_c1_horizontal_fourc_rotates_the_psic_q_and_camera(tmp_path):
    partner = _fourc_partner(tmp_path, plane="horizontal", name="horizontal")
    receipt = _capture_partner(partner)  # parent: refuses fourc
    assert receipt.motor_aliases == tuple((role, role) for role in FOURC_ROLES)
    horizontal = lower_rsm_effective_geometry(receipt)
    vertical = lower_rsm_effective_geometry(_capture_partner(_fourc_partner(tmp_path)))
    psic = lower_rsm_effective_geometry(_capture_partner(_write_partner(
        tmp_path, rotation=0, cch=(4.0, 6.0), name="psic", offsets=(0.0, -0.8))))
    projection = horizontal.diffractometer_projection
    assert horizontal.scattering_plane == "horizontal"
    assert horizontal.angle_offsets == (0, 0, 0, -0.8)
    assert projection.sample_circles == ("z-", "y+", "z-")
    assert projection.detector_circles == ("z-",)
    turn = {"x+": "z-", "z-": "x-", "x-": "z+", "z+": "x+"}
    assert projection.camera == tuple(turn[axis] for axis in psic.diffractometer_projection.camera)
    assert horizontal.circle_directions == (
        "the calibration's instrument record: fourc, every circle as fourc's standard"
        "; horizontal plane, mapped as fourc turned 90° about the beam"
    )
    assert len({horizontal.fingerprint, vertical.fingerprint, psic.fingerprint}) == 3
    binding = bind_rsm_member_geometry(horizontal, member_ordinal=0, motor_selectors=tuple(
        (role, MetadataColumnSelector(role)) for role in FOURC_ROLES))
    assert tuple(role for role, _selector in binding.motor_selectors) == FOURC_ROLES
    actual = rsm_effective_pixel_q_map(horizontal).pixel_q(_test_angles(11, 7, 0, 37), ENERGY, UB=np.eye(3))
    px, py, pz = rsm_effective_pixel_q_map(psic).pixel_q(_test_angles(11, 0, 7, 0, 37, 0), ENERGY, UB=np.eye(3))
    np.testing.assert_allclose(actual, (pz, py, -px), rtol=0, atol=1e-12)


@pytest.mark.parametrize("case", ["recordless", "psic", "twoc"])
def test_c1_every_other_single_arm_keeps_its_refusal(tmp_path, case):
    partner = _write_partner(tmp_path, rotation=0, cch=(4.0, 6.0), motors={"del": "tth", "nu": None})
    if case != "recordless":
        _record(partner, InstrumentGeometry(case).to_record())
    with pytest.raises(RSMGeometryAssetRefused) as refused:
        capture_rsm_calibration_geometry(partner.name, project_root=tmp_path)
    message = str(refused.value)
    assert refused.value.code == "RSM_CALIBRATION_UNSUPPORTED"
    if case == "twoc":
        assert "RSM needs psic's six circles or fourc's four" in message, message  # parent: "psic's six circles"
    else:
        assert "single 2θ arm" in message, message


@pytest.mark.parametrize(("plane", "moving", "held"), [("vertical", "nu", "del"), ("horizontal", "del", "nu")])
def test_c1_an_arm_in_the_wrong_scattering_plane_has_its_own_refusal(tmp_path, plane, moving, held):
    partner = _fourc_partner(tmp_path, plane=plane, moving=moving)
    expected = InstrumentGeometry("fourc", plane=plane).arm_mismatch((moving,), (held,))
    assert expected
    with pytest.raises(RSMGeometryAssetRefused) as refused:
        _capture_partner(partner)
    assert refused.value.code == "RSM_CALIBRATION_UNSUPPORTED"
    assert expected in str(refused.value)


@pytest.mark.parametrize(("plane", "held"), [("vertical", "nu"), ("horizontal", "del")])
def test_c1_a_nonzero_held_offset_refuses_only_with_refinement(tmp_path, plane, held):
    partner = _fourc_partner(tmp_path, plane=plane, offsets=(1.7, -0.8))
    with pytest.raises(RSMGeometryAssetRefused, match=f"{held} offset"):
        lower_rsm_effective_geometry(_capture_partner(partner))
    assert lower_rsm_effective_geometry(_capture_partner(partner, refinement=False)).angle_offsets == ()


def test_c1_horizontal_fourc_refuses_a_reversed_circle_by_name(tmp_path):
    partner = _fourc_partner(tmp_path, plane="horizontal", reversed_circles=("chi",))
    with pytest.raises(RSMGeometryAssetRefused) as refused:
        lower_rsm_effective_geometry(_capture_partner(partner))
    assert refused.value.code == "RSM_CALIBRATION_UNSUPPORTED"
    assert "reversed" in str(refused.value) and "chi" in str(refused.value), str(refused.value)


def test_c2_a_fourc_record_whose_2theta_motor_is_not_the_arms_refuses_naming_both(tmp_path):
    partner = _fourc_partner(tmp_path, arm="tth", motors=(("tth", "twotheta"),))
    with pytest.raises(RSMGeometryAssetRefused) as refused:
        capture_rsm_calibration_geometry(partner.name, project_root=tmp_path)
    message = str(refused.value)
    assert "twotheta" in message and "'tth'" in message, message  # parent: "RSM needs psic's six circles"
    assert refused.value.code == "RSM_CALIBRATION_UNSUPPORTED"


# --- C3-C8: the Mask File's crop and the unmasked-pixel range on scan 43 ----------------------------------------

def _mask(project: Path, name: str, mask: np.ndarray) -> str:
    path = project / f"{name}-mask.npy"
    np.save(path, mask.astype(np.uint8))
    return str(path)


def _scan43(project: Path, name: str, mask_path: str | None, **changes):
    form = replace(_form(project, (43,), 40), output_path=project / f"{name}.nexus", **changes)
    return replace(form, corrections=None if mask_path is None else RSMFrameCorrections(mask_path=mask_path))


def test_c3_an_interior_mask_keeps_the_parents_plan_map_and_holds(rsm_r2_project, monkeypatch):
    """An interior mask preserves the parent's bounds and map and uses its own plan for Append."""
    project = rsm_r2_project
    interior = np.zeros(SHAPE, dtype=bool)
    interior[100:105, 200:205] = True
    form = _scan43(project, "c3", _mask(project, "c3", interior))
    # Compare against the pre-hot-pixel map, whose classifier found no pixels in this scan.
    conditioning = RSMImageConditioning(form.conditioning.additive_offset, form.conditioning.high_threshold, None)
    form = replace(form, conditioning=conditioning)
    current = prepare_rsm_tool_v2(form).request
    assert current.plan.effective_geometry.roi == (0, -1, 0, -1)
    assert current.preflight.common_grid.bounds == WHOLE
    assert current.provenance["holds"] == C3_HOLDS
    assert run_rsm_operation_v2(current).payload.result_fingerprint == C3_RESULT
    assert current.plan.to_provenance()["q_bounds_policy"] == CURRENT_RULE
    prepare = rsm_values.prepare_rsm_operation_v2
    rules = []

    def remember_rule(*args, **kwargs):
        rules.append(kwargs.get("mask_rule"))
        return prepare(*args, **kwargs)

    monkeypatch.setattr(rsm_values, "prepare_rsm_operation_v2", remember_rule)
    again = prepare_rsm_tool_v2(form)
    assert again.output_current
    assert again.request.plan.fingerprint == current.plan.fingerprint
    assert rules and LEGACY_RULE not in rules


def test_c4_the_crop_is_the_mask_files_unmasked_box_and_maps_as_the_parent(rsm_r2_project):
    project = rsm_r2_project
    form = _scan43(project, "c4", _mask(project, "c4", _box_mask(SHAPE, RECT[:2], RECT[2:])))
    preflight = prepare_rsm_tool_v2(form)
    request = preflight.request
    assert request.plan.effective_geometry.roi == RECT  # parent: (0, -1, 0, -1)
    assert [member.cropped_shape for member in request.preflight.ordered_members] == [(110, 300)]
    assert request.preflight.common_grid.bounds == C4_RECT_BOUNDS
    assert request.plan.to_provenance()["q_bounds_policy"] == CURRENT_RULE
    assert ("Detector crop: rows 40–149, columns 100–399 of the stored image (33,000 of 94,284 mapped pixels), "
            "from the Mask File") in rsm_preflight_summary_lines(preflight.summary)  # inclusive ends: 110 x 300 pixels
    result = run_rsm_operation_v2(request)
    assert result.payload.result_fingerprint == C4_TYPED_RESULT  # the parent's map of this mask on this range


def test_c5_a_mask_file_that_masks_every_pixel_read_refuses_at_preview(rsm_r2_project):
    """parent: Preview admits it; the Run grids every frame and fails at storage (RSM_RESULT_STORAGE_PROJECTION_INVALID)."""
    project = rsm_r2_project
    last_only = np.ones(SHAPE, dtype=bool)
    last_only[-1, :] = False  # only the row the map never reads is unmasked
    for name, mask in (("c5", np.ones(SHAPE, dtype=bool)), ("c5-last", last_only)):
        with pytest.raises(RSMToolPreflightRefused) as refused:
            prepare_rsm_tool_v2(_scan43(project, name, _mask(project, name, mask)))
        assert refused.value.code == "RSM_MASK_INVALID" and "every pixel" in str(refused.value), str(refused.value)
        assert not (project / f"{name}.nexus").exists()


@pytest.mark.parametrize(("rows", "columns"), [((60, 61), (100, 400)), ((40, 150), (200, 201))],
                         ids=["one-row", "one-column"])
def test_c5b_a_one_pixel_wide_mask_box_refuses_at_preview(rsm_r2_project, rows, columns):
    project = rsm_r2_project
    name = f"c5b-{rows[0]}-{columns[0]}"
    form = _scan43(project, name, _mask(project, name, _box_mask(SHAPE, rows, columns)))
    with pytest.raises(RSMToolPreflightRefused, match="at least 2 rows and 2 columns") as refused:
        prepare_rsm_tool_v2(form)
    assert refused.value.code == "RSM_MASK_INVALID"
    assert not Path(form.output_path).exists()


def test_c7_the_automatic_range_is_the_unmasked_pixels_extent(rsm_r2_project):
    """A masked corner leaves the box whole (no crop) but holds extremes: Auto is the extent of the unmasked pixels."""
    project = rsm_r2_project
    corner = np.zeros(SHAPE, dtype=bool)
    corner[0:20, 0:40] = True
    request = prepare_rsm_tool_v2(_scan43(project, "c7", _mask(project, "c7", corner))).request
    assert request.preflight.common_grid.bounds == C7_TOPLEFT_EXTENT  # parent: WHOLE
    assert request.plan.effective_geometry.roi == (0, -1, 0, -1)
    assert request.plan.to_provenance()["q_bounds_policy"] == CURRENT_RULE
    unmasked = prepare_rsm_tool_v2(_scan43(project, "c7-none", None)).request
    assert unmasked.preflight.common_grid.bounds == WHOLE
    assert unmasked.plan.to_provenance()["q_bounds_policy"] == LEGACY_RULE  # no Mask File: the rules agree


def _legacy_target_with_changed_mask(project, name):
    form = _scan43(project, name, None)
    older = prepare_rsm_tool_v2(form).request
    assert older.plan.to_provenance()["q_bounds_policy"] == LEGACY_RULE
    result = run_rsm_operation_v2(older)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED
    mask_path = _mask(project, name, _box_mask(SHAPE, RECT[:2], RECT[2:]))
    return _scan43(project, name, mask_path, overwrite=AnalysisArtifactOverwrite.REPLACE)


def test_c8_a_legacy_only_memory_refusal_leaves_the_cropped_request_usable(rsm_r2_project, monkeypatch):
    """Exercise the exact refusal branch with a real v2 output and a real v3 Replace."""
    project = rsm_r2_project
    form = _legacy_target_with_changed_mask(project, "c8")
    prepare = rsm_values.prepare_rsm_operation_v2
    legacy_calls = []

    def refuse_legacy_only(*args, **kwargs):
        if kwargs.get("mask_rule") == LEGACY_RULE:
            legacy_calls.append(True)
            raise RSMOperationRefused("Q_MEMORY_LIMIT_EXCEEDED")
        return prepare(*args, **kwargs)

    monkeypatch.setattr(rsm_values, "prepare_rsm_operation_v2", refuse_legacy_only)
    cropped = prepare_rsm_tool_v2(form)
    assert cropped.request.plan.effective_geometry.roi == RECT  # parent: (0, -1, 0, -1)
    assert not cropped.output_current
    assert legacy_calls == [True]
    replaced = run_rsm_operation_v2(cropped.request)
    assert replaced.terminal.disposition is ModuleDisposition.COMMITTED
    assert replaced.payload.result_fingerprint == C4_TYPED_RESULT
    after = prepare_rsm_tool_v2(form)
    assert after.output_current and after.request.plan.fingerprint == cropped.request.plan.fingerprint
    _mask(project, "c8", _box_mask(SHAPE, (40, 150), (100, 399)))  # same path, different pixels
    assert not prepare_rsm_tool_v2(form).output_current
    assert legacy_calls == [True]


def _synthetic_fourc_form(project, plane, corrections):
    import tifffile

    partner = _fourc_partner(project, plane=plane, offsets=(0.0, 0.0))
    _capture_partner(partner)  # parent rejects the calibration before it can construct a four-angle member
    spec = project / "fourc_scan"
    spec.write_text(
        f"""#F fourc_scan
#E 1
#D Mon Jan 15 10:30:00 2024
#O0 energy  chi  phi  tth

#S 1 ascan th 10 11 1 1
#D Mon Jan 15 10:30:00 2024
#P0 {ENERGY} 7 0 30
#G3 1 0 0 0 1 0 0 0 1
#N 2
#L th  Seconds
10.0 1
11.0 1
""",
        encoding="utf-8", newline="\n",
    )
    images = project / "images"
    images.mkdir()
    for index in range(2):
        tifffile.imwrite(images / f"fourc_{index:04d}.tif", np.arange(117, dtype=np.uint16).reshape(9, 13) + index)
    member = RSMScanMemberForm(
        spec, "1.1", images, "fourc_", RSMFrameSelector(0, 1, 1), (9, 13), "uint16", 0,
        tuple((role, MetadataColumnSelector(role)) for role in FOURC_ROLES),
    )
    return RSMToolFormV2(
        project, rsm_calibration_geometry_input(partner.name), (member,),
        rsm_operation.RSMImageConditioning(0.0, None, None), rsm_operation.RSMNormalizationPolicy.identity(),
        (4, 5, 6), 1, 16 * 1024 * 1024, 16 * 1024 * 1024, project / "fourc.nexus",
        corrections=corrections,
    )


@pytest.mark.parametrize(("plane", "sign"), [("vertical", 1), ("horizontal", -1)])
def test_c9_fourc_polarization_matches_the_psic_plane_and_beam_formula(tmp_path, plane, sign):
    from xrd_tools.core.geometry.xu_runtime import xu_runtime_session
    from xrd_tools.corrections.frame_preparation import polarization_axes, polarization_weight

    factor = 0.99
    form = _synthetic_fourc_form(tmp_path, plane, RSMFrameCorrections(polarization_factor=factor))
    request = prepare_rsm_tool_v2(form).request
    effective = request.plan.effective_geometry
    mapper = rsm_effective_pixel_q_map(effective)
    state = rsm_operation._rsm_correction_state(
        request.plan, mapper.header, effective.diffractometer_projection, request.preflight.geometry_asset_receipt)
    psic = lower_rsm_effective_geometry(_capture_partner(_write_partner(
        tmp_path, rotation=0, cch=(4.0, 6.0), name="psic", offsets=(0.0, 0.0))))
    psic_mapper = rsm_effective_pixel_q_map(psic)
    member, = request.preflight.members
    angles = rsm_operation._rsm_v2_contribution_angles(member, member.contributions)
    with xu_runtime_session() as session:
        actual = rsm_operation._rsm_chunk_weights(state, mapper, session, angles, ENERGY, effective.roi)
        nu, delta = (0, 30) if plane == "vertical" else (30, 0)
        q = psic_mapper.pixel_q(_test_angles(0, 0, 0, 0, nu, delta), ENERGY, UB=np.eye(3),
                                roi=psic.roi, runtime_session=session)
        reference = psic.diffractometer_projection
        beam, vertical = polarization_axes(reference.r_i, reference.detector_circles[0])
        expected = polarization_weight(
            *(axis[0] for axis in q), factor=factor, wavelength_A=float(session.xu.en2lam(ENERGY)),
            beam=beam, vertical=vertical,
        )
    delta_rad = np.deg2rad(30)
    center = 0.5 * (1 + np.cos(delta_rad) ** 2 + sign * factor * np.sin(delta_rad) ** 2)
    assert actual[4, 6] == pytest.approx(center, rel=1e-9, abs=0)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


def test_c10_fourc_gi_refuses_with_the_surface_normal_diagnostic(tmp_path):
    from tests.core.test_rsm_gi_corrections import _acquisition_spec

    form = _synthetic_fourc_form(
        tmp_path, "vertical", RSMFrameCorrections(solid_angle=True, gi_corrections=_acquisition_spec()))
    with pytest.raises(RSMToolPreflightRefused) as refused:
        prepare_rsm_tool_v2(form)
    assert refused.value.code == "RSM_GI_SURFACE_NORMAL_UNDEFINED", str(refused.value)
    assert not Path(form.output_path).exists()


def test_c11_live_geometry_and_bounds_match_the_finite_mask_crop(rsm_r2_project):
    from xrd_tools.analysis.live_preview_rsm import RSMPreviewKernel, RSMPreviewOptions, _MemberCoordinates

    project = rsm_r2_project
    form = _scan43(
        project, "c11", _mask(project, "c11", _box_mask(SHAPE, RECT[:2], RECT[2:])),
        geometry_asset=rsm_calibration_geometry_input(_canonical_partner(project)),
    )
    request = prepare_rsm_tool_v2(form).request
    source, = form.members
    kernel = RSMPreviewKernel(
        RSMPreviewOptions(
            project_root=form.project_root, geometry_asset=form.geometry_asset, coordinate_frame=form.coordinate_frame,
            conditioning=form.conditioning, normalization=form.normalization, bins=form.bins,
            max_frame_bytes=form.max_frame_bytes, max_chunk_bytes=form.max_chunk_bytes, corrections=form.corrections,
            ub=form.ub, motor_selectors=source.motor_selectors, detector_shape=source.detector_shape,
            raw_dtype=source.raw_dtype,
        ),
        difference=False,
    )
    assert kernel.geometry.roi == RECT  # parent gives the uncropped detector
    member, = request.preflight.members
    angles = rsm_operation._rsm_v2_contribution_angles(member, member.contributions)
    coordinates = _MemberCoordinates(member.energy_eV, np.asarray(member.ub))
    with kernel.runtime() as session:
        bounds = tuple(kernel.footprint(angles, coordinates, session).values())
    assert bounds == request.preflight.common_grid.bounds == C4_RECT_BOUNDS


def test_c12_live_detects_a_target_change_during_legacy_currency(rsm_r2_project, monkeypatch):
    from xrd_tools.analysis.live_scans import LiveOutputChanged, LiveScanHandoff, LiveScanObserver
    from xrd_tools.analysis.stitch_sources import StitchSourceSelection

    form = _legacy_target_with_changed_mask(rsm_r2_project, "c12")
    member, = form.members
    selection = StitchSourceSelection(
        "Spec", (member.spec_path,), member.scan, image_dir=member.image_dir, image_stem=member.image_stem)
    observer = LiveScanObserver(
        selection, {"detector_shape": member.detector_shape, "raw_dtype": member.raw_dtype,
                    "raw_header_skip": member.raw_header_skip, "rotation": 0},
        select_labels=member.frame_selector.select,
    )
    observer.poll(now=0)
    row, = observer.poll(now=2).groups
    handoff = LiveScanHandoff.from_ready(row, session_id="rsm", attempt_id="fourc-c12")
    prepare = rsm_values.prepare_rsm_operation_v2

    def change_target_during_legacy_check(*args, **kwargs):
        request = prepare(*args, **kwargs)
        if kwargs.get("mask_rule") == LEGACY_RULE:
            target = Path(form.output_path)
            current = target.stat()
            os.utime(target, ns=(current.st_atime_ns, current.st_mtime_ns + 2_000_000_000))
        return request

    monkeypatch.setattr(rsm_values, "prepare_rsm_operation_v2", change_target_during_legacy_check)
    with pytest.raises(LiveOutputChanged):
        prepare_rsm_tool_v2(form, live_handoff=handoff)


def test_c13_leased_gridding_accepts_fourc_angles():
    from xrd_tools.core.geometry import DetectorHeader, Diffractometer, PixelQMap
    from xrd_tools.core.geometry.xu_runtime import xu_runtime_session
    from xrd_tools.rsm.gridding import RSMGridChunkLease, StreamingGridder

    header = DetectorHeader(cch1=4.0, cch2=6.0, pwidth1=0.075, pwidth2=0.075,
                            distance=1000.0, Nch1=9, Nch2=13)
    mapper = PixelQMap(Diffractometer.fourc(), header)
    shape = (1, 9, 13)
    with xu_runtime_session() as session:
        grid = StreamingGridder(mapper, (12, 12, 12), runtime_session=session)
        grid.set_bounds((-8.0, 8.0), (-8.0, 8.0), (-8.0, 8.0))
        lease = RSMGridChunkLease.from_arrays(np.full(shape, 7.0), np.full(shape, 7.0), 1)
        grid.add_leased(lease, _test_angles(10, 7, 0, 30), ENERGY, UB=np.eye(3))
        assert grid.n_frames_processed == 1 and lease.consumed
        intensity = grid.to_volume().intensity
        finite = intensity[np.isfinite(intensity)]
        assert finite.size
        np.testing.assert_array_equal(finite, np.full(finite.shape, 7.0))


def test_c14_hot_pixel_evidence_uses_the_full_frame_before_the_mask_file_crop(rsm_r2_project):
    from tests.core.test_rsm_operation_r2_real_data import _FULL_MASK_SHA256

    project = rsm_r2_project
    rectangle = _mask(project, "c14", _box_mask(SHAPE, RECT[:2], RECT[2:]))
    form = _scan43(project, "c14", rectangle)
    request = prepare_rsm_tool_v2(form).request
    assert request.plan.conditioning.bad_pixels.active
    result = run_rsm_operation_v2(request)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    receipt, = json.loads(result.payload.execution_attestation_json)["member_masks"]
    assert receipt["full_shape"] == list(SHAPE)
    assert receipt["full_masked_pixel_count"] == 1
    assert receipt["full_raw_digest"] == _FULL_MASK_SHA256
    # Scan 43's stuck pixel at raw [23, 442] is outside RECT, but it was still found above.
    assert receipt["cropped_shape"] == [110, 300]
    assert receipt["cropped_masked_pixel_count"] == 0

    conditioning = RSMImageConditioning(form.conditioning.additive_offset, form.conditioning.high_threshold, None)
    off = prepare_rsm_tool_v2(replace(form, conditioning=conditioning))
    assert off.request.plan.effective_geometry.roi == request.plan.effective_geometry.roi == RECT
    assert off.request.plan.common_grid.bounds == request.plan.common_grid.bounds == C4_RECT_BOUNDS
    assert not off.output_current
