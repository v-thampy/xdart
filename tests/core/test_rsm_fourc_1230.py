"""RSM-FOURC-1230, headless rows frozen before the writer (HANDOFF-RSM-FOURC-1230.md).

His picks (2026-12-04): fourc is RSM's own preset (C1, C2); the Mask File is the ROI, and the crop to its unmasked
pixels and the automatic range taken from unmasked pixels only are one shared xrd_tools piece Stitch can mount later
(S1-S3, C3-C5, C7); a map made before this rule stays current on Append, judged against the old rule (C8, "Keep them;
Append skips"). Literals marked "parent" were measured on da0efc715 (probe/capture_c3c4_test.py and
probe/crop_emulation_test.py in the task folder) and pasted verbatim.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tests.core.test_rsm_calibration_geometry import _write_partner
from tests.core.test_rsm_operation_r2_real_data import _form, rsm_r2_project  # noqa: F401 (the fixture)
from xrd_tools.analysis import rsm_operation
from xrd_tools.analysis.rsm_geometry_asset import (
    RSMGeometryAssetRefused, bind_rsm_member_geometry, capture_rsm_calibration_geometry, lower_rsm_effective_geometry,
)
from xrd_tools.analysis.rsm_operation import RSMFrameCorrections, run_rsm_operation_v2
from xrd_tools.analysis.rsm_values import RSMToolPreflightRefused, prepare_rsm_tool_v2, rsm_preflight_summary_lines
from xrd_tools.io.analysis_artifact import AnalysisArtifactOverwrite
from xrd_tools.analysis.module_transaction import MetadataColumnSelector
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
# parent: the RECT-masked map, Auto (WHOLE)
C8_PARENT_AUTO_RESULT = "6ccd9e6f7c5edfcabb4b3e16f3eea0f119fb79a5fe63df6365d1d371f91e4fc9"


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


def _fourc_partner(root: Path, *, arm="tth", name="cal", **record):
    partner = _write_partner(root, rotation=0, cch=(4.0, 6.0), name=name, motors={"del": arm, "nu": None})
    _record(partner, InstrumentGeometry("fourc", **record).to_record())
    return partner


def test_c1_a_fourc_record_with_a_single_arm_captures_lowers_and_binds(tmp_path):
    partner = _fourc_partner(tmp_path)
    receipt = capture_rsm_calibration_geometry(partner.name, project_root=tmp_path)  # parent: refuses fourc
    assert receipt.motor_aliases == tuple((role, role) for role in FOURC_ROLES)
    effective = lower_rsm_effective_geometry(receipt)
    projection = effective.diffractometer_projection
    assert effective.motor_roles == FOURC_ROLES
    assert projection.sample_circles == ("z-", "y+", "z-") and projection.detector_circles == ("z-",)
    assert effective.circle_directions == "the calibration's instrument record: fourc, every circle as fourc's standard"
    psic = lower_rsm_effective_geometry(capture_rsm_calibration_geometry(
        _write_partner(tmp_path, rotation=0, cch=(4.0, 6.0), name="psic").name, project_root=tmp_path))
    assert psic.motor_roles == ("mu", "eta", "chi", "phi", "nu", "del")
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


@pytest.mark.parametrize("case", ["recordless", "psic", "twoc", "horizontal"])
def test_c1_every_other_single_arm_keeps_its_refusal(tmp_path, case):
    partner = _write_partner(tmp_path, rotation=0, cch=(4.0, 6.0), motors={"del": "tth", "nu": None})
    if case != "recordless":
        geometry, extra = {"psic": ("psic", {}), "twoc": ("twoc", {}),
                           "horizontal": ("fourc", {"plane": "horizontal"})}[case]
        _record(partner, InstrumentGeometry(geometry, **extra).to_record())
    with pytest.raises(RSMGeometryAssetRefused) as refused:
        capture_rsm_calibration_geometry(partner.name, project_root=tmp_path)
    message = str(refused.value)
    assert refused.value.code == "RSM_CALIBRATION_UNSUPPORTED"
    if case == "twoc":
        assert "RSM needs psic's six circles or fourc's four" in message, message  # parent: "psic's six circles"
    elif case == "horizontal":
        assert "vertical" in message, message  # parent: "psic's six circles"
    else:
        assert "single 2θ arm" in message, message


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
    """A Mask File whose unmasked box is the whole roi and whose masked pixels hold no extreme: identity, map and
    holds are the parent's. The plan fingerprint holds the project's path, so it is compared with the old rule's at
    the same path; the map and holds are the parent's literals."""
    project = rsm_r2_project
    interior = np.zeros(SHAPE, dtype=bool)
    interior[100:105, 200:205] = True
    form = _scan43(project, "c3", _mask(project, "c3", interior))
    current = prepare_rsm_tool_v2(form).request
    with monkeypatch.context() as patch:
        patch.setattr(rsm_operation, "_RSM_MASK_RULE", LEGACY_RULE, raising=False)
        legacy = prepare_rsm_tool_v2(form).request
    assert current.plan.effective_geometry.roi == (0, -1, 0, -1)
    assert current.preflight.common_grid.bounds == WHOLE
    assert current.plan.fingerprint == legacy.plan.fingerprint
    assert current.provenance["members"] == legacy.provenance["members"]
    assert current.provenance["holds"] == C3_HOLDS
    assert run_rsm_operation_v2(current).payload.result_fingerprint == C3_RESULT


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


def test_c8_append_keeps_a_map_made_under_the_old_rule_and_replace_regrids_it(rsm_r2_project, monkeypatch):
    """His pick: a map made before the rule stays current on Append (judged against the old rule); Replace and new
    maps use the new rule. The old map is made here under the old rule, which must be the parent's (its literal)."""
    project = rsm_r2_project
    form = _scan43(project, "c8", _mask(project, "c8", _box_mask(SHAPE, RECT[:2], RECT[2:])))
    assert prepare_rsm_tool_v2(form).request.plan.effective_geometry.roi == RECT  # parent: (0, -1, 0, -1)
    with monkeypatch.context() as patch:
        patch.setattr(rsm_operation, "_RSM_MASK_RULE", LEGACY_RULE, raising=False)
        old = prepare_rsm_tool_v2(form)
        assert old.request.plan.effective_geometry.roi == (0, -1, 0, -1)
        assert old.request.preflight.common_grid.bounds == WHOLE
        assert run_rsm_operation_v2(old.request).payload.result_fingerprint == C8_PARENT_AUTO_RESULT
    again = prepare_rsm_tool_v2(form)
    assert again.request.plan.effective_geometry.roi == RECT
    assert again.output_current  # Append skips it: current under the old rule
    replaced = run_rsm_operation_v2(  # what Replace runs
        prepare_rsm_tool_v2(replace(form, overwrite=AnalysisArtifactOverwrite.REPLACE)).request)
    assert replaced.payload.result_fingerprint == C4_TYPED_RESULT
    after = prepare_rsm_tool_v2(form)
    assert after.output_current and after.request.plan.fingerprint == again.request.plan.fingerprint
    elsewhere = _scan43(project, "c8", _mask(project, "c8-moved", _box_mask(SHAPE, (40, 150), (100, 399))))
    assert not prepare_rsm_tool_v2(elsewhere).output_current  # a changed mask is not current under either rule
