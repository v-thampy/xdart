"""RSM-HKL-GRID-RANGE-1228, headless (the maintainer, 2026-12-02: "option to choose the HKL range over which to grid";
relayed: "the hkl ranges should be three options for h, k and l ranges. these can be like the q, chi ranges in Int
... with the option to set them manually or auto like in Int").

``RSMToolFormV2.grid_range`` holds one entry per axis: None (Auto: the union of the members' exact bounds, as before)
or a (low, high) the common grid takes on that axis. Auto keeps every fingerprint; the members' bounds and the
Preview's union stay data facts. The project is the bundled geometry and one synthetic NeXus member
(``test_rsm_nexus_members``' writer, scan 43's pose and UB), so the rows need no test data and grid in seconds.
"""
from __future__ import annotations

from dataclasses import replace
import itertools
import json

import numpy as np
import pytest

from xrd_tools.analysis.module_transaction import ModuleDisposition
from xrd_tools.analysis.rsm_geometry_asset import install_canonical_rsm_geometry_asset
from xrd_tools.analysis.rsm_operation import RSMOperationRefused, make_rsm_common_grid, run_rsm_operation_v2
from xrd_tools.analysis.rsm_values import RSMToolPreflightRefused, prepare_rsm_tool_v2, rsm_preflight_summary_lines
from tests.core.test_rsm_nexus_members import _form, _write_rsm_nexus

_MEMBER = "member_ub.nxs"


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("rsm-grid-range-1228")
    install_canonical_rsm_geometry_asset(project_root=root)
    _write_rsm_nexus(root / _MEMBER, ub=True)
    return root


def _named(project, stem, **changes):
    return replace(_form(project, _MEMBER), output_path=project / f"rsm-1228-{stem}.nexus", **changes)


def _auto_bounds(project):
    return prepare_rsm_tool_v2(_named(project, "auto-bounds")).request.plan.common_grid.bounds


def test_auto_keeps_the_forms_bytes_and_a_manual_range_is_validated(project):
    base = _named(project, "form")
    assert base.grid_range is None
    assert replace(base, grid_range=(None, None, None)).grid_range is None  # all Auto is Auto
    assert replace(base, grid_range=(None, None, None)).fingerprint == base.fingerprint
    manual = replace(base, grid_range=((0.1, 0.2), None, None))
    assert manual.grid_range == ((0.1, 0.2), None, None) and manual.fingerprint != base.fingerprint
    assert replace(base, grid_range=((0.1, 0.25), None, None)).fingerprint != manual.fingerprint
    assert replace(base, grid_range=(None, (0.1, 0.2), None)).fingerprint != manual.fingerprint  # the axis counts
    for refused in (((0.2, 0.1), None, None), ((0.1, 0.1), None, None), ((float("nan"), 1.0), None, None),
                    ((0.1, float("inf")), None, None), ((0.1, 0.2), None), ((0.1,), None, None), "0.1..0.2",
                    (("0.1", "0.2"), None, None)):
        with pytest.raises((TypeError, ValueError)):
            replace(base, grid_range=refused)


def test_an_auto_form_and_common_grid_keep_todays_canonicals(project):
    """The oracle passes on v1.2.27 too: an Auto form's fingerprint and its common grid's are today's canonicals,
    rebuilt here from their elements, so an output gridded before 1.2.28 stays "already gridded" in Append."""
    from xrd_tools.analysis.canonical_fingerprint import analysis_canonical_fingerprint
    form = _named(project, "canonical")
    canonical = (
        "rsm-tool-form-v2", form.project_root, form.geometry_asset.locator,
        tuple(item.fingerprint for item in form.members), form.conditioning._canonical_value(),
        form.normalization._canonical_value(), form.bins, form.chunk_size, form.max_frame_bytes,
        form.max_chunk_bytes, form.output_path, form.overwrite, form.coordinate_frame,
        form.coordinate_frame.axis_names, form.coordinate_frame.axis_units, form.coordinate_frame.matrix_policy,
        ("frame-corrections", repr(form.corrections)))
    assert form.output_family is None and form.ub is None and form.corrections.gi_corrections is None
    assert form.fingerprint == analysis_canonical_fingerprint("rsm-tool-form-v2", canonical)
    grid = prepare_rsm_tool_v2(form).request.plan.common_grid
    frame = grid.coordinate_frame
    assert grid.fingerprint == analysis_canonical_fingerprint("rsm-common-grid-v2", (
        frame, frame.axis_names, frame.axis_units, grid.bounds, grid.bins,
        grid.linspace_policy, grid.accumulation_policy, grid.empty_policy))


def test_an_auto_plan_keeps_its_fingerprints(project):
    """All Auto is today's request: the plan and its common grid keep their fingerprints, so an output gridded
    before 1.2.28 stays "already gridded" in Append."""
    prepared = prepare_rsm_tool_v2(_named(project, "keep"))
    base = prepared.request
    again = prepare_rsm_tool_v2(replace(_named(project, "keep"), grid_range=(None, None, None))).request
    # the summary's data union is the Auto grid's bounds, by one helper (the summary's fingerprint stays today's)
    assert prepared.summary.union_q_bounds == base.preflight.common_grid.bounds
    assert again.plan.fingerprint == base.plan.fingerprint
    assert again.plan.common_grid.fingerprint == base.plan.common_grid.fingerprint
    assert base.plan.common_grid.grid_range is None
    assert "grid_range" not in base.plan.common_grid.to_provenance()


def test_a_manual_h_range_grids_exactly_that_axis_and_leaves_the_others_auto(project):
    auto = prepare_rsm_tool_v2(_named(project, "auto"))
    (h0, h1), k, l = auto.request.plan.common_grid.bounds
    low, high = h0 + 0.25 * (h1 - h0), h0 + 0.75 * (h1 - h0)
    manual = prepare_rsm_tool_v2(_named(project, "manual-h", grid_range=((low, high), None, None)))
    grid = manual.request.plan.common_grid
    assert grid.bounds == ((low, high), k, l) and grid.grid_range == ((low, high), None, None)
    assert grid.fingerprint != auto.request.plan.common_grid.fingerprint
    # the data facts stay: each member's exact bounds and the Preview's union
    assert manual.request.preflight.members[0].member_q_bounds == auto.request.preflight.members[0].member_q_bounds
    assert manual.summary.union_q_bounds == auto.summary.union_q_bounds == ((h0, h1), k, l)
    result = run_rsm_operation_v2(manual.request)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    axes = dict(result.payload.axes)
    np.testing.assert_array_equal(axes["h"], np.linspace(low, high, 20).astype(np.float32))
    np.testing.assert_array_equal(axes["k"], np.linspace(*k, 20).astype(np.float32))
    provenance = json.loads(result.payload.provenance_json)
    text = json.dumps(provenance).replace(" ", "")
    assert "exact-all-selected-pixel-q-bounds-v2" in text  # how the data's bounds were found, unchanged
    assert f'"grid_range":[[{low!r},{high!r}],null,null]' in text


def test_a_manual_range_equal_to_autos_bounds_grids_the_identical_volume(project):
    bounds = _auto_bounds(project)
    auto = run_rsm_operation_v2(prepare_rsm_tool_v2(_named(project, "same-auto")).request)
    manual = run_rsm_operation_v2(prepare_rsm_tool_v2(_named(project, "same-manual", grid_range=bounds)).request)
    for result in (auto, manual):
        assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    for (name, axis), (other, same) in zip(auto.payload.axes, manual.payload.axes, strict=True):
        assert name == other
        np.testing.assert_array_equal(axis, same)
    np.testing.assert_array_equal(auto.payload.intensity, manual.payload.intensity)


def test_a_range_that_misses_the_data_refuses_naming_the_axis_and_the_datas_range(project):
    _h, (k0, k1), _l = _auto_bounds(project)
    span = k1 - k0
    low, high = k1 + span, k1 + 2 * span
    with pytest.raises(RSMToolPreflightRefused) as refused:
        prepare_rsm_tool_v2(_named(project, "miss", grid_range=(None, (low, high), None)))
    assert refused.value.code == "RSM_GRID_RANGE_OUTSIDE_DATA"
    assert (f"the K grid range {low:.6g}..{high:.6g} misses the data's K range {k0:.6g}..{k1:.6g}"
            in str(refused.value)), str(refused.value)


def test_a_range_too_narrow_for_its_points_refuses_naming_the_axis(project):
    _h, _k, (l0, l1) = _auto_bounds(project)
    middle = 0.5 * (l0 + l1)
    with pytest.raises(RSMToolPreflightRefused) as refused:
        prepare_rsm_tool_v2(_named(project, "narrow", grid_range=(None, None, (middle, middle + 1e-9))))
    assert refused.value.code == "RSM_COMMON_GRID_INVALID"
    assert "the L grid range collapses or becomes nonfinite in float32 at 20 points" in str(refused.value), str(
        refused.value)


def test_a_partly_overlapping_range_crops_to_the_range_given(project):
    (h0, h1), _k, _l = _auto_bounds(project)
    span = h1 - h0
    manual = prepare_rsm_tool_v2(_named(project, "partial", grid_range=((h0 - span, h0 + 0.5 * span), None, None)))
    assert manual.request.plan.common_grid.bounds[0] == (h0 - span, h0 + 0.5 * span)


@pytest.mark.parametrize("side", ("low", "high"))
def test_a_manual_range_can_keep_only_the_datas_endpoint_pixels(project, side):
    (h0, h1), _k, _l = _auto_bounds(project)
    span = h1 - h0
    bounds, edge = ((h0 - span, h0), -1) if side == "low" else ((h1, h1 + span), 0)
    form = _named(project, f"endpoint-{side}", grid_range=(bounds, None, None))
    result = run_rsm_operation_v2(prepare_rsm_tool_v2(form).request)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    np.testing.assert_array_equal(dict(result.payload.axes)["h"], np.linspace(*bounds, 20).astype(np.float32))
    finite = np.isfinite(result.payload.intensity)
    assert finite[edge].any()
    assert np.count_nonzero(finite) == np.count_nonzero(finite[edge])


def test_a_manual_axis_cannot_hide_an_invalid_data_union():
    invalid = (((float("nan"), 2.0), (0.0, 1.0), (0.0, 1.0)),)
    with pytest.raises(RSMOperationRefused, match="member q bounds") as refused:
        make_rsm_common_grid(invalid, (8, 8, 8), grid_range=((0.0, 1.0), None, None))
    assert refused.value.code == "RSM_MEMBER_Q_BOUNDS_INVALID"


def test_a_box_every_axis_overlaps_but_no_pixel_reaches_is_refused_at_the_run(project):
    """Each manual axis overlaps the data while the box holds no pixel: the Run refuses rather than save an empty
    map. The box is found from Auto's own 20³ map: a corner voxel whose 3×3×3 neighbourhood is empty, ± half a step."""
    auto_request = prepare_rsm_tool_v2(_named(project, "box-auto")).request
    auto = run_rsm_operation_v2(auto_request)
    assert auto.terminal.disposition is ModuleDisposition.COMMITTED, auto.terminal
    empty = ~np.isfinite(np.asarray(auto.payload.intensity))
    corner = next((corner for corner in itertools.product((1, 18), repeat=3)
                   if empty[tuple(slice(index - 1, index + 2) for index in corner)].all()), None)
    assert corner is not None, "no empty corner block in Auto's map"
    box = []
    for (low, high), index in zip(auto_request.plan.common_grid.bounds, corner, strict=True):
        axis = np.linspace(low, high, 20)
        step = axis[1] - axis[0]
        box.append((float(axis[index] - 0.5 * step), float(axis[index] + 0.5 * step)))
    output = project / "rsm-1228-box-manual.nexus"
    result = run_rsm_operation_v2(prepare_rsm_tool_v2(_named(project, "box-manual", grid_range=tuple(box))).request)
    assert result.terminal.disposition is ModuleDisposition.REFUSED, result.terminal
    assert result.terminal.code == "RSM_GRID_RANGE_EMPTY"
    assert not output.exists()


def test_the_preview_lines_show_each_axiss_grid_range_and_a_manual_ones_data_range(project):
    (h0, h1), (k0, k1), _l = _auto_bounds(project)
    low, high = h0 + 0.25 * (h1 - h0), h0 + 0.75 * (h1 - h0)
    lines = rsm_preflight_summary_lines(prepare_rsm_tool_v2(
        _named(project, "lines", grid_range=((low, high), None, None))).summary)
    grid = next(line for line in lines if line.startswith("Grid range:"))
    assert f"H {low:.6g}..{high:.6g} (manual; data {h0:.6g}..{h1:.6g})" in grid, grid
    assert f"K {k0:.6g}..{k1:.6g} (auto)" in grid, grid
    auto_lines = rsm_preflight_summary_lines(prepare_rsm_tool_v2(_named(project, "lines-auto")).summary)
    assert f"H {h0:.6g}..{h1:.6g} (auto)" in next(line for line in auto_lines if line.startswith("Grid range:"))


def test_an_exported_manual_range_replays_the_same_grid_and_an_auto_recipe_is_unchanged(project):
    """The notebook/marimo export captures the form: a manual range is in the recipe and replay grids the same
    axes; an Auto form's recipe has no grid_range field (as before 1.2.28), and such a recipe restores as Auto."""
    from xrd_tools.notebooks.operation_replay import _restore_forms, capture_rsm_forms, run_operation_replay
    (h0, h1), _k, _l = _auto_bounds(project)
    form = _named(project, "replay", grid_range=((h0 + 0.25 * (h1 - h0), h0 + 0.75 * (h1 - h0)), None, None))
    configuration = json.loads(json.dumps(capture_rsm_forms((form,))))
    assert "grid_range" in configuration["forms"][0]["fields"]
    restored, = _restore_forms("rsm", configuration, data_root=project, output_root=project)
    assert restored.grid_range == form.grid_range and restored.fingerprint == form.fingerprint
    original = run_rsm_operation_v2(prepare_rsm_tool_v2(form).request)
    assert original.terminal.disposition is ModuleDisposition.COMMITTED, original.terminal
    replayed, = run_operation_replay("rsm", configuration, data_root=project, output_root=project / "replayed")
    assert replayed.terminal.disposition is ModuleDisposition.COMMITTED, replayed.terminal
    for (name, axis), (other, same) in zip(original.payload.axes, replayed.payload.axes, strict=True):
        assert name == other
        np.testing.assert_array_equal(axis, same)
    auto = _named(project, "replay-auto")
    recipe = json.loads(json.dumps(capture_rsm_forms((auto,))))
    assert "grid_range" not in recipe["forms"][0]["fields"]
    restored_auto, = _restore_forms("rsm", recipe, data_root=project, output_root=project)
    assert restored_auto.grid_range is None and restored_auto.fingerprint == auto.fingerprint
