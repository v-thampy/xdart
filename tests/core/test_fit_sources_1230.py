"""NEXT-1212-RSM-FITTING frozen rows D1 (one brightest-spot owner) and X4 (source side), frozen on da0efc715.

His pick "Brightest spot, 3-bin box (Recommended)": the lineout and region defaults start at the brightest 3x3x3
neighbourhood. Every RSM fit snapshot carries ``reciprocal_transform``: the persisted metric's columns for its own axes
(identity columns for a Q-frame RSM, None without a UB), so a lineout's, a slice's and a box's widths reach angstrom
the same way, in the window and in a Batch; xi is never computed in r.l.u.
"""
import json

import numpy as np
import pytest

from tests.core.test_analysis_artifact import (
    _digest, _rsm_execution_attestation, _rsm_frame_provenance, _rsm_q_execution_attestation,
)
from xrd_tools.analysis.fit_snapshot import FitInputKey
from xrd_tools.io.analysis_artifact import (
    ANALYSIS_SCHEMA_VERSION_V2, ANALYSIS_SCHEMA_VERSION_V3, AnalysisArtifactKind, AnalysisArtifactOverwrite, AnalysisArtifactRequest,
    admit_analysis_artifact, analysis_execution_attestation_digest, project_analysis_artifact_result,
    read_analysis_artifact,
)
from xrd_tools.io.nexus import write_rsm
from xrd_tools.io.output_transaction import OutputTransactionCoordinator

UB = np.array([[1.1445, 0.0, 0.03], [0.0, 1.1445, 0.0], [0.0, 0.02, 0.2435]])


def rsm_payload(tmp_path, axes, data, *, name="rsm.nexus", ub=None, frame="hkl"):
    """An admitted RSM result from ``write_rsm``: ``axes`` are three coordinate arrays, ``ub`` a persisted metric."""
    names, units = (("h", "k", "l"), (None, None, None)) if frame == "hkl" else (
        ("qx", "qy", "qz"), ("q_A^-1",) * 3)
    named = tuple((axis_name, np.asarray(values, dtype=float)) for axis_name, values in zip(names, axes))
    projection = project_analysis_artifact_result(kind=AnalysisArtifactKind.RSM, axes=named,
        axis_units=tuple(zip(names, units)), intensity=np.asarray(data, dtype=float),
        sigma=None, coverage=None, normalization=None)
    request_id = _digest(f"fit-1230-{name}")
    from xrd_tools.rsm.coordinate_frame import RSMCoordinateFrame
    if frame == "hkl":  # the v2 HKL branch the RSM fit-window tests use
        provenance = {"schema_version": "rsm-operation-v2-intent"}
        attestation = _rsm_execution_attestation(request_id, projection.result_fingerprint)
    else:  # the closed v3 Cartesian-Q branch (test_analysis_artifact's round trip)
        provenance = _rsm_frame_provenance(RSMCoordinateFrame.Q_SAMPLE_CARTESIAN_XU)
        attestation = _rsm_q_execution_attestation(request_id, projection.result_fingerprint)
    if ub is not None:
        provenance["geometry"] = {"ub": np.asarray(ub).tolist()}
    request = AnalysisArtifactRequest(tmp_path / name, AnalysisArtifactKind.RSM,
        AnalysisArtifactOverwrite.CREATE_NEW, request_id, _digest("source"), _digest("plan"),
        _digest("provenance"), provenance,
        schema_version=ANALYSIS_SCHEMA_VERSION_V2 if frame == "hkl" else ANALYSIS_SCHEMA_VERSION_V3,
        execution_attestation=attestation, execution_attestation_digest=analysis_execution_attestation_digest(
            AnalysisArtifactKind.RSM, attestation, request_fingerprint=request_id))
    coordinate_frame = None if frame == "hkl" else RSMCoordinateFrame.Q_SAMPLE_CARTESIAN_XU
    receipt = admit_analysis_artifact(request, coordinator=OutputTransactionCoordinator()).publish(
        lambda entry: write_rsm(entry, result_projection=projection, provenance=request.provenance_json,
                                bounded_artifact=True, coordinate_frame=coordinate_frame))
    payload = read_analysis_artifact(request.target, expected_receipt=receipt)
    assert json.loads(payload.provenance_json).get("geometry", {}).get("ub") == (
        None if ub is None else np.asarray(ub).tolist())
    return payload


# ---- D1 the brightest spot -----------------------------------------------------------------------------------------

def _volume(shape=(20, 22, 24)):
    data = np.full(shape, 1.0)
    grid = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    data += 300.0 * np.exp(-sum((g - c) ** 2 for g, c in zip(grid, (12, 7, 15))) / (2 * 2.0 ** 2))
    return data


def test_d1_a_broad_peak_beats_a_lone_hot_voxel():
    from xrd_tools.analysis.fit_sources import brightest_spot
    data = _volume()
    data[3, 18, 4] = 5000.0  # a hot pixel's voxel: bright alone, dim as a neighbourhood
    assert brightest_spot(data) == (12, 7, 15)


def test_d1_a_neighbourhood_needs_half_its_voxels_finite():
    from xrd_tools.analysis.fit_sources import brightest_spot
    data = _volume()
    data[1:4, 1:4, 1:4] = np.nan
    data[2, 2, 2] = 10000.0  # one finite voxel in an empty neighbourhood: 1 of 27, not admitted
    # (its NaN neighbours have 16 of 27 finite, but a candidate must itself be finite: HANDOFF item 5)
    assert brightest_spot(data) == (12, 7, 15)
    edge = _volume()
    edge[0, 0, 0] = edge[0, 0, 1] = edge[0, 1, 0] = edge[1, 0, 0] = 10000.0
    edge[1, 1, 1] = edge[0, 1, 1] = edge[1, 0, 1] = edge[1, 1, 0] = 10000.0  # a corner's clipped 2x2x2 neighbourhood
    assert brightest_spot(edge) == (0, 0, 0)


def test_d1_falls_back_to_the_brightest_finite_voxel_and_refuses_an_empty_volume():
    from xrd_tools.analysis.fit_sources import brightest_spot
    sparse = np.full((9, 9, 9), np.nan)
    sparse[1, 2, 3], sparse[6, 6, 6], sparse[4, 4, 8] = 5.0, 9.0, 7.0  # no neighbourhood is half finite
    assert brightest_spot(sparse) == (6, 6, 6)
    with pytest.raises(ValueError, match="^FIT_INPUT_EMPTY"):
        brightest_spot(np.full((5, 5, 5), np.nan))


def test_d1_ties_go_to_the_lowest_flat_index_and_the_payload_owner_matches(tmp_path):
    from xrd_tools.analysis.fit_sources import brightest_spot, rsm_brightest_spot
    flat = np.ones((6, 6, 6))
    assert brightest_spot(flat) == (0, 0, 0)
    data = _volume((16, 18, 20))
    axes = (np.linspace(-1, 1, 16), np.linspace(-0.5, 0.7, 18), np.linspace(0.8, 1.2, 20))
    payload = rsm_payload(tmp_path, axes, data)
    assert rsm_brightest_spot(payload) == brightest_spot(payload.intensity) == (12, 7, 15)


def test_x4_guard_the_fixture_persists_the_metric_the_fit_sources_read(tmp_path):
    """The UB fixture's metric is what ``rsm_reciprocal_transform`` reads (guard: true on da0efc715)."""
    from xrd_tools.analysis.fit_sources import rsm_reciprocal_transform
    axes = (np.linspace(-1, 1, 16), np.linspace(-1, 1, 18), np.linspace(-1, 1, 20))
    data = _volume((16, 18, 20))
    np.testing.assert_allclose(rsm_reciprocal_transform(rsm_payload(tmp_path, axes, data, name="ub.nexus", ub=UB)),
                               UB, rtol=1e-12)
    np.testing.assert_array_equal(rsm_reciprocal_transform(rsm_payload(tmp_path, axes, data, name="q.nexus",
                                                                        frame="q")), np.eye(3))
    assert rsm_reciprocal_transform(rsm_payload(tmp_path, axes, data, name="bare.nexus")) is None


# ---- X4 source side: every RSM fit snapshot carries its axes' metric columns ----------------------------------------

def _sources(tmp_path, **options):
    axes = (np.linspace(-1, 1, 16), np.linspace(-1, 1, 18), np.linspace(-1, 1, 20))
    payload = rsm_payload(tmp_path, axes, _volume((16, 18, 20)), **options)
    return payload, FitInputKey("fit", payload.inspection.path, payload.result_fingerprint, 1)


@pytest.mark.parametrize("axis", ["h", "k", "l"])
def test_x4_an_hkl_lineout_carries_its_axis_column(tmp_path, axis):
    from xrd_tools.analysis.fit_sources import rsm_lineout_snapshot
    payload, key = _sources(tmp_path, ub=UB)
    snapshot = rsm_lineout_snapshot(payload, key, axis=axis, centre=(0.2, -0.3, 0.4), width=(0.5, 0.5, 0.5))
    np.testing.assert_allclose(snapshot.reciprocal_transform, UB[:, ["hkl".index(axis)]], rtol=1e-12)


def test_x4_slices_and_boxes_carry_their_axes_columns_and_a_slice_takes_a_plane_by_coordinate(tmp_path):
    from xrd_tools.analysis.fit_sources import rsm_region_snapshot
    payload, key = _sources(tmp_path, ub=UB)
    bounds = (("h", (-0.5, 0.5)), ("k", (-0.5, 0.6)), ("l", (-0.4, 0.4)))
    box = rsm_region_snapshot(payload, key, bounds=bounds)
    np.testing.assert_allclose(box.reciprocal_transform, UB, rtol=1e-12)
    k = dict(payload.axes)["k"]
    by_index = rsm_region_snapshot(payload, key, bounds=bounds, plane="k", index=11)
    by_coordinate = rsm_region_snapshot(payload, key, bounds=bounds, plane="k",
                                        coordinate=float(k[11]) + 0.4 * float(k[12] - k[11]))
    np.testing.assert_allclose(by_index.reciprocal_transform, UB[:, [0, 2]], rtol=1e-12)
    np.testing.assert_array_equal(by_coordinate.values, by_index.values)  # the nearest plane
    with pytest.raises(ValueError, match="^FIT_SLICE_INDEX_INVALID"):
        rsm_region_snapshot(payload, key, bounds=bounds, plane="k", coordinate=5.0)  # beyond the recorded axis


def test_x4_a_q_frame_carries_identity_columns_and_an_hkl_rsm_without_a_ub_carries_none(tmp_path):
    from xrd_tools.analysis.fit_sources import rsm_lineout_snapshot, rsm_region_snapshot
    q, q_key = _sources(tmp_path, name="q.nexus", frame="q")
    bare, bare_key = _sources(tmp_path, name="bare.nexus")
    lineout = rsm_lineout_snapshot(q, q_key, axis="qz", centre=(0.0, 0.0, 0.0), width=(0.5, 0.5, 0.5))
    np.testing.assert_array_equal(lineout.reciprocal_transform, np.eye(3)[:, [2]])
    assert rsm_lineout_snapshot(bare, bare_key, axis="l", centre=(0.0, 0.0, 0.0),
                                width=(0.5, 0.5, 0.5)).reciprocal_transform is None
    assert rsm_region_snapshot(bare, bare_key, bounds=(("h", (-0.5, 0.5)), ("k", (-0.5, 0.5)),
                                                       ("l", (-0.5, 0.5)))).reciprocal_transform is None


def test_d1_a_plane_uses_its_3x3_neighbourhoods():
    from xrd_tools.analysis.fit_sources import brightest_spot
    plane = _volume()[:, :, 15]  # through the peak
    plane[17, 2] = 1500.0  # brighter than the peak alone, dimmer as a 3x3 mean (about 167 against 255)
    assert brightest_spot(plane) == (12, 7)


# ---- Codex review 1 residual rows (F1, F6): each snapshot states its own metric, and why it has none -----------------

@pytest.mark.parametrize("ub,reason", [(UB, ""), (None, "RECIPROCAL_TRANSFORM_REQUIRED"),
                                       (np.zeros((3, 3)), "RECIPROCAL_TRANSFORM_INVALID")])
def test_x4_a_missing_or_malformed_ub_keeps_the_native_snapshot_and_names_the_reason(tmp_path, ub, reason):
    """A malformed recorded UB never refuses a native lineout or slice (review 1 F6): the snapshot carries no metric and
    names why, so xi is unavailable while the native fit still runs."""
    from xrd_tools.analysis.fit_sources import rsm_lineout_snapshot, rsm_region_snapshot
    payload, key = _sources(tmp_path, ub=ub)
    bounds = (("h", (-0.5, 0.5)), ("k", (-0.5, 0.6)), ("l", (-0.4, 0.4)))
    snapshots = (rsm_lineout_snapshot(payload, key, axis="h", centre=(0.2, -0.3, 0.4), width=(0.5, 0.5, 0.5)),
                 rsm_region_snapshot(payload, key, bounds=bounds, plane="k", index=11),
                 rsm_region_snapshot(payload, key, bounds=bounds))
    for snapshot in snapshots:
        assert snapshot.values.size
        assert (snapshot.reciprocal_transform is None) == bool(reason)
        assert snapshot.reciprocal_reason.startswith(reason) if reason else snapshot.reciprocal_reason == ""


def test_x4_replay_uses_each_snapshots_own_metric_and_the_recipes_only_for_a_snapshot_that_states_none(tmp_path):
    """Review 1 F1: a recipe's explicit transform is the fallback for a legacy sidecar whose snapshot states nothing; a
    snapshot that states its metric, or why it has none, is replayed with that."""
    from dataclasses import replace
    from xrd_tools.analysis.fit_sources import rsm_region_snapshot
    from xrd_tools.notebooks.inputs import SourceReference
    from xrd_tools.notebooks.recipe import FitNotebookRecipe, analyze_recipe_snapshot
    with_ub, key = _sources(tmp_path, name="ub.nexus", ub=UB)
    bare, bare_key = _sources(tmp_path, name="bare.nexus")
    bounds = (("h", (-1.0, 1.0)), ("k", (-1.0, 1.0)), ("l", (-1.0, 1.0)))
    reference = SourceReference(with_ub.inspection.path, "rsm_region", "fit", with_ub.result_fingerprint,
                                with_ub.inspection.request_fingerprint, selection=(("bounds", bounds),))
    recipe = FitNotebookRecipe("region3d", reference, settings=(("background", "constant"),),
                               reciprocal_transform=tuple(map(tuple, UB.tolist())))
    stated = rsm_region_snapshot(with_ub, key, bounds=bounds)
    absent = rsm_region_snapshot(bare, bare_key, bounds=bounds)
    legacy = replace(absent, reciprocal_reason="")  # a sidecar written before the metric was recorded states nothing
    assert "p0.xi_1" in analyze_recipe_snapshot(recipe, stated, data_root=tmp_path).params
    assert not any(name.startswith("p0.xi_") for name in analyze_recipe_snapshot(recipe, absent,
                                                                                 data_root=tmp_path).params)
    assert "p0.xi_1" in analyze_recipe_snapshot(recipe, legacy, data_root=tmp_path).params


def test_a_recorded_invalid_metric_stays_invalid_in_native_notebook_replay(tmp_path):
    from xrd_tools.notebooks import FitNotebookRecipe, SourceReference, run_recipe

    payload, _key = _sources(tmp_path, ub=np.zeros((3, 3)))
    bounds = tuple((name, (float(axis[0]), float(axis[-1]))) for name, axis in payload.axes)
    reference = SourceReference(payload.inspection.path, "rsm_region", "invalid UB", payload.result_fingerprint,
                                payload.inspection.request_fingerprint, selection=(("bounds", bounds),))
    recipe = FitNotebookRecipe("region3d", reference, settings=(("background", "constant"),), orthonormal=True)
    outcome = run_recipe(recipe, bundle_root=tmp_path)
    assert outcome.ok, outcome.message
    assert outcome.result.payload.physical_reason.startswith("RECIPROCAL_TRANSFORM_INVALID")
    assert not any(".xi_" in name for name in outcome.params)
