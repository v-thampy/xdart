"""GI-CORRECTIONS-1222 stage 4 (C3): R5 (never twice) and I6's refracted half through the real Int Run and Reintegrate.

A refracted Run records the refraction convention and each output's coordinates, writes no sigma for its refracted
total-q profile, and Reintegrate rebuilds from raw to the same numbers (refraction exists only while reducing raw
frames). Reintegrate may change a measured exit-angle output to refracted q: the reopened file shows the selected
output's new applied state with the common record and the sibling output unchanged.
"""
from __future__ import annotations

import json
from dataclasses import replace

import h5py
import numpy as np

from tests.xdart.scattering.test_gi_corrections_run import _frame, _intent, _said, _spec
from tests.xdart.scattering.test_p1b_output_graph import _TERMINAL, _run_to_terminal

THETAS = (0.15, 0.2, 0.25)


def _refracting_spec():
    from xrd_tools.corrections.grazing import GICorrections
    base = _spec()
    return GICorrections(film=base.film, film_thickness_m=base.film_thickness_m, substrate=base.substrate,
                         footprint=base.footprint, fresnel=base.fresnel, absorption=base.absorption, refraction=True)


def _corrected_run(tmp_path, monkeypatch, *, mode_1d, mode_2d, request, error_model=None):
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate(THETAS):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
    intent = _intent(tmp_path, raw, _refracting_spec(), mode="Overwrite")
    intent.processing_mode = "Int 2D"
    intent.gi = replace(intent.gi, mode_1d=mode_1d, mode_2d=mode_2d)
    if mode_1d == "exit_angle":
        intent.bai_1d_args = {**intent.bai_1d_args, "radial_range": (0.0, 4.0), "unit": "q_A^-1"}
    if error_model is not None:
        intent.bai_1d_args = {**intent.bai_1d_args, "error_model": error_model}
    executor, identity, events = _run_to_terminal(intent, request_value=request)
    executor.close(identity)
    assert [event.kind.name for event in events if event.kind in _TERMINAL] == ["FINISHED"], _said(events)
    return raw, intent, sorted((tmp_path / "processed").rglob("scanA*int2d*.nexus"))[0]


def _snapshot(path):
    from xrd_tools.io.gi_record import read_applied_state, read_gi_record
    with h5py.File(path, "r") as handle:
        entry = handle["entry"]
        return {
            "labels": tuple(int(v) for v in entry["integrated_1d/frame_index"][()]),
            "record": read_gi_record(entry),
            "applied": {name: read_applied_state(entry[f"integrated_{name}"]) for name in ("1d", "2d")},
            "1d": np.asarray(entry["integrated_1d/intensity"][()]),
            "2d": np.asarray(entry["integrated_2d/intensity"][()]),
            "sigma_1d": "sigma" in entry["integrated_1d"],
            "axis_1d": {key: entry["integrated_1d"][key].attrs.get("units") for key in entry["integrated_1d"]
                        if key not in {"intensity", "frame_index", "sigma"}},
        }


def _reintegrate(raw, intent, artifact, labels):
    from xdart.gui.tabs.scattering.page import ScatteringWorkspace
    from xrd_tools.io.output_transaction import capture_target_snapshot
    from xrd_tools.reduction import ReintegrateSuccessorPlan, run_reintegrate_successor
    result = run_reintegrate_successor(ReintegrateSuccessorPlan.from_artifact(
        artifact, entry="entry", dimension="1d", source_root=str(raw),
        expected_target_snapshot=capture_target_snapshot(artifact), expected_labels=labels,
        preparation=ScatteringWorkspace._reintegrate_preparation(intent, "1d")))
    assert result.disposition == "COMMITTED", result
    return result.output_artifact


def test_r5_a_refracted_run_records_it_once_and_reintegrate_rebuilds_it_from_raw(tmp_path, monkeypatch):
    """F: the record states the refraction convention, each output records refracted coordinates, the refracted
    total-q profile writes no sigma although an error model was asked (the predicate's rule), and Reintegrate's
    replay from raw equals the Run within 1e-6 with the same record and applied states (no second refraction)."""
    from xrd_tools.corrections.grazing import GI_REFRACTION_CONVENTION
    raw, intent, artifact = _corrected_run(tmp_path, monkeypatch, mode_1d="q_total", mode_2d="q_chi", request=91,
                                           error_model="poisson")
    before = _snapshot(artifact)
    assert json.loads(before["record"].header["conventions"])["refraction"] == GI_REFRACTION_CONVENTION
    for name in ("1d", "2d"):
        assert before["applied"][name]["coordinates"] == "refracted"
        assert before["applied"][name]["refraction"] == "applied" and before["applied"][name]["horizon"] == "applied"
    assert before["sigma_1d"] is False
    after = _snapshot(_reintegrate(raw, intent, artifact, before["labels"]))
    np.testing.assert_allclose(after["1d"], before["1d"], rtol=1e-6, equal_nan=True)
    np.testing.assert_array_equal(after["2d"], before["2d"])
    assert after["applied"] == before["applied"] and after["sigma_1d"] is False
    assert after["record"].header == before["record"].header
    assert [after["record"].row(label) for label in before["labels"]] == [
        before["record"].row(label) for label in before["labels"]]


def test_i6_reintegrate_changes_measured_exit_angles_to_refracted_q(tmp_path, monkeypatch):
    """F (I6's refracted half): a Run's measured exit-angle 1-D output, reintegrated as total q, reopens with the
    selected output's refracted applied state and its q axis; the common record and the 2-D sibling are unchanged."""
    raw, intent, artifact = _corrected_run(tmp_path, monkeypatch, mode_1d="exit_angle", mode_2d="qip_qoop",
                                           request=92)
    before = _snapshot(artifact)
    assert before["applied"]["1d"]["coordinates"] == "measured angles; refraction not applied"
    assert before["applied"]["1d"]["refraction"] == "inapplicable"
    assert before["applied"]["2d"]["coordinates"] == "refracted"
    changed = replace(intent, gi=replace(intent.gi, mode_1d="q_total"))
    changed.bai_1d_args = {**intent.bai_1d_args, "radial_range": (0.5, 3.0)}
    after = _snapshot(_reintegrate(raw, changed, artifact, before["labels"]))
    assert after["applied"]["1d"]["coordinates"] == "refracted" and after["applied"]["1d"]["refraction"] == "applied"
    assert after["applied"]["2d"] == before["applied"]["2d"]
    np.testing.assert_array_equal(after["2d"], before["2d"])
    assert after["record"].header == before["record"].header
    assert [after["record"].row(label) for label in before["labels"]] == [
        before["record"].row(label) for label in before["labels"]]
    assert after["axis_1d"] != before["axis_1d"]  # the selected output's axis is now q
