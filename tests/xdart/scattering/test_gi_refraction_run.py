"""GI-CORRECTIONS-1222 stage 4 (C3): R5 (never twice) and I6's refracted half through the real Int Run and Reintegrate.

A refracted Run records the refraction convention and each output's coordinates, writes no sigma for its refracted
total-q profile, and Reintegrate rebuilds from raw to the same numbers (refraction exists only while reducing raw
frames). Reintegrate may change a measured exit-angle output to refracted q: the reopened file shows the selected
output's new applied state with the common record and the sibling output unchanged.
"""
from __future__ import annotations

from tests.core.test_gi_record import same_rows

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
    assert same_rows([after["record"].row(label) for label in before["labels"]],
                     [before["record"].row(label) for label in before["labels"]])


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
    assert same_rows([after["record"].row(label) for label in before["labels"]],
                     [before["record"].row(label) for label in before["labels"]])
    assert after["axis_1d"] != before["axis_1d"]  # the selected output's axis is now q


def test_i8_an_exported_notebook_replays_a_refracted_run(tmp_path):
    """F: the exported notebook carries the refracting spec, and its replay's record columns, applied state and 1-D
    numbers equal the GUI Run's."""
    from tests.xdart.scattering.test_gi_corrections_replay import _exported_replay, _gui_run, _series
    from tests.xdart.scattering.test_gi_corrections_replay import _intent as _replay_intent
    from xrd_tools.corrections.grazing import GICorrections
    from xrd_tools.io import open_scan
    from xrd_tools.io.gi_record import read_applied_state, read_gi_record
    raw = _series(tmp_path)
    spec = _refracting_spec()
    intent = _replay_intent(tmp_path, raw, spec, processing_mode="Int 1D")
    _gui_run(tmp_path, raw, intent)
    (gui,) = sorted((tmp_path / "processed").rglob("*.nexus"))
    outputs, configuration = _exported_replay(intent, raw, "jupyter", tmp_path)
    assert GICorrections.from_dict(configuration["intent"]["gi_corrections"]) == spec
    (replay,) = outputs
    with h5py.File(gui, "r") as a, h5py.File(replay, "r") as b:
        first, second = read_gi_record(a["entry"]), read_gi_record(b["entry"])
        assert first.spec == second.spec and first.header == second.header
        for column in first.columns:
            np.testing.assert_array_equal(first.columns[column], second.columns[column], err_msg=column)
        assert read_applied_state(a["entry/integrated_1d"]) == read_applied_state(b["entry/integrated_1d"])
    expected, actual = open_scan(gui), open_scan(replay)
    for label in expected.frame_indices:
        np.testing.assert_array_equal(expected.get_1d(label).intensity, actual.get_1d(label).intensity)


def test_a_refracted_auto_run_appends_on_its_grid_without_sigma(tmp_path, monkeypatch):
    """F: a refracted Int 1-D Run on an automatic q range with an error model writes no sigma; an Append of a frame at
    the same incidence adopts its saved grid, grows the record, and still writes no sigma."""
    from xrd_tools.io.gi_record import read_gi_record
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.15, 0.2)):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)

    def run(mode, request):
        intent = _intent(tmp_path, raw, _refracting_spec(), mode=mode)
        intent.bai_1d_args = {key: value for key, value in intent.bai_1d_args.items() if key != "radial_range"}
        intent.bai_1d_args["error_model"] = "poisson"
        executor, identity, events = _run_to_terminal(intent, request_value=request)
        executor.close(identity)
        assert [event.kind.name for event in events if event.kind in _TERMINAL] == ["FINISHED"], _said(events)
        (path,) = sorted((tmp_path / "processed").rglob("scanA*.nexus"))
        with h5py.File(path, "r") as handle:
            entry = handle["entry"]
            from xrd_tools.io.schema import SCHEMA_VERSION_ATTR, integrated_axis_names
            axis_name = integrated_axis_names(int(entry.attrs[SCHEMA_VERSION_ATTR]))[0]
            return (tuple(int(v) for v in entry["integrated_1d/frame_index"][()]), "sigma" in entry["integrated_1d"],
                    np.asarray(entry[f"integrated_1d/{axis_name}"][()]), read_gi_record(entry))
    labels, sigma, axis, record = run("Overwrite", 93)
    assert len(labels) == 2 and sigma is False and axis is not None
    _frame(raw, "scanA", 2, theta=0.2, energy_kev=10.0)
    grown, sigma_after, axis_after, record_after = run("Append", 94)
    assert len(grown) == 3 and sigma_after is False
    np.testing.assert_array_equal(axis_after, axis)
    assert record_after.header == record.header and len(record_after.labels) == 3
