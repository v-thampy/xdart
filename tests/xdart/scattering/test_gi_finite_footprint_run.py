"""GI-CORRECTIONS-1222 stage 3 (C2b), F3: a finite footprint is recorded and replayed.

A Run with a finite Gaussian footprint and the film optics records the finite model and each frame's finite factor;
Reintegrate replays its 1-D dimension from raw within 1e-6 under the saved record, and an exported notebook replays the
Run with equal record columns and equal numbers (as I6 and I8 do for the unbounded footprint).
"""
from __future__ import annotations

from tests.core.test_gi_record import same_rows

import math

import h5py
import numpy as np
import pytest

from tests.xdart.scattering.test_gi_corrections_run import _frame, _intent, _record, _run, _said, _spec
from tests.xdart.scattering.test_p1b_output_graph import _TERMINAL, _run_to_terminal

THETAS = (0.15, 0.2, 0.25)


def _finite_spec():
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    base = _spec()
    return GICorrections(film=base.film, film_thickness_m=base.film_thickness_m, substrate=base.substrate,
                         footprint=Footprint("finite", beam_height_m=100e-6, sample_length_m=10e-3,
                                             profile="gaussian"),
                         fresnel=base.fresnel, absorption=base.absorption)


def test_f3_reintegrate_replays_a_finite_footprint_run(tmp_path, monkeypatch):
    """F3: the record holds the finite model and, per frame, its factor at the recorded incidence (below the unbounded
    one); Reintegrate's 1-D replay equals the Run's within 1e-6 and keeps the record."""
    from xdart.gui.tabs.scattering.page import ScatteringWorkspace
    from xrd_tools.io.gi_record import read_gi_record
    from xrd_tools.io.output_transaction import capture_target_snapshot
    from xrd_tools.reduction import ReintegrateSuccessorPlan, run_reintegrate_successor
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate(THETAS):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
    spec = _finite_spec()
    intent = _intent(tmp_path, raw, spec, mode="Overwrite")
    intent.processing_mode = "Int 2D"
    executor, identity, events = _run_to_terminal(intent, request_value=71)
    executor.close(identity)
    assert [event.kind.name for event in events if event.kind in _TERMINAL] == ["FINISHED"], _said(events)
    artifact = sorted((tmp_path / "processed").rglob("scanA*int2d*.nexus"))[0]
    with h5py.File(artifact, "r") as handle:
        entry = handle["entry"]
        labels = tuple(int(v) for v in entry["integrated_1d/frame_index"][()])
        before = np.asarray(entry["integrated_1d/intensity"][()])
        record = read_gi_record(entry)
    assert record.spec.footprint == spec.footprint
    for label in labels:
        row = record.row(label)
        incidence = math.radians(row["incidence"])
        assert row["footprint"] == pytest.approx(spec.footprint.factor(incidence), rel=1e-12)
        assert row["footprint"] < 1.0 / math.sin(incidence)
    result = run_reintegrate_successor(ReintegrateSuccessorPlan.from_artifact(
        artifact, entry="entry", dimension="1d", source_root=str(raw),
        expected_target_snapshot=capture_target_snapshot(artifact), expected_labels=labels,
        preparation=ScatteringWorkspace._reintegrate_preparation(intent, "1d")))
    assert result.disposition == "COMMITTED", result
    with h5py.File(result.output_artifact, "r") as handle:
        entry = handle["entry"]
        np.testing.assert_allclose(np.asarray(entry["integrated_1d/intensity"][()]), before, rtol=1e-6,
                                   equal_nan=True)
        replayed = read_gi_record(entry)
    assert replayed.header == record.header and replayed.labels == record.labels
    assert same_rows([replayed.row(label) for label in labels], [record.row(label) for label in labels])


def _inactive_spec():
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    return GICorrections(footprint=Footprint("unbounded", beam_height_m=5e-5, sample_length_m=0.02, profile="gaussian"))


@pytest.mark.parametrize("which", ["finite", "inactive"])
def test_f3_an_exported_notebook_replays_a_finite_footprint_run(tmp_path, which):
    """F3: the exported notebook carries the authored spec (inactive finite values included) and its replay's record
    columns and 1-D numbers equal the GUI Run's."""
    from tests.xdart.scattering.test_gi_corrections_replay import _exported_replay, _gui_run, _series
    from tests.xdart.scattering.test_gi_corrections_replay import _intent as _replay_intent
    from xrd_tools.corrections.grazing import GICorrections
    from xrd_tools.io import open_scan
    from xrd_tools.io.gi_record import read_gi_record
    raw = _series(tmp_path)
    spec = _finite_spec() if which == "finite" else _inactive_spec()
    intent = _replay_intent(tmp_path, raw, spec, processing_mode="Int 1D")
    _gui_run(tmp_path, raw, intent)
    (gui,) = sorted((tmp_path / "processed").rglob("*.nexus"))
    outputs, configuration = _exported_replay(intent, raw, "jupyter", tmp_path)
    assert GICorrections.from_dict(configuration["intent"]["gi_corrections"]) == spec
    (replay,) = outputs
    with h5py.File(gui, "r") as a, h5py.File(replay, "r") as b:
        first, second = read_gi_record(a["entry"]), read_gi_record(b["entry"])
        assert first.spec == second.spec and first.spec.unbound() == spec.effective()  # the record binds it
        for column in first.columns:
            np.testing.assert_array_equal(first.columns[column], second.columns[column], err_msg=column)
    expected, actual = open_scan(gui), open_scan(replay)
    assert tuple(expected.frame_indices) == tuple(actual.frame_indices)
    for label in expected.frame_indices:
        np.testing.assert_array_equal(expected.get_1d(label).intensity, actual.get_1d(label).intensity)



def test_f3_inactive_finite_values_stay_out_of_the_record_and_its_append(tmp_path):
    """F (DESIGN §5): a Run whose Unbounded footprint keeps inactive finite values records plain Unbounded, and an
    Append whose inactive values were edited is the same science: admitted, the record grown with the same spec."""
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.15, 0.2)):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
    terminal, events = _run(tmp_path, raw, _inactive_spec(), mode="Overwrite", request=81)
    assert terminal.kind.name == "FINISHED", _said(events)
    record, labels, _path = _record(tmp_path, "scanA")
    assert record.spec == GICorrections(footprint=Footprint("unbounded")) and len(labels) == 2
    _frame(raw, "scanA", 2, theta=0.25, energy_kev=10.0)
    edited = GICorrections(footprint=Footprint("unbounded", beam_height_m=7e-5, sample_length_m=0.03))
    terminal, events = _run(tmp_path, raw, edited, mode="Append", request=82)
    assert terminal.kind.name == "FINISHED", _said(events)
    grown, grown_labels, _path = _record(tmp_path, "scanA")
    assert len(grown_labels) == 3 and grown.spec == record.spec
