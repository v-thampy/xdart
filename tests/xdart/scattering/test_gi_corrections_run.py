"""GI-CORRECTIONS-1222 stage 2b-2b: GI corrections through the real Int Run (StandardRunExecutor), per target.

Frozen oracle rows (DESIGN.md v2.1, section 10), their record halves: O6 (the acquisition-default typed reference
energy binds once per target from its admitted energy and persists: two directory targets, the same authored default,
different energies, distinct bindings) and L1 (Append: an equal spec appends new rows only and keeps the saved prefix
and its binding; all-saved coverage is renewed for both targets; a changed spec or energy policy refuses even when
every frame is saved).
"""
from __future__ import annotations

from tests.core.test_gi_record import same_rows

from dataclasses import replace
from pathlib import Path

import fabio
import h5py
import numpy as np
import pytest

from tests.xdart.scattering.test_p1b_output_graph import _TERMINAL, _run_to_terminal
from xrd_tools.session.run_configuration import GIIntent, RunIntent
from xrd_tools.sources.selection import DirectorySourceSpec

SHAPE = (195, 487)
CXRO_SI = (4.88892465e-06, 7.37899413e-08)
CXRO_HFO2 = (1.51052745e-05, 1.90960441e-06)


def _poni(tmp_path: Path) -> Path:
    path = tmp_path / "cal.poni"
    path.write_text("poni_version: 2\nDetector: Pilatus100k\nDetector_config: {}\nDistance: 0.15\nPoni1: 0.012\n"
                    "Poni2: 0.04\nRot1: 0.0\nRot2: 0.0\nRot3: 0.0\nWavelength: 1.0e-10\n")
    return path


def _frame(raw: Path, stem: str, k: int, *, theta: float, energy_kev: float) -> None:
    (raw / f"{stem}_{k:04d}.txt").write_text(
        # the txt sidecar's Motors section is one line of comma-separated pairs
        f"# Counters\nI0 = {1000 + k}\n# Motors\nth = {theta}, energy = {energy_kev}\n"
        "User: energy, time: Mon Jan 15 10:30:00 2024  # Temp\n")
    rng = np.random.default_rng(k + 31 * len(stem))
    target = raw / f"{stem}_{k:04d}.tif"
    partial = target.with_suffix(".part")
    fabio.tifimage.TifImage(data=(rng.poisson(60, SHAPE) + 5).astype(np.uint16)).write(str(partial))
    partial.replace(target)


def _spec(*, policy="acquisition", delta=CXRO_HFO2[0]):
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    from xrd_tools.corrections.optics import OpticalMaterial
    reference = None if policy == "acquisition" else 10000.0
    return GICorrections(
        film=OpticalMaterial(delta=delta, beta=CXRO_HFO2[1], reference_energy_eV=reference, energy_policy=policy),
        film_thickness_m=20e-9,
        substrate=OpticalMaterial(delta=CXRO_SI[0], beta=CXRO_SI[1], reference_energy_eV=reference,
                                  energy_policy=policy),
        footprint=Footprint("unbounded"), fresnel=True, absorption=True)


def _intent(tmp_path: Path, raw: Path, spec, *, mode: str) -> RunIntent:
    return RunIntent(
        source_spec=DirectorySourceSpec(raw, suffixes=(".tif",), metadata_format="txt"),
        poni_file=str(_poni(tmp_path)), project_root=str(raw), save_path=str(tmp_path / "processed"),
        output_mode=mode, processing_mode="Int 1D", live_mode=False, max_cores=1,
        # |q| on a fixed range: its axis is the requested one. A GI 1-D axis the GI freeze computes (q_oop) is
        # re-frozen by an Append's own frames and cannot join the saved stack (pre-existing, corrections or not)
        bai_1d_args={"npt": 40, "method": "numpy", "unit": "q_A^-1", "radial_range": (0.5, 3.0)},
        bai_2d_args={"npt_rad": 30, "npt_azim": 24, "method": "numpy"},
        gi=GIIntent(enabled=True, incidence_motor="th", mode_1d="q_total", mode_2d="qip_qoop"),
        **({} if spec is None else {"gi_corrections": spec}))


def _run(tmp_path: Path, raw: Path, spec, *, mode: str, request: int):
    executor, identity, events = _run_to_terminal(_intent(tmp_path, raw, spec, mode=mode), request_value=request)
    executor.close(identity)
    terminal = [event for event in events if event.kind in _TERMINAL][-1]
    return terminal, events


def _record(tmp_path: Path, stem: str):
    from xrd_tools.io.gi_record import read_gi_record
    outputs = sorted((tmp_path / "processed").rglob(f"{stem}*.nexus"))
    assert len(outputs) == 1, outputs
    with h5py.File(outputs[0], "r") as handle:
        entry = handle["entry"]
        labels = tuple(int(v) for v in entry["integrated_1d/frame_index"][()])
        return read_gi_record(entry), labels, outputs[0]


def test_o6_two_targets_bind_the_default_to_their_own_energies(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.15, 0.2)):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
        _frame(raw, "scanB", k, theta=theta, energy_kev=11.0)
    terminal, events = _run(tmp_path, raw, _spec(), mode="Overwrite", request=1)
    assert terminal.kind.name == "FINISHED", [getattr(event, "detail", None) for event in events][-6:]
    a, labels_a, _ = _record(tmp_path, "scanA")
    b, labels_b, _ = _record(tmp_path, "scanB")
    assert a.labels == labels_a and b.labels == labels_b
    assert a.spec.film.reference_energy_eV == pytest.approx(10000.0)
    assert b.spec.film.reference_energy_eV == pytest.approx(11000.0)
    assert a.spec.unbound() == b.spec.unbound() == _spec()


def _two_targets(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.15, 0.2)):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
        _frame(raw, "scanB", k, theta=theta, energy_kev=11.0)
    return raw


def _said(events) -> str:
    return " ".join(str(getattr(event, "detail", "") or "") + " " + " ".join(getattr(event, "warnings", ()) or ())
                    for event in events)


def test_l1_an_equal_spec_rewrites_nothing_and_appends_only_new_rows(tmp_path):
    raw = _two_targets(tmp_path)
    terminal, _events = _run(tmp_path, raw, _spec(), mode="Overwrite", request=11)
    assert terminal.kind.name == "FINISHED"
    first_a, _labels, path_a = _record(tmp_path, "scanA")
    first_b, _labels, path_b = _record(tmp_path, "scanB")
    saved_a, saved_b = path_a.read_bytes(), path_b.read_bytes()
    # every frame saved: nothing is rewritten (a GI directory Run admits the full way: its descriptors are eager)
    terminal, events = _run(tmp_path, raw, _spec(), mode="Append", request=12)
    assert terminal.kind.name == "FINISHED", _said(events)
    assert path_a.read_bytes() == saved_a and path_b.read_bytes() == saved_b
    # a new frame: appended alone, under the target's saved binding; the saved prefix keeps its labels and values
    _frame(raw, "scanA", 2, theta=0.25, energy_kev=10.0)
    terminal, events = _run(tmp_path, raw, _spec(), mode="Append", request=13)
    assert terminal.kind.name == "FINISHED", _said(events)
    grown, labels, _path = _record(tmp_path, "scanA")
    new = tuple(label for label in labels if label not in first_a.labels)
    assert grown.labels == labels and len(new) == 1 and labels[:2] == first_a.labels
    assert grown.spec == first_a.spec and grown.spec.film.reference_energy_eV == pytest.approx(10000.0)
    assert same_rows([grown.row(label) for label in first_a.labels], [first_a.row(label) for label in first_a.labels])
    assert grown.row(new[0])["theta"] == 0.25
    assert path_b.read_bytes() == saved_b and _record(tmp_path, "scanB")[0].spec == first_b.spec


def test_l1_a_changed_spec_or_energy_policy_refuses_even_when_all_saved(tmp_path):
    raw = _two_targets(tmp_path)
    terminal, _events = _run(tmp_path, raw, _spec(), mode="Overwrite", request=21)
    assert terminal.kind.name == "FINISHED"
    paths = [_record(tmp_path, stem)[2] for stem in ("scanA", "scanB")]
    saved = [path.read_bytes() for path in paths]
    for request, changed in ((22, _spec(delta=1.6e-5)), (23, _spec(policy="literal"))):
        _terminal, events = _run(tmp_path, raw, changed, mode="Append", request=request)
        assert "different integration settings" in _said(events), _said(events)
        assert [path.read_bytes() for path in paths] == saved


def test_l1_a_corrected_output_without_its_record_refuses_to_append(tmp_path):
    """No row is published against a binding the target cannot vouch for: results that carry an applied GI state
    without the record that binds it refuse, naming the fix; the other target appends as usual."""
    from xrd_tools.io.gi_record import GI_RECORD_GROUP
    raw = _two_targets(tmp_path)
    assert _run(tmp_path, raw, _spec(), mode="Overwrite", request=31)[0].kind.name == "FINISHED"
    path_a = _record(tmp_path, "scanA")[2]
    with h5py.File(path_a, "r+") as handle:
        del handle["entry"][GI_RECORD_GROUP]
    damaged = path_a.read_bytes()
    _frame(raw, "scanA", 2, theta=0.25, energy_kev=10.0)
    _frame(raw, "scanB", 2, theta=0.25, energy_kev=11.0)
    _terminal, events = _run(tmp_path, raw, _spec(), mode="Append", request=32)
    assert "GI correction record is missing" in _said(events), _said(events)
    assert path_a.read_bytes() == damaged
    grown, labels, _path = _record(tmp_path, "scanB")
    assert len(labels) == 3 and grown.labels == labels


@pytest.mark.parametrize("incidence", ["Manual", "th"])
def test_i6_reintegrate_replays_a_corrected_run_and_keeps_its_record(tmp_path, monkeypatch, incidence):
    """I6 (its stage-2 half; the refracted mode change is stage 4): Reintegrate replays a corrected constant-energy
    Run's 1-D dimension from raw under the output's saved binding: equal to the Run's own 1-D result, its applied state
    recreated with the dimension, the common GI record and the 2-D dimension preserved."""
    from xdart.gui.tabs.scattering.page import ScatteringWorkspace
    from xrd_tools.io import gi_record
    from xrd_tools.io.gi_record import GI_APPLIED_ATTR, GI_RECORD_GROUP, read_gi_record
    from xrd_tools.io.output_transaction import capture_target_snapshot
    from xrd_tools.reduction import ReintegrateSuccessorPlan, run_reintegrate_successor
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.15, 0.2, 0.25)):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
    intent = _intent(tmp_path, raw, _spec(), mode="Overwrite")
    intent.processing_mode = "Int 2D"
    if incidence == "Manual":
        intent.gi = replace(intent.gi, incidence_motor="Manual", th_val=0.2)
    # the motor angles are Combi4's, which a float32 scan column cannot hold exactly
    executor, identity, events = _run_to_terminal(intent, request_value=61 if incidence == "Manual" else 62)
    executor.close(identity)
    assert [event.kind.name for event in events if event.kind in _TERMINAL] == ["FINISHED"], _said(events)
    artifact = sorted((tmp_path / "processed").rglob("scanA*int2d*.nexus"))[0]
    with h5py.File(artifact, "r") as handle:
        entry = handle["entry"]
        labels = tuple(int(v) for v in entry["integrated_1d/frame_index"][()])
        before = {name: np.asarray(entry[f"integrated_{name}/intensity"][()]) for name in ("1d", "2d")}
        applied = {name: entry[f"integrated_{name}"].attrs[GI_APPLIED_ATTR] for name in ("1d", "2d")}
        record = read_gi_record(entry)
    plan = ReintegrateSuccessorPlan.from_artifact(
        artifact, entry="entry", dimension="1d", source_root=str(raw),
        expected_target_snapshot=capture_target_snapshot(artifact), expected_labels=labels,
        preparation=ScatteringWorkspace._reintegrate_preparation(intent, "1d"))

    class NoScanLabels(tuple):
        def __contains__(self, label):
            raise AssertionError(f"replay scanned the GI record for label {label}")

        def index(self, label, *args):
            raise AssertionError(f"replay scanned the GI record for the position of label {label}")

    def read_without_label_scans(entry):
        saved = read_gi_record(entry)
        return None if saved is None else replace(saved, labels=NoScanLabels(saved.labels))

    monkeypatch.setattr(gi_record, "read_gi_record", read_without_label_scans)
    result = run_reintegrate_successor(plan)
    assert result.disposition == "COMMITTED", result
    with h5py.File(result.output_artifact, "r") as handle:
        entry = handle["entry"]
        np.testing.assert_allclose(np.asarray(entry["integrated_1d/intensity"][()]), before["1d"], rtol=1e-6,
                                   equal_nan=True)
        np.testing.assert_array_equal(np.asarray(entry["integrated_2d/intensity"][()]), before["2d"])
        assert {name: entry[f"integrated_{name}"].attrs[GI_APPLIED_ATTR] for name in ("1d", "2d")} == applied
        replayed = read_gi_record(entry)
        assert GI_RECORD_GROUP in entry
    assert replayed.header == record.header and replayed.labels == record.labels
    assert same_rows([replayed.row(label) for label in labels], [record.row(label) for label in labels])
    # a saved input the replay does not reproduce refuses, naming it
    original = artifact.read_bytes()
    with h5py.File(artifact, "r+") as handle:
        energy = handle["entry"][GI_RECORD_GROUP]["energy"]
        energy[1] = energy[1] + 1.0
    with pytest.raises(Exception, match="energy differs"):
        result = run_reintegrate_successor(ReintegrateSuccessorPlan.from_artifact(
            artifact, entry="entry", dimension="1d", source_root=str(raw),
            expected_target_snapshot=capture_target_snapshot(artifact), expected_labels=labels,
            preparation=ScatteringWorkspace._reintegrate_preparation(intent, "1d")))
        if result.disposition != "COMMITTED":
            raise RuntimeError(str(result))
    artifact.write_bytes(original)
    # the output's own record binds the replay: without it, Reintegrate refuses (never an uncorrected or unbound replay)
    with h5py.File(artifact, "r+") as handle:
        del handle["entry"][GI_RECORD_GROUP]
    with pytest.raises(ValueError, match="GI correction record"):
        run_reintegrate_successor(ReintegrateSuccessorPlan.from_artifact(
            artifact, entry="entry", dimension="1d", source_root=str(raw),
            expected_target_snapshot=capture_target_snapshot(artifact), expected_labels=labels,
            preparation=ScatteringWorkspace._reintegrate_preparation(intent, "1d")))


def test_l2_live_publishes_each_corrected_frame_with_its_record(tmp_path):
    """L2: a Live Run applies the corrections as frames arrive and records each one with the frame's data rows; the
    output's applied state is the published output's, and the binding is the session's own."""
    from xdart.gui.tabs.scattering.adapters.run_executor import StandardRunExecutor
    from tests.xdart.scattering.test_live_qualify_refusal_run import _labels, _stop, _terminal, _wait
    from tests.xdart.scattering.test_p1b_output_graph import _start
    from xrd_tools.io.gi_record import read_applied_state
    raw = tmp_path / "raw"
    raw.mkdir()
    _frame(raw, "scanA", 1, theta=0.15, energy_kev=10.0)
    intent = _intent(tmp_path, raw, _spec(), mode="Overwrite")
    intent.live_mode = True
    executor = StandardRunExecutor(join_timeout=2.0)
    identity = _start(executor, intent, request_value=81)
    events: list = []
    try:
        _wait(executor, events, lambda values: 1 in _labels(values, "scanA_gi") or _terminal(values))
        _frame(raw, "scanA", 2, theta=0.2, energy_kev=10.0)
        _wait(executor, events, lambda values: 2 in _labels(values, "scanA_gi") or _terminal(values))
    finally:
        terminal = _stop(executor, identity, events)
    assert [kind for kind, _detail in terminal] == ["STOPPED"], terminal
    record, labels, path = _record(tmp_path, "scanA")
    assert labels == record.labels == (1, 2)
    assert record.spec.film.reference_energy_eV == pytest.approx(10000.0)
    assert [record.row(label)["theta"] for label in labels] == [0.15, 0.2]
    with h5py.File(path, "r") as handle:
        state = read_applied_state(handle["entry"]["integrated_1d"])
    assert state["spec_digest"] == record.spec.digest() and state["fresnel"] == "applied"


def test_reintegrate_replays_a_motor_series_at_angles_float32_cannot_hold(tmp_path, monkeypatch):
    """Reintegrate of a GI TIFF series whose incidence is a sidecar motor at Combi4's angles (0.15, 0.2, 0.25): the
    saved float32 scan column agrees with the admitted values at its own precision, so the replay commits (it refused
    every such series on 0b3cd71a; maintainer 2026-11-28: "Fix it here (Rec.)")."""
    from xdart.gui.tabs.scattering.page import ScatteringWorkspace
    from xrd_tools.io.output_transaction import capture_target_snapshot
    from xrd_tools.reduction import ReintegrateSuccessorPlan, run_reintegrate_successor
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.15, 0.2, 0.25)):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
    intent = _intent(tmp_path, raw, None, mode="Overwrite")
    executor, identity, events = _run_to_terminal(intent, request_value=63)
    executor.close(identity)
    assert [event.kind.name for event in events if event.kind in _TERMINAL] == ["FINISHED"], _said(events)
    artifact = sorted((tmp_path / "processed").rglob("scanA*int1d*.nexus"))[0]
    with h5py.File(artifact, "r") as handle:
        labels = tuple(int(v) for v in handle["entry/integrated_1d/frame_index"][()])
        before = np.asarray(handle["entry/integrated_1d/intensity"][()])
        stored = [float(v) for v in handle["entry/scan_data/th"][()]]
    assert stored[0] != 0.15  # the column holds 0.15000000596...
    result = run_reintegrate_successor(ReintegrateSuccessorPlan.from_artifact(
        artifact, entry="entry", dimension="1d", source_root=str(raw),
        expected_target_snapshot=capture_target_snapshot(artifact), expected_labels=labels,
        preparation=ScatteringWorkspace._reintegrate_preparation(intent, "1d")))
    assert result.disposition == "COMMITTED", result
    with h5py.File(result.output_artifact, "r") as handle:
        np.testing.assert_allclose(np.asarray(handle["entry/integrated_1d/intensity"][()]), before, rtol=1e-5,
                                   equal_nan=True)


def test_l1_live_coverage_needs_the_target_s_own_binding(tmp_path, monkeypatch):
    """A Live poll covers a finished scan's output from its committed record without reading the scan; with GI
    corrections it also needs that output's own verified binding, or the scan goes the full way."""
    import xrd_tools.session.readiness as readiness
    from xdart.gui.tabs.scattering.adapters.run_executor import StandardRunExecutor
    from tests.xdart.scattering.test_live_qualify_refusal_run import _settle, _stop
    from tests.xdart.scattering.test_p1b_output_graph import _start
    from xrd_tools.io.gi_record import GI_RECORD_GROUP
    read: list[str] = []
    real = readiness.bind_native_int_source_energy

    def bind(scan, *args, **kwargs):
        read.append(str(getattr(scan, "name", "")))
        return real(scan, *args, **kwargs)
    monkeypatch.setattr(readiness, "bind_native_int_source_energy", bind)
    raw = _two_targets(tmp_path)
    assert _run(tmp_path, raw, _spec(), mode="Overwrite", request=95)[0].kind.name == "FINISHED"

    def live(request):
        read.clear()
        intent = _intent(tmp_path, raw, _spec(), mode="Append")
        intent.live_mode = True
        executor = StandardRunExecutor(join_timeout=2.0)
        identity = _start(executor, intent, request_value=request)
        events: list = []
        try:
            _settle(executor, events, 2.0)
        finally:
            _stop(executor, identity, events)
        return sorted(read)
    covered = live(96)
    path_a = _record(tmp_path, "scanA")[2]
    with h5py.File(path_a, "r+") as handle:
        del handle["entry"][GI_RECORD_GROUP]
    uncovered = live(97)
    assert not any("scanA" in name for name in covered), covered
    assert any("scanA" in name for name in uncovered), uncovered


@pytest.mark.parametrize("corrected", [True, False])
def test_a_corrected_run_s_memory_plan_funds_its_terms_per_worker(tmp_path, monkeypatch, corrected):
    """2b-3, DESIGN "Memory": the Run's memory plan (the GUI's own policy layout) carries the bound spec's per-worker
    bytes for the detector, and an uncorrected Run carries none."""
    from xdart.gui.tabs.scattering.adapters import dynamic_output
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.15, 0.2)):
        _frame(raw, "scan", k, theta=theta, energy_kev=10.0)
    seen = []
    real = dynamic_output.requirements_from

    def spy(descriptor, plan, **kwargs):
        value = real(descriptor, plan, **kwargs)
        seen.append((value, plan.gi_corrections))
        return value
    monkeypatch.setattr(dynamic_output, "requirements_from", spy)
    terminal, events = _run(tmp_path, raw, _spec() if corrected else None, mode="Overwrite", request=1)
    assert terminal.kind.name == "FINISHED", [getattr(event, "detail", None) for event in events][-6:]
    assert seen
    for requirements, spec in seen:
        if corrected:
            assert spec is not None and spec.film.reference_energy_eV == pytest.approx(10000.0)  # the bound spec
            assert requirements.gi_correction_bytes == spec.worker_memory_bytes(*SHAPE) > 0
        else:
            assert spec is None and requirements.gi_correction_bytes == 0


def test_i7_the_gui_average_applies_and_records_the_corrections(tmp_path):
    """I7 through the GUI's Average entry (OperationSlot.begin_average, what the page dispatches): an effective spec
    now averages corrected and records its binding, where stage 2b refused."""
    from tests.xdart.scattering.test_p36_average_operation import _join
    from xdart.gui.tabs.scattering.adapters.external_operation import OperationSlot
    from xdart.gui.tabs.scattering.operation_values import OperationContextStamp
    from xrd_tools.io.gi_record import read_gi_record
    from xrd_tools.session.intent_store import IntentFreezeAccepted, RunIntentStore
    from xrd_tools.sources.selection import image_series_spec
    raw = tmp_path / "raw"
    raw.mkdir()
    for k in range(2):
        _frame(raw, "scan", k, theta=0.2, energy_kev=10.0)
    intent = RunIntent(
        source_spec=image_series_spec(raw / "scan_0000.tif", metadata_format="txt"),
        poni_file=str(_poni(tmp_path)), project_root=str(tmp_path), save_path=str(tmp_path / "processed"),
        output_mode="Overwrite", processing_mode="Int 1D", max_cores=1,
        bai_1d_args={"npt": 40, "method": "numpy", "unit": "q_A^-1", "radial_range": (0.5, 3.0)},
        bai_2d_args={"npt_rad": 30, "npt_azim": 24, "method": "numpy"},
        gi=GIIntent(enabled=True, incidence_motor="th", mode_1d="q_total", mode_2d="qip_qoop"),
        gi_corrections=_spec(), run_options={"series_average": True})
    frozen = RunIntentStore(intent).freeze(expected_revision=0)
    assert type(frozen) is IntentFreezeAccepted
    target = tmp_path / "processed" / "scan.nexus"
    target.parent.mkdir()
    slot = OperationSlot()
    try:
        identity = slot.begin_average(frozen.configuration, str(target), stamp=OperationContextStamp(0))
        terminal = _join(slot, identity).terminal
        assert terminal.payload is not None and terminal.payload.disposition == "COMMITTED", terminal
        with h5py.File(terminal.payload.target, "r") as handle:
            record = read_gi_record(handle["entry"])
        assert record.labels == (1,) and record.spec.unbound() == _spec()
        assert record.spec.film.reference_energy_eV == pytest.approx(10000.0) and record.row(1)["theta"] == 0.2
    finally:
        slot.close()


def test_i14_the_metadata_window_and_scan_plot_show_the_gi_facts(tmp_path):
    """I14 through the shared Metadata window and its detached Scan Plot (rule 14: no page-owned widget): a corrected
    result's GI columns are table columns there, and depth can be plotted against θ."""
    from tests.core.test_gi_metadata import GI_NAMES, _table
    from tests.core.test_gi_record import _plan as record_plan, _spec as record_spec, _write as record_write
    from xdart.gui.analysis.scan_plot_dialog import ScanPlotDialog
    from xdart.gui.tabs.scattering.analysis_mount import MetadataResultDialog, MetadataSource
    from PySide6 import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    path = tmp_path / "corrected.nexus"
    assert not record_write(path, record_plan(record_spec())).failed
    table = _table(path)
    dialog, plot = MetadataResultDialog(), ScanPlotDialog()
    try:
        dialog.adopt_result(table)
        headers = [dialog.table.horizontalHeaderItem(index).text() for index in range(dialog.table.columnCount())]
        assert all(name in headers for name in GI_NAMES), headers
        plot.set_metadata_rows(MetadataSource("corrected", table))
        x_choices = [plot.x_combo.itemText(index) for index in range(plot.x_combo.count())]
        y_choices = [plot.y_list.item(index).text() for index in range(plot.y_list.count())]
        assert "GI θ (deg)" in x_choices and "GI depth 1/e (nm)" in y_choices
    finally:
        dialog.close()
        plot.close()


def test_choice8_stop_during_the_corrected_grid_ends_the_run_stopped_before_the_writer(tmp_path, monkeypatch):
    """F (choice 8, Codex: "Change this before release. Check for cancellation between pose/energy states and output
    projections. Let the current native calculation finish, then stop before starting another one or opening the
    writer"): Stop pressed while a corrected Run computes its Auto grid over three distinct poses ends the Run
    Stopped after the current pose: the later poses are not computed, no output is written, and the next Run
    finishes."""
    import threading
    from tests.xdart.scattering.test_p1b_output_graph import _drain_until, _start
    from xdart.gui.tabs.scattering.adapters.run_executor import StandardRunExecutor
    from xrd_tools.integrate import gid
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.15, 0.2, 0.25)):
        _frame(raw, "scan", k, theta=theta, energy_kev=10.0)
    intent = _intent(tmp_path, raw, _spec(), mode="Overwrite")
    intent.bai_1d_args = {"npt": 40, "method": "numpy", "unit": "q_A^-1"}  # Auto: the corrected grid is computed
    entered, release, poses = threading.Event(), threading.Event(), []
    original = gid._fiber_from_integrator

    def paced(*args, **kwargs):
        poses.append(kwargs.get("incident_angle"))
        if len(poses) == 1:  # the grid's first pose: Stop is pressed while it is being computed
            entered.set()
            assert release.wait(60)
        return original(*args, **kwargs)
    monkeypatch.setattr(gid, "_fiber_from_integrator", paced)
    executor = StandardRunExecutor(join_timeout=2.0)
    identity = _start(executor, intent, request_value=81)
    assert entered.wait(60)
    executor.stop(identity)
    release.set()
    events = _drain_until(executor, lambda values: any(event.kind in _TERMINAL for event in values), timeout=120)
    executor.close(identity)
    assert [event.kind.name for event in events if event.kind in _TERMINAL] == ["STOPPED"], _said(events)
    assert len(poses) == 1, poses
    assert not list((tmp_path / "processed").rglob("*.nexus"))
    terminal, events = _run(tmp_path, raw, _spec(), mode="Overwrite", request=82)
    assert terminal.kind.name == "FINISHED", _said(events)


def test_choice8_reintegrate_stops_between_the_corrected_grid_s_poses(tmp_path, monkeypatch):
    """F (choice 8): Reintegrate's corrected grid over a saved output's three distinct poses honours its cancel token
    between poses: a Stop during the first ends the replay's preparation ``ReintegrateCancelled`` before the second."""
    import threading
    from xdart.gui.tabs.scattering.page import ScatteringWorkspace
    from xrd_tools.integrate import gid
    from xrd_tools.io.output_transaction import capture_target_snapshot
    from xrd_tools.reduction import ReintegrateSuccessorPlan
    from xrd_tools.reduction.reintegrate import ReintegrateCancelled
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.15, 0.2, 0.25)):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
    intent = _intent(tmp_path, raw, _spec(), mode="Overwrite")
    intent.bai_1d_args = {"npt": 40, "method": "numpy", "unit": "q_A^-1"}  # Auto: the replay recomputes the grid
    executor, identity, events = _run_to_terminal(intent, request_value=83)
    executor.close(identity)
    assert [event.kind.name for event in events if event.kind in _TERMINAL] == ["FINISHED"], _said(events)
    artifact = sorted((tmp_path / "processed").rglob("scanA*.nexus"))[0]
    with h5py.File(artifact, "r") as handle:
        labels = tuple(int(v) for v in handle["entry/integrated_1d/frame_index"][()])
    from xrd_tools.reduction import core
    stop, poses, inside = threading.Event(), [], []
    original, extents = gid._fiber_from_integrator, core.gi_admitted_extents

    def stopping(*args, **kwargs):
        if inside:  # a pose of the corrected grid (the calibration builds its own integrators too)
            poses.append(kwargs["incident_angle"])
            stop.set()  # Stop pressed while this pose is computed
        return original(*args, **kwargs)

    def grid(*args, **kwargs):
        inside.append(1)
        try:
            return extents(*args, **kwargs)
        finally:
            inside.pop()
    monkeypatch.setattr(gid, "_fiber_from_integrator", stopping)
    monkeypatch.setattr(core, "gi_admitted_extents", grid)
    intent.bai_1d_args = {**intent.bai_1d_args, "npt": 50}  # a new grid: the saved one does not bind, it is computed
    with pytest.raises(ReintegrateCancelled):
        ReintegrateSuccessorPlan.from_artifact(
            artifact, entry="entry", dimension="1d", source_root=str(raw),
            expected_target_snapshot=capture_target_snapshot(artifact), expected_labels=labels,
            preparation=ScatteringWorkspace._reintegrate_preparation(intent, "1d"), cancel_token=stop)
    assert len(poses) == 1, poses
