"""GI-CORRECTIONS-1222 stage 5 (C1a), S4 through the Int Run: the specular check is recorded per frame and summed up
in the Run status at its end (advisory: it never fails the Run)."""
from __future__ import annotations

import h5py

from tests.xdart.scattering.test_gi_corrections_run import _frame, _intent, _said
from tests.xdart.scattering.test_p1b_output_graph import _TERMINAL, _run_to_terminal


def test_s4_a_checked_run_records_each_frame_and_sums_it_up_in_its_status(tmp_path, monkeypatch):
    """F: with the check on, every frame's record row has its reason, and the finished Run's status line sums them up
    (these frames hold no specular spot: none found, each below the threshold); with it off, no summary."""
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    from xrd_tools.corrections.specular import SPECULAR_REASONS
    from xrd_tools.io.gi_record import read_gi_record
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.15, 0.2)):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
    summaries = {}
    for check, request in ((True, 161), (False, 162)):
        intent = _intent(tmp_path, raw, GICorrections(footprint=Footprint("unbounded"), specular_check=check),
                         mode="Overwrite")
        executor, identity, events = _run_to_terminal(intent, request_value=request)
        executor.close(identity)
        terminal = [event for event in events if event.kind in _TERMINAL]
        assert [event.kind.name for event in terminal] == ["FINISHED"], _said(events)
        summaries[check] = terminal[-1].summary
        (path,) = sorted((tmp_path / "processed").rglob("scanA*.nexus"))
        with h5py.File(path, "r") as handle:
            record = read_gi_record(handle["entry"])
        codes = {int(record.row(label)["specular_reason"]) for label in record.labels}
        assert codes == ({SPECULAR_REASONS.index("below_threshold")} if check else {-1})
    assert summaries[True] == "Specular check: spot found in 0 of 2 frames (below threshold 2)."
    assert summaries[False] == ""


# ---- before event 3 (advisor): a check-only spec end to end; the check toggled between a Run and its Append ------------

def _codes(path):
    from xrd_tools.io.gi_record import read_gi_record
    with h5py.File(path, "r") as handle:
        record = read_gi_record(handle["entry"])
    return [int(record.row(label)["specular_reason"]) for label in record.labels]


def test_s4_a_check_only_spec_records_sums_up_and_reintegrates(tmp_path, monkeypatch):
    """F: a spec with only the specular check on (no correction) is reduced: each frame's record row holds its reason,
    the finished Run sums them up, and Reintegrate replays it, keeping the record."""
    from xdart.gui.tabs.scattering.page import ScatteringWorkspace
    from xrd_tools.corrections.grazing import GICorrections
    from xrd_tools.corrections.specular import SPECULAR_REASONS
    from xrd_tools.io.output_transaction import capture_target_snapshot
    from xrd_tools.reduction import ReintegrateSuccessorPlan, run_reintegrate_successor
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.15, 0.2)):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
    intent = _intent(tmp_path, raw, GICorrections(specular_check=True), mode="Overwrite")
    executor, identity, events = _run_to_terminal(intent, request_value=163)
    executor.close(identity)
    terminal = [event for event in events if event.kind in _TERMINAL]
    assert [event.kind.name for event in terminal] == ["FINISHED"], _said(events)
    assert terminal[-1].summary == "Specular check: spot found in 0 of 2 frames (below threshold 2)."
    (path,) = sorted((tmp_path / "processed").rglob("scanA*.nexus"))
    assert _codes(path) == [SPECULAR_REASONS.index("below_threshold")] * 2
    with h5py.File(path, "r") as handle:
        labels = tuple(int(v) for v in handle["entry/integrated_1d/frame_index"][()])
    result = run_reintegrate_successor(ReintegrateSuccessorPlan.from_artifact(
        path, entry="entry", dimension="1d", source_root=str(raw),
        expected_target_snapshot=capture_target_snapshot(path), expected_labels=labels,
        preparation=ScatteringWorkspace._reintegrate_preparation(intent, "1d")))
    assert result.disposition == "COMMITTED", result
    assert _codes(result.output_artifact) == [SPECULAR_REASONS.index("below_threshold")] * 2


def test_s4_the_check_toggled_between_a_run_and_its_append_is_skipped_up_front(tmp_path, monkeypatch):
    """F (before event 3): an Append whose specular check differs from the target's Run, either way, skips the target
    before writing, as for any changed GI correction setting (the spec's digest names the check): the Run finishes,
    the target is byte for byte unchanged and its record keeps one kind of row."""
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    for first, second, request in ((False, True, 164), (True, False, 166)):
        root = tmp_path / f"from-{first}"
        raw = root / "raw"
        raw.mkdir(parents=True)
        for k, theta in enumerate((0.15, 0.2)):
            _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
        spec = GICorrections(footprint=Footprint("unbounded"), specular_check=first)
        executor, identity, events = _run_to_terminal(_intent(root, raw, spec, mode="Overwrite"), request_value=request)
        executor.close(identity)
        assert [e.kind.name for e in events if e.kind in _TERMINAL] == ["FINISHED"], _said(events)
        (path,) = sorted((root / "processed").rglob("scanA*.nexus"))
        before = path.read_bytes()
        _frame(raw, "scanA", 2, theta=0.25, energy_kev=10.0)
        spec = GICorrections(footprint=Footprint("unbounded"), specular_check=second)
        executor, identity, events = _run_to_terminal(_intent(root, raw, spec, mode="Append"),
                                                      request_value=request + 1)
        executor.close(identity)
        terminal = [e.kind.name for e in events if e.kind in _TERMINAL]
        said = _said(events) + " " + " ".join(w for e in events for w in (getattr(e, "warnings", ()) or ()))
        assert terminal == ["FINISHED"], said
        assert f"Append skipped {path.name}: it was made with different integration settings" in said, said
        assert path.read_bytes() == before
