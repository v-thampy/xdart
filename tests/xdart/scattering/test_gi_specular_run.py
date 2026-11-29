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
