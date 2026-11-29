"""GI-CORRECTIONS-1222 stage 4, L4: an active Live session keeps the corrected grid it started on and says which new
frames reach beyond it (codex/DESIGN-GI-APPEND-AXES.md §2: "Keep a continuing Live session's initial grid, clip points
beyond it and report the clipping through the existing Run status").

A Live Run's first poll freezes a corrected exit-angle profile on its first frame's admitted extent; a later frame at a
smaller incidence admits higher exit angles (outside it), one at a larger incidence does not.
"""
from __future__ import annotations

from dataclasses import replace

import h5py
import numpy as np

from tests.xdart.scattering.test_gi_corrections_run import _frame, _intent


def _optical():
    from tests.xdart.scattering.test_gi_corrections_run import _spec
    return _spec()


def _notices(events) -> str:
    return " ".join(str(getattr(event, "detail", "") or "") for event in events
                    if getattr(getattr(event, "kind", None), "name", "") == "CONTEXT_READY")


def _processed(events, count):
    # Poll durable Run receipts so a test reader cannot hold the file open
    # read-only while the executor opens its next writing epoch.
    return any(event.files_processed >= count for event in events)


def _labels(tmp_path):
    outputs = sorted((tmp_path / "processed").rglob("scanA*.nexus"))
    if not outputs:
        return (), None
    try:
        with h5py.File(outputs[0], "r") as handle:
            entry = handle["entry"]
            return (tuple(int(v) for v in entry["integrated_1d/frame_index"][()]),
                    np.asarray(entry["integrated_1d/axis_1"][()]))
    except (OSError, KeyError):
        return (), None


def test_l4_an_active_live_session_keeps_its_corrected_grid_and_says_what_it_clips(tmp_path, monkeypatch):
    """F: the second poll's frame at 0.10 degrees reaches beyond the corrected exit-angle grid the session started on
    at 0.25 degrees: it is written on that grid and the Run says so, by frame and mode; a frame at 0.40 degrees, inside
    it, adds nothing to the notice."""
    from xdart.gui.tabs.scattering.adapters.run_executor import StandardRunExecutor
    from tests.xdart.scattering.test_live_qualify_refusal_run import _stop, _terminal, _wait
    from tests.xdart.scattering.test_p1b_output_graph import _start
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    _frame(raw, "scanA", 0, theta=0.25, energy_kev=10.0)
    intent = _intent(tmp_path, raw, _optical(), mode="Overwrite")
    intent.gi = replace(intent.gi, mode_1d="exit_angle")
    intent.bai_1d_args = {key: value for key, value in intent.bai_1d_args.items()
                          if key not in {"radial_range", "azimuth_range"}}
    intent.live_mode = True
    executor = StandardRunExecutor(join_timeout=2.0)
    identity = _start(executor, intent, request_value=141)
    events = []
    try:
        _wait(executor, events, lambda values: _processed(values, 1) or _terminal(values))
        first_axis = _labels(tmp_path)[1]
        assert first_axis is not None and first_axis.size == 40  # the saved axis is read, not absent
        assert "reaches beyond" not in _notices(events), _notices(events)
        _frame(raw, "scanA", 1, theta=0.40, energy_kev=10.0)  # inside the started grid
        _wait(executor, events, lambda values: _processed(values, 2) or _terminal(values))
        assert "reaches beyond" not in _notices(events), _notices(events)
        _frame(raw, "scanA", 2, theta=0.10, energy_kev=10.0)  # beyond it
        _wait(executor, events, lambda values: _processed(values, 3) or _terminal(values))
    finally:
        _stop(executor, identity, events)
    labels, axis = _labels(tmp_path)
    assert len(labels) == 3
    np.testing.assert_array_equal(axis, first_axis)  # the grid the session started on
    notice = _notices(events)
    assert "coverage for frame 3 reaches beyond the exit_angle grid this Live session started on" in notice, notice
    assert "Overwrite" in notice


def test_l4_a_live_session_evaluates_a_repeated_pose_once(tmp_path, monkeypatch):
    """F (before event 3): through the Live adapter, a later frame at a pose already checked is answered from the
    session's memo (the overreach evaluates each pose once), and the notice still names only the frame beyond."""
    from xdart.gui.tabs.scattering.adapters.run_executor import StandardRunExecutor
    from tests.xdart.scattering.test_live_qualify_refusal_run import _stop, _terminal, _wait
    from tests.xdart.scattering.test_p1b_output_graph import _start
    from xrd_tools.reduction import core
    calls = []
    original = core.gi_admitted_extents

    def counted(*args, **kwargs):
        if kwargs.get("pixel_margin") is False:  # the overreach's evaluations (the freeze keeps its margin)
            calls.append(tuple(round(theta, 6) for theta, _, _ in kwargs["poses"]))
        return original(*args, **kwargs)
    monkeypatch.setattr(core, "gi_admitted_extents", counted)
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    _frame(raw, "scanA", 0, theta=0.25, energy_kev=10.0)
    intent = _intent(tmp_path, raw, _optical(), mode="Overwrite")
    intent.gi = replace(intent.gi, mode_1d="exit_angle")
    intent.bai_1d_args = {key: value for key, value in intent.bai_1d_args.items()
                          if key not in {"radial_range", "azimuth_range"}}
    intent.live_mode = True
    executor = StandardRunExecutor(join_timeout=2.0)
    identity = _start(executor, intent, request_value=143)
    events = []
    try:
        _wait(executor, events, lambda values: _processed(values, 1) or _terminal(values))
        for k, theta in ((1, 0.40), (2, 0.10), (3, 0.40)):
            _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
            _wait(executor, events, lambda values, n=k + 1: _processed(values, n) or _terminal(values))
    finally:
        _stop(executor, identity, events)
    assert len(_labels(tmp_path)[0]) == 4
    assert sorted(calls) == [(0.1,), (0.4,)], calls  # the second 0.40 frame was not evaluated again
    notice = _notices(events)
    assert "coverage for frame 3 reaches beyond the exit_angle grid this Live session started on" in notice, notice
    assert "frame 4" not in notice and "frames 3, 4" not in notice, notice
