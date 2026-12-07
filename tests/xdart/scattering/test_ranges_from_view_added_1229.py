"""RSM-RANGES-FROM-VIEW-1229 rows added after the freeze, each for a sentence of the design that no frozen row covers
(the frozen rows are in test_ranges_from_view_1229.py and its siblings, unchanged).

Review 1 (binding): "Track accepted drag starts and ends, and end pending drag state on cancellation"; "Cancel stale
work at an input or axis-frame change, replacement range edit, tool hide, Follow off, or Fit all lock." (A1)
Design E: "Fit all: `show_run` (peak_fit_dialog.py:148) locks the range (`set_fit_range_locked`), which now locks
Follow view", for Peak Fit and Phase Fit alike; L11 runs Peak Fit's (A2: Phase Fit's).
"""
from dataclasses import replace
from threading import Event

from pyqtgraph.Qt import QtCore

from tests.xdart.scattering.test_ranges_from_view_1229 import (
    _HK, _close, _image_parts, _move, _notches, _offered_keyed_view, _plot_parts, _point, _press, _quiet, _until, qapp)
from tests.xdart.scattering.test_ranges_from_view_host_1229 import _phase_pattern
from tests.xdart.test_fit_source_gui import _drain

__all__ = ("qapp",)


def test_a1_a_hidden_view_drops_its_pending_report_and_a_drag_lost_with_it_cannot_block_the_next_gesture(qapp):
    view, reports = _offered_keyed_view(qapp)
    try:
        widget, box = _image_parts(view, _HK)
        _notches(widget, _point(widget, box), count=2)
        view.hide()
        _quiet(qapp)
        assert not reports, "the hidden tool's pending view went with it"
        view.show()
        assert _until(qapp, widget.isVisible)
        start = _point(widget, box)
        _press(widget, start)
        for step in range(1, 4):  # a middle-button pan, its release never coming: the tool is hidden mid-drag
            _move(widget, start + QtCore.QPoint(15 * step, 0))
        assert box.drag_active
        view.hide()
        _quiet(qapp)
        assert not reports and not box.drag_active, "hidden mid-drag: no report, and the drag is over"
        view.show()
        assert _until(qapp, widget.isVisible)
        _notches(widget, _point(widget, box), count=2)
        assert _until(qapp, lambda: reports), "the lost drag does not hold the next gesture"
        _quiet(qapp)
        assert [key for key, _spans in reports] == [_HK]
    finally:
        _close(qapp, view)


def test_a2_phase_fit_all_locks_follow_view_until_the_run_finishes(qapp, monkeypatch, tmp_path):
    from xdart.gui.analysis.snapshot_fit_host import FitTarget, SnapshotFitHost
    from xrd_tools.analysis.fit_snapshot import FitAxis, FitInputKey, FitInputSnapshot

    monkeypatch.setenv("XDART_PHASE_LIBRARY", str(tmp_path / "phase-library"))
    cif, q, y = _phase_pattern(tmp_path)
    snapshot = FitInputSnapshot(FitInputKey("current", "current", "0" * 64, 1),
                                (FitAxis("q", "q_A^-1", q),), y, wavelength_angstrom=1.0)
    batch_snapshot = replace(snapshot, key=replace(snapshot.key, result_identity="batch frame"))
    reached, finish = Event(), Event()

    def read_frame():
        reached.set()
        if not finish.wait(20):
            raise TimeoutError("waiting to release the Fit all input")
        return batch_snapshot

    host = SnapshotFitHost("phase", current=lambda: snapshot, scope=lambda: snapshot.key,
                           batch=lambda: (FitTarget("batch frame", read_frame),))
    try:
        dialog = host.dialog
        dialog.resize(1400, 1000)
        dialog.show()
        host.reload()
        _drain(qapp, host)
        dialog.phase_source.add_cif_paths((str(cif),))
        widget, box = _plot_parts(dialog.fit_view)
        assert _until(qapp, lambda: box.sceneBoundingRect().width() > 50)
        assert dialog.full_btn.isChecked()
        dialog.fit_view.follow_view.setChecked(True)
        dialog.batch_btn.click()
        assert reached.wait(10), dialog.status.text()
        before_zoom = tuple(box.viewRange()[0])
        _notches(widget, _point(widget, box), count=3)
        _quiet(qapp)
        assert host.computing and tuple(box.viewRange()[0]) != before_zoom
        assert dialog.full_btn.isChecked(), "while Fit all runs a zoom changes only the view"

        finish.set()
        _drain(qapp, host)
        assert host.holds_batch and all(outcome.ok for outcome in host.outcomes), dialog.status.text()
        _notches(widget, _point(widget, box), count=3)
        assert _until(qapp, lambda: not dialog.full_btn.isChecked()), "Follow view resumes when Fit all finishes"
    finally:
        finish.set()
        host.dialog.close()
        _drain(qapp, host)
        host.shutdown()
