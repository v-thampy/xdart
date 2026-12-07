"""RSM-RANGES-FROM-VIEW-1229 rows added after the freeze, each for a sentence of the design that no frozen row covers
(the frozen rows are in test_ranges_from_view_1229.py and its siblings, unchanged).

Review 1 (binding): "Track accepted drag starts and ends, and end pending drag state on cancellation"; "Cancel stale
work at an input or axis-frame change, replacement range edit, tool hide, Follow off, or Fit all lock."
"""
from pyqtgraph.Qt import QtCore

from tests.xdart.scattering.test_ranges_from_view_1229 import (
    _HK, _close, _image_parts, _move, _notches, _offered_keyed_view, _point, _press, _quiet, _until, qapp)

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
