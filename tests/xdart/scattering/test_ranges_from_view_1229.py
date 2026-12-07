"""RSM-RANGES-FROM-VIEW-1229 frozen rows: Follow view in the shared plot owners, the region fit windows and the 1-D fit
windows, the export of the fit shown, and the evaluation-limit status (frozen before any src edit; each row run on the
parent at freeze). The RSM page's rows are in tests/xdart/pages/test_ranges_from_view_page_1229.py.

The maintainer: "it will be good to have the hkl ranges reflect the view in the plot when it is zoomed into or panned";
"we definitely don't want to update with every wheel or mouse step, that's decided"; "keeping the fit on screen till
next Fit current"; "a follow view switch sounds good. on by default on rsm page and ad 2d and 3d". His picks: "Ranges
to the data" (View all), "Keep for every box edit", "A as shown" (placement), "Not saved".

Gestures are real Qt events sent into the views' viewports: wheel notches back to back (no timer fires between two
of them), mouse presses, moves and releases, the menu's own View All action, and the plot's "A" button signal.
"""
import re
import time
from dataclasses import replace

import numpy as np
import pytest
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from tests.xdart.scattering.test_wheel_zoom_paint import _keyed_state
from xrd_tools.session.display_logic import PanelKey, PanelRole

FOLLOW_TOPIC = "fit.follow-view"
_HK, _H = PanelKey(PanelRole.SLICE_2D, "HK"), PanelKey(PanelRole.PROJ_1D, "H")
_MIDDLE, _NONE = QtCore.Qt.MouseButton.MiddleButton, QtCore.Qt.MouseButton.NoButton
#: longer than any settle: a report that would come has come (absence cannot be waited for)
_QUIET = 1.0


@pytest.fixture
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ---- gestures and waits ------------------------------------------------------------------------------------------------

def _until(qapp, predicate, limit=20.0):
    """Turn the event loop until ``predicate()`` holds, at most ``limit`` seconds; its last value."""
    end = time.monotonic() + limit
    value = predicate()
    while not value and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.01)
        value = predicate()
    return value


def _quiet(qapp, seconds=_QUIET):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.01)


def _point(widget, box, fraction=(0.5, 0.5)):
    """A point of ``box``'s plot area, as a fraction of its width and height, in ``widget``'s viewport."""
    rect = box.sceneBoundingRect()
    return widget.mapFromScene(QtCore.QPointF(rect.left() + fraction[0] * rect.width(),
                                              rect.top() + fraction[1] * rect.height()))


def _data_point(widget, box, x, y):
    """The viewport point of data coordinates (x, y) in ``box``."""
    return widget.mapFromScene(box.mapViewToScene(QtCore.QPointF(x, y)))


def _notches(widget, point, count=1, sign=1, angle=120):
    """``count`` mouse-wheel notches of ``angle`` eighths of a degree at viewport ``point``, back to back; ``sign`` 1
    zooms in, -1 out."""
    viewport = widget.viewport()
    for _ in range(count):
        event = QtGui.QWheelEvent(QtCore.QPointF(point), QtCore.QPointF(viewport.mapToGlobal(point)),
                                  QtCore.QPoint(0, 0), QtCore.QPoint(0, angle * sign), _NONE,
                                  QtCore.Qt.KeyboardModifier.NoModifier, QtCore.Qt.ScrollPhase.NoScrollPhase, False)
        QtWidgets.QApplication.sendEvent(widget.viewport(), event)


def _mouse(widget, kind, point, button, buttons):
    viewport = widget.viewport()
    event = QtGui.QMouseEvent(kind, QtCore.QPointF(point), QtCore.QPointF(viewport.mapToGlobal(point)), button,
                              buttons, QtCore.Qt.KeyboardModifier.NoModifier)
    QtWidgets.QApplication.sendEvent(viewport, event)


def _press(widget, point, button=_MIDDLE):
    _mouse(widget, QtCore.QEvent.Type.MouseButtonPress, point, button, button)


def _move(widget, point, button=_MIDDLE):
    _mouse(widget, QtCore.QEvent.Type.MouseMove, point, _NONE, button)


def _release(widget, point, button=_MIDDLE):
    _mouse(widget, QtCore.QEvent.Type.MouseButtonRelease, point, button, _NONE)


def _click(widget, point, button=_MIDDLE):
    _press(widget, point, button)
    _release(widget, point, button)


def _image_parts(view, key):
    """A keyed image panel's view widget and view box."""
    pane = view.keyed_panel(key).pane
    return pane.canvas.image_win, pane.canvas.imageViewBox


def _type_bounds(row, values):
    for editor, bound in zip(row.editors, values, strict=True):
        editor.selectAll()
        editor.insert(str(bound))
    row.editors[-1].editingFinished.emit()


def _close(qapp, widget):
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def _offered_keyed_view(qapp, *, share=False):
    """A keyed view drawn and shown, its host having offered Follow view; the settled reports it emits."""
    from xdart.gui.tabs.scattering.scientific_view import ScientificView
    view = ScientificView()
    view.resize(1200, 800)
    view.show()
    view.reconcile_keyed(replace(_keyed_state(), share_axis=share))
    _until(qapp, lambda: _image_parts(view, _HK)[1].sceneBoundingRect().width() > 50)
    _quiet(qapp, 0.3)
    view.offer_follow_view(True)
    reports = []
    view.keyedViewSettled.connect(lambda key, spans: reports.append((key, spans)))
    return view, reports


# ---- G: the shared owners ----------------------------------------------------------------------------------------------

def test_g1_follow_view_is_offered_only_by_its_hosts_with_its_tip_and_topic(qapp):
    from xdart.gui.tabs.scattering.fit_view import FitView
    from xdart.gui.tabs.scattering.scientific_view import ScientificView
    from xrd_tools.help_topics import get_topic
    view = ScientificView()
    try:
        view.resize(1200, 800)
        view.show()
        view.reconcile_keyed(_keyed_state())
        qapp.processEvents()
        switch = view.follow_view
        assert switch.isHidden(), "no host offered it: no Follow view"
        view.offer_follow_view(True)
        assert not switch.isHidden() and switch.isCheckable() and switch.isChecked()
        assert switch.text() == "Follow view" and switch.toolTip()
        assert switch.property("helpTopic") == FOLLOW_TOPIC and get_topic(FOLLOW_TOPIC) is not None
        row = view.viewer_intensity_row_layout
        assert row.indexOf(switch) == row.indexOf(view.share_axis) + 1, "placement A: right after Share Axis"
    finally:
        _close(qapp, view)
    plain, offered = FitView(top_bar=True), FitView(top_bar=True, follow_view=False)
    try:
        assert plain.follow_view is None, "a FitView no window offers it to has none"
        offered.resize(900, 500)
        offered.show()
        switch = offered.follow_view
        assert _until(qapp, switch.isVisible)
        assert switch.isCheckable() and not switch.isChecked() and switch.text() == "Follow view"
        assert switch.toolTip() and switch.property("helpTopic") == FOLLOW_TOPIC
        log, placed = offered.log_scale.geometry(), switch.geometry()
        assert placed.left() > log.right() and abs(placed.center().y() - log.center().y()) < log.height(), \
            "after Log, on the top bar"
    finally:
        _close(qapp, plain)
        _close(qapp, offered)


def test_g2_three_wheel_steps_are_one_settled_view_and_a_held_drag_settles_after_release(qapp):
    view, reports = _offered_keyed_view(qapp)
    try:
        from xdart.gui.gui_utils import FOLLOW_SETTLE_MS

        widget, box = _image_parts(view, _HK)
        manual = []
        box.sigRangeChangedManually.connect(lambda *_args: manual.append(1))
        for step in range(3):
            _notches(widget, _point(widget, box))
            if step < 2:
                _quiet(qapp, 0.65 * FOLLOW_SETTLE_MS / 1000)
                assert not reports, "the next step can arrive within the settle interval"
        assert not reports, "the timer starts again, even after the first step's deadline"
        assert len(manual) == 3, "three wheel steps zoomed three times"
        shown = box.viewRange()
        assert not reports, "nothing is reported per step"
        assert _until(qapp, lambda: reports)
        _quiet(qapp)
        assert len(reports) == 1, reports
        key, spans = reports[0]
        assert key == _HK
        np.testing.assert_allclose(np.ravel(spans), np.ravel(shown))
        reports.clear()
        start = _point(widget, box)
        _press(widget, start)
        for step in range(1, 4):  # a middle-button pan, held still afterwards
            _move(widget, start + QtCore.QPoint(15 * step, 0))
        assert len(manual) > 3, "the pan moved the view"
        _quiet(qapp)
        assert not reports, "a drag held still past the settle time reports nothing"
        _release(widget, start + QtCore.QPoint(45, 0))
        assert _until(qapp, lambda: reports)
        _quiet(qapp)
        assert len(reports) == 1 and reports[0][0] == _HK, reports
        np.testing.assert_allclose(np.ravel(reports[0][1]), np.ravel(box.viewRange()))
    finally:
        _close(qapp, view)


def test_g3_program_changes_report_nothing_nor_does_a_switched_off_or_locked_view(qapp):
    view, reports = _offered_keyed_view(qapp, share=True)
    try:
        widget, box = _image_parts(view, _HK)
        box.setRange(xRange=(1.2, 2.2), yRange=(12.0, 18.0), padding=0)
        box.autoRange()
        box.enableAutoRange()
        view.reconcile_keyed(replace(_keyed_state(color_map="magma"), share_axis=True))
        curve_box = view.keyed_panel(_H).plot.getViewBox()
        editor = box.menu.ctrl[0].minText
        editor.setText(str(box.viewRange()[0][0] - 0.3))
        old_x = box.viewRange()[0]
        editor.editingFinished.emit()
        assert not np.allclose(box.viewRange()[0], old_x), "the menu's typed range moved the view"
        _quiet(qapp)
        assert not reports, "a program's range change is no gesture"
        old_x = tuple(curve_box.viewRange()[0])
        _notches(widget, _point(widget, box), count=2)  # Share Axis moves the other panels by program
        assert not np.allclose(curve_box.viewRange()[0], old_x), "the linked H panel actually moved"
        assert _until(qapp, lambda: reports)
        _quiet(qapp)
        assert [key for key, _spans in reports] == [_HK], "only the panel the user zoomed reports"
        reports.clear()
        view.follow_view.setChecked(False)
        _notches(widget, _point(widget, box), count=2)
        _quiet(qapp)
        assert not reports, "off: a zoom changes only the view"
        view.follow_view.setChecked(True)
        view.set_regions_locked(True)
        _notches(widget, _point(widget, box), count=2)
        _quiet(qapp)
        assert not reports, "locked (Fit all): a zoom changes only the view"
        view.set_regions_locked(False)
        _notches(widget, _point(widget, box), count=2)
        assert _until(qapp, lambda: reports), "unlocked, a zoom reports again"
    finally:
        _close(qapp, view)


def test_g4_middle_click_view_all_and_the_a_button_each_report_view_all_once(qapp):
    view, reports = _offered_keyed_view(qapp)
    try:
        widget, box = _image_parts(view, _HK)
        _notches(widget, _point(widget, box), count=2)
        assert not reports, "the zoom is still pending"
        _click(widget, _point(widget, box))
        assert _until(qapp, lambda: reports)
        _quiet(qapp)
        assert reports == [(_HK, None)], "middle-click supersedes the pending zoom with View all"
        reports.clear()
        box.menu.viewAll.trigger()
        assert _until(qapp, lambda: reports)
        _quiet(qapp)
        assert reports == [(_HK, None)], "the menu's View All"
        reports.clear()
        plot = view.keyed_panel(_HK).pane.plot
        plot.autoBtn.clicked.emit(plot.autoBtn)
        assert _until(qapp, lambda: reports)
        _quiet(qapp)
        assert reports == [(_HK, None)], "the plot's A button"
        reports.clear()
        curve = view.keyed_panel(_H).plot.getPlotItem()
        curve.autoBtn.clicked.emit(curve.autoBtn)
        assert _until(qapp, lambda: reports)
        _quiet(qapp)
        assert reports == [(_H, None)], "a curve panel's A button"
    finally:
        _close(qapp, view)


def test_ignored_right_drag_cannot_block_the_next_wheel_gesture(qapp):
    view, reports = _offered_keyed_view(qapp)
    try:
        widget, box = _image_parts(view, _HK)
        start = _point(widget, box)
        before = np.array(box.viewRange())
        right = QtCore.Qt.MouseButton.RightButton
        _press(widget, start, right)
        for distance in (15, 30, 45):
            _move(widget, start + QtCore.QPoint(distance, 0), right)
        _release(widget, start + QtCore.QPoint(45, 0), right)
        _quiet(qapp)
        np.testing.assert_allclose(box.viewRange(), before)
        assert not reports, "the ignored drag moved no data range"
        _notches(widget, _point(widget, box), count=2)
        assert not np.allclose(box.viewRange(), before)
        assert _until(qapp, lambda: reports), "the next accepted gesture still settles"
        assert [key for key, _spans in reports] == [_HK]
    finally:
        _close(qapp, view)


def test_g5_a_left_drag_zoom_box_reports_once_after_release_with_its_span(qapp):
    view, reports = _offered_keyed_view(qapp)
    try:
        widget, box = _image_parts(view, _HK)
        left = QtCore.Qt.MouseButton.LeftButton
        start, end = _point(widget, box, (0.3, 0.3)), _point(widget, box, (0.6, 0.7))
        _press(widget, start, left)
        for step in range(1, 5):
            _move(widget, QtCore.QPoint(start.x() + (end.x() - start.x()) * step // 4,
                                        start.y() + (end.y() - start.y()) * step // 4), left)
        _quiet(qapp)
        assert not reports, "the zoom box changes nothing until it is let go"
        _release(widget, end, left)
        assert _until(qapp, lambda: reports)
        _quiet(qapp)
        assert len(reports) == 1 and reports[0][0] == _HK, reports
        np.testing.assert_allclose(np.ravel(reports[0][1]), np.ravel(box.viewRange()))
    finally:
        _close(qapp, view)


def test_g6_a_gesture_on_a_second_panel_inside_the_settle_time_reports_both_in_order(qapp):
    view, reports = _offered_keyed_view(qapp)
    try:
        widget, box = _image_parts(view, _HK)
        curve = view.keyed_panel(_H).plot
        _notches(widget, _point(widget, box), count=2)
        _notches(curve, _point(curve, curve.getViewBox()), count=2)  # back to back: no timer fires between them
        shown = (box.viewRange(), curve.getViewBox().viewRange()[0])
        assert _until(qapp, lambda: len(reports) >= 2)
        _quiet(qapp)
        assert [key for key, _spans in reports] == [_HK, _H], "the first panel's view is not lost"
        for (_key, spans), expected in zip(reports, shown, strict=True):
            np.testing.assert_allclose(np.ravel(spans), np.ravel(expected))
    finally:
        _close(qapp, view)


# ---- R: the region fit windows -----------------------------------------------------------------------------------------

def _region_window(qapp, tmp_path, ndim, *, start=None, shape=(30, 32, 34), data=None, name="follow_rsm.nexus"):
    from tests.core.test_fit_sources_1230 import rsm_payload
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import _axes, _volume, settle
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes(shape)
    tmp_path.mkdir(parents=True, exist_ok=True)
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.6, -0.7, 0.9)) if data is None else data(axes), name=name)
    window = RegionFitWindow(ndim=ndim)
    if start is not None:
        window.rows["start"].editor.setCurrentText(start)
    window.resize(1400, 1000)
    window.show()
    window.show_result(payload.inspection.path, payload)
    settle(qapp, window)
    return window, axes, payload


def _data_parts(window):
    """The data panel's view widget and view box (the keyed layout's first panel)."""
    return _image_parts(window.view, window.view.keyed_projection.panels[0].key)


def _bounds(window):
    return dict(dict(window.selection())["bounds"])


def _table(window):
    return [window.table.item(row, 0).text() for row in range(window.table.rowCount())]


def _inside(axis, low, high):
    """Indices of the bin centres in [low, high]; a typed bound holds six significant digits."""
    step = float(np.median(np.diff(axis)))
    return np.flatnonzero((axis >= low - 1e-3 * step) & (axis <= high + 1e-3 * step))


def _assert_bins(axis, bounds, indices):
    np.testing.assert_array_equal(_inside(axis, *bounds), indices)


def test_r1_both_region_windows_offer_follow_view_on_and_hide_it_with_surface(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close
    for ndim in (2, 3):
        window, _axes_, _payload = _region_window(qapp, tmp_path / str(ndim), ndim)
        try:
            switch = window.view.follow_view
            assert switch.isVisible() and switch.isChecked() and switch.toolTip(), ndim
            key = window.view.keyed_projection.panels[0].key
            assert window.view.keyed_region(key) is None, "on: the box is the view, so no rectangle"
            if ndim == 2:  # only the 2-D window edits its box with a rectangle; the 3-D window has none
                switch.setChecked(False)
                assert _until(qapp, lambda: window.view.keyed_region(key) is not None), \
                    "off: the rectangle edits the box"
                switch.setChecked(True)
                assert _until(qapp, lambda: window.view.keyed_region(key) is None), "on again: no rectangle"
            window.view.surface_toggle.click()
            assert _until(qapp, lambda: not switch.isVisible()), "Surface has no zoom: the switch hides with its row"
            window.view.surface_toggle.click()
            assert _until(qapp, switch.isVisible)
        finally:
            close(qapp, window)


def test_r2_a_settled_2d_zoom_sets_the_in_plane_rows_and_keeps_the_fit_with_the_next_fit_note(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    window, axes, _payload = _region_window(qapp, tmp_path, 2, start="Brightest spot")
    try:
        window.fit()
        settle(qapp, window)
        outcome, rows, before = window.outcome, _table(window), _bounds(window)
        assert outcome is not None and rows, window.status.text()
        widget, box = _data_parts(window)
        _notches(widget, _data_point(widget, box, 0.5, -0.6), count=3)
        zoomed = box.viewRange()
        assert _until(qapp, lambda: _bounds(window) != before)
        settle(qapp, window)
        after = _bounds(window)
        for name, axis, shown in zip("hk", axes, zoomed):
            inside = np.flatnonzero((axis >= shown[0]) & (axis <= shown[1]))
            assert 2 <= inside.size < axis.size, (name, shown)
            _assert_bins(axis, after[name], inside)
        assert after["l"] == before["l"], "the plane's own row is unchanged"
        assert window.outcome is outcome and _table(window) == rows, "the fit stays until Fit current"
        status = window.status.text()
        assert "Next fit:" in status and "the fit shown used" in status, status
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None and window.outcome is not outcome, window.status.text()
        assert "Next fit:" not in window.status.text()
        snapshot = window.host.snapshot
        for axis_values, name in zip(snapshot.axes, "hk"):
            _assert_bins(np.asarray(axis_values.values), after[name], np.arange(axis_values.values.size))
    finally:
        close(qapp, window)


def test_r3_a_3d_slice_zoom_sets_the_slices_two_axes_and_the_third_keeps_its_row(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    window, axes, _payload = _region_window(qapp, tmp_path, 3)
    try:
        normal = window.rows["plane"].current_value()
        in_plane = [name for name in "hkl" if name != normal]
        before = _bounds(window)
        lookup = dict(zip("hkl", axes))
        for count, sign in ((2, 1), (4, -1)):
            widget, box = _data_parts(window)
            _notches(widget, _point(widget, box, (0.45, 0.55)), count=count, sign=sign)
            zoomed = box.viewRange()
            assert _until(qapp, lambda: _bounds(window) != before), "the slice zoom changes the fitted box"
            settle(qapp, window)
            after = _bounds(window)
            for name, shown in zip(in_plane, zoomed):
                axis = lookup[name]
                inside = np.flatnonzero((axis >= shown[0]) & (axis <= shown[1]))
                _assert_bins(axis, after[name], inside)
            assert after[normal] == before[normal], "the slice's normal keeps its row"
            if sign < 0:
                assert any(after[name][0] < before[name][0] or after[name][1] > before[name][1] for name in in_plane), \
                    "zooming out can recover bins outside the previous box"
            before = after
    finally:
        close(qapp, window)


def test_r4_switched_off_the_rectangle_and_a_typed_row_keep_the_fit_with_the_note(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    window, axes, _payload = _region_window(qapp, tmp_path, 2, start="Brightest spot")
    try:
        window.view.follow_view.setChecked(False)
        window.fit()
        settle(qapp, window)
        outcome, rows = window.outcome, _table(window)
        assert outcome is not None, window.status.text()
        key = window.view.keyed_projection.panels[0].key
        window.view.keyed_panel(key).region.setPos((-0.9, -0.8))
        settle(qapp, window)
        assert window.outcome is outcome and _table(window) == rows, "a rectangle drag keeps the fit"
        assert "Next fit:" in window.status.text()
        _type_bounds(window.range_rows["h"], (float(axes[0][4]), float(axes[0][25])))
        settle(qapp, window)
        assert window.outcome is outcome and _table(window) == rows, "a typed box row keeps the fit"
        assert "Next fit:" in window.status.text()
    finally:
        close(qapp, window)


def test_r5_guard_what_is_fitted_still_clears_the_fit(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    window, _axes_, _payload = _region_window(qapp, tmp_path, 2, start="Brightest spot")
    try:
        changes = (
            ("profile", lambda: window.rows["profile"].editor.setCurrentIndex(2)),
            ("background", lambda: window.rows["background"].editor.setCurrentText("constant")),
            ("index", lambda: _type_line(window.rows["index"].editor, str(int(window.rows["index"].editor.text()) - 2))),
            ("plane", lambda: window.rows["plane"].editor.setCurrentText("k")),
            ("components", lambda: _type_line(window.rows["components"].editor, "2")),  # last: p2 needs a seed
        )
        for name, change in changes:
            window.fit()
            settle(qapp, window)
            assert window.outcome is not None, (name, window.status.text())
            change()
            settle(qapp, window)
            assert window.outcome is None and window.table.rowCount() == 0, f"{name}: what is fitted changed"
    finally:
        close(qapp, window)


def _type_line(editor, text):
    editor.selectAll()
    editor.insert(text)
    editor.editingFinished.emit()


def test_r7_guard_during_fit_all_a_zoom_changes_no_row(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import _batch_payloads, _provider, close, settle
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    payloads = _batch_payloads(tmp_path)
    first = payloads[0][0]
    window = RegionFitWindow(ndim=2)
    try:
        window.rows["start"].editor.setCurrentText("Brightest spot")
        window.configure_batch(_provider(payloads[:2]), source_root=tmp_path)
        window.resize(1400, 1000)
        window.show()
        window.show_result(first.inspection.path, first)
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
        before = _bounds(window)
        window.batch_btn.click()
        widget, box = _data_parts(window)
        _notches(widget, _point(widget, box, (0.4, 0.6)), count=3)
        settle(qapp, window, limit=120)
        _quiet(qapp)
        assert _bounds(window) == before, "Fit all locks the box: zooming changes only the view"
    finally:
        close(qapp, window)


def test_r8_view_all_sets_the_whole_box_and_past_the_3d_cap_shrinks_the_two_axes_about_their_centre(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    window, axes, _payload = _region_window(qapp, tmp_path / "plane", 2, start="Brightest spot")
    try:
        widget, box = _data_parts(window)
        whole = _bounds(window)
        _notches(widget, _point(widget, box), count=3)
        assert _until(qapp, lambda: _bounds(window) != whole)
        settle(qapp, window)
        widget, box = _data_parts(window)
        _click(widget, _point(widget, box))
        assert _until(qapp, lambda: _bounds(window)["h"] == whole["h"] and _bounds(window)["k"] == whole["k"])
    finally:
        close(qapp, window)
    window, axes, _payload = _region_window(qapp, tmp_path / "volume", 3, shape=(60, 64, 40))
    try:
        normal = window.rows["plane"].current_value()
        in_plane = [name for name in "hkl" if name != normal]
        before = _bounds(window)
        lookup = dict(zip("hkl", axes))
        third = _inside(lookup[normal], *before[normal]).size
        widget, box = _data_parts(window)
        _click(widget, _point(widget, box))
        assert _until(qapp, lambda: _bounds(window) != before)
        settle(qapp, window)
        after = _bounds(window)
        assert after[normal] == before[normal], "the third axis keeps its row"
        counts = [_inside(lookup[name], *after[name]).size for name in in_plane]
        assert third * counts[0] * counts[1] <= 100_000, counts
        for name, count in zip(in_plane, counts):
            axis = lookup[name]
            assert count < axis.size, "past the cap the box shrinks"
            inside = _inside(axis, *after[name])
            assert abs((inside[0] + inside[-1]) / 2 - (axis.size - 1) / 2) <= 1, "about the whole extent's centre"
        assert "100,000" in window.status.text(), window.status.text()
    finally:
        close(qapp, window)


def _two_peaks(axes):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import _volume
    return _volume(axes, (0.6, -0.7, 0.9), height=300.0) + _volume(axes, (-0.8, 0.9, 0.9), height=150.0, base=0.0)


def test_r9_a_kept_fit_of_another_box_does_not_seed_fit_all(qapp, tmp_path):
    from tests.core.test_fit_sources_1230 import rsm_payload
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import _axes, _provider, close, settle
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((30, 32, 34))
    payloads = [(rsm_payload(tmp_path, axes, _two_peaks(axes), name=name), None)
                for name in ("one_rsm.nexus", "two_rsm.nexus")]
    first = payloads[0][0]
    window = RegionFitWindow(ndim=2)
    try:
        window.rows["start"].editor.setCurrentText("Brightest spot")
        window.configure_batch(_provider(payloads), source_root=tmp_path)
        window.resize(1400, 1000)
        window.show()
        window.show_result(first.inspection.path, first)
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        outcome = window.outcome
        assert outcome is not None and outcome.flat_params()["p1.center_h"] == pytest.approx(0.6, abs=0.1), \
            window.status.text()
        before = _bounds(window)
        widget, box = _data_parts(window)
        _notches(widget, _data_point(widget, box, -0.8, 0.9), count=4)  # about the second peak, leaving the first
        assert _until(qapp, lambda: _bounds(window) != before)
        settle(qapp, window)
        after = _bounds(window)
        assert not after["h"][0] <= 0.6 <= after["h"][1], after
        assert window.outcome is outcome, "the fit stays until Fit current"
        admitted_seed = dict(window.run_settings("fit"))["seeds"][0][1]
        window.batch_btn.click()
        settle(qapp, window, limit=120)
        batch_seed = dict(window.host.held_receipt.request.settings)["seeds"][0][1]
        assert batch_seed == pytest.approx(admitted_seed)
        assert after["h"][0] <= batch_seed[0] <= after["h"][1], batch_seed
        outcomes = window.host.outcomes
        assert len(outcomes) == 2 and all(each.ok for each in outcomes), [each.message for each in outcomes]
        for each in outcomes:  # a Fit all keeps each fit's parameters, not its numerical result (compact)
            assert each.params["p1.center_h"] == pytest.approx(-0.8, abs=0.1)
    finally:
        close(qapp, window)


# ---- L: the 1-D fit windows --------------------------------------------------------------------------------------------

def _lineout_trace():
    x = np.linspace(-0.7, 0.3, 400)
    return x, 10.0 + 5.0 * x + 600.0 * np.exp(-0.5 * ((x + 0.25) / 0.03) ** 2)


def _peak_dialog(qapp):
    from xdart.gui.analysis.peak_fit_dialog import PeakFitDialog
    from xrd_tools.analysis.fit_snapshot import FitAxis, FitInputKey, FitInputSnapshot
    x, y = _lineout_trace()
    snapshot = FitInputSnapshot(FitInputKey("lineout", "lineout", "0" * 64, 1), (FitAxis("h", "r.l.u.", x),), y,
                                np.isfinite(y))
    dialog = PeakFitDialog()  # Int's own Peak Fit: the shared dialog
    dialog.resize(1400, 1000)
    dialog.set_vnext_trace(snapshot.trace_input())
    dialog.show()
    _until(qapp, lambda: dialog.fit_view.plot.getViewBox().sceneBoundingRect().width() > 50)
    _quiet(qapp, 0.3)
    return dialog, x


def _plot_parts(fit_view):
    return fit_view.plot, fit_view.plot.getViewBox()


def test_l1_peak_and_phase_fit_offer_follow_view_off_and_off_a_zoom_changes_no_range(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close
    from xdart.gui.analysis.phase_fit_dialog import PhaseFitDialog
    phase = PhaseFitDialog(vnext_submit=lambda *_args: None)
    lineout, _axes_ = _lineout_window(qapp, tmp_path, fit=False)
    try:
        for fit_view in (phase.fit_view, lineout.fit_dialog.fit_view):
            switch = fit_view.follow_view
            assert switch is not None and not switch.isChecked() and switch.toolTip()
            assert switch.property("helpTopic") == FOLLOW_TOPIC
    finally:
        _close(qapp, phase)
        close(qapp, lineout)
    dialog, _x = _peak_dialog(qapp)
    try:
        switch = dialog.fit_view.follow_view
        assert switch.isVisible() and not switch.isChecked(), "Int's Peak Fit: offered, off"
        texts = (dialog.range_lo.text(), dialog.range_hi.text(), dialog.full_btn.isChecked())
        widget, box = _plot_parts(dialog.fit_view)
        _notches(widget, _point(widget, box), count=3)
        _quiet(qapp)
        assert (dialog.range_lo.text(), dialog.range_hi.text(), dialog.full_btn.isChecked()) == texts
    finally:
        _close(qapp, dialog)


def test_l2_a_settled_zoom_sets_the_range_zooming_out_turns_full_on_and_a_y_zoom_changes_nothing(qapp):
    dialog, x = _peak_dialog(qapp)
    try:
        assert dialog.full_btn.isChecked()
        dialog.fit_view.follow_view.setChecked(True)
        widget, box = _plot_parts(dialog.fit_view)
        _notches(widget, _point(widget, box, (0.45, 0.5)), count=3)
        shown = box.viewRange()[0]
        assert _until(qapp, lambda: not dialog.full_btn.isChecked())
        _quiet(qapp)
        assert (float(dialog.range_lo.text()), float(dialog.range_hi.text())) == pytest.approx(shown, rel=1e-3)
        texts = (dialog.range_lo.text(), dialog.range_hi.text())
        axis = dialog.fit_view.plot.getPlotItem().getAxis("left")
        # on the axis strip itself: with grid lines on, the axis's bounding rect covers the plot area, and a wheel
        # there zooms both axes
        old_y = tuple(box.viewRange()[1])
        _notches(widget, widget.mapFromScene(axis.mapRectToScene(axis.rect()).center()), count=2)
        assert not np.allclose(box.viewRange()[1], old_y), "the vertical wheel actually zoomed"
        np.testing.assert_allclose(box.viewRange()[0], shown)
        _quiet(qapp)
        assert (dialog.range_lo.text(), dialog.range_hi.text()) == texts, "a y-only zoom changes no range"
        _notches(widget, _point(widget, box), count=8, sign=-1)
        assert _until(qapp, dialog.full_btn.isChecked), "zoomed out past the trace: Full"
        assert dialog.whole_trace()
    finally:
        _close(qapp, dialog)


def test_l3_a_typed_range_zooms_the_plot_and_stays_as_typed_and_full_zooms_out(qapp):
    dialog, x = _peak_dialog(qapp)
    try:
        dialog.fit_view.follow_view.setChecked(True)
        reports = []
        dialog.fit_view.viewFollowed.connect(reports.append)
        widget, box = _plot_parts(dialog.fit_view)
        dialog.full_btn.click()
        _type_bounds(dialog.range_row, (-0.4, -0.1))
        assert _until(qapp, lambda: np.allclose(box.viewRange()[0], (-0.4, -0.1), atol=1e-6))
        _quiet(qapp)
        assert not reports, "the plot following a typed range is no gesture"
        assert (dialog.range_lo.text(), dialog.range_hi.text()) == ("-0.4", "-0.1")
        dialog.full_btn.click()
        assert _until(qapp, lambda: box.viewRange()[0][0] <= x[0] and box.viewRange()[0][1] >= x[-1])
        _quiet(qapp)
        assert not reports and dialog.whole_trace()
    finally:
        _close(qapp, dialog)


def test_l4_following_hides_the_band_and_off_brings_it_back_at_the_range(qapp):
    dialog, _x = _peak_dialog(qapp)
    try:
        assert dialog.fit_view.fit_range is not None, "off: the band shows the range"
        dialog.fit_view.follow_view.setChecked(True)
        assert dialog.fit_view.fit_range is None, "on: the range is the visible plot, so no band"
        dialog.full_btn.click()
        _type_bounds(dialog.range_row, (-0.4, -0.1))
        qapp.processEvents()
        assert dialog.fit_view.fit_range is None
        dialog.fit_view.follow_view.setChecked(False)
        assert dialog.fit_view.fit_range == pytest.approx((-0.4, -0.1))
    finally:
        _close(qapp, dialog)


def test_l5_phase_fits_range_follows_the_view_the_same_way(qapp):
    from tests.xdart.scattering.test_fit_tools_preservation import _peaks, _trace
    from xdart.gui.analysis.phase_fit_dialog import PhaseFitDialog
    dialog = PhaseFitDialog(vnext_submit=lambda *_args: None)  # its host's submit; this row fits nothing
    try:
        trace, _anchor = _trace(*_peaks())
        dialog.resize(1400, 1000)
        dialog.set_vnext_trace(trace)
        dialog.show()
        widget, box = _plot_parts(dialog.fit_view)
        _until(qapp, lambda: box.sceneBoundingRect().width() > 50)
        _quiet(qapp, 0.3)
        assert dialog.full_btn.isChecked()
        dialog.fit_view.follow_view.setChecked(True)
        _notches(widget, _point(widget, box, (0.5, 0.5)), count=3)
        shown = box.viewRange()[0]
        assert _until(qapp, lambda: not dialog.full_btn.isChecked())
        _quiet(qapp)
        low, high = (float(editor.text()) for editor in dialog.fit_range_row.editors)
        assert (low, high) == pytest.approx(shown, rel=1e-3)
    finally:
        _close(qapp, dialog)


def _lineout_window(qapp, tmp_path, *, fit=True):
    from tests.core.test_fit_sources_1230 import rsm_payload
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import _axes, _volume, settle
    from xdart.gui.tabs.rsm.fit_windows import RSMLineoutWindow
    axes = _axes((30, 32, 34))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.45, -0.6, 0.3)), name="lineout_rsm.nexus")
    window = RSMLineoutWindow()
    window.resize(1400, 1000)
    window.show()
    window.show_result(payload.inspection.path, payload)
    settle(qapp, window)
    if not fit:
        return window, axes
    dialog = window.fit_dialog
    dialog.auto_check.setChecked(False)
    dialog.model_combo.setCurrentIndex(0)
    dialog.fit_btn.click()
    settle(qapp, window)
    assert window.host.shown_outcome is not None and window.host.shown_outcome.ok, dialog.status.text()
    return window, axes


def test_l6_a_1d_zoom_keeps_the_fit_with_the_next_fit_note_until_fit(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    window, _axes_ = _lineout_window(qapp, tmp_path)
    try:
        dialog = window.fit_dialog
        shown = window.host.shown_outcome
        dialog.fit_view.follow_view.setChecked(True)
        widget, box = _plot_parts(dialog.fit_view)
        _notches(widget, _point(widget, box, (0.45, 0.5)), count=3)
        assert _until(qapp, lambda: not dialog.full_btn.isChecked())
        settle(qapp, window)
        assert window.host.shown_outcome is shown, "the fit stays until the next Fit"
        status = dialog.status.text()
        assert "Next fit: h " in status and "the fit shown used h " in status, status
        dialog.fit_btn.click()
        settle(qapp, window)
        assert window.host.shown_outcome is not shown and "Next fit:" not in dialog.status.text()
    finally:
        close(qapp, window)


@pytest.mark.parametrize("offer_follow", [False, True], ids=["bare", "with-follow-view"])
def test_l7_a_long_title_shortens_and_the_bars_last_control_stays_inside(qapp, offer_follow):
    from xdart.gui.tabs.scattering.fit_view import FitView
    holder = QtWidgets.QWidget()
    holder.setFixedWidth(480)
    layout = QtWidgets.QVBoxLayout(holder)
    view = FitView(top_bar=True, follow_view=False) if offer_follow else FitView(top_bar=True)
    layout.addWidget(view)
    try:
        long = "a trace title far longer than the bar can show " * 6
        view.set_title(long)
        holder.resize(480, 500)
        holder.show()
        assert _until(qapp, view.isVisible)
        _quiet(qapp, 0.2)
        assert view.minimumSizeHint().width() <= 480, "the title does not set the fit plot's width"
        last = view.follow_view if offer_follow else view.log_scale
        assert last.isVisible()
        right = last.mapTo(holder, QtCore.QPoint(last.width(), 0)).x()
        assert right <= holder.width(), "the bar's last control stays inside"
        assert long.strip() in view.title.toolTip(), "the whole title in its tooltip"
    finally:
        _close(qapp, holder)


def test_l8_view_all_in_a_1d_window_turns_full_on(qapp):
    dialog, _x = _peak_dialog(qapp)
    try:
        dialog.fit_view.follow_view.setChecked(True)
        widget, box = _plot_parts(dialog.fit_view)
        plot = dialog.fit_view.plot.getPlotItem()
        for name, view_all in (("middle-click", lambda: _click(widget, _point(widget, box))),
                               ("the menu's View All", box.menu.viewAll.trigger),
                               ("the plot's A button", lambda: plot.autoBtn.clicked.emit(plot.autoBtn))):
            _notches(widget, _point(widget, box, (0.45, 0.5)), count=3)
            assert _until(qapp, lambda: not dialog.full_btn.isChecked()), name
            _quiet(qapp)
            view_all()
            assert _until(qapp, dialog.full_btn.isChecked), f"{name}: View all turns Full on (his pick)"
            assert dialog.whole_trace(), name
    finally:
        _close(qapp, dialog)


def test_l9_a_settled_zoom_on_the_residual_plot_sets_the_range_from_the_fit_plot(qapp):
    dialog, _x = _peak_dialog(qapp)
    try:
        dialog.fit_view.follow_view.setChecked(True)
        lower = dialog.fit_view.residuals
        _notches(lower, _point(lower, lower.getViewBox(), (0.45, 0.5)), count=3)  # the fit plot's x follows it
        shown = dialog.fit_view.plot.getViewBox().viewRange()[0]
        assert _until(qapp, lambda: not dialog.full_btn.isChecked())
        _quiet(qapp)
        assert (dialog.range_lo.text(), dialog.range_hi.text()) == (f"{shown[0]:.4g}", f"{shown[1]:.4g}")
    finally:
        _close(qapp, dialog)



def test_l10_ints_and_stitchs_own_peak_and_phase_fit_windows_offer_follow_view_off(qapp, tmp_path):
    """The kickoff's consumers beyond L1's: the Peak Fit and Phase Fit windows that Int's and Stitch's pages mount."""
    from tests.xdart.scattering.test_fit_tools_preservation import _close_page, _page
    from tests.xdart.scattering.test_phase_reference_overlays import _stitch

    def offered_off(dialog, name):
        switch = dialog.fit_view.follow_view
        assert switch is not None and switch.isVisibleTo(dialog) and not switch.isChecked(), f"{name}: offered, off"
        assert switch.toolTip() and switch.property("helpTopic") == FOLLOW_TOPIC, name

    page = _page()
    try:
        for kind in ("peak", "phase"):
            page._open_analysis_mount(kind)
            qapp.processEvents()
            offered_off(getattr(page, f"_{kind}_dialog"), f"Int's {kind} fit")
    finally:
        _close_page(page, qapp)
    with _stitch(qapp, tmp_path / "stitch") as (stitch, _view, _payload):
        for kind, tool in (("peak", "peak_fit"), ("phase", "phase_analysis")):
            stitch.tools.page_tool(tool).click()
            qapp.processEvents()
            offered_off(stitch._fit_hosts[kind].dialog, f"Stitch's {kind} fit")

# ---- X: the export records the fit shown -------------------------------------------------------------------------------

def _run_notebook(path):
    import nbformat
    notebook = nbformat.reads(path.read_text("utf-8"), as_version=4)
    namespace = {"NOTEBOOK_HEADLESS": True}
    for cell in notebook.cells:
        if cell.cell_type == "code":
            exec(cell.source, namespace)
    return namespace


def test_x1_a_region_export_after_a_typed_box_edit_records_the_fit_shown(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    window, axes, _payload = _region_window(qapp, tmp_path, 2, start="Brightest spot")
    try:
        window.fit()
        settle(qapp, window)
        outcome, fitted = window.outcome, _bounds(window)
        assert outcome is not None, window.status.text()
        _type_bounds(window.range_rows["h"], (float(axes[0][14]), float(axes[0][26])))
        settle(qapp, window)
        assert _bounds(window)["h"] != fitted["h"]
        destination = tmp_path / "shown.ipynb"
        window.export_to(destination)
        settle(qapp, window)
        namespace = _run_notebook(destination)
        assert dict(dict(namespace["recipe"].input.selection)["bounds"]) == fitted, "the box of the fit shown"
        replay = namespace["outcome"].result.payload
        for key, value in outcome.flat_params().items():
            if key.startswith("p1.") and not key.endswith("_err"):
                assert replay.flat_params()[key] == pytest.approx(value, rel=1e-6, abs=1e-12), key
    finally:
        close(qapp, window)


def test_x2_a_peak_fit_export_after_a_new_range_records_the_range_of_the_fit_shown(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    window, _axes_ = _lineout_window(qapp, tmp_path)
    try:
        dialog = window.fit_dialog
        fitted = window.host.snapshot.axes[0].values
        fitted = (float(np.min(fitted[np.isfinite(window.host.snapshot.values)])),
                  float(np.max(fitted[np.isfinite(window.host.snapshot.values)])))
        dialog.full_btn.click()
        _type_bounds(dialog.range_row, (round(fitted[0] / 2, 3), round(fitted[1] / 2, 3)))
        settle(qapp, window)
        destination = tmp_path / "peak.ipynb"
        window.host.export_to(destination)
        namespace = {"NOTEBOOK_HEADLESS": True}
        import nbformat
        for cell in nbformat.reads(destination.read_text("utf-8"), as_version=4).cells:
            if cell.cell_type == "code" and "recipe" not in namespace:
                exec(cell.source, namespace)
        assert dict(namespace["recipe"].settings)["fit_bounds"] == pytest.approx(fitted, rel=1e-6)
    finally:
        close(qapp, window)


# ---- E: the evaluation-limit status ------------------------------------------------------------------------------------

_STRIP = np.array([1, 5, 2, 4, 3, 5, 1, 2]) / 3.0


def _strip_beside_a_peak(axes):
    """A peak on a sloped base, and beside it, inside the box, a one-row strip twenty times as bright (eight h bins at
    one k row, through the peak's l planes), varying along h."""
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import _volume
    data = _volume(axes, (0.6, -0.7, 0.9))
    data[10:18, 26, 22:27] = 20 * 200.0 * _STRIP[:, None]
    return data


def test_e1_an_evaluation_limit_names_where_the_automatic_seed_landed_and_a_box_without_the_strip_converges(
        qapp, tmp_path, monkeypatch):
    from scipy import optimize
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    from xrd_tools.help_topics import next_step
    window, axes, _payload = _region_window(qapp, tmp_path, 2, start="Brightest spot", data=_strip_beside_a_peak,
                                            name="strip_rsm.nexus")
    try:
        seed = dict(window.run_settings("fit"))["seeds"][0][1]
        h, k = (int(np.argmin(np.abs(axis - centre))) for axis, centre in zip(axes[:2], seed))
        assert abs(k - 26) <= 1 and 10 <= h < 18, "the automatic seed's neighbourhood is the strip"
        least_squares = optimize.least_squares

        def short_fit(*args, **kwargs):
            # Keep the real fit and classification, but ensure SciPy reaches its evaluation limit on every platform.
            kwargs["max_nfev"] = 4
            return least_squares(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(optimize, "least_squares", short_fit)
            window.fit()
            settle(qapp, window)

        code = "FIT_EVALUATION_LIMIT"
        status = window.status.text()
        assert status.startswith(code) and next_step(code) in status, status
        number = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
        location = re.search(rf"The automatic seed is the brightest spot in the box, at h {number}, k {number}", status)
        assert location is not None, status
        assert tuple(map(float, location.groups())) == pytest.approx(seed, rel=1e-5, abs=1e-8)
        _type_bounds(window.range_rows["k"], (float(axes[1][0]), float(axes[1][24])))
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None and window.outcome.diagnostics.success, window.status.text()
        assert window.outcome.flat_params()["p1.center_h"] == pytest.approx(0.6, abs=0.1)
    finally:
        close(qapp, window)


def test_e2_the_evaluation_limit_step_leads_with_the_box_and_the_guide_says_the_same():
    from pathlib import Path
    from xrd_tools.help_topics import GUIDE_DIR, get_topic, next_step
    step = next_step("FIT_EVALUATION_LIMIT")
    assert step.startswith("Next action: narrow the box about the peak, leaving out bright features beside it"), step
    guide = Path(GUIDE_DIR, "region-fit.html").read_text("utf-8")
    topic = get_topic("region-fit.background").text
    for text in (guide, topic):
        flat = " ".join(text.split())
        assert "narrow the box about the peak" in flat and "brightest spot in the box" in flat
