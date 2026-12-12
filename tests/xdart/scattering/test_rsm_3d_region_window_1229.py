"""RSM-3D-REGION-WINDOW-1229 frozen rows: the region fit windows after his live check of the 3-D window on dev.

His words: "the 3d fitting window is still not very clear to me. there is no follow view here. i hit fit current and it
didn't work. it took a while before ss2. i still can't scroll in the message window at the bottom"; "also is it possibl
for the data and the fit view to share the same axes and range controls here? it is better if they mirror each other
and will also save space used up by the controls". His picks: "Switch in both views", "Lock box while fitting", "The
box", "One shared scale", "Mirror there too", "Bring up the slices", "The box in the rows", "The box, fit side empty",
"Hold all, as Fit all", "Status codes in words", "Name what Fit all fits", "Plane normal in 3-D" and "Standard solver
to cap".

Typing is real key events into the row editors where a lock is under test (a disabled editor takes none). A held fit is
Fit current's input read held on the host's worker, so the fit is computing for as long as a row needs (the window
cannot tell it from a long solve).
"""
import re
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pyqtgraph.Qt import QtCore, QtTest, QtWidgets

from tests.xdart.scattering.test_ranges_from_view_1229 import (  # noqa: F401
    _bounds, _data_parts, _inside, _notches, _point, _quiet, _region_window, _type_bounds, _until, qapp)

#: The elapsed time in the running status.
_ELAPSED = re.compile(r"\b(\d+):(\d{2})\b")
#: a status code such as RECIPROCAL_TRANSFORM_REQUIRED
_CODE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
def _keys(editor, text):
    """Type ``text`` over ``editor``'s text with real key events, then Return: a disabled editor takes none."""
    editor.selectAll()
    QtTest.QTest.keyClicks(editor, text)
    QtTest.QTest.keyClick(editor, QtCore.Qt.Key.Key_Return)


def _held_fit(window):
    """Hold the next fit's input read on the host's worker until the returned gate is set. Returns (entered, gate,
    restore); call ``restore`` once the fit is asked for (the request keeps the held target)."""
    entered, gate = threading.Event(), threading.Event()
    current = window.host.current

    def held():
        target = current()
        if target is None:
            return None
        load = target.load

        def waiting():
            entered.set()
            if not gate.wait(60):
                raise TimeoutError("the test did not release Fit current's input")
            return load()

        return replace(target, load=waiting)

    window.host.current = held
    return entered, gate, lambda: setattr(window.host, "current", current)


def _start_held_fit(qapp, window):
    entered, gate, restore = _held_fit(window)
    try:
        window.fit_button.click()
        assert _until(qapp, entered.is_set) and window.host.computing, window.status.text()
    except BaseException:
        gate.set()
        raise
    finally:
        restore()
    return gate


def _gl(monkeypatch):
    """The window's OpenGL rule answered yes (offscreen has none), so the 3-D window opens on its 3-D view."""
    from xdart.gui.analysis import region_fit_window
    monkeypatch.setattr(region_fit_window, "opengl_available", lambda: True)


def _box(window, axes):
    """The box in the rows as one slice per axis of the result's grid."""
    bounds = _bounds(window)
    slices = []
    for name, axis in zip("hkl", axes):
        bins = _inside(axis, *bounds[name])
        slices.append(slice(int(bins[0]), int(bins[-1]) + 1))
    return tuple(slices)


def _scroll_between(widget, stop):
    """The nearest QScrollArea holding ``widget`` below its ancestor ``stop``, else None."""
    parent = widget.parentWidget()
    while parent is not None and parent is not stop:
        if isinstance(parent, QtWidgets.QScrollArea):
            return parent
        parent = parent.parentWidget()
    return None


def _card(widget):
    from xdart.gui.widgets.controls_panel import SectionCard
    parent = widget.parentWidget()
    while parent is not None and not isinstance(parent, SectionCard):
        parent = parent.parentWidget()
    return parent


# ---- B: the box and options held while Fit current runs (item 2) ---------------------------------------------------

def test_b1_his_case_a_typed_h_bound_while_fit_current_runs_changes_nothing_and_stop_ends_the_fit(qapp, tmp_path):
    """His live check: the 3-D window's first box from Brightest spot is 46 x 46 x 46 bins (97,336 points); Fit current
    runs; h's low bound is typed three bins lower (49 x 46 x 46 = 103,684 points, over the cap). On dev the typed box
    dropped the running fit, was refused, and the file name beside 3D Viewer went. Locked, the keys change no row, the
    fit runs on with the time it has run in the status, and Stop ends it at once with the box unlocked."""
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    from xdart.gui.analysis.peak_fit_dialog import STOP
    window, axes, payload = _region_window(qapp, tmp_path, 3, start="Brightest spot", shape=(60, 60, 60))
    gate = threading.Event()
    try:
        name = Path(payload.inspection.path).name
        bounds = _bounds(window)
        counts = [_inside(axis, *bounds[axis_name]).size for axis_name, axis in zip("hkl", axes)]
        assert counts == [46, 46, 46], counts
        h = axes[0]
        low = int(_inside(h, *bounds["h"])[0])
        editor = window.range_rows["h"].editors[0]
        before = editor.text()
        idle = window.batch_btn.text()
        gate = _start_held_fit(qapp, window)

        _keys(editor, f"{h[low - 3]:.6g}")
        status = window.status.text()
        assert window.host.computing and window.host.owner.wanted.action == "fit", (
            f"the typed box dropped the running fit: status {status!r}, title {window.view.title.text()!r}")
        assert editor.text() == before and _bounds(window) == bounds, "a locked row takes no keys"
        assert not editor.isEnabled() and not window.rows["profile"].editor.isEnabled() and window.view.regions_locked
        assert not window.fit_button.isEnabled()
        assert window.batch_btn.text() == STOP and window.batch_btn.isEnabled(), window.batch_btn.text()
        assert "Fit current" in window.batch_btn.toolTip(), window.batch_btn.toolTip()
        assert not window.pause_btn.isVisibleTo(window), "a single fit has no frames to pause between"
        assert not any(button.isEnabled() for button in window.export_actions.buttons.values()), (
            "an export cannot replace the running fit on its worker")
        assert _until(qapp, lambda: (match := _ELAPSED.search(window.status.text()))
                      and int(match[1]) * 60 + int(match[2]) > 0), window.status.text()
        assert "stop" in window.status.text().lower(), window.status.text()

        window.batch_btn.click()  # Stop
        assert not window.host.computing, window.status.text()
        assert window.status.text().startswith("Fit stopped after "), window.status.text()
        assert editor.isEnabled() and window.fit_button.isEnabled() and not window.view.regions_locked
        assert window.batch_btn.text() == idle
        assert all(button.isEnabled() for button in window.export_actions.buttons.values())
        gate.set()
        settle(qapp, window)
        assert window.outcome is None and _bounds(window) == bounds
        assert window.view.title.text() == name, "the file name beside 3D Viewer stays"
    finally:
        gate.set()
        close(qapp, window)


def test_b2_the_2d_window_holds_all_options_too_and_a_fit_that_ends_by_itself_unlocks(qapp, tmp_path):
    """His "Hold all, as Fit all": profile, background, components, seeds and Start at lock with the box; the time
    stops with the fit, so its outcome stays in the status."""
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    from xdart.gui.analysis.peak_fit_dialog import STOP
    window, axes, _payload = _region_window(qapp, tmp_path, 2)
    gate = threading.Event()
    try:
        bounds = _bounds(window)
        editor = window.range_rows["h"].editors[1]
        before = editor.text()
        idle = window.batch_btn.text()
        gate = _start_held_fit(qapp, window)
        _keys(editor, f"{axes[0][5]:.6g}")
        assert window.host.computing and editor.text() == before and _bounds(window) == bounds
        for name in ("start", "plane", "index", "components", "profile", "background", "use_uncertainties"):
            assert not window.rows[name].editor.isEnabled(), name
        assert not any(row.isEnabled() for rows in window.seed_rows for row in rows)
        assert window.view.regions_locked and not window.fit_button.isEnabled() and window.batch_btn.text() == STOP
        gate.set()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
        assert window.status.text().startswith("Fit complete"), window.status.text()
        _quiet(qapp, 1.3)
        assert window.status.text().startswith("Fit complete"), "the time stops with the fit"
        assert editor.isEnabled() and window.rows["profile"].editor.isEnabled() and window.fit_button.isEnabled()
        assert not window.view.regions_locked and window.batch_btn.text() == idle
    finally:
        gate.set()
        close(qapp, window)


@pytest.mark.parametrize("stop", [False, True], ids=["finish", "stop"])
def test_b3_page_changes_wait_for_the_end_of_fit_current(qapp, tmp_path, stop):
    """His "Hold all, as Fit all": a result, Main view or Project change from the RSM page waits and applies when the
    fit ends or Stop is pressed."""
    from tests.core.test_fit_sources_1230 import rsm_payload
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import _provider, _volume, close, settle
    window, axes, payload = _region_window(qapp, tmp_path, 3, start="Main view")
    gate = threading.Event()
    try:
        other = rsm_payload(tmp_path, axes, _volume(axes, (0.2, -0.3, 0.4)), name="other_rsm.nexus")
        project = tmp_path / "project"
        project.mkdir()
        provider = _provider([(other, None)])
        name = Path(payload.inspection.path).name
        bounds = _bounds(window)
        narrower = tuple((axis_name, (float(axis[4]), float(axis[-5]))) for axis_name, axis in zip("hkl", axes))
        gate = _start_held_fit(qapp, window)
        window.set_main_view(narrower, indices=(10, 10, 10))
        window.show_result(other.inspection.path, other)
        window.configure_batch(provider, source_root=project)
        assert window.host.computing and window.host.owner.wanted.action == "fit", window.status.text()
        assert _bounds(window) == bounds and window.view.title.text() == name, "both wait for the fit"
        assert window.source_root is None, "Project waits with the other page changes"
        if stop:
            window.batch_btn.click()
            assert not window.host.computing, window.status.text()
        gate.set()
        settle(qapp, window)
        assert window.view.title.text() == Path(other.inspection.path).name, "the result change applied at the end"
        assert window.source_root == project
        shown = _bounds(window)
        for axis_name, axis in zip("hkl", axes):
            np.testing.assert_array_equal(_inside(axis, *shown[axis_name]), np.arange(4, axis.size - 4))
    finally:
        gate.set()
        close(qapp, window)


def test_b4_closing_the_window_mid_fit_ends_the_run_and_the_reopened_window_fits_again(qapp, tmp_path):
    """Advisor row: a fit dropped by closing the window (no host terminal) leaves no run state behind."""
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    from xdart.gui.analysis.peak_fit_dialog import STOP
    window, _axes, payload = _region_window(qapp, tmp_path, 3)
    gate = threading.Event()
    try:
        gate = _start_held_fit(qapp, window)
        window.close()
        assert _until(qapp, lambda: not window.host.computing, limit=5), "closing drops the running fit"
        gate.set()
        settle(qapp, window)
        window.show()
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        assert window.fit_button.isEnabled() and window.range_rows["h"].editors[0].isEnabled()
        assert window.rows["profile"].editor.isEnabled() and not window.view.regions_locked
        assert window.batch_btn.text() != STOP and not _ELAPSED.search(window.status.text())
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
    finally:
        gate.set()
        close(qapp, window)


def test_b5_a_follow_view_zoom_while_fit_current_runs_moves_only_the_view(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    window, _axes, _payload = _region_window(qapp, tmp_path, 3)
    gate = threading.Event()
    try:
        assert window.view.follow_view.isChecked()
        bounds = _bounds(window)
        gate = _start_held_fit(qapp, window)
        widget, box = _data_parts(window)
        original = box.viewRange()
        _notches(widget, _point(widget, box), count=2)
        assert box.viewRange() != original, "the wheel really zoomed the view"
        _quiet(qapp, 1.0)
        assert window.host.computing and window.host.owner.wanted.action == "fit", window.status.text()
        assert _bounds(window) == bounds, "a zoom during Fit current changes only the view"
        gate.set()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
    finally:
        gate.set()
        close(qapp, window)


def test_b6_changing_the_live_batch_list_does_not_invalidate_fit_current(qapp, tmp_path):
    """A pending page selection does not change the admitted single-fit input."""
    from tests.core.test_fit_sources_1230 import rsm_payload
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import _provider, _volume, close, settle

    window, axes, payload = _region_window(qapp, tmp_path, 2)
    gate = threading.Event()
    try:
        replacement = rsm_payload(tmp_path, axes, _volume(axes, (0.2, -0.3, 0.4)), name="selected.nexus")
        selected = [(payload, None)]
        window.configure_batch(lambda bounds: _provider(selected)(bounds), source_root=tmp_path)
        settle(qapp, window)
        gate = _start_held_fit(qapp, window)
        selected[:] = [(replacement, None)]
        gate.set()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
        assert window.host.shown_snapshot.key.path == payload.inspection.path
    finally:
        gate.set()
        close(qapp, window)


def test_b7_stop_keeps_the_previous_fit_and_its_input(qapp, tmp_path):
    """Stopping the new single fit leaves the previously adopted fit on screen."""
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle

    window, _axes, _payload = _region_window(qapp, tmp_path, 2)
    gate = threading.Event()
    try:
        window.fit_button.click()
        settle(qapp, window)
        outcome, snapshot = window.outcome, window.host.shown_snapshot
        assert outcome is not None, window.status.text()
        gate = _start_held_fit(qapp, window)
        window.batch_btn.click()
        assert not window.host.computing, "Stop is available during a single fit, without a Batch provider"
        gate.set()
        settle(qapp, window)
        assert window.outcome is outcome
        assert window.host.shown_snapshot is snapshot and window.fit_button.isEnabled()
    finally:
        gate.set()
        close(qapp, window)


# ---- E: the file name beside 3D Viewer after a refusal (item 5) ----------------------------------------------------

def test_e1_a_refused_box_with_nothing_fitted_keeps_the_file_name_beside_3d_viewer(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    window, axes, payload = _region_window(qapp, tmp_path, 3, start="Brightest spot", shape=(60, 60, 60))
    try:
        name = Path(payload.inspection.path).name
        assert window.view.title.text() == name and window.outcome is None and not window.host.computing
        low = int(_inside(axes[0], *_bounds(window)["h"])[0])
        _keys(window.range_rows["h"].editors[0], f"{axes[0][low - 3]:.6g}")
        settle(qapp, window)
        assert window.status.text().startswith("FIT_REGION_POINT_LIMIT"), window.status.text()
        assert window.view.title.text() == name, "the file name beside 3D Viewer stays after a refusal"
    finally:
        close(qapp, window)


# ---- F: Follow view in both views of the 3-D window (item 1) -------------------------------------------------------

def test_f1_follow_view_sits_beside_slices_in_the_3d_view_and_a_click_brings_up_the_slices(qapp, tmp_path,
                                                                                          monkeypatch):
    """His "Switch in both views" and "Bring up the slices": on in the 3-D view, a click brings up the slices with
    Follow view still on; on the slices it sits on the panels' row and turns off; off in the 3-D view, a click turns it
    on and brings up the slices."""
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    _gl(monkeypatch)
    window, _axes, _payload = _region_window(qapp, tmp_path, 3)
    try:
        view = window.view
        switch, bar = view.follow_view, view.slices_toggle.parentWidget()
        assert view.volume_shown
        assert switch.isVisibleTo(window) and switch.isEnabled() and switch.isChecked()
        assert switch.parentWidget() is bar, "in the top bar beside Slices"
        QtTest.QTest.mouseClick(switch, QtCore.Qt.MouseButton.LeftButton)
        settle(qapp, window)
        assert not view.volume_shown and view.slices_toggle.isChecked(), "the slices come up"
        assert switch.isChecked() and switch.isVisibleTo(window) and switch.parentWidget() is not bar
        QtTest.QTest.mouseClick(switch, QtCore.Qt.MouseButton.LeftButton)
        settle(qapp, window)
        assert not switch.isChecked(), "on the slices it turns off"
        view.slices_toggle.click()
        settle(qapp, window)
        assert view.volume_shown and switch.isVisibleTo(window) and switch.parentWidget() is bar
        assert not switch.isChecked()
        QtTest.QTest.mouseClick(switch, QtCore.Qt.MouseButton.LeftButton)
        settle(qapp, window)
        assert not view.volume_shown and switch.isChecked(), "off in the 3-D view: on, with the slices up"
    finally:
        close(qapp, window)


# ---- M: the mirrored data and fit views (item 3) ---------------------------------------------------------------------

def _mirrored(window, views):
    data_view, fit_view = views
    own = (data_view.intensity, data_view.color_map, data_view.log_scale, data_view.range_card)
    copies = (fit_view.intensity, fit_view.color_map, fit_view.log_scale, fit_view.range_card)
    assert all(widget.isVisibleTo(window) for widget in own), "one intensity row and one Display ranges card"
    assert not any(widget.isVisibleTo(window) for widget in copies), "the fit view mirrors them"
    assert data_view.title.isVisibleTo(window) and fit_view.title.isVisibleTo(window)


def _cropped(window, axes, payload, data_view):
    box = _box(window, axes)
    crop = np.asarray(payload.intensity, dtype=float)[box]
    np.testing.assert_allclose(data_view.projection.values, crop, rtol=1e-6)
    for drawn, axis, part in zip(data_view.projection.axes, axes, box):
        np.testing.assert_allclose(drawn, axis[part])
    return box


def _same_frame(data_view, fit_view):
    data, model = data_view.projection, fit_view.projection
    assert model.values.shape == data.values.shape, "both views draw the same frame"
    assert model.labels == data.labels
    for data_axis, model_axis in zip(data.axes, model.axes, strict=True):
        np.testing.assert_array_equal(model_axis, data_axis)


def test_m1_the_3d_view_mirrors_one_set_of_controls_and_shows_the_data_cropped_to_the_box(qapp, tmp_path,
                                                                                          monkeypatch):
    """His "The box" and "The box, fit side empty": before any fit, the data cropped to the box in the rows, and the
    fit side says Fit current draws the model there."""
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    from tests.xdart.scattering.test_volume_view import _settled
    _gl(monkeypatch)
    window, axes, payload = _region_window(qapp, tmp_path, 3)
    try:
        data_view, fit_view = window.comparison.views
        h = axes[0]
        _type_bounds(window.range_rows["h"], (f"{h[8]:.6g}", f"{h[20]:.6g}"))
        settle(qapp, window)
        _mirrored(window, window.comparison.views)
        _settled(data_view)
        assert _cropped(window, axes, payload, data_view)[0] == slice(8, 21)
        assert fit_view.projection is None and "Fit current" in fit_view.notice.text(), fit_view.notice.text()
    finally:
        close(qapp, window)


def test_m2_after_a_fit_both_show_the_box_in_the_rows_and_the_model_where_its_own_box_overlaps(qapp, tmp_path,
                                                                                               monkeypatch):
    """His "The box in the rows": a box edit after the fit shows at once, the shown fit's model where its own box
    overlaps the new one, blank elsewhere."""
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    from tests.xdart.scattering.test_volume_view import _settled
    _gl(monkeypatch)
    window, axes, payload = _region_window(qapp, tmp_path, 3)
    try:
        data_view, fit_view = window.comparison.views
        h = axes[0]
        _type_bounds(window.range_rows["h"], (f"{h[8]:.6g}", f"{h[20]:.6g}"))
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        fitted = window.outcome
        assert fitted is not None, window.status.text()
        _settled(data_view)
        _settled(fit_view)
        _cropped(window, axes, payload, data_view)
        _same_frame(data_view, fit_view)
        np.testing.assert_allclose(fit_view.projection.values, fitted.model(), rtol=1e-6)
        # amended at implementation, its red recorded first: the lower bound lies midway between bins 4 and 5, as h[5]'s
        # six-digit text lies above its centre and the box selects centres exactly, as the fit does
        _type_bounds(window.range_rows["h"], (f"{(h[4] + h[5]) / 2:.6g}", f"{h[18]:.6g}"))
        settle(qapp, window)
        _settled(data_view)
        _settled(fit_view)
        assert window.outcome is fitted, "the fit stays shown until Fit current"
        box = _cropped(window, axes, payload, data_view)
        assert box[0] == slice(5, 19)
        _same_frame(data_view, fit_view)
        model = np.asarray(fit_view.projection.values, dtype=float)
        assert np.isnan(model[:3]).all(), "blank outside the fitted box"
        np.testing.assert_allclose(model[3:], fitted.model()[:-2], rtol=1e-6)

        _type_bounds(window.range_rows["h"], (f"{h[0]:.6g}", f"{h[5]:.6g}"))
        settle(qapp, window)
        _settled(data_view)
        _settled(fit_view)
        assert window.outcome is fitted
        assert _cropped(window, axes, payload, data_view)[0] == slice(0, 6)
        _same_frame(data_view, fit_view)
        assert np.isnan(fit_view.projection.values).all(), "disjoint boxes have no model voxels in the new frame"
    finally:
        close(qapp, window)


def test_m3_one_intensity_row_colours_both_views_and_auto_ranges_return_to_the_box(qapp, tmp_path, monkeypatch):
    """His "One shared scale": equal colours mean equal intensity; "Auto in the shared ranges returns to the box"."""
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    from tests.xdart.scattering.test_rsm_fit_windows_ui_1229_review import _set_display_bounds
    from tests.xdart.scattering.test_volume_view import _settled
    from xrd_tools.rsm.volume_render import volume_levels, volume_rgba
    _gl(monkeypatch)
    window, _axes, _payload = _region_window(qapp, tmp_path, 3)
    try:
        data_view, fit_view = window.comparison.views
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
        _settled(data_view)
        _settled(fit_view)
        levels = volume_levels(data_view.projection.values)
        np.testing.assert_array_equal(
            fit_view.rgba, volume_rgba(fit_view.projection.values, levels=levels),
            err_msg="Autoscale colors the fit at the data's resolved intensity levels",
        )
        data_view.intensity.set_absolute_limits(5, 20)
        settle(qapp, window)
        _settled(fit_view)
        assert fit_view.intensity.values() == data_view.intensity.values()
        np.testing.assert_array_equal(fit_view.rgba, volume_rgba(fit_view.projection.values, levels=(5, 20)))
        data_view.color_map.setCurrentIndex((data_view.color_map.currentIndex() + 1) % data_view.color_map.count())
        data_view.log_scale.click()
        settle(qapp, window)
        _settled(fit_view)
        assert fit_view.color_map.currentText() == data_view.color_map.currentText()
        assert fit_view.log_scale.isChecked() == data_view.log_scale.isChecked() is True
        shape = data_view.projection.values.shape
        h = data_view.projection.axes[0]
        _set_display_bounds(data_view, (h[2], h[-3]))
        settle(qapp, window)
        _settled(data_view)
        _settled(fit_view)
        assert data_view.rgba.shape[0] == fit_view.rgba.shape[0] == shape[0] - 4, "one range card crops both"
        _set_display_bounds(data_view, ("", ""))
        settle(qapp, window)
        _settled(data_view)
        _settled(fit_view)
        assert data_view.rgba.shape[:3] == fit_view.rgba.shape[:3] == shape, "Auto returns to the box"
    finally:
        close(qapp, window)


def test_m4_the_3d_viewer_mirrors_the_same_way(qapp, tmp_path):
    """His "Mirror there too": the 3D Viewer window's comparison (the shared VolumeComparison)."""
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    from tests.xdart.scattering.test_volume_view import _settled
    from xrd_tools.rsm.volume_render import volume_rgba
    window, axes, payload = _region_window(qapp, tmp_path, 3)
    try:
        h = axes[0]
        _type_bounds(window.range_rows["h"], (f"{h[8]:.6g}", f"{h[20]:.6g}"))
        settle(qapp, window)
        window.view.page_tool("volume").click()
        settle(qapp, window)
        viewer = window.volume_window
        data_view, fit_view = viewer.views
        assert viewer.isVisible()
        _mirrored(viewer, viewer.views)
        _settled(data_view)
        assert _cropped(window, axes, payload, data_view)[0] == slice(8, 21)
        assert fit_view.projection is None and "Fit current" in fit_view.notice.text()
        window.fit()
        settle(qapp, window)
        _settled(fit_view)
        assert window.outcome is not None, window.status.text()
        _same_frame(data_view, fit_view)
        np.testing.assert_allclose(fit_view.projection.values, window.outcome.model(), rtol=1e-6)
        data_view.intensity.set_absolute_limits(5, 20)
        _settled(data_view)
        _settled(fit_view)
        np.testing.assert_array_equal(fit_view.rgba, volume_rgba(fit_view.projection.values, levels=(5, 20)))
    finally:
        close(qapp, window)


def test_m5_the_rsm_pages_one_view_3d_viewer_keeps_its_own_controls_and_the_whole_volume(qapp):
    """Unchanged: the RSM page's own 3D Viewer (one view)."""
    from tests.xdart.scattering.test_volume_view import _settled
    from xdart.gui.tabs.rsm.tool_windows import RSMVolumeWindow
    from xdart.gui.tabs.scattering.volume_view import VolumeProjection
    viewer = RSMVolumeWindow()
    try:
        viewer.show()
        cube = np.random.default_rng(1229).random((12, 13, 14)).astype(np.float32)
        axes = tuple(np.linspace(0.0, 1.0, size) for size in cube.shape)
        viewer.view.reconcile(VolumeProjection(cube, axes, ("H", "K", "L"), "whole"))
        _settled(viewer.view)
        for widget in (viewer.view.intensity, viewer.view.color_map, viewer.view.log_scale, viewer.view.range_card):
            assert widget.isVisibleTo(viewer)
        assert viewer.view.rgba.shape[:3] == cube.shape
    finally:
        viewer.shutdown()
        viewer.close()
        viewer.deleteLater()


@pytest.mark.parametrize(("log", "lower_side"), [(False, "data"), (True, "data"), (True, "fit")],
                         ids=["linear", "log-data-minimum", "log-fit-minimum"])
def test_m6_mirrored_autoscale_assigns_equal_colors_to_equal_intensities_on_both_sides(qapp, log, lower_side):
    """One shared scale uses the data's levels and, under Log, the same offset on unequal finite minima."""
    from tests.xdart.scattering.test_volume_view import _settled
    from xdart.gui.tabs.rsm.tool_windows import RSMVolumeWindow
    from xdart.gui.tabs.scattering.volume_view import VolumeProjection
    from xrd_tools.rsm.volume_render import volume_levels, volume_rgba

    shape = (5, 6, 7)
    axes = tuple(np.linspace(-1.0, 1.0, size) for size in shape)
    labels = ("H", "K", "L")
    data_minimum, model_minimum = (-20.0, -5.0) if lower_side == "data" else (-5.0, -20.0)
    data = np.linspace(data_minimum, 40.0, np.prod(shape), dtype=np.float32).reshape(shape)
    model = np.linspace(model_minimum, 20.0, np.prod(shape), dtype=np.float32).reshape(shape)
    reference = (2, 3, 4)
    data[reference] = model[reference] = 5.0
    viewer = RSMVolumeWindow(compare=True)
    try:
        viewer.show()
        viewer.show_comparison("comparison", VolumeProjection(data, axes, labels),
                               VolumeProjection(model, axes, labels), source="comparison")
        data_view, fit_view = viewer.views
        _settled(data_view)
        _settled(fit_view)
        data_view.color_map.setCurrentText("magma")
        if log:
            data_view.log_scale.click()
        _settled(data_view)
        _settled(fit_view)
        assert 0 < data_view.rgba[reference][3] < 255, "the reference is visible and within the scale"
        np.testing.assert_array_equal(fit_view.rgba[reference], data_view.rgba[reference],
                                      err_msg="equal intensity has equal color in both views")
        shown_data, shown_model = data, model
        if log:
            common_minimum = min(data_minimum, model_minimum)
            shown_data, shown_model = (
                np.log10(side.astype(np.float64) - common_minimum + 1.0).astype(np.float32)
                for side in (data, model)
            )
        levels = volume_levels(shown_data, log=log)
        np.testing.assert_array_equal(fit_view.rgba, volume_rgba(shown_model, colormap="magma", levels=levels))
    finally:
        viewer.shutdown()
        viewer.close()
        viewer.deleteLater()
        qapp.processEvents()


# ---- S: the scrollable bottom message box (item 4) -----------------------------------------------------------------

@pytest.mark.parametrize("ndim", [2, 3])
def test_s1_the_bottom_message_box_scrolls_a_long_status(qapp, tmp_path, ndim):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close
    window, _axes, _payload = _region_window(qapp, tmp_path, ndim)
    try:
        status = window.status
        scroll = _scroll_between(status, _card(status))
        assert scroll is not None, "the message box scrolls"
        assert status.wordWrap() and status.toolTip() and window.bottom_split.handle(1).toolTip()
        status.setText("\n".join(f"line {index}: one line of a long status" for index in range(40)))
        window.bottom_split.setSizes([900, 60])
        _quiet(qapp, 0.3)
        bar = scroll.verticalScrollBar()
        assert bar.maximum() > 0, "a status taller than the box scrolls"
        _notches(scroll, scroll.viewport().rect().center(), count=3, sign=-1)
        assert _until(qapp, lambda: bar.value() > 0), "the wheel scrolls the message itself"
    finally:
        close(qapp, window)


def test_s2_other_compact_cards_and_card_header_statuses_do_not_scroll(qapp):
    from xdart.gui.widgets.controls_panel import SectionCard
    for card in (SectionCard("", compact=True, collapsible=False), SectionCard("Title", collapsible=False)):
        try:
            assert _scroll_between(card.status, card) is None
        finally:
            card.deleteLater()


# ---- W: a completed fit's note in words (item 7) -------------------------------------------------------------------

@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("unusable", [False, True])
def test_w1_a_completed_fit_without_a_usable_ub_says_so_in_words(qapp, tmp_path, ndim, unusable):
    """His "Status codes in words": "After a fit the status can read RECIPROCAL_TRANSFORM_REQUIRED (no UB matrix, so no
    widths in inverse angstroms or correlation lengths). Say that in plain words." Refusals keep their code."""
    from tests.core.test_fit_sources_1230 import rsm_payload
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import _axes, _volume, close, settle
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((30, 32, 34))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.6, -0.7, 0.9)), name="words_rsm.nexus",
                          ub=np.zeros((3, 3)) if unusable else None)
    window = RegionFitWindow(ndim=ndim)
    try:
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        status = window.status.text()
        assert window.outcome is not None and status.startswith("Fit complete"), status
        assert not _CODE.search(status), status
        assert "UB matrix" in status and "Next action:" in status, status
    finally:
        close(qapp, window)


# ---- L: Fit all says what it fits (item 8) ---------------------------------------------------------------------------

@pytest.mark.parametrize("ndim", [2, 3])
def test_l1_the_fit_all_button_says_it_fits_the_listed_results(qapp, tmp_path, ndim):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import _provider, close, settle
    from xdart.gui.analysis.peak_fit_dialog import FIT_ALL, STOP
    window, _axes, payload = _region_window(qapp, tmp_path, ndim)
    gate = threading.Event()
    try:
        window.configure_batch(_provider([(payload, None)]), source_root=tmp_path)
        settle(qapp, window)
        idle = window.batch_btn.text()  # with no page's words, the rule (FIT-ALL-SELECTION-1230) is in its tip
        assert idle == FIT_ALL, idle
        tip = window.batch_btn.toolTip().lower()
        assert "listed" in tip and "one highlighted result counts as none" in tip, tip
        gate = _start_held_fit(qapp, window)
        assert window.batch_btn.text() == STOP
        gate.set()
        settle(qapp, window)
        assert window.batch_btn.text() == idle
    finally:
        gate.set()
        close(qapp, window)


# ---- P: Plane normal in the 3-D window (item 9) --------------------------------------------------------------------

def test_p1_the_3d_window_names_what_the_slice_choice_does_and_hides_it_in_the_3d_view(qapp, tmp_path, monkeypatch):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    _gl(monkeypatch)
    window, _axes, _payload = _region_window(qapp, tmp_path / "three", 3)
    try:
        row = window.rows["plane"]
        label = row.label.text()
        assert label != "Plane normal" and "slice" in label.lower(), label
        assert "panel" in row.toolTip().lower() or "panel" in row.label.toolTip().lower()
        assert window.view.volume_shown and not row.isVisibleTo(window), "hidden while the 3-D view shows"
        window.view.slices_toggle.click()
        settle(qapp, window)
        assert row.isVisibleTo(window)
    finally:
        close(qapp, window)
    plane, _axes, _payload = _region_window(qapp, tmp_path / "two", 2)
    try:
        assert plane.rows["plane"].label.text() == "Plane normal" and plane.rows["plane"].isVisibleTo(plane)
    finally:
        close(qapp, plane)
