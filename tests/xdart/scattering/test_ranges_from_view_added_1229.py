"""RSM-RANGES-FROM-VIEW-1229 rows added after the freeze, each for a sentence of the design that no frozen row covers
(the frozen rows are in test_ranges_from_view_1229.py and its siblings, unchanged).

Review 1 (binding): "Track accepted drag starts and ends, and end pending drag state on cancellation"; "Cancel stale
work at an input or axis-frame change, replacement range edit, tool hide, Follow off, or Fit all lock." (A1)
Design E: "Fit all: `show_run` (peak_fit_dialog.py:148) locks the range (`set_fit_range_locked`), which now locks
Follow view", for Peak Fit and Phase Fit alike; L11 runs Peak Fit's (A2: Phase Fit's).
Design C: a bounds edit keeps "the fit's status" and adds the note; a refused box says why, and once a box is admitted
again the status is the fit's, not that refusal (A3). Review 1 C: "Only adopt a comparison from the currently admitted
fit request": a held Fit all shows its last frame, maybe another listed result's, and a bounds edit drops that fit with
its rows kept, as on the parent (A4, a guard there).
Design A: "`RectViewBox` gains `sigViewAll` (middle-click and the menu action) ... (off: today's behaviour)", and his
"it shouldn't slow things down too much": a deleted plot's view box and its parentless View All menu go with it, as on
the parent (A5, a guard there); kept, every plot a long session draws stays alive and slows it.
His live check of the region windows on a real display, folded here by his pick: Qt makes a shown window again when a
GL view first comes into it or into a window it owns (Surface, the 3D Viewer), a hide and a show at once that offscreen
drawing never makes, so the row makes them; the window took that hide for a close and let go of its result, so Surface
stayed on, a slice step did nothing and the 3D Viewer had no data. It keeps them now, and a close still lets them go
(A6). Kept, both drew, and the window drawn second lost every 3-D item whose shader the first had compiled: pyqtgraph
compiles each once, in the first window's OpenGL context, and each window had a context of its own (Surface opened
after the 3D Viewer drew nothing; the 3D Viewer opened after Surface had no box and axes). The app now shares its
windows' contexts, which Qt allows only before the application exists; offscreen has no OpenGL, so the row asks run()
whether they are shared when it makes the application, and that the application starts (A7).
His live check of this branch, folded by his clicks (PICKS.md §7; HANDOFF H): checked, a switch's text is drawn bold and
Follow view's was clipped; it, and Surface beside it, keep the width of their bold text (A8). The 3D Viewer's long view
titles made it wider than his screen: they shorten now, keeping their whole text, and it opens within its screen (A9).
The region window's status could not be made taller: a handle above it does that, a longer message still shows every
line, and neither moves the box or reports a view (A10). Surface's wire, near black, vanished on the map's dark floor:
it is drawn light, 2 px, just above the model's heights, which stay as the frozen rows pin them (A11). His pick "3-D
view inside": the 3-D window opens on the data's whole volume above the fitted model in 3-D, the panels, Surface,
Follow view and the top bar's colour map and Log hidden; Slices brings them back and lets the 3-D volumes go, and off
draws them again; beside Slices, a long title still widens nothing. Offscreen there is no OpenGL, so the row sets the
window's own rule, and without it the window opens on its slices (A12).
"""
from dataclasses import replace
from threading import Event

import pytest
from pyqtgraph.Qt import QtCore, QtWidgets

from tests.xdart.scattering.test_ranges_from_view_1229 import (
    _HK, _close, _image_parts, _move, _notches, _offered_keyed_view, _plot_parts, _point, _press, _quiet, _region_window,
    _type_bounds, _until, qapp)
from tests.xdart.scattering.test_ranges_from_view_host_1229 import _phase_pattern
from tests.xdart.test_fit_source_gui import _drain

__all__ = ("qapp",)


@pytest.mark.parametrize("start", ["Brightest spot", "Main view"])
def test_fit_current_commits_the_pending_region_zoom_before_admitting_the_fit(qapp, tmp_path, start):
    """A quick Fit current fits the box in view even before the settle interval expires."""
    from tests.xdart.scattering.test_ranges_from_view_1229 import _bounds, _data_parts, _data_point
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle

    window, _axes, _payload = _region_window(qapp, tmp_path, 2, start=start)
    try:
        before = _bounds(window)
        widget, box = _data_parts(window)
        _notches(widget, _data_point(widget, box, 0.5, -0.6), count=3)
        assert _bounds(window) == before, "the gesture is still pending at the click"
        window.fit_button.click()
        assert _bounds(window) != before, "Fit current commits the zoom before admission"
        settle(qapp, window)
        _quiet(qapp)
        assert window.outcome is not None, window.status.text()
        assert window.host.shown_snapshot.key.selection == window.selection()
        assert "Next fit:" not in window.status.text()
    finally:
        close(qapp, window)


def test_fit_current_uses_a_pending_lineout_zoom(qapp, tmp_path):
    """Peak Fit current reads the visible x span at the click, even before the debounce expires."""
    from tests.xdart.scattering.test_ranges_from_view_1229 import _lineout_window
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle

    window, _axes = _lineout_window(qapp, tmp_path)
    try:
        dialog = window.fit_dialog
        shown = window.host.shown_outcome
        dialog.fit_view.follow_view.setChecked(True)
        widget, box = _plot_parts(dialog.fit_view)
        _notches(widget, _point(widget, box, (0.55, 0.5)), count=2)
        x_span = tuple(box.viewRange()[0])
        assert dialog.full_btn.isChecked()
        dialog.fit_btn.click()
        assert not dialog.full_btn.isChecked(), "Fit current applies the pending x range"
        settle(qapp, window)
        _quiet(qapp)
        assert window.host.shown_outcome is not shown and window.host.shown_outcome.ok, dialog.status.text()
        assert dialog.shown_fit.bounds == pytest.approx(x_span, rel=1e-3)
        assert "Next fit:" not in dialog.status.text()
    finally:
        close(qapp, window)


def test_a_typed_region_box_supersedes_an_unsettled_zoom(qapp, tmp_path):
    """A replacement range edit cancels the previous gesture, including before the timer fires."""
    from tests.xdart.scattering.test_ranges_from_view_1229 import _bounds, _data_parts, _data_point
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle

    window, axes, _payload = _region_window(qapp, tmp_path, 2, start="Brightest spot")
    try:
        window.fit_button.click()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
        widget, box = _data_parts(window)
        _notches(widget, _data_point(widget, box, 0.5, -0.6), count=3)
        typed = (float(axes[0][2]), float(axes[0][-3]))
        _type_bounds(window.range_rows["h"], typed)
        assert _bounds(window)["h"] == pytest.approx(typed)
        _quiet(qapp)
        settle(qapp, window)
        assert _bounds(window)["h"] == pytest.approx(typed), "the zoom cannot replace a later typed range"
    finally:
        close(qapp, window)


def test_a_typed_lineout_range_supersedes_an_unsettled_zoom(qapp):
    """Typing a new one-dimensional range replaces the pending view command."""
    from tests.xdart.scattering.test_ranges_from_view_1229 import _peak_dialog

    dialog, _axis = _peak_dialog(qapp)
    try:
        dialog.fit_view.follow_view.setChecked(True)
        dialog.full_btn.click()
        widget, box = _plot_parts(dialog.fit_view)
        _notches(widget, _point(widget, box), count=3)
        typed = (-0.4, 0.25)
        _type_bounds(dialog.range_row, typed)
        assert dialog.vnext_fit_values()["fit_bounds"] == pytest.approx(typed)
        _quiet(qapp)
        assert dialog.vnext_fit_values()["fit_bounds"] == pytest.approx(typed), "the typed range takes precedence"
    finally:
        _close(qapp, dialog)


@pytest.mark.parametrize("button", [QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.MiddleButton])
def test_dragging_only_the_vertical_axis_does_not_set_the_fit_range(qapp, button):
    """A vertical pan cannot adopt an x zoom made while Follow view was off."""
    from tests.xdart.scattering.test_ranges_from_view_1229 import _peak_dialog, _release

    dialog, _axis = _peak_dialog(qapp)
    try:
        widget, box = _plot_parts(dialog.fit_view)
        _notches(widget, _point(widget, box), count=3)
        dialog.fit_view.follow_view.setChecked(True)
        assert dialog.full_btn.isChecked()
        axis = dialog.fit_view.plot.getPlotItem().getAxis("left")
        point = widget.mapFromScene(axis.mapRectToScene(axis.rect()).center())
        x_before, y_before = (tuple(span) for span in box.viewRange())
        _press(widget, point, button)
        for distance in (15, 30, 45):
            _move(widget, point + QtCore.QPoint(0, distance), button)
        _release(widget, point + QtCore.QPoint(0, 45), button)
        assert tuple(box.viewRange()[1]) != y_before, "the y-axis gesture moved the plot"
        assert tuple(box.viewRange()[0]) == pytest.approx(x_before)
        _quiet(qapp)
        assert dialog.full_btn.isChecked(), "the vertical pan does not change the fit range"
    finally:
        _close(qapp, dialog)


def test_an_explicit_rsm_slice_step_supersedes_an_unsettled_zoom(qapp, tmp_path, monkeypatch):
    """A gesture of the old drawn map cannot update the new explicit slice."""
    from tests.xdart.pages.test_ranges_from_view_page_1229 import _key, _ranges, _shown_page
    from tests.xdart.pages.test_rsm_fit_host import dispose

    page, _axes, values, model, _redraws = _shown_page(qapp, tmp_path, monkeypatch)
    try:
        key = _key(values, 2)
        widget, box = _image_parts(page.view, key)
        before = _ranges(model, values)
        _notches(widget, _point(widget, box), count=3)
        index = model.current_snapshot.state.axis_indices[2]
        page._step_slice(key.instance, index + 1)
        assert not model.current_snapshot.state.projection
        assert model.current_snapshot.state.axis_indices[2] == index + 1
        _quiet(qapp)
        assert _ranges(model, values) == before, "the replaced projection's zoom is no longer pending"
    finally:
        dispose(page, qapp)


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


def test_a3_a_kept_fit_shows_its_own_status_again_once_a_refused_box_is_narrowed(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    window, axes, _payload = _region_window(qapp, tmp_path, 3, start="Brightest spot", shape=(47, 49, 51))
    try:
        small = {"h": (0.0, 1.2), "k": (-1.4, 0.0), "l": (0.2, 1.6)}  # about the peak, a quick fit
        for name, bounds in small.items():
            _type_bounds(window.range_rows[name], bounds)
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        outcome, fitted_status = window.outcome, window.status.text()
        assert outcome is not None and "Next fit:" not in fitted_status, fitted_status

        for name, axis in zip("hkl", axes):  # the whole volume, over the 100,000 points a region fit takes
            _type_bounds(window.range_rows[name], (float(axis[0]), float(axis[-1])))
        settle(qapp, window)
        assert window.outcome is outcome, "a refused box keeps the fit shown"
        assert window.status.text().startswith("FIT_REGION_POINT_LIMIT"), window.status.text()

        _type_bounds(window.range_rows["l"], small["l"])  # admitted again
        settle(qapp, window)
        status = window.status.text()
        assert window.outcome is outcome
        assert "FIT_REGION_POINT_LIMIT" not in status, "the refusal goes once a box is admitted"
        assert status.split("\nNext fit:")[0] == fitted_status and "\nNext fit:" in status, status
    finally:
        close(qapp, window)


def test_a4_a_bounds_edit_after_fit_all_drops_another_results_fit_and_keeps_the_rows(qapp, tmp_path):
    from tests.core.test_fit_sources_1230 import rsm_payload
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import _axes, _provider, _volume, close, settle
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((30, 32, 34))
    one = rsm_payload(tmp_path, axes, _volume(axes, (0.6, -0.7, 0.9)), name="one_rsm.nexus")
    two = rsm_payload(tmp_path, axes, _volume(axes, (0.45, -0.55, 0.9), height=900.0), name="two_rsm.nexus")
    window = RegionFitWindow(ndim=2)
    try:
        window.rows["start"].editor.setCurrentText("Brightest spot")
        window.configure_batch(_provider([(one, None), (two, None)]), source_root=tmp_path)
        window.resize(1400, 1000)
        window.show()
        window.show_result(one.inspection.path, one)
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        window.batch_btn.click()
        settle(qapp, window, limit=120)
        host = window.host
        assert host.holds_batch and window.outcome is not None, window.status.text()
        assert host.snapshot.key.result_identity == two.inspection.path, "Fit all ends on the last listed result"
        fitted = dict(dict(window.selection())["bounds"])["h"]

        _type_bounds(window.range_rows["h"], (fitted[0], fitted[1] - 0.3))
        settle(qapp, window)
        assert window.outcome is None, "another result's fit goes with a bounds edit"
        assert host.holds_batch and len(host.outcomes) == 2, "the run's rows stay"
        _type_bounds(window.range_rows["h"], fitted)
        settle(qapp, window)
        assert window.outcome is None, "back at the fitted box, no other result's model over this result's data"
        assert host.snapshot.key.result_identity == one.inspection.path
    finally:
        close(qapp, window)


def test_a5_a_deleted_plot_leaves_no_view_box_or_view_all_menu_behind(qapp):
    import gc

    import pyqtgraph as pg
    from pyqtgraph.graphicsItems.ViewBox.ViewBoxMenu import ViewBoxMenu
    from pyqtgraph.Qt import QtWidgets
    from xdart.gui.gui_utils import RectViewBox

    def left():
        for _pass in range(3):  # deleteLater's deletion: processEvents alone runs no DeferredDelete of its own level
            qapp.processEvents()
            QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
            gc.collect()
        return (sum(isinstance(item, RectViewBox) for item in gc.get_objects()),
                sum(isinstance(item, ViewBoxMenu) for item in gc.get_objects()), len(qapp.topLevelWidgets()))

    before = left()
    for _plot in range(3):
        holder = QtWidgets.QWidget()
        pg.PlotWidget(holder, viewBox=RectViewBox()).getViewBox().menu.viewAll.trigger()  # its menu's View All, used
        holder.deleteLater()
        del holder
    assert left() == before, "a deleted plot's view box and its menu (and the menu's widgets) go with it"


def test_a6_a_window_qt_makes_again_keeps_its_result_and_a_closed_one_lets_it_go(qapp, tmp_path):
    import numpy as np

    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    from tests.xdart.scattering.test_volume_view import _settled
    window, _axes, payload = _region_window(qapp, tmp_path, 3)
    try:
        view = window.view
        view.page_tool("volume").click()  # the 3D Viewer open before the surface first shows
        settle(qapp, window)
        viewer = window.volume_window
        data_view = _settled(viewer.views[0])
        view.surface_toggle.click()
        settle(qapp, window)
        surface = view.keyed_surface
        assert surface.container.isVisibleTo(window)
        window.hide()  # Qt making the shown window again as the surface's GL view first comes into it: at once
        window.show()
        settle(qapp, window)
        assert window.host.snapshot is not None and view.keyed_projection is not None, "the window keeps its result"
        assert viewer.isVisible() and data_view.projection is not None, "and its 3D Viewer stays open"
        data = view.keyed_projection.panels[0].key
        before = view.keyed_projection.panel(data).index
        surface.navigator.step(1)
        settle(qapp, window)
        assert view.keyed_projection.panel(data).index == before + 1, "a slice step moves the surface"
        np.testing.assert_array_equal(surface.view.projection.data, view.keyed_projection.panel(data).image)
        view.surface_toggle.click()
        settle(qapp, window)
        assert not surface.container.isVisibleTo(window), "Surface off takes the surface away"
        assert view.keyed_panel(data).container.isVisibleTo(window), "and brings the panels back"
        viewer.close()  # opened again after the remake (his order), it reads the result the window kept
        settle(qapp, window)
        view.page_tool("volume").click()
        settle(qapp, window)
        viewer = window.volume_window
        data_view = _settled(viewer.views[0])
        assert data_view.rgba is not None and data_view.rgba.shape[:3] == np.asarray(payload.intensity).shape
        window.hide()  # closed: its result and its 3D Viewer go, as on the parent
        settle(qapp, window)
        assert window.host.snapshot is None and not viewer.isVisible() and data_view.projection is None
    finally:
        close(qapp, window)


def test_a7_the_app_shares_its_windows_opengl_contexts_from_before_it_makes_the_application(tmp_path):
    import os
    import subprocess
    import sys
    import textwrap
    # an interpreter of its own, as the attribute counts only before the application exists; the log file, the log
    # panel's feed and the crash dump stay out of it
    code = textwrap.dedent('''
        from pyqtgraph.Qt import QtCore, QtWidgets
        from xdart import _gui_main

        SHARED = QtCore.Qt.ApplicationAttribute.AA_ShareOpenGLContexts


        class Made(Exception):
            pass


        class Application(QtWidgets.QApplication):
            def __init__(self, argv):
                shared = QtCore.QCoreApplication.testAttribute(SHARED)
                super().__init__(argv)  # a real application, offscreen: no OpenGL, and it starts
                raise Made(shared, QtWidgets.QApplication.instance() is self)


        _gui_main._install_file_log_handler = lambda: None
        _gui_main.install_log_feed = lambda: None
        _gui_main._enable_faulthandler = lambda: None
        _gui_main.QtWidgets = type("QtWidgets", (), {"QApplication": Application})
        try:
            _gui_main.run()
        except Made as made:
            print("shared", made.args[0], "| started", made.args[1], flush=True)
    ''')
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", XDART_SESSION_FILE=str(tmp_path / "session.json"),
               XDART_SETTINGS_FILE=str(tmp_path / "xdart.ini"))
    proc = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True,
                          timeout=300)
    assert "shared True | started True" in proc.stdout, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert proc.returncode == 0, f"exit {proc.returncode}\nstderr:\n{proc.stderr}"


def _bold_width(button):
    """The style's width for ``button``'s text in bold, as the theme draws a checked switch."""
    from pyqtgraph.Qt import QtGui, QtWidgets
    font = QtGui.QFont(button.font())
    font.setBold(True)
    option = QtWidgets.QStyleOptionButton()
    option.initFrom(button)
    option.text = button.text()
    content = QtGui.QFontMetrics(font).size(QtCore.Qt.TextFlag.TextShowMnemonic, button.text())
    return button.style().sizeFromContents(QtWidgets.QStyle.ContentsType.CT_PushButton, option, content,
                                           button).width()


def test_a8_follow_view_and_surface_are_wide_enough_for_their_checked_bold_text(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close
    from xdart.gui.tabs.scattering.fit_view import FitView
    fit = FitView(top_bar=True, follow_view=True)
    window = None
    try:
        window, _axes, _payload = _region_window(qapp, tmp_path, 2)
        view = window.view
        switches = {"the fit view's Follow view": fit.follow_view, "Follow view": view.follow_view,
                    "Surface": view.surface_toggle}
        for name, button in switches.items():
            assert button.minimumWidth() >= _bold_width(button), (name, button.minimumWidth(), _bold_width(button))
    finally:
        fit.deleteLater()
        if window is not None:
            close(qapp, window)


def test_a9_the_3d_viewers_long_titles_widen_nothing_and_it_opens_within_its_screen(qapp):
    import numpy as np
    from pyqtgraph.Qt import QtGui

    from tests.xdart.scattering.test_volume_view import _settled
    from xdart.gui.tabs.rsm.tool_windows import RSMVolumeWindow
    from xdart.gui.tabs.scattering.volume_view import VolumeProjection
    name = "a_result_named_at_some_length_" * 3 + "rsm.nexus"
    cube = np.arange(64.0).reshape(4, 4, 4) + 1.0
    axes = tuple(np.linspace(0.0, 1.0, 4) for _ in range(3))
    viewer = RSMVolumeWindow(compare=True)
    try:
        screen = (viewer.screen() or QtGui.QGuiApplication.primaryScreen()).availableGeometry()
        assert viewer.width() <= screen.width() and viewer.height() <= screen.height(), (viewer.size(), screen)
        viewer.show()
        short = VolumeProjection(cube, axes, ("H", "K", "L"), "a")
        viewer.show_comparison("a", short, short, source=("a", "a", "f"))
        for view in viewer.views:
            _settled(view)
        qapp.processEvents()
        narrowest = [view.minimumSizeHint().width() for view in viewer.views]
        data = VolumeProjection(cube, axes, ("H", "K", "L"), f"Data: whole volume — {name}")
        fit = VolumeProjection(cube, axes, ("H", "K", "L"), f"Fit: model on the fitted box — {name}")
        viewer.show_comparison(name, data, fit, source=(name, name, "g"))
        for view in viewer.views:
            _settled(view)
        qapp.processEvents()
        for view, drawn, before in zip(viewer.views, (data, fit), narrowest, strict=True):
            assert view.title.text() == drawn.title and view.title.toolTip() == drawn.title, "the whole title is kept"
            assert view.minimumSizeHint().width() <= before, "a long title widens nothing: it is drawn shortened"
        assert name in viewer.windowTitle()
    finally:
        viewer.release()
        viewer.deleteLater()
        qapp.processEvents()


def test_a10_the_status_shows_every_line_and_its_handle_makes_it_taller_without_moving_the_box(qapp, tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close
    window, _axes, _payload = _region_window(qapp, tmp_path, 2)
    try:
        assert window.view.follow_view.isChecked()
        reports = []
        window.view.keyedViewSettled.connect(lambda key, spans: reports.append(key))

        def box():
            return [editor.text() for row in window.range_rows.values() for editor in row.editors]

        before = box()
        status, split = window.status, window.bottom_split
        assert split.orientation() == QtCore.Qt.Orientation.Vertical and split.widget(0) is window.split
        assert split.widget(1).isAncestorOf(status) and split.handle(1).toolTip()
        lines = "\n".join(f"Line {index}: " + "a status sentence long enough to wrap " * 5 for index in range(6))
        window.trend.messageChanged.emit(lines)  # a run's message, set on the status as the trend gives it
        _quiet(qapp, 0.8)  # past a settled view's wait
        assert status.height() >= status.heightForWidth(status.width()), "every line of a longer message shown"
        shown = status.height()
        sizes = split.sizes()
        split.setSizes([sizes[0] - 120, sizes[1] + 120])  # the handle dragged up
        _quiet(qapp, 0.8)
        assert status.height() >= shown + 100, "the status takes the height dragged"
        assert not reports and box() == before, "the panels resized: no view reported, the box kept"
    finally:
        close(qapp, window)


def test_a11_surfaces_wire_is_drawn_light_thicker_and_just_above_the_models_heights(qapp):
    import numpy as np

    from tests.xdart.scattering.test_surface_view import _peak, _projection
    from xdart.gui.tabs.scattering.surface_view import SurfaceView, surface_mesh, wire_segments
    x, y, data, model = _peak()
    view = SurfaceView()
    try:
        projection = _projection(data, x, y, mesh=model)
        view.reconcile(projection)
        drawn = view.wire_drawn  # what the GL view draws, also offscreen where it has no GL item
        heights = wire_segments(surface_mesh(projection).wire)
        np.testing.assert_array_equal(drawn.segments[:, :2], heights[:, :2])
        lift = drawn.segments[:, 2] - heights[:, 2]
        assert np.allclose(lift, lift[0]) and 0.005 <= lift[0] <= 0.02, "just above: about a hundredth of the box"
        assert min(drawn.colour[:3]) >= 0.9 and drawn.colour[3] == 1.0, "light"
        assert drawn.width >= 2.0, "slightly thicker"
        view.reconcile(_projection(data, x, y))
        assert view.wire_drawn is None, "no model, no wire"
    finally:
        view.deleteLater()
        qapp.processEvents()



def test_a12_the_3d_window_opens_on_its_3d_view_and_slices_brings_back_the_panels(qapp, tmp_path, monkeypatch):
    import numpy as np

    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    from tests.xdart.scattering.test_volume_view import _settled
    from xdart.gui.analysis import region_fit_window
    monkeypatch.setattr(region_fit_window, "opengl_available", lambda: True)  # the window's rule; offscreen has none
    window, _axes, _payload = _region_window(qapp, tmp_path / "gl", 3)
    try:
        view, comparison = window.view, window.comparison
        data_view, fit_view = comparison.views
        data = view.keyed_projection.panels[0].key
        assert view.volume_shown and comparison.isVisibleTo(window) and not view.slices_toggle.isChecked()
        assert view.slices_toggle.isVisibleTo(window) and view.slices_toggle.minimumWidth() >= _bold_width(
            view.slices_toggle)
        assert comparison.orientation() == QtCore.Qt.Orientation.Vertical, "data above the model, as the window fits"
        # RSM-3D-REGION-WINDOW-1229 (superseded; Follow view was hidden here and the data side drew the whole volume):
        # his picks "Switch in both views" (Follow view beside Slices) and "The box" (the box in the rows)
        hidden = (view.keyed_panel(data).container, view.surface_toggle, view.color_map, view.log_scale)
        assert not any(widget.isVisibleTo(window) for widget in hidden), "the slices and their controls hidden"
        assert view.follow_view.isVisibleTo(window), "Follow view beside Slices"
        _settled(data_view)
        assert data_view.rgba is not None and data_view.rgba.shape[:3] == np.asarray(window.host.snapshot.values).shape
        assert fit_view.projection is None, "no fit shown yet"
        window.fit()
        settle(qapp, window)
        _settled(fit_view)
        assert window.outcome is not None, window.status.text()
        np.testing.assert_allclose(fit_view.projection.values, window.outcome.model(), rtol=1e-6)
        view.slices_toggle.click()  # Slices: the panels and their controls back, the 3-D volumes let go
        settle(qapp, window)
        assert not view.volume_shown and not comparison.isVisibleTo(window)
        assert all(widget.isVisibleTo(window) for widget in hidden)
        assert data_view.projection is None and fit_view.projection is None
        bar = view.findChild(QtWidgets.QScrollArea, "e3ScrollableToolbar").widget()
        narrowest = bar.minimumSizeHint().width()
        view.title.setText("a_result_named_at_some_length_" * 6)  # beside Slices and Surface, it shortens
        bar.layout().activate()
        assert bar.minimumSizeHint().width() <= narrowest, "a long title widens the bar the Slices switch shares"
        view.slices_toggle.click()  # 3-D again, drawn from what the window holds
        settle(qapp, window)
        _settled(data_view)
        _settled(fit_view)
        assert data_view.rgba is not None and fit_view.projection is not None
        np.testing.assert_allclose(fit_view.projection.values, window.outcome.model(), rtol=1e-6)
        window.hide()  # closed: the 3-D view lets its volumes go
        settle(qapp, window)
        assert data_view.projection is None and fit_view.projection is None
    finally:
        close(qapp, window)
    monkeypatch.undo()  # offscreen as it is, no OpenGL: the window opens on its slices
    window, _axes, _payload = _region_window(qapp, tmp_path / "plain", 3)
    try:
        view = window.view
        data = view.keyed_projection.panels[0].key
        assert view.slices_toggle.isChecked() and not view.volume_shown
        assert view.keyed_panel(data).container.isVisibleTo(window) and not window.comparison.isVisibleTo(window)
    finally:
        close(qapp, window)
