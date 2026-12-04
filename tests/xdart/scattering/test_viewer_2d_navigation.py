"""Real Qt 2-D viewer navigation and bounded same-artifact retirement."""

from __future__ import annotations

import time
from threading import Event

import h5py
import numpy as np
import pytest
from pyqtgraph.Qt import QtCore, QtTest, QtWidgets

from xdart.gui.tabs.scattering.adapters.source import FilesystemSourceAdapter
from xdart.gui.tabs.scattering.coordinator import ScatteringCoordinator
from xdart.gui.tabs.scattering.page import ScatteringWorkspace
from xrd_tools.session.intent_store import RunIntentStore
from xrd_tools.session.run_configuration import RunIntent


def _wait(page, qapp, predicate):
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        qapp.processEvents()
        page._drain_executor()
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("real viewer did not settle")


def _canvas_layout(page):
    view = page._shell.scientific
    canvas = view.raw.canvas
    return (canvas.mapTo(view, QtCore.QPoint()).toTuple(), canvas.size().toTuple(),
            tuple(view.vertical_splitter.sizes()), tuple(view.image_splitter.sizes()))


def _settle_2d_layout(page, qapp):
    """Return only once the 2D Viewer rows are laid out around the canvas.

    Installing the first frame posts the LayoutRequest that hands the canvas
    row its height; `_wait` checks its predicate straight after the drain, so
    the fixture can hand back a page whose canvas is still the pre-settle
    strip (629x88 here, 629x68 on the Linux runners).  A test that then opens
    the next file synchronously grabs that strip as the loading snapshot.
    """
    seen = []

    def settled():
        seen.append(_canvas_layout(page))
        sizes = page._shell.scientific.vertical_splitter.sizes()
        return (len(seen) >= 2 and seen[-1] == seen[-2]
                and sizes[0] > 0 and sizes[1] == 0)

    _wait(page, qapp, settled)


@pytest.fixture
def viewer(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    values = np.arange(8 * 12 * 16, dtype=np.uint16).reshape(8, 12, 16)
    paths = (tmp_path / "a.h5", tmp_path / "c.h5")
    for path in paths:
        with h5py.File(path, "w") as handle:
            handle.create_dataset("entry/data/data", data=values)
    (tmp_path / "b_folder").mkdir()
    page = ScatteringWorkspace(
        intents=RunIntentStore(RunIntent(
            processing_mode="2D Viewer", project_root=str(tmp_path),
            save_path=str(tmp_path),
        )),
        lifecycle=ScatteringCoordinator(), sources=FilesystemSourceAdapter(),
    )
    page.resize(1200, 800)
    page.show()
    page._set_browser_directory(str(tmp_path), explicit=True)
    page._open_viewer_2d_path(str(paths[0]))
    _wait(page, app, lambda: (
        page._context_controller.viewer_2d_frame is not None
        and page._shell.scientific._viewer_2d_payload is not None
        and page._shell.browser.scans.count() == 4
    ))
    _settle_2d_layout(page, app)
    try:
        yield page, app, paths, values
    finally:
        page.close_workspace()
        app.processEvents()
        page.deleteLater()
        app.processEvents()


def _row(browser, path):
    return next(index for index in range(browser.scans.count())
                if browser.scans.item(index).data(QtCore.Qt.UserRole) == str(path))


def test_hdf_viewer_left_frames_and_footer_share_current_file_and_labels(viewer):
    page, app, paths, values = viewer
    browser, view = page._shell.browser, page._shell.scientific
    controller = page._context_controller
    assert browser.frame_model.rowCount() == len(values)
    assert view.frame_selector.count() == len(values)
    assert browser.scans.currentItem().data(QtCore.Qt.UserRole) == str(paths[0])
    assert tuple(browser.frame_model.frames) == controller.navigation.frames
    QtTest.QTest.mouseClick(view.next_frame, QtCore.Qt.LeftButton)
    _wait(page, app, lambda: controller.viewer_2d_frame is not None
          and controller.viewer_2d_frame.label == 1
          and view._viewer_2d_payload is controller.viewer_2d_frame.array)
    assert browser.frames.currentIndex().data(QtCore.Qt.UserRole) is controller.navigation.current
    assert view.frame_selector.currentData() is controller.navigation.current
    assert browser.frame_model.rowCount() == len(values)
    np.testing.assert_array_equal(controller.viewer_2d_frame.array, values[1])


def test_file_arrow_keys_skip_directories_without_entering_them(viewer):
    page, app, paths, _values = viewer
    browser = page._shell.browser
    # Explicitly establish the initial row so this oracle isolates keyboard
    # navigation even while the separate current-artifact projection is broken.
    blocker = QtCore.QSignalBlocker(browser.scans)
    browser.scans.setCurrentRow(_row(browser, paths[0]))
    del blocker
    browser.scans.setFocus()
    QtTest.QTest.keyClick(browser.scans, QtCore.Qt.Key_Down)
    _wait(page, app, lambda: not page._context_controller.viewer_2d_loading)
    assert page._processed_browser.projection().directory == str(paths[0].parent)
    assert page._context_controller.viewer_2d_context.original_path == str(paths[1])
    _wait(page, app, lambda: browser.scans.currentItem() is not None
          and browser.scans.currentItem().data(QtCore.Qt.UserRole) == str(paths[1]))
    QtTest.QTest.keyClick(browser.scans, QtCore.Qt.Key_Up)
    _wait(page, app, lambda: not page._context_controller.viewer_2d_loading)
    assert page._context_controller.viewer_2d_context.original_path == str(paths[0])
    assert page._processed_browser.projection().directory == str(paths[0].parent)


@pytest.mark.parametrize("gesture", ["click", "double-click", "enter"])
def test_directory_activation_remains_explicit_and_works(viewer, gesture):
    page, app, paths, _values = viewer
    browser = page._shell.browser
    folder = paths[0].parent / "b_folder"
    row = _row(browser, folder)
    if gesture == "enter":
        blocker = QtCore.QSignalBlocker(browser.scans)
        browser.scans.setCurrentRow(row)
        del blocker
        QtTest.QTest.keyClick(browser.scans, QtCore.Qt.Key_Return)
    else:
        point = browser.scans.visualItemRect(browser.scans.item(row)).center()
        click = (QtTest.QTest.mouseClick if gesture == "click"
                 else QtTest.QTest.mouseDClick)
        click(browser.scans.viewport(), QtCore.Qt.LeftButton, pos=point)
    _wait(page, app, lambda: page._processed_browser.projection().directory == str(folder))


def test_same_hdf_frame_step_retires_arrays_but_keeps_viewer_chrome(viewer, monkeypatch):
    import xdart.gui.tabs.scattering.hydration_transport as hydration

    page, app, _paths, values = viewer
    view = page._shell.scientific
    controller = page._context_controller
    entered, release = Event(), Event()
    read = hydration.read_viewer_2d_frame

    def gated_read(catalog, label, **kwargs):
        if label == 1:
            entered.set()
            assert release.wait(6)
        return read(catalog, label, **kwargs)

    monkeypatch.setattr(hydration, "read_viewer_2d_frame", gated_read)
    image_item = view.raw.image
    frame_items = tuple(view.frame_selector.itemData(i) for i in range(view.frame_selector.count()))
    selector_operations = view._selector_operations
    view.raw.canvas.imageViewBox.setRange(xRange=(3, 10), yRange=(2, 8), padding=0)
    # Keep the operator's requested rectangle. Locked aspect ratio expands
    # the visible range when histogram tick labels change the viewport width.
    prior_target = view.raw.canvas.imageViewBox.targetRect()
    try:
        QtTest.QTest.mouseClick(view.next_frame, QtCore.Qt.LeftButton)
        _wait(page, app, entered.is_set)
        assert controller.viewer_2d_frame is None
        assert view._viewer_2d_payload is None
        assert view.raw.canvas.raw_image.size == view.raw.canvas.displayed_image.size == 0
        assert image_item.image is None
        assert image_item.qimage is None
        assert view.raw.isVisible() and view.image_splitter.isVisible()
        assert tuple(view.frame_selector.itemData(i) for i in range(view.frame_selector.count())) == frame_items
        assert view._selector_operations == selector_operations
        assert view.raw.canvas.imageViewBox.targetRect() == prior_target
        release.set()
        _wait(page, app, lambda: controller.viewer_2d_frame is not None
              and controller.viewer_2d_frame.label == 1
              and view._viewer_2d_payload is controller.viewer_2d_frame.array)
        assert view.raw.image is image_item
        assert view._selector_operations == selector_operations
        assert view.raw.canvas.imageViewBox.targetRect() == prior_target
        np.testing.assert_array_equal(controller.viewer_2d_frame.array, values[1])
    finally:
        release.set()


def test_cancelled_frame_read_releases_before_subsequent_viewer_load(
        viewer, monkeypatch):
    import xdart.gui.tabs.scattering.hydration_transport as hydration

    page, app, paths, values = viewer
    controller = page._context_controller
    entered, release = Event(), Event()
    read = hydration.read_viewer_2d_frame

    def gated_read(catalog, label, **kwargs):
        if label == 1:
            entered.set()
            assert release.wait(6)
        return read(catalog, label, **kwargs)

    monkeypatch.setattr(hydration, "read_viewer_2d_frame", gated_read)
    try:
        QtTest.QTest.mouseClick(
            page._shell.scientific.next_frame, QtCore.Qt.LeftButton,
        )
        _wait(page, app, entered.is_set)
        prior_gate = controller.viewer_2d_context.commit_gate
        assert controller.viewer_2d_frame is None
        assert not controller.close_viewer_2d()
        assert prior_gate.cancelled
        release.set()
        _wait(page, app, controller.close_viewer_2d)

        page._open_viewer_2d_path(str(paths[1]))
        _wait(page, app, lambda: (
            controller.viewer_2d_frame is not None
            and controller.viewer_2d_context.original_path == str(paths[1])
            and page._shell.scientific._viewer_2d_payload
            is controller.viewer_2d_frame.array
        ))
        np.testing.assert_array_equal(controller.viewer_2d_frame.array, values[0])
    finally:
        release.set()


def test_cancelled_prepared_frame_releases_before_subsequent_viewer_load(
        viewer, monkeypatch):
    page, app, paths, values = viewer
    controller = page._context_controller
    entered, release = Event(), Event()
    commit = controller._viewer_2d.commit

    def gated_commit(owner, prepared):
        assert owner is controller._viewer_2d
        entered.set()
        assert release.wait(6)
        return commit(prepared)

    monkeypatch.setattr(type(controller._viewer_2d), "commit", gated_commit)
    try:
        QtTest.QTest.mouseClick(
            page._shell.scientific.next_frame, QtCore.Qt.LeftButton,
        )
        _wait(page, app, entered.is_set)
        prior_gate = controller.viewer_2d_context.commit_gate
        assert controller.viewer_2d_frame is None
        assert not controller.close_viewer_2d()
        assert prior_gate.cancelled
        release.set()
        _wait(page, app, controller.close_viewer_2d)

        page._open_viewer_2d_path(str(paths[1]))
        _wait(page, app, lambda: (
            controller.viewer_2d_frame is not None
            and controller.viewer_2d_context.original_path == str(paths[1])
            and page._shell.scientific._viewer_2d_payload
            is controller.viewer_2d_frame.array
        ))
        np.testing.assert_array_equal(controller.viewer_2d_frame.array, values[0])
    finally:
        release.set()


@pytest.mark.parametrize("action", ("load", "latest", "close"))
def test_file_click_during_prepared_frame_recovers_through_page(viewer, monkeypatch, action):
    page, app, paths, values = viewer
    controller = page._context_controller
    entered, release = Event(), Event()
    commit = controller._viewer_2d.commit

    def gated_commit(owner, prepared):
        if getattr(prepared.request, "label", None) == 1:
            entered.set()
            assert release.wait(6)
        return commit(prepared)

    monkeypatch.setattr(type(controller._viewer_2d), "commit", gated_commit)
    try:
        QtTest.QTest.mouseClick(page._shell.scientific.next_frame, QtCore.Qt.LeftButton)
        _wait(page, app, entered.is_set)
        scans = page._shell.browser.scans
        target = scans.item(_row(page._shell.browser, paths[1]))
        QtTest.QTest.mouseClick(scans.viewport(), QtCore.Qt.LeftButton,
                              pos=scans.visualItemRect(target).center())
        assert controller.viewer_2d_cleanup_pending
        expected = paths[1]
        if action == "latest":
            expected = paths[0]
            target = scans.item(_row(page._shell.browser, expected))
            QtTest.QTest.mouseClick(scans.viewport(), QtCore.Qt.LeftButton,
                                  pos=scans.visualItemRect(target).center())
        elif action == "close":
            from xdart.gui.tabs.scattering.events import CleanupStatus
            assert page.close_workspace().cleanup_status is CleanupStatus.CLEANUP_PENDING
            assert page._pending_viewer_2d_path is None
            release.set()
            _wait(page, app, lambda: page.close_workspace().cleanup_status is CleanupStatus.CLEANED)
            assert controller.viewer_2d_context is None
            return
        release.set()
        _wait(page, app, lambda: not controller.viewer_2d_loading)
        assert _wait_cleanup(page, app), controller.viewer_2d_diagnostic
        _wait(page, app, lambda: controller.viewer_2d_frame is not None
              and controller.viewer_2d_context.original_path == str(expected))
        np.testing.assert_array_equal(controller.viewer_2d_frame.array, values[0])
    finally:
        release.set()


def _wait_cleanup(page, app):
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        app.processEvents()
        page._drain_executor()
        if not page._context_controller.viewer_2d_cleanup_pending:
            return True
        time.sleep(0.005)
    return False


def _wait_timer_driven(app, predicate, timeout=6.0):
    """Process events only: the drain runs on the page's own run timer."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    return False


def test_completion_after_poll_keeps_the_drain_timer_alive(viewer, monkeypatch):
    """A catalog completion that lands on the transport worker between one
    tick's `poll_viewer_2d` and that tick's `_polling_needed` stop check must
    not strand the first-frame follow-up: nothing but the next tick submits
    it, and nothing but a GUI command restarts a stopped timer (the nightly
    xye_run_completion 2D-entry timeout with an empty notice)."""
    import xdart.gui.tabs.scattering.hydration_transport as transport

    page, app, paths, values = viewer
    controller = page._context_controller
    real_catalog = transport.catalog_viewer_2d

    def slow_catalog(*args, **kwargs):
        time.sleep(0.3)   # a tick polls while the catalog is still loading
        return real_catalog(*args, **kwargs)

    real_poll = controller.poll_viewer_2d
    injected = []

    def poll_then_complete():
        result = real_poll()
        owner = controller._viewer_2d
        if not injected and owner.loading and owner.catalog is None:
            deadline = time.monotonic() + 3
            while controller.viewer_2d_loading and time.monotonic() < deadline:
                time.sleep(0.001)
            injected.append(not controller.viewer_2d_loading)
        return result

    monkeypatch.setattr(transport, "catalog_viewer_2d", slow_catalog)
    monkeypatch.setattr(controller, "poll_viewer_2d", poll_then_complete)
    page._open_viewer_2d_path(str(paths[1]))
    entered = _wait_timer_driven(app, lambda: (
        controller.viewer_2d_frame is not None
        and controller.viewer_2d_context.original_path == str(paths[1])
        and page._shell.scientific._viewer_2d_payload is not None
    ))
    assert injected == [True], injected
    assert entered, dict(
        timer_active=page._run_timer.isActive(),
        state=None if controller.viewer_2d_context is None
        else controller.viewer_2d_context.state.value,
        loading=controller.viewer_2d_loading,
        catalog=controller._viewer_2d.catalog is not None,
        frame=controller.viewer_2d_frame is not None,
        diagnostic=controller.viewer_2d_diagnostic, notice=page._notice_text,
    )
    np.testing.assert_array_equal(controller.viewer_2d_frame.array, values[0])


def test_scans_row_follows_the_file_intent_while_its_catalog_loads(tmp_path, monkeypatch):
    """Rapid Down keys: a deferred open retried by the run timer closes the prior file and
    opens the next, whose catalog is still loading; the Scans row must stay on that file,
    or the next Down starts again from the top of the list."""
    import tifffile
    import xdart.gui.tabs.scattering.hydration_transport as hydration

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    paths = [tmp_path / f"f{index}.tif" for index in range(4)]
    for index, path in enumerate(paths):
        tifffile.imwrite(path, np.full((12, 16), index, dtype=np.uint16))
    page = ScatteringWorkspace(
        intents=RunIntentStore(RunIntent(processing_mode="2D Viewer", project_root=str(tmp_path),
                                         save_path=str(tmp_path))),
        lifecycle=ScatteringCoordinator(), sources=FilesystemSourceAdapter(),
    )
    try:
        page.resize(1200, 800)
        page.show()
        page._set_browser_directory(str(tmp_path), explicit=True)
        page._open_viewer_2d_path(str(paths[0]))
        browser, controller = page._shell.browser, page._context_controller
        _wait(page, app, lambda: controller.viewer_2d_frame is not None and browser.scans.count() == 5)
        entered, frame_released, catalog_released = Event(), Event(), Event()
        read, catalog = hydration.read_viewer_2d_frame, hydration.catalog_viewer_2d

        def held_frame(source, label, **values):  # file 1's frame read stays in flight
            if source.canonical_path == str(paths[1].resolve()):
                entered.set()
                assert frame_released.wait(6)
            return read(source, label, **values)

        def held_catalog(path, **values):  # file 2's catalog cannot beat the timer's refresh
            if str(path) == str(paths[2]):
                assert catalog_released.wait(6)
            return catalog(path, **values)

        monkeypatch.setattr(hydration, "read_viewer_2d_frame", held_frame)
        monkeypatch.setattr(hydration, "catalog_viewer_2d", held_catalog)
        current = lambda: (browser.scans.currentItem().data(QtCore.Qt.UserRole)  # noqa: E731
                           if browser.scans.currentItem() is not None else None)
        blocker = QtCore.QSignalBlocker(browser.scans)
        browser.scans.setCurrentRow(_row(browser, paths[0]))
        del blocker
        browser.scans.setFocus()
        QtTest.QTest.keyClick(browser.scans, QtCore.Qt.Key_Down)
        assert _wait_timer_driven(app, entered.is_set)
        QtTest.QTest.keyClick(browser.scans, QtCore.Qt.Key_Down)  # file 2 waits for file 1's cleanup
        assert page._pending_viewer_2d_path == str(paths[2])
        frame_released.set()
        assert _wait_timer_driven(app, lambda: page._pending_viewer_2d_path is None
                                  and controller.viewer_2d_context is not None
                                  and controller.viewer_2d_context.original_path == str(paths[2]))
        assert _wait_timer_driven(app, lambda: current() == str(paths[2]), timeout=1.0), current()
        QtTest.QTest.keyClick(browser.scans, QtCore.Qt.Key_Down)
        assert _wait_timer_driven(app, lambda: current() == str(paths[3]), timeout=1.0), current()
        assert str(paths[0]) not in (page._pending_viewer_2d_path,
                                     controller.viewer_2d_context.original_path)
        catalog_released.set()
        assert _wait_timer_driven(app, lambda: controller.viewer_2d_frame is not None
                                  and controller.viewer_2d_context.original_path == str(paths[3]))
    finally:
        frame_released.set()
        catalog_released.set()
        page.close_workspace()
        app.processEvents()
        page.deleteLater()
        app.processEvents()


def _click_auto_scale_button(page, app):
    """The operator's click on pyqtgraph's auto-scale button ("A", lower left of the raw image), which shows while the
    pointer is over the plot."""
    view = page._shell.scientific
    plot, graphics = view.raw.plot, view.raw.canvas.image_win
    QtTest.QTest.mouseMove(graphics.viewport(), graphics.mapFromScene(plot.vb.sceneBoundingRect().center()))
    _wait(page, app, plot.autoBtn.isVisible)
    button = plot.autoBtn
    where = graphics.mapFromScene(button.mapToScene(button.boundingRect().center()))
    QtTest.QTest.mouseMove(graphics.viewport(), where)
    QtTest.QTest.mouseClick(graphics.viewport(), QtCore.Qt.LeftButton, pos=where)


@pytest.mark.parametrize("gesture", ["next file", "next frame"])
def test_auto_scale_button_then_navigation_keeps_the_image_in_view(viewer, monkeypatch, gesture):
    """VIEWER2D-AUTOSCALE-NAV-1229 (his report on 1.2.27; pre-existing since bb57a8698, v1.1.5). The auto-scale button
    turns the raw pane's auto-range on. The next file or frame empties the pane while it is read; a paint then fitted
    the empty image's null rectangle at the origin, where pyqtgraph keeps the old span centred, and the render kept
    that range, so the image sat in one corner of a view centred on (0, 0)."""
    import xdart.gui.tabs.scattering.hydration_transport as hydration

    page, app, paths, values = viewer
    view, browser = page._shell.scientific, page._shell.browser
    controller = page._context_controller
    box = view.raw.canvas.imageViewBox
    _click_auto_scale_button(page, app)
    assert all(box.autoRangeEnabled())
    entered, release = Event(), Event()
    read = hydration.read_viewer_2d_frame

    def gated_read(catalog, label, **kwargs):
        entered.set()
        assert release.wait(6)
        return read(catalog, label, **kwargs)

    monkeypatch.setattr(hydration, "read_viewer_2d_frame", gated_read)
    try:
        if gesture == "next file":
            blocker = QtCore.QSignalBlocker(browser.scans)
            browser.scans.setCurrentRow(_row(browser, paths[0]))
            del blocker
            browser.scans.setFocus()
            QtTest.QTest.keyClick(browser.scans, QtCore.Qt.Key_Down)
        else:
            QtTest.QTest.mouseClick(view.next_frame, QtCore.Qt.LeftButton)
        _wait(page, app, entered.is_set)
        assert view.raw.image.image is None  # emptied while the next image is read
        view.raw.canvas.grab()  # a paint in that interval
        release.set()
        path, label = (paths[1], 0) if gesture == "next file" else (paths[0], 1)
        _wait(page, app, lambda: controller.viewer_2d_frame is not None
              and controller.viewer_2d_frame.label == label
              and controller.viewer_2d_context.original_path == str(path)
              and view._viewer_2d_payload is controller.viewer_2d_frame.array)
    finally:
        release.set()
    for _ in range(5):  # any range change a paint still owes
        view.raw.canvas.grab()
        app.processEvents()
    rows, columns = values.shape[1:]
    (x0, x1), (y0, y1) = box.viewRange()
    assert x0 <= 0 and x1 >= columns - 1 and y0 <= 0 and y1 >= rows - 1, box.viewRange()
    assert ((x0 + x1) / 2, (y0 + y1) / 2) == pytest.approx(((columns - 1) / 2, (rows - 1) / 2), abs=0.5)


def test_rect_view_box_auto_range_leaves_out_an_image_without_pixels():
    """The shared view box under every Int plot and image pane fits what its items show. An image item holding no
    pixels has no extent; pyqtgraph counted its null rectangle at the item's corner, so an emptied pane auto-ranged onto
    that point (VIEWER2D-AUTOSCALE-NAV-1229). Items a caller names are counted as given."""
    import pyqtgraph as pg

    from xdart.gui.gui_utils import RectViewBox

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = pg.PlotWidget(viewBox=RectViewBox())
    widget.resize(400, 300)
    widget.show()
    box = widget.getViewBox()
    image = pg.ImageItem(np.ones((16, 16)))
    image.setRect(QtCore.QRectF(40, 30, 16, 12))
    box.addItem(image)
    try:
        box.enableAutoRange()
        widget.grab()
        fitted = box.viewRect().center().toTuple()
        assert fitted == pytest.approx((48, 36))
        image.clear()
        widget.grab()
        assert box.viewRect().center().toTuple() == pytest.approx(fitted)  # kept, not moved onto (40, 30)
        box.addItem(pg.PlotDataItem([100., 200.], [5., 9.]))
        widget.grab()
        (x0, x1), _y = box.viewRange()
        assert 90 < x0 < 100 and 200 < x1 < 210, box.viewRange()  # the curve alone, not stretched to the image corner
        assert box.childrenBounds(items=[image]) == [[40.0, 40.0], [30.0, 30.0]]
    finally:
        widget.deleteLater()  # the Qt test boundary closes it, then delivers the deletion
