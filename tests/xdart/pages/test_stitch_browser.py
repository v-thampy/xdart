"""Stitch's Data Browser is Int's own (AUD-9 stage 2b G3b; hard rule 14; Codex's Stitch/Int reuse audit R1):
the page mounts ``BrowserView`` with a results profile (several results for an overlay, each result's
contributing frames, Open… · Metadata · Raw image) instead of its copied menus, heading and two lists. Each row
keeps one item of Codex's preservation list, now through the owner."""
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from pyqtgraph.Qt import QtCore, QtWidgets

from xdart.gui.pages.services import empty_host_services
from xdart.gui.pages.values import PageCleanup, SCATTERING_PAGE_KEY
from xdart.gui.tabs.scattering.browser_view import BrowserView
from xdart.gui.tabs.scattering.shell_values import ShellCommand, ShellCommandKind
from xdart.gui.tabs.stitch.page import StitchPage
from tests.xdart.pages.test_stitch_page import _Status, _wait, qapp  # noqa: F401
from tests.xdart.tools.test_stitch_native_values import _native_form

_ROLE = QtCore.Qt.ItemDataRole.UserRole


def _close(page, qapp):
    deadline = time.monotonic() + 5
    while page.shutdown().status is PageCleanup.PENDING and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.005)
    assert page.shutdown().status is PageCleanup.CLEAN
    page.deleteLater()
    qapp.processEvents()


def test_stitch_mounts_ints_data_browser_with_its_menus_lists_and_actions(qapp, monkeypatch):
    page = StitchPage(empty_host_services(_Status()))
    tools, opened = [], []
    page.toolRequested.connect(tools.append)
    monkeypatch.setattr(page, "open_result", lambda path=None: opened.append(path))
    try:
        assert type(page.browser) is BrowserView
        profile = page.browser.profile
        assert profile.results and profile.result_selection == "extended" and profile.result_frames
        assert page.results is page.browser.scans and page.frames is page.browser.result_frames
        for name in ("stitchResults", "stitchFrames", "browserHeading"):  # the copies are gone
            assert page.findChild(QtWidgets.QWidget, name) is None
        assert [action.text() for action in page.browser.menus["File"].actions()] == [
            "Open Folder", "Open result…", "Integration workspace"]
        hosts = page.mount_points()
        assert hosts.config_menu is page.browser.menus["Config"] and hosts.help_menu is page.browser.menus["Help"]
        page.browser.menus["File"].actions()[2].trigger()
        page.browser.menus["File"].actions()[1].trigger()
        page.browser.open_result.click()
        assert tools == [str(SCATTERING_PAGE_KEY)] and opened == [None, None]
        assert (page.open_button, page.metadata_button, page.raw_button) == (
            page.browser.open_result, page.browser.metadata, page.browser.raw_image)
        assert page.browser.show_all.isHidden() and page.browser.auto_last.isHidden()
        assert not page.metadata_button.isEnabled() and not page.raw_button.isEnabled()  # no result yet
    finally:
        _close(page, qapp)


def test_stitch_frames_keep_identities_grouped_labels_and_excluded_marks_in_ints_browser(qapp, tmp_path):
    from tests.core.test_analysis_stitch_auxiliary import _publish
    from tests.core.test_frame_screen import test_grouped_scans_are_screened_only_against_themselves
    path, _raw, _project, _receipt = _publish(tmp_path)
    screened = tmp_path / "screened"
    screened.mkdir()
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.open_result(path)
        _wait(page, qapp)
        frames = page.browser.result_frames
        assert [frames.item(i).text() for i in range(frames.count())] == ["Full", "2-0", "2-1", "3-0"]
        identities = [tuple(json.loads(frames.item(i).data(_ROLE))) for i in range(1, frames.count())]
        assert [frame for _scan, frame in identities] == [0, 1, 0]
        assert identities[0][0] == identities[1][0] != identities[2][0]  # two scans' own storage groups
        assert page.raw_button.isEnabled() and page.browser.current_result_frame_label() == "Full"
        page._show_raw()
        _wait(page, qapp)
        page.frames.setCurrentRow(3)  # a user choosing a frame: the raw read follows it
        assert page.browser.current_result_frame() == frames.item(3).data(_ROLE)
        assert page.scientific.raw_popup_status.text() == "Loading selected frame…"
        _wait(page, qapp)
        assert "3-0" in page.scientific.raw_popup_status.text() and page.browser.current_result_frame_label() == "3-0"
        page.scientific.raw_popup_dialog.close()
        page.open_result(test_grouped_scans_are_screened_only_against_themselves(screened))
        _wait(page, qapp)
        items = [frames.item(i) for i in range(frames.count())]
        assert [item.text() for item in items][-2:] == ["dim-3", "dim-4 · excluded"]
        assert items[-1].foreground().color() != items[-2].foreground().color()  # muted
        assert "Frame check: empty, excluded from the result" in items[-1].toolTip()
    finally:
        _close(page, qapp)


@pytest.fixture
def no_recent(monkeypatch):
    from xdart.gui.tabs.stitch import page as module
    monkeypatch.setattr(module, "_RECENT_BYTES", 0)


def test_stitch_overlay_selection_stepping_and_read_back_live_in_ints_browser(qapp, tmp_path, no_recent):
    page = StitchPage(empty_host_services(_Status()))
    select = QtCore.QItemSelectionModel.SelectionFlag
    try:
        page.load_form(_native_form(tmp_path, "multigeometry"))  # three outputs
        _wait(page, qapp)
        page.run_bar.startButton.click()
        _wait(page, qapp)
        deadline = time.monotonic() + 5
        while page._result_browser.busy and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(.005)
        assert not page._result_browser.busy
        paths = page.browser.listed_results()
        assert len(paths) == 3
        def select_path(path, flag):
            row = next(i for i in range(page.results.count()) if page.results.item(i).data(_ROLE) == path)
            page.results.setCurrentRow(row, flag)
        page._view_command(ShellCommand(ShellCommandKind.SET_PLOT_MODE, "Overlay"))
        select_path(paths[2], select.ClearAndSelect)
        select_path(paths[0], select.Select)  # a user adding a result to the overlay
        _wait(page, qapp)  # the one Single let go is read back, the selection kept
        assert page.browser.current_result() == paths[0]
        assert set(page.browser.selected_results()) == {paths[0], paths[2]}
        assert set(page._payloads) == {paths[0], paths[2]} and len(page.curve.listDataItems()) == 2
        (Path(paths[0]).parent / "new-folder").mkdir()
        page._result_browser.refresh()
        deadline = time.monotonic() + 5
        while page._result_browser.busy and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(.005)
        assert not page._result_browser.busy
        assert set(page.browser.selected_results()) == {paths[0], paths[2]}
        assert page.browser.current_result() == paths[0] and len(page.curve.listDataItems()) == 2
        page.scientific.next_frame.click()  # Overlay visits add the current curve, as Int's do
        _wait(page, qapp)
        assert page.browser.current_result() == paths[1]
        assert set(page.browser.selected_results()) == set(paths)
        assert set(page._payloads) == set(paths) and len(page.curve.listDataItems()) == 3
        # a filter narrows the other rows, never what is shown: the overlay's results all stay
        page.browser.filename_filter.setText(Path(paths[1]).name)
        assert set(page.browser.listed_results()) == set(paths)
        assert page.browser.current_result() == paths[1] and set(page.browser.selected_results()) == set(paths)
        assert len(page.curve.listDataItems()) == 3 and set(page._listed) == set(paths)
        select_path(paths[1], select.ClearAndSelect)  # the overlay down to the current result
        _wait(page, qapp)
        page.browser.set_filename_filter(Path(paths[1]).name)  # the same text, applied again
        assert page.browser.listed_results() == (paths[1],)
        assert page.browser.current_result() == paths[1] and page.browser.selected_results() == (paths[1],)
        assert len(page.curve.listDataItems()) == 1 and set(page._listed) == set(paths)
        page.browser.filename_filter.setText("*")
        assert set(page.browser.listed_results()) == set(paths)
        assert page.browser.current_result() == paths[1] and page.browser.selected_results() == (paths[1],)
        page._view_command(ShellCommand(ShellCommandKind.SET_PLOT_MODE, "Single"))
        _wait(page, qapp)  # Single: the current result alone, read back if it was let go
        assert page.browser.selected_results() == (paths[1],) and page.browser.current_result() == paths[1]
        assert set(page._payloads) == {paths[1]} and len(page.curve.listDataItems()) == 1
        frames, raw = page.frames.count(), page.raw_button.isEnabled()
        page.clear_plot()  # Int's Clear (FIT-ALL-SELECTION-1230): the highlight empties, the result shown stays
        assert page.browser.current_result() == paths[1] and page.browser.selected_results() == ()
        assert len(page.curve.listDataItems()) == 1
        assert page.frames.count() == frames and page.raw_button.isEnabled() == raw
    finally:
        _close(page, qapp)


def test_a_catalog_result_opens_through_the_native_stitch_reader(qapp, tmp_path):
    from tests.core.test_analysis_stitch_auxiliary import _publish
    path, _raw, _project, _receipt = _publish(tmp_path)
    page = StitchPage(empty_host_services(_Status()))
    try:
        page._result_browser.set_directory(str(Path(path).parent))
        deadline = time.monotonic() + 5
        while page._result_browser.busy and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(.005)
        assert str(path) not in page.browser.listed_results()  # the fixture has a custom filename
        page.browser.filename_filter.setText("*")  # every result retains explicit catalog loading
        assert str(path) in page.browser.listed_results()
        assert page.browser.current_result() is None and not page._payloads
        page.browser.set_current_result(str(path), keep_selection=False)
        _wait(page, qapp)
        assert str(path) in page._payloads and page.browser.current_result() == str(path)
        assert page.browser.result_frames.item(0).text() == "Full"
        assert len(page.curve.listDataItems()) == 1
    finally:
        _close(page, qapp)


def test_a_contributing_frame_opens_in_the_views_own_raw_popup(qapp, tmp_path):
    """Codex's Stitch/Int reuse audit R2a: the browser's Raw image opens the scientific view's own raw pop-up,
    not a page-built dialog of its own. The frame stays through the page's own redraws, Full Raw reads it
    again, and closing it releases the page's frame."""
    from tests.core.test_analysis_stitch_auxiliary import _publish
    path, raw, _project, _receipt = _publish(tmp_path)
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.open_result(path)
        _wait(page, qapp)
        page.raw_button.click()
        _wait(page, qapp)
        view = page.scientific
        assert view.raw_popup_shown() and view.raw_popup_dialog.windowTitle() == "Stitch contributing frame"
        assert view.raw_popup_image.image.image is not None
        assert view.raw_popup_status.text() == "2-0 · Thumbnail"
        page._draw()  # the page's own redraw reconciles the view (Int 1D, no heavy frame)
        assert view.raw_popup_image.image.image is not None
        view.raw_popup_full.click()
        _wait(page, qapp)
        assert view.raw_popup_status.text() == "2-0 · Full Raw"
        np.testing.assert_array_equal(page._raw_frame_view.raw, raw)
        view.raw_popup_dialog.close()
        qapp.processEvents()
        assert page._raw_frame_view is None and view.raw_popup_image.canvas.raw_image.size == 0
    finally:
        _close(page, qapp)


def _held_catalog(monkeypatch):
    """Hold the real folder read until ``release`` (call before building the page or bridge: the owner captures its
    reader then). Its thread sets ``entered``, waits, then runs the real enumeration with every original argument."""
    from xdart.gui.tabs.scattering import processed_browser
    real, entered, release = processed_browser.enumerate_processed_artifacts, threading.Event(), threading.Event()

    def held(*args, **kwargs):
        entered.set()
        if not release.wait(30):  # a test that never releases fails loudly instead of reading late
            raise TimeoutError("held catalog read was never released")
        return real(*args, **kwargs)
    monkeypatch.setattr(processed_browser, "enumerate_processed_artifacts", held)
    return entered, release


def _wait_for_catalog(bridge, qapp):
    deadline = time.monotonic() + 10
    while True:
        while bridge.busy and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(.005)
        qapp.processEvents()
        # The final pump can deliver an idle catalog poll that starts another read.
        if not bridge.busy or time.monotonic() >= deadline:
            break
    assert not bridge.busy


def test_results_not_yet_catalogued_take_the_catalogs_place(qapp, tmp_path, monkeypatch):
    """Stitch's and RSM's shared bridge: a loaded result the folder catalog has not read yet (or never will) is listed
    where the catalog lists it, so no row moves when the catalog lands; with no folder nothing lands (arrival order)."""
    from xdart.gui.tabs.scattering.browser_view import ResultDirectoryBrowser
    folder = tmp_path / "out"
    (folder / "scan5").mkdir(parents=True)
    arrival = ("scan10", "scan2", "combined", "scan02", "scan1")  # scan2 before scan02: the exact-name tie-break
    for name in arrival:
        (folder / f"{name}.nexus").write_bytes(b"")
    loaded = [str(folder / f"{name}.nexus") for name in (*arrival, "missing")]
    folder_order = ["combined", "missing", "scan1", "scan02", "scan2", "scan10"]
    browser = BrowserView()
    inactive = ResultDirectoryBrowser(browser)
    assert [entry.identifier for entry in inactive.entries(loaded)] == loaded
    entered, release = _held_catalog(monkeypatch)
    bridge = ResultDirectoryBrowser(browser)
    try:
        bridge.set_directory(str(folder))
        assert entered.wait(10)
        with monkeypatch.context() as probe:  # placing a result never touches the filesystem on the GUI thread
            for name in ("stat", "lstat"):
                probe.setattr(os, name, lambda *a, _name=name, **k: pytest.fail(f"os.{_name} on the GUI thread"))
            pending = bridge.entries(loaded)
        assert [Path(entry.identifier).stem for entry in pending] == folder_order
        release.set()
        _wait_for_catalog(bridge, qapp)
        assert [entry.label for entry in bridge.entries(loaded)] == [
            "..", "combined.nexus", "missing.nexus", "scan1.nexus", "scan02.nexus", "scan2.nexus", "scan5/",
            "scan10.nexus"]
    finally:
        release.set()
        deadline = time.monotonic() + 10
        while not (bridge.close() and inactive.close()) and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(.005)
        assert bridge.close() and inactive.close()
        browser.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("kind", ("stitch", "rsm"))
def test_a_loaded_dot_named_result_stays_out_of_the_native_browser(qapp, tmp_path, kind):
    hidden = tmp_path / f".sample_{'stitch1d' if kind == 'stitch' else 'rsm'}.nexus"
    visible = hidden.with_name(hidden.name[1:])
    if kind == "stitch":
        from tests.core.test_analysis_stitch_auxiliary import _publish

        _publish(tmp_path, target=hidden)
        page = StitchPage(empty_host_services(_Status()))
        close = _close
    else:
        from tests.core.test_analysis_artifact import (
            test_analysis_artifact_v2_rsm_round_trip_is_a_closed_exact_branch as write_record,
        )
        from tests.xdart.pages.test_rsm_page import _close as close, _page

        write_record(tmp_path, False, target=hidden)
        page = _page(qapp)
    visible.write_bytes(hidden.read_bytes())
    try:
        page.browser.filename_filter.setText("*")
        if kind == "stitch":
            page.open_result(hidden)
            _wait(page, qapp, catalog=True)
        else:
            from tests.xdart.pages.test_rsm_page import _wait as wait_rsm

            assert page.reopen(hidden)
            wait_rsm(page, qapp, lambda: not page.active() and not page._result_browser.busy)
        assert str(hidden) in page._listed  # read and registered, even if absent from the visible selection cache
        assert page.browser.listed_results() == (str(visible),)
    finally:
        close(page, qapp)


@pytest.mark.parametrize("kind", ("stitch", "rsm"))
def test_native_browser_filename_filter_refresh_navigation_and_time(qapp, tmp_path, kind):
    from xdart.gui.tabs.rsm.page import RSMPage
    page = (StitchPage if kind == "stitch" else RSMPage)(empty_host_services(_Status()))
    expected = "_stitch1d, _stitch2d" if kind == "stitch" else "_rsm"  # Stitch 1D shows a 2D record's I(q)
    for index, name in enumerate(("a_stitch1d.nexus", "b_rsm.nexus", "c_int1d.nexus"), 1):
        target = tmp_path / name
        target.write_bytes(b"catalog only; scientific admission remains strict")
        os.utime(target, ns=(index * 1_000_000_000, index * 1_000_000_000))
    (tmp_path / "folder").mkdir()
    try:
        assert not page.browser.date_sort.isHidden() and not page.browser.show_dirs.isHidden()
        assert page.browser.filename_filter.text() == ""  # Auto, shown faded
        assert page.browser.filename_filter.placeholderText() == f"Auto: {expected}"
        page._result_browser.set_directory(str(tmp_path))
        deadline = time.monotonic() + 5
        while page._result_browser.busy and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(.005)
        assert [Path(path).name for path in page.browser.listed_results()] == [
            "a_stitch1d.nexus" if kind == "stitch" else "b_rsm.nexus"]
        catalog = page._result_browser._owner.catalog
        page.browser.filename_filter.setText("*")
        assert [Path(path).name for path in page.browser.listed_results()] == [
            "a_stitch1d.nexus", "b_rsm.nexus", "c_int1d.nexus"]
        page.browser.date_sort.click()
        deadline = time.monotonic() + 5
        while page._result_browser.busy and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(.005)
        assert [Path(path).name for path in page.browser.listed_results()] == [
            "c_int1d.nexus", "b_rsm.nexus", "a_stitch1d.nexus"]
        assert page.browser.scans.item(0).text() == ".."
        page._result_browser.refresh()
        deadline = time.monotonic() + 5
        while page._result_browser.busy and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(.005)
        assert page.browser.filename_filter.text() == "*"
        assert {entry.artifact for entry in catalog} == {
            entry.artifact for entry in page._result_browser._owner.catalog}
        page.browser.filename_filter.setText("INT1D")
        assert [Path(path).name for path in page.browser.listed_results()] == ["c_int1d.nexus"]
        page._result_browser.set_directory(str(tmp_path / "folder"))
        deadline = time.monotonic() + 5
        while page._result_browser.busy and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(.005)
        assert page.browser.filename_filter.text() == "INT1D"
        assert page.browser.scans.item(0).text() == ".."
    finally:
        if kind == "rsm":
            from tests.xdart.pages.test_rsm_page import _close as close_rsm
            close_rsm(page, qapp)
        else:
            _close(page, qapp)


def test_a_result_not_yet_catalogued_lists_as_the_newest_in_time_order(qapp, tmp_path):
    """Time order (newly offered in Stitch and RSM): a result just written but not yet catalogued sorts first, where
    the catalog will put it, so no row moves when the catalog lands (it listed last, then jumped to the top)."""
    from xdart.gui.tabs.scattering.browser_view import ResultDirectoryBrowser
    for index, name in enumerate(("a_stitch1d.nexus", "b_stitch1d.nexus"), 1):
        (tmp_path / name).write_bytes(b"catalog only")
        os.utime(tmp_path / name, ns=(index * 1_000_000_000, index * 1_000_000_000))
    browser = BrowserView()
    bridge = ResultDirectoryBrowser(browser, processing_mode="Stitch 1D")

    try:
        bridge.set_directory(str(tmp_path))
        _wait_for_catalog(bridge, qapp)
        bridge.set_date_sorted(True)
        _wait_for_catalog(bridge, qapp)
        written = tmp_path / "c_stitch1d.nexus"
        written.write_bytes(b"catalog only")
        pending = [entry.label for entry in bridge.entries([str(written)])]
        bridge.refresh()
        _wait_for_catalog(bridge, qapp)
        assert pending == [entry.label for entry in bridge.entries([str(written)])] == [
            "..", "c_stitch1d.nexus", "b_stitch1d.nexus", "a_stitch1d.nexus"]
    finally:
        deadline = time.monotonic() + 10
        while not bridge.close() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(.005)
        assert bridge.close()
        browser.deleteLater()
        qapp.processEvents()
