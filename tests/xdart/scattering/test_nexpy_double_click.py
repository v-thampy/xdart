"""NEXT-1212-NEXPY-DOUBLE-CLICK (maintainer, 2026-11-17: "double click a nexus file in the data browser to open in
nexPy and remove the open in Nexpy shortcut in tools"; his pick "Double-click on every page"), and the ScientificView
timer fix folded into it (NIGHTLY-REDS-1212, his pick "Add as a small fix (Recommended)").

Real pages over real results, real mouse events on Int's Browse, and the one ExternalToolRegistry launch and refusal
path; only the detached process spawn is recorded instead of run."""
from __future__ import annotations

import time

import pytest
from pyqtgraph.Qt import QtCore, QtTest, QtWidgets

from tests.xdart.scattering._output_slots import written
from tests.xdart.scattering.test_browse_reference_rings_run import _pump, _reopen, _series
from tests.xdart.scattering.test_external_tools import _executable
from tests.xdart.scattering.test_p1b_output_graph import _TERMINAL, _run_to_terminal
from tests.xdart.scattering.test_predicted_ring_overlays import qapp  # noqa: F401
from xdart.gui.pages.services import empty_host_services
from xdart.gui.pages.values import PageCleanup
from xdart.gui.tabs.scattering.adapters.run_executor import StandardRunExecutor
from xdart.gui.tabs.scattering.adapters.source import FilesystemSourceAdapter
from xdart.gui.tabs.scattering.browser_view import BrowserResult, BrowserView, keyed_list_profile
from xdart.gui.tabs.scattering.coordinator import ScatteringCoordinator
from xdart.gui.tabs.scattering.external_tools import ExternalToolConfig, ExternalToolRegistry
from xdart.gui.tabs.scattering.page import ScatteringWorkspace
from xdart.gui.tabs.scattering.workspace_shell import ScatteringWorkspaceShell
from xrd_tools.session.intent_store import RunIntentStore

_ROLE = int(QtCore.Qt.ItemDataRole.UserRole)
_ACCEPTED = "NeXpy launch request accepted for the selected NeXus."


def _tip():
    """Imported in each row (a missing API fails only its row)."""
    from xdart.gui.tabs.scattering.browser_view import NEXPY_DOUBLE_CLICK_TIP
    return NEXPY_DOUBLE_CLICK_TIP


def _registry(tmp_path, calls, *, found=True):
    nexpy = _executable(tmp_path / "nexpy") if found else "/missing/nexpy"
    return nexpy, ExternalToolRegistry(ExternalToolConfig(nexpy_executable=nexpy), environment={},
                                       popen=lambda argv, **_options: calls.append(tuple(argv)))


def _two_results(tmp_path):
    """Two real Int 1D results side by side in one folder."""
    paths = []
    for value, name in enumerate(("first", "second")):
        intent = _series(tmp_path / name, (16.0, 16.0), mode="Int 1D")
        intent.save_path = str(tmp_path / "processed" / f"{name}.nexus")
        executor, identity, events = _run_to_terminal(intent, request_value=9931 + value)
        executor.close(identity)
        assert [event.kind.name for event in events if event.kind in _TERMINAL] == ["FINISHED"]
        paths.append(written(intent.save_path, "Int 1D"))
    return intent, paths


def _row(browser, path):
    scans = browser.scans
    return next((scans.item(row) for row in range(scans.count()) if scans.item(row).data(_ROLE) == str(path)), None)


def _double_click(qapp, browser, item, gap=.2):
    """A person's double-click: a press and release (the click), about ``gap`` seconds in which the page handles
    that click, then the double-click event and its release. (Qt's test ``mouseDClick`` sends only the double-click
    event, which a list ignores without the press before it.) Returns the recheck commands the list sent meanwhile
    (BROWSE-CLICK-128's path for a click on the result already open)."""
    from xdart.gui.tabs.scattering.shell_values import ShellCommandKind
    rechecks = []

    def observe(command):
        if command.kind is ShellCommandKind.SELECT_SCAN and command.path == ("artifact", "recheck"):
            rechecks.append(command.value)
    browser.commandRequested.connect(observe)
    try:
        viewport, button = browser.scans.viewport(), QtCore.Qt.MouseButton.LeftButton
        plain, center = QtCore.Qt.KeyboardModifier(0), browser.scans.visualItemRect(item).center()
        QtTest.QTest.mouseClick(viewport, button, plain, center)
        deadline = time.monotonic() + gap
        while time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(.005)
        QtTest.QTest.mouseDClick(viewport, button, plain, center)
        QtTest.QTest.mouseRelease(viewport, button, plain, center)
        qapp.processEvents()
    finally:
        browser.commandRequested.disconnect(observe)
    return rechecks


def _refusal(browser):
    """The text of the refusal box a double-click opened beside the Data Browser, or None."""
    boxes = [box for box in browser.findChildren(QtWidgets.QMessageBox, "browserRefusalBox") if box.isVisible()]
    # window-modal and non-blocking beside the Data Browser, as QDialog.open() would make it
    assert all(box.windowModality() == QtCore.Qt.WindowModality.WindowModal for box in boxes)
    return None if not boxes else (boxes[-1].text(), boxes[-1].informativeText())


def _loaded(page):
    capture = page._capture_current_loaded_browse()
    return None if capture is None else capture.target


@pytest.fixture
def int_page(qapp, tmp_path):
    pages = []

    def build(intent, registry):
        page = ScatteringWorkspace(intents=RunIntentStore(intent), lifecycle=ScatteringCoordinator(),
                                   sources=FilesystemSourceAdapter(), executor=StandardRunExecutor(join_timeout=2.),
                                   external_tool_registry=registry)
        pages.append(page)
        page.show()
        return page, page.findChild(ScatteringWorkspaceShell)
    yield build
    for page in pages:
        page.close()
        page.deleteLater()
    qapp.processEvents()


def test_int_tools_keep_silx_and_browse_names_the_double_click(qapp, tmp_path, int_page):
    intent = _series(tmp_path / "scan", (16.0,), mode="Int 1D")
    _nexpy, registry = _registry(tmp_path, [])
    _page, shell = int_page(intent, registry)
    labels = [button.text() for button in shell.tools.findChildren(QtWidgets.QPushButton)]
    assert "▦ silx HDF5 Viewer…" in labels and not any("NeXpy" in label for label in labels)
    assert shell.browser.scans_label.toolTip().endswith(_tip())


def test_int_double_click_opens_the_clicked_result_in_nexpy_and_in_xdart(qapp, tmp_path, int_page):
    intent, (first, second) = _two_results(tmp_path)
    calls = []
    nexpy, registry = _registry(tmp_path, calls)
    page, shell = int_page(intent, registry)
    _reopen(qapp, page, first)
    assert _loaded(page) == str(first)
    assert _pump(qapp, lambda: _row(shell.browser, second) is not None), "the folder never listed the second result"
    assert _double_click(qapp, shell.browser, _row(shell.browser, second)) == []
    assert calls == [(nexpy, str(second))], page._notice_text  # the row's own file, whichever was loaded
    assert page._notice_text == _ACCEPTED and _refusal(shell.browser) is None
    assert _pump(qapp, lambda: _loaded(page) == str(second)), page._notice_text  # its first click opened it here
    assert calls == [(nexpy, str(second))]
    # On the result already open, the click rechecks it once, as a single click does; the double-click does not.
    assert _double_click(qapp, shell.browser, _row(shell.browser, second)) == [str(second)]
    assert calls == [(nexpy, str(second))] * 2


def test_int_double_click_refusal_is_said_and_stays_said_once_the_result_opens(qapp, tmp_path, int_page):
    intent, (first, second) = _two_results(tmp_path)
    calls = []
    _nexpy, registry = _registry(tmp_path, calls, found=False)
    page, shell = int_page(intent, registry)
    _reopen(qapp, page, first)
    assert _pump(qapp, lambda: _row(shell.browser, second) is not None)
    _double_click(qapp, shell.browser, _row(shell.browser, second))
    refusal = "Configured executable from XDART_NEXPY_EXECUTABLE is unavailable."
    assert calls == [] and page._notice_text == refusal
    assert _refusal(shell.browser) == ("NeXpy did not open", refusal)
    assert _pump(qapp, lambda: _loaded(page) == str(second)), page._notice_text
    deadline = time.monotonic() + .5
    while time.monotonic() < deadline:
        qapp.processEvents()
    # the status line moves on with the click's own work (it opened the result); the box stays until closed
    assert _refusal(shell.browser) == ("NeXpy did not open", refusal)


class _Status:
    def show(self, text, timeout_ms=0):
        pass


def _dispose(page, qapp, timeout=30.):
    close = getattr(page, "shutdown", None) or page.close_page  # Stitch's shutdown, RSM's close_page
    until = time.monotonic() + timeout
    receipt = close()
    while receipt.status is PageCleanup.PENDING and time.monotonic() < until:
        qapp.processEvents()
        time.sleep(.005)
        receipt = close()
    assert receipt.status is PageCleanup.CLEAN, receipt
    page.deleteLater()
    qapp.processEvents()


@pytest.mark.parametrize("kind", ["stitch", "rsm"])
def test_stitch_and_rsm_double_click_open_a_result_in_nexpy_and_refuse_while_writing(qapp, tmp_path, monkeypatch,
                                                                                     kind):
    if kind == "stitch":
        from xdart.gui.tabs.stitch.page import StitchPage as Page
        name = "sample_stitch1d.nexus"
    else:
        from xdart.gui.tabs.rsm.page import RSMPage as Page
        name = "sample_rsm.nexus"
    folder = tmp_path / "results"
    folder.mkdir()
    (folder / "inner").mkdir()
    result = folder / name
    result.write_bytes(b"")
    calls = []
    nexpy, registry = _registry(tmp_path, calls)
    page = Page(empty_host_services(_Status()))
    try:
        page._external_tools = registry
        page._result_browser.set_directory(str(folder))
        assert _pump(qapp, lambda: _row(page.browser, result) is not None and _row(page.browser, folder / "inner")
                     is not None), "the results folder was never listed"
        page.browser.scans.itemDoubleClicked.emit(_row(page.browser, folder / "inner"))  # a folder opens, as before
        assert calls == []
        # a person's double-click: its first click selects the result, which the page tries to open (this
        # placeholder file is empty, so that read fails and says so), and the double-click still reaches the row
        _double_click(qapp, page.browser, _row(page.browser, result))
        assert calls == [(nexpy, str(result))] and _refusal(page.browser) is None
        assert page.browser.scans_label.toolTip() == _tip()
        monkeypatch.setattr(type(page._live_watcher), "busy", property(lambda _self: True))
        _double_click(qapp, page.browser, _row(page.browser, result))
        assert calls == [(nexpy, str(result))]
        writing = "A Run is writing results; wait for it to finish."
        assert _refusal(page.browser) == ("NeXpy did not open", writing)
        monkeypatch.undo()
    finally:
        _dispose(page, qapp)


def test_only_a_nexus_row_asks_for_nexpy(qapp):
    """A raw image row (the 2D Viewer's list) keeps its click's meaning alone: no NeXpy request, no refusal box."""
    from xdart.gui.tabs.scattering.browser_view import BrowserProfile
    from xdart.gui.tabs.scattering.shell_values import ShellCommandKind
    view = BrowserView(profile=BrowserProfile(results=True, nexpy_double_click=True))
    commands = []
    view.commandRequested.connect(commands.append)
    try:
        view.reconcile_results((BrowserResult("/data/sample_0001.tif", "sample_0001.tif"),
                                BrowserResult("/data/sample_int1d.NEXUS", "sample_int1d.NEXUS")), None)
        view.scans.itemDoubleClicked.emit(view.scans.item(0))
        assert not [command for command in commands if command.kind is ShellCommandKind.LAUNCH_EXTERNAL_VIEWER]
        view.scans.itemDoubleClicked.emit(view.scans.item(1))
        launches = [command for command in commands if command.kind is ShellCommandKind.LAUNCH_EXTERNAL_VIEWER]
        assert [(command.value, command.artifacts) for command in launches] == [
            ("nexpy_selected", ("/data/sample_int1d.NEXUS",))]
        assert _refusal(view) is None
    finally:
        view.deleteLater()
        qapp.processEvents()


def test_a_keyed_tool_list_does_not_open_nexpy(qapp):
    view = BrowserView(profile=keyed_list_profile("Phases"))
    commands = []
    view.commandRequested.connect(commands.append)
    try:
        view.reconcile_results((BrowserResult("/data/sample_int1d.nexus", "sample"),), None)
        view.scans.itemDoubleClicked.emit(view.scans.item(0))
        assert commands == [] and _tip() not in view.scans_label.toolTip()
    finally:
        view.deleteLater()
        qapp.processEvents()


def test_share_alignment_timers_die_with_their_view(qapp):
    """NIGHTLY-REDS-1212: a share-alignment pass scheduled just before the view is deleted never runs."""
    from xdart.gui.tabs.scattering.scientific_view import ScientificView
    view = ScientificView()
    ran = []
    view._align_curve_under_cake = lambda: ran.append("curve")
    view._align_cake_under_curve = lambda: ran.append("cake")
    view._schedule_curve_under_cake()
    view._schedule_cake_under_curve()
    view.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    deadline = time.monotonic() + .3
    while time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.01)
    assert ran == []
