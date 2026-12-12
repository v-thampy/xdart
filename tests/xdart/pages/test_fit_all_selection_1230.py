"""FIT-ALL-SELECTION-1230, Fit all's half (FIT-ALL-ONE-SELECTED-1230).

The maintainer, 2026-12-11: "it will be good to figure out a way around this catch. perhaps the fit all should ignore
the highlighted/selected result if there is only one selected." His pick, "Your rule + count (Recommended)": "One
highlighted result counts as none, so Fit all fits every listed result; two or more fits just those. The button says
what it will fit, e.g. Fit all (12) or Fit 3 selected. Covers Stitch's Peak Fit and Phase Analysis, the RSM lineout and
both RSM region windows; Int's Fit all (a scan's frames) is unchanged. In Stitch with a slice or background on, results
not in the overlay are skipped with a reason." His export pick, "Follow the new rule (Recommended)": "The notebook
lists what the Fit all button will fit, so one highlighted result gives every listed result."

Synthetic results only: Stitch's three come from a 2D run of the native form, RSM's three are stand-in volumes. The
rows click the Results list and the windows' own buttons, as a user does.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from pyqtgraph.Qt import QtCore, QtTest

from xdart.gui.pages.services import empty_host_services
from xdart.gui.tabs.scattering.shell_values import ShellCommand, ShellCommandKind
from tests.xdart.pages.test_stitch_page import _Status, _dispose, _wait, qapp  # noqa: F401
from tests.xdart.tools.test_stitch_native_values import _native_form

_PLAIN = QtCore.Qt.KeyboardModifier.NoModifier
_CMD = QtCore.Qt.KeyboardModifier.ControlModifier
_NONE = "one highlighted result counts as none"


def _click(page, path, modifier=_PLAIN):
    scans = page.browser.scans
    item = next(scans.item(row) for row in range(scans.count())
                if scans.item(row).data(QtCore.Qt.ItemDataRole.UserRole) == path)
    QtTest.QTest.mouseClick(scans.viewport(), QtCore.Qt.MouseButton.LeftButton, modifier,
                            scans.visualItemRect(item).center())


def _until(qapp, predicate, seconds=20.0):
    deadline = time.monotonic() + seconds
    while not predicate() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.005)
    return predicate()


def _names(paths):
    return [Path(path).name for path in paths]


def _labels(targets):
    return [Path(target.label).name for target in targets]


def _recipe(path):
    import nbformat
    namespace = {}
    exec(nbformat.reads(Path(path).read_text("utf-8"), as_version=4).cells[1].source, namespace)
    return namespace["recipe"]


# ---- Stitch: three results from one 2D run --------------------------------------------------------------------------

@contextmanager
def _stitch(qapp, tmp_path, monkeypatch):
    from xdart.gui.tabs.stitch import page as module
    from xdart.gui.tabs.stitch.page import StitchPage
    monkeypatch.setattr(module, "_RECENT_BYTES", 0)
    page = StitchPage(empty_host_services(_Status()))
    page.resize(1400, 900)
    page.show()
    try:
        page.load_form(replace(_native_form(tmp_path, "multigeometry"), mode="2d", npt_rad_2d=48, npt_azim_2d=32))
        _wait(page, qapp)
        page.run_bar.startButton.click()
        _wait(page, qapp, catalog=True)
        paths = page.browser.listed_results()
        assert len(paths) == 3
        yield page, paths
    finally:
        for host in page._fit_hosts.values():
            host.dialog.close()
        _dispose(page, qapp)


def _command(page, qapp, kind, value=None):
    page._view_command(ShellCommand(kind, value))
    _wait(page, qapp)


def _open_stitch_tool(page, qapp, tool):
    """A Stitch tool window, opened from the page's own tool button on the result shown."""
    page.tools.page_tool(tool).click()
    _wait(page, qapp)
    return page._fit_hosts["peak" if tool == "peak_fit" else "phase"]


def test_f1_f3_stitch_fit_all_counts_one_highlighted_result_as_none(qapp, tmp_path, monkeypatch):
    with _stitch(qapp, tmp_path, monkeypatch) as (page, paths):
        _click(page, paths[0])
        _wait(page, qapp)
        hosts = {tool: _open_stitch_tool(page, qapp, tool) for tool in ("peak_fit", "phase_analysis")}

        def scope():  # every window's targets and words, read before any assertion
            return {tool: (_labels(host.batch()), host.dialog.batch_btn.text()) for tool, host in hosts.items()}
        assert page.browser.selected_results() == (paths[0],)
        every = {tool: (_names(paths), "Fit all (3)") for tool in hosts}
        assert _until(qapp, lambda: scope() == every), scope()  # F1: one counts as none
        for host in hosts.values():
            tip = host.dialog.batch_btn.toolTip()
            assert "(3)" in tip and "Stitch" in tip and _NONE in tip.lower(), tip
        _click(page, paths[2], _CMD)
        _wait(page, qapp)
        selected = page.browser.selected_results()
        assert set(selected) == {paths[0], paths[2]}
        # F2: two or more, just those, in the selection's own order
        two = {tool: (_names(selected), "Fit 2 selected") for tool in hosts}
        assert _until(qapp, lambda: scope() == two), scope()
        for host in hosts.values():
            assert "2 results highlighted" in host.dialog.batch_btn.toolTip()
        _command(page, qapp, ShellCommandKind.CLEAR_1D)  # Int's Clear button's command
        assert page.browser.selected_results() == ()
        assert _until(qapp, lambda: scope() == every), scope()  # F3: none highlighted


@pytest.mark.parametrize("tool", ("peak_fit", "phase_analysis"))
def test_f4_stitch_an_overlay_of_one_counts_as_none(qapp, tmp_path, monkeypatch, tool):
    with _stitch(qapp, tmp_path, monkeypatch) as (page, paths):
        _click(page, paths[1])
        _wait(page, qapp)
        _command(page, qapp, ShellCommandKind.SET_PLOT_MODE, "Overlay")
        assert page.browser.selected_results() == (paths[1],)
        host = _open_stitch_tool(page, qapp, tool)
        assert _labels(host.batch()) == _names(paths)
        assert _until(qapp, lambda: host.dialog.batch_btn.text() == "Fit all (3)"), host.dialog.batch_btn.text()


def _set_stitch_slice(page, qapp, path):
    chi = page._payloads[path].axis("chi")
    for kind, value in ((ShellCommandKind.SET_SLICE_CENTER, float(chi[len(chi) // 2])),
                        (ShellCommandKind.SET_SLICE_WIDTH, 20.0), (ShellCommandKind.SET_SLICE_ENABLED, True)):
        _command(page, qapp, kind, value)


@pytest.mark.parametrize("presentation", ("slice", "background"))
def test_f6_stitch_skips_results_outside_the_overlay_by_name_and_the_run_goes_on(
        qapp, tmp_path, monkeypatch, presentation):
    with _stitch(qapp, tmp_path, monkeypatch) as (page, paths):
        first, displayed, last = paths
        _click(page, last)
        _wait(page, qapp)
        if presentation == "background":
            page.scientific.background.click()
            assert page._background.phase == "ACTIVE"
        _click(page, displayed)
        _wait(page, qapp)
        if presentation == "slice":
            _set_stitch_slice(page, qapp, displayed)
        _command(page, qapp, ShellCommandKind.SET_PLOT_MODE, "Overlay")
        host = _open_stitch_tool(page, qapp, "peak_fit")
        assert page.browser.selected_results() == (displayed,)
        assert _until(qapp, lambda: not host.computing)  # a click during the window's own fit cancels that fit
        host.dialog.batch_btn.click()
        assert _until(qapp, lambda: not host.computing and host.dialog.batch_btn.text() != "Stop", 60.0)
        status = host.dialog.status.text()
        assert status.startswith("Done: 1 of 3"), status
        assert all(name in status for name in _names((first, last))), status
        assert "FIT_BATCH_SELECTION_UNAVAILABLE" in status, status
        assert [Path(label).name for label in host.dialog.trend.table()[0]] == _names((displayed,))
        assert _until(qapp, lambda: host.dialog.batch_btn.text() == "Fit all (3)"), host.dialog.batch_btn.text()


def test_f8_stitch_slice_notebook_includes_the_whole_fit_all_inventory(qapp, tmp_path, monkeypatch):
    from xrd_tools.notebooks import run_recipe_batch

    with _stitch(qapp, tmp_path, monkeypatch) as (page, paths):
        _click(page, paths[1])
        _wait(page, qapp)
        _set_stitch_slice(page, qapp, paths[1])
        _command(page, qapp, ShellCommandKind.SET_PLOT_MODE, "Overlay")
        host = _open_stitch_tool(page, qapp, "peak_fit")
        assert _until(qapp, lambda: not host.computing)
        destination = tmp_path / "slice.ipynb"
        host.export_to(destination)
        recipe = _recipe(destination)
        assert Path(recipe.input.label).name == Path(paths[1]).name
        assert _names(item.label for item in recipe.batch) == _names(paths)
        outcomes = run_recipe_batch(recipe, bundle_root=tmp_path)
        assert _names(outcome.label for outcome in outcomes) == _names(paths)
        assert [outcome.ok for outcome in outcomes] == [False, True, False]
        assert all("FIT_BATCH_SELECTION_UNAVAILABLE" in outcome.message for outcome in (outcomes[0], outcomes[2]))


def test_f8_stitch_a_held_fit_alls_notebook_records_its_skips(qapp, tmp_path, monkeypatch):
    """His pick after review event 1, "Record the skips (Recommended)": "The notebook lists all three in order, each
    skipped result written with its name and reason. Its batch replay fits the one and reports the two as skipped
    ("1 of 3"), as the window does." Here for the notebook of a Fit all already run, whose rows it keeps."""
    from xrd_tools.notebooks import run_recipe_batch

    with _stitch(qapp, tmp_path, monkeypatch) as (page, paths):
        _click(page, paths[1])
        _wait(page, qapp)
        _set_stitch_slice(page, qapp, paths[1])
        _command(page, qapp, ShellCommandKind.SET_PLOT_MODE, "Overlay")
        host = _open_stitch_tool(page, qapp, "peak_fit")
        assert _until(qapp, lambda: not host.computing)  # a click during the window's own fit cancels that fit
        host.dialog.batch_btn.click()
        assert _until(qapp, lambda: not host.computing and host.dialog.batch_btn.text() != "Stop", 60.0)
        assert host.held_receipt is not None, host.dialog.status.text()
        destination = tmp_path / "held.ipynb"
        host.export_to(destination)
        recipe = _recipe(destination)
        assert _names(item.label for item in recipe.batch) == _names(paths), recipe.batch
        outcomes = run_recipe_batch(recipe, bundle_root=tmp_path)
        assert [outcome.ok for outcome in outcomes] == [False, True, False]
        assert all("FIT_BATCH_SELECTION_UNAVAILABLE" in outcome.message for outcome in (outcomes[0], outcomes[2]))


def test_f7_f8_stitch_typed_values_and_the_export_follow_the_rule(qapp, tmp_path, monkeypatch):
    with _stitch(qapp, tmp_path, monkeypatch) as (page, paths):
        _click(page, paths[0])
        _wait(page, qapp)
        host = _open_stitch_tool(page, qapp, "peak_fit")
        destination = tmp_path / "single.ipynb"
        assert _until(qapp, lambda: not host.computing)
        host.export_to(destination)  # F8: the single fit's notebook lists what Fit all will fit
        recipe = _recipe(destination)
        assert recipe.tool == "peak" and Path(paths[0]).name in recipe.input.label, recipe.input  # the single fit's
        exported = sorted(Path(item.label).name for item in recipe.batch)
        host.edit_typed_values()  # F7: one value per listed result
        rows = sorted(host.typed_rows)
        host.typed_editor.close()
        host.column_row.editor.setCurrentText("Typed values")
        host.set_typed_values("Temperature (K)", {Path(paths[0]).name: 108.0})
        assert _until(qapp, lambda: not host.computing)  # a click during the window's own fit cancels that fit
        before = host.outcomes
        host.dialog.batch_btn.click()
        _wait(page, qapp)
        assert _until(qapp, lambda: not host.computing)
        status = host.dialog.status.text()
        refused = ("TYPED_VALUES_MISSING" in status and all(name in status for name in _names(paths[1:]))
                   and host.outcomes == before)  # refused before it started, naming the two without a value
        assert (exported, rows, refused) == (sorted(_names(paths)), sorted(_names(paths)), True), status


def test_f11_stitch_tool_tips_say_the_rule(qapp, tmp_path, monkeypatch):
    with _stitch(qapp, tmp_path, monkeypatch) as (page, paths):
        _click(page, paths[0])
        _wait(page, qapp)
        for tool in ("peak_fit", "phase_analysis"):
            assert _NONE in page.tools.page_tool(tool).toolTip().lower(), tool


# ---- RSM: three recorded results and the lineout and region windows -------------------------------------------------

@contextmanager
def _rsm(qapp, tmp_path):
    from xdart.gui.tabs.rsm.page import RSMPage
    from tests.xdart.pages.test_rsm_fit_host import catalog, dispose
    from tests.xdart.pages.test_rsm_page import _Status as _RSMStatus
    from tests.xdart.scattering.test_rsm_fit_windows import payload
    page = RSMPage(empty_host_services(_RSMStatus()))
    page.resize(1400, 900)
    page.show()
    try:
        page._rows["project_root"].editor.setText(str(tmp_path))
        for index, name in enumerate(("one", "two", "three")):
            result = payload(tmp_path, name=f"{name}_rsm.nexus")
            page._add_result(result.inspection.path, result, show=index == 2)
        catalog(page, qapp)
        yield page, page.browser.listed_results()
    finally:
        for window in list(page._tool_windows.values()):
            window.close()
        dispose(page, qapp)


def _rsm_settle(page, qapp):
    from tests.xdart.pages.test_rsm_page import _wait as _rsm_wait
    _rsm_wait(page, qapp, lambda: not page.active())


def _rsm_windows(page, qapp, names=("lineout", "fit2d", "fit3d")):
    windows = {}
    for name in names:
        page.tools.page_tool(name).click()
        _rsm_settle(page, qapp)
        windows[name] = page._tool_windows[name]
    return windows


def _rsm_button(name, window):
    return window.fit_dialog.batch_btn if name == "lineout" else window.batch_btn


def _rsm_batch(name, window):
    return window.host.batch() if name == "lineout" else window.batch()


def test_f1_f4_rsm_fit_all_counts_one_highlighted_result_as_none(qapp, tmp_path):
    with _rsm(qapp, tmp_path) as (page, paths):
        _click(page, paths[0])
        _rsm_settle(page, qapp)
        windows = _rsm_windows(page, qapp)

        def scope():  # every window's targets and words, read before any assertion
            return {name: (_labels(_rsm_batch(name, window)), _rsm_button(name, window).text())
                    for name, window in windows.items()}
        assert page.browser.selected_results() == (paths[0],)
        every = {name: (_names(paths), "Fit all (3)") for name in windows}
        assert _until(qapp, lambda: scope() == every), scope()  # F1
        for name, window in windows.items():
            tip = _rsm_button(name, window).toolTip()
            assert "(3)" in tip and "RSM" in tip and _NONE in tip.lower(), (name, tip)
        _click(page, paths[1], _CMD)
        _rsm_settle(page, qapp)
        selected = page.browser.selected_results()
        assert set(selected) == {paths[0], paths[1]}
        two = {name: (_names(selected), "Fit 2 selected") for name in windows}
        assert _until(qapp, lambda: scope() == two), scope()  # F2
        page.view.clear.click()  # Int's Clear
        _rsm_settle(page, qapp)
        assert page.browser.selected_results() == ()
        assert _until(qapp, lambda: scope() == every), scope()  # F3
        _click(page, paths[2])
        _rsm_settle(page, qapp)
        page.view.plot_mode.setCurrentText("Overlay")  # Int's combo, as a user picks it: an overlay of one
        _rsm_settle(page, qapp)
        assert page.browser.selected_results() == (paths[2],)
        assert _until(qapp, lambda: scope() == every), scope()  # F4


def test_f5_the_words_follow_the_highlight_the_list_and_a_run(qapp, tmp_path):
    from tests.xdart.pages.test_rsm_fit_host import catalog
    from tests.xdart.scattering.test_rsm_fit_windows import payload
    with _rsm(qapp, tmp_path) as (page, paths):
        _click(page, paths[0])
        _rsm_settle(page, qapp)
        windows = _rsm_windows(page, qapp, ("lineout", "fit2d"))

        def words():
            return {name: _rsm_button(name, window).text() for name, window in windows.items()}
        assert words() == {"lineout": "Fit all (3)", "fit2d": "Fit all (3)"}
        _click(page, paths[1], _CMD)
        assert _until(qapp, lambda: words() == {"lineout": "Fit 2 selected", "fit2d": "Fit 2 selected"}), words()
        _click(page, paths[1], _CMD)
        assert _until(qapp, lambda: words() == {"lineout": "Fit all (3)", "fit2d": "Fit all (3)"}), words()
        result = payload(tmp_path, name="four_rsm.nexus")
        page._add_result(result.inspection.path, result, show=False)
        catalog(page, qapp)
        assert len(page.browser.listed_results()) == 4
        assert _until(qapp, lambda: words() == {"lineout": "Fit all (4)", "fit2d": "Fit all (4)"}), words()
        page.browser.filename_filter.setText("one")
        listed = len(page.browser.listed_results())
        assert listed < 4
        assert _until(qapp, lambda: set(words().values()) == {f"Fit all ({listed})"}), words()
        page.browser.filename_filter.setText("")
        assert _until(qapp, lambda: set(words().values()) == {"Fit all (4)"}), words()
        lineout = windows["lineout"]
        lineout.fit_dialog.auto_check.setChecked(False)
        lineout.fit_dialog.model_combo.setCurrentIndex(0)
        assert _until(qapp, lambda: not lineout.host.computing)  # a click during its own fit cancels that fit
        lineout.fit_dialog.batch_btn.click()
        assert lineout.fit_dialog.batch_btn.text() == "Stop"
        assert _until(qapp, lambda: not lineout.host.computing and lineout.fit_dialog.batch_btn.text() != "Stop",
                      60.0)
        assert lineout.fit_dialog.batch_btn.text() == "Fit all (4)"
        region = windows["fit2d"]
        region.set_batch_running(True)  # what the host calls as a run starts, then ends
        assert region.batch_btn.text() == "Stop"
        region.set_batch_running(False)
        assert _until(qapp, lambda: region.batch_btn.text() == "Fit all (4)"), region.batch_btn.text()


def test_f5_a_region_window_with_no_page_waits_and_says_why(qapp):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    window = RegionFitWindow(ndim=2)
    try:
        assert window.batch_btn.text() == "Fit all"
        assert "RSM page" in window.batch_btn.toolTip() and _NONE in window.batch_btn.toolTip().lower()
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_f5_the_words_follow_highlight_when_the_targets_are_identical(qapp, tmp_path):
    with _rsm(qapp, tmp_path) as (page, paths):
        _click(page, paths[0])
        _rsm_settle(page, qapp)
        page.browser.filename_filter.setText(Path(paths[1]).stem)
        _rsm_settle(page, qapp)
        listed = page.browser.listed_results()
        assert set(listed) == {paths[0], paths[1]}
        window = _rsm_windows(page, qapp, ("lineout",))["lineout"]
        button = window.fit_dialog.batch_btn
        all_words = button.text()
        _click(page, paths[1], _CMD)
        _rsm_settle(page, qapp)
        assert set(page.browser.selected_results()) == set(listed)
        assert (all_words, button.text()) == ("Fit all (2)", "Fit 2 selected")


def test_f7_f8_rsm_typed_values_and_the_export_follow_the_rule(qapp, tmp_path):
    with _rsm(qapp, tmp_path) as (page, paths):
        _click(page, paths[0])
        _rsm_settle(page, qapp)
        window = _rsm_windows(page, qapp, ("lineout",))["lineout"]
        host = window.host
        window.fit_dialog.auto_check.setChecked(False)
        window.fit_dialog.model_combo.setCurrentIndex(0)
        model = dict(window.fit_dialog.export_actions.settings())["model"]
        assert _until(qapp, lambda: not host.computing)
        destination = tmp_path / "single.ipynb"
        host.export_to(destination)  # F8: the single fit as today, and the Fit all it would run
        recipe = _recipe(destination)
        assert dict(recipe.settings)["model"] == model
        exported = sorted(Path(item.label).name for item in recipe.batch)
        host.edit_typed_values()  # F7
        rows = sorted(host.typed_rows)
        host.typed_editor.close()
        host.column_row.editor.setCurrentText("Typed values")
        host.set_typed_values("Temperature (K)", {paths[0]: 108.0})
        assert _until(qapp, lambda: not host.computing)  # a click during the window's own fit cancels that fit
        before = host.outcomes
        window.fit_dialog.batch_btn.click()
        _rsm_settle(page, qapp)
        assert _until(qapp, lambda: not host.computing)
        status = window.fit_dialog.status.text()
        refused = ("TYPED_VALUES_MISSING" in status and all(name in status for name in _names(paths[1:]))
                   and host.outcomes == before)
        assert (exported, rows, refused) == (sorted(_names(paths)), sorted(paths), True), status


def test_f8_rsm_region_export_uses_the_fitted_box_and_live_batch_scope(qapp, tmp_path):
    from tests.xdart.scattering.test_ranges_from_view_1229 import _type_bounds
    from tests.xdart.scattering.test_rsm_fit_windows import settle

    with _rsm(qapp, tmp_path) as (page, paths):
        _click(page, paths[0])
        _rsm_settle(page, qapp)
        window = _rsm_windows(page, qapp, ("fit2d",))["fit2d"]
        settle(qapp, window)
        window.fit_btn.click()
        settle(qapp, window)
        snapshot = window.host.shown_snapshot
        assert window.outcome is not None and snapshot is not None, window.status.text()
        lower, upper = dict(dict(snapshot.key.selection)["bounds"])["h"]
        _type_bounds(window.range_rows["h"], (lower, lower + 0.75 * (upper - lower)))
        settle(qapp, window)
        assert window.selection() != snapshot.key.selection and window.host.shown_snapshot is snapshot
        destination = tmp_path / "region.ipynb"
        window.export_to(destination)
        settle(qapp, window)
        recipe = _recipe(destination)
        assert recipe.input.selection == snapshot.key.selection
        assert dict(recipe.settings)["seeds"] == dict(snapshot.key.settings)["seeds"]
        assert all(item.selection == snapshot.key.selection for item in recipe.batch)
        assert _names(item.label for item in recipe.batch) == _names(paths)


# ---- Guards: steps the rows above reach only on the new code, which pass on the parent -------------------------------

def test_g1_rsm_the_filename_filter_narrows_the_listed_results(qapp, tmp_path):
    with _rsm(qapp, tmp_path) as (page, _paths):
        assert not page.browser.filename_filter.isHidden()
        assert _names([page.browser.current_result()]) == ["three_rsm.nexus"]  # the result shown
        page.browser.filename_filter.setText("one")
        expected = ["one_rsm.nexus", "three_rsm.nexus"]  # the match, and the shown result, which stays listed
        assert _until(qapp, lambda: _names(page.browser.listed_results()) == expected), page.browser.listed_results()
        page.browser.filename_filter.setText("")
        assert _until(qapp, lambda: len(page.browser.listed_results()) == 3)


def test_g2_rsm_typed_values_missing_names_the_results_without_a_value(qapp, tmp_path):
    with _rsm(qapp, tmp_path) as (page, paths):
        _click(page, paths[0])
        _rsm_settle(page, qapp)
        window = _rsm_windows(page, qapp, ("lineout",))["lineout"]
        _click(page, paths[1], _CMD)
        _rsm_settle(page, qapp)
        host = window.host
        window.fit_dialog.auto_check.setChecked(False)
        window.fit_dialog.model_combo.setCurrentIndex(0)
        host.column_row.editor.setCurrentText("Typed values")
        host.set_typed_values("Temperature (K)", {paths[0]: 108.0})
        assert _until(qapp, lambda: not host.computing)
        before = host.outcomes
        window.fit_dialog.batch_btn.click()
        _rsm_settle(page, qapp)
        status = window.fit_dialog.status.text()
        assert "TYPED_VALUES_MISSING" in status and Path(paths[1]).name in status, status
        assert Path(paths[2]).name not in status and host.outcomes == before and not host.computing


def test_g2_stitch_typed_values_missing_names_the_results_without_a_value(qapp, tmp_path, monkeypatch):
    with _stitch(qapp, tmp_path, monkeypatch) as (page, paths):
        _click(page, paths[0])
        _wait(page, qapp)
        host = _open_stitch_tool(page, qapp, "peak_fit")
        _click(page, paths[2], _CMD)
        _wait(page, qapp)
        host.column_row.editor.setCurrentText("Typed values")
        host.set_typed_values("Temperature (K)", {Path(paths[0]).name: 108.0})
        assert _until(qapp, lambda: not host.computing)
        before = host.outcomes
        host.dialog.batch_btn.click()
        _wait(page, qapp)
        assert _until(qapp, lambda: not host.computing)
        status = host.dialog.status.text()
        assert "TYPED_VALUES_MISSING" in status and Path(paths[2]).name in status, status
        assert Path(paths[1]).name not in status and host.outcomes == before


# ---- Int: unchanged -------------------------------------------------------------------------------------------------

def test_f9_ints_fit_windows_keep_their_words_and_fit_the_scans_frames(qapp, tmp_path, monkeypatch):
    """Int's Peak and Phase windows read "Fit all" with Int's own tip, and Fit all takes every frame of the scan
    shown, with one frame highlighted or two (the rule of results pages does not reach Int)."""
    from tests.core.reintegrate_support import _seed_existing
    from tests.xdart.scattering.test_e4_accumulation_selection_parity import _click_frame
    from tests.xdart.scattering.test_p3_experiment_operation_composition import _close as _close_int
    from tests.xdart.scattering.test_p34_reintegrate_operation import _loaded_page, _wait as _int_wait
    seeded = _seed_existing(tmp_path, labels=(2, 5, 9, 12))
    page, _store, _seeded, _context = _loaded_page(tmp_path, monkeypatch, qapp, seed=seeded)
    controller, shell = page._context_controller, page._shell

    def until(done, seconds=20.0):
        deadline = time.monotonic() + seconds
        while not done() and time.monotonic() < deadline:
            page._drain_executor()
            qapp.processEvents()
            time.sleep(0.005)
        return done()

    def tip(kind):
        dialog = page._fit_dialog(kind)
        return "" if dialog is None else dialog.batch_btn.toolTip()
    try:
        page.resize(1200, 800)
        page.show()
        page._set_browser_directory(str(seeded.target.parent), explicit=True)
        page._refresh_shell()
        _int_wait(lambda: True if shell.browser.frame_model.rowCount() == 4 else None)
        _click_frame(qapp, shell, 0)
        assert until(lambda: [frame.local_frame_label for frame in controller.navigation.selected] == [2])
        assert until(lambda: page._fit_batch_source("peak")[0] is not None)  # Int shows the frame's NeXus curve
        for kind in ("peak", "phase"):
            page._open_analysis_mount(kind)
            assert until(lambda: tip(kind).startswith("Fit every frame of")), tip(kind)
        for highlighted in (1, 2):
            if highlighted == 2:
                _click_frame(qapp, shell, 2, modifiers=_CMD)
                assert until(lambda: len(controller.navigation.selected) == 2)
            for kind in ("peak", "phase"):
                button = page._fit_dialog(kind).batch_btn
                assert until(lambda: tip(kind).startswith("Fit every frame of")), (kind, highlighted, tip(kind))
                assert button.text() == "Fit all", (kind, button.text())
                assert "highlighted" not in tip(kind).lower() and _NONE not in tip(kind).lower(), (kind, tip(kind))
                frames = [target.label.rsplit(" ", 1)[-1] for target in page._fit_batch_targets(kind)]
                assert frames == ["2", "5", "9", "12"], (kind, highlighted, frames)
    finally:
        for kind in ("peak", "phase"):
            dialog = page._fit_dialog(kind)
            if dialog is not None:
                dialog.close()
        _close_int(page, qapp)


def test_f9_f10_a_host_without_page_words_keeps_ints_words_and_status(qapp):
    """Int mounts the same host and dialogs without a results page: its button, its tip and its run's status keep
    their words, a refused frame included."""
    from tests.xdart.test_fit_run_controls_gui import _close, _host
    host = _host(2, fail=(0,))
    for gate in host.test_gates:
        gate.set()
    try:
        host.dialog.show()
        host.reload()
        assert _until(qapp, lambda: not host.computing)
        int_tip = "Fit every frame of scan.nexus (Int 1D) with these settings."
        host.dialog.set_batch_reason("", int_tip)
        assert host.dialog.batch_btn.text() == "Fit all" and host.dialog.batch_btn.toolTip() == int_tip
        host.dialog.batch_btn.click()
        assert _until(qapp, lambda: not host.computing and host.dialog.batch_btn.text() != "Stop", 60.0)
        assert host.dialog.status.text() == "Done: 1 of 2 frames fitted", host.dialog.status.text()
        assert host.dialog.batch_btn.text() == "Fit all" and host.dialog.batch_btn.toolTip() == int_tip
    finally:
        _close(host)


# ---- Help and notes -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("topic", ("peak-fit.batch", "phase-analysis.batch", "region-fit.batch"))
def test_f12_the_help_topics_say_the_rule(topic):
    from xrd_tools.help_topics import get_topic
    text = get_topic(topic).text
    assert _NONE in text.lower(), topic
    assert "Fit selected or all" not in text


def test_f12_the_region_help_page_says_the_rule():
    import xrd_tools
    page = (Path(xrd_tools.__file__).parent / "assets" / "help" / "region-fit.html").read_text("utf-8")
    assert _NONE in page.lower() and "Fit selected or all" not in page


def test_f12_the_release_notes_say_the_rule():
    notes = (Path(__file__).resolve().parents[3] / "RELEASE_NOTES.md").read_text("utf-8")
    assert notes.startswith("# Release notes")
    assert _NONE in notes.lower() and "Fit all (" in notes  # Fit all's rule and its words
    assert "clear empties the highlight" in notes.lower()  # Clear on RSM and Stitch
