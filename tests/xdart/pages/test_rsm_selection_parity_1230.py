"""FIT-ALL-SELECTION-1230, the selection half (RSM-SELECTION-PARITY-1230).

The maintainer, 2026-12-11: "also, the overlay/single mode works differently in rsm. it works as per the design in int
and stitch. for example, selecting multiple results in single mode using modifier keys should work like overlay, the
way the selected results are highlighted in overlay mode - these are different in rsm than in stitch/int." His pick on
the highlighting: "Single doesn't draw them (Recommended)". On Clear he answered "option 1 - shown stays. the same
should apply to stitch as well. pretty sure  the same applies to int". Option 1 read: "Clear drops the overlaid curves
and empties the highlight. The shown result's slices and 1-D curves stay on screen, and Fit all then covers every listed
result. A click or an arrow shows and highlights a result again." On Int: "Leave Int as it is (Recommended)".

In Single, results highlighted with Cmd- or Shift-click are drawn as Overlay draws them, by RSM-STITCH-OVERLAY-1228's
rules (``test_rsm_overlay_1228``'s stand-in results, real reader, real clicks). A plain click and the arrows replace the
highlight.
"""
from __future__ import annotations

import time
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from pyqtgraph.Qt import QtCore, QtTest

from xdart.gui.pages.operation_owner import SingleWorkerOwner
from xdart.gui.tabs.rsm import page as rsm_module
from xdart.gui.tabs.scattering.shell_values import ShellCommandKind
from tests.xdart.pages.test_fit_all_selection_1230 import _command, _stitch, _until
from tests.xdart.pages.test_rsm_overlay_1228 import (
    _assert_overlay, _click, _click_result, _drawn, _open_saved_results, _overlay_page, _visit, _wait_events,
)
from tests.xdart.pages.test_rsm_page import _close, _grid_values, _q_values, _wait, qapp  # noqa: F401

_CMD = QtCore.Qt.KeyboardModifier.ControlModifier
_SHIFT = QtCore.Qt.KeyboardModifier.ShiftModifier


def _three(qapp, tmp_path, monkeypatch):
    values = {name: _grid_values(scale) for name, scale in (("one", 1.0), ("two", 2.0), ("three", 3.0))}
    page, _paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    return page, values


def _name(path):
    return Path(path).name.split("_")[0]


def _settles(page, qapp, done, seconds=10.0):
    """``done`` holds within ``seconds`` while the page polls; False otherwise (the row then says what it saw)."""
    try:
        _wait(page, qapp, done, seconds)
    except AssertionError:
        return False
    return True


def _overlay_names(page):
    return [[name for name, _y in axis] for axis in _drawn(page)[0]]


def test_p1_p3_rsm_single_draws_cmd_clicked_results_as_overlay_and_a_plain_click_replaces_them(
        qapp, tmp_path, monkeypatch):
    page, values = _three(qapp, tmp_path, monkeypatch)
    try:
        listed = page.browser.listed_results()
        by_name = {_name(path): path for path in listed}
        assert page.view.plot_mode.currentText() == "Single"
        _visit(page, qapp, by_name["one"])
        _click(page, qapp, by_name["two"], _CMD)
        assert set(page.browser.selected_results()) == {by_name["one"], by_name["two"]}
        _assert_overlay(page, values, "two", ["one"])  # P1: the slices are the result clicked last
        _visit(page, qapp, by_name["three"])  # P3: a plain click replaces the highlight
        assert page.browser.selected_results() == (by_name["three"],)
        _assert_overlay(page, values, "three", [])
        _click(page, qapp, by_name["one"], _CMD)
        _assert_overlay(page, values, "one", ["three"])
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_Down)  # P3: an arrow replaces it too
        _wait(page, qapp, lambda: not page.active())
        current = page.browser.current_result()
        assert page.browser.selected_results() == (current,)
        _assert_overlay(page, values, _name(current), [])
    finally:
        _close(page, qapp)


def test_p2_rsm_single_draws_a_shift_clicked_range_in_list_order(qapp, tmp_path, monkeypatch):
    page, values = _three(qapp, tmp_path, monkeypatch)
    try:
        listed = page.browser.listed_results()
        _visit(page, qapp, listed[0])
        _click(page, qapp, listed[2], _SHIFT)
        assert set(page.browser.selected_results()) == set(listed)
        others = [_name(path) for path in listed[:2]]
        _assert_overlay(page, values, _name(listed[2]), others)
        assert _overlay_names(page) == [[f"{name}_rsm.nexus" for name in others]] * 3  # in the list's order
        by_name = {_name(path): path for path in listed}
        _visit(page, qapp, by_name["two"])
        _click(page, qapp, by_name["three"], _CMD)
        _click(page, qapp, by_name["one"], _CMD)  # clicked two, three, one
        in_list = [Path(path).name for path in listed if _name(path) in ("two", "three")]
        assert in_list != ["two_rsm.nexus", "three_rsm.nexus"]  # the list's order is not the click order
        _assert_overlay(page, values, "one", ["two", "three"])
        assert _overlay_names(page) == [in_list] * 3
    finally:
        _close(page, qapp)


def test_p9_rsm_single_leaves_out_a_result_in_the_other_frame_and_says_so(qapp, tmp_path, monkeypatch):
    values = {"one": _grid_values(1.0), "two": _q_values(), "three": _grid_values(3.0)}
    page, _paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        by_name = {_name(path): path for path in page.browser.listed_results()}
        _visit(page, qapp, by_name["one"])
        _click(page, qapp, by_name["two"], _CMD)
        _click(page, qapp, by_name["three"], _CMD)
        assert set(page.browser.selected_results()) == set(by_name.values())
        _assert_overlay(page, values, "three", ["one"])
        status = page.view.keyed_projection.status
        assert "two_rsm.nexus" in status and "coordinate" in status.lower(), status
    finally:
        _close(page, qapp)


def test_p10_rsm_single_reads_highlighted_results_no_longer_in_memory(qapp, tmp_path):
    reads = []

    def read(path, cancel, progress):
        reads.append(path)
        return rsm_module._read_rsm_record(path, cancel, progress)

    page, paths = _open_saved_results(qapp, tmp_path, 7, reader=SingleWorkerOwner(read))
    try:
        assert page._results[paths[0]] is None and page._results[paths[1]] is None  # five kept in memory
        shown = page.shown[0]
        before = len(reads)
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_A, _CMD)  # Select All, in Single
        assert set(page.browser.selected_results()) == set(paths)
        assert _settles(page, qapp, lambda: not page.active() and len(_drawn(page)[0][0]) == 6, 3), _overlay_names(page)
        assert reads[before:] == paths[:2]
        assert page.browser.current_result() == paths[6]
        assert page.shown[0] is shown
        assert _overlay_names(page) == [[Path(path).name for path in paths[:6]]] * 3
    finally:
        _close(page, qapp)


def test_p5_rsm_clear_empties_the_highlight_and_the_shown_result_stays(qapp, tmp_path, monkeypatch):
    page, values = _three(qapp, tmp_path, monkeypatch)
    try:
        by_name = {_name(path): path for path in page.browser.listed_results()}
        _visit(page, qapp, by_name["one"])
        _click(page, qapp, by_name["two"], _CMD)
        page.view.clear.click()  # Single
        _wait(page, qapp, lambda: not page.active())
        assert page.browser.selected_results() == () and page.browser.current_result() == by_name["two"]
        _assert_overlay(page, values, "two", [])  # its slices and its own curves stay, the overlay goes
        page._publish_results()  # a later publish leaves the row unhighlighted
        qapp.processEvents()
        assert page.browser.selected_results() == () and page.browser.current_result() == by_name["two"]
        values["four"] = _grid_values(4.0)  # and so does a new result landing
        page._add_result(str(Path(by_name["one"]).with_name("four_rsm.nexus")), "four", show=False)
        _wait(page, qapp, lambda: not page.active())
        assert len(page.browser.listed_results()) == 4
        assert page.browser.selected_results() == () and page.browser.current_result() == by_name["two"]
        _assert_overlay(page, values, "two", [])
        _visit(page, qapp, by_name["one"])  # a click shows and highlights a result again
        assert page.browser.selected_results() == (by_name["one"],)
        _assert_overlay(page, values, "one", [])
        page.view.plot_mode.setCurrentText("Overlay")
        qapp.processEvents()
        for name in ("two", "three"):
            _visit(page, qapp, by_name[name])
        _assert_overlay(page, values, "three", ["one", "two"])
        page.view.clear.click()  # Overlay
        _wait(page, qapp, lambda: not page.active())
        assert page.browser.selected_results() == () and page.browser.current_result() == by_name["three"]
        _assert_overlay(page, values, "three", [])
        _visit(page, qapp, by_name["one"])  # the next visit starts a new overlay
        assert page.browser.selected_results() == (by_name["one"],)
        _assert_overlay(page, values, "one", [])
    finally:
        _close(page, qapp)


@pytest.mark.parametrize("read_fails", (False, True), ids=("late-read", "failed-read"))
def test_p5_rsm_clear_keeps_the_shown_result_when_a_different_result_is_unread(qapp, tmp_path, read_fails):
    started, release = Event(), Event()
    revisit = None

    def read(path, cancel, progress):
        if path == revisit:
            started.set()
            assert release.wait(10)
        return rsm_module._read_rsm_record(path, cancel, progress)

    page, paths = _open_saved_results(qapp, tmp_path, 7, reader=SingleWorkerOwner(read))
    try:
        page.view.plot_mode.setCurrentText("Overlay")
        revisit, shown = paths[0], paths[-1]
        shown_values = page.shown[0]
        assert page._results[revisit] is None
        _click_result(page, revisit)
        assert started.wait(3)
        assert page.browser.current_result() == revisit and page._shown_path == shown
        if read_fails:
            Path(revisit).unlink()
            release.set()
            _wait_events(page, qapp, lambda: not page.active())
        page.view.clear.click()
        release.set()
        _wait_events(page, qapp, lambda: not page.active())
        page._publish_results()
        assert (page.browser.current_result(), page.browser.selected_results(), page._shown_path) == (shown, (), shown)
        assert page.shown[0] is shown_values
        assert _drawn(page)[0] == [[], [], []]
    finally:
        release.set()
        _close(page, qapp)


def test_g3_rsm_an_arrow_in_single_shows_and_highlights_the_next_result(qapp, tmp_path, monkeypatch):
    page, values = _three(qapp, tmp_path, monkeypatch)
    try:
        listed = page.browser.listed_results()
        _visit(page, qapp, listed[0])
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_Down)
        assert _settles(page, qapp, lambda: not page.active() and page.browser.current_result() == listed[1])
        assert page.browser.selected_results() == (listed[1],)
        _assert_overlay(page, values, _name(listed[1]), [])
    finally:
        _close(page, qapp)


def test_g4_rsm_an_overlay_visit_with_nothing_highlighted_starts_a_new_overlay(qapp, tmp_path, monkeypatch):
    page, values = _three(qapp, tmp_path, monkeypatch)
    try:
        by_name = {_name(path): path for path in page.browser.listed_results()}
        _visit(page, qapp, by_name["one"])
        _click(page, qapp, by_name["one"], _CMD)  # the only highlighted row toggled off; it stays shown
        assert page.browser.selected_results() == () and page.browser.current_result() == by_name["one"]
        page.view.plot_mode.setCurrentText("Overlay")
        _wait(page, qapp, lambda: not page.active())
        _visit(page, qapp, by_name["two"])
        assert page.browser.selected_results() == (by_name["two"],)
        _assert_overlay(page, values, "two", [])
        _visit(page, qapp, by_name["three"])
        _assert_overlay(page, values, "three", ["two"])
    finally:
        _close(page, qapp)


# ---- Stitch: Clear keeps the shown result (his "the same should apply to stitch as well") ---------------------------

def _curves(page):
    return sorted(item.name() for item in page.curve.listDataItems())


def _map_path(page):
    heavy = getattr(getattr(page._last_map_state, "heavy", None), "frame", None)
    return next((path for path, key in page._result_keys.items() if key is heavy), None)


def test_p6_stitch_clear_empties_the_highlight_and_the_shown_result_stays(qapp, tmp_path, monkeypatch):
    from tests.xdart.pages.test_stitch_page import _wait as _stitch_wait
    with _stitch(qapp, tmp_path, monkeypatch) as (page, paths):
        _click_stitch(page, paths[0])
        _click_stitch(page, paths[2], _CMD)
        _stitch_wait(page, qapp)
        assert _curves(page) == sorted(Path(path).name for path in (paths[0], paths[2]))
        _command(page, qapp, ShellCommandKind.CLEAR_1D)
        assert page.browser.selected_results() == () and page.browser.current_result() == paths[2]
        assert _map_path(page) == paths[2] and _curves(page) == [Path(paths[2]).name]
        assert page._fit_reason("peak") == "" and page.tools.page_tool("peak_fit").isEnabled()
        page.tools.page_tool("peak_fit").click()  # the Peak window opens on the shown result's curve
        _stitch_wait(page, qapp)
        host = page._fit_hosts["peak"]
        assert sorted(Path(target.label).name for target in host.batch()) == sorted(Path(p).name for p in paths)
        page._publish_results(page.browser.current_result())  # a later publish leaves the row unhighlighted
        _stitch_wait(page, qapp)
        assert page.browser.selected_results() == () and page.browser.current_result() == paths[2]
        page.browser.filename_filter.setText(_name(paths[2]))  # and so does a filter that rebuilds the list
        _stitch_wait(page, qapp)
        assert page.browser.selected_results() == () and page.browser.current_result() == paths[2]
        page.browser.filename_filter.setText("")
        _stitch_wait(page, qapp)
        _command(page, qapp, ShellCommandKind.SET_PLOT_MODE, "Overlay")
        for path in (paths[0], paths[1]):
            _click_stitch(page, path)
        _stitch_wait(page, qapp)
        assert set(page.browser.selected_results()) == {paths[0], paths[1]}
        _command(page, qapp, ShellCommandKind.CLEAR_1D)
        assert page.browser.selected_results() == () and page.browser.current_result() == paths[1]
        assert _map_path(page) == paths[1] and _curves(page) == [Path(paths[1]).name]


def test_p6_stitch_clear_keeps_the_input_in_open_fit_windows(qapp, tmp_path, monkeypatch):
    from tests.xdart.pages.test_fit_all_selection_1230 import _open_stitch_tool
    from tests.xdart.pages.test_stitch_page import _wait as _stitch_wait

    with _stitch(qapp, tmp_path, monkeypatch) as (page, paths):
        _click_stitch(page, paths[0])
        _click_stitch(page, paths[2], _CMD)
        _stitch_wait(page, qapp)
        tools = {kind: _open_stitch_tool(page, qapp, tool) for kind, tool in
                 (("peak", "peak_fit"), ("phase", "phase_analysis"))}
        assert _until(qapp, lambda: all(not host.computing and host.snapshot is not None for host in tools.values()))
        assert all(host.snapshot.key.path == paths[2] for host in tools.values())
        _command(page, qapp, ShellCommandKind.CLEAR_1D)
        assert _until(qapp, lambda: all(not host.computing and host.snapshot is not None for host in tools.values()), 3)
        for kind, host in tools.items():
            current = page._fit_current(kind).load()
            assert host.snapshot.key.path == current.key.path == paths[2]
            np.testing.assert_array_equal(host.snapshot.values, current.values)


def test_p7_stitch_draws_the_shown_results_curve_when_nothing_is_highlighted(qapp, tmp_path, monkeypatch):
    from tests.xdart.pages.test_stitch_page import _wait as _stitch_wait
    with _stitch(qapp, tmp_path, monkeypatch) as (page, paths):
        _click_stitch(page, paths[0])
        _click_stitch(page, paths[0], _CMD)  # the only highlighted row toggled off; it stays current
        _stitch_wait(page, qapp)
        assert page.browser.selected_results() == () and page.browser.current_result() == paths[0]
        assert _map_path(page) == paths[0] and _curves(page) == [Path(paths[0]).name]
        assert page._fit_reason("peak") == ""


def test_g4_stitch_an_overlay_click_with_nothing_highlighted_starts_a_new_overlay(qapp, tmp_path, monkeypatch):
    from tests.xdart.pages.test_stitch_page import _wait as _stitch_wait
    with _stitch(qapp, tmp_path, monkeypatch) as (page, paths):
        _click_stitch(page, paths[0])
        _click_stitch(page, paths[0], _CMD)  # the only highlighted row toggled off; it stays current
        _stitch_wait(page, qapp)
        assert page.browser.selected_results() == () and page.browser.current_result() == paths[0]
        _command(page, qapp, ShellCommandKind.SET_PLOT_MODE, "Overlay")
        for path in (paths[1], paths[2]):
            _click_stitch(page, path)
        _stitch_wait(page, qapp)
        assert set(page.browser.selected_results()) == {paths[1], paths[2]}
        assert page.browser.current_result() == paths[2]
        assert _curves(page) == sorted(Path(path).name for path in paths[1:])


def _click_stitch(page, path, modifier=QtCore.Qt.KeyboardModifier.NoModifier):
    from tests.xdart.pages.test_fit_all_selection_1230 import _click as click_row
    click_row(page, path, modifier)


# ---- Int: Clear unchanged (his "Leave Int as it is") ----------------------------------------------------------------

def test_p8_ints_clear_keeps_its_current_frame_highlighted_and_drawn(qapp, tmp_path, monkeypatch):
    from tests.core.reintegrate_support import _seed_existing
    from tests.xdart.scattering.test_e4_accumulation_selection_parity import _click_frame
    from tests.xdart.scattering.test_p3_experiment_operation_composition import _close as _close_int
    from tests.xdart.scattering.test_p34_reintegrate_operation import _loaded_page, _wait as _int_wait
    seeded = _seed_existing(tmp_path, labels=(2, 5, 9, 12))
    page, _store, _seeded, _context = _loaded_page(tmp_path, monkeypatch, qapp, seed=seeded)
    controller, shell = page._context_controller, page._shell
    try:
        page.resize(1200, 800)
        page.show()
        page._set_browser_directory(str(seeded.target.parent), explicit=True)
        page._refresh_shell()
        _int_wait(lambda: True if shell.browser.frame_model.rowCount() == 4 else None)

        def until(done, seconds=20.0):
            deadline = time.monotonic() + seconds
            while not done() and time.monotonic() < deadline:
                page._drain_executor()
                qapp.processEvents()
                time.sleep(0.005)
            return done()

        def state():
            current = controller.navigation.current
            return (sorted(index.row() for index in shell.browser.frames.selectionModel().selectedRows()),
                    None if current is None else current.local_frame_label,
                    [frame.local_frame_label for frame in controller.navigation.selected],
                    len(shell.scientific.curve.listDataItems()))
        _click_frame(qapp, shell, 0)
        _click_frame(qapp, shell, 2, modifiers=_CMD)
        assert until(lambda: state() == ([0, 2], 9, [2, 9], 2)), state()
        shell.scientific.clear.click()
        assert until(lambda: state() == ([2], 9, [9], 1)), state()  # the current frame stays, with its curve
    finally:
        _close_int(page, qapp)
