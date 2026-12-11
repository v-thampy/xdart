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

from pathlib import Path

from pyqtgraph.Qt import QtCore, QtTest

from xdart.gui.tabs.scattering.shell_values import ShellCommandKind
from tests.xdart.pages.test_fit_all_selection_1230 import _command, _stitch, _until
from tests.xdart.pages.test_rsm_overlay_1228 import _assert_overlay, _click, _drawn, _overlay_page, _visit
from tests.xdart.pages.test_rsm_page import _close, _grid_values, _q_values, _wait, qapp  # noqa: F401

_CMD = QtCore.Qt.KeyboardModifier.ControlModifier
_SHIFT = QtCore.Qt.KeyboardModifier.ShiftModifier


def _three(qapp, tmp_path, monkeypatch):
    values = {name: _grid_values(scale) for name, scale in (("one", 1.0), ("two", 2.0), ("three", 3.0))}
    page, _paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    return page, values


def _name(path):
    return Path(path).name.split("_")[0]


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
        overlays, _own = _drawn(page)
        for axis in overlays:  # each 1-D panel overlays them in the list's order
            assert [name for name, _y in axis] == [f"{name}_rsm.nexus" for name in others]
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


def test_p7_stitch_draws_the_shown_results_curve_when_nothing_is_highlighted(qapp, tmp_path, monkeypatch):
    from tests.xdart.pages.test_stitch_page import _wait as _stitch_wait
    with _stitch(qapp, tmp_path, monkeypatch) as (page, paths):
        _click_stitch(page, paths[0])
        _click_stitch(page, paths[0], _CMD)  # the only highlighted row toggled off; it stays current
        _stitch_wait(page, qapp)
        assert page.browser.selected_results() == () and page.browser.current_result() == paths[0]
        assert _map_path(page) == paths[0] and _curves(page) == [Path(paths[0]).name]
        assert page._fit_reason("peak") == ""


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

        def settle():
            for _ in range(60):
                page._drain_executor()
                qapp.processEvents()
                QtCore.QThread.msleep(5)
        _click_frame(qapp, shell, 0)
        _click_frame(qapp, shell, 2, modifiers=_CMD)
        settle()
        assert len(shell.scientific.curve.listDataItems()) == 2
        shell.scientific.clear.click()
        settle()
        rows = sorted(index.row() for index in shell.browser.frames.selectionModel().selectedRows())
        assert rows == [2] and controller.navigation.current.local_frame_label == 9
        assert [frame.local_frame_label for frame in controller.navigation.selected] == [9]
        assert len(shell.scientific.curve.listDataItems()) == 1
    finally:
        _close_int(page, qapp)
