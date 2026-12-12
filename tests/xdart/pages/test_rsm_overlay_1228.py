"""RSM-STITCH-OVERLAY-1228, RSM's half (the maintainer, 2026-12-02: "overlay mode in RSM/stitch - like in int 2d,
overlay only overlays the 1d plots. for the 2d plots the last chosen point is shown"; his pick "Single and Overlay
(Recommended)").

RSM's six panels are Int's keyed layout. In Overlay the three slices show the result chosen last (the Results list's
current result) and each 1-D panel draws every selected result's mean projection along its axis, at the display
ranges the shown result is drawn with. Int's own plot-mode combo and Clear sit on the keyed row, only for a keyed
projection that names its modes. Results are read by the page's real single-worker reader (stand-in payloads, as
``test_rsm_page`` reads them); the user's gestures go through Int's combo, the Results list and Clear.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pyqtgraph.Qt import QtCore, QtTest

from xdart.gui.pages.operation_owner import SingleWorkerOwner
from xdart.gui.tabs.rsm import page as page_module
from xdart.gui.tabs.rsm.display import rsm_keyed_projection
from xdart.gui.tabs.scattering.scientific_view import ScientificView
from xdart.gui.tabs.scattering.shell_values import FrameNavigationProjection, ScientificProjection
from xrd_tools.session.rsm_viewer_model import RSMViewerModel
from tests.xdart.pages.test_rsm_page import (  # noqa: F401
    _Owner, _close, _grid_values, _keys, _page, _q_values, _wait, qapp,
)


def _projections(values, bounds=None):
    """``values``' three 1-D mean projections (H, K, L), as an independent viewer model draws them."""
    snapshot = RSMViewerModel().snapshot(values, coordinate_ranges=bounds)
    return [np.asarray(product.values, dtype=float) for product in snapshot.products[3:]]


def _overlay_page(qapp, tmp_path, monkeypatch, shown, failing=None, gates=None):
    """A page that has opened ``shown``'s results in order (the five most recent stay in memory); reading a name in
    ``failing`` (a set the row may fill later) fails, and one in ``gates`` (name to threading.Event) waits for it."""
    reads = []
    failing = set() if failing is None else failing
    gates = {} if gates is None else gates

    def read(path, _cancel, _progress):
        reads.append(Path(path).name)
        if Path(path).name in gates:
            assert gates[Path(path).name].wait(20)
        if Path(path).name in failing:
            raise OSError(f"{Path(path).name} is unreadable")
        return Path(path).name.split("_")[0]
    monkeypatch.setattr(page_module, "make_rsm_viewer_values", shown.__getitem__)
    page = _page(qapp, owner=_Owner(), reader=SingleWorkerOwner(read))
    page.resize(1400, 900)
    page.show()
    paths = []
    for name in shown:
        path = str(tmp_path / f"{name}_rsm.nexus")
        assert page.reopen(path)
        _wait(page, qapp, lambda: not page.active())
        paths.append(path)
    return page, paths, reads


def _wait_events(page, qapp, done, seconds=20.0):
    """Wait on the event loop alone: ``_wait`` calls ``page._poll`` itself, which would hide a stopped timer."""
    import time
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        qapp.processEvents()
        if done():
            return
        time.sleep(0.005)
    raise AssertionError(page.run_bar.readinessLabel.full_text())


def _pump(qapp, seconds=0.25):
    """Run the event loop alone for a few of the page timer's 50 ms intervals."""
    import time
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.005)


def _visit(page, qapp, path):
    """A plain click on a result in the Results list."""
    _click(page, qapp, path, QtCore.Qt.KeyboardModifier.NoModifier)


def _click(page, qapp, path, modifier):
    _click_result(page, path, modifier)
    _wait(page, qapp, lambda: not page.active())


def _click_result(page, path, modifier=QtCore.Qt.KeyboardModifier.NoModifier):
    scans = page.browser.scans
    item = next(scans.item(row) for row in range(scans.count())
                if scans.item(row).data(QtCore.Qt.ItemDataRole.UserRole) == path)
    QtTest.QTest.mouseClick(scans.viewport(), QtCore.Qt.MouseButton.LeftButton, modifier,
                            scans.visualItemRect(item).center())


def _drawn(page):
    """Each 1-D panel's curves as (name, y) pairs: the shown result's own curve, then the overlaid ones."""
    view = page.view
    panels = [view.keyed_panel(key) for key in _keys(view)[3:]]
    return [[(item.name(), np.asarray(item.yData, dtype=float)) for item in panel.overlay_curves]
            for panel in panels], [np.asarray(panel.curve.yData, dtype=float) for panel in panels]


def _assert_overlay(page, values, shown_name, overlaid_names, bounds=None):
    overlays, own = _drawn(page)
    assert page.shown[0] is values[shown_name]  # the slices are the last chosen result's
    for axis, expected in enumerate(_projections(values[shown_name], bounds)):
        np.testing.assert_allclose(own[axis], expected, equal_nan=True)
    for axis in range(3):  # the Results list's order sets the colours; compared by name here
        curves = dict(overlays[axis])
        assert len(curves) == len(overlays[axis])
        assert sorted(curves) == sorted(f"{name}_rsm.nexus" for name in overlaid_names)
        for name in overlaid_names:
            np.testing.assert_allclose(curves[f"{name}_rsm.nexus"], _projections(values[name], bounds)[axis],
                                       equal_nan=True)


def test_rsm_offers_single_and_overlay_on_the_keyed_row_with_tips(qapp, tmp_path, monkeypatch):
    values = {"one": _grid_values(1.0)}
    page, _paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        view = page.view
        combo = view.plot_mode
        assert [combo.itemText(index) for index in range(combo.count())] == ["Single", "Overlay"]
        assert combo.currentText() == "Single"
        for widget in (combo, view.clear):
            assert widget.isVisibleTo(view), widget
            assert widget.toolTip()
            assert view.viewer_intensity_row.isAncestorOf(widget)  # on the keyed row, below the panels
        assert view.keyed_projection.plot_modes == ("Single", "Overlay")
    finally:
        _close(page, qapp)


def test_a_keyed_host_that_names_no_modes_shows_no_plot_mode_combo(qapp):
    view = ScientificView()
    view.resize(1000, 700)
    view.show()
    try:
        values = _grid_values(1.0)
        view.reconcile_keyed(rsm_keyed_projection(values, RSMViewerModel().snapshot(values)))
        assert view.keyed_projection.plot_modes == ()
        assert not view.plot_mode.isVisibleTo(view) and not view.clear.isVisibleTo(view)
        assert [view.keyed_panel(key).overlay_curves for key in _keys(view)[3:]] == [[], [], []]
    finally:
        view.close()
        view.deleteLater()
        qapp.processEvents()


def test_rsm_overlay_draws_every_chosen_result_and_the_last_chosen_slices(qapp, tmp_path, monkeypatch):
    values = {name: _grid_values(scale) for name, scale in (("one", 1.0), ("two", 2.0), ("three", 3.0))}
    page, paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        one, two, three = paths
        _visit(page, qapp, one)
        page.view.plot_mode.setCurrentText("Overlay")  # Int's combo, as a user picks it
        qapp.processEvents()
        _assert_overlay(page, values, "one", [])
        _visit(page, qapp, two)
        _visit(page, qapp, three)  # Overlay visits add, as Int's browser does
        assert set(page.browser.selected_results()) == {one, two, three}
        _assert_overlay(page, values, "three", ["one", "two"])
        _visit(page, qapp, one)  # revisiting a member: the slices follow it, the curves stay
        assert set(page.browser.selected_results()) == {one, two, three}
        _assert_overlay(page, values, "one", ["two", "three"])
        # a Control-click toggles "two" out of the selection and, as Qt's list does, makes it current: it is the
        # result chosen last, so the slices and its own curve show it and the other two are overlaid
        _click(page, qapp, two, QtCore.Qt.KeyboardModifier.ControlModifier)
        assert set(page.browser.selected_results()) == {one, three} and page.browser.current_result() == two
        _assert_overlay(page, values, "two", ["one", "three"])
    finally:
        _close(page, qapp)


def test_clear_and_single_keep_the_shown_result_and_drop_the_other_curves(qapp, tmp_path, monkeypatch):
    values = {name: _grid_values(scale) for name, scale in (("one", 1.0), ("two", 2.0), ("three", 3.0))}
    page, paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        one, two, three = paths
        page.view.plot_mode.setCurrentText("Overlay")
        for path in (one, two, three):
            _visit(page, qapp, path)
        _assert_overlay(page, values, "three", ["one", "two"])
        page.view.clear.click()  # Int's Clear: the shown result stays, the other curves go, the highlight empties
        qapp.processEvents()
        assert page.browser.selected_results() == () and page.browser.current_result() == three
        _assert_overlay(page, values, "three", [])
        for path in (one, two):  # with nothing highlighted, an Overlay click starts a new overlay
            _visit(page, qapp, path)
        _assert_overlay(page, values, "two", ["one"])
        page.view.plot_mode.setCurrentText("Single")
        qapp.processEvents()
        assert page.browser.selected_results() == (two,)
        _assert_overlay(page, values, "two", [])
        _visit(page, qapp, one)  # Single visits replace
        assert page.browser.selected_results() == (one,)
        _assert_overlay(page, values, "one", [])
    finally:
        _close(page, qapp)


def test_a_selected_result_no_longer_in_memory_is_read_again_and_joins(qapp, tmp_path, monkeypatch):
    names = ("one", "two", "three", "four", "five", "six", "seven")
    values = {name: _grid_values(float(index + 1)) for index, name in enumerate(names)}
    page, paths, reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        assert page._results[paths[0]] is None and page._results[paths[1]] is None  # five kept, as before
        _visit(page, qapp, paths[6])
        before = len(reads)
        # Select All in Single (Int's list, its own key): the current result stays, and the highlighted results are
        # drawn over it as an Overlay draws them (RSM-SELECTION-PARITY-1230): the two no longer in memory are read,
        # one at a time
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_A, QtCore.Qt.KeyboardModifier.ControlModifier)
        _wait(page, qapp, lambda: not page.active() and len(_drawn(page)[0][0]) == 6)
        assert set(page.browser.selected_results()) == set(paths)
        assert sorted(reads[before:]) == ["one_rsm.nexus", "two_rsm.nexus"]
        assert page.browser.current_result() == paths[6]
        _assert_overlay(page, values, "seven", ["one", "two", "three", "four", "five", "six"])
        page.view.plot_mode.setCurrentText("Overlay")  # the same curves; nothing is read again
        _wait(page, qapp, lambda: not page.active())
        assert sorted(reads[before:]) == ["one_rsm.nexus", "two_rsm.nexus"]
        _assert_overlay(page, values, "seven", ["one", "two", "three", "four", "five", "six"])
        assert all(page._results[path] is not None for path in page.browser.selected_results())
    finally:
        _close(page, qapp)


def test_a_result_in_the_other_coordinate_frame_is_left_out_and_said(qapp, tmp_path, monkeypatch):
    values = {"one": _grid_values(1.0), "two": _q_values(), "three": _grid_values(3.0)}
    page, paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        page.view.plot_mode.setCurrentText("Overlay")
        for path in paths:
            if path != paths[2]:
                _visit(page, qapp, path)
        _visit(page, qapp, paths[2])
        _assert_overlay(page, values, "three", ["one"])
        status = page.view.keyed_projection.status
        assert "two_rsm.nexus" in status and "coordinate" in status.lower()
    finally:
        _close(page, qapp)


def test_overlay_status_and_reader_share_the_resident_allowance(qapp, tmp_path, monkeypatch):
    names = ("c", "d", "a", "b", "e", "f", "z")
    values = {name: _grid_values(float(index + 1)) for index, name in enumerate(names)}
    values["a"] = _q_values()
    monkeypatch.setattr(page_module, "_OVERLAY_BYTES", values["a"].intensity.nbytes)
    page, paths, reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        assert page.browser.listed_results()[0] == paths[2]
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_A, QtCore.Qt.KeyboardModifier.ControlModifier)
        page.view.plot_mode.setCurrentText("Overlay")
        assert _drawn(page)[0] == [[], [], []]
        assert "c_rsm.nexus (past the 1 GiB Overlay allowance)" in page.view.keyed_projection.status
        assert "a_rsm.nexus (in another coordinate frame" in page.view.keyed_projection.status
        assert len(reads) == len(paths) and not page._timer.isActive()
    finally:
        _close(page, qapp)


def test_overlaid_curves_follow_the_shown_results_display_ranges(qapp, tmp_path, monkeypatch):
    values = {"one": _grid_values(1.0), "two": _grid_values(2.0)}
    page, paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        page.view.plot_mode.setCurrentText("Overlay")
        for path in paths:
            _visit(page, qapp, path)
        bounds = ((0.25, 1.0), (1.0, 2.0), (2.25, 2.75))
        page.view.coordinateRangesChanged.emit(bounds)  # the shared range bar's edit
        qapp.processEvents()
        _assert_overlay(page, values, "two", ["one"], bounds)
    finally:
        _close(page, qapp)


def test_set_bg_subtracts_from_every_overlaid_curve_on_its_grid(qapp, tmp_path, monkeypatch):
    values = {"one": _grid_values(1.0), "two": _grid_values(2.0), "three": _grid_values(3.0, axis_offset=5.0)}
    page, paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        page.view.plot_mode.setCurrentText("Overlay")
        _visit(page, qapp, paths[0])
        page.view.background.click()  # Set BG takes "one", the result shown
        qapp.processEvents()
        _visit(page, qapp, paths[1])
        _visit(page, qapp, paths[2])  # "three" sits on another grid
        _visit(page, qapp, paths[1])
        overlays, own = _drawn(page)
        background = _projections(values["one"])
        for axis in range(3):
            np.testing.assert_allclose(own[axis], _projections(values["two"])[axis] - background[axis],
                                       equal_nan=True)
            curves = dict(overlays[axis])
            np.testing.assert_allclose(curves["one_rsm.nexus"], np.zeros_like(background[axis]) * background[axis],
                                       equal_nan=True)
            np.testing.assert_allclose(curves["three_rsm.nexus"], _projections(values["three"])[axis],
                                       equal_nan=True)  # another grid: drawn as it is
        assert "three_rsm.nexus" in page.view.keyed_projection.status
    finally:
        _close(page, qapp)


def test_leaving_the_keyed_layout_gives_ints_plot_mode_and_clear_back_with_every_mode(qapp):
    """Int's own combo and Clear, borrowed by a keyed projection that names its modes, go back to Int's plot bar
    where they were, offering Int's five modes again, as Share Axis does."""
    view = ScientificView()
    try:
        group = view.plot_action_group.layout()
        homes = group.indexOf(view.plot_mode), group.indexOf(view.clear)
        every = [view.plot_mode.itemText(index) for index in range(view.plot_mode.count())]
        int_tip = view.plot_mode.toolTip()
        values = _grid_values(1.0)
        view.reconcile_keyed(rsm_keyed_projection(values, RSMViewerModel().snapshot(values),
                                                  plot_modes=("Single", "Overlay"), plot_mode="Overlay"))
        assert group.indexOf(view.plot_mode) == -1 and view.viewer_intensity_row_layout.indexOf(view.plot_mode) >= 0
        assert view.plot_mode.currentText() == "Overlay" and "Waterfall" not in view.plot_mode.toolTip()
        view.reconcile(ScientificProjection(processing_mode="Int 1D", plot_mode="Average"),
                       FrameNavigationProjection(), completed=0, total=0, detail="")
        assert (group.indexOf(view.plot_mode), group.indexOf(view.clear)) == homes
        assert [view.plot_mode.itemText(index) for index in range(view.plot_mode.count())] == every
        assert view.plot_mode.currentText() == "Average"
        assert view.plot_mode.toolTip() == int_tip and "Waterfall" in int_tip and view.clear.toolTip()
    finally:
        view.deleteLater()
        qapp.processEvents()


def test_results_past_the_overlay_allowance_are_left_out_and_said(qapp, tmp_path, monkeypatch):
    values = {name: _grid_values(scale) for name, scale in (("one", 1.0), ("two", 2.0), ("three", 3.0))}
    monkeypatch.setattr(page_module, "_OVERLAY_BYTES", int(values["one"].intensity.nbytes))  # room for one
    page, paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        page.view.plot_mode.setCurrentText("Overlay")
        for path in paths:
            _visit(page, qapp, path)
        overlays, _own = _drawn(page)
        listed = [path for path in page.browser.listed_results() if path != paths[2]]
        first, second = (Path(path).name for path in listed)
        assert [[name for name, _ in curves] for curves in overlays] == [[first]] * 3
        status = page.view.keyed_projection.status
        assert second in status and "allowance" in status and first not in status
    finally:
        _close(page, qapp)


def test_an_overlay_past_its_allowance_reads_in_list_order_and_settles(qapp, tmp_path, monkeypatch):
    """Results past the allowance are neither kept nor read again and again: the reads stop where the allowance
    ends, in the Results list's order, and the page settles."""
    names = ("one", "two", "three", "four", "five", "six", "seven")
    values = {name: _grid_values(float(index + 1)) for index, name in enumerate(names)}
    monkeypatch.setattr(page_module, "_OVERLAY_BYTES", int(2.5 * values["one"].intensity.nbytes))  # two and a half
    page, paths, reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        _visit(page, qapp, paths[6])
        before = len(reads)  # before the select-all: Single reads the highlighted results too
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_A, QtCore.Qt.KeyboardModifier.ControlModifier)
        _wait(page, qapp, lambda: not page.active())
        page.view.plot_mode.setCurrentText("Overlay")
        _wait(page, qapp, lambda: not page.active())
        _pump(qapp)  # nothing more is read, and the page's timer has stopped
        assert not page.active() and len(reads) - before <= 3 and not page._timer.isActive()
        others = [Path(path).name for path in page.browser.listed_results() if path != paths[6]]
        overlays, _own = _drawn(page)
        assert [[name for name, _ in curves] for curves in overlays] == [others[:2]] * 3
        status = page.view.keyed_projection.status
        assert all(name in status for name in others[2:]) and "allowance" in status
    finally:
        _close(page, qapp)


def test_set_bg_subtracts_a_result_only_when_all_its_curves_sit_on_the_backgrounds_grids(
        qapp, tmp_path, monkeypatch):
    """A result sharing the background's H and K axes but not its L axis is drawn as it is on every panel (its
    H curve is a mean over another volume); with the result shown on another grid, the overlaid results on the
    background's grid are still drawn minus it."""
    values = {"one": _grid_values(1.0), "two": _grid_values(2.0), "three": _grid_values(3.0, axis_offset=5.0),
              "four": _grid_values(4.0, shape=(5, 7, 11))}
    page, paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        one, two, three, four = paths
        page.view.plot_mode.setCurrentText("Overlay")
        _visit(page, qapp, one)
        page.view.background.click()
        qapp.processEvents()
        for path in (four, two):
            _visit(page, qapp, path)
        background = _projections(values["one"])
        overlays, own = _drawn(page)
        for axis in range(3):
            np.testing.assert_allclose(own[axis], _projections(values["two"])[axis] - background[axis],
                                       equal_nan=True)
            curves = dict(overlays[axis])
            np.testing.assert_allclose(curves["four_rsm.nexus"], _projections(values["four"])[axis], equal_nan=True)
            np.testing.assert_allclose(curves["one_rsm.nexus"], _projections(values["one"])[axis] - background[axis],
                                       equal_nan=True)
        assert "four_rsm.nexus" in page.view.keyed_projection.status
        _visit(page, qapp, three)  # the result shown on another grid: it is drawn as it is, the others minus it
        overlays, own = _drawn(page)
        for axis in range(3):
            np.testing.assert_allclose(own[axis], _projections(values["three"])[axis], equal_nan=True)
            curves = dict(overlays[axis])
            np.testing.assert_allclose(curves["two_rsm.nexus"], _projections(values["two"])[axis] - background[axis],
                                       equal_nan=True)
            np.testing.assert_allclose(curves["four_rsm.nexus"], _projections(values["four"])[axis], equal_nan=True)
        status = page.view.keyed_projection.status
        assert "not subtracted" in status and "four_rsm.nexus" in status
    finally:
        _close(page, qapp)


def test_a_display_range_that_misses_an_overlaid_result_leaves_it_out_and_says_so(qapp, tmp_path, monkeypatch):
    values = {"near": _grid_values(1.0), "far": _grid_values(2.0, axis_offset=5.0)}
    page, paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        near, far = paths
        page.view.plot_mode.setCurrentText("Overlay")
        for path in (far, near):
            _visit(page, qapp, path)
        _assert_overlay(page, values, "near", ["far"])  # no display ranges: drawn whole
        bounds = ((0.25, 1.0), (1.0, 2.0), (2.25, 2.75))
        page.view.coordinateRangesChanged.emit(bounds)
        qapp.processEvents()
        _assert_overlay(page, values, "near", [], bounds)
        assert "far_rsm.nexus (outside the display ranges)" in page.view.keyed_projection.status
    finally:
        _close(page, qapp)


def test_overlay_background_uses_the_same_physical_crop_as_the_overlaid_result(qapp, tmp_path, monkeypatch):
    values = {"bg": _grid_values(1.0), "match": _grid_values(2.0),
              "shift": _grid_values(3.0, axis_offset=0.5)}
    page, paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        page.view.plot_mode.setCurrentText("Overlay")
        _visit(page, qapp, paths[0])
        page.view.background.click()
        _visit(page, qapp, paths[1])
        _visit(page, qapp, paths[2])
        bounds = ((0.5, 1.0), (1.5, 2.0), (2.5, 3.0))
        page.view.coordinateRangesChanged.emit(bounds)
        overlays, own = _drawn(page)
        for axis, (match, background) in enumerate(zip(_projections(values["match"], bounds),
                                                       _projections(values["bg"], bounds), strict=True)):
            np.testing.assert_allclose(dict(overlays[axis])["match_rsm.nexus"], match - background)
            np.testing.assert_allclose(own[axis], _projections(values["shift"], bounds)[axis])
    finally:
        _close(page, qapp)


_SEVEN = ("one", "two", "three", "four", "five", "six", "seven")


def _open_saved_results(qapp, folder, count, *, reader=None):
    from tests.core.test_analysis_artifact import (
        test_analysis_artifact_v2_rsm_round_trip_is_a_closed_exact_branch as write_record,
    )

    page = _page(qapp, reader=reader)
    page.resize(1400, 900)
    page.show()
    paths = []
    for index in range(count):
        root = folder / f"receipt{index}"
        root.mkdir()
        path = str(folder / f"r{index}_rsm.nexus")
        write_record(root, False, target=path)
        assert page.reopen(path)
        _wait(page, qapp, lambda: not page.active())
        paths.append(path)
    return page, paths


def test_single_plain_click_does_not_retry_the_unreadable_result_it_leaves(qapp, tmp_path):
    reads = []

    def read(path, cancel, progress):
        reads.append(path)
        return page_module._read_rsm_record(path, cancel, progress)

    page, paths = _open_saved_results(qapp, tmp_path, len(_SEVEN), reader=SingleWorkerOwner(read))
    try:
        unreadable, next_result, shown = paths[0], paths[-2], paths[-1]
        assert page._results[unreadable] is None
        Path(unreadable).unlink()
        _visit(page, qapp, unreadable)
        assert page.browser.selected_results() == (unreadable,)
        assert page._shown_path == shown and reads.count(unreadable) == 2

        before = len(reads)
        _click_result(page, next_result)
        _wait_events(page, qapp, lambda: not page.active() and not page._timer.isActive())
        assert page.browser.selected_results() == (next_result,) and page._shown_path == next_result
        assert reads[before:] == []
    finally:
        _close(page, qapp)


def test_directory_change_drops_unlisted_overlay_curves(qapp, tmp_path):
    page, paths = _open_saved_results(qapp, tmp_path, 2)
    try:
        page.view.plot_mode.setCurrentText("Overlay")
        _visit(page, qapp, paths[0])
        assert all(len(curves) == 1 for curves in _drawn(page)[0])
        shown = page.shown[0]
        other_folder = tmp_path / "other"
        other_folder.mkdir()
        page._result_browser.set_directory(str(other_folder))
        _wait_events(page, qapp, lambda: not page._result_browser.busy)
        assert page.browser.selected_results() == () and page.browser.current_result() is None
        assert page.shown[0] is shown and _drawn(page)[0] == [[], [], []]
    finally:
        _close(page, qapp)


def test_clear_releases_old_overlay_residency(qapp, tmp_path):
    page, paths = _open_saved_results(qapp, tmp_path, len(_SEVEN))
    try:
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_A, QtCore.Qt.KeyboardModifier.ControlModifier)
        page.view.plot_mode.setCurrentText("Overlay")
        _wait_events(page, qapp, lambda: not page.active() and len(_drawn(page)[0][0]) == len(paths) - 1)
        page.view.clear.click()  # the highlight empties; the shown result stays current
        assert page.browser.selected_results() == () and page.browser.current_result() == paths[-1]
        assert _drawn(page)[0] == [[], [], []]
        assert sum(payload is not None for payload in page._results.values()) == page_module._RESIDENT_RESULTS
        assert set(page._viewers) <= {path for path, payload in page._results.items() if payload is not None}
    finally:
        _close(page, qapp)


def test_clear_keeps_the_shown_result_after_the_current_read_fails(qapp, tmp_path):
    page, paths = _open_saved_results(qapp, tmp_path, len(_SEVEN))
    try:
        page.view.plot_mode.setCurrentText("Overlay")
        Path(paths[0]).unlink()
        _visit(page, qapp, paths[0])
        assert page.browser.current_result() == paths[0] and page._shown_path == paths[-1]
        page.view.clear.click()  # the highlight empties; the shown result stays current
        assert page.browser.selected_results() == ()
        assert page.browser.current_result() == page._shown_path == paths[-1]
    finally:
        _close(page, qapp)


def test_failed_current_result_is_not_retried_after_a_background_read(qapp, tmp_path):
    from threading import Event

    started, release = Event(), Event()
    reads = []

    def read(path, cancel, progress):
        reads.append(path)
        if Path(path).name == "r0_rsm.nexus" and reads.count(path) == 2:
            started.set()
            assert release.wait(10)
        return page_module._read_rsm_record(path, cancel, progress)

    page, paths = _open_saved_results(qapp, tmp_path, len(_SEVEN), reader=SingleWorkerOwner(read))
    try:
        page.view.plot_mode.setCurrentText("Overlay")
        _click_result(page, paths[0])
        assert started.wait(3)
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_A, QtCore.Qt.KeyboardModifier.ControlModifier)
        assert page.browser.current_result() == paths[0] and paths[1] in page.browser.selected_results()
        Path(paths[0]).unlink()
        release.set()
        _wait_events(page, qapp, lambda: not page.active() and not page._timer.isActive())
        assert reads.count(paths[1]) == 2
        assert page._shown_path == paths[-1]
        assert reads.count(paths[0]) == 2
    finally:
        release.set()
        _close(page, qapp)


def test_recent_results_stay_resident_when_toggled_out_of_a_large_overlay(qapp, tmp_path):
    page, paths = _open_saved_results(qapp, tmp_path, len(_SEVEN))
    try:
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_A, QtCore.Qt.KeyboardModifier.ControlModifier)
        page.view.plot_mode.setCurrentText("Overlay")
        _wait_events(page, qapp, lambda: not page.active() and len(_drawn(page)[0][0]) == len(paths) - 1)
        first, second = paths[0], paths[1]
        resident = page._results[first]
        for path in (first, second):
            _click(page, qapp, path, QtCore.Qt.KeyboardModifier.ControlModifier)
        assert page._shown_path == second and first not in page.browser.selected_results()
        assert page._results[first] is resident and resident is not None
    finally:
        _close(page, qapp)


def test_latest_catalog_result_opens_after_an_earlier_overlay_visit_is_read(qapp, tmp_path):
    from threading import Event
    from tests.core.test_analysis_artifact import (
        test_analysis_artifact_v2_rsm_round_trip_is_a_closed_exact_branch as write_record,
    )

    paths = [str(tmp_path / f"{name}_rsm.nexus") for name in ("first", "middle", "last")]
    for index, path in enumerate(paths):
        root = tmp_path / str(index)
        root.mkdir()
        write_record(root, False, target=path)
    first, middle, last = paths
    started, release = Event(), Event()

    def read(path, cancel, progress):
        if path == middle:
            started.set()
            assert release.wait(10)
        return page_module._read_rsm_record(path, cancel, progress)

    page = _page(qapp, reader=SingleWorkerOwner(read))
    page.resize(1400, 900)
    page.show()
    try:
        page._result_browser.set_directory(str(tmp_path))
        _wait_events(page, qapp, lambda: set(paths) <= set(page.browser.listed_results()))
        _visit(page, qapp, first)
        page.view.plot_mode.setCurrentText("Overlay")
        _click_result(page, middle)
        assert started.wait(3)
        _click_result(page, last)
        assert page.browser.current_result() == last
        release.set()
        _wait_events(page, qapp, lambda: not page.active())
        assert page.browser.current_result() == page._shown_path == last
        assert {name for name, _ in _drawn(page)[0][0]} == {Path(first).name, Path(middle).name}
    finally:
        release.set()
        _close(page, qapp)


def test_legend_click_cannot_hide_the_curve_after_leaving_overlay(qapp, tmp_path):
    page, paths = _open_saved_results(qapp, tmp_path, 2)
    try:
        page.view.plot_mode.setCurrentText("Overlay")
        _visit(page, qapp, paths[0])
        panel = page.view.keyed_panel(_keys(page.view)[3])
        sample, _label = panel.legend.items[0]
        point = panel.plot.mapFromScene(sample.sceneBoundingRect().center())
        QtTest.QTest.mouseClick(panel.plot.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=point)
        assert not panel.curve.isVisible()
        page.view.plot_mode.setCurrentText("Single")
        assert panel.curve.isVisible() and not panel.legend.isVisible()
    finally:
        _close(page, qapp)


def test_no_overlay_read_starts_between_a_queues_rsms(qapp, tmp_path, monkeypatch):
    """Between a queue's RSMs the owner is idle but the page is not (``active``): an Overlay reads nothing then,
    and reads once the page is idle again, with no gesture (the page keeps polling while a read waits)."""
    from types import SimpleNamespace
    values = {name: _grid_values(float(index + 1)) for index, name in enumerate(_SEVEN)}
    page, paths, reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        _visit(page, qapp, paths[6])
        _wait(page, qapp, lambda: not page.active())
        before = len(reads)
        page._job_form = SimpleNamespace(output_path=str(tmp_path / "queued_rsm.nexus"))  # a queue between RSMs
        # set before the select-all: Single reads the highlighted results too (RSM-SELECTION-PARITY-1230)
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_A, QtCore.Qt.KeyboardModifier.ControlModifier)
        page.view.plot_mode.setCurrentText("Overlay")
        _pump(qapp)  # several timer ticks
        assert reads[before:] == [] and page._reading is None
        assert page._timer.isActive()  # polling while the read waits
        assert "(waiting to be read)" in page.view.keyed_projection.status
        page._job_form = None  # the queue is over; nothing is clicked, nothing but the page's own timer polls
        _wait_events(page, qapp, lambda: not page.active() and len(_drawn(page)[0][0]) == 6)
        assert sorted(reads[before:]) == ["one_rsm.nexus", "two_rsm.nexus"]
        _pump(qapp)
        assert not page._timer.isActive()  # nothing waits: the timer stops
    finally:
        page._job_form = None
        _close(page, qapp)


def test_an_overlay_read_that_fails_is_said_and_not_tried_again(qapp, tmp_path, monkeypatch):
    values = {name: _grid_values(float(index + 1)) for index, name in enumerate(_SEVEN)}
    failing = set()
    page, paths, reads = _overlay_page(qapp, tmp_path, monkeypatch, values, failing)
    try:
        _visit(page, qapp, paths[6])
        _wait(page, qapp, lambda: not page.active())
        before = len(reads)
        failing.add("one_rsm.nexus")  # before the select-all: Single reads the highlighted results too
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_A, QtCore.Qt.KeyboardModifier.ControlModifier)
        page.view.plot_mode.setCurrentText("Overlay")
        _wait(page, qapp, lambda: not page.active() and len(_drawn(page)[0][0]) == 5)
        _pump(qapp)
        assert sorted(reads[before:]) == ["one_rsm.nexus", "two_rsm.nexus"]  # each once
        assert not page._timer.isActive()
        assert "one_rsm.nexus (could not be read)" in page.view.keyed_projection.status
        assert "one_rsm.nexus" not in dict(_drawn(page)[0][0])
    finally:
        _close(page, qapp)


def test_a_finished_open_in_overlay_makes_the_new_result_the_only_selection(qapp, tmp_path, monkeypatch):
    """Recorded choice 2: as Stitch's list does, a result opened (or a Run's result) becomes the selection alone;
    the earlier ones are Overlay-visited again to compare."""
    values = {name: _grid_values(float(index + 1)) for index, name in enumerate(("one", "two", "three", "four"))}
    page, paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, {name: values[name] for name in values
                                                                      if name != "four"})
    monkeypatch.setattr(page_module, "make_rsm_viewer_values", values.__getitem__)
    try:
        page.view.plot_mode.setCurrentText("Overlay")
        for path in paths:
            _visit(page, qapp, path)
        assert len(page.browser.selected_results()) == 3
        four = str(tmp_path / "four_rsm.nexus")
        assert page.reopen(four)
        _wait(page, qapp, lambda: not page.active())
        assert page.browser.selected_results() == (four,) and page.browser.current_result() == four
        _assert_overlay(page, values, "four", [])
        assert page.plot_mode == "Overlay"
    finally:
        _close(page, qapp)


def test_an_overlay_read_the_selection_moves_past_still_joins(qapp, tmp_path, monkeypatch):
    """A read is never cancelled when the selection moves on: visiting a result not in memory while an Overlay's
    read is in flight shows that result once read, and the first one joins it (not marked "not read")."""
    import threading
    values = {name: _grid_values(float(index + 1)) for index, name in enumerate(_SEVEN)}
    gates = {}
    page, paths, reads = _overlay_page(qapp, tmp_path, monkeypatch, values, gates=gates)
    try:
        _visit(page, qapp, paths[6])
        _wait(page, qapp, lambda: not page.active())
        before = len(reads)
        gates["one_rsm.nexus"] = threading.Event()  # before the select-all: Single reads the highlighted results too
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_A, QtCore.Qt.KeyboardModifier.ControlModifier)
        page.view.plot_mode.setCurrentText("Overlay")
        _wait(page, qapp, lambda: reads[before:] == ["one_rsm.nexus"])  # in flight, held
        scans = page.browser.scans
        item = next(scans.item(row) for row in range(scans.count())
                    if scans.item(row).data(QtCore.Qt.ItemDataRole.UserRole) == paths[1])
        QtTest.QTest.mouseClick(scans.viewport(), QtCore.Qt.MouseButton.LeftButton,
                                QtCore.Qt.KeyboardModifier.NoModifier, scans.visualItemRect(item).center())
        for _ in range(10):
            qapp.processEvents()
        assert page.browser.current_result() == paths[1]
        gates["one_rsm.nexus"].set()
        _wait(page, qapp, lambda: not page.active() and page.shown is not None and page.shown[0] is values["two"])
        _assert_overlay(page, values, "two", ["one", "three", "four", "five", "six", "seven"])
        assert page._overlay_skipped == {}  # keyed by path: nothing skipped
        assert "(not read)" not in page.view.keyed_projection.status
    finally:
        for gate in gates.values():
            gate.set()
        _close(page, qapp)


def test_an_overlay_read_the_reader_refuses_is_said_and_the_timer_stops(qapp, tmp_path, monkeypatch):
    values = {name: _grid_values(float(index + 1)) for index, name in enumerate(_SEVEN)}
    page, paths, reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        _visit(page, qapp, paths[6])
        _wait(page, qapp, lambda: not page.active())
        before = len(reads)
        # the reader refuses from before the select-all: Single reads the highlighted results too
        monkeypatch.setattr(page._reader, "begin", lambda *_args, **_kwargs: None)
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_A, QtCore.Qt.KeyboardModifier.ControlModifier)
        page.view.plot_mode.setCurrentText("Overlay")
        _pump(qapp)
        assert reads[before:] == [] and not page._timer.isActive()
        status = page.view.keyed_projection.status
        assert "one_rsm.nexus (not read)" in status and "two_rsm.nexus (not read)" in status, status
    finally:
        _close(page, qapp)


def test_a_failure_while_an_overlay_read_waits_does_not_keep_the_timer_running(qapp, tmp_path, monkeypatch):
    from types import SimpleNamespace
    values = {name: _grid_values(float(index + 1)) for index, name in enumerate(_SEVEN)}
    page, paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        _visit(page, qapp, paths[6])
        _wait(page, qapp, lambda: not page.active())
        # the read waits, from before the select-all: Single reads the highlighted results too
        page._job_form = SimpleNamespace(output_path=str(tmp_path / "queued_rsm.nexus"))
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_A, QtCore.Qt.KeyboardModifier.ControlModifier)
        page.view.plot_mode.setCurrentText("Overlay")
        _pump(qapp)
        assert page._timer.isActive()

        def failing(*_args, **_kwargs):
            raise RuntimeError("viewer values failed")
        monkeypatch.setattr(page, "_next_overlay_read", failing)
        _pump(qapp)
        assert not page._timer.isActive()
    finally:
        page._job_form = None
        _close(page, qapp)


def test_a_plain_click_or_an_arrow_in_single_draws_once_and_slices_no_other_result(qapp, tmp_path, monkeypatch):
    """FIT-ALL-SELECTION-1230's terminal gate (``test_rsm_page``'s resident-result row, in Qt's other signal order): a
    real plain click moves the current result before the highlight, an arrow the highlight first. In Single one
    highlighted result counts as none, so each draws the result once and slices no other result as an overlay, as Single
    did before it drew highlighted results."""
    values = {name: _grid_values(scale) for name, scale in (("one", 1.0), ("two", 2.0), ("three", 3.0))}
    page, paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    sliced, drawn = [], []
    snapshot, draw = RSMViewerModel.snapshot, page._draw

    def counting(self, *args, **kwargs):
        sliced.append(kwargs)
        return snapshot(self, *args, **kwargs)
    monkeypatch.setattr(RSMViewerModel, "snapshot", counting)
    monkeypatch.setattr(page, "_draw", lambda *args, **kwargs: drawn.append(page.browser.current_result()) or draw(
        *args, **kwargs))
    try:
        assert page.plot_mode == "Single"
        by_name = {Path(path).name.split("_")[0]: path for path in paths}
        for name in ("two", "one", "three"):
            _visit(page, qapp, by_name[name])
            assert page.shown[0] is values[name] and page.browser.selected_results() == (by_name[name],)
        listed = page.browser.listed_results()
        row = listed.index(by_name["three"])
        key, reached = (QtCore.Qt.Key.Key_Up, listed[row - 1]) if row else (QtCore.Qt.Key.Key_Down, listed[1])
        QtTest.QTest.keyClick(page.browser.scans, key)
        _wait(page, qapp, lambda: not page.active())
        assert page.browser.selected_results() == (reached,) and page.shown[0] is values[Path(reached).name.split("_")[0]]
        assert sliced == []
        assert drawn == [by_name["two"], by_name["one"], by_name["three"], reached]
    finally:
        _close(page, qapp)


def test_a_cmd_click_that_leaves_one_other_result_highlighted_in_single_draws_it_over_the_shown_one(
        qapp, tmp_path, monkeypatch):
    """RSM-SELECTION-PARITY-1230 at the terminal gate: Cmd-clicking one of two highlighted results off leaves the other
    highlighted, and Single draws it over the shown result as Overlay does, whether the result clicked off was not shown
    (Qt makes it current, so it is shown) or was (it stays shown). Only a plain click's or an arrow's own highlight is
    left undrawn."""
    cmd = QtCore.Qt.KeyboardModifier.ControlModifier
    values = {name: _grid_values(scale) for name, scale in (("one", 1.0), ("two", 2.0), ("three", 3.0))}
    page, paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        assert page.plot_mode == "Single"
        by_name = {Path(path).name.split("_")[0]: path for path in paths}
        _visit(page, qapp, by_name["one"])
        _click(page, qapp, by_name["two"], cmd)
        _assert_overlay(page, values, "two", ["one"])
        _click(page, qapp, by_name["one"], cmd)  # the other result off: Qt makes it current, so it is shown
        assert page.browser.selected_results() == (by_name["two"],)
        _assert_overlay(page, values, "one", ["two"])
        _click(page, qapp, by_name["three"], cmd)
        _assert_overlay(page, values, "three", ["two"])
        _click(page, qapp, by_name["three"], cmd)  # the shown result off: it stays shown
        assert page.browser.selected_results() == (by_name["two"],)
        _assert_overlay(page, values, "three", ["two"])
    finally:
        _close(page, qapp)


def test_cmd_and_an_arrow_in_single_draws_the_highlight_left_over_the_result_it_moves_to(qapp, tmp_path, monkeypatch):
    """RSM-SELECTION-PARITY-1230 at the terminal gate: Cmd and an arrow move the current result without the highlight
    (Qt's own gesture), so the result left stays highlighted, and Single draws it over the result now shown as Overlay
    does, once the gesture ends."""
    values = {name: _grid_values(scale) for name, scale in (("one", 1.0), ("two", 2.0), ("three", 3.0))}
    page, _paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        assert page.plot_mode == "Single"
        listed = page.browser.listed_results()
        _visit(page, qapp, listed[0])
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_Down, QtCore.Qt.KeyboardModifier.ControlModifier)
        _wait(page, qapp, lambda: not page.active())
        assert page.browser.current_result() == listed[1] and page.browser.selected_results() == (listed[0],)
        _assert_overlay(page, values, Path(listed[1]).name.split("_")[0], [Path(listed[0]).name.split("_")[0]])
    finally:
        _close(page, qapp)


def test_single_shift_arrow_draws_the_range_and_clear_drops_it(qapp, tmp_path, monkeypatch):
    values = {name: _grid_values(scale) for name, scale in (("one", 1.0), ("two", 2.0), ("three", 3.0))}
    page, _paths, _reads = _overlay_page(qapp, tmp_path, monkeypatch, values)
    try:
        first, second, _third = page.browser.listed_results()
        _visit(page, qapp, first)
        QtTest.QTest.keyClick(page.browser.scans, QtCore.Qt.Key.Key_Down, QtCore.Qt.KeyboardModifier.ShiftModifier)
        _wait_events(page, qapp, lambda: not page.active() and not page._timer.isActive())
        assert page.browser.current_result() == second and set(page.browser.selected_results()) == {first, second}
        shown, overlay = (Path(p).name.split("_")[0] for p in (second, first))
        _assert_overlay(page, values, shown, [overlay])
        page.view.clear.click()
        _wait_events(page, qapp, lambda: not page.active() and not page._timer.isActive())
        assert page.browser.current_result() == second and page.browser.selected_results() == ()
        _assert_overlay(page, values, shown, [])
    finally:
        _close(page, qapp)
