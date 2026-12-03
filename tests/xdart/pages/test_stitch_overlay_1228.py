"""RSM-STITCH-OVERLAY-1228, Stitch's half (the maintainer, 2026-12-02: "overlay mode in RSM/stitch - like in int 2d,
overlay only overlays the 1d plots. for the 2d plots the last chosen point is shown").

Stitch drives Int's scientific view through Int's own projection (``build_scientific_projection``), so its Overlay
is Int 2D's: I(q) draws every selected result and the map is the current result, the one chosen last. These rows
pin that through real result clicks, on the drawn image as well as the projection.
"""
from dataclasses import replace

import numpy as np
from pyqtgraph.Qt import QtCore, QtTest

from xdart.gui.pages.services import empty_host_services
from xdart.gui.pages.values import PageCleanup
from xdart.gui.tabs.scattering.shell_values import ShellCommand, ShellCommandKind
from xdart.gui.tabs.stitch.page import StitchPage
from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, read_analysis_artifact
from tests.xdart.pages.test_stitch_page import _Status, _wait, qapp  # noqa: F401
from tests.xdart.tools.test_stitch_native_values import _native_form


def test_stitch_2d_overlay_draws_every_chosen_curve_and_the_last_chosen_map(qapp, tmp_path, monkeypatch):
    from xdart.gui.tabs.stitch import page as module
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
        saved = {path: read_analysis_artifact(path, expected_kind=AnalysisArtifactKind.STITCH_2D) for path in paths}
        page.clear_plot()
        page._view_command(ShellCommand(ShellCommandKind.SET_PLOT_MODE, "Overlay"))

        def click(row, modifier=QtCore.Qt.KeyboardModifier.NoModifier):
            item = next(page.results.item(index) for index in range(page.results.count())
                        if page.results.item(index).data(QtCore.Qt.ItemDataRole.UserRole) == paths[row])
            QtTest.QTest.mouseClick(page.results.viewport(), QtCore.Qt.MouseButton.LeftButton,
                                    modifier, page.results.visualItemRect(item).center())
            _wait(page, qapp)

        def shown(curves, last):
            state = page._last_map_state
            drawn = {next(path for path, key in page._result_keys.items() if trace.frame is key)
                     for trace in state.traces}
            assert drawn == {paths[row] for row in curves}
            assert len(page.curve.listDataItems()) == len(curves)
            assert state.heavy.frame is page._result_key(paths[last])
            cake = np.asarray(saved[paths[last]].intensity.T, dtype=float)
            np.testing.assert_array_equal(state.heavy.cake, cake)
            image = np.asarray(page.scientific.cake.image.image, dtype=float)
            assert image.shape in {cake.shape, cake.T.shape}  # the map is drawn
            # the fixture's three maps hold the same counts: the view's title names the result it draws
            assert page.browser.current_result() == paths[last]
            assert page.scientific.title.text() == page.browser.current_result_label() != ""

        click(0)
        shown([0], 0)
        click(1)
        shown([0, 1], 1)
        click(2)
        shown([0, 1, 2], 2)
        click(0)  # revisiting a member: the map follows it, the curves stay
        shown([0, 1, 2], 0)
    finally:
        assert page.shutdown().status is PageCleanup.CLEAN
        page.deleteLater()
        qapp.processEvents()
