"""RSM-FIT-WINDOWS-UI-1229 frozen page rows (frozen on a5e0ab100 before any src edit; HANDOFF.md in the task folder).

The maintainer, 2026-12-05: "i opened the 2d fitting window and the hk slice i see is different from what i see in the
main window", and his pick "Fit main view's map now (Recommended)": the 2-D window fits the hk map the page draws, the
mean over its L range in Mean over range, its plane in Single plane, and Fit all keeps the same L range (E2, E6). His
"a button on top that shows the full 3d data volume as well as the 3d fit": the 3-D window's 3D Viewer closes with the
page (D3).
"""
import numpy as np

from tests.xdart.pages.test_rsm_page import _Status
from tests.xdart.pages.test_rsm_fit_host import catalog, dispose, settle
from tests.xdart.pages.test_rsm_fit_tools_1230 import _page, _wait
from tests.xdart.scattering.test_rsm_fit_windows import qapp  # noqa: F401
from tests.core.test_fit_sources_1230 import rsm_payload
from tests.xdart.scattering.test_rsm_fit_windows_1230 import _axes, _volume
from xdart.gui.pages.services import empty_host_services
from xdart.gui.tabs.rsm.page import RSMPage
from xrd_tools.session.display_logic import PanelKey, PanelRole

_RANGES = ((-1.0, 1.2), (-1.5, 0.5), (-1.8, 1.9))


def _drawn_hk(page, values):
    """The hk map the page draws now (its l-normal slice panel), as (h, k)."""
    from xdart.gui.tabs.rsm.display import rsm_slice_normals
    instance = next(name for name, normal in rsm_slice_normals(values).items() if normal == 2)
    return page.view.keyed_projection.panel(PanelKey(PanelRole.SLICE_2D, instance))


def test_e2_the_2d_window_fits_the_mean_map_the_page_draws_then_its_plane_in_single_plane(qapp, tmp_path):
    page, axes, results = _page(tmp_path)
    try:
        _payload, values, model = page._viewers[results[-1].inspection.path]
        page._display_ranges_changed(_RANGES)
        settle(page, qapp)
        state = model.current_snapshot.state
        assert state.projection  # the page's default: Mean over range
        page.tools.page_tool("fit2d").click()
        settle(page, qapp)
        window = page._tool_windows["fit2d"]
        _wait(qapp, page, window)
        selection = dict(window.selection())
        assert selection.get("mean") is True and selection["plane"] == "l" and "coordinate" not in selection
        first, stop = state.ranges[2]
        assert dict(selection["bounds"])["l"] == (float(axes[2][first]), float(axes[2][stop - 1]))
        drawn = _drawn_hk(page, values)
        snapshot = window.current().load()
        np.testing.assert_array_equal(snapshot.axes[0].values, drawn.x_axis.values)
        np.testing.assert_array_equal(snapshot.axes[1].values, drawn.y_axis.values)
        np.testing.assert_allclose(snapshot.values, np.asarray(drawn.image, dtype=float).T, rtol=1e-6, equal_nan=True)
        assert "mean" in window.status.text().lower()
        window.fit_button.click()
        _wait(qapp, page, window)
        assert window.outcome is not None, window.status.text()
        assert "mean" in window.status.text().lower(), "the fitted map stays identified after a successful fit"
        page.view._show_plot_options()
        page._map_choice.setCurrentText("Single plane")  # the page's RSM maps option: the window follows to the plane
        page.view.plot_options_dialog.accept_button.click()
        settle(page, qapp)
        _wait(qapp, page, window)
        state = model.current_snapshot.state
        assert not state.projection
        selection = dict(window.selection())
        assert "mean" not in selection and selection["coordinate"] == float(axes[2][state.axis_indices[2]])
        assert int(window.rows["index"].editor.text()) == state.axis_indices[2]
        np.testing.assert_allclose(window.current().load().values,
                                   np.asarray(_drawn_hk(page, values).image, dtype=float).T, rtol=1e-6, equal_nan=True)
        assert window.outcome is None, "another map: the mean map's fit goes"
    finally:
        dispose(page, qapp)


def test_e3_main_view_accepts_one_bin_on_the_averaged_normal(qapp, tmp_path):
    page, axes, results = _page(tmp_path)
    try:
        bound = float(axes[2][21])
        page._display_ranges_changed((*_RANGES[:2], (bound, bound)))
        settle(page, qapp)
        page.tools.page_tool("fit2d").click()
        settle(page, qapp)
        window = page._tool_windows["fit2d"]
        window.rows["start"].editor.setCurrentText("Main view")
        _wait(qapp, page, window)
        selection = dict(window.selection())
        assert selection.get("mean") is True and dict(selection["bounds"])["l"] == (bound, bound)
        values = page._viewers[results[-1].inspection.path][1]
        np.testing.assert_allclose(window.current().load().values, _drawn_hk(page, values).image.T,
                                   rtol=1e-6, equal_nan=True)
    finally:
        dispose(page, qapp)


def test_e6_targets_hold_the_mean_ranges_by_coordinate_and_replay_them(qapp, tmp_path):
    from xrd_tools.notebooks.inputs import load_snapshot
    page = RSMPage(empty_host_services(_Status()))
    page._rows["project_root"].editor.setText(str(tmp_path))
    grids = (_axes((30, 32, 34)), _axes((28, 33, 35)))
    results = tuple(rsm_payload(tmp_path, grid, _volume(grid, (0.6, -0.7, 0.9)), name=f"target{n}_rsm.nexus")
                    for n, grid in enumerate(grids))
    axes = tuple(values for _name, values in results[0].axes)
    try:
        for index, result in enumerate(results):
            page._add_result(result.inspection.path, result, show=index == 0)
        catalog(page, qapp)
        page.browser.clear_result_selection()  # Fit all's results: the listed ones, as the 1230 Fit all row has them
        bounds = (("h", (float(axes[0][3]), float(axes[0][25]))), ("k", (float(axes[1][2]), float(axes[1][28]))),
                  ("l", (float(axes[2][6]), float(axes[2][20]))))
        selection = (("bounds", bounds), ("plane", "l"), ("mean", True))
        targets = page._region_targets(selection)
        assert [target.label for target in targets] == [result.inspection.path for result in results]
        for target, result in zip(targets, results):
            snapshot = target.load()
            kept = [np.flatnonzero((values >= low) & (values <= high))
                    for (_name, values), (_axis, (low, high)) in zip(result.axes, bounds)]
            expected = np.asarray(result.intensity, dtype=float)[np.ix_(*kept)].mean(axis=2)
            np.testing.assert_allclose(snapshot.values, expected, rtol=1e-6)
            replayed = load_snapshot(target.reference, bundle_root=tmp_path)
            np.testing.assert_allclose(replayed.values, snapshot.values, rtol=0)
    finally:
        dispose(page, qapp)


def test_e6_a_real_batch_keeps_the_mean_mode_when_the_page_draws_a_plane_mid_run(qapp, tmp_path):
    from xdart.gui.tabs.rsm.display import rsm_slice_normals

    page, _axes, results = _page(tmp_path)
    try:
        catalog(page, qapp)
        page.browser.clear_result_selection()
        page.tools.page_tool("fit2d").click()
        settle(page, qapp)
        window = page._tool_windows["fit2d"]
        _wait(qapp, page, window)
        admitted = dict(window.selection())
        assert admitted.get("mean") is True
        window.batch_btn.click()
        assert window.batch_btn.text() == "Stop", window.status.text()
        values = page._viewers[results[-1].inspection.path][1]
        normal = next(name for name, index in rsm_slice_normals(values).items() if index == 2)
        page._step_slice(normal, 21)
        _wait(qapp, page, window, limit=120)
        receipt = window.host.held_receipt
        assert receipt is not None, window.status.text()
        assert [(row.label, row.ok) for row in window.host.outcomes] == [
            (result.inspection.path, True) for result in results]
        assert all(dict(binding.key.selection).get("mean") is True for _, binding in receipt.bound)
        assert all(dict(binding.key.selection)["bounds"] == admitted["bounds"] for _, binding in receipt.bound)
        assert "mean" not in dict(window.selection()), "the pending page plane is applied after the run"
    finally:
        dispose(page, qapp)


def test_d3_the_3d_viewer_of_a_page_mounted_3d_fit_closes_with_the_page(qapp, tmp_path):
    page, _axes_, _results = _page(tmp_path)
    closed = False
    try:
        page.tools.page_tool("fit3d").click()
        settle(page, qapp)
        window = page._tool_windows["fit3d"]
        _wait(qapp, page, window)
        window.view.page_tool("volume").click()
        qapp.processEvents()
        assert window.volume_window.isVisible()
        dispose(page, qapp)  # CLEAN, the viewer's worker included
        closed = True
    finally:
        if not closed:
            dispose(page, qapp)
