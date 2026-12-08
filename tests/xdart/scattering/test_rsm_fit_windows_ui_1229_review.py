"""RSM-FIT-WINDOWS-UI-1229: rows added after the acceptance rows were frozen, each for a defect found in review
(not part of the frozen set).
"""
from pathlib import Path
import threading
import time

import numpy as np

from tests.core.test_fit_sources_1230 import rsm_payload
from tests.xdart.scattering.test_rsm_fit_windows_1230 import (  # noqa: F401
    _axes, _batch_payloads, _provider, _type_bounds, _volume, close, qapp, settle,
)
from tests.xdart.scattering.test_rsm_fit_windows_ui_1229 import _rows_box


def test_b1_a_typed_lineout_batch_range_keeps_its_coordinates_across_sparse_results(qapp, tmp_path):
    from tests.core.test_fit_sources_1230 import rsm_payload
    from tests.xdart.pages.test_rsm_fit_host import catalog, dispose
    from tests.xdart.pages.test_rsm_page import _Status
    from xdart.gui.pages.services import empty_host_services
    from xdart.gui.tabs.rsm.page import RSMPage

    axes = _axes((100, 16, 18))
    page = RSMPage(empty_host_services(_Status()))
    try:
        page.set_field("project_root", str(tmp_path))
        for number, centre in enumerate((-1.0, 1.0)):
            data = _volume(axes, (centre, -0.6, 0.3), widths=(0.14, 0.4, 0.35))
            data[np.abs(axes[0] - centre) > 0.65] = np.nan
            payload = rsm_payload(tmp_path, axes, data, name=f"sparse{number}_rsm.nexus")
            page._add_result(payload.inspection.path, payload, show=(number == 0))
        catalog(page, qapp)
        page.browser.clear_result_selection()
        page.tools.page_tool("lineout").click()
        window = page._tool_windows["lineout"]
        settle(qapp, window)
        dialog = window.fit_dialog
        dialog.full_btn.click()
        _type_bounds(dialog.range_row, (-1.5, 1.5))
        dialog.batch_btn.click()
        settle(qapp, window)
        receipt = window.host.held_receipt
        assert receipt is not None, dialog.status.text()
        assert [row.ok for row in window.host.outcomes] == [True, True]
        np.testing.assert_allclose([row.params["center_0"] for row in window.host.outcomes], (-1, 1), atol=0.04)
        assert dict(receipt.request.settings)["fit_bounds"] == (-1.5, 1.5)
        assert dict(receipt.request.export_settings)["fit_bounds"] == (-1.5, 1.5)
        assert [row.text() for row in dialog.range_row.editors] == ["-1.5", "1.5"]
    finally:
        dispose(page, qapp)


def _set_display_bounds(view, bounds):
    for editor, bound in zip(view.axis_ranges[0].editors, bounds, strict=True):
        editor.selectAll()
        editor.insert(str(bound))
        editor.editingFinished.emit()


def test_d1_the_3d_viewer_reads_a_result_again_after_showing_another(qapp, tmp_path):
    """D, self-review: a result's volume the 3D Viewer read for a Fit all, let go when the viewer showed the window's
    own result, is read again when the next Fit all shows that result; the read is never taken as already shown, which
    left the data side saying it was reading."""
    from tests.xdart.scattering.test_volume_view import _settled
    from xdart.gui.analysis.region_fit_window import RegionFitWindow

    payloads = _batch_payloads(tmp_path)
    first, second = (payload for payload, _centre in payloads[:2])
    window = RegionFitWindow(ndim=3)
    try:
        window.configure_batch(_provider(payloads), source_root=tmp_path)
        window.show_result(first.inspection.path, first)
        window.show()
        settle(qapp, window)
        for name, centre in zip("hkl", payloads[0][1]):
            _type_bounds(window.range_rows[name], (centre - 0.8, centre + 0.8))
        settle(qapp, window)
        window.view.page_tool("volume").click()
        data_view, _fit_view = window.volume_window.views
        window.fit()
        settle(qapp, window)
        for expected in (second, first, second):  # Fit all ends on the second result; Fit current shows the first
            if expected is first:
                window.fit()
            else:
                window.batch_btn.click()
            settle(qapp, window, limit=120)
            assert window.host.snapshot.key.result_identity == expected.inspection.path, window.status.text()
            _settled(data_view)
            assert data_view.projection is not None, data_view.notice.text()
            # RSM-3D-REGION-WINDOW-1229 (superseded; the whole volume): his pick "The box", the box in the rows
            np.testing.assert_allclose(data_view.projection.values, expected.intensity[_rows_box(window, expected)])
    finally:
        close(qapp, window)


def test_e7_read_and_fit_reuse_the_worker_built_mean(qapp, tmp_path, monkeypatch):
    from tests.xdart.pages.test_rsm_fit_tools_ui_1229 import _page, _wait, dispose
    from xrd_tools.session import rsm_viewer_model

    mean_calls = []
    real_mean = rsm_viewer_model.finite_mean_map

    def observe_mean(intensity, normal):
        mean_calls.append(threading.get_ident())
        return real_mean(intensity, normal)

    monkeypatch.setattr(rsm_viewer_model, 'finite_mean_map', observe_mean)
    gui_thread = threading.get_ident()
    page, axes, _results = _page(tmp_path)
    try:
        page.tools.page_tool('fit2d').click()
        window = page._tool_windows['fit2d']
        h, k, l = axes
        narrowed = ((float(h[0]), float(h[-1])), (float(k[0]), float(k[-1])), (float(l[3]), float(l[-4])))
        for expected_calls, bounds in enumerate((None, narrowed), start=1):
            if bounds is not None:
                page._display_ranges_changed(bounds)
            _wait(qapp, page, window)
            assert len(mean_calls) == expected_calls and gui_thread not in mean_calls
            window.fit_button.click()
            _wait(qapp, page, window)
            assert window.outcome is not None, window.status.text()
            assert len(mean_calls) == expected_calls and gui_thread not in mean_calls
    finally:
        dispose(page, qapp)


def test_e3_single_plane_follows_a_one_bin_main_view(qapp, tmp_path):
    from tests.xdart.pages.test_rsm_fit_tools_ui_1229 import _drawn_hk, _page, _RANGES, _wait, dispose

    page, axes, results = _page(tmp_path)
    try:
        bound = float(axes[2][21])
        page._display_ranges_changed((*_RANGES[:2], (bound, bound)))
        page.tools.page_tool('fit2d').click()
        window = page._tool_windows['fit2d']
        _wait(qapp, page, window)
        assert dict(window.selection())['mean'] is True

        page.view._show_plot_options()
        page._map_choice.setCurrentText('Single plane')
        page.view.plot_options_dialog.accept_button.click()
        _wait(qapp, page, window)
        values = page._viewers[results[-1].inspection.path][1]
        assert not window.range_rows['l'].isEnabled() and window.rows['index'].isEnabled()
        assert window.host.snapshot is not None, window.status.text()
        assert dict(window.host.snapshot.key.selection)['coordinate'] == bound
        np.testing.assert_allclose(window.host.snapshot.values, _drawn_hk(page, values).image.T, equal_nan=True)
        window.fit_button.click()
        _wait(qapp, page, window)
        assert window.outcome is not None, window.status.text()
    finally:
        dispose(page, qapp)


def test_d1_both_sides_drop_stale_draws_when_the_fitted_source_changes(qapp, tmp_path, monkeypatch):
    from tests.xdart.scattering.test_volume_view import _held
    from xdart.gui.analysis.region_fit_window import RegionFitWindow

    axes = _axes((20, 22, 24))
    centre = (0.15, -0.2, 0.1)
    first_dir, second_dir = tmp_path / 'a', tmp_path / 'b'
    first_dir.mkdir()
    second_dir.mkdir()
    # The two results deliberately have the same title and grid.
    first = rsm_payload(first_dir, axes, _volume(axes, centre))
    second = rsm_payload(second_dir, axes, _volume(axes, centre, height=100.0))
    admitted = {second.inspection.path: second}
    window = RegionFitWindow(ndim=3)
    held = None
    try:
        window.use_payloads(admitted.get)
        window.configure_batch(_provider(((first, centre), (second, centre))), source_root=tmp_path)
        window.show_result(first.inspection.path, first)
        window.show()
        settle(qapp, window)
        window.view.page_tool('volume').click()
        window.fit_button.click()
        settle(qapp, window)
        data_view, fit_view = window.volume_window.views
        assert all(view.rgba is not None for view in (data_view, fit_view))
        # RSM-3D-REGION-WINDOW-1229 (superseded; each side had its own controls): his pick "One shared scale", one
        # Display ranges card and one intensity row, the data side's, for both sides
        _set_display_bounds(data_view, (0, 1))
        data_view.intensity.set_absolute_limits(5, 20)
        settle(qapp, window)
        old_data, old_fit = data_view.projection, fit_view.projection

        held = _held(monkeypatch)
        window.batch_btn.click()
        deadline = time.monotonic() + 20
        while data_view.projection is old_data and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert window.host.snapshot.key.result_identity == second.inspection.path
        assert np.shares_memory(data_view.projection.values, second.intensity)
        assert fit_view.projection is not old_fit
        # the fit side draws after the data side, on its scale: it waits, showing nothing stale
        assert data_view.computing and not fit_view.computing and "Drawing" in fit_view.notice.text()
        assert data_view.rgba is None and fit_view.rgba is None
        assert not any(editor.text() for editor in data_view.axis_ranges[0].editors)
        held.release.set()
        settle(qapp, window)
        for view in (data_view, fit_view):
            assert view.rgba is not None and view.intensity.autoscale.isChecked()
    finally:
        if held is not None:
            held.release.set()
        close(qapp, window)


def test_d1_refitting_the_same_grid_keeps_the_fit_display_controls(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    from xrd_tools.rsm.volume_render import volume_rgba

    axes = _axes((20, 22, 24))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.15, -0.2, 0.1)))
    window = RegionFitWindow(ndim=3)
    try:
        window.show_result(payload.inspection.path, payload)
        window.show()
        settle(qapp, window)
        window.view.page_tool('volume').click()
        window.fit_button.click()
        settle(qapp, window)
        data_view, fit_view = window.volume_window.views
        first_fit = fit_view.projection
        first_data = data_view.projection
        assert first_fit is not None, window.status.text()
        h = first_fit.axes[0]
        low, high = h[3], h[-4]
        bounds = tuple(map(str, (low, high)))
        # RSM-3D-REGION-WINDOW-1229 (superseded; the fit side had its own controls): his pick "One shared scale", the
        # data side's Display ranges and intensity draw both sides, and a refit on the same grid keeps them
        _set_display_bounds(data_view, bounds)
        data_view.intensity.set_absolute_limits(5, 20)
        settle(qapp, window)
        assert tuple(editor.text() for editor in data_view.axis_ranges[0].editors) == bounds
        assert data_view.intensity.values() == (5, 20) and not data_view.intensity.autoscale.isChecked()
        assert fit_view.intensity.values() == (5, 20) and not fit_view.intensity.autoscale.isChecked()
        np.testing.assert_array_equal(fit_view.rgba, volume_rgba(first_fit.values[3:-3], levels=(5, 20)))

        window.fit_button.click()
        settle(qapp, window)
        assert fit_view.projection is not first_fit and data_view.projection is first_data
        np.testing.assert_array_equal(fit_view.projection.axes[0], h)
        assert tuple(editor.text() for editor in data_view.axis_ranges[0].editors) == bounds
        assert fit_view.intensity.values() == (5, 20) and not fit_view.intensity.autoscale.isChecked()
        np.testing.assert_array_equal(fit_view.rgba,
                                      volume_rgba(fit_view.projection.values[3:-3], levels=(5, 20)))
    finally:
        close(qapp, window)


def test_d1_a_failed_source_is_read_again_after_showing_a_resident_result(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow

    payloads = _batch_payloads(tmp_path)
    first, second = (payload for payload, _centre in payloads[:2])
    source = Path(second.inspection.path)
    moved = source.with_suffix('.moved')
    window = RegionFitWindow(ndim=3)
    try:
        window.configure_batch(_provider(payloads), source_root=tmp_path)
        window.show_result(first.inspection.path, first)
        window.show()
        settle(qapp, window)
        for name, centre in zip('hkl', payloads[0][1]):
            _type_bounds(window.range_rows[name], (centre - 0.8, centre + 0.8))
        settle(qapp, window)
        window.view.page_tool('volume').click()
        data_view, fit_view = window.volume_window.views
        source.rename(moved)
        window.batch_btn.click()
        settle(qapp, window, limit=120)
        assert window.host.snapshot.key.result_identity == second.inspection.path
        assert 'VOLUME_SOURCE_UNAVAILABLE' in data_view.notice.text()
        assert all(view.projection is None and view.rgba is None for view in (data_view, fit_view))

        window.fit_button.click()
        settle(qapp, window)
        assert data_view.projection is not None and fit_view.rgba is not None
        moved.rename(source)
        window.batch_btn.click()
        settle(qapp, window, limit=120)
        assert window.host.snapshot.key.result_identity == second.inspection.path
        assert data_view.projection is not None, data_view.notice.text()
        # RSM-3D-REGION-WINDOW-1229 (superseded; the whole volume): his pick "The box", the box in the rows
        np.testing.assert_allclose(data_view.projection.values, second.intensity[_rows_box(window, second)])
    finally:
        if moved.exists():
            moved.rename(source)
        close(qapp, window)
