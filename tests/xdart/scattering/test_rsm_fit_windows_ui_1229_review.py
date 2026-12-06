"""RSM-FIT-WINDOWS-UI-1229: rows added after the acceptance rows were frozen, each for a defect found in self-review
(not part of the frozen set).
"""
import threading

import numpy as np

from tests.xdart.scattering.test_rsm_fit_windows_1230 import (  # noqa: F401
    _axes, _batch_payloads, _provider, _type_bounds, _volume, close, qapp, settle,
)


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
            np.testing.assert_allclose(data_view.projection.values, expected.intensity)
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
