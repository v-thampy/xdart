"""RSM-FIT-WINDOWS-UI-1229 frozen window rows (frozen on a5e0ab100 before any src edit, each run on the parent at
freeze; HANDOFF.md in the task folder). Page rows are in tests/xdart/pages/test_rsm_fit_tools_ui_1229.py.

The maintainer, 2026-12-05 (KICKOFF.txt, PICKS.md): A "the top panel Recorded Volume.. doesn't have to span the full
width … the plots should take up the full height of the window"; B "dictated by the actual x data range … same for
the 2d fit window ranges", his pick "Plots, 2-D and 3-D boxes"; C "the value of the slice range to choose below the
residual plot is clipped"; D "a button on top that shows the full 3d data volume as well as the 3d fit using the same 3d viewer",
his pick "Data and fit side by side"; E "the hk slice i see is different from what i see in the main window", his pick
"Fit main view's map now"; S "a button to toggle between a heatmap kind of plot like we have now and a surf plot", his
pick "Toggle, in this lane", rotatable as the 3D Viewer is (his 00:12:25Z question).
"""
import time

import numpy as np
import pytest
from pyqtgraph.Qt import QtCore, QtWidgets

from tests.core.test_fit_sources_1230 import rsm_payload
from tests.xdart.scattering.test_rsm_fit_windows_1230 import (  # noqa: F401
    _axes, _batch_payloads, _bounds, _provider, _spot, _type_bounds, _volume, close, qapp, settle,
)
from xrd_tools.session.display_logic import PanelKey, PanelRole

_DATA, _MODEL, _RESIDUAL = (PanelKey(PanelRole.SLICE_2D, name) for name in ("data", "model", "residual"))


def _settle(qapp, count=8):
    for _ in range(count):
        qapp.processEvents()


def _rows_box(window, payload):
    """The box in the rows as one slice per axis of ``payload``'s grid, its bins selected exactly as the fit selects
    them: what the 3D Viewer shows (RSM-3D-REGION-WINDOW-1229, his pick "The box")."""
    bounds = dict(dict(window.selection())["bounds"])
    box = []
    for name, values in payload.axes:
        values = np.asarray(values)
        bins = np.flatnonzero((values >= bounds[name][0]) & (values <= bounds[name][1]))
        box.append(slice(int(bins[0]), int(bins[-1]) + 1))
    return tuple(box)


def _coordinates(axes, name, first, last):
    axis = axes["hkl".index(name)]
    return float(axis[first]), float(axis[last])


def _spans(mask):
    """Each axis's (first, last) index holding a True, for an n-D mask."""
    spans = []
    for axis in range(mask.ndim):
        occupied = np.flatnonzero(mask.any(axis=tuple(other for other in range(mask.ndim) if other != axis)))
        spans.append((int(occupied[0]), int(occupied[-1])))
    return spans


def _finite_mean(cube):
    finite = np.isfinite(cube)
    counts = finite.sum(axis=2)
    return np.where(counts > 0, np.where(finite, cube, 0.0).sum(axis=2) / np.maximum(counts, 1), np.nan)


# ---- A: the lineout window's layout ---------------------------------------------------------------------------------

def test_a1_a2_the_recorded_volume_card_heads_the_options_and_the_plots_take_the_height(qapp, tmp_path):
    from xdart.gui.tabs.rsm.fit_windows import RSMLineoutWindow
    from xdart.gui.tabs.scattering.tool_window import OPTIONS_WIDTH
    axes = _axes((14, 16, 18))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.45, -0.6, 0.3)), name="layout_rsm.nexus")
    window = RSMLineoutWindow()
    try:
        window.show_result(payload.inspection.path, payload)
        window.show()
        settle(qapp, window)
        window.resize(1400, 1000)  # his screens (G1's size)
        _settle(qapp)
        dialog = window.fit_dialog
        assert window.layout().count() == 1 and window.layout().itemAt(0).widget() is dialog, "nothing above the plots"
        assert dialog.split._cards.itemAt(0).widget() is window.card, "the options column's first card"
        assert window.card.minimumSizeHint().width() <= OPTIONS_WIDTH and window.card.width() <= dialog.split.sizes()[0]
        top = dialog.fit_view.mapTo(window, QtCore.QPoint(0, 0)).y()
        assert top < 40, f"the plots start {top} px below the window's top"
        assert window.card.toolTip()
    finally:
        close(qapp, window)


def test_a2_the_recorded_volume_rows_lock_during_an_actual_lineout_batch(qapp, tmp_path):
    from xdart.gui.tabs.rsm.fit_windows import RSMLineoutWindow

    axes = _axes((36, 16, 18))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.45, -0.6, 0.3)))
    window = RSMLineoutWindow()
    try:
        window.configure_batch(lambda selection: (window.current(),))
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        window.fit_dialog.batch_btn.click()
        assert window.fit_dialog.batch_btn.text() == "Stop", window.fit_dialog.status.text()
        assert all(not row.editor.isEnabled() for row in window.rows.values())
        settle(qapp, window)
        assert all(row.editor.isEnabled() for row in window.rows.values())
        assert window.host.held_receipt is not None
    finally:
        close(qapp, window)


def test_b1_lineout_full_admits_each_results_own_finite_extent(qapp, tmp_path):
    from xdart.gui.analysis.snapshot_fit_host import FitTarget
    from xdart.gui.tabs.rsm.fit_windows import RSMLineoutWindow
    from xrd_tools.analysis.fit_snapshot import FitInputKey
    from xrd_tools.analysis.fit_sources import rsm_lineout_snapshot

    axes = _axes((100, 16, 18))
    payloads = []
    for number, centre in enumerate((-1.0, 1.0)):
        data = _volume(axes, (centre, -0.6, 0.3), widths=(0.14, 0.4, 0.35))
        data[np.abs(axes[0] - centre) > 0.65] = np.nan
        payloads.append(rsm_payload(tmp_path, axes, data, name=f"lineout{number}_rsm.nexus"))

    def targets(selection):
        chosen = dict(selection)

        def target(payload):
            path = payload.inspection.path
            key = FitInputKey(path, path, payload.result_fingerprint, 1, selection=selection)
            return FitTarget(path, lambda: rsm_lineout_snapshot(
                payload, key, axis=chosen["axis"], centre=chosen["centre"], width=chosen["width"]))

        return tuple(target(payload) for payload in payloads)

    window = RSMLineoutWindow()
    try:
        window.configure_batch(targets)
        window.show_result(payloads[0].inspection.path, payloads[0])
        settle(qapp, window)
        window.fit_dialog.batch_btn.click()
        settle(qapp, window)
        receipt = window.host.held_receipt
        assert receipt is not None, window.fit_dialog.status.text()
        assert [row.ok for row in window.host.outcomes] == [True, True]
        np.testing.assert_allclose([row.params["center_0"] for row in window.host.outcomes], (-1.0, 1.0), atol=0.04)
        assert dict(receipt.request.settings)["fit_bounds"] is None, "Full is resolved on each target, not frozen"
        assert dict(receipt.request.export_settings)["fit_bounds"] is None
    finally:
        close(qapp, window)


# ---- B4: the region boxes start at the data --------------------------------------------------------------------------

def _slanted(axes):
    """Data inside h bins 4–24 and k bins 6 to 14 + l // 3: each l plane's k extent differs from the volume's."""
    data = _volume(axes, (0.3, -0.2, 0.4))
    h, k, l = np.meshgrid(*(np.arange(axis.size) for axis in axes), indexing="ij")
    data[(h < 4) | (h > 24) | (k < 6) | (k > 14 + l // 3)] = np.nan
    return data


def test_b4_a_2d_brightest_spot_box_is_the_planes_finite_extent(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((30, 32, 34))
    payload = rsm_payload(tmp_path, axes, _slanted(axes))
    window = RegionFitWindow(ndim=2)
    try:
        window.rows["start"].editor.setCurrentText("Brightest spot")
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        index = int(window.rows["index"].editor.text())
        assert index == _spot(payload.intensity)[2]
        (h0, h1), (k0, k1) = _spans(np.isfinite(np.asarray(payload.intensity)[:, :, index]))
        bounds = _bounds(window)
        assert bounds["h"] == _coordinates(axes, "h", h0, h1) and bounds["k"] == _coordinates(axes, "k", k0, k1)
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
    finally:
        close(qapp, window)


def test_b4_a_2d_main_view_box_is_the_views_ranges_trimmed_to_the_planes_data(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((30, 32, 34))
    payload = rsm_payload(tmp_path, axes, _slanted(axes))
    window = RegionFitWindow(ndim=2)
    try:
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        view = (("h", _coordinates(axes, "h", 1, 28)), ("k", _coordinates(axes, "k", 2, 30)),
                ("l", _coordinates(axes, "l", 0, 33)))
        window.set_main_view(view, indices=(5, 6, 9))  # no mode given: the page's Single plane
        window.rows["start"].editor.setCurrentText("Main view")
        settle(qapp, window)
        assert int(window.rows["index"].editor.text()) == 9
        bounds = _bounds(window)
        assert bounds["h"] == _coordinates(axes, "h", 4, 24) and bounds["k"] == _coordinates(axes, "k", 6, 17)
        empty = {**dict(view), "h": _coordinates(axes, "h", 26, 29)}
        window.set_main_view(tuple(empty.items()), indices=(5, 6, 9))
        settle(qapp, window)
        assert _bounds(window) == empty
        window.fit()
        settle(qapp, window)
        assert window.outcome is None and window.status.text().startswith("FIT_INPUT_EMPTY")
    finally:
        close(qapp, window)


def test_b4_a_3d_brightest_spot_cube_is_trimmed_to_its_voxels_with_data(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((47, 49, 51))  # over the cap: the 46-bin cube about the spot
    data = _volume(axes, (0.15, -0.2, 0.1))
    data[:3] = np.nan
    data[:, :10] = np.nan
    data[:, 31:] = np.nan
    payload = rsm_payload(tmp_path, axes, data)
    window = RegionFitWindow(ndim=3)
    try:
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        spot = _spot(payload.intensity)
        cube = [int(np.clip(np.floor(index - 23 + 0.5), 0, axis.size - 46)) for index, axis in zip(spot, axes)]
        block = np.isfinite(np.asarray(payload.intensity)[tuple(slice(first, first + 46) for first in cube)])
        bounds = _bounds(window)
        for name, first, (low, high) in zip("hkl", cube, _spans(block)):
            assert bounds[name] == _coordinates(axes, name, first + low, first + high), name
        assert bounds["k"] == _coordinates(axes, "k", 10, 30)
    finally:
        close(qapp, window)


def test_b4_a_3d_main_view_is_trimmed_to_its_data_before_the_cap(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((47, 49, 51))
    data = _volume(axes, (0.15, -0.2, 0.1))
    data[:5] = np.nan
    data[:, :8] = np.nan
    data[:, :, 45:] = np.nan  # 42 x 41 x 45 bins with data: under the cap
    payload = rsm_payload(tmp_path, axes, data)
    window = RegionFitWindow(ndim=3)
    try:
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        whole = tuple((name, _coordinates(axes, name, 0, axis.size - 1)) for name, axis in zip("hkl", axes))
        window.set_main_view(whole, indices=(1, 2, 3))
        window.rows["start"].editor.setCurrentText("Main view")
        settle(qapp, window)
        bounds = _bounds(window)
        assert bounds == {"h": _coordinates(axes, "h", 5, 46), "k": _coordinates(axes, "k", 8, 48),
                          "l": _coordinates(axes, "l", 0, 44)}
        assert "POINT_LIMIT" not in window.status.text()
    finally:
        close(qapp, window)


# ---- C: the 3-D window's slice fields --------------------------------------------------------------------------------

@pytest.mark.parametrize("larger_font", [False, True])
def test_c1_each_3d_slice_field_is_wide_enough_for_its_values(qapp, tmp_path, larger_font):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((20, 22, 24))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.15, -0.2, 0.1)))
    window = RegionFitWindow(ndim=3)
    try:
        window.show_result(payload.inspection.path, payload)
        window.show()
        settle(qapp, window)
        for key in (_DATA, _MODEL, _RESIDUAL):
            selector = window.view.keyed_panel(key).selector
            assert selector.count() > 1 and not selector.isHidden()
            if larger_font:
                font = selector.font()
                font.setPixelSize(28)
                selector.setFont(font)
                _settle(qapp)
            metrics = selector.fontMetrics()
            widest = max(metrics.horizontalAdvance(selector.itemText(i)) for i in range(selector.count()))
            option = QtWidgets.QStyleOptionComboBox()
            selector.initStyleOption(option)
            field = selector.style().subControlRect(QtWidgets.QStyle.ComplexControl.CC_ComboBox, option,
                                                    QtWidgets.QStyle.SubControl.SC_ComboBoxEditField, selector)
            assert field.width() >= widest, (key.instance, field.width(), widest)
    finally:
        close(qapp, window)


def test_c2_guard_the_footer_and_source_card_frame_fields_keep_five_glyphs(qapp):
    from xdart.gui.tabs.scattering.shell_widgets import CompactFrameSelector, FrameNavigator
    navigator = FrameNavigator()
    for selector in (CompactFrameSelector(), navigator.selector):
        five = selector.width()
        selector.addItem("-1.91489")
        selector.addItem("12345678")
        qapp.processEvents()
        assert selector.width() == five
    navigator.deleteLater()


# ---- D: the 3D Viewer beside the fit ---------------------------------------------------------------------------------

def test_d1_d3_the_3d_viewer_shows_the_box_beside_the_fitted_model(qapp, tmp_path):
    from tests.xdart.scattering.test_volume_view import _settled
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((20, 22, 24))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.15, -0.2, 0.1)))
    window = RegionFitWindow(ndim=3)
    try:
        window.show_result(payload.inspection.path, payload)
        window.show()
        settle(qapp, window)
        _type_bounds(window.range_rows["h"], (-0.7, 0.8))
        settle(qapp, window)
        button = window.view.page_tool("volume")
        assert button.text() == "3D Viewer" and button.toolTip()
        button.click()
        _settle(qapp)
        viewer = window.volume_window
        data_view, fit_view = viewer.views
        assert viewer.isVisible()
        _settled(data_view)
        # RSM-3D-REGION-WINDOW-1229 (superseded; the data side drew the whole volume): his pick "The box", the data in
        # the box in the rows, the box the panels show
        assert data_view.rgba is not None and data_view.rgba.shape[:3] == np.asarray(window.host.snapshot.values).shape
        np.testing.assert_array_equal(data_view.projection.values, payload.intensity[_rows_box(window, payload)])
        assert fit_view.projection is None, "no fit shown yet"
        window.fit()
        settle(qapp, window)
        _settle(qapp)
        _settled(data_view)
        _settled(fit_view)
        assert window.outcome is not None, window.status.text()
        assert fit_view.rgba is not None and fit_view.rgba.shape[:3] == np.asarray(window.host.snapshot.values).shape
        assert fit_view.rgba.shape == data_view.rgba.shape, "both sides draw the box"
        for drawn, axis in zip(fit_view.projection.axes, window.host.snapshot.axes):
            np.testing.assert_array_equal(drawn, axis.values)
        np.testing.assert_allclose(fit_view.projection.values, window.outcome.model(), rtol=1e-6)
        kept = window.outcome
        _type_bounds(window.range_rows["h"], (-0.65, 0.55))
        settle(qapp, window)
        # RSM-RANGES-FROM-VIEW-1229 (superseded in the freeze; it asserted the fit side cleared): his pick "Keep for
        # every box edit" keeps the fit until Fit current, and the 3D Viewer keeps drawing its model
        _settled(data_view)
        _settled(fit_view)
        assert window.outcome is kept and fit_view.projection is not None
        # RSM-3D-REGION-WINDOW-1229: the kept model on the new box's frame (his pick "The box in the rows"); this box
        # lies inside the fitted one, so every voxel of the frame holds the model
        fitted_h, frame_h = window.host.shown_snapshot.axes[0].values, fit_view.projection.axes[0]
        assert np.isin(frame_h, fitted_h).all() and frame_h.size < fitted_h.size
        np.testing.assert_allclose(fit_view.projection.values, kept.model()[np.isin(fitted_h, frame_h)], rtol=1e-6)
        window.fit()
        settle(qapp, window)
        _settled(fit_view)
        assert window.outcome is not None and window.outcome is not kept, window.status.text()
        np.testing.assert_allclose(fit_view.projection.values, window.outcome.model(), rtol=1e-6)
        window.release()  # the region window closing: its volumes go with it
        _settle(qapp)
        assert not viewer.isVisible() and data_view.projection is None and fit_view.projection is None
    finally:
        close(qapp, window)


def test_d1_the_comparison_uses_the_result_that_fit_all_actually_shows(qapp, tmp_path):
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
        data_view, fit_view = window.volume_window.views
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
        window.batch_btn.click()
        settle(qapp, window, limit=120)
        assert window.host.snapshot.key.result_identity == second.inspection.path
        assert [outcome.ok for outcome in window.host.outcomes] == [True, True, False]
        _settled(data_view)
        _settled(fit_view)
        # RSM-3D-REGION-WINDOW-1229 (superseded; it compared the whole volume): his pick "The box", the box in the rows
        # on the grid of the result Fit all shows
        np.testing.assert_allclose(data_view.projection.values, second.intensity[_rows_box(window, second)])
        np.testing.assert_allclose(fit_view.projection.values, window.outcome.model(), rtol=1e-6)
        window.show_result(second.inspection.path, second)
        settle(qapp, window)
        assert fit_view.projection is None
        np.testing.assert_allclose(data_view.projection.values, second.intensity[_rows_box(window, second)])
    finally:
        close(qapp, window)


@pytest.mark.parametrize("side", ["data", "fit"])
def test_d3_closing_mid_draw_waits_for_the_viewer_then_is_clean(qapp, tmp_path, monkeypatch, side):
    from tests.xdart.scattering.test_volume_view import _held, _settled
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    from xdart.gui.pages.values import PageCleanup
    held = _held(monkeypatch) if side == "data" else None
    axes = _axes((20, 22, 24))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.15, -0.2, 0.1)))
    window = RegionFitWindow(ndim=3)
    try:
        window.show_result(payload.inspection.path, payload)
        window.show()
        settle(qapp, window)
        window.view.page_tool("volume").click()
        if side == "fit":
            settle(qapp, window)
            _settled(window.volume_window.views[0])
            held = _held(monkeypatch)
            window.fit()
        deadline = time.monotonic() + 20
        while not held.computed.is_set() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert held.computed.is_set()
        if side == "fit":
            assert window.outcome is not None, window.status.text()
        window.release()
        assert window.shutdown().status is PageCleanup.PENDING
        held.release.set()
        deadline, receipt = time.monotonic() + 20, window.shutdown()
        while receipt.status is PageCleanup.PENDING and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
            receipt = window.shutdown()
        assert receipt.status is PageCleanup.CLEAN
    finally:
        if held is not None:
            held.release.set()
        close(qapp, window)


# ---- E: the 2-D window fits the main view's map ----------------------------------------------------------------------

def test_e1_the_2d_window_starts_at_the_main_view_and_the_3d_at_the_brightest_spot(qapp):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    for ndim, start in ((2, "Main view"), (3, "Brightest spot")):
        window = RegionFitWindow(ndim=ndim)
        try:
            assert window.rows["start"].current_value() == start, ndim
            assert window.rows["start"].toolTip() or window.rows["start"].editor.toolTip()
        finally:
            window.deleteLater()
            qapp.processEvents()


def _streak(axes):
    """A peak whose footprint (finite voxels) changes along l, as recorded coverage does."""
    data = _volume(axes, (0.2, -0.3, 0.1))
    h, k, l = np.meshgrid(*(np.arange(axis.size) for axis in axes), indexing="ij")
    data[(k > 19 + l // 4) | (h < 3)] = np.nan
    # One bright reflection dominates the selected plane but not the mean over many planes.
    x, y = np.meshgrid(*axes[:2], indexing="ij")
    data[:, :, 9] += 350 * np.exp(-0.5 * (((x + 0.85) / 0.22) ** 2 + ((y - 0.65) / 0.28) ** 2))
    return data


def test_e3_main_view_in_mean_over_range_fits_the_pages_mean_map(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((24, 26, 20))
    payload = rsm_payload(tmp_path, axes, _streak(axes))
    window = RegionFitWindow(ndim=2)
    try:
        window.rows["start"].editor.setCurrentText("Main view")  # chosen, so this row pins E3, not E1's default
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        view = (("h", _coordinates(axes, "h", 2, 21)), ("k", _coordinates(axes, "k", 1, 24)),
                ("l", _coordinates(axes, "l", 3, 16)))
        window.set_main_view(view, indices=(4, 5, 9), mean=True)
        settle(qapp, window)
        selection = dict(window.selection())
        assert selection.get("mean") is True and selection["plane"] == "l" and "coordinate" not in selection
        assert dict(selection["bounds"])["l"] == _coordinates(axes, "l", 3, 16)
        assert window.range_rows["l"].isEnabled() and not window.rows["index"].isEnabled()
        mean = _finite_mean(np.asarray(payload.intensity, dtype=float)[2:22, 1:25, 3:17])
        (h0, h1), (k0, k1) = _spans(np.isfinite(mean))  # the box starts at the mean map's data (B4)
        expected = mean[h0:h1 + 1, k0:k1 + 1]
        bounds = dict(selection["bounds"])
        assert bounds["h"] == _coordinates(axes, "h", 2 + h0, 2 + h1)
        assert bounds["k"] == _coordinates(axes, "k", 1 + k0, 1 + k1)
        snapshot = window.current().load()
        np.testing.assert_allclose(np.asarray(snapshot.values, dtype=float), expected, rtol=1e-6, equal_nan=True)
        local = _spot(expected)  # the first seed: the brightest spot of the map fitted
        plane = np.asarray(payload.intensity)[2 + h0:3 + h1, 1 + k0:2 + k1, 9]
        assert _spot(plane) != local, "the seed oracle distinguishes the plane from the mean"
        seed = window.export_settings()["seeds"][0]
        assert seed[1] == pytest.approx((float(axes[0][2 + h0 + local[0]]), float(axes[1][1 + k0 + local[1]])))
        assert "mean" in window.status.text().lower()
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
        fitted = window.outcome
        window.set_main_view(view, indices=(4, 5, 10), mean=True)
        settle(qapp, window)
        assert window.outcome is fitted, "a mean has no current normal index"
        window.set_main_view(view, indices=(4, 5, 9), mean=False)  # the page in Single plane: its plane, as before
        settle(qapp, window)
        selection = dict(window.selection())
        assert "mean" not in selection and selection["coordinate"] == float(axes[2][9])
        assert window.rows["index"].isEnabled() and not window.range_rows["l"].isEnabled()
        assert int(window.rows["index"].editor.text()) == 9
    finally:
        close(qapp, window)


def test_e3_with_no_view_yet_main_view_averages_the_whole_normal(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((24, 26, 20))
    payload = rsm_payload(tmp_path, axes, _streak(axes))
    window = RegionFitWindow(ndim=2)
    try:
        window.rows["start"].editor.setCurrentText("Main view")
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        selection = dict(window.selection())
        assert selection.get("mean") is True
        assert dict(selection["bounds"])["l"] == _coordinates(axes, "l", 0, axes[2].size - 1)
        assert "no view" in window.status.text()
    finally:
        close(qapp, window)


# ---- S: the Surface toggle -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("ndim", [2, 3])
def test_s_the_surface_toggle_draws_the_panels_data_and_fit_as_a_surface_and_back(qapp, tmp_path, ndim):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((20, 22, 24))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.15, -0.2, 0.1)))
    window = RegionFitWindow(ndim=ndim)
    try:
        window.show_result(payload.inspection.path, payload)
        window.show()
        settle(qapp, window)
        view = window.view
        toggle = view.surface_toggle  # the owner's own top-bar toggle
        assert toggle.isVisibleTo(window) and toggle.toolTip() and not toggle.isChecked()
        toggle.click()
        _settle(qapp)
        state = view.keyed_projection
        assert state.surface is True and state.surface_panels == (_DATA, _MODEL) and toggle.isChecked()
        panel = view.keyed_surface
        assert panel.container.isVisibleTo(window) and not view.keyed_panel(_DATA).container.isVisibleTo(window)
        surface = panel.view
        assert surface.mesh is not None and surface.mesh.wire is None, "no fit has been drawn"
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
        state = view.keyed_projection
        assert state.surface is True and toggle.isChecked()
        np.testing.assert_array_equal(surface.projection.data, state.panel(_DATA).image)
        np.testing.assert_array_equal(surface.projection.mesh, state.panel(_MODEL).image)
        assert surface.mesh is not None and surface.gl is None  # offscreen: no GL widget, the mesh still computed
        assert surface.toolTip()  # how to rotate, zoom and pan
        view.log_scale.click()  # the top bar's Log reaches the surface through the projection
        _settle(qapp)
        assert view.keyed_projection.log_scale and surface.projection.log_scale
        if ndim == 3:
            before = view.keyed_projection.panel(_DATA).index
            panel.navigator.step(1)
            _settle(qapp)
            assert view.keyed_projection.panel(_DATA).index == before + 1
            np.testing.assert_array_equal(surface.projection.data, view.keyed_projection.panel(_DATA).image)
        new = rsm_payload(tmp_path, axes, _volume(axes, (0.5, 0.2, 0.3)), name="changed_rsm.nexus")
        window.show_result(new.inspection.path, new)
        settle(qapp, window)
        assert view.keyed_projection.surface is True and toggle.isChecked()
        assert surface.mesh is not None and surface.mesh.wire is None, "the previous result's model is gone"
        np.testing.assert_array_equal(surface.projection.data, view.keyed_projection.panel(_DATA).image)
        toggle.click()
        _settle(qapp)
        assert view.keyed_projection.surface is False and not panel.container.isVisibleTo(window)
        assert view.keyed_panel(_DATA).container.isVisibleTo(window)
    finally:
        close(qapp, window)


def test_s_a_keyed_layout_without_surface_panels_offers_no_surface_toggle(qapp):
    from xdart.gui.tabs.scattering.scientific_view import ScientificView
    from xdart.gui.tabs.scattering.shell_values import AxisProjection, KeyedImageProjection, KeyedPanelsProjection
    view = ScientificView()
    try:
        axis = AxisProjection(np.arange(4.0), "h", "r.l.u.")
        panel = KeyedImageProjection(_DATA, "Data", np.ones((4, 4)), axis, axis, 0, (), navigation=False)
        view.reconcile_keyed(KeyedPanelsProjection(((_DATA,),), (panel,)))
        view.show()
        _settle(qapp)
        toggle = getattr(view, "surface_toggle", None)  # a guard: true of the parent, and of every other keyed host
        assert toggle is None or toggle.isHidden()
        state = view.keyed_projection
        assert getattr(state, "surface", False) is False and getattr(state, "surface_panels", None) is None
    finally:
        view.deleteLater()
        qapp.processEvents()
