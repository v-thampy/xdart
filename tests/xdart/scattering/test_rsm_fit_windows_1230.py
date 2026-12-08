"""NEXT-1212-RSM-FITTING frozen GUI rows, window level (HANDOFF.md; frozen on da0efc715 before any src edit, each run
on the parent at freeze). Page-level rows (Main view from the page, the region Batch list, typed values saved with the
RSM settings) are in tests/xdart/pages/test_rsm_fit_tools_1230.py.

His picks (PICKS.md): "Brightest spot, 3-bin box"; "can i switch between the two if needed?" (Start at: Brightest spot |
Main view); "From the current fit" (region Batch); "typed per result"; "Crowded panels", "Refusal messages", "'?' option
help", "3-D profiles"; S/B in fits; xi = 1/kappa, plus HWHM.
"""
import os
from pathlib import Path
import time

import numpy as np
import pytest
from pyqtgraph.Qt import QtWidgets

from tests.core.test_fit_sources_1230 import UB, rsm_payload
from xrd_tools.analysis.fitting.region import MAX_POINTS

@pytest.fixture
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _axes(shape, lows=(-2.0, -2.0, -2.0), highs=(2.0, 2.0, 2.0)):
    """Float32-exact coordinates: an RSM result's axes come back as float32, so expectations compare exactly."""
    return tuple(np.linspace(low, high, count).astype(np.float32).astype(float)
                 for low, high, count in zip(lows, highs, shape))


def _volume(axes, centre, widths=(0.3, 0.4, 0.35), height=200.0, base=3.0, hot=None):
    grid = np.meshgrid(*axes, indexing="ij")
    data = base + 0.1 * grid[0] + height * np.exp(-0.5 * sum(((g - c) / w) ** 2
                                                              for g, c, w in zip(grid, centre, widths)))
    if hot is not None:
        data[hot] = 8.0 * height  # one hot voxel: the brightest value (plain argmax), not the brightest 3^n mean
    return data


def _spot(data):
    """The test's own copy of the brightest-spot rule (D1 pins the shared owner): the highest NaN-mean of a clipped
    3^n neighbourhood, over finite voxels with at least half their neighbourhood finite; else the brightest finite
    voxel; ties to the lowest flat index."""
    from scipy.ndimage import uniform_filter
    data = np.asarray(data, dtype=float)
    finite = np.isfinite(data)
    sums = uniform_filter(np.where(finite, data, 0.0), 3, mode="constant")
    counts = uniform_filter(finite.astype(float), 3, mode="constant")
    sizes = uniform_filter(np.ones_like(data), 3, mode="constant")
    score = np.where(finite & (counts >= sizes / 2 - 1e-9), sums / np.where(counts > 0, counts, 1.0), -np.inf)
    if not np.isfinite(score).any():
        score = np.where(finite, data, -np.inf)
    return tuple(int(i) for i in np.unravel_index(int(np.argmax(score)), data.shape))


def settle(qapp, window, limit=60):
    end = time.monotonic() + limit
    while window.active() and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(.01)
    for _ in range(5):
        qapp.processEvents()
    assert not window.active()


def close(qapp, window):
    from xdart.gui.pages.values import PageCleanup
    window.release()
    settle(qapp, window)
    assert window.shutdown().status is PageCleanup.CLEAN
    window.deleteLater()
    qapp.processEvents()


def _bounds(window):
    return dict(dict(window.selection())["bounds"])


def _count(axes, bounds):
    return [int(np.count_nonzero((a >= bounds[n][0]) & (a <= bounds[n][1]))) for n, a in zip("hkl", axes)]


def _type_bounds(row, values):
    for editor, bound in zip(row.editors, values, strict=True):
        editor.selectAll()
        editor.insert(str(bound))
    row.editors[-1].editingFinished.emit()


def _rows(window):
    return [window.table.item(row, 0).text() for row in range(window.table.rowCount())]


def _opening(window):
    from xdart.gui.tabs.scattering.tool_window import OPENING_SIZE
    available = window.screen().availableGeometry()
    return min(OPENING_SIZE[0], int(.95 * available.width())), min(OPENING_SIZE[1], int(.95 * available.height()))


# ---- D2 and G3: the lineout window ---------------------------------------------------------------------------------

def test_d2_g3_lineout_opens_at_the_brightest_spot_with_three_bin_widths_on_an_even_grid(qapp, tmp_path):
    from xdart.gui.tabs.rsm.fit_windows import RSMLineoutWindow
    axes = _axes((14, 16, 18))  # even counts: no axis midpoint is a bin centre
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.45, -0.6, 0.3), hot=(1, 2, 3)), name="even_rsm.nexus")
    window = RSMLineoutWindow()
    try:
        window.show()
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        spot = _spot(payload.intensity)
        selection = dict(window.selection())
        assert selection["axis"] == "h"
        np.testing.assert_allclose(selection["centre"], [axis[i] for axis, i in zip(axes, spot)], rtol=0, atol=1e-9)
        steps = [float(np.median(np.diff(axis))) for axis in axes]  # item 6: three times the median step
        np.testing.assert_allclose(selection["width"][1:], (3 * steps[1], 3 * steps[2]), rtol=1e-6)
        assert window.rows["center_h"].editor.text() == ""
        assert window.rows["center_h"].editor.placeholderText().startswith("Auto: brightest spot")
        assert window.rows["width_k"].editor.placeholderText().startswith("Auto: 3 bins")
        for name in ("center_h", "width_k"):
            assert window.rows[name].toolTip() or window.rows[name].editor.toolTip()  # H3
        snapshot = window.current().load()
        assert int(np.count_nonzero(snapshot.mask)) == axes[0].size  # parent: 0 available bins
        window.fit_dialog.auto_check.setChecked(False)
        window.fit_dialog.model_combo.setCurrentIndex(0)
        window.fit_dialog.fit_btn.click()
        settle(qapp, window)
        outcome = window.host.outcomes[0]
        assert outcome.ok, window.fit_dialog.status.text()
        assert outcome.params["center_0"] == pytest.approx(0.45, abs=steps[0])
        assert "sb_0" in outcome.params  # S2 through the RSM lineout: its params, trend and CSV columns
        assert "sb_0" in window.fit_dialog.trend.table()[2]
        assert (window.width(), window.height()) == _opening(window)  # G3: the shared tool-window opening size
        from xdart.gui.analysis.peak_fit_dialog import PeakFitDialog
        reference = PeakFitDialog()  # Int's own Peak Fit at the same size: the lineout's display needs no more room
        try:
            reference.set_vnext_trace(snapshot.trace_input())
            for each in (window, reference):
                each.resize(1400, 1000)  # G1's size (his screens); at the offscreen 760 px neither display fits
                each.show()
            settle(qapp, window)
            display, own = window.fit_dialog.split.widget(1), reference.split.widget(1)
            assert display.widget().minimumSizeHint().width() <= own.widget().minimumSizeHint().width()
            assert display.viewport().width() >= display.widget().width() or own.viewport().width() < own.widget().width()
        finally:
            reference.close()
            reference.deleteLater()
        window.rows["center_k"].editor.setText("0")
        window.rows["width_k"].editor.setText("0")
        window.rows["width_k"].editor.editingFinished.emit()
        settle(qapp, window)
        assert dict(window.selection())["width"][1] == 0
        assert not np.any(window.current().load().mask)
    finally:
        close(qapp, window)


# ---- D3, D4, D5: region defaults ------------------------------------------------------------------------------------

def test_d3_a_2d_window_opens_on_the_brightest_spots_plane_with_a_seed_there(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((30, 32, 34))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.6, -0.7, 0.9), hot=(2, 3, 4)))
    window = RegionFitWindow(ndim=2)
    try:
        # RSM-FIT-WINDOWS-UI-1229 (superseded default): a 2-D window opens on Main view now (his "Fit main
        # view's map now"); this row pins the Brightest spot path
        window.rows["start"].editor.setCurrentText("Brightest spot")
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        spot = _spot(payload.intensity)
        assert window.rows["plane"].current_value() == "l" and int(window.rows["index"].editor.text()) == spot[2]
        bounds = _bounds(window)
        assert bounds["h"] == (float(axes[0][0]), float(axes[0][-1]))
        assert bounds["k"] == (float(axes[1][0]), float(axes[1][-1]))
        slice_spot = _spot(payload.intensity[:, :, spot[2]])
        seed = window.export_settings()["seeds"][0]
        assert seed[1] == pytest.approx(tuple(axis[i] for axis, i in zip(axes, slice_spot)))
        assert seed[2] is None
        assert window.rows["start"].current_value() == "Brightest spot"
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
        np.testing.assert_allclose([item.value for item in window.outcome.components[0].center], (0.6, -0.7),
                                   atol=0.02)
    finally:
        close(qapp, window)


@pytest.mark.parametrize("centre", [(0.15, -0.2, 0.1), (-1.6, 0.3, 0.2)])  # middle, and near the h edge (cube clipped)
def test_d4_a_3d_window_opens_unrefused_on_the_largest_cube_within_the_cap(qapp, tmp_path, centre):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((47, 49, 51))  # 117,453 voxels: over the cap
    payload = rsm_payload(tmp_path, axes, _volume(axes, centre, hot=(40, 20, 25)))  # inside the cube either way
    window = RegionFitWindow(ndim=3)
    try:
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        assert "POINT_LIMIT" not in window.status.text()
        bounds = _bounds(window)
        assert _count(axes, bounds) == [46, 46, 46] and 46 ** 3 <= MAX_POINTS
        spot = _spot(payload.intensity)
        for name, axis, index in zip("hkl", axes, spot):
            low, high = bounds[name]
            kept = np.flatnonzero((axis >= low) & (axis <= high))
            centre_bin = np.clip(index, 22.5, axis.size - 1 - 22.5)
            assert (kept[0] + kept[-1]) / 2 == pytest.approx(centre_bin, abs=0.5)
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
        np.testing.assert_allclose([item.value for item in window.outcome.components[0].center], centre, atol=0.03)
    finally:
        close(qapp, window)


def test_d5_main_view_takes_the_pages_box_and_slice_and_a_switch_clears_the_fit(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((30, 32, 34))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.6, -0.7, 0.9)))
    window = RegionFitWindow(ndim=2)
    try:
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None and window.table.rowCount()
        view = (("h", (-1.0, 1.2)), ("k", (-1.5, 0.5)), ("l", (-2.0, 2.0)))
        window.set_main_view(view, indices=(3, 4, 25))  # the page's three slice indices; the 2-D plane takes its own
        window.rows["start"].editor.setCurrentText("Main view")
        settle(qapp, window)
        assert window.outcome is None and window.table.rowCount() == 0
        bounds = _bounds(window)
        assert bounds["h"] == (-1.0, 1.2) and bounds["k"] == (-1.5, 0.5)
        assert int(window.rows["index"].editor.text()) == 25
        window.rows["start"].editor.setCurrentText("Brightest spot")
        settle(qapp, window)
        assert int(window.rows["index"].editor.text()) == _spot(payload.intensity)[2]
        # review 1 (D3 residual): a Main view box that excludes the brightest spot seeds at the box's own brightest spot
        window.rows["start"].editor.setCurrentText("Main view")
        window.set_main_view((("h", (-2.0, 0.2)), ("k", (-1.5, 0.5)), ("l", (-2.0, 2.0))), indices=(3, 4, 24))
        settle(qapp, window)
        bounds = _bounds(window)
        inside = [np.flatnonzero((axis >= bounds[name][0]) & (axis <= bounds[name][1])) for name, axis in zip("hk", axes)]
        crop = payload.intensity[inside[0][0]:inside[0][-1] + 1, inside[1][0]:inside[1][-1] + 1, 24]
        local = _spot(crop)
        seed = window.export_settings()["seeds"][0]
        assert seed[1] == pytest.approx((axes[0][inside[0][0] + local[0]], axes[1][inside[1][0] + local[1]]))
        assert axes[0][inside[0][0] + local[0]] <= 0.2  # not the global spot (h 0.6)
    finally:
        close(qapp, window)


def test_d5_a_3d_main_view_over_the_cap_shrinks_about_its_centre_and_says_so(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((47, 49, 51))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.15, -0.2, 0.1)))
    window = RegionFitWindow(ndim=3)
    try:
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        view = tuple((name, (float(axis[0]), float(axis[-1]))) for name, axis in zip("hkl", axes))
        window.set_main_view(view)
        window.rows["start"].editor.setCurrentText("Main view")
        settle(qapp, window)
        bounds = _bounds(window)
        assert np.prod(_count(axes, bounds)) <= MAX_POINTS
        for name, axis in zip("hkl", axes):
            step = float(axis[1] - axis[0])
            assert (bounds[name][0] + bounds[name][1]) / 2 == pytest.approx((axis[0] + axis[-1]) / 2, abs=step)
        assert "Main view" in window.status.text() and "100,000" in window.status.text()
    finally:
        close(qapp, window)


# ---- G1, G2: layout -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("ndim", [2, 3])
def test_g1_the_region_window_opens_through_the_tool_split_with_readable_panels(qapp, tmp_path, ndim):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    from xdart.gui.tabs.scattering.tool_window import ToolWindowSplit
    axes = _axes((40, 42, 44))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.15, -0.2, 0.1)))
    window = RegionFitWindow(ndim=ndim)
    try:
        window.show()
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        assert (window.width(), window.height()) == _opening(window)
        assert window.findChildren(ToolWindowSplit)
        window.resize(1400, 1000)  # his screens; the offscreen screen is 800 x 800
        for _ in range(30):
            qapp.processEvents()
        panels = window.view.keyed_projection.panels
        widths = [window.view.keyed_panel(panel.key).pane.plot.getViewBox().sceneBoundingRect().width()
                  for panel in panels]
        assert min(widths) >= 250, widths  # parent at 1400 x 1000: 2-D 92 px, 3-D 95 px
    finally:
        close(qapp, window)


def _significant(text):
    digits = text.lower().split("e")[0].lstrip("+-").replace(".", "").lstrip("0")
    return len(digits)


@pytest.mark.parametrize("ndim", [2, 3])
def test_g2_range_rows_show_six_significant_digits_and_still_hold_every_voxel(qapp, tmp_path, ndim):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((20, 22, 24), lows=(-1.98712345678, -0.912345678912, 0.887654321098),
                 highs=(2.12345678912, 1.03456789123, 1.21098765432))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.1, 0.05, 1.05), widths=(0.4, 0.3, 0.05)))
    window = RegionFitWindow(ndim=ndim)
    try:
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        for name, row in window.range_rows.items():
            for editor in row.editors:
                assert _significant(editor.text()) <= 6, (name, editor.text())  # parent: 12 digits
        bounds = _bounds(window)
        counted = _count(axes, bounds)
        shown = [axis.size for axis in axes] if ndim == 3 else [axes[0].size, axes[1].size]
        assert counted[:len(shown)] == shown  # rounded outward: no edge voxel is lost to the display
    finally:
        close(qapp, window)


def test_g2_rounded_range_text_does_not_enlarge_a_fine_native_grid_crop(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    centre = (1.001234, 1.101234, 1.201234)
    axes = _axes((54, 54, 54), tuple(x - 5.3e-6 for x in centre), tuple(x + 5.3e-6 for x in centre))
    payload = rsm_payload(tmp_path, axes, _volume(axes, centre, widths=(1e-6,) * 3))
    window = RegionFitWindow(ndim=3)
    try:
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        assert "POINT_LIMIT" not in window.status.text()
        assert _count(axes, _bounds(window)) == [46, 46, 46]
        for row in window.range_rows.values():
            assert all(_significant(editor.text()) <= 6 for editor in row.editors)
    finally:
        close(qapp, window)


# ---- M1 and X3: refusals that say what to do ----------------------------------------------------------------------

def test_m1_each_region_refusal_names_its_code_and_a_next_step(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((47, 49, 51))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.15, -0.2, 0.1)))
    plane, volume = RegionFitWindow(ndim=2), RegionFitWindow(ndim=3)
    try:
        volume.show_result(payload.inspection.path, payload)
        settle(qapp, volume)
        for name, axis in zip("hkl", axes):
            _type_bounds(volume.range_rows[name], (float(axis[0]), float(axis[-1])))
        volume.fit()
        settle(qapp, volume)
        refused = volume.status.text()
        assert refused.startswith("FIT_REGION_POINT_LIMIT") and "117,453" in refused and "100,000" in refused
        plane.show_result(payload.inspection.path, payload)
        settle(qapp, plane)
        one_bin = float(axes[0][5])
        _type_bounds(plane.range_rows["h"], (one_bin - 1e-9, one_bin + 1e-9))
        plane.fit()
        settle(qapp, plane)
        empty = plane.status.text()
        assert empty.startswith("FIT_REGION_EMPTY")
        from xrd_tools.help_topics import diagnostic_text, next_step
        for code in ("PEAK_UNDERSAMPLED", "FIT_REGION_POINT_LIMIT", "FIT_REGION_EMPTY", "FIT_SLICE_INDEX_INVALID",
                     "RECIPROCAL_TRANSFORM_REQUIRED", "FIT_EVALUATION_LIMIT"):
            assert next_step(code).startswith("Next action:") and next_step(code) in diagnostic_text(code), code
        assert next_step("FIT_REGION_POINT_LIMIT") in refused and next_step("FIT_REGION_EMPTY") in empty
    finally:
        close(qapp, plane)
        close(qapp, volume)


@pytest.mark.parametrize("widths,code", [((0.03, 0.4, 0.35), "PEAK_UNDERSAMPLED"),
                                         ((0.02, 0.4, 0.35), "FIT_EVALUATION_LIMIT")])
def test_m2_native_solver_refusals_lead_with_the_code_and_next_step(qapp, tmp_path, widths, code):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    from xrd_tools.analysis.fitting.region import PeakSeed, RegionAxis, RegionFitRefused, fit_2d_region
    axes = _axes((30, 32, 34))
    narrow = rsm_payload(tmp_path, axes, _volume(axes, (0.6, -0.7, 0.9), widths=widths), name="narrow_rsm.nexus")
    if code == "FIT_EVALUATION_LIMIT":
        # The persisted float32 input reaches the limit locally. On another platform the same search can converge.
        # Ask the public numerical owner about the exact opened slice, independently of the window's status.
        data = narrow.intensity[:, :, _spot(narrow.intensity)[2]]
        seed = tuple(float(axis[i]) for axis, i in zip(axes, _spot(data)))
        try:
            direct = fit_2d_region(data, RegionAxis("h", axes[0]), RegionAxis("k", axes[1]),
                                   background="linear", seeds=(PeakSeed("p1", seed),))
        except RegionFitRefused as refusal:
            assert refusal.code == "PEAK_UNDERSAMPLED", str(refusal)
            code = refusal.code
        else:
            if direct.diagnostics.success:
                code = None
    window = RegionFitWindow(ndim=2)
    try:
        # RSM-FIT-WINDOWS-UI-1229 (superseded default): a 2-D window opens on Main view now (his "Fit main
        # view's map now"); this row pins the Brightest spot path
        window.rows["start"].editor.setCurrentText("Brightest spot")
        window.show_result(narrow.inspection.path, narrow)
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        status = window.status.text()
        if code is None:
            assert window.outcome is not None and window.outcome.diagnostics.success, status
            assert not status.startswith("FIT_EVALUATION_LIMIT")
            return
        assert status.startswith(code), status
        from xrd_tools.help_topics import next_step
        next_action = next_step(code)
        assert next_action.startswith("Next action:") and next_action in status
        assert not window.trend.rows
        if code == "FIT_EVALUATION_LIMIT":
            assert not window.host.outcomes[-1].params
    finally:
        close(qapp, window)


def test_m2_an_invalid_slice_leads_with_the_code_and_next_step(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow

    axes = _axes((30, 32, 34))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.6, -0.7, 0.9)))
    window = RegionFitWindow(ndim=2)
    try:
        # RSM-FIT-WINDOWS-UI-1229 (superseded default): a 2-D window opens on Main view now (his "Fit main
        # view's map now"); this row pins the Brightest spot path
        window.rows["start"].editor.setCurrentText("Brightest spot")
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        window.rows["index"].editor.setText("999")
        window.rows["index"].editor.editingFinished.emit()
        window.fit()
        settle(qapp, window)
        status = window.status.text()
        assert status.startswith("FIT_SLICE_INDEX_INVALID"), status
        from xrd_tools.help_topics import next_step
        assert next_step("FIT_SLICE_INDEX_INVALID") in status, status
    finally:
        close(qapp, window)


@pytest.mark.parametrize("ub,code", [(None, "RECIPROCAL_TRANSFORM_REQUIRED"),
                                       (np.zeros((3, 3)), "RECIPROCAL_TRANSFORM_INVALID")])
def test_x3_without_a_ub_the_status_names_the_missing_metric_and_with_one_xi_and_sb_are_rows(qapp, tmp_path, ub, code):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((30, 32, 34))
    bare = rsm_payload(tmp_path, axes, _volume(axes, (0.6, -0.7, 0.9)), name="bare_rsm.nexus", ub=ub)
    metric = rsm_payload(tmp_path, axes, _volume(axes, (0.6, -0.7, 0.9)), name="ub_rsm.nexus", ub=UB)
    window = RegionFitWindow(ndim=2)
    try:
        window.show_result(bare.inspection.path, bare)
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None
        # RSM-3D-REGION-WINDOW-1229 (superseded; the note carried the code): his pick "Status codes in words", the
        # completed fit says it in words, with its next step
        from xrd_tools.help_topics import diagnostic_words, next_step
        assert code not in window.status.text() and diagnostic_words(code) in window.status.text()
        assert next_step(code) in window.status.text()
        assert not any(name.startswith("p1.xi_") for name in _rows(window))
        window.show_result(metric.inspection.path, metric)
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        names = _rows(window)
        assert {"p1.xi_1", "p1.xi_2", "p1.q_hwhm_1", "p1.signal_to_background"} <= set(names), names
    finally:
        close(qapp, window)


def test_a_lineout_with_invalid_ub_reports_why_only_native_values_are_available(qapp, tmp_path):
    from xdart.gui.tabs.rsm.fit_windows import RSMLineoutWindow
    from xrd_tools.help_topics import next_step

    axes = _axes((30, 32, 34))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.6, -0.7, 0.9)), ub=np.zeros((3, 3)))
    window = RSMLineoutWindow()
    try:
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        window.fit_dialog.auto_check.setChecked(False)
        window.fit_dialog.model_combo.setCurrentIndex(0)
        window.fit_dialog.fit_btn.click()
        settle(qapp, window)
        assert window.host.outcomes[-1].ok, window.fit_dialog.status.text()
        assert "xi_0" not in window.host.outcomes[-1].params
        status = window.fit_dialog.status.text()
        assert "RECIPROCAL_TRANSFORM_INVALID" in status and next_step("RECIPROCAL_TRANSFORM_INVALID") in status
    finally:
        close(qapp, window)


# ---- H1, H3: "?" help and tooltips --------------------------------------------------------------------------------

@pytest.mark.parametrize("ndim", [2, 3])
def test_h1_h3_every_option_has_region_fit_help_and_every_addition_a_tooltip(qapp, tmp_path, ndim):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    from xdart.gui.widgets.controls_panel import SectionCard
    from xrd_tools.help_topics import get_topic, guide_path
    axes = _axes((20, 22, 24))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.15, -0.2, 0.1)))
    window = RegionFitWindow(ndim=ndim)
    try:
        assert any(card.status is window.status for card in window.findChildren(SectionCard))
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        for name, row in (*window.rows.items(), *window.range_rows.items()):
            topic = row.property("helpTopic")
            assert topic and str(topic).startswith("region-fit.") and get_topic(str(topic)), name
            assert guide_path(str(topic)).name == "region-fit.html" and guide_path(str(topic)).is_file()
        for name, row in window.rows.items():
            assert hasattr(row, "help_button"), name
        assert "profile" in window.rows and window.rows["profile"].current_value() == "gaussian"
        for widget in (window.rows["start"], window.rows["profile"], window.fit_button, window.batch_btn,
                       window.pause_btn, window.host.column_row, window.host.typed_values_button, window.status):
            editor = getattr(widget, "editor", None)
            assert widget.toolTip() or (editor is not None and editor.toolTip()), widget
    finally:
        close(qapp, window)


# ---- P3, P4, N1: profiles in the windows and their notebooks ------------------------------------------------------

def test_p4_the_2d_lorentzian_squared_choice_fits(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((30, 32, 34))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.6, -0.7, 0.9)))
    window = RegionFitWindow(ndim=2)
    try:
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        combo = window.rows["profile"].editor
        labels = [combo.itemText(i) for i in range(combo.count())]
        assert labels == ["Gaussian", "Lorentzian²", "pseudo-Voigt"]
        combo.setCurrentText("Lorentzian²")
        settle(qapp, window)
        assert window.fit_settings()["profile"] == "lorentzian2"
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None and window.outcome.profile == "lorentzian2", window.status.text()
    finally:
        close(qapp, window)


def test_p3_n1_a_3d_lorentzian_squared_fit_exports_a_notebook_that_replays_it(qapp, tmp_path):
    import nbformat
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((20, 22, 24))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.15, -0.2, 0.1)), ub=UB)
    window = RegionFitWindow(ndim=3)
    try:
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        window.rows["profile"].editor.setCurrentText("Lorentzian²")
        window.rows["background"].editor.setCurrentText("constant")
        window.seed_rows[0][0].editor.setText("0.1 -0.15 0.05")  # an Advanced seed
        window.seed_rows[0][0].editor.editingFinished.emit()
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        outcome = window.outcome
        assert outcome is not None and outcome.profile == "lorentzian2", window.status.text()
        destination = tmp_path / "region3d.ipynb"
        window.export_to(destination)
        settle(qapp, window)
        notebook = nbformat.reads(destination.read_text("utf-8"), as_version=4)
        namespace = {"NOTEBOOK_HEADLESS": True}
        for cell in notebook.cells:
            if cell.cell_type == "code":
                exec(cell.source, namespace)
        replay = namespace["outcome"].result.payload
        assert replay.profile == "lorentzian2"
        for key, value in outcome.flat_params().items():
            if key.startswith("p1.") and not key.endswith("_err"):
                assert replay.flat_params()[key] == pytest.approx(value, rel=1e-6, abs=1e-12), key
        assert "p1.xi_1" in replay.flat_params()  # the replay re-reads the RSM's metric
    finally:
        close(qapp, window)


# ---- B1-B4, T1, T3: region Batch and typed x ----------------------------------------------------------------------

def _batch_payloads(tmp_path):
    """Three results: different grids, the peak moved; the third's l range misses the shown box."""
    specs = (("one_rsm.nexus", (30, 32, 34), (0.60, -0.70, 0.90), (2.0, 2.0, 2.0)),
             ("two_rsm.nexus", (28, 33, 35), (0.66, -0.64, 0.86), (2.0, 2.0, 2.0)),
             ("three_rsm.nexus", (30, 32, 34), (0.60, -0.70, 3.40), (2.0, 2.0, 4.0)))
    payloads = []
    for name, shape, centre, highs in specs:
        lows = (-2.0, -2.0, 2.5) if name.startswith("three") else (-2.0, -2.0, -2.0)
        axes = _axes(shape, lows, highs)
        payloads.append((rsm_payload(tmp_path, axes, _volume(axes, centre), name=name,
                                     ub=UB if not payloads else None), centre))
    return payloads


def _provider(payloads):
    from xdart.gui.analysis.snapshot_fit_host import FitTarget
    from xrd_tools.analysis.fit_snapshot import FitInputKey
    from xrd_tools.analysis.fit_sources import rsm_region_snapshot
    from xrd_tools.notebooks.inputs import SourceReference

    def provider(selection):
        chosen = dict(selection)
        targets = []
        for payload, _centre in payloads:
            path = payload.inspection.path
            key = FitInputKey(path, path, payload.result_fingerprint, 1, selection=selection)
            reference = SourceReference(path, "rsm_region", path, payload.result_fingerprint,
                                        payload.inspection.request_fingerprint, selection=selection,
                                        original_path=path)
            # RSM-FIT-WINDOWS-UI-1229: a 2-D window on Main view sends the page's mean map (his "Fit main view's map
            # now"); a selection without it is a plane, as before
            mean = {"mean": True} if chosen.get("mean") else {}
            targets.append(FitTarget(path, lambda payload=payload, key=key, mean=mean: rsm_region_snapshot(
                payload, key, bounds=chosen["bounds"], plane=chosen.get("plane"), coordinate=chosen.get("coordinate"),
                **mean), reference=reference))
        return tuple(targets)
    return provider


@pytest.mark.parametrize("ndim", [2, 3])
def test_b1_b4_fit_all_fits_each_result_at_the_same_box_from_the_shown_fit(qapp, tmp_path, ndim):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    payloads = _batch_payloads(tmp_path)
    window = RegionFitWindow(ndim=ndim)
    try:
        first = payloads[0][0]
        # RSM-FIT-WINDOWS-UI-1229 (superseded default): a 2-D window opens on Main view now (his "Fit main
        # view's map now"); this row pins the Brightest spot path
        window.rows["start"].editor.setCurrentText("Brightest spot")
        window.configure_batch(_provider(payloads), source_root=tmp_path)
        window.show_result(first.inspection.path, first)
        settle(qapp, window)
        if ndim == 3:  # a box around the peak within the cap
            for name, centre in zip("hkl", payloads[0][1]):
                _type_bounds(window.range_rows[name], (centre - 0.8, centre + 0.8))
            settle(qapp, window)
        window.fit()
        settle(qapp, window)
        shown = window.outcome
        assert shown is not None, window.status.text()
        coordinate = dict(window.selection()).get("coordinate")
        assert coordinate is not None or ndim == 3
        window.batch_btn.click()
        settle(qapp, window, limit=120)
        outcomes = window.host.outcomes
        assert [outcome.label for outcome in outcomes] == [payload.inspection.path for payload, _c in payloads]
        assert [outcome.ok for outcome in outcomes] == [True, True, False]  # B3: the third misses the box
        assert "2 of 3" in window.status.text()
        # review 1 F2: after the trailing refusal the window shows the last fitted result's comparison, with its input
        assert window.host.snapshot.key.result_identity == payloads[1][0].inspection.path
        np.testing.assert_allclose([item.value for item in window.outcome.components[0].center],
                                   payloads[1][1][:ndim], atol=0.04)
        for outcome, (_payload, centre) in zip(outcomes[:2], payloads):
            fitted = [outcome.params[f"p1.center_{name}"] for name in ("hk" if ndim == 2 else "hkl")]
            np.testing.assert_allclose(fitted, centre[:len(fitted)], atol=0.04)
            if ndim == 2:
                normal_axis = dict(_payload.axes)["l"]
                nearest = normal_axis[np.argmin(np.abs(normal_axis - coordinate))]
                height = 200.0 * np.exp(-0.5 * ((nearest - centre[2]) / 0.35)**2)
                assert outcome.params["p1.height"] == pytest.approx(height, rel=2e-3)
        assert len(window.trend.rows) == 2
        csv = tmp_path / "batch.csv"
        window.export_csv(csv)
        import csv as csv_module
        rows = list(csv_module.DictReader(csv.read_text("utf-8").splitlines()))  # long: input, component, parameter
        values = {(row["input"], row["parameter"]): float(row["value"]) for row in rows
                  if row["component"] == "p1" and row["status"] == "ok"}
        for outcome in outcomes[:2]:  # B4: each fitted result's rows, with the trend's values
            assert values[(outcome.label, "center_h")] == pytest.approx(outcome.params["p1.center_h"], rel=1e-9)
        held_trend = window.trend.table()
        window.rows["profile"].editor.setCurrentIndex(2)  # an option changed after the run: Export keeps the run (F1)
        settle(qapp, window)
        window.set_main_view(tuple((name, (-0.9, 0.9)) for name in "hkl"), indices=(3, 4, 5))
        window.rows["start"].editor.setCurrentText("Main view")
        settle(qapp, window)
        assert window.outcome is None and window.table.rowCount() == 0
        np.testing.assert_equal(window.trend.table(), held_trend)
        assert [(item.label, item.params) for item in window.host.outcomes] == [
            (item.label, item.params) for item in outcomes]
        destination = tmp_path / "batch.ipynb"
        window.export_to(destination)
        settle(qapp, window)
        import nbformat
        notebook = nbformat.reads(destination.read_text("utf-8"), as_version=4)
        namespace = {}
        exec(notebook.cells[1].source, namespace)
        recipe = namespace["recipe"]
        assert [Path(reference.path).name for reference in recipe.batch] == [
            Path(payload.inspection.path).name for payload, _centre in payloads]
        settings = dict(recipe.settings)
        assert settings["profile"] == "gaussian"
        shown_component = shown.components[0]  # F1/F2: the run started from the displayed solve's native seeds
        assert tuple(settings["seeds"][0][1]) == pytest.approx(tuple(item.value for item in shown_component.center))
        assert tuple(settings["seeds"][0][2]) == pytest.approx(
            tuple(item.value for item in shown_component.central_fwhm))
        assert settings["seeds"][0][3] == pytest.approx(shown_component.height.value)
        replayed = namespace["run_recipe_batch"](recipe, bundle_root=namespace["BUNDLE_ROOT"],
                                                 data_root=namespace["DATA_ROOT"])
        assert [item.ok for item in replayed] == [True, True, False]
        assert replayed[0].params["p1.xi_1"] == pytest.approx(outcomes[0].params["p1.xi_1"])
        assert "p1.xi_1" not in replayed[1].params
        assert "p1.xi_1" not in outcomes[1].params
        for actual, original in zip(replayed[:2], outcomes):
            assert actual.params["p1.center_h"] == pytest.approx(original.params["p1.center_h"])
            assert actual.params["p1.height"] == pytest.approx(original.params["p1.height"])
    finally:
        close(qapp, window)


def test_b1_pause_resume_and_stop_follow_peak_fits_controls(qapp, tmp_path):
    from xdart.gui.analysis.peak_fit_dialog import STOP
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    payloads = _batch_payloads(tmp_path)
    window = RegionFitWindow(ndim=2)
    try:
        window.configure_batch(_provider(payloads), source_root=tmp_path)
        window.show_result(payloads[0][0].inspection.path, payloads[0][0])
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        window.batch_btn.click()
        assert window.batch_btn.text() == STOP and window.pause_btn.isEnabled()
        window.batch_btn.click()  # Stop: ends after the result being fitted
        settle(qapp, window, limit=120)
        assert window.batch_btn.text() != STOP
        assert "Stopped" in window.status.text() or "Done" in window.status.text()
    finally:
        close(qapp, window)


def test_empty_batch_inventory_keeps_the_preceding_fit_and_receipt(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow

    payloads = _batch_payloads(tmp_path)[:2]
    selected = list(payloads)
    first = payloads[0][0]
    window = RegionFitWindow(ndim=2)
    try:
        window.configure_batch(lambda selection: _provider(selected)(selection), source_root=tmp_path)
        window.show_result(first.inspection.path, first)
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        window.batch_btn.click()
        settle(qapp, window)
        original = window.host.held_receipt
        assert original is not None and len(window.trend.rows) == 2
        selected.clear()
        window.batch_btn.click()
        settle(qapp, window)
        assert window.status.text().startswith("FIT_BATCH_EMPTY"), window.status.text()
        assert window.host.held_receipt is original and len(window.trend.rows) == 2
    finally:
        close(qapp, window)


def test_an_all_refused_region_batch_clears_the_previous_comparison(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow

    payloads = _batch_payloads(tmp_path)
    first = payloads[0][0]
    window = RegionFitWindow(ndim=2)
    try:
        window.configure_batch(_provider(payloads[2:]), source_root=tmp_path)
        window.show_result(first.inspection.path, first)
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        assert window.outcome is not None and window.table.rowCount()
        window.batch_btn.click()
        settle(qapp, window)
        assert len(window.host.outcomes) == 1 and not window.host.outcomes[0].ok
        assert window.status.text().startswith("Done: 0 of 1")
        assert window.outcome is None and window.table.rowCount() == 0
    finally:
        close(qapp, window)


def test_region_fit_current_releases_the_held_batch_receipt(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow

    payloads = _batch_payloads(tmp_path)[:2]
    first = payloads[0][0]
    window = RegionFitWindow(ndim=2)
    try:
        window.configure_batch(_provider(payloads), source_root=tmp_path)
        window.show_result(first.inspection.path, first)
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        window.batch_btn.click()
        settle(qapp, window)
        assert window.host.holds_batch and len(window.trend.rows) == 2
        window.fit_button.click()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
        assert not window.host.holds_batch
        assert [item.label for item in window.host.outcomes] == [first.inspection.path]
    finally:
        close(qapp, window)


def test_main_view_reapplies_its_point_cap_when_the_plane_normal_changes(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow

    axes = _axes((2, 321, 329))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.0, 0.0, 0.0)))
    window = RegionFitWindow(ndim=2)
    try:
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        window.set_main_view(tuple((name, (float(axis[0]), float(axis[-1]))) for name, axis in zip("hkl", axes)),
                             indices=(1, 160, 164))
        window.rows["start"].editor.setCurrentText("Main view")
        settle(qapp, window)
        window.rows["plane"].editor.setCurrentText("h")
        settle(qapp, window)
        counts = _count(axes, _bounds(window))
        assert 4 <= counts[1] * counts[2] <= MAX_POINTS
        assert "shrunk" in window.status.text(), window.status.text()
    finally:
        close(qapp, window)

def _gated(provider, entered, gate):
    """The provider with its first result's load held until ``gate`` is set."""
    from dataclasses import replace

    def gated(selection):
        first, *rest = provider(selection)

        def load():
            entered.set()
            if not gate.wait(30):
                raise TimeoutError("test did not release the first Batch input")
            return first.load()

        return (replace(first, load=load), *rest)
    return gated


def _until(qapp, condition, limit=60):
    end = time.monotonic() + limit
    while not condition() and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(.01)
    assert condition()


def test_b1_pause_holds_after_the_result_being_fitted_resume_finishes_and_a_close_drops_the_run(qapp, tmp_path):
    import threading
    from xdart.gui.analysis.peak_fit_dialog import RESUME, STOP
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    payloads = _batch_payloads(tmp_path)
    window, dropped = RegionFitWindow(ndim=2), RegionFitWindow(ndim=2)
    gate, held = threading.Event(), threading.Event()
    entered, dropped_entered = threading.Event(), threading.Event()
    try:
        window.configure_batch(_gated(_provider(payloads), entered, gate), source_root=tmp_path)
        window.show_result(payloads[0][0].inspection.path, payloads[0][0])
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        window.batch_btn.click()
        _until(qapp, entered.is_set, limit=15)
        window.pause_btn.click()  # while the first result loads: the run pauses after it
        gate.set()
        _until(qapp, lambda: window.status.text().startswith("Paused at 1/3"))
        assert window.pause_btn.text() == RESUME and window.batch_btn.text() == STOP
        assert window.view.regions_locked  # the shared ROI (keyed panels' RectROI) is locked mid-run
        assert not window.range_rows["h"].editors[0].isEnabled()  # and the options column
        window.pause_btn.click()  # Resume
        settle(qapp, window, limit=120)
        assert window.status.text().startswith("Done: 2 of 3") and not window.view.regions_locked
        dropped.show()
        dropped.configure_batch(_gated(_provider(payloads), dropped_entered, held), source_root=tmp_path)
        dropped.show_result(payloads[0][0].inspection.path, payloads[0][0])
        settle(qapp, dropped)
        dropped.fit()
        settle(qapp, dropped)
        dropped.batch_btn.click()
        _until(qapp, dropped_entered.is_set, limit=15)
        assert dropped.batch_btn.text() == STOP
        dropped.close()  # closed while running: the run is dropped
        held.set()
        settle(qapp, dropped)
        assert dropped.batch_btn.text() != STOP and not dropped.host.computing
        assert not dropped.host.holds_batch and not dropped.host.outcomes
    finally:
        gate.set()
        held.set()
        close(qapp, window)
        close(qapp, dropped)


def test_t1_t3_typed_values_drive_the_trend_and_fit_all_waits_for_every_value(qapp, tmp_path):
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    payloads = _batch_payloads(tmp_path)[:2]
    paths = [payload.inspection.path for payload, _c in payloads]
    window = RegionFitWindow(ndim=2)
    seen = []
    try:
        window.configure_batch(_provider(payloads), source_root=tmp_path)
        window.show_result(paths[0], payloads[0][0])
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        host = window.host
        host.typedValuesChanged.connect(lambda label, values: seen.append((label, dict(values))))
        combo = host.column_row.editor
        assert "Typed values" in [combo.itemText(i) for i in range(combo.count())]
        combo.setCurrentText("Typed values")
        host.set_typed_values("Temperature (K)", {paths[0]: 108.0})
        before = host.outcomes
        window.batch_btn.click()
        settle(qapp, window)
        assert "two_rsm.nexus" in window.status.text() and host.outcomes == before  # refused: a value is missing
        host.edit_typed_values()
        assert set(host.typed_rows) == set(paths) and host.typed_label_row.editor.text() == "Temperature (K)"
        host.typed_rows[paths[1]].editor.setText("140")
        host.typed_rows[paths[1]].editor.editingFinished.emit()
        assert seen[-1] == ("Temperature (K)", {paths[0]: 108.0, paths[1]: 140.0})
        host.typed_editor.close()
        window.batch_btn.click()
        settle(qapp, window, limit=120)
        assert list(window.trend.table()[1]) == [108.0, 140.0]
        assert window.trend.plot.getAxis("bottom").labelText == "Temperature (K)"
        host.set_typed_values("Elapsed (s)", {paths[0]: 1.0, paths[1]: 2.0})  # an edit after the run (review 1 F3)
        assert list(window.trend.table()[1]) == [108.0, 140.0]
        assert window.trend.plot.getAxis("bottom").labelText == "Temperature (K)"
        csv = tmp_path / "typed.csv"
        window.export_csv(csv)
        import csv as csv_module
        rows = list(csv_module.DictReader(csv.read_text("utf-8").splitlines()))
        assert {(row["input"], float(row["x"]), row["x_label"]) for row in rows} == {
            (paths[0], 108.0, "Temperature (K)"), (paths[1], 140.0, "Temperature (K)")}
        destination = tmp_path / "typed.ipynb"
        window.export_to(destination)
        settle(qapp, window)
        import nbformat
        namespace = {}
        exec(nbformat.reads(destination.read_text("utf-8"), as_version=4).cells[1].source, namespace)
        recipe = namespace["recipe"]
        assert recipe.x_label == "Temperature (K)"
        assert dict(recipe.typed_x) == {reference.label: x for reference, x in zip(recipe.batch, (108.0, 140.0))}
        assert [reference.label for reference in recipe.batch] == paths
    finally:
        close(qapp, window)


def test_t3_the_lineout_windows_fit_all_uses_typed_values_too(qapp, tmp_path):
    from xdart.gui.analysis.snapshot_fit_host import FitTarget
    from xdart.gui.tabs.rsm.fit_windows import RSMLineoutWindow
    from xrd_tools.analysis.fit_snapshot import FitInputKey
    from xrd_tools.analysis.fit_sources import rsm_lineout_snapshot
    payloads = _batch_payloads(tmp_path)[:2]
    paths = [payload.inspection.path for payload, _c in payloads]

    def provider(selection):
        chosen = dict(selection)
        return tuple(FitTarget(payload.inspection.path, lambda payload=payload: rsm_lineout_snapshot(
            payload, FitInputKey(payload.inspection.path, payload.inspection.path, payload.result_fingerprint, 1,
                                 selection=selection), axis=chosen["axis"], centre=chosen["centre"],
            width=chosen["width"])) for payload, _c in payloads)

    window = RSMLineoutWindow()
    try:
        window.configure_batch(provider, tmp_path)
        window.show_result(paths[0], payloads[0][0])
        settle(qapp, window)
        window.host.column_row.editor.setCurrentText("Typed values")
        window.host.set_typed_values("Temperature (K)", {paths[0]: 108.0, paths[1]: 140.0})
        window.fit_dialog.auto_check.setChecked(False)
        window.fit_dialog.model_combo.setCurrentIndex(0)
        model = dict(window.fit_dialog.export_actions.settings())["model"]
        window.fit_dialog.batch_btn.click()
        settle(qapp, window, limit=120)
        assert list(window.fit_dialog.trend.table()[1]) == [108.0, 140.0]
        window.fit_dialog.model_combo.setCurrentIndex(1)  # changed after the run: Export keeps the run (review 1 F1)
        destination = tmp_path / "lineout.ipynb"
        window.host.export_to(destination)  # the host's direct export (scripts, tests)
        import nbformat
        namespace = {}
        exec(nbformat.reads(destination.read_text("utf-8"), as_version=4).cells[1].source, namespace)
        recipe = namespace["recipe"]
        assert dict(recipe.settings)["model"] == model != dict(window.fit_dialog.export_actions.settings())["model"]
        assert recipe.x_label == "Temperature (K)" and sorted(dict(recipe.typed_x).values()) == [108.0, 140.0]
        assert len(recipe.batch) == 2
        # captured sidecars keep each snapshot's metric (review 1 F1): xi replays for the UB result only
        replayed = namespace["run_recipe_batch"](recipe, bundle_root=namespace["BUNDLE_ROOT"],
                                                 data_root=namespace["DATA_ROOT"])
        assert [item.ok for item in replayed] == [True, True]
        assert "xi_0" in replayed[0].params and "xi_0" not in replayed[1].params  # outcome params name it xi_0
    finally:
        close(qapp, window)


# ---- R1: optional real-data oracle -------------------------------------------------------------------------------

def test_r1_real_result_opens_in_3d_at_the_bright_reflection_and_fits_a_slice(qapp):
    """The fixture path, expected centre (three space-separated values) and slice index are supplied together."""
    path = os.environ.get("XDART_RSM_FIT_REAL_RESULT")
    if not path:
        pytest.skip("set XDART_RSM_FIT_REAL_RESULT with XDART_RSM_FIT_REAL_CENTRE and XDART_RSM_FIT_REAL_SLICE")
    centre = tuple(float(value) for value in os.environ["XDART_RSM_FIT_REAL_CENTRE"].split())
    index = int(os.environ["XDART_RSM_FIT_REAL_SLICE"])
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, read_analysis_artifact
    payload = read_analysis_artifact(path, expected_kind=AnalysisArtifactKind.RSM)
    volume, plane = RegionFitWindow(ndim=3), RegionFitWindow(ndim=2)
    try:
        volume.show_result(path, payload)
        settle(qapp, volume)
        assert "POINT_LIMIT" not in volume.status.text()
        volume.fit()
        settle(qapp, volume, limit=120)
        assert volume.outcome is not None, volume.status.text()
        np.testing.assert_allclose([item.value for item in volume.outcome.components[0].center], centre, atol=0.002)
        # RSM-FIT-WINDOWS-UI-1229 (superseded default): a 2-D window opens on Main view now (his "Fit main
        # view's map now"); this row pins the Brightest spot path
        plane.rows["start"].editor.setCurrentText("Brightest spot")
        plane.show_result(path, payload)
        settle(qapp, plane)
        plane.rows["index"].editor.setText(str(index))
        plane.rows["index"].editor.editingFinished.emit()
        settle(qapp, plane)
        plane.fit()
        settle(qapp, plane, limit=120)
        assert plane.outcome is not None and plane.outcome.diagnostics.success, plane.status.text()
    finally:
        close(qapp, volume)
        close(qapp, plane)


# ---- Stage B follow-ups (added after the freeze; the advisor's review of 3529d07a2) ----------------------------------

@pytest.mark.parametrize("ndim", [2, 3])
def test_d5_an_unchanged_main_view_keeps_the_fit_and_a_box_edit(qapp, tmp_path, ndim):
    """The page sends its view on every committed draw: a step on another slice normal, a repeated presentation or
    another result's view changes nothing here; a changed box (or a plane's own slice) is followed."""
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((30, 32, 34))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.6, -0.7, 0.9)))
    path = payload.inspection.path
    window = RegionFitWindow(ndim=ndim)
    try:
        window.show_result(path, payload)
        settle(qapp, window)
        view = (("h", (-0.2, 1.4)), ("k", (-1.5, 0.1)), ("l", (0.2, 1.6)))
        window.set_main_view(view, indices=(3, 4, 25), result=path)
        window.rows["start"].editor.setCurrentText("Main view")
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        outcome = window.outcome
        assert outcome is not None, window.status.text()
        window.set_main_view(view, indices=(9, 11, 25), result=path)  # a step on another slice normal
        window.set_main_view(view, indices=(9, 11, 25), result="elsewhere_rsm.nexus")  # another result's view
        window.show_result(path, payload)  # a repeated presentation
        settle(qapp, window)
        assert window.outcome is outcome
        _type_bounds(window.range_rows["h"], ("0.1", "1.2"))  # his own box edit
        settle(qapp, window)
        edited = _bounds(window)["h"]
        window.set_main_view(view, indices=(9, 11, 25), result=path)  # the same view again: the edit stays
        settle(qapp, window)
        assert _bounds(window)["h"] == edited != (-0.2, 1.4)
        window.set_main_view((("h", (-0.4, 1.2)),) + view[1:], indices=(9, 11, 25), result=path)  # a new box
        settle(qapp, window)
        assert _bounds(window)["h"] == (-0.4, 1.2)
        if ndim == 2:
            window.set_main_view((("h", (-0.4, 1.2)),) + view[1:], indices=(9, 11, 20), result=path)  # its own slice
            settle(qapp, window)
            assert int(window.rows["index"].editor.text()) == 20
    finally:
        close(qapp, window)


def test_b1_a_page_browse_or_project_edit_during_fit_all_waits_for_the_run(qapp, tmp_path):
    """A browse or a Project edit while Fit all runs never drops the run: the window takes them when it ends."""
    import threading
    from xdart.gui.analysis.peak_fit_dialog import STOP
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    payloads = _batch_payloads(tmp_path)
    window = RegionFitWindow(ndim=2)
    gate, entered = threading.Event(), threading.Event()
    selected = list(payloads)
    try:
        provider = _gated(lambda selection: _provider(selected)(selection), entered, gate)
        first, second = payloads[0][0], payloads[1][0]
        window.configure_batch(provider, source_root=tmp_path)
        window.show_result(first.inspection.path, first)
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        window.batch_btn.click()
        _until(qapp, entered.is_set, limit=15)
        selected[:] = [payloads[1]]  # RSM's live Browse selection now returns another list
        window.show_result(second.inspection.path, second)  # the page shows another result
        window.configure_batch(provider, source_root=tmp_path / "other")  # and its Project changes
        assert window.batch_btn.text() == STOP and window.source_root == tmp_path
        # item 8: the table and trend share the options column; a run locks the options, never them (Save CSV)
        assert not window.range_rows["h"].editors[0].isEnabled()
        assert window.trend.isEnabled() and window.table.isEnabled()  # (Save waits for a first row)
        gate.set()
        _until(qapp, lambda: window._name == second.inspection.path, limit=120)
        settle(qapp, window)
        assert window.host.holds_batch and len(window.host.outcomes) == 3
        assert window.source_root == tmp_path / "other"
    finally:
        gate.set()
        close(qapp, window)


def test_m2_a_centre_on_the_box_edge_leads_the_status_with_its_code_and_next_step(qapp, tmp_path):
    """Item 9 (added after the freeze): a box beside the peak fits to its edge, and the status says so."""
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    from xrd_tools.help_topics import next_step
    axes = _axes((30, 32, 34))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (1.2, -0.2, 0.1)))
    window = RegionFitWindow(ndim=3)
    try:
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        _type_bounds(window.range_rows["h"], ("-1.0", "0.7"))  # the peak (h 1.2) lies past the box's high h edge
        settle(qapp, window)
        window.fit()
        settle(qapp, window)
        status = window.status.text()
        assert status.startswith("FIT_CENTRE_AT_BOX_EDGE: the centre of 'p1'"), status
        assert status.endswith(next_step("FIT_CENTRE_AT_BOX_EDGE"))
    finally:
        close(qapp, window)


def test_r2_f5_a_locked_rectangle_refuses_a_real_scene_drag_that_moves_it_unlocked(qapp, tmp_path):
    """R2-F5 beyond its flag (added after the freeze): a mouse drag sent to the panel's viewport leaves a locked
    rectangle, its handles and the box as they were, and moves them once unlocked (the control)."""
    from pyqtgraph.Qt import QtCore, QtGui
    from xdart.gui.analysis.region_fit_window import RegionFitWindow
    axes = _axes((30, 32, 34))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.2, -0.2, 0.1)))
    window = RegionFitWindow(ndim=2)
    left, none = QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton

    def drag(roi, dx=60):
        view = roi.scene().views()[0]
        viewport = view.viewport()
        start = view.mapFromScene(roi.mapToScene(roi.boundingRect().center()))
        steps = [(QtCore.QEvent.Type.MouseButtonPress, start, left, left)]
        steps += [(QtCore.QEvent.Type.MouseMove, start + QtCore.QPoint(dx * k // 6, 0), none, left) for k in range(1, 7)]
        steps += [(QtCore.QEvent.Type.MouseButtonRelease, start + QtCore.QPoint(dx, 0), left, none)]
        for kind, position, button, buttons in steps:
            QtWidgets.QApplication.sendEvent(viewport, QtGui.QMouseEvent(
                kind, QtCore.QPointF(position), QtCore.QPointF(viewport.mapToGlobal(position)), button, buttons,
                QtCore.Qt.KeyboardModifier.NoModifier))
            qapp.processEvents()
            time.sleep(.12)  # pyqtgraph starts a drag only after its press-to-move interval
        settle(qapp, window)

    try:
        window.show()
        window.resize(1400, 1000)
        window.show_result(payload.inspection.path, payload)
        settle(qapp, window)
        # RSM-RANGES-FROM-VIEW-1229 (superseded in the freeze): the rectangle edits the box only with Follow view
        # off; on, the region windows' default, the box is the view and no rectangle shows.
        window.view.follow_view.setChecked(False)
        settle(qapp, window)
        roi = window.view.keyed_panel(window.view.keyed_projection.panels[0].key).region
        before, box = tuple(roi.pos()), _bounds(window)["h"]
        window.view.set_regions_locked(True)
        drag(roi)
        assert not any(handle.isEnabled() for handle in roi.getHandles())
        assert tuple(roi.pos()) == before and _bounds(window)["h"] == box
        window.view.set_regions_locked(False)
        drag(roi)
        assert tuple(roi.pos()) != before and _bounds(window)["h"] != box
    finally:
        close(qapp, window)
