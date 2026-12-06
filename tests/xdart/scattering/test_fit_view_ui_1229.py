"""RSM-FIT-WINDOWS-UI-1229 frozen rows for the shared fit display and Peak Fit (frozen on a5e0ab100 before any src
edit; HANDOFF.md in the task folder).

The maintainer, 2026-12-05: "the x-axis range of H in this case doesn't have to span such a wide range - it should be
dictated by the actual x data range", and his pick "Plots, 2-D and 3-D boxes", whose text included "The lineout plot and
its Full range span only the points with data … Int's and Stitch's Peak Fit get the same Full rule for traces with empty
ends". B1: Peak Fit's Full is the extent of the finite points. B2: a fit series is drawn over its finite span, so the
plots follow the data. B3: a redrawn axis with a unit keeps unscaled ticks. A3: the Trend column row sits in Peak
Fit's Fit all card, in the options column, and the plots start at the top.
"""
import numpy as np
import pytest
from pyqtgraph.Qt import QtWidgets


@pytest.fixture
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _trace():
    """An RSM-lineout-like trace: points without data (NaN) at both ends and one gap inside."""
    x = np.linspace(-0.8, 0.4, 100)
    covered = (x > -0.33) & (x < -0.17)
    y = np.full_like(x, np.nan)
    y[covered] = 20.0 + 600.0 * np.exp(-0.5 * ((x[covered] + 0.25) / 0.02) ** 2)
    inside = np.flatnonzero(covered)
    y[inside[len(inside) // 3]] = np.nan  # an interior gap
    return x, y, covered


def _settle(qapp, count=5):
    for _ in range(count):
        qapp.processEvents()


def test_b3_a_redrawn_axis_with_a_unit_keeps_unscaled_ticks(qapp):
    from xdart.gui.tabs.scattering.fit_view import FitPanel, FitProjection, FitSeries, FitView
    x = np.linspace(-0.7, 0.3, 80)
    y = 10.0 + 600.0 * np.exp(-0.5 * ((x + 0.25) / 0.02) ** 2)
    view = FitView(name="b3", top_bar=True, link_x=True)
    view.resize(900, 500)
    view.show()
    try:
        panel = FitPanel((FitSeries(x, y, "data", "data"),), "h", "Intensity", x_unit="r.l.u.")
        for _ in range(2):  # the second draw meets the range and label the first left
            view.reconcile(FitProjection(panel, FitPanel(zero_line=True)))
            view.plot.getPlotItem().getViewBox().autoRange()
            _settle(qapp)
        axis = view.plot.getPlotItem().getAxis("bottom")
        assert axis.autoSIPrefixScale == 1.0 and axis.labelUnitPrefix == ""
        assert "h (r.l.u.)" in axis.labelString()
        assert axis.tickStrings([-0.4, -0.2], axis.autoSIPrefixScale * axis.scale, 0.2) == ["-0.4", "-0.2"]
    finally:
        view.close()
        view.deleteLater()


def test_b2_a_series_with_empty_ends_is_drawn_over_its_finite_span_in_both_panels(qapp):
    from xdart.gui.tabs.scattering.fit_view import FitPanel, FitProjection, FitSeries, FitView
    x, y, covered = _trace()
    fit = np.where(covered, 20.0 + 600.0 * np.exp(-0.5 * ((x + 0.25) / 0.02) ** 2), np.nan)
    residual = np.where(np.isfinite(y), y - fit, np.nan)
    low, high = float(x[covered][0]), float(x[covered][-1])
    view = FitView(name="b2", top_bar=True, link_x=True)
    view.resize(900, 600)
    view.show()
    try:
        view.reconcile(FitProjection(
            FitPanel((FitSeries(x, y, "data", "data"), FitSeries(x, fit, "fit", "fit")), "h", "Intensity",
                     x_unit="r.l.u."),
            FitPanel((FitSeries(x, residual, "residual"),), zero_line=True)))
        _settle(qapp)
        for plot in (view.plot, view.residuals):
            items = plot.getPlotItem().listDataItems()
            assert items
            for item in items:
                xs, ys = (np.asarray(values, dtype=float) for values in item.getData())
                assert xs.size and xs.min() >= low and xs.max() <= high, (xs.min(), xs.max())
                assert np.isfinite(ys[0]) and np.isfinite(ys[-1])
        data_x, data_y = view.plot.getPlotItem().listDataItems()[0].getData()
        assert np.isnan(np.asarray(data_y, dtype=float)).any(), "an interior gap stays a gap"
        box = view.plot.getPlotItem().getViewBox()
        box.autoRange()
        _settle(qapp)
        shown_low, shown_high = box.viewRange()[0]
        span = high - low
        assert low - 0.1 * span <= shown_low <= low and high <= shown_high <= high + 0.1 * span
    finally:
        view.close()
        view.deleteLater()


def test_b1_peak_fits_full_range_is_the_finite_extent_of_the_trace(qapp):
    from xdart.gui.analysis.peak_fit_dialog import PeakFitDialog
    from xrd_tools.analysis.fit_snapshot import FitAxis, FitInputKey, FitInputSnapshot
    x, y, covered = _trace()
    key = FitInputKey("lineout", "lineout", "0" * 64, 1)
    snapshot = FitInputSnapshot(key, (FitAxis("h", "r.l.u.", x),), y, np.isfinite(y))
    dialog = PeakFitDialog()  # Int's own Peak Fit: the rule is the shared dialog's
    try:
        dialog.set_vnext_trace(snapshot.trace_input())
        dialog.show()
        _settle(qapp)
        low, high = float(x[covered][0]), float(x[covered][-1])
        assert dialog.fit_view.fit_range == pytest.approx((low, high))
        assert (dialog.range_lo.placeholderText(), dialog.range_hi.placeholderText()) == (f"{low:.4g}", f"{high:.4g}")
    finally:
        dialog.close()
        dialog.deleteLater()


def _ancestors(widget):
    found, parent = set(), widget.parentWidget()
    while parent is not None:
        found.add(parent)
        parent = parent.parentWidget()
    return found


def test_a3_the_lineouts_trend_column_row_sits_in_peak_fits_fit_all_card(qapp, tmp_path):
    from tests.core.test_fit_sources_1230 import rsm_payload
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import _axes, _volume, close, settle
    from xdart.gui.tabs.rsm.fit_windows import RSMLineoutWindow
    axes = _axes((14, 16, 18))
    payload = rsm_payload(tmp_path, axes, _volume(axes, (0.45, -0.6, 0.3)), name="trend_rsm.nexus")
    window, plain = RSMLineoutWindow(), RSMLineoutWindow()
    try:
        window.configure_batch(lambda selection: (), source_root=str(tmp_path))
        for each in (window, plain):
            each.show_result(payload.inspection.path, payload)
            each.show()
            settle(qapp, each)
        dialog = window.fit_dialog
        assert dialog.batch_card in _ancestors(window.host.column_row), "the Trend column row is in the Fit all card"
        assert dialog.split.controls in _ancestors(dialog.batch_card), "the card is in the options column"
        assert dialog.batch_card.isVisibleTo(window) and dialog.batch_card.toolTip()
        assert dialog.batch_card.property("helpTopic") == "peak-fit.batch"
        assert plain.fit_dialog.batch_card.isHidden(), "no Fit all: no card"
    finally:
        close(qapp, window)
        close(qapp, plain)


def test_a3_stitchs_peak_fit_trend_column_row_sits_in_its_fit_all_card(qapp, tmp_path):
    from tests.xdart.scattering.test_phase_reference_overlays import _stitch
    with _stitch(qapp, tmp_path / "stitch") as (page, _view, _payload):
        page.tools.page_tool("peak_fit").click()
        qapp.processEvents()
        host = page._fit_hosts["peak"]
        dialog = host.dialog
        assert dialog.batch_card in _ancestors(host.column_row)
        assert dialog.split.controls in _ancestors(dialog.batch_card)
        assert dialog.layout().itemAt(0).widget() is not host.column_row, "no row above the options and plots"


def test_a3_guard_phase_analysis_keeps_the_row_in_its_batch_card(qapp, tmp_path):
    from tests.xdart.scattering.test_phase_reference_overlays import _stitch
    with _stitch(qapp, tmp_path / "stitch") as (page, _view, _payload):
        page.tools.page_tool("phase_analysis").click()
        qapp.processEvents()
        host = page._fit_hosts["phase"]
        assert host.dialog.batch_card in _ancestors(host.column_row)
