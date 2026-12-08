"""The shown fit's input, range and source identity travel together in an export."""

import numpy as np
import pytest

from tests.core.test_int_fit_source import Q, _peak
from tests.xdart.scattering.test_fit_tools_preservation import _close_page, _page
from tests.xdart.scattering.test_ranges_from_view_1229 import _region_window, _type_bounds, qapp
from tests.xdart.scattering.test_ranges_from_view_host_1229 import _assert_replay, _export_recipe
from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
from tests.xdart.scattering.test_snapshot_fit_host import sample
from tests.xdart.test_fit_source_gui import _drain, _window
from xdart.gui.analysis.snapshot_fit_host import SnapshotFitHost
from xrd_tools.notebooks import run_recipe
from xrd_tools.notebooks.inputs import SnapshotReference


def test_int_xye_export_keeps_the_curve_that_was_fitted(qapp, monkeypatch, tmp_path):
    """A hosted single-fit notebook captures the shown input even if its source file changes."""
    xye = tmp_path / "pattern.xye"
    np.savetxt(xye, np.column_stack((Q, _peak(2.3))))
    page = _page()
    try:
        dialog, host = _window(page, "peak")
        dialog.source_row._file_chooser = lambda: str(xye)
        dialog.source_row._ask_unit = lambda *_args: "q_A^-1"
        dialog.source_row.choose_btn.click()
        _drain(qapp, host)
        dialog.fit_btn.click()
        _drain(qapp, host)
        fitted = host.shown_outcome
        assert fitted is not None and fitted.ok, dialog.status.text()
        fitted_range = tuple(dialog.vnext_fit_values()["fit_bounds"])

        dialog.full_btn.click()
        _type_bounds(dialog.range_row, (2.1, 2.5))
        np.savetxt(xye, np.column_stack((Q, _peak(2.6))))
        assert host.shown_outcome is fitted
        assert tuple(dialog.vnext_fit_values()["fit_bounds"]) != fitted_range
        recipe = _export_recipe(dialog, monkeypatch, tmp_path / "fit.ipynb", lambda: _drain(qapp, host))
        assert isinstance(recipe.input, SnapshotReference) and not recipe.batch
        assert dict(recipe.settings)["fit_bounds"] == fitted_range
        _assert_replay(recipe, fitted.result, tmp_path)
    finally:
        _close_page(page, qapp)


def test_region_export_button_uses_the_shown_fit_when_pending_bounds_are_invalid(qapp, monkeypatch, tmp_path):
    """The shown region's target and settings govern both the chooser and export, even after a refused edit."""
    window, axes, _payload = _region_window(qapp, tmp_path, 2, start="Brightest spot")
    try:
        window.fit_btn.click()
        settle(qapp, window)
        fitted, snapshot = window.outcome, window.host.shown_snapshot
        assert fitted is not None, window.status.text()
        _type_bounds(window.range_rows["h"], (float(axes[0][22]), float(axes[0][13])))
        settle(qapp, window)
        with pytest.raises(ValueError, match="FIT_REGION_BOUNDS_INVALID"):
            window.selection()
        assert window.outcome is fitted
        recipe = _export_recipe(window, monkeypatch, tmp_path / "shown.ipynb", lambda: settle(qapp, window))
        assert recipe.input.selection == snapshot.key.selection
        assert dict(recipe.settings)["seeds"] == dict(snapshot.key.settings)["seeds"]
        replay = run_recipe(recipe, bundle_root=tmp_path)
        assert replay.ok, replay.message
        assert replay.result.payload.components[0].center[0].value == pytest.approx(
            fitted.components[0].center[0].value, rel=1e-6)
        assert window.status.text().startswith("Exported")
    finally:
        close(qapp, window)


def test_hosted_peak_clears_the_shown_comparison_on_a_refused_fit_current(qapp):
    """When a new attempt has no drawable fit, retire the old overlay and its export custody together."""
    snapshot = sample()
    host = SnapshotFitHost("peak", current=lambda: snapshot, scope=lambda: snapshot.key)
    dialog = host.dialog
    try:
        dialog.show()
        host.reload()
        _drain(qapp, host)
        dialog.fit_btn.click()
        _drain(qapp, host)
        assert host.shown_outcome is not None and dialog.shown_fit is not None, dialog.status.text()
        assert dialog.fit_view.projection.lower.series and dialog.table.rowCount()

        dialog.full_btn.click()
        _type_bounds(dialog.range_row, (2.495, 2.505))  # one finite point cannot be fitted
        dialog.fit_btn.click()
        _drain(qapp, host)
        assert host.shown_outcome is None and not host.outcomes[0].ok
        assert dialog.shown_fit is None and not dialog.fit_view.projection.lower.series
        assert not dialog.table.rowCount()
        assert dialog.fit_view.projection.upper.series  # the raw trace is still displayed
    finally:
        dialog.close()
        _drain(qapp, host)
        host.shutdown()
