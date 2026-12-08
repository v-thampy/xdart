"""The shown fit's input, range and source identity travel together in an export."""

import numpy as np

from tests.core.test_int_fit_source import Q, _peak
from tests.xdart.scattering.test_fit_tools_preservation import _close_page, _page
from tests.xdart.scattering.test_ranges_from_view_1229 import _type_bounds, qapp
from tests.xdart.scattering.test_ranges_from_view_host_1229 import _assert_replay, _export_recipe
from tests.xdart.test_fit_source_gui import _drain, _window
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
