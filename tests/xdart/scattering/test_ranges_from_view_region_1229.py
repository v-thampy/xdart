"""Retained region comparisons stay bound to the input that was fitted."""

import numpy as np

from tests.xdart.scattering.test_ranges_from_view_1229 import _bounds, _region_window, _type_bounds, qapp
from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
from tests.xdart.scattering.test_rsm_fit_windows_ui_1229 import _rows_box
from tests.xdart.scattering.test_volume_view import _settled


def test_kept_3d_comparisons_use_the_fitted_grid_and_match_the_data_slice_by_coordinate(qapp, tmp_path):
    window, axes, payload = _region_window(qapp, tmp_path, 3, shape=(17, 17, 17))
    try:
        assert window.rows["plane"].current_value() == "l"
        _type_bounds(window.range_rows["h"], (-1.0, 1.5))
        _type_bounds(window.range_rows["l"], (0.0, 1.5))
        settle(qapp, window)
        window.fit_button.click()
        settle(qapp, window)
        fitted, outcome = window.host.snapshot, window.outcome
        assert outcome is not None, window.status.text()
        status_before = window.status.text().splitlines()[0]
        fitted_bounds = _bounds(window)

        # Translate the box by whole bins without changing its shape. An index or shape check alone cannot bind
        # these comparisons to the correct voxels.
        _type_bounds(window.range_rows["h"], (-0.75, 1.75))
        _type_bounds(window.range_rows["l"], (-0.5, 1.0))
        settle(qapp, window)
        assert window.outcome is outcome, "the box edit keeps the fitted comparison"
        status = window.status.text()
        assert status_before in status and "Next fit:" in status and "the fit shown used" in status, status
        assert "h -0.75 to 1.75" in status and "h -1 to 1.5" in status, status

        key = window.view.keyed_projection.panels[0].key
        selector = window.view.keyed_panel(key).selector
        selector.setCurrentIndex(4)  # l = 0.5 in the next box, index 2 in the fitted box
        settle(qapp, window)
        data, model, residual = window.view.keyed_projection.panels
        assert data.navigation and not model.navigation and not residual.navigation
        assert float(data.index_captions[data.index]) == 0.5
        expected = outcome.comparison_slice(fitted.values, "l", 2)
        np.testing.assert_array_equal(data.x_axis.values, axes[0][5:16])
        np.testing.assert_array_equal(data.y_axis.values, axes[1])
        np.testing.assert_array_equal(data.image, payload.intensity[5:16, :, 10].T)
        for panel, image in ((model, expected.model), (residual, expected.residual)):
            np.testing.assert_array_equal(panel.x_axis.values, fitted.axes[0].values)
            np.testing.assert_array_equal(panel.y_axis.values, fitted.axes[1].values)
            np.testing.assert_allclose(panel.image, image.T, rtol=1e-10, atol=1e-12)
        assert residual.presentation == "signed"

        window.view.surface_toggle.click()
        settle(qapp, window)
        surface = window.view.keyed_surface.view
        np.testing.assert_array_equal(surface.projection.data, data.image)
        assert surface.mesh is not None and surface.mesh.wire is None
        window.view.surface_toggle.click()
        selector.setCurrentIndex(0)  # l = -0.5 lies outside the fitted volume
        settle(qapp, window)
        data, model, residual = window.view.keyed_projection.panels
        assert float(data.index_captions[data.index]) == -0.5
        assert np.isfinite(data.image).any()
        assert np.isnan(model.image).all() and np.isnan(residual.image).all()

        # Open the viewer after editing so it cannot reuse a previously rendered model of this fit.
        window.view.page_tool("volume").click()
        settle(qapp, window)
        data_view, fit_view = window.volume_window.views
        _settled(data_view)
        _settled(fit_view)
        # RSM-3D-REGION-WINDOW-1229 (superseded; it drew the whole volume and the model on its own fitted grid): his
        # pick "The box in the rows", the data in the new box and the kept model placed on that frame by coordinate,
        # blank where the fitted box does not reach
        box = _rows_box(window, payload)
        np.testing.assert_array_equal(data_view.projection.values, payload.intensity[box])
        for drawn, axis, part in zip(fit_view.projection.axes, axes, box, strict=True):
            np.testing.assert_array_equal(drawn, axis[part])
        inside = [np.isin(axis[part], each.values) for axis, part, each in zip(axes, box, fitted.axes, strict=True)]
        placed = [np.isin(each.values, axis[part]) for axis, part, each in zip(axes, box, fitted.axes, strict=True)]
        expected = np.full(fit_view.projection.values.shape, np.nan)
        expected[np.ix_(*inside)] = outcome.model()[np.ix_(*placed)]
        assert np.isnan(expected).any() and np.isfinite(expected).any(), "the boxes overlap in part"
        np.testing.assert_allclose(fit_view.projection.values, expected, rtol=1e-6)

        _type_bounds(window.range_rows["h"], fitted_bounds["h"])
        _type_bounds(window.range_rows["l"], fitted_bounds["l"])
        settle(qapp, window)
        assert window.outcome is outcome and "Next fit:" not in window.status.text()
        window.view.surface_toggle.click()
        settle(qapp, window)
        assert surface.mesh is not None and surface.mesh.wire is not None
    finally:
        close(qapp, window)


def test_main_view_box_push_keeps_mean_fit_but_mode_and_plane_index_changes_clear_it(qapp, tmp_path):
    window, _axes, payload = _region_window(qapp, tmp_path, 2, start="Main view", shape=(17, 17, 17))
    try:
        result = payload.inspection.path
        box = {"h": (-1.0, 1.5), "k": (-1.5, 1.0), "l": (0.0, 1.5)}
        window.set_main_view(tuple(box.items()), indices=(8, 8, 12), result=result, mean=True)
        settle(qapp, window)
        window.fit_button.click()
        settle(qapp, window)
        outcome = window.outcome
        assert outcome is not None, window.status.text()
        assert dict(window.host.snapshot.key.selection)["mean"] is True
        _data, model, residual = window.view.keyed_projection.panels

        # A changed bounds push still fits a mean. Moving the page's slice index does not alter that map mode.
        box.update(h=(-0.75, 1.75), l=(0.25, 1.75))
        window.set_main_view(tuple(box.items()), indices=(8, 8, 11), result=result, mean=True)
        settle(qapp, window)
        assert _bounds(window) == box
        assert window.outcome is outcome, "a Main view bounds push keeps the mean-map fit"
        status = window.status.text()
        assert "Next fit:" in status and "the fit shown used" in status, status
        assert "l 0.25–1.75" in status and "l 0–1.5" in status, status
        data, kept_model, kept_residual = window.view.keyed_projection.panels
        np.testing.assert_array_equal(data.x_axis.values, _axes[0][5:16])
        np.testing.assert_allclose(data.image, payload.intensity[5:16, 2:13, 9:16].mean(axis=2).T, rtol=1e-6)
        for kept, fitted_panel in ((kept_model, model), (kept_residual, residual)):
            np.testing.assert_array_equal(kept.x_axis.values, fitted_panel.x_axis.values)
            np.testing.assert_array_equal(kept.y_axis.values, fitted_panel.y_axis.values)
            np.testing.assert_allclose(kept.image, fitted_panel.image, rtol=1e-10, atol=1e-12)

        window.set_main_view(tuple(box.items()), indices=(8, 8, 11), result=result, mean=False)
        settle(qapp, window)
        assert window.outcome is None and "Next fit:" not in window.status.text()
        assert dict(window.host.snapshot.key.selection)["coordinate"] == 0.75
        window.fit_button.click()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
        window.set_main_view(tuple(box.items()), indices=(8, 8, 12), result=result, mean=False)
        settle(qapp, window)
        assert window.outcome is None and "Next fit:" not in window.status.text()
        assert dict(window.host.snapshot.key.selection)["coordinate"] == 1.0
    finally:
        close(qapp, window)


def test_follow_view_help_offers_the_region_fit_guide(qapp, tmp_path):
    from xdart.gui.widgets.context_help import owner_for

    for ndim in (2, 3):
        window, _axes, _payload = _region_window(qapp, tmp_path, ndim, name=f"guide_{ndim}.nexus")
        try:
            owner = owner_for(window)
            owner.show_topic("fit.follow-view")
            assert owner.window.topic_id == "fit.follow-view", "Follow view has its shared help topic"
            assert not owner.window.guide_button.isHidden(), "the region window offers its illustrated guide"
            assert owner.window._guide_topic == "region-fit.box"
        finally:
            owner_for(window).shutdown()
            close(qapp, window)
