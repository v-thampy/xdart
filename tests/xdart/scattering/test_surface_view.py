"""RSM-FIT-WINDOWS-UI-1229 frozen rows for the shared surface view (frozen on a5e0ab100 before any src edit;
HANDOFF.md in the task folder).

The maintainer, 2026-12-05: "something like a surf plot in matlab might be useful … a button to toggle between a heatmap
kind of plot like we have now and a surf plot?", his pick "Toggle, in this lane (Recommended)", and "Even better if we
can have an interactive surf plot where we can rotate it around in addition to the regular zooming and panning". S1: one
shared surface owner beside the 3D Viewer, on the same OpenGL path: the data as a surface in a unit box, coloured as the
3D Viewer colours (its colour table, Log and levels), the fitted model as a wire mesh on the same heights, a sample
without data at the floor and transparent. Offscreen there is no GL widget but the mesh is still made, so these rows
check it; the drawing and the mouse need the maintainer's live check.
"""
import numpy as np
import pytest
from pyqtgraph.Qt import QtWidgets

from xdart.gui.tabs.scattering.shell_values import AxisProjection
from xrd_tools.rsm.volume_render import color_table, log_transform, volume_index, volume_levels


@pytest.fixture
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _peak(ny=30, nx=40):
    """A peak on a tilted base, (y, x) as a keyed panel's image; a corner without data (NaN)."""
    x = np.linspace(-0.5, 0.3, nx)
    y = np.linspace(1.0, 1.6, ny)
    model = 5.0 + 2.0 * x[None, :] + 900.0 * np.exp(-0.5 * (((x[None, :] + 0.1) / 0.08) ** 2
                                                            + ((y[:, None] - 1.3) / 0.1) ** 2))
    noise = np.random.default_rng(7).normal(0.0, 3.0, model.shape)
    data = model + noise
    data[:4, :5] = np.nan
    return x, y, data, model


def _projection(data, x, y, **options):
    from xdart.gui.tabs.scattering.surface_view import SurfaceProjection
    return SurfaceProjection(data, AxisProjection(x, "h", "r.l.u."), AxisProjection(y, "l", "r.l.u."), **options)


def _expected_colors(shown, color_map, log):
    levels = volume_levels(shown, log=log)
    index, _alpha = volume_index(shown, levels)
    rgb = color_table(color_map)[index, :3] / 255.0
    return rgb, levels


@pytest.mark.parametrize("log", [False, True])
def test_s1_the_surface_is_the_data_in_a_unit_box_coloured_as_the_3d_viewer_colours(log):
    from xdart.gui.tabs.scattering.surface_view import surface_mesh
    x, y, data, model = _peak()
    mesh = surface_mesh(_projection(data, x, y, mesh=model, color_map="magma", log_scale=log))
    assert mesh.x.shape == (40,) and mesh.y.shape == (30,) and mesh.z.shape == (40, 30)  # GLSurfacePlotItem's order
    assert mesh.x[0] == 0.0 and mesh.x[-1] == 1.0 and np.all(np.diff(mesh.x) > 0)
    assert mesh.y[0] == 0.0 and mesh.y[-1] == 1.0 and np.all(np.diff(mesh.y) > 0)
    # Log as the 3D Viewer's, with one shift for the data and the model, so the wire sits on the surface's scale
    shown, shown_model = log_transform(np.stack((data, model))) if log else (data, model)
    finite = np.isfinite(shown).T
    low = min(np.nanmin(shown), np.nanmin(shown_model))
    high = max(np.nanmax(shown), np.nanmax(shown_model))
    np.testing.assert_allclose(mesh.z[finite], ((shown.T - low) / (high - low))[finite], rtol=1e-6, atol=1e-9)
    assert np.all(mesh.z[~finite] == 0.0) and np.all((mesh.z >= 0.0) & (mesh.z <= 1.0))
    rgb, levels = _expected_colors(shown, "magma", log)
    assert mesh.levels == pytest.approx(levels)
    assert mesh.colors.shape == (40, 30, 4)
    np.testing.assert_allclose(mesh.colors[..., :3][finite], rgb.transpose(1, 0, 2)[finite], atol=1e-6)
    assert np.all(mesh.colors[..., 3][finite] == 1.0) and np.all(mesh.colors[..., 3][~finite] == 0.0)
    np.testing.assert_allclose(mesh.wire[0][..., 2], (shown_model - low) / (high - low),
                               rtol=1e-6, atol=1e-9)


def test_s1_surface_faces_do_not_bridge_missing_vertices_after_a_same_shape_redraw(qapp):
    from xdart.gui.tabs.scattering.surface_view import SurfaceView

    x, y, data, _model = _peak()
    view = SurfaceView()
    try:
        view.reconcile(_projection(data, x, y))
        first = view.mesh.faces.copy()
        assert first.ndim == 2 and first.shape[1] == 3 and first.size
        assert np.isfinite(data).T.ravel()[first].all()
        assert (first == 20 * y.size + 12).any(), "the well-covered interior is drawn"
        data = data.copy()
        data[12, 20] = np.nan
        view.reconcile(_projection(data, x, y))
        assert 0 < view.mesh.faces.shape[0] < first.shape[0]
        assert np.isfinite(data).T.ravel()[view.mesh.faces].all()
    finally:
        view.release()
        view.deleteLater()
        qapp.processEvents()


def test_s1_the_model_is_a_wire_mesh_of_at_most_60_lines_each_way_on_the_surfaces_heights():
    from xdart.gui.tabs.scattering.surface_view import surface_mesh
    x, y, data, model = _peak()
    small = surface_mesh(_projection(data, x, y, mesh=model))
    rows, columns = small.wire
    assert rows.shape == (30, 40, 3) and columns.shape == (40, 30, 3)  # a small grid: every row and column
    low = min(np.nanmin(data), model.min())
    high = max(np.nanmax(data), model.max())
    np.testing.assert_allclose(rows[..., 2], (model - low) / (high - low), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(rows[0, :, 0], small.x)
    np.testing.assert_allclose(columns[0, :, 1], small.y)
    x, y, data, model = _peak(ny=150, nx=200)
    large = surface_mesh(_projection(data, x, y, mesh=model))
    rows, columns = large.wire
    assert rows.shape[0] <= 60 and columns.shape[0] <= 60 and rows.shape[1:] == (200, 3)
    assert rows[0, 0, 1] == 0.0 and rows[-1, 0, 1] == 1.0  # the first and last rows among them
    assert surface_mesh(_projection(data, x, y)).wire is None  # no model: no wire


def test_s1_offscreen_the_view_makes_the_mesh_without_a_gl_widget_and_says_how_to_turn_it(qapp):
    from xdart.gui.tabs.scattering.surface_view import SurfaceView, surface_mesh
    x, y, data, model = _peak()
    view = SurfaceView()
    try:
        assert view.gl is None and view.mesh is None
        tip = view.toolTip().lower()
        assert "drag" in tip and "wheel" in tip and "rotate" in tip
        projection = _projection(data, x, y, mesh=model, log_scale=True)
        view.reconcile(projection)
        assert view.projection is projection
        expected = surface_mesh(projection)
        np.testing.assert_array_equal(view.mesh.z, expected.z)
        np.testing.assert_array_equal(view.mesh.colors, expected.colors)
        view.reconcile(_projection(np.full((5, 6), np.nan), np.arange(6.0), np.arange(5.0)))
        assert view.mesh is None and "no finite" in view.notice.text().lower()
        view.release()
        assert view.projection is None and view.mesh is None
    finally:
        view.deleteLater()
        qapp.processEvents()
