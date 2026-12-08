"""A volume draw belongs to its current frame and comparison partner."""

from threading import Event

import numpy as np
import pytest

from tests.xdart.scattering.test_ranges_from_view_1229 import _until, qapp  # noqa: F401
from tests.xdart.scattering.test_volume_view import _settled
from xdart.gui.tabs.rsm.tool_windows import RSMVolumeWindow
from xdart.gui.tabs.scattering import volume_view
from xdart.gui.tabs.scattering.volume_view import VolumeProjection, VolumeView
from xrd_tools.rsm.volume_render import volume_rgba


def _hold_draw(monkeypatch, selected):
    entered, release = Event(), Event()
    draw = volume_view._draw_volume

    def held(request, cancel, progress):
        if selected(request):
            entered.set()
            if not release.wait(30):
                raise TimeoutError("test did not release the started render")
        return draw(request, cancel, progress)

    monkeypatch.setattr(volume_view, "_draw_volume", held)
    return entered, release


def test_removing_the_model_replaces_a_pending_shared_log_draw(qapp, monkeypatch):
    shape = (5, 6, 7)
    axes = tuple(np.arange(size, dtype=float) for size in shape)
    labels = ("H", "K", "L")
    values = np.linspace(-2.0, 40.0, np.prod(shape), dtype=np.float32).reshape(shape)
    fitted = np.linspace(-300.0, 20.0, np.prod(shape), dtype=np.float32).reshape(shape)
    data = VolumeProjection(values, axes, labels)
    model = VolumeProjection(fitted, axes, labels)
    entered, release = _hold_draw(monkeypatch, lambda request: request.log and request.partner is not None)
    viewer = RSMVolumeWindow(compare=True)
    try:
        viewer.show()
        viewer.show_comparison("comparison", data, model, source="comparison")
        _settled(viewer.view)
        _settled(viewer.fit_view)
        viewer.view.log_scale.click()
        assert _until(qapp, entered.is_set), "the shared Log render must be on its worker"

        viewer.show_comparison("comparison", data, "No fit shown", source="comparison")
        release.set()
        _settled(viewer.view)

        assert viewer.fit_view.projection is None
        np.testing.assert_array_equal(viewer.view.rgba, volume_rgba(values, log=True))
    finally:
        release.set()
        viewer.shutdown()
        viewer.close()
        viewer.deleteLater()
        qapp.processEvents()


def test_new_scale_hides_an_older_model_while_its_render_runs(qapp, monkeypatch):
    shape = (5, 6, 7)
    axes = tuple(np.arange(size, dtype=float) for size in shape)
    labels = ("H", "K", "L")
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    projection = VolumeProjection(values, axes, labels)
    entered, release = _hold_draw(monkeypatch, lambda request: request.follows and request.color_map == "magma")
    viewer = RSMVolumeWindow(compare=True)
    try:
        viewer.show()
        viewer.show_comparison("comparison", projection, projection, source="comparison")
        _settled(viewer.view)
        _settled(viewer.fit_view)
        assert viewer.fit_view.rgba is not None
        viewer.view.color_map.setCurrentText("magma")
        assert _until(qapp, entered.is_set), "the data side has the new scale and the model render started"

        assert viewer.view.rgba is not None
        assert viewer.fit_view.rgba is None, "the old scale is not shown next to the new scale"
        release.set()
        _settled(viewer.fit_view)
        np.testing.assert_array_equal(viewer.fit_view.rgba, viewer.view.rgba)
    finally:
        release.set()
        viewer.shutdown()
        viewer.close()
        viewer.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("pending", [False, True], ids=["shown", "pending"])
def test_reusing_volume_values_on_new_axes_supersedes_the_old_draw(qapp, monkeypatch, pending):
    shape = (5, 6, 7)
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    axes = tuple(np.arange(size, dtype=float) for size in shape)
    moved_axes = (axes[0] + 10, *axes[1:])
    labels = ("H", "K", "L")
    entered, release = _hold_draw(monkeypatch, lambda request: pending and request.axes[0][0] == 0)
    view = VolumeView()
    try:
        view.show()
        view.reconcile(VolumeProjection(values, axes, labels))
        if pending:
            assert _until(qapp, entered.is_set)
        else:
            _settled(view)
        view.reconcile(VolumeProjection(values, moved_axes, labels))
        release.set()
        _settled(view)

        assert view.rgba is not None
        np.testing.assert_array_equal(view._requests.shown.axes[0], moved_axes[0])
    finally:
        release.set()
        view.shutdown()
        view.close()
        view.deleteLater()
        qapp.processEvents()
