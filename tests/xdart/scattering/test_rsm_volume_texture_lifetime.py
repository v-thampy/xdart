"""H5's built-in comparison follows fits without leaving old volume textures resident."""

import pytest
from pyqtgraph.Qt import QtGui

from tests.xdart.scattering.test_ranges_from_view_1229 import _until, qapp
from tests.xdart.scattering.test_volume_view import _projection, _settled
from xdart.gui.tabs.scattering import volume_view


def test_volume_redraw_reuses_its_item_and_release_detaches_its_data(qapp, monkeypatch):
    """A redraw updates one real GL item and a Slices-style release drops it and its buffer."""
    monkeypatch.setattr(volume_view, "_GL_AVAILABLE", True)
    view = volume_view.VolumeView()
    try:
        view.reconcile(_projection())
        _settled(view)
        item = view._volume
        assert item.data is view.rgba
        view.reconcile(_projection((5, 6, 8)))
        _settled(view)
        assert view._volume is item, "ordinary redraws upload into the existing volume item"
        assert item.data is view.rgba and item.data.shape == (5, 6, 8, 4)
        view.release()
        assert item.data is None and not view.gl.items
    finally:
        view.shutdown()
        view.deleteLater()
        qapp.processEvents()


def test_releasing_a_painted_volume_deletes_its_native_texture(qapp):
    """With native OpenGL, release the texture while its share group is still alive."""
    if not volume_view.opengl_available():
        pytest.skip("The Qt display does not provide OpenGL")
    from OpenGL import GL

    view = volume_view.VolumeView()
    try:
        view.resize(720, 640)
        view.show()
        view.reconcile(_projection())
        _settled(view)
        assert _until(qapp, lambda: view._volume is not None and view._volume.texture is not None)
        texture = view._volume.texture
        canvas = view.gl
        canvas.makeCurrent()
        try:
            assert GL.glIsTexture(texture)
            view.release()
            assert QtGui.QOpenGLContext.currentContext() is canvas.context()
            assert not GL.glIsTexture(texture), "the live share group no longer holds the texture"
        finally:
            canvas.doneCurrent()
    finally:
        view.shutdown()
        view.close()
        view.deleteLater()
        qapp.processEvents()
