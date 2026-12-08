"""The linked volume cameras share real gestures even between event-loop passes."""

import pytest
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from tests.xdart.scattering.test_volume_view import _projection, _settled, qapp  # noqa: F401
from xdart.gui.tabs.scattering import volume_view


def _orbit(view):
    point = QtCore.QPointF(20, 20)
    end = point + QtCore.QPointF(24, 10)
    left = QtCore.Qt.MouseButton.LeftButton
    none = QtCore.Qt.MouseButton.NoButton
    modifier = QtCore.Qt.KeyboardModifier.NoModifier
    for kind, position, button, buttons in (
        (QtCore.QEvent.Type.MouseButtonPress, point, left, left),
        (QtCore.QEvent.Type.MouseMove, end, none, left),
        (QtCore.QEvent.Type.MouseButtonRelease, end, left, none),
    ):
        event = QtGui.QMouseEvent(kind, position, view.mapToGlobal(position), button, buttons, modifier)
        QtWidgets.QApplication.sendEvent(view, event)


def _zoom(view):
    point = QtCore.QPointF(20, 20)
    wheel = QtGui.QWheelEvent(
        point, view.mapToGlobal(point), QtCore.QPoint(), QtCore.QPoint(0, 120),
        QtCore.Qt.MouseButton.NoButton, QtCore.Qt.KeyboardModifier.NoModifier,
        QtCore.Qt.ScrollPhase.NoScrollPhase, False,
    )
    QtWidgets.QApplication.sendEvent(view, wheel)


@pytest.mark.parametrize("first", (0, 1), ids=("data-first", "fit-first"))
def test_back_to_back_camera_gestures_on_both_views_are_kept(qapp, monkeypatch, first):
    # Exercise the actual GLViewWidgets' input handling without showing or painting them offscreen.
    monkeypatch.setattr(volume_view, "_GL_AVAILABLE", True)
    comparison = volume_view.VolumeComparison()
    try:
        comparison.show_comparison(_projection(), _projection(), source="one-result")
        for view in comparison.views:
            _settled(view)
        orbiting, zooming = (comparison.views[index].gl for index in (first, 1 - first))
        initial = orbiting.cameraParams()
        assert initial == zooming.cameraParams()

        _orbit(orbiting)
        turned = orbiting.cameraParams()
        assert turned["azimuth"] != initial["azimuth"]
        _zoom(zooming)
        qapp.processEvents()

        expected = dict(turned, distance=pytest.approx(initial["distance"] * 0.999 ** 120))
        assert orbiting.cameraParams() == expected
        assert zooming.cameraParams() == expected
    finally:
        comparison.shutdown()
        comparison.deleteLater()
        qapp.processEvents()
