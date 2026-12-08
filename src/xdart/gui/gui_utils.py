# -*- coding: utf-8 -*-
"""
@author: walroth
"""

# Standard library imports
import math
import os
import json
import weakref

# Other imports
import numpy as np
from pyFAI.units import Unit

# Qt imports
import pyqtgraph as pg
from pyqtgraph import Qt
from pyqtgraph.Point import Point
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
from pyqtgraph.parametertree.ParameterItem import ParameterItem
from pyqtgraph.parametertree.Parameter import Parameter

# This module imports


def get_rect(x, y):
    """Gets a QRectF object from given x and y data.

    args:
        x, y: arrays, x and y data

    returns:
        QRectF object, or a unit rect if x or y is empty
    """
    if len(x) == 0 or len(y) == 0:
        return Qt.QtCore.QRectF(0, 0, 1, 1)
    left = x[0]
    top = y[0]
    width = max(x) - min(x)
    height = max(y) - min(y)
    return Qt.QtCore.QRectF(left, top, width, height)


def _report_view_all(box):
    """A menu's View All, said by the view it belongs to while that view is there."""
    if box is not None:
        box.sigViewAll.emit(box)


class RectViewBox(pg.ViewBox):
    """Special viewbox based on pyqtgraph ViewBox. Uses a box for zoom
    functions, scroll wheel to zoom.

    Mouse bindings:
      * Left-drag       — rubber-band zoom rectangle (RectMode default).
      * Shift+left-drag — pan (also middle-drag, or a drag along an axis): a
                          trackpad has no middle button.
      * Middle-click    — auto-range (zoom-out).  Bound here because the
                          right-click default was consuming the context
                          menu; middle-click is unmapped in pyqtgraph
                          defaults so it's a clean home for "zoom out".
      * Right-click     — pyqtgraph's standard context menu (View All,
                          X/Y axis options including Log Scale and
                          grid toggles, Mouse Mode, Plot Options,
                          Export...).  Previously suppressed here by a
                          custom override that intercepted right-click
                          for auto-range; restored so the user gets
                          the full pyqtgraph toolbox back.

    For Follow view (RSM-RANGES-FROM-VIEW-1229, ``FollowGestures``) it also says when its user asked for View all
    (``sigViewAll``: a middle-click or the menu's View All; the plot's "A" button is its plot item's) and when a drag
    it accepted starts and ends (``sigDragActive``, ``drag_active``). An ignored drag (the right button's) never
    starts one, and a drag the view loses by being hidden ends.
    """
    #: View all asked here: a middle-click or the menu's View All (after the view's own auto-range)
    sigViewAll = QtCore.Signal(object)
    #: a drag this view accepted started (True) or ended (False)
    sigDragActive = QtCore.Signal(object, bool)

    def __init__(self, *args, **kwds):
        pg.ViewBox.__init__(self, *args, **kwds)
        self.setMouseMode(self.RectMode)
        self.drag_active = False
        self._drag_axis = None
        self._watch_menu()

    def _watch_menu(self):
        if self.menu is not None:
            # weakly, as pyqtgraph's menu holds its view: this view keeps its parentless menu, so a strong reference
            # back from the menu's action kept both, with the menu's widgets, alive after the view was deleted
            view = weakref.ref(self)
            self.menu.viewAll.triggered.connect(lambda *_args: _report_view_all(view()))

    def setMenuEnabled(self, enableMenu=True):
        had = getattr(self, "menu", None)
        pg.ViewBox.setMenuEnabled(self, enableMenu)
        if self.menu is not had:  # a new menu: its View All reports too
            self._watch_menu()

    def itemChange(self, change, value):
        result = pg.ViewBox.itemChange(self, change, value)
        if change == QtWidgets.QGraphicsItem.GraphicsItemChange.ItemSceneHasChanged and self.scene() is not None:
            # the scene's Export... opens the plots' shared dialog (PLOT-EXPORT-TARGET-TYPE), routed once per scene
            from xdart.gui.widgets.plot_export import attach
            attach(self.scene())
        if (change == QtWidgets.QGraphicsItem.GraphicsItemChange.ItemVisibleHasChanged and not value) or (
                change == QtWidgets.QGraphicsItem.GraphicsItemChange.ItemSceneHasChanged and self.scene() is None):
            self.end_drag()  # hidden or taken away mid-drag: its release never comes here
        return result

    def end_drag(self):
        """End the drag in progress, if any (its finish lost: the view hidden or taken from its scene)."""
        if self.drag_active:
            self.drag_active = False
            self.sigDragActive.emit(self, False)

    def _track_drag(self, ev):
        if not ev.isAccepted():  # an ignored drag (the right button's) is never this view's
            return
        if ev.isStart() and not self.drag_active:
            self.drag_active = True
            self.sigDragActive.emit(self, True)
        if ev.isFinish():
            self.end_drag()

    def manual_axes(self, enabled):
        """Which axes the manual signal actually changed during a pan."""
        if self._drag_axis is None:
            return enabled
        return tuple(bool(value) and index == self._drag_axis for index, value in enumerate(enabled))

    def childrenBounds(self, frac=None, orthoRange=(None, None), items=None):
        # An image item holding no pixels has no extent (VIEWER2D-AUTOSCALE-NAV-1229). pyqtgraph counts its null
        # rectangle at the item's corner, so auto-range (the plot's "A" button) fitted a pane emptied while its next
        # image was read onto that point, keeping the old span centred there. Items a caller names count as given.
        if items is None:
            items = [item for item in self.addedItems
                     if not (isinstance(item, pg.ImageItem) and (item.image is None or item.image.size == 0))]
        return pg.ViewBox.childrenBounds(self, frac=frac, orthoRange=orthoRange, items=items)

    def mouseClickEvent(self, ev):
        # Middle-click → auto-range.  Right-click falls through to
        # pyqtgraph's ViewBox.mouseClickEvent, which calls
        # raiseContextMenu(ev) when the menu is enabled.
        if ev.button() == QtCore.Qt.MiddleButton:
            ev.accept()
            self.autoRange()
            self.sigViewAll.emit(self)
            return
        pg.ViewBox.mouseClickEvent(self, ev)

    def wheelEvent(self, ev, axis=None):
        pg.ViewBox.wheelEvent(self, ev, axis=axis)
        if ev.isAccepted():
            # Settle the zoomed view now, as the next paint would (LF-012): pyqtgraph otherwise applies it inside
            # that paint, which moves every item mid-paint and queues a second paint for each trackpad step.
            self.prepareForPaint()
            
    def mouseDragEvent(self, ev, axis=None):
        ev.accept()  ## we accept all buttons
        
        pos = ev.pos()
        lastPos = ev.lastPos()
        dif = pos - lastPos
        dif = dif * -1

        ## Ignore axes if mouse is disabled
        mouseEnabled = np.array(self.state['mouseEnabled'], dtype=float)
        mask = mouseEnabled.copy()
        if axis is not None:
            mask[1-axis] = 0.0

        if ev.button() == QtCore.Qt.RightButton:
            ev.ignore()
        
        elif (ev.button() == QtCore.Qt.LeftButton
              and not ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier):
            # the axis a drag on an AxisItem names: pyqtgraph pans along it, and draws the zoom
            # box only for a drag in the plot area (axis None) (Codex R20-F1)
            self._drag_axis = axis
            try:
                pg.ViewBox.mouseDragEvent(self, ev, axis=axis)
            finally:
                self._drag_axis = None
        
        else:  # Shift+left or middle: pan
            tr = dif*mask
            tr = self.mapToView(tr) - self.mapToView(Point(0,0))
            x = tr.x() if mask[0] == 1 else None
            y = tr.y() if mask[1] == 1 else None
            
            self._resetTarget()
            if x is not None or y is not None:
                self.translateBy(x=x, y=y)
                self.sigRangeChangedManually.emit(mask)
        self._track_drag(ev)


#: how long a view rests after its user's last zoom or pan before Follow view takes it (RSM-RANGES-FROM-VIEW-1229:
#: "we definitely don't want to update with every wheel or mouse step"); a held drag waits for its release
FOLLOW_SETTLE_MS = 300
#: the Follow view switch's tooltip, the same in the maps' row and the 1-D fit plots' top bar
FOLLOW_VIEW_TIP = ("Follow view: when on, a zoom or pan sets the ranges to what the plot shows once the view "
                   "settles, and View all sets them to the whole data. Off, zooming changes only the view.")


class FollowGestures(QtCore.QObject):
    """The settled zooms and pans of one owner's views, for Follow view (RSM-RANGES-FROM-VIEW-1229); no widget.

    ``watch(box, key, spans, plot_item, widget)`` follows a ``RectViewBox``: its user's own zooms and pans
    (``sigRangeChangedManually``: never a program's ``setRange``, an auto-range, a linked view or a redraw), View all
    (``sigViewAll``, and the plot item's "A" button) and its drags. Each manual change captures ``spans(box, mask)``
    then and there (``None``: nothing to report, such as a vertical zoom of a curve), with the owner's
    ``identity()``, and starts one single-shot timer again; while the view's accepted drag is held the timer waits for
    its release. When it fires, ``settled(key, spans)`` reports the last capture if the identity is still the
    owner's. View all replaces that panel's pending report with ``None``. A gesture on another panel captures its own
    report first, then reports the pending one, and keeps its capture only if the identity held. Disabled, nothing is
    captured; ``cancel()`` drops what is pending (the input changed, Follow view off, Fit all's lock). The view
    ``widget`` hidden (its tool closed or switched away) drops its pending report and ends its drag, whose release
    then never comes."""

    #: a panel's settled view: its key and spans (None: View all)
    settled = QtCore.Signal(object, object)

    def __init__(self, parent=None, *, identity=None, interval=FOLLOW_SETTLE_MS):
        super().__init__(parent)
        self._identity = identity if identity is not None else (lambda: None)
        self._enabled = False
        self._pending = None  # (box, key, spans, identity)
        self._watched = []  # (box, key, spans, connections, widget)
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(int(interval))
        self._timer.timeout.connect(self._timeout)

    @property
    def pending(self):
        """Whether a report waits to settle."""
        return self._pending is not None

    def watch(self, box, key, spans, plot_item=None, widget=None):
        """Follow ``box`` as panel ``key``, drawn in ``widget``; ``spans(box, mask)`` gives a manual change's report."""
        connections = [(box.sigRangeChangedManually, lambda mask, box=box: self._changed(box, mask))]
        if isinstance(box, RectViewBox):
            connections.append((box.sigViewAll, lambda _box, box=box: self._view_all(box)))
            connections.append((box.sigDragActive, lambda _box, active, box=box: self._drag(box, active)))
        if plot_item is not None:
            connections.append((plot_item.autoBtn.clicked, lambda *_args, box=box: self._view_all(box)))
        for signal, slot in connections:
            signal.connect(slot)
        if widget is not None:
            widget.installEventFilter(self)
        self._watched.append((box, key, spans, connections, widget))

    def unwatch_all(self):
        """Follow no view (its owner rebuilds them); what is pending goes."""
        self.cancel()
        for _box, _key, _spans, connections, widget in self._watched:
            for signal, slot in connections:
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):  # the view is gone already
                    pass
            if widget is not None:
                try:
                    widget.removeEventFilter(self)
                except RuntimeError:
                    pass
        self._watched = []

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Type.Hide:
            for box, _key, _spans, _connections, widget in self._watched:
                if widget is watched:
                    if self._pending is not None and self._pending[0] is box:
                        self.cancel()  # its tool hidden: the gesture went with it
                    if isinstance(box, RectViewBox):
                        box.end_drag()
        return False

    def set_enabled(self, enabled):
        """Capture gestures (True) or not; turned off, what is pending goes."""
        self._enabled = bool(enabled)
        if not self._enabled:
            self.cancel()

    def cancel(self):
        """Drop the pending report, if any."""
        self._pending = None
        self._timer.stop()

    def settle_pending(self):
        """Apply a finished gesture immediately before a command reads its range."""
        if self._pending is not None:
            self._timeout()

    def _entry(self, box):
        return next(((key, spans) for watched, key, spans, _connections, _widget in self._watched if watched is box),
                    None)

    def _capture(self, box, key, value):
        identity = self._identity()
        if self._pending is not None and self._pending[1] != key:
            self._flush()  # the other panel's view first, so neither is lost
            if self._identity() != identity:  # that report changed what this gesture was made on
                return
        self._pending = (box, key, value, identity)
        self._timer.start()

    def _changed(self, box, mask):
        entry = self._entry(box)
        if not self._enabled or entry is None:
            return
        key, spans = entry
        if isinstance(box, RectViewBox):
            mask = box.manual_axes(mask)
        value = spans(box, mask)
        if value is not None:
            self._capture(box, key, value)

    def _view_all(self, box):
        entry = self._entry(box)
        if self._enabled and entry is not None:
            self._capture(box, entry[0], None)  # supersedes that panel's pending zoom

    def _drag(self, box, active):
        if not active and self._pending is not None and self._pending[0] is box:
            self._timer.start()  # a full interval after the release

    def _timeout(self):
        if self._pending is not None and getattr(self._pending[0], "drag_active", False):
            self._timer.start()  # a held drag never settles
            return
        self._flush()

    def _flush(self):
        pending, self._pending = self._pending, None
        self._timer.stop()
        if pending is not None and pending[3] == self._identity():
            self.settled.emit(pending[1], pending[2])


#: device transforms that keep a horizontal line horizontal and a pixel row a row (PySide's enums do not order)
_AXIS_ALIGNED = (QtGui.QTransform.TransformationType.TxNone, QtGui.QTransform.TransformationType.TxTranslate,
                 QtGui.QTransform.TransformationType.TxScale)


def _is_grid_row(pen, start, end):
    """Whether a tick spec is a horizontal 1-px cosmetic solid line with square caps, the kind of line whose lit
    pixels :class:`GridAxisItem` reproduces exactly."""
    return (start.y() == end.y() and pen.isCosmetic() and pen.widthF() <= 1.
            and pen.style() == QtCore.Qt.PenStyle.SolidLine
            and pen.capStyle() == QtCore.Qt.PenCapStyle.SquareCap
            and pen.brush().style() == QtCore.Qt.BrushStyle.SolidPattern)


class GridAxisItem(pg.AxisItem):
    """pyqtgraph's axis, filling its horizontal grid lines as the device-pixel rows they light (LF-012).

    For a plot styled with the seaborn grid, built as ``axisItems={"left": GridAxisItem("left")}``. Its grid lines
    are translucent 1-px cosmetic lines, which Qt blends one pixel at a time; filling the same row as one span
    costs about a sixtieth of that at 2x. An aliased cosmetic line from device (x0, y) to (x1, y) lights row
    floor(y), columns floor(x0) to floor(x1). The rows are mapped through the painter's own transform at paint
    time, so a layout move, a render offset and every screen scale stay exact, and they are drawn after the
    axis's text, which they never overlap. A painter that is not raster or not axis-aligned, a line under one
    device pixel long, and a picture recorded outside this class's ``paint`` keep pyqtgraph's lines.
    """

    #: the horizontal grid lines left out of the cached picture, which ``paint`` fills itself
    grid_rows = ()
    _painting = False

    def paint(self, p, opt, widget):
        if self.picture is None:  # pyqtgraph records a new picture below (or none, without draw specs)
            self.grid_rows = ()
        self._painting = True
        p.save()
        try:
            pg.AxisItem.paint(self, p, opt, widget)
        finally:
            p.restore()
            self._painting = False
        if not self.grid_rows:
            return
        device = p.deviceTransform()
        engine = p.paintEngine()
        fill = (engine is not None and engine.type() == QtGui.QPaintEngine.Type.Raster
                and device.type() in _AXIS_ALIGNED and device.m11() > 0. and device.m22() > 0.)
        inverse = device.inverted()[0]
        p.save()
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
        for pen, start, end in self.grid_rows:
            first, last = device.map(start), device.map(end)
            left, right = sorted((first.x(), last.x()))
            if fill and right - left >= 1.:
                row = QtCore.QRectF(math.floor(left), math.floor(first.y()),
                                    math.floor(right) - math.floor(left) + 1., 1.)
                p.fillRect(inverse.mapRect(row), pen.color())
            else:
                p.setPen(pen)
                p.drawLine(start, end)
        p.restore()

    def drawPicture(self, p, axisSpec, tickSpecs, textSpecs):
        if self._painting:
            self.grid_rows = tuple(spec for spec in tickSpecs if _is_grid_row(*spec))
            tickSpecs = [spec for spec in tickSpecs if not _is_grid_row(*spec)]
        pg.AxisItem.drawPicture(self, p, axisSpec, tickSpecs, textSpecs)


from pyqtgraph.parametertree import registerParameterType
from pyqtgraph.parametertree.parameterTypes.basetypes import (
    SimpleParameter, WidgetParameterItem)
from pyqtgraph.parametertree.parameterTypes.str import StrParameterItem


# Direction-A redesign: drop pyqtgraph's per-row "reset to default" glyph — the
# small curved-arrow button it shows on every row whose parameter hasDefault()
# (which is nearly all of them).  The mockup has none and they cluttered every
# wrangler/integrator field.  Hiding the button rather than removing it keeps
# pyqtgraph's internal references intact, and a hidden widget claims no layout
# space so the row collapses cleanly.  Reset-to-default stays reachable in code
# (``param.setToDefault()``).  Patched on the shared base so every widget
# parameter type (str/int/float/bool/list/str_browse) inherits it.
def _hide_default_btn(self):
    self.defaultBtn.setVisible(False)


WidgetParameterItem.updateDefaultBtn = _hide_default_btn


class _TailLineEdit(QtWidgets.QLineEdit):
    """QLineEdit that keeps the END of its text visible (cursor parked at the
    end) whenever it is not being edited — so a long path shows its tail (the
    file name) rather than the root."""

    def _park_tail(self):
        if not self.hasFocus():
            self.setCursorPosition(len(self.text()))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._park_tail()


class StrBrowseParameterItem(StrParameterItem):
    """A ``str`` (path) parameter rendered as an always-visible line edit with an
    INLINE ``Browse`` button, instead of the path and a separate full-width
    Browse row.

    The button emits the parameter's ``sigActivated`` — the same contract as
    :class:`NamedActionParameter` — so existing browse handlers wire straight to
    the path parameter (no separate ``*_browse`` action param).  The line edit
    shows the END of long paths (see :class:`_TailLineEdit`)."""

    def makeWidget(self):
        # Always show the editor + button (no label/editor swap), so Browse is
        # always reachable and the path stays editable inline.
        self.hideWidget = False
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        le = _TailLineEdit()
        # Themed via the global QSS (``QLineEdit#BrowsePathEdit`` /
        # ``QPushButton#BrowseButton`` in themes/dark.py) rather than inline hex,
        # so both Dark and Light render correctly and a live theme switch
        # recolours them.  The object names are the QSS hooks.
        le.setObjectName('BrowsePathEdit')
        btn = QtWidgets.QPushButton(self.param.opts.get('buttonText', 'Browse'))
        btn.setObjectName('BrowseButton')
        btn.setMaximumWidth(72)
        btn.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        lay.addWidget(le, 1)
        lay.addWidget(btn)
        btn.clicked.connect(lambda: self.param.activate())

        def _set_value(v):
            text = '' if v is None else str(v)
            le.setText(text)
            le.setToolTip(text)
            le._park_tail()

        # WidgetParameterItem contract — proxied to the line edit.
        w.sigChanged = le.editingFinished
        w.sigChanging = le.textChanged
        w.value = le.text
        w.setValue = _set_value
        w.setReadOnly = le.setReadOnly          # WidgetParameterItem may call this
        w.setFocusProxy(le)
        w.lineEdit = le
        self._lineEdit = le
        self._browseButton = btn
        return w

    def treeWidgetChanged(self):
        StrParameterItem.treeWidgetChanged(self)
        # The composite editor is always shown (hideWidget=False); make sure the
        # stand-in display label never claims space beside it.
        dl = getattr(self, 'displayLabel', None)
        if dl is not None:
            dl.hide()
        # Re-park once the row is in the tree (the widget now has a real width).
        le = getattr(self, '_lineEdit', None)
        if le is not None:
            le._park_tail()


class StrBrowseParameter(SimpleParameter):
    """A ``'str_browse'`` parameter: a string path value with an inline Browse
    button (:class:`StrBrowseParameterItem`).  Activating the button emits
    ``sigActivated`` like :class:`NamedActionParameter`, so it is a drop-in for a
    ``str`` path field + its separate ``Browse`` action."""
    itemClass = StrBrowseParameterItem
    sigActivated = QtCore.Signal(object)

    def activate(self):
        self.sigActivated.emit(self)
        self.emitStateChanged('activated', None)

    def _interpretValue(self, v):
        return '' if v is None else str(v)


registerParameterType('str_browse', StrBrowseParameter, override=True)


class XdartEncoder(json.JSONEncoder):
    def default(self, o):
        if type(o) == Unit:
            return {
                '_type': 'pfunit',
                'value': str(o)
            }
        return super().default(o)


class XdartDecoder(json.JSONDecoder):
    def __init__(self, *args, **kwargs):
        json.JSONDecoder.__init__(self, object_hook=self.object_hook, *args, **kwargs)
    
    def object_hook(self, obj):
        if '_type' not in obj:
            return obj
        if obj['_type'] == 'pfunit':
            return Unit(obj['value'])
        return obj
